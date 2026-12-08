"""Run the unchanged reference recorder with detached per-row and loss-normalizer evidence.
Only unpacked, right-padded causal SFT is accepted. Sidecars are diagnostic evidence, not a new objective.
"""

import json
import os
from pathlib import Path

import torch

from scripts.benchmarks.reference import recording as reference


def describe_batch(batch: dict, shifts_labels: bool) -> dict:
    ids, labels = batch["input_ids"], batch["labels"]
    if ids.ndim != 2 or labels.shape != ids.shape:
        raise ValueError("Row evidence requires padded [batch, sequence] input_ids and labels")
    mask = batch.get("attention_mask", torch.ones_like(ids)).bool()
    if mask.shape != ids.shape or torch.any(mask[:, 1:] & ~mask[:, :-1]):
        raise ValueError("Only right-padding without internal masked tokens is supported")
    if torch.any(labels[~mask] != -100):
        raise ValueError("Padding contributes trained labels")
    targets = batch.get("shift_labels", labels[:, 1:] if shifts_labels else labels)
    rows = reference.row_digests(batch, ("input_ids",))
    labels_by_row = reference.label_digests(batch, len(rows))
    if any(value is None for value in labels_by_row):
        raise ValueError("Missing per-row label evidence")
    return {
        "rows": [
            {
                "tokens": row,
                "labels": label,
                "attended": int(mask[i].sum()),
                "targets": int((targets[i] != -100).sum()),
            }
            for i, (row, label) in enumerate(zip(rows, labels_by_row, strict=True))
        ],
        "padded_tokens": ids.numel(),
        "target_tokens": int((targets != -100).sum()),
    }


class RowRecorder(reference.BatchRecorder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.evidence_steps = []
        self.normalizers = []
        self.normalization = None

    def record_with_normalizer(self, trainer, inputs, num_items_in_batch):
        super().record(trainer, inputs)
        if self.normalization is None:
            self.normalization = {
                "average_tokens_across_devices": trainer.args.average_tokens_across_devices,
                "model_accepts_loss_kwargs": trainer.model_accepts_loss_kwargs,
                "custom_compute_loss_func": trainer.compute_loss_func is not None,
                "loss_shifts_labels": trainer._loss_shifts_labels,
                "gradient_accumulation_steps": trainer.args.gradient_accumulation_steps,
                "per_device_train_batch_size": trainer.args.per_device_train_batch_size,
            }
        # The reference recorder already detached/copied the input batch; only this scalar is additional.
        if isinstance(num_items_in_batch, torch.Tensor):
            num_items_in_batch = num_items_in_batch.detach().to("cpu", non_blocking=True)
        self.normalizers.append(num_items_in_batch)

    def close_step(self):
        # RecordingCallback calls this after CUDA synchronization and outside the timed interval.
        batches = []
        for batch, normalizer in zip(self.pending, self.normalizers, strict=True):
            description = describe_batch(batch, self.normalization["loss_shifts_labels"])
            description["num_items_in_batch"] = None if normalizer is None else float(normalizer)
            batches.append(description)
        self.evidence_steps.append(batches)
        self.normalizers.clear()
        super().close_step()


def recording_training_step(original, recorder):
    def training_step(self, model, inputs, num_items_in_batch=None):
        recorder.record_with_normalizer(self, inputs, num_items_in_batch)
        return original(self, model, inputs, num_items_in_batch)

    return training_step


class RowRecordingCallback(reference.RecordingCallback):
    def on_train_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        recorder = self.recorder
        output = Path(os.environ["REF_OUT"]).parent / f"row-evidence-rank-{reference.get_global_rank()}.json"
        output.write_text(
            json.dumps(
                {
                    "rank": reference.get_global_rank(),
                    "data_parallel_rank": recorder.data_parallel_rank,
                    "data_parallel_size": recorder.data_parallel_size,
                    "normalization": recorder.normalization,
                    "steps": recorder.evidence_steps,
                },
                indent=2,
            )
            + "\n"
        )
        super().on_train_end(args, state, control, **kwargs)


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3":
        raise SystemExit("CUDA_VISIBLE_DEVICES must be exactly 0,1,2,3")
    if os.environ.get("WORLD_SIZE") != "4":
        raise SystemExit("Launch this recorder with exactly four torchrun workers")
    if os.environ.get("REF_CANON"):
        raise SystemExit("This wrapper records collated row evidence directly; unset REF_CANON")
    # Patch imported classes in this process only; no reference-kit file or training math changes.
    reference.BatchRecorder = RowRecorder
    reference.RecordingCallback = RowRecordingCallback
    reference.build_recording_training_step = recording_training_step
    reference.main()


if __name__ == "__main__":
    main()
