"""Transient attended-row selection shared by an expert layer's forward and recompute.
Selection is bound to module instances for one complete training step, never to checkpoint state.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch

from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass

_scope_lock = threading.Lock()


@dataclass
class ExpertPaddingRows:
    shape: tuple[int, int]
    source_device: torch.device
    indices_cpu: torch.Tensor
    owner_thread: int = field(default_factory=threading.get_ident)
    _indices: dict[torch.device, torch.Tensor] = field(default_factory=dict)

    def indices_on(self, tokens: torch.Tensor) -> torch.Tensor | None:
        """Matching device indices, or None when the layer does not see this scope's original flat row shape."""
        if tokens.ndim != 2 or tokens.shape[0] != self.shape[0] * self.shape[1]:
            return None
        if self.source_device.type != "cpu" and self.source_device != tokens.device:
            return None
        if self._indices and tokens.device not in self._indices:
            return None
        if tokens.device not in self._indices:
            self._indices[tokens.device] = self.indices_cpu.to(tokens.device)
        return self._indices[tokens.device]


def attended_expert_rows(inputs: dict) -> ExpertPaddingRows | None:
    """Select only original attention-mask rows; labels validate that no padded predictor contributes to loss."""
    mask, ids, labels = (inputs.get(key) for key in ("attention_mask", "input_ids", "labels"))
    if not all(isinstance(value, torch.Tensor) for value in (mask, ids, labels)):
        return None
    if mask.ndim != 2 or mask.shape != ids.shape or labels.shape != ids.shape:
        return None
    raw_mask, labels_cpu = mask.detach().cpu(), labels.detach().cpu()
    if not bool(((raw_mask == 0) | (raw_mask == 1)).all()):
        return None
    valid = raw_mask.bool()
    if bool((valid[:, 1:] & ~valid[:, :-1]).any()):
        return None
    if bool((labels_cpu[~valid] != -100).any()):
        return None
    if bool(((labels_cpu[:, 1:] != -100) & ~valid[:, :-1]).any()):
        return None
    indices = valid.flatten().nonzero(as_tuple=False).flatten()
    if indices.numel() == 0 or indices.numel() == mask.numel():
        return None
    return ExpertPaddingRows(tuple(mask.shape), mask.device, indices)


@contextmanager
def bind_expert_padding(layers: Sequence[torch.nn.Module], rows: ExpertPaddingRows | None) -> Iterator[None]:
    """Bind one serial model step through backward; overlapping scopes over any of its layers raise."""
    with _scope_lock:
        if any(hasattr(layer, "_expert_padding_rows") for layer in layers):
            raise RuntimeError("Expert padding requires non-overlapping training steps on each model")
        for layer in layers:
            layer._expert_padding_rows = rows
    try:
        yield
    finally:
        with _scope_lock:
            for layer in layers:
                del layer._expert_padding_rows


def expert_padding_for(layer: torch.nn.Module) -> ExpertPaddingRows | None:
    """Replay the original checkpoint frame's decision, including a fallback, on its autograd worker thread."""
    scope = active_recompute_scope()
    if not hasattr(layer, "_expert_padding_rows") and not (
        scope is not None and scope.is_recompute and scope.has_slot(layer, "expert_padding")
    ):
        return None
    if scope is not None:
        slot = scope.slot(layer, "expert_padding")
        if scope.is_recompute:
            return slot["rows"]
    rows = getattr(layer, "_expert_padding_rows", None)
    if scope is None and rows is not None and layer.training and in_backward_pass():
        raise RuntimeError("Expert padding recomputation requires Halo's scoped gradient checkpointing")
    if not layer.training or (rows is not None and rows.owner_thread != threading.get_ident()):
        rows = None
    if scope is not None:
        slot["rows"] = rows
    return rows
