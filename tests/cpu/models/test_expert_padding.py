"""Expert row selection, scoped cleanup and original/recompute agreement without CUDA."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from halo.configs.sft import SFTScriptArguments
from halo.models.gradient_checkpointing import RecomputeScope, scoped_checkpoint_func
from halo.models.moe import expert_padding
from halo.models.moe.expert_padding import attended_expert_rows, bind_expert_padding, expert_padding_for
from halo.trainers.parallelism import expert_padding as sft_padding
from halo.trainers.sft import DistributedSFTTrainer


def batch():
    return {
        "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]]),
        "input_ids": torch.ones(2, 4, dtype=torch.long),
        "labels": torch.tensor([[-100, -100, 4, -100], [-100, 5, -100, -100]]),
    }


def test_rows_follow_attention_including_ignored_prompt():
    inputs = batch()
    rows = attended_expert_rows(inputs)
    assert rows.indices_cpu.tolist() == [0, 1, 2, 4, 5]
    assert inputs["labels"].flatten()[rows.indices_cpu][0] == -100
    tokens = torch.ones(8, 3)
    assert rows.indices_on(tokens) is rows.indices_on(tokens)
    assert rows.indices_on(torch.ones(7, 3)) is None


@pytest.mark.parametrize("case", ["missing", "nonbinary", "left", "target", "all_empty", "no_padding", "shape"])
def test_unsupported_masks_fall_back(case):
    inputs = batch()
    if case == "missing":
        del inputs["attention_mask"]
    elif case == "nonbinary":
        inputs["attention_mask"][0, 0] = 2
    elif case == "left":
        inputs["attention_mask"][0, 0] = 0
    elif case == "target":
        inputs["labels"][0, 3] = 4
    elif case in ("all_empty", "no_padding"):
        inputs["attention_mask"].fill_(int(case == "no_padding"))
        inputs["labels"].fill_(-100)
    else:
        inputs["labels"] = inputs["labels"][:, :-1]
    assert attended_expert_rows(inputs) is None


def test_scope_cleans_up_exception_and_rejects_overlap():
    layer = torch.nn.Linear(3, 3)
    state = set(layer.state_dict())
    rows = attended_expert_rows(batch())
    with pytest.raises(ValueError, match="fixture"), bind_expert_padding([layer], rows):
        assert expert_padding_for(layer) is rows
        with pytest.raises(RuntimeError, match="non-overlapping"), bind_expert_padding([layer], None):
            pass
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(expert_padding_for, layer).result() is None
        raise ValueError("fixture")
    assert not hasattr(layer, "_expert_padding_rows")
    assert set(layer.state_dict()) == state
    assert expert_padding_for(layer) is None


def test_recompute_replays_selection_and_fallback_across_threads():
    layer, rows = torch.nn.Linear(3, 3), attended_expert_rows(batch())
    for original_rows in (rows, None):
        scope = RecomputeScope()
        with bind_expert_padding([layer], original_rows), scope:
            assert expert_padding_for(layer) is original_rows

        def recompute(scope=scope):
            with scope:
                return expert_padding_for(layer)

        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(recompute).result() is original_rows


def test_actual_checkpoint_reuses_each_frames_indices_and_gradients():
    layer, events = torch.nn.Linear(3, 3), []
    x = torch.ones(8, 3, requires_grad=True)
    first = attended_expert_rows(batch())
    alternate = batch()
    alternate["attention_mask"][0, 2] = 0
    alternate["labels"][0, 2] = -100
    second = attended_expert_rows(alternate)

    def forward(value):
        rows = expert_padding_for(layer)
        indices = rows.indices_on(value)
        events.append((torch.is_grad_enabled(), rows))
        compact = value.index_select(0, indices) * 2
        return compact.new_zeros(value.shape).index_copy_(0, indices, compact)

    scoped = scoped_checkpoint_func(checkpoint)
    with bind_expert_padding([layer], first):
        left = scoped(forward, x, use_reentrant=True)
    with bind_expert_padding([layer], second):
        right = scoped(forward, x, use_reentrant=True)
    (left.sum() + right.sum()).backward()
    expected = torch.zeros_like(x)
    expected[first.indices_cpu] += 2
    expected[second.indices_cpu] += 2
    assert torch.equal(x.grad, expected)
    assert [mode for mode, _ in events] == [False, False, True, True]
    assert all(got is expected for (_, got), expected in zip(events, (first, second, second, first), strict=True))
    assert not hasattr(layer, "_expert_padding_rows")


def test_eval_and_unscoped_backward_never_borrow_a_training_mask():
    layer, rows = torch.nn.Linear(3, 3), attended_expert_rows(batch())
    with bind_expert_padding([layer], rows):
        layer.eval()
        assert expert_padding_for(layer) is None
        layer.train()
        with (
            patch.object(expert_padding, "in_backward_pass", return_value=True),
            pytest.raises(RuntimeError, match="scoped gradient checkpointing"),
        ):
            expert_padding_for(layer)


def test_unscoped_backward_on_another_thread_raises_instead_of_changing_compute():
    layer, rows = torch.nn.Linear(3, 3), attended_expert_rows(batch())
    with (
        bind_expert_padding([layer], rows),
        patch.object(expert_padding, "in_backward_pass", return_value=True),
        ThreadPoolExecutor(max_workers=1) as pool,
        pytest.raises(RuntimeError, match="scoped gradient checkpointing"),
    ):
        pool.submit(expert_padding_for, layer).result()


def trainer_and_model():
    model = torch.nn.Linear(3, 3)
    model.config = SimpleNamespace(
        model_type="gpt_oss", _attn_implementation="flash_attention_4", attention_dropout=0.0
    )
    trainer = SimpleNamespace(
        parallelism_config=SimpleNamespace(
            ep_size=1,
            expert_tp_size=1,
            tp_size=1,
            cp_size=1,
            pp_size=1,
            fsdp_shard_ep1_experts=True,
            use_grouped_gemm=True,
        ),
        args=SimpleNamespace(gradient_accumulation_steps=1, bf16=True, packing=False, padding_free=False),
        _pp_runner=None,
        _moe_balancing="aux_loss",
        _loss_shifts_labels=True,
        compute_loss_func=None,
        label_smoother=None,
    )
    return trainer, model


def test_sft_default_and_supported_contract():
    assert SFTScriptArguments.gptoss_expert_unpadding is False
    trainer, model = trainer_and_model()
    assert sft_padding.supports_expert_padding(trainer, model, batch())
    for axis in ("ep_size", "expert_tp_size", "tp_size", "cp_size", "pp_size"):
        with patch.object(trainer.parallelism_config, axis, 2):
            assert not sft_padding.supports_expert_padding(trainer, model, batch())
    for name, value in (
        ("packing", True),
        ("padding_free", True),
        ("bf16", False),
        ("gradient_accumulation_steps", 2),
    ):
        with patch.object(trainer.args, name, value):
            assert not sft_padding.supports_expert_padding(trainer, model, batch())
    for name, value in (
        ("_moe_balancing", "bias_update"),
        ("compute_loss_func", object()),
        ("label_smoother", object()),
    ):
        with patch.object(trainer, name, value):
            assert not sft_padding.supports_expert_padding(trainer, model, batch())
    with patch.object(sft_padding, "find_peft_model", return_value=object()):
        assert not sft_padding.supports_expert_padding(trainer, model, batch())
    with patch.object(model.config, "model_type", "qwen3_moe"):
        assert not sft_padding.supports_expert_padding(trainer, model, batch())


@pytest.mark.parametrize(
    ("value", "configured", "expected"),
    [
        (None, None, False),
        (None, True, True),
        ("1", None, True),
        ("1", False, True),
        ("0", True, False),
        ("", True, True),
        ("invalid", False, False),
        ("invalid", True, True),
    ],
)
def test_environment_override_is_latched_at_construction(monkeypatch, value, configured, expected):
    monkeypatch.delenv("HALO_GPTOSS_EXPERT_UNPADDING", raising=False)
    if value is not None:
        monkeypatch.setenv("HALO_GPTOSS_EXPERT_UNPADDING", value)
    trainer = DistributedSFTTrainer.__new__(DistributedSFTTrainer)
    options = {} if configured is None else {"gptoss_expert_unpadding": configured}
    with (
        patch.object(
            DistributedSFTTrainer, "_init_distributed_config", side_effect=RuntimeError("stop before load")
        ) as initialize,
        pytest.raises(RuntimeError, match="stop before load"),
    ):
        trainer.__init__(**options)
    assert trainer._gptoss_expert_unpadding is expected
    assert "gptoss_expert_unpadding" not in initialize.call_args.args[0]
    monkeypatch.setenv("HALO_GPTOSS_EXPERT_UNPADDING", str(int(not expected)))
    assert trainer._gptoss_expert_unpadding is expected
    guarded, model = trainer_and_model()
    layer = sft_padding.EPGptOssMoELayer.__new__(sft_padding.EPGptOssMoELayer)
    torch.nn.Module.__init__(layer)
    guarded._ep_layers = lambda: [layer]
    guarded._gptoss_expert_unpadding = trainer._gptoss_expert_unpadding
    guarded.parallelism_config.ep_size = 2
    with patch.object(sft_padding, "attended_expert_rows", side_effect=AssertionError("unsupported scope")):
        with sft_padding.sft_expert_padding_scope(guarded, model, batch()):
            assert expert_padding_for(layer) is None


def test_dropout_falls_back():
    trainer, model = trainer_and_model()
    with patch.object(model.config, "attention_dropout", 0.1):
        assert not sft_padding.supports_expert_padding(trainer, model, batch())
    model.add_module("dropout", torch.nn.Dropout(0.1))
    assert not sft_padding.supports_expert_padding(trainer, model, batch())
    model.dropout.p = 0
    assert sft_padding.supports_expert_padding(trainer, model, batch())


def test_default_off_creates_no_binding_or_checkpoint_slot():
    trainer, model = trainer_and_model()
    layer = sft_padding.EPGptOssMoELayer.__new__(sft_padding.EPGptOssMoELayer)
    torch.nn.Module.__init__(layer)
    trainer._ep_layers = lambda: [layer]
    trainer._gptoss_expert_unpadding = False
    frame = RecomputeScope()
    with patch.object(sft_padding, "attended_expert_rows", side_effect=AssertionError("must not inspect inputs")):
        with sft_padding.sft_expert_padding_scope(trainer, model, batch()), frame:
            assert not hasattr(layer, "_expert_padding_rows")
            assert expert_padding_for(layer) is None
            assert not frame.has_slot(layer, "expert_padding")
        with frame:
            assert expert_padding_for(layer) is None
            assert not frame.has_slot(layer, "expert_padding")
    with (
        bind_expert_padding([layer], attended_expert_rows(batch())),
        pytest.raises(RuntimeError, match="non-overlapping"),
        sft_padding.sft_expert_padding_scope(trainer, model, batch()),
    ):
        pass


class CPUExperts(sft_padding.EPGptOssMoELayer):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.ep_size, self.experts_per_rank = 1, 3
        self._use_grouped_mm = self.fp32_experts = False
        self.projections = torch.nn.ModuleList([torch.nn.Linear(3, 3, dtype=torch.float64) for _ in range(3)])

    def _expert_forward(self, idx, tokens):
        return self.projections[idx](tokens).tanh()


def test_native_compute_compaction_preserves_valid_outputs_and_all_gradients():
    torch.manual_seed(12)
    layer = CPUExperts()
    rows = attended_expert_rows(batch())
    experts = torch.tensor([[0, 1], [0, 0], [1, 0], [2, 2], [0, 1], [1, 1], [2, 2], [2, 2]])
    tokens = torch.randn(8, 3, dtype=torch.float64, requires_grad=True)
    weights = torch.randn(8, 2, dtype=torch.float64, requires_grad=True)
    full = super(sft_padding.EPGptOssMoELayer, layer)._compute_experts(
        tokens, experts, weights, tokens.dtype, recv_counts=None
    )
    compact = layer._compute_experts_without_padding(tokens, experts, weights, tokens.dtype, rows.indices_cpu)
    torch.testing.assert_close(compact[rows.indices_cpu], full[rows.indices_cpu], rtol=0, atol=0)
    pad = torch.ones(8, dtype=torch.bool)
    pad[rows.indices_cpu] = False
    assert torch.count_nonzero(compact[pad]) == 0
    targets = (tokens, weights, *layer.parameters())
    expected = torch.autograd.grad(full[rows.indices_cpu].square().sum(), targets, allow_unused=True)
    actual = torch.autograd.grad(compact[rows.indices_cpu].square().sum(), targets, allow_unused=True)
    for got, want in zip(actual, expected, strict=True):
        if got is None:
            assert want is None or torch.count_nonzero(want) == 0
        else:
            torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
