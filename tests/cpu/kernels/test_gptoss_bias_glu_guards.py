"""GPT-OSS bias fusion accepts only the supported expert compute contract."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from halo.distributed.expert_parallel.families import gpt_oss
from halo.kernels.lowp.spec import LowpSpec


class BiasFusionGuards(unittest.TestCase):
    def setUp(self):
        self.layer = SimpleNamespace(
            ep_size=1,
            expert_tp_size=1,
            _use_grouped_mm=True,
            fp32_experts=False,
            _lowp=None,
            _expert_adapters_enabled=True,
            _expert_lora_attrs=frozenset(),
            _deinterleaved_gate_up_attrs=lambda: ("gate_proj_gmm", "up_proj_gmm"),
            gate_proj_gmm_bias=object(),
            up_proj_gmm_bias=object(),
        )

    def allowed(self, dtype=torch.bfloat16):
        return gpt_oss.EPGptOssMoELayer._can_fuse_expert_bias(self.layer, dtype)

    def test_default_adapter_switch_without_adapters_is_supported(self):
        self.assertTrue(self.allowed())
        self.layer._lowp = LowpSpec()
        self.assertTrue(self.allowed())

    def test_mode_guards(self):
        for attr, value in (
            ("ep_size", 2),
            ("expert_tp_size", 2),
            ("_use_grouped_mm", False),
            ("fp32_experts", True),
            ("_lowp", LowpSpec(precision="fp8")),
            ("gate_proj_gmm_bias", None),
            ("up_proj_gmm_bias", None),
        ):
            with self.subTest(attr=attr), patch.object(self.layer, attr, value):
                self.assertFalse(self.allowed())
        self.assertFalse(self.allowed(torch.float32))
        with patch.object(gpt_oss, "fused_glu_enabled", return_value=False):
            self.assertFalse(self.allowed())

    def test_only_active_projection_adapters_block_fusion(self):
        for attr in ("gate_proj_gmm", "up_proj_gmm", "down_proj"):
            with self.subTest(attr=attr):
                self.layer._expert_lora_attrs = frozenset({attr})
                self.assertFalse(self.allowed())
                with patch.object(self.layer, "_expert_adapters_enabled", False):
                    self.assertTrue(self.allowed())
        self.layer._expert_lora_attrs = frozenset({"unrelated_projection"})
        self.assertTrue(self.allowed())

    def test_boundary_warmup_covers_both_grad_modes(self):
        layer = gpt_oss.EPGptOssMoELayer.__new__(gpt_oss.EPGptOssMoELayer)
        torch.nn.Module.__init__(layer)
        for name, value in vars(self.layer).items():
            setattr(layer, name, value)
        layer.experts_per_rank = 2
        layer._expert_intermediate_width = lambda: 8
        layer._gptoss_glu = object()
        modes = []

        def boundary(gate, up, *args):
            modes.append(torch.is_grad_enabled())
            return gate + up

        base = gpt_oss.EPGptOssMoELayer.__mro__[1]
        with patch.object(base, "_warm_expert_gemm"), patch.object(gpt_oss, "fused_gptoss_bias_glu", boundary):
            layer._warm_expert_gemm(torch.device("cpu"), torch.bfloat16, 8)
        self.assertEqual(modes, [True, False])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
