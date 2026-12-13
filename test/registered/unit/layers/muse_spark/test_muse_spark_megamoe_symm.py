"""Muse MegaMoE symmetric buffers, expert relocation and the BF16 expert window.

DeepGEMM and FlashInfer are replaced by fakes: these cases pin which buffers
are allocated or derived and which tensors reach the kernel call, not the
kernels themselves.
"""

import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.layers.muse_spark import muse_spark_bf16_moe as bf16_moe
from sglang.srt.layers.muse_spark import muse_spark_megamoe as megamoe
from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import (
    MuseSpark1xBf16Experts,
    TrtllmExpertWindow,
)
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
    relocate_local_expert_parameters,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")

_EXPERTS, _TOP_K, _CAPACITY = 8, 2, 100
_BF16 = (_EXPERTS, _TOP_K, 64, 32, "bf16xbf16")
_FP4 = (_EXPERTS, _TOP_K, 64, 32, "nvfp4xnvfp4")


class _FakeGroup:
    def __init__(self, size=2, rank=0):
        self._size, self._rank = size, rank

    def size(self):
        return self._size

    def rank(self):
        return self._rank


def _fake_bytes(group_size, experts, capacity, top_k, hidden, inter, mma, act, ns):
    per_elem = 2 if mma == "bf16xbf16" else 1
    return group_size * capacity * (hidden + inter) * per_elem + experts * top_k


class _FakeSymmBuffer:
    def __init__(self, group, e, cap, k, h, i, mma_type="", activation="", base=None):
        self.config = (e, k, h, i, mma_type)
        self.base = base
        if base is None:
            nbytes = (
                -(-_fake_bytes(group.size(), e, cap, k, h, i, mma_type, "", 0) // 128)
                * 128
            )
            self.buffer = torch.empty(nbytes, dtype=torch.int8)
        else:
            need = _fake_bytes(group.size(), e, cap, k, h, i, mma_type, "", 0)
            assert need <= base.buffer.nbytes
            self.buffer = base.buffer


def _fake_deep_gemm():
    allocations = []

    def get_symm_buffer_for_mega_moe(group, e, cap, k, h, i, mma_type, activation):
        buf = _FakeSymmBuffer(group, e, cap, k, h, i, mma_type, activation)
        allocations.append(buf)
        return buf

    module = types.ModuleType("deep_gemm")
    module.get_symm_buffer_for_mega_moe = get_symm_buffer_for_mega_moe
    module.mega = SimpleNamespace(SymmBuffer=_FakeSymmBuffer)
    module._C = SimpleNamespace(
        get_token_alignment_for_mega_moe=lambda: 64,
        get_symm_buffer_size_for_mega_moe=_fake_bytes,
    )
    return module, allocations


def _layer(config, *, rank=0, size=2):
    experts, top_k, hidden, inter, mma = config
    local = experts // size
    return SimpleNamespace(
        num_experts=experts,
        expert_hidden_size=hidden,
        intermediate_size=inter,
        top_k=top_k,
        num_local_experts=local,
        local_expert_offset=rank * local,
        _megamoe_mma_type=mma,
    )


class _MegaMoEStateCase(CustomTestCase):
    def setUp(self):
        self.deep_gemm, self.allocations = _fake_deep_gemm()
        for target, new in (
            (patch.dict("sys.modules", {"deep_gemm": self.deep_gemm}), None),
            (patch.object(megamoe, "_MEGAMOE_SYMM_BUFFERS", {}), None),
            (patch.object(megamoe, "_MEGAMOE_CONFIGS", set()), None),
            (patch.object(megamoe, "_MEGAMOE_SHARED_BASES", {}), None),
        ):
            target.start()
            self.addCleanup(target.stop)
        self.group = _FakeGroup()
        self.device = torch.device("cpu")

    def get(self, config):
        return megamoe._get_symm_buffer(
            _layer(config), self.group, _CAPACITY, self.device
        )


class TestMegaMoESymmBuffers(_MegaMoEStateCase):
    def test_a_single_config_allocates_as_before(self):
        """One shape: one stock allocation, reused by every layer of it."""
        megamoe._MEGAMOE_CONFIGS.add(_BF16)
        with patch.object(
            self.deep_gemm._C,
            "get_symm_buffer_size_for_mega_moe",
            side_effect=AssertionError("sized a lone config"),
        ):
            first, second = self.get(_BF16), self.get(_BF16)
        self.assertIs(first, second)
        self.assertEqual(len(self.allocations), 1)
        self.assertEqual(first.config, _BF16)

    def test_mixed_precision_layers_slice_one_allocation(self):
        """BF16 and NVFP4 layers of one routing shape share the largest buffer,
        whichever layer misses first."""
        megamoe._MEGAMOE_CONFIGS.update({_BF16, _FP4})
        fp4 = self.get(_FP4)
        bf16 = self.get(_BF16)
        self.assertEqual(len(self.allocations), 1)
        self.assertIs(self.allocations[0], bf16)
        self.assertEqual(bf16.config, _BF16)
        self.assertEqual(fp4.config, _FP4)
        self.assertIs(fp4.base, bf16)
        self.assertIs(fp4.buffer, bf16.buffer)
        self.assertIs(self.get(_FP4), fp4)

    def test_another_routing_shape_gets_its_own_allocation(self):
        other = (_EXPERTS, _TOP_K * 2) + _BF16[2:]
        megamoe._MEGAMOE_CONFIGS.update({_BF16, other})
        self.assertIsNot(self.get(_BF16).buffer, self.get(other).buffer)
        self.assertEqual(len(self.allocations), 2)

    def test_a_miss_during_capture_raises_without_allocating(self):
        megamoe._MEGAMOE_CONFIGS.add(_BF16)
        with patch.object(megamoe, "_is_capturing", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "before graph capture"):
                self.get(_BF16)
        self.assertEqual(self.allocations, [])

    def test_late_configs_derive_when_they_fit_else_allocate(self):
        megamoe._MEGAMOE_CONFIGS.add(_FP4)
        base = self.get(_FP4)
        smaller = _FP4[:2] + (32, 32, "nvfp4xnvfp4")
        larger = _BF16
        self.assertIs(self.get(smaller).buffer, base.buffer)
        self.assertEqual(len(self.allocations), 1)
        self.assertIsNot(self.get(larger).buffer, base.buffer)
        self.assertEqual(len(self.allocations), 2)

    def test_foreign_expert_ownership_is_refused(self):
        layer = _layer(_BF16)
        layer.local_expert_offset = 1
        with self.assertRaisesRegex(ValueError, "contiguous expert ownership"):
            megamoe._get_symm_buffer(layer, self.group, _CAPACITY, self.device)


def _bound_bf16_experts(local=2, rows=4, cols=3):
    experts = nn.Module()
    experts.num_local_experts = local
    experts.num_experts = local
    experts.expert_hidden_size = cols
    experts.intermediate_size = rows // 2
    experts.top_k = 1
    experts.gate_up_proj = nn.Parameter(
        torch.randn(local, rows, cols, dtype=torch.bfloat16), requires_grad=False
    )
    experts.down_proj = nn.Parameter(
        torch.randn(local, cols, rows // 2, dtype=torch.bfloat16), requires_grad=False
    )
    experts._megamoe_metadata_prepared = True
    megamoe.bind_megamoe_shared_weights(experts, "bf16xbf16")
    return experts


class TestExpertRelocation(_MegaMoEStateCase):
    def _stacks(self, experts, extra=2):
        return {
            name: torch.zeros(
                (experts.num_local_experts + extra,) + tuple(p.shape[1:]),
                dtype=p.dtype,
            )
            for name, p in (
                ("gate_up_proj", experts.gate_up_proj),
                ("down_proj", experts.down_proj),
            )
        }

    def test_bind_records_the_layer_config(self):
        experts = _bound_bf16_experts()
        self.assertIn(
            megamoe._layer_config(experts, "bf16xbf16"), megamoe._MEGAMOE_CONFIGS
        )

    def test_relocation_keeps_values_and_rebinds_megamoe(self):
        experts = _bound_bf16_experts()
        before = {
            n: getattr(experts, n).detach().clone()
            for n in ("gate_up_proj", "down_proj")
        }
        stacks = self._stacks(experts)
        relocate_local_expert_parameters(experts, stacks)
        local = experts.num_local_experts
        for name, stack in stacks.items():
            param = getattr(experts, name)
            self.assertEqual(param.data_ptr(), stack.data_ptr())
            torch.testing.assert_close(param.detach(), before[name])
            torch.testing.assert_close(stack[:local], before[name])
        self.assertEqual(
            experts.megamoe_l1_weights.data_ptr(), stacks["gate_up_proj"].data_ptr()
        )
        self.assertEqual(
            experts.megamoe_l2_weights.data_ptr(), stacks["down_proj"].data_ptr()
        )

    def test_moving_storage_without_rebind_is_caught(self):
        """The guard rebind_megamoe_shared_weights exists for."""
        experts = _bound_bf16_experts()
        stack = self._stacks(experts)["gate_up_proj"]
        stack[: experts.num_local_experts].copy_(experts.gate_up_proj.data)
        experts.gate_up_proj.data = stack[: experts.num_local_experts]
        with self.assertRaisesRegex(RuntimeError, "alias the final"):
            megamoe.bind_megamoe_shared_weights(experts, "bf16xbf16")
        megamoe.rebind_megamoe_shared_weights(experts)
        self.assertEqual(experts.megamoe_l1_weights.data_ptr(), stack.data_ptr())

    def test_rebind_leaves_unbound_layers_alone(self):
        layer = SimpleNamespace()
        megamoe.rebind_megamoe_shared_weights(layer)
        self.assertEqual(vars(layer), {})

    def test_a_bad_stack_moves_nothing(self):
        experts = _bound_bf16_experts()
        ptrs = {
            n: getattr(experts, n).data_ptr() for n in ("gate_up_proj", "down_proj")
        }
        stacks = self._stacks(experts)
        stacks["down_proj"] = stacks["down_proj"].float()
        with self.assertRaisesRegex(ValueError, "Cannot relocate down_proj"):
            relocate_local_expert_parameters(experts, stacks)
        with self.assertRaises(KeyError):
            relocate_local_expert_parameters(experts, {"w13": stacks["gate_up_proj"]})
        for name, ptr in ptrs.items():
            self.assertEqual(getattr(experts, name).data_ptr(), ptr)

    def test_relocation_is_refused_during_capture(self):
        experts = _bound_bf16_experts()
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "before CUDA graph capture"):
                relocate_local_expert_parameters(experts, self._stacks(experts))


class TestBf16ExpertWindow(CustomTestCase):
    def setUp(self):
        self.calls = []

        def trtllm_bf16_routed_moe(**kwargs):
            self.calls.append(kwargs)
            n = kwargs["hidden_states"].shape[0]
            return torch.zeros(n, 4), torch.zeros(n, 1), torch.zeros(n, 1)

        fused_moe = types.ModuleType("flashinfer.fused_moe")
        fused_moe.trtllm_bf16_routed_moe = trtllm_bf16_routed_moe
        flashinfer = types.ModuleType("flashinfer")
        flashinfer.fused_moe = fused_moe
        for p in (
            patch.dict(
                "sys.modules",
                {"flashinfer": flashinfer, "flashinfer.fused_moe": fused_moe},
            ),
            patch.object(
                bf16_moe,
                "finalize_with_post_expert_norm",
                side_effect=lambda **kw: torch.zeros(kw["num_tokens"], 4),
            ),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.experts = MuseSpark1xBf16Experts(
            num_experts=8,
            num_local_experts=2,
            local_expert_offset=4,
            expert_hidden_size=4,
            intermediate_size=2,
            top_k=2,
        )
        self.experts.use_trtllm = True
        self.args = (
            torch.zeros(3, 4, dtype=torch.bfloat16),
            torch.ones(3, 2),
            torch.zeros(3, 2, dtype=torch.int64),
            None,
        )

    def test_no_window_runs_the_own_block(self):
        self.experts.forward(*self.args)
        call = self.calls[-1]
        self.assertIs(call["gemm1_weights"], self.experts.gate_up_proj)
        self.assertIs(call["gemm2_weights"], self.experts.down_proj)
        self.assertEqual(call["local_expert_offset"], 4)
        self.assertEqual(call["local_num_experts"], 2)
        self.assertEqual(call["num_experts"], 8)

    def test_a_window_replaces_only_the_weights_and_their_range(self):
        window = TrtllmExpertWindow(
            gate_up_proj=torch.zeros(4, 4, 4, dtype=torch.bfloat16),
            down_proj=torch.zeros(4, 4, 2, dtype=torch.bfloat16),
            local_expert_offset=0,
            num_local_experts=4,
        )
        self.experts.forward(*self.args, window=window)
        self.experts.forward(*self.args)
        windowed, own = self.calls[-2], self.calls[-1]
        self.assertIs(windowed["gemm1_weights"], window.gate_up_proj)
        self.assertIs(windowed["gemm2_weights"], window.down_proj)
        self.assertEqual(windowed["local_expert_offset"], 0)
        self.assertEqual(windowed["local_num_experts"], 4)
        changed = {
            "gemm1_weights",
            "gemm2_weights",
            "local_expert_offset",
            "local_num_experts",
            "topk_ids",
            "hidden_states",
        }
        for key in own.keys() - changed:
            self.assertEqual(windowed[key], own[key], key)

    def test_a_window_needs_the_trtllm_backend(self):
        self.experts.use_trtllm = False
        window = TrtllmExpertWindow(
            gate_up_proj=self.experts.gate_up_proj,
            down_proj=self.experts.down_proj,
            local_expert_offset=0,
            num_local_experts=2,
        )
        with self.assertRaisesRegex(RuntimeError, "TRT-LLM BF16"):
            self.experts.forward(*self.args, window=window)


if __name__ == "__main__":
    unittest.main()
