"""The MLA attention's megakernel slots: the gate and arguments of the fused query + KV
write that replaces the plain bf16 W_UK absorb on a covered step."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.plugin_kernels.nvidia.spec import MegakernelSlots
from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla
from sglang.srt.runtime_context import get_context, get_forward, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _module(**overrides):
    """An MLA attention module every gate term accepts."""
    module = SimpleNamespace(
        w_kc=torch.zeros((2, 3, 4), dtype=torch.bfloat16),
        use_deep_gemm_bmm=False,
        kv_b_proj=SimpleNamespace(set_lora=False),
        _fuse_rope_for_trtllm_mla=lambda forward_batch: True,
        dcp_size=1,
        attn_mqa=SimpleNamespace(layer_id=5),
        rotary_emb=SimpleNamespace(cos_sin_cache=torch.zeros(8, 2)),
    )
    module.__dict__.update(overrides)
    return module


class TestMlaQueryKvWrite(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.key_buffer = torch.zeros((16, 1, 6))
        self.pool = SimpleNamespace(
            supports_external_mla_kv_write=True,
            get_key_buffer=lambda layer_id: self.key_buffer,
        )
        self.kv = SimpleNamespace(plain=True, view=self.pool, view_layer_id=0)
        self.forward_batch = SimpleNamespace(
            out_cache_loc=torch.tensor([3, 4]),
            out_cache_loc_is_physical=True,
            positions=torch.tensor([7, 9]),
        )
        self.q = torch.ones((2, 2, 6))

    def _call(self, module, *, llama_4_scaling=None, cp_overlap=False):
        slot = MagicMock(return_value=self.q)
        backend = SimpleNamespace(kv_layers=SimpleNamespace(layer=lambda i: self.kv))
        tensors = {
            name: torch.zeros(1) for name in ("q_nope", "q_pe", "k_nope", "k_pe")
        }
        with (
            patch.object(forward_mla, "get_attn_backend", return_value=backend),
            get_forward().scoped(
                megakernel_slots=MegakernelSlots(mla_query_kv_write=slot)
            ),
        ):
            out = forward_mla._megakernel_query_kv_write(
                module,
                forward_batch=self.forward_batch,
                llama_4_scaling=llama_4_scaling,
                cp_overlap=cp_overlap,
                **tensors,
            )
        return out, slot, tensors

    def test_the_slot_writes_where_the_stock_mla_door_writes(self):
        module = _module()
        out, slot, tensors = self._call(module)
        self.assertIs(out, self.q)
        kw = slot.call_args.kwargs
        self.assertIs(kw["kv_rows"], self.key_buffer)
        self.assertIs(kw["loc"], self.forward_batch.out_cache_loc)
        self.assertIs(kw["positions"], self.forward_batch.positions)
        self.assertIs(kw["w_kc"], module.w_kc)
        self.assertIs(kw["cos_sin_cache"], module.rotary_emb.cos_sin_cache)
        self.assertIs(kw["layer"], module.attn_mqa)
        for name, tensor in tensors.items():
            self.assertIs(kw[name], tensor)

    def test_each_gate_term_keeps_the_stock_absorb(self):
        """Each term names a branch whose query or KV write the fused one would not
        match; a dropped term would hand the slot a shape it does not compute."""
        cases = {
            "fp8 W_UK": dict(
                module=_module(w_kc=torch.zeros(1, dtype=torch.float8_e4m3fn))
            ),
            "DeepGEMM absorb": dict(module=_module(use_deep_gemm_bmm=True)),
            "kv_b LoRA": dict(
                module=_module(
                    kv_b_proj=SimpleNamespace(
                        set_lora=True, lora_backend=SimpleNamespace(name="triton")
                    )
                )
            ),
            "RoPE outside the TRT-LLM FP8 route": dict(
                module=_module(_fuse_rope_for_trtllm_mla=lambda forward_batch: False)
            ),
            "CP overlap": dict(module=_module(), cp_overlap=True),
            "MLA DCP": dict(module=_module(dcp_size=2)),
            "llama-4 scaling": dict(module=_module(), llama_4_scaling=torch.ones(2)),
        }
        for name, case in cases.items():
            with self.subTest(name):
                out, slot, _ = self._call(**case)
                self.assertIsNone(out)
                slot.assert_not_called()
        with self.subTest("attention DCP"), get_parallel().override(attn_dcp_size=2):
            out, slot, _ = self._call(_module())
            self.assertIsNone(out)
            slot.assert_not_called()
        for name, change in (
            ("a routed layer", dict(plain=False)),
            (
                "a pool whose MLA door differs",
                dict(view=SimpleNamespace(supports_external_mla_kv_write=False)),
            ),
        ):
            with self.subTest(name):
                self.kv = SimpleNamespace(**{**vars(self.kv), **change})
                out, slot, _ = self._call(_module())
                self.assertIsNone(out)
                slot.assert_not_called()
                self.kv = SimpleNamespace(plain=True, view=self.pool, view_layer_id=0)


if __name__ == "__main__":
    unittest.main()
