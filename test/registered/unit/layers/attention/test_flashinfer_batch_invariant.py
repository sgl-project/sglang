"""The gate that selects FlashInfer's batch-invariant attention under
deterministic inference, and the KV page table it plans over."""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import flashinfer_batch_invariant as gate
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_DECODE = "BatchDecodeWithPagedKVCacheWrapper"
_PAGED_PREFILL = "BatchPrefillWithPagedKVCacheWrapper"


def _cfg(**overrides):
    fields = dict(
        enable_deterministic_inference=True,
        model_path="Qwen/Qwen3-8B",
        attention_backend="flashinfer",
        prefill_attention_backend=None,
        decode_attention_backend=None,
        kv_cache_dtype="auto",
        speculative_algorithm=None,
        enable_mis=False,
        dllm_algorithm=None,
        enable_prefill_cp=False,
        attn_cp_size=1,
        dcp_size=1,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _model_config(**overrides):
    fields = dict(
        dtype=torch.bfloat16,
        head_dim=128,
        v_head_dim=128,
        is_generation=True,
        is_encoder_decoder=False,
        is_hybrid_swa=False,
        attention_chunk_size=None,
        hf_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"]),
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


class TestFlashInferBatchInvariantGate(CustomTestCase):
    def setUp(self):
        patcher = mock.patch.object(
            gate, "flashinfer_unsupported_reason", return_value=None
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def use(self, cfg=None, model_config=None, *, enabled=True, sm100=True):
        with envs.SGLANG_ENABLE_FLASHINFER_BATCH_INVARIANT_ATTENTION.override(enabled):
            with override_platform(is_sm100=sm100):
                return gate.use_flashinfer_batch_invariant_attention(
                    cfg or _cfg(), model_config or _model_config()
                )

    def resolve(self, cfg):
        with envs.SGLANG_ENABLE_FLASHINFER_BATCH_INVARIANT_ATTENTION.override(True):
            with override_platform(is_sm100=True):
                with mock.patch(
                    "sglang.srt.arg_groups.model_override_base.model_config_of",
                    return_value=_model_config(),
                ):
                    return gate.flashinfer_batch_invariant_attention_of(cfg)

    def test_on_for_a_covered_configuration(self):
        for head_dim in gate.SUPPORTED_HEAD_DIMS:
            with self.subTest(head_dim=head_dim):
                self.assertTrue(
                    self.use(
                        model_config=_model_config(
                            head_dim=head_dim, v_head_dim=head_dim
                        )
                    )
                )

    def test_on_by_default(self):
        self.assertTrue(envs.SGLANG_ENABLE_FLASHINFER_BATCH_INVARIANT_ATTENTION.get())

    def test_off_when_opted_out_or_not_deterministic(self):
        self.assertFalse(self.use(enabled=False))
        self.assertFalse(self.use(_cfg(enable_deterministic_inference=False)))

    def test_off_outside_the_covered_configurations(self):
        cases = {
            "arch": dict(sm100=False),
            "backend": dict(cfg=_cfg(attention_backend="triton")),
            "decode backend": dict(cfg=_cfg(decode_attention_backend="triton")),
            "fp8 kv": dict(cfg=_cfg(kv_cache_dtype="fp8_e4m3")),
            "fp4 kv": dict(cfg=_cfg(kv_cache_dtype="nvfp4")),
            "speculative": dict(cfg=_cfg(speculative_algorithm="EAGLE")),
            "multi-item scoring": dict(cfg=_cfg(enable_mis=True)),
            "dllm": dict(cfg=_cfg(dllm_algorithm="LowConfidence")),
            "prefill cp": dict(cfg=_cfg(enable_prefill_cp=True)),
            "attention cp": dict(cfg=_cfg(attn_cp_size=2)),
            "decode cp": dict(cfg=_cfg(dcp_size=2)),
            "fp16": dict(model_config=_model_config(dtype=torch.float16)),
            "head dim": dict(model_config=_model_config(head_dim=96, v_head_dim=96)),
            "v head dim": dict(model_config=_model_config(v_head_dim=64)),
            "embedding": dict(model_config=_model_config(is_generation=False)),
            "cross attention": dict(
                model_config=_model_config(is_encoder_decoder=True)
            ),
            "hybrid swa": dict(model_config=_model_config(is_hybrid_swa=True)),
            "chunked attention": dict(
                model_config=_model_config(attention_chunk_size=4096)
            ),
            "logits soft cap": dict(
                model_config=_model_config(
                    hf_config=SimpleNamespace(
                        architectures=["Gemma2ForCausalLM"],
                        attn_logit_softcapping=50.0,
                    )
                )
            ),
            "default logits soft cap": dict(
                model_config=_model_config(
                    hf_config=SimpleNamespace(architectures=["Grok1ModelForCausalLM"])
                )
            ),
        }
        for name, kwargs in cases.items():
            with self.subTest(name):
                self.assertFalse(self.use(**kwargs))

    def test_on_when_the_logits_soft_cap_is_disabled(self):
        for cap in (None, 0.0):
            with self.subTest(cap=cap):
                hf_config = SimpleNamespace(
                    architectures=["Qwen3ForCausalLM"], attn_logit_softcapping=cap
                )
                model_config = _model_config(hf_config=hf_config)
                self.assertTrue(self.use(model_config=model_config))

    def test_off_unless_prefill_and_decode_both_resolve_to_flashinfer(self):
        self.assertFalse(self.use(_cfg(attention_backend=None)))
        self.assertFalse(self.use(_cfg(decode_attention_backend="triton")))
        self.assertFalse(self.use(_cfg(prefill_attention_backend="triton")))
        self.assertTrue(self.use(_cfg(decode_attention_backend="flashinfer")))

    def test_resolved_configuration_decides(self):
        self.assertTrue(self.resolve(_cfg()))
        self.assertFalse(self.resolve(_cfg(enable_deterministic_inference=False)))
        self.assertFalse(self.resolve(_cfg(attention_backend="triton")))
        self.assertFalse(self.resolve(_cfg(model_path="instance://model")))

    def test_radix_cache_kept_for_the_gate_fails_startup_on_fixed_split(self):
        with envs.SGLANG_ENABLE_FLASHINFER_BATCH_INVARIANT_ATTENTION.override(True):
            with self.assertRaisesRegex(ValueError, "radix cache"):
                gate.check_radix_cache_for_fixed_split_attention(
                    radix_cache_enabled=True
                )
            gate.check_radix_cache_for_fixed_split_attention(radix_cache_enabled=False)
        with envs.SGLANG_ENABLE_FLASHINFER_BATCH_INVARIANT_ATTENTION.override(False):
            gate.check_radix_cache_for_fixed_split_attention(radix_cache_enabled=True)


class TestFlashInferCapability(CustomTestCase):
    def reason(self, capabilities):
        flashinfer = ModuleType("flashinfer")
        flashinfer.__version__ = "0.0.0"
        batch_invariant = None
        if capabilities is not None:
            batch_invariant = ModuleType("flashinfer.batch_invariant")
            for name, value in capabilities.items():
                setattr(batch_invariant, name, value)
            flashinfer.batch_invariant = batch_invariant
        # A None entry makes the import raise ImportError.
        modules = {
            "flashinfer": flashinfer,
            "flashinfer.batch_invariant": batch_invariant,
        }
        with mock.patch.dict(sys.modules, modules):
            with mock.patch.object(gate, "is_flashinfer_available", return_value=True):
                return gate.flashinfer_unsupported_reason.__wrapped__()

    def test_supported_with_both_paged_wrappers_under_cuda_graphs(self):
        self.assertIsNone(
            self.reason(dict(ATTENTION_CUDA_GRAPH_WRAPPERS=(_DECODE, _PAGED_PREFILL)))
        )

    def test_unsupported_without_the_capability_lists(self):
        cases = {
            "no module": None,
            "no lists": {},
            "decode only": dict(ATTENTION_CUDA_GRAPH_WRAPPERS=(_DECODE,)),
        }
        for name, capabilities in cases.items():
            with self.subTest(name):
                self.assertIn("0.0.0", self.reason(capabilities))

    def test_unsupported_without_flashinfer(self):
        with mock.patch.object(gate, "is_flashinfer_available", return_value=False):
            self.assertIsNotNone(gate.flashinfer_unsupported_reason.__wrapped__())


class TestPackKVPages(CustomTestCase):
    def test_page_table_of_a_batch(self):
        page_size = 4
        # Request rows hold token slots: position t sits at offset t % 4 of its page.
        req_to_token = torch.zeros((3, 16), dtype=torch.int32)
        pages = {0: [5, 2, 9], 2: [7, 3]}
        for row, row_pages in pages.items():
            for i, page in enumerate(row_pages):
                req_to_token[row, i * 4 : i * 4 + 4] = page * 4 + torch.arange(4)
        seq_lens = torch.tensor([9, 0, 8], dtype=torch.int32)
        req_pool_indices = torch.tensor([0, 1, 2], dtype=torch.int32)
        for seq_lens_cpu in (seq_lens, None):
            with self.subTest(host_lens=seq_lens_cpu is not None):
                kv_indptr, kv_indices, kv_indptr_cpu, last_page_len = (
                    gate.pack_kv_pages(
                        req_to_token,
                        req_pool_indices,
                        seq_lens,
                        seq_lens_cpu,
                        page_size,
                        torch.zeros(8, dtype=torch.int32),
                    )
                )
                self.assertEqual(kv_indptr.tolist(), [0, 3, 3, 5])
                self.assertEqual(kv_indptr_cpu.tolist(), [0, 3, 3, 5])
                self.assertEqual(kv_indices.tolist(), [5, 2, 9, 7, 3])
                self.assertEqual(last_page_len[0].item(), 1)
                self.assertEqual(last_page_len[2].item(), 4)

    def test_fills_a_given_index_buffer(self):
        req_to_token = (torch.arange(8, dtype=torch.int32) + 16).view(1, 8)
        kv_indices = torch.full((6,), -1, dtype=torch.int32)
        _, out, _, last_page_len = gate.pack_kv_pages(
            req_to_token,
            torch.tensor([0]),
            torch.tensor([6]),
            torch.tensor([6]),
            4,
            torch.zeros(2, dtype=torch.int32),
            kv_indices,
        )
        self.assertIs(out, kv_indices)
        self.assertEqual(kv_indices.tolist(), [4, 5, -1, -1, -1, -1])
        self.assertEqual(last_page_len.tolist(), [2])


if __name__ == "__main__":
    unittest.main()
