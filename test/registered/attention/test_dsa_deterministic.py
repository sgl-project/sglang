import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.quantization.dsa_quant_k_cache import quantize_k_cache
from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-large")
register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-large-amd")


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestDSADeterministic(CustomTestCase):
    def test_prefill_impl_does_not_switch_kernels(self):
        backend = SimpleNamespace(
            _is_in_breakable_cuda_graph=lambda: False,
            _is_in_tc_piecewise_cuda_graph=lambda: False,
            _get_device_sm=lambda: 100,
            _is_blackwell=lambda: True,
            supports_mha_one_shot=True,
            enable_auto_select_prefill_impl=True,
            dsa_kv_cache_store_fp8=True,
            token_to_kv_pool=SimpleNamespace(dtype=torch.float8_e4m3fn),
            hisparse_coordinator=None,
            use_mha=False,
            dsa_prefill_impl="flashmla_auto",
        )

        exec_stub = SimpleNamespace(
            features=SimpleNamespace(enable_return_indexer_topk=False)
        )
        with (
            patch(
                "sglang.srt.layers.attention.dsa_backend.get_exec",
                return_value=exec_stub,
            ),
            patch(
                "sglang.srt.layers.attention.dsa_backend.is_dsa_enable_prefill_cp",
                return_value=False,
            ),
            set_batch_invariant_mode(True),
        ):
            for mode, lens, extend_tokens in (
                (ForwardMode.EXTEND, [32], 32),
                (ForwardMode.EXTEND, [32, 4096], 2),
                (ForwardMode.MIXED, [32, 4096], 2),
            ):
                DeepseekSparseAttnBackend.set_dsa_prefill_impl(
                    backend,
                    SimpleNamespace(
                        forward_mode=mode,
                        seq_lens_cpu=torch.tensor(lens),
                        seq_lens_sum=sum(lens),
                        extend_num_tokens=extend_tokens,
                        get_max_chunk_capacity=lambda: 8192,
                    ),
                )
                self.assertFalse(backend.use_mha)
                self.assertEqual(backend.dsa_prefill_impl, "flashmla_sparse")

    def test_indexer_head_gate_batch_invariant(self):
        torch.manual_seed(0)
        indexer = SimpleNamespace(
            bf16_head_gate=False,
            n_heads=32,
            softmax_scale=128**-0.5,
            weights_proj=SimpleNamespace(
                weight=torch.randn(32, 5120, dtype=torch.bfloat16, device="cuda")
            ),
        )
        indexer._project_head_gates = MethodType(Indexer._project_head_gates, indexer)
        x = torch.randn(33, 5120, dtype=torch.bfloat16, device="cuda")
        q_scale = torch.randn(33, 32, 1, dtype=torch.float32, device="cuda")

        with set_batch_invariant_mode(True):
            self.assertTrue(
                torch.equal(
                    Indexer._project_and_scale_head_gates(indexer, x[:1]),
                    Indexer._project_and_scale_head_gates(indexer, x)[:1],
                )
            )
            self.assertTrue(
                torch.equal(
                    Indexer._get_logits_head_gate(indexer, x[:1], q_scale[:1]),
                    Indexer._get_logits_head_gate(indexer, x, q_scale)[:1],
                )
            )

    def test_topk_order_batch_invariant(self):
        from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2

        torch.manual_seed(0)
        scores = torch.randn(8, 2208, dtype=torch.float32, device="cuda")
        lengths = torch.full((8,), 2200, dtype=torch.int32, device="cuda")
        zeros = torch.zeros(8, dtype=torch.int32, device="cuda")
        page_table = torch.randperm(8 * 40, dtype=torch.int32, device="cuda").view(
            8, 40
        )

        def run(bs, mode):
            if mode == "ragged":
                return DSATopKBackend.SGL_KERNEL.topk_transform(
                    scores[:bs].clone(),
                    lengths[:bs],
                    2048,
                    TopkTransformMethod.RAGGED,
                    attn_metadata=None,
                    topk_indices_offset=zeros[:bs],
                )
            meta = SimpleNamespace(
                real_page_table=page_table[:bs],
                page_size=64,
                prefill_cp_sharded=False,
                topk_v2_plan=plan_topk_v2(lengths[:bs]),
                token_to_batch_idx=torch.arange(bs, dtype=torch.int32, device="cuda"),
            )
            return DSATopKBackend.SGL_KERNEL.topk_transform(
                scores[:bs].clone(),
                lengths[:bs],
                2048,
                TopkTransformMethod.PAGED,
                attn_metadata=meta,
                row_starts=zeros[:bs] if mode == "packed" else None,
            )

        with set_batch_invariant_mode(True):
            for mode in ("ragged", "paged", "packed"):
                ref = run(1, mode)
                for _ in range(4):
                    self.assertTrue(torch.equal(ref[0], run(8, mode)[0]))

    def test_flashmla_kv_decode_batch_invariant(self):
        if torch.cuda.get_device_capability()[0] < 9:
            self.skipTest("FlashMLA requires SM90+")
        from sglang.kernels.ops.attention.flash_mla_interface import (
            flash_mla_with_kvcache,
        )

        torch.manual_seed(0)
        backend = SimpleNamespace(
            flashmla_kv_num_q_heads=128,
            dsa_index_topk=2048,
            physical_page_size=64,
        )
        backend._call_get_mla_metadata = MethodType(
            DeepseekSparseAttnBackend._call_get_mla_metadata, backend
        )
        k_cache = quantize_k_cache(
            torch.randn(64, 64, 1, 576, dtype=torch.bfloat16, device="cuda") * 0.1,
            scale_ue8m0=False,
        )
        q = torch.randn(5, 1, 128, 576, dtype=torch.bfloat16, device="cuda") * 0.1
        indices = torch.full((5, 1, 2048), -1, dtype=torch.int32, device="cuda")
        indices[0, 0] = torch.arange(2048, dtype=torch.int32, device="cuda")
        indices[1:, 0, :32] = torch.arange(32, dtype=torch.int32, device="cuda")
        seqlens = torch.tensor([2048, 32, 32, 32, 32], dtype=torch.int32, device="cuda")
        block_table = torch.empty((5, 0), dtype=torch.int32, device="cuda")

        def run(bs):
            meta = DeepseekSparseAttnBackend._compute_flashmla_metadata(
                backend, seqlens[:bs], seq_len_q=1
            )
            return flash_mla_with_kvcache(
                q[:bs],
                k_cache,
                block_table[:bs],
                seqlens[:bs],
                512,
                meta.flashmla_metadata,
                meta.num_splits,
                is_fp8_kvcache=True,
                indices=indices[:bs],
                kv_format="V32",
            )[0]

        with set_batch_invariant_mode(True):
            self.assertTrue(torch.equal(run(1)[0], run(5)[0]))


if __name__ == "__main__":
    unittest.main()
