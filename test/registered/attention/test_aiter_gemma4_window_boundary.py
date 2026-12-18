"""Exercise the Gemma 4 window boundary through real AITER backend dispatch."""

import unittest
from itertools import accumulate
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention import aiter_backend
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "Requires ROCm")
class TestAiterGemma4WindowBoundary(unittest.TestCase):
    def test_backend_paths(self):
        self._check_backend_paths(torch.bfloat16)

    def test_fp8_kv_backend_paths(self):
        self._check_backend_paths(aiter_backend.fp8_dtype)

    def _check_backend_paths(self, kv_dtype):
        page, seq, dim = 32, 1056, 256
        qheads, kvheads = 32, 16
        distances = (1022, 1023, 1024)
        pages = seq // page
        opts = {"device": "cuda", "dtype": torch.bfloat16}
        block_table = torch.arange(3 * pages, device="cuda", dtype=torch.int32).view(
            3, pages
        )
        k = torch.zeros((3 * pages, page, kvheads, dim), **opts)
        v = torch.zeros_like(k)
        for i, distance in enumerate(distances):
            block, offset = divmod(seq - 1 - distance, page)
            k[i * pages + block, offset, :, 0] = 32
            v[i * pages + block, offset] = 1

        k, v = k.to(kv_dtype), v.to(kv_dtype)

        backend = aiter_backend.AiterAttnBackend.__new__(aiter_backend.AiterAttnBackend)
        backend.page_size = page
        backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                read=lambda _: SimpleNamespace(kv=lambda: (k, v))
            )
        )
        backend.use_mla = False
        backend.input_dtype = torch.bfloat16
        backend.kv_cache_dtype = kv_dtype
        backend.q_scale = backend.k_scale = backend.v_scale = torch.ones(
            1, device="cuda"
        )
        backend.kv_cache_is_vectorized_5d = False
        backend.use_triton_unified_attention = True
        backend.muse_reuse_extend_metadata = True
        backend.muse_verify_kernels = False
        backend._use_unified_verify = True
        backend._use_unified_draft_extend = True
        backend._build_unified_page_table_from_spec = lambda *_: (
            block_table,
            block_table,
        )
        layer = SimpleNamespace(
            sliding_window_size=1023,
            is_cross_attention=False,
            logit_cap=0.0,
            layer_id=0,
            tp_q_head_num=qheads,
            tp_k_head_num=kvheads,
            tp_v_head_num=kvheads,
            qk_head_dim=dim,
            v_head_dim=dim,
            scaling=dim**-0.5,
            k_scale=None,
            v_scale=None,
        )
        for mode, lengths, model_type in (
            (ForwardMode.EXTEND, (64, 64, 64), "gemma4"),
            (ForwardMode.DECODE, (1, 1, 1), "gemma4"),
            (ForwardMode.EXTEND, (64, 64, 64), "gemma4_unified"),
            (ForwardMode.DECODE, (1, 1, 1), "gemma4_unified"),
            (ForwardMode.EXTEND, (64, 64, 64), "gemma4_unified_text"),
            (ForwardMode.DECODE, (1, 1, 1), "gemma4_unified_text"),
            (ForwardMode.TARGET_VERIFY, (4, 4, 4), "gemma4_text"),
            (ForwardMode.DRAFT_EXTEND_V2, (1, 3, 2), "gemma4_assistant"),
        ):
            backend._unified_window_model_type = model_type
            bounds = list(accumulate(lengths, initial=0))
            max_q_len = max(lengths)
            q = torch.zeros((bounds[-1], qheads, dim), **opts)
            q[..., 0] = 32
            ends = torch.tensor(bounds[1:], device="cuda") - 1
            backend.forward_metadata = SimpleNamespace(
                kv_indices=block_table,
                swa_page_table=block_table,
                qo_indptr=torch.tensor(bounds, device="cuda", dtype=torch.int32),
                max_q_len=max_q_len,
                paged_kv_view=None,
                verify_seqused_k=None,
                verify_seqlen_k=None,
                batch_max_kv_len=seq,
                kv_indptr=torch.arange(4, dtype=torch.int32, device="cuda") * seq,
            )
            seq_len = seq - max_q_len if mode == ForwardMode.TARGET_VERIFY else seq
            batch = SimpleNamespace(
                batch_size=3,
                forward_mode=mode,
                _attn_output=None,
                attn_attend_prefix_cache=False,
                out_cache_loc=None,
                extend_prefix_lens_cpu=None,
                seq_lens=torch.full((3,), seq_len, device="cuda", dtype=torch.int64),
            )
            forward = (
                backend.forward_decode
                if mode == ForwardMode.DECODE
                else backend.forward_extend
            )
            for left, values in ((1023, (1, 1, 0)), (-1, (1, 1, 1))):
                with self.subTest(model_type=model_type, mode=mode, window=left):
                    layer.sliding_window_size = left
                    out = forward(q, None, None, layer, batch, save_kv_cache=False)
                    observed = out.reshape_as(q)[ends]
                    expected = torch.tensor(values, **opts).view(-1, 1, 1)
                    torch.testing.assert_close(
                        observed, expected.expand_as(observed), atol=0, rtol=0
                    )

    def test_muse_window_argument_is_unchanged(self):
        self.assertEqual(
            aiter_backend._unified_attention_left_window(2047, "muse_spark"),
            (2046, 0),
        )


if __name__ == "__main__":
    unittest.main()
