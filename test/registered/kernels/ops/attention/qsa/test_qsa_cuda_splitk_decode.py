"""QSA split-K decode on CUDA: kernel vs a torch sparse-GQA reference, and the backend gate."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import qwen_sparse_attn_backend as backend
from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_decode_splitk_triton
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _torch_sparse_gqa_decode(
    q, k_cache, v_cache, req_to_token, row_req_pool_indices, indices, seq_lens, scale
):
    """Eager sparse GQA in fp32: selected positions in [0, seq_len) only."""
    rows, num_q_heads, _ = q.shape
    group = num_q_heads // k_cache.shape[1]
    out = torch.zeros_like(q)
    for r in range(rows):
        sel = indices[r].long()
        pos = sel[(sel >= 0) & (sel < int(seq_lens[r]))]
        if pos.numel() == 0:
            continue
        slots = req_to_token[int(row_req_pool_indices[r]), pos].long()
        k = k_cache[slots].float().repeat_interleave(group, dim=1)  # [S, qh, d]
        v = v_cache[slots].float().repeat_interleave(group, dim=1)
        w = torch.softmax(torch.einsum("hd,shd->hs", q[r].float(), k) * scale, dim=-1)
        out[r] = torch.einsum("hs,shd->hd", w, v).to(q.dtype)
    return out


def _case(rows, num_q_heads, num_kv_heads, head_dim, topk, seq_lens, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = torch.device("cuda")
    max_len = max(seq_lens)
    reqs = rows + 1
    pool = reqs * max_len + 64
    q = torch.randn(rows, num_q_heads, head_dim, generator=g, device=dev)
    k_cache = torch.randn(pool, num_kv_heads, head_dim, generator=g, device=dev)
    v_cache = torch.randn(pool, num_kv_heads, head_dim, generator=g, device=dev)
    # scattered pool slots per request, as after real allocation
    perm = torch.randperm(pool, generator=g, device=dev)[: reqs * max_len]
    req_to_token = perm.view(reqs, max_len).to(torch.int32).contiguous()
    row_req = torch.arange(1, rows + 1, dtype=torch.int32, device=dev)
    lens = torch.tensor(seq_lens, dtype=torch.int32, device=dev)
    indices = torch.full((rows, topk), -1, dtype=torch.int32, device=dev)
    for r, sl in enumerate(seq_lens):
        n = min(sl, topk)
        indices[r, :n] = torch.randperm(sl, generator=g, device=dev)[:n].to(torch.int32)
    # a few out-of-range entries past seq_len must be ignored
    indices[0, -1] = seq_lens[0] + 3
    return (
        q.bfloat16(),
        k_cache.bfloat16(),
        v_cache.bfloat16(),
        req_to_token,
        row_req,
        indices,
        lens,
        head_dim**-0.5,
    )


@unittest.skipUnless(torch.cuda.is_available() and not is_hip(), "CUDA only")
class TestQsaCudaSplitkDecode(CustomTestCase):
    def _check(self, *shape):
        args = _case(*shape)
        got = sparse_gqa_decode_splitk_triton(*args)
        ref = _torch_sparse_gqa_decode(*args)
        torch.testing.assert_close(got.float(), ref.float(), rtol=2e-2, atol=2e-2)

    def test_qwen4_tp2_shape(self):
        # 8 query heads, 1 KV head, head_dim 256, budget 2048: Qwen4-35B-A3B per rank at TP2
        self._check(5, 8, 1, 256, 2048, [1, 700, 2048, 3000, 9000])

    def test_short_and_empty_rows(self):
        self._check(3, 8, 2, 128, 256, [1, 5, 255])

    def test_large_batch(self):
        self._check(64, 8, 1, 256, 512, [300 + 37 * i for i in range(64)])

    def test_fixed_splits_are_batch_invariant(self):
        # Deterministic inference pins the split count: row 0 alone and inside
        # a 64-row batch must give the same bits.
        args = _case(64, 8, 1, 256, 2048, [1500 + 11 * i for i in range(64)])
        splits = backend._DETERMINISTIC_DECODE_SPLITS
        full = sparse_gqa_decode_splitk_triton(*args, num_splits=splits)
        one = sparse_gqa_decode_splitk_triton(
            *(a[:1] if torch.is_tensor(a) and a.shape[0] == 64 else a for a in args),
            num_splits=splits,
        )
        self.assertTrue(torch.equal(full[:1], one))


class TestQsaSplitkDecodeGate(CustomTestCase):
    def _gate(
        self,
        hip=False,
        capability=(8, 6),
        kv_dtype=torch.bfloat16,
        kv_shape=(4, 1, 256),
        kv_scales=None,
        cuda_env=True,
        device="cuda",
    ):
        with (
            mock.patch.object(backend, "is_hip", return_value=hip),
            mock.patch.object(backend, "_cuda_capability", return_value=capability),
            envs.SGLANG_QSA_CUDA_SPLITK_DECODE.override(cuda_env),
        ):
            return backend._use_splitk_decode(
                torch.device(device, 0),
                torch.empty(kv_shape, dtype=kv_dtype),
                kv_scales,
            )

    def test_cuda_sm8x_uses_splitk(self):
        for capability in ((8, 0), (8, 6), (8, 7), (8, 9)):
            self.assertTrue(self._gate(capability=capability))

    def test_cuda_other_archs_keep_their_paths(self):
        for capability in ((7, 5), (9, 0), (10, 0), (12, 0)):
            self.assertFalse(self._gate(capability=capability))

    def test_fp8_pool_needs_sm89(self):
        fp8 = torch.float8_e4m3fn
        self.assertFalse(self._gate(capability=(8, 0), kv_dtype=fp8))
        self.assertFalse(self._gate(capability=(8, 6), kv_dtype=fp8))
        self.assertTrue(self._gate(capability=(8, 9), kv_dtype=fp8))

    def test_scaled_and_hnd_pools_keep_their_paths(self):
        scales = (torch.ones(1), torch.ones(1))
        self.assertFalse(self._gate(kv_dtype=torch.uint8, kv_scales=scales))
        self.assertFalse(self._gate(kv_shape=(2, 1, 64, 256)))

    def test_cuda_env_off(self):
        self.assertFalse(self._gate(cuda_env=False))

    def test_non_cuda_device(self):
        self.assertFalse(self._gate(device="cpu"))

    def test_deterministic_inference_pins_the_split_count(self):
        fixed = backend._DETERMINISTIC_DECODE_SPLITS
        for det, hip, want in (
            (True, False, fixed),
            (False, False, None),
            (True, True, None),
        ):
            with (
                self.subTest(deterministic=det, hip=hip),
                mock.patch.object(backend, "is_hip", return_value=hip),
                mock.patch.object(
                    backend, "is_batch_invariant_mode_enabled", return_value=det
                ),
            ):
                self.assertEqual(backend._splitk_decode_num_splits(), want)

    def test_hip_ignores_the_cuda_switch(self):
        self.assertTrue(self._gate(hip=True, capability=(9, 4), cuda_env=False))


class TestQsaSplitkDecodeDispatch(CustomTestCase):
    """The backend's decode reaches the split-K kernel on SM8x (no GPU needed)."""

    class _PackedFallback(Exception):
        pass

    def _decode(
        self, kv_dtype=torch.bfloat16, deterministic=False, pool_shape=(1, 1, 256)
    ):
        """The split-K call's arguments; raises _PackedFallback on the fallback."""
        rows, heads, head_dim, topk = 2, 8, 256, 4
        q = mock.Mock(
            is_cuda=True,
            device=torch.device("cuda", 0),
            dtype=torch.bfloat16,
            shape=(rows, heads, head_dim),
        )
        q.contiguous.return_value = q
        pool = torch.zeros(pool_shape, dtype=kv_dtype)
        kv_layer = SimpleNamespace(key=lambda: pool, value=lambda: pool)
        metadata = SimpleNamespace(
            sequence_lengths=torch.tensor([3, 4]),
            row_req_pool_indices=torch.tensor([1, 2]),
            is_cuda_graph=False,
        )
        stub = SimpleNamespace(
            token_to_kv_pool=SimpleNamespace(
                layer_router=SimpleNamespace(read=lambda _: kv_layer)
            ),
            req_to_token_pool=SimpleNamespace(req_to_token=torch.zeros(3, 8)),
            _fp4_kv=lambda _: None,
            _resolve_metadata=lambda _: metadata,
            _expand_block_indices=lambda indices, _: indices,
        )
        out = torch.zeros(rows, heads, head_dim)
        with (
            mock.patch.object(backend, "is_hip", return_value=False),
            mock.patch.object(backend, "_cuda_capability", return_value=(8, 6)),
            mock.patch.object(backend, "_sm120_fp4_sparse_decode", return_value=False),
            mock.patch.object(
                backend, "_resolve_trtllm_sparse_decode", return_value=None
            ),
            mock.patch.object(
                backend, "_resolve_flydsl_sparse_decode", return_value=None
            ),
            mock.patch.object(backend, "_resolve_fa3_sparse_decode", return_value=None),
            mock.patch.object(
                backend, "is_batch_invariant_mode_enabled", return_value=deterministic
            ),
            mock.patch.object(backend.torch, "empty", side_effect=self._PackedFallback),
            mock.patch.object(
                backend, "sparse_gqa_decode_splitk_triton", return_value=out
            ) as splitk,
            envs.SGLANG_QSA_CUDA_SPLITK_DECODE.override(True),
        ):
            got = backend.QwenSparseAttnBackend._forward_paged_attention(
                stub,
                q,
                SimpleNamespace(layer_id=0, scaling=head_dim**-0.5),
                SimpleNamespace(),
                torch.zeros(rows, topk, dtype=torch.int32),
            )
        self.assertEqual(got.shape, (rows, heads * head_dim))
        splitk.assert_called_once()
        self.assertIs(splitk.call_args.args[1], pool)
        return splitk.call_args.kwargs

    def test_decode_runs_the_splitk_kernel(self):
        self.assertIsNone(self._decode()["num_splits"])

    def test_deterministic_decode_fixes_the_split_count(self):
        self.assertEqual(
            self._decode(deterministic=True)["num_splits"],
            backend._DETERMINISTIC_DECODE_SPLITS,
        )

    def test_fp8_pool_on_sm86_stays_on_the_packed_fallback(self):
        with self.assertRaises(self._PackedFallback):
            self._decode(kv_dtype=torch.float8_e4m3fn)

    def test_hnd_pool_does_not_reach_the_token_major_kernel(self):
        # [pages, heads, page_size, D], from SGLANG_USE_HND_KVCACHE
        with self.assertRaises(self._PackedFallback):
            self._decode(pool_shape=(1, 1, 64, 256))


if __name__ == "__main__":
    unittest.main()
