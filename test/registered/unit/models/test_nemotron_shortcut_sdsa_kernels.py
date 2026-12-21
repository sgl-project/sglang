"""SDSA sparse attention (indexer -> top-k page-table transform -> token-sparse
MQA on FlashInfer) vs a PyTorch reference of the indexer and attention."""

import math
import types
import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="extra-b", runner_config="4-gpu-b200")


def _has_sdsa() -> bool:
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10):
        return False
    try:
        import flashinfer.sdsa  # noqa: F401
    except ImportError:
        return False
    return True


def _has_cake() -> bool:
    if not _has_sdsa():
        return False
    from sglang.srt.layers.attention.sdsa_cake import cake_nvfp4_available

    return cake_nvfp4_available(
        torch.device("cuda"), head_dim=256, num_heads=16, index_topk=2048, page_size=64
    )


HEADS, HEAD_DIM, INDEX_DIM, TOPK, PAGE = 16, 256, 128, 2048, 64
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _dequant_e2m1(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """NVFP4 bytes [..., d / 2] (low nibble first) times their E4M3 scales
    [..., d / 16], as FP32 [..., d]."""
    lut = torch.tensor(_E2M1 + tuple(-x for x in _E2M1), device=packed.device)
    values = torch.stack([lut[(packed & 0xF).long()], lut[(packed >> 4).long()]], -1)
    values = values.flatten(-2).unflatten(-1, (scales.shape[-1], -1))
    return (values * scales.float().unsqueeze(-1)).flatten(-2)


def _unswizzle_v_scales(scales: torch.Tensor) -> torch.Tensor:
    """TRT-LLM's four-token interleaved V scales [pages, 1, page, n] to linear."""
    page, n = scales.shape[-2:]
    t = torch.arange(page, device=scales.device)[:, None]
    j = torch.arange(n, device=scales.device)[None, :]
    src = ((t // 4) * 4 + j // (n // 4)) * n + (j % (n // 4)) * 4 + t % 4
    return scales.flatten(-2)[..., src.flatten()].view(scales.shape)


@unittest.skipUnless(_has_sdsa(), "needs SM100 and FlashInfer >= 0.7.4 (sdsa)")
class TestSdsaSparseAttention(CustomTestCase):
    def setUp(self):
        from sglang.srt.layers.attention.sdsa_backend import SdsaAttnBackend, SdsaRows

        torch.manual_seed(0)
        self.rows_cls = SdsaRows
        # Request lengths around index_topk: below, at, just above and well above.
        self.lens = [1, 100, 2048, 2049, 3000]
        num_pages = sum(-(-n // PAGE) for n in self.lens) + 1
        slots = num_pages * PAGE
        self.k = torch.randn(slots, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        self.v = torch.randn(slots, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        self.index_k = torch.randn(
            slots, INDEX_DIM, device="cuda", dtype=torch.bfloat16
        )
        width = -(-max(self.lens) // PAGE) * PAGE
        # Whole pages per request in a shuffled order, slot 0's page unused.
        pages = (torch.randperm(num_pages - 1) + 1).tolist()
        # The batch's requests sit at shuffled rows of a larger pool.
        self.pool_rows = [5, 0, 3, 6, 1]
        self.req_to_token = torch.zeros(7, width, dtype=torch.int32, device="cuda")
        for row, n in zip(self.pool_rows, self.lens):
            own = torch.tensor([pages.pop() for _ in range(-(-n // PAGE))])
            toks = (own[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)[:n]
            self.req_to_token[row, :n] = toks.to(torch.int32)

        backend = SdsaAttnBackend.__new__(SdsaAttnBackend)
        backend.data_type = torch.bfloat16
        backend.kv_is_nvfp4 = False
        backend.index_is_nvfp4 = False
        backend.index_topk = TOPK
        backend.req_to_token = self.req_to_token
        backend.score_width = width
        backend.workspace_buffer = torch.zeros(
            256 << 20, dtype=torch.uint8, device="cuda"
        )
        # kv_layers reads the pool's layer router.
        backend.token_to_kv_pool = types.SimpleNamespace(
            layer_router=types.SimpleNamespace(
                read=lambda layer_id: types.SimpleNamespace(kv=lambda: (self.k, self.v))
            )
        )
        backend.index_pool = types.SimpleNamespace(
            get_index_k_buffer=lambda layer_id: self.index_k
        )
        self.backend = backend
        self.layer = types.SimpleNamespace(
            layer_id=0,
            tp_q_head_num=HEADS,
            head_dim=HEAD_DIM,
            scaling=1 / math.sqrt(HEAD_DIM),
        )

    def _reference(self, q, index_q, request, context_len):
        slots = self.req_to_token[self.pool_rows[request], :context_len].long()
        index_k = self.index_k
        if self.backend.index_is_nvfp4:
            index_q = _dequant_e2m1(
                *self.backend._index_queries(self.layer, index_q[None])
            )
            index_k = self.index_k_dequant
        scores = index_q.float() @ index_k[slots].float().T
        keep = slots[scores.flatten().topk(min(TOPK, context_len)).indices]
        if self.backend.data_type == torch.float8_e4m3fn or self.backend.kv_is_nvfp4:
            q = q.to(torch.float8_e4m3fn)
        attn = torch.softmax(
            q.float() @ self.k[keep].float().T / math.sqrt(HEAD_DIM), dim=-1
        )
        return attn @ self.v[keep].float()

    def _use_fp8_cache(self):
        self.k = self.k.to(torch.float8_e4m3fn)
        self.v = self.v.to(torch.float8_e4m3fn)
        self.backend.data_type = torch.float8_e4m3fn

    def _use_nvfp4_cache(self, launch_rows=2):
        """Quantize K/V to the pool's native NVFP4 pages; the reference attends
        to their dequantized values."""
        from flashinfer import nvfp4_quantize_paged_kv_cache

        from sglang.srt.layers.attention import sdsa_backend

        # One KV head: [slots, d] is already HND [pages, 1, page, d].
        paged = [x.view(-1, 1, PAGE, HEAD_DIM) for x in (self.k, self.v)]
        (k_fp4, v_fp4), (k_sf, v_sf), k_scale, v_scale = nvfp4_quantize_paged_kv_cache(
            *paged, kv_layout="HND"
        )
        self.k = (_dequant_e2m1(k_fp4, k_sf) * k_scale).view(-1, HEAD_DIM)
        self.v = (_dequant_e2m1(v_fp4, _unswizzle_v_scales(v_sf)) * v_scale).view(
            -1, HEAD_DIM
        )
        self.native_pages = (k_fp4, v_fp4, k_sf, v_sf)
        # The pool's layout: data [slots, 1, d / 2], scales [pages, 1, page, d / 16].
        native = (k_fp4.view(-1, 1, HEAD_DIM // 2), v_fp4.view(-1, 1, HEAD_DIM // 2))
        patcher = patch.object(
            sdsa_backend,
            "_trtllm_native_nvfp4_kv_buffer",
            lambda pool, layer_id: (*native, k_sf, v_sf),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        backend = self.backend
        backend.kv_is_nvfp4 = backend.is_nvfp4_kvcache = True
        backend.data_type = torch.float4_e2m1fn_x2
        backend.kv_cache_quant_method = types.SimpleNamespace(
            get_bmm_scales=lambda layer_id: (k_scale, v_scale)
        )
        # Few rows per conversion + attention launch, so launch boundaries are
        # crossed.
        backend.nvfp4_workspace = sdsa_backend._Nvfp4Workspace.allocate(
            converted_rows=launch_rows,
            attention_rows=launch_rows,
            top_k=TOPK,
            head_dim=HEAD_DIM,
            device="cuda",
        )

    def _use_nvfp4_index(self):
        """Write the index keys through the backend's NVFP4 store."""
        slots = self.index_k.shape[0]
        keys = torch.zeros(slots, INDEX_DIM // 2, dtype=torch.uint8, device="cuda")
        scales = torch.zeros(
            slots, INDEX_DIM // 16, dtype=torch.float8_e4m3fn, device="cuda"
        )
        self.backend.index_is_nvfp4 = True
        self.backend.index_pool = types.SimpleNamespace(
            get_index_k_buffer=lambda layer_id: keys,
            get_index_k_scale_buffer=lambda layer_id: scales,
        )
        self.backend._store_index_keys(
            self.layer, torch.arange(slots, device="cuda"), self.index_k
        )
        self.index_k_dequant = _dequant_e2m1(keys, scales)

    def _check(self, requests, context_lens, tol=2e-2, spans=None):
        rows = len(requests)
        q = torch.randn(rows, HEADS * HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        index_q = torch.randn(rows, INDEX_DIM, device="cuda", dtype=torch.bfloat16)
        sdsa_rows = self.rows_cls(
            requests=torch.tensor(requests, dtype=torch.int32, device="cuda"),
            context_lens=torch.tensor(context_lens, dtype=torch.int32, device="cuda"),
        )
        batch = types.SimpleNamespace(
            req_pool_indices=torch.tensor(self.pool_rows, device="cuda")
        )
        union = None if spans is None else self.backend._union_plan(spans=spans)
        out = self.backend._sparse_attention(
            q, self.layer, batch, index_q, sdsa_rows, union=union
        )
        self.assertEqual(out.dtype, torch.bfloat16)
        for i, (r, n) in enumerate(zip(requests, context_lens)):
            ref = self._reference(q[i].view(HEADS, HEAD_DIM), index_q[i], r, n)
            err = (out[i].float().view(HEADS, HEAD_DIM) - ref).norm() / ref.norm()
            self.assertLess(err.item(), tol, f"row {i} (request {r}, {n} keys)")

    def test_decode_rows(self):
        self._check(list(range(len(self.lens))), self.lens)

    def test_extend_rows_in_score_chunks(self):
        # Several causal rows per request; a tiny score budget forces one row
        # per chunk, so every chunk boundary is crossed.
        requests = [0, 2, 2, 3, 3, 4, 4, 4]
        context_lens = [1, 2047, 2048, 2048, 2049, 1, 2500, 3000]
        with patch("sglang.srt.layers.attention.sdsa_backend._SCORE_CHUNK_BYTES", 1):
            self._check(requests, context_lens)

    def test_fp8_kv_cache(self):
        # The query is cast to the cache's E4M3; the output stays BF16. The
        # kernel also rounds the probabilities to E4M3, hence the wider bound.
        self._use_fp8_cache()
        self._check(list(range(len(self.lens))), self.lens, tol=5e-2)

    def test_nvfp4_kv_cache(self):
        # The gather rounds the dequantized K/V to E4M3, hence the wider bound.
        self._use_nvfp4_cache()
        self._check(list(range(len(self.lens))), self.lens, tol=8e-2)
        requests = [0, 2, 3, 3, 4, 4, 4]
        context_lens = [1, 2048, 2048, 2049, 1, 2500, 3000]
        with patch("sglang.srt.layers.attention.sdsa_backend._SCORE_CHUNK_BYTES", 1):
            self._check(requests, context_lens, tol=8e-2)

    @unittest.skipUnless(_has_cake(), "needs SM103, CUDA 13.4 and FlashInfer's Cake")
    def test_nvfp4_kv_cache_cake(self):
        # Cake attends the fused pages directly: no conversion to FP8 first.
        from sglang.srt.layers.attention import sdsa_backend

        self._use_nvfp4_cache()
        k_fp4, v_fp4, k_sf, v_sf = self.native_pages
        pages = k_fp4.numel() // (PAGE * HEAD_DIM // 2)
        fused = torch.empty(pages, 2, PAGE, 144, dtype=torch.uint8, device="cuda")
        for side, (data, scales) in enumerate(((k_fp4, k_sf), (v_fp4, v_sf))):
            # A side is its 64 tokens' data, then their scales.
            flat = fused[:, side].view(pages, -1)
            flat[:, : PAGE * 128] = data.reshape(pages, -1)
            flat[:, PAGE * 128 :] = scales.view(torch.uint8).reshape(pages, -1)
        backend = self.backend
        backend.cake = True
        backend.cake_state = sdsa_backend._CakeState(
            block_table=torch.arange(pages, dtype=torch.int32, device="cuda")[None],
            workspace=torch.zeros(192 << 20, dtype=torch.uint8, device="cuda"),
        )
        backend.token_to_kv_pool = types.SimpleNamespace(
            layer_router=types.SimpleNamespace(
                read=lambda layer_id: types.SimpleNamespace(
                    view=types.SimpleNamespace(page_buffer=[fused], start_layer=0),
                    view_layer_id=0,
                )
            )
        )
        self._check(list(range(len(self.lens))), self.lens, tol=8e-2)
        requests = [0, 2, 2, 3, 3, 4, 4, 4]
        context_lens = [1, 2047, 2048, 2048, 2049, 1, 2500, 3000]
        with patch("sglang.srt.layers.attention.sdsa_backend._SCORE_CHUNK_BYTES", 1):
            self._check(requests, context_lens, tol=8e-2)

    def test_nvfp4_kv_cache_extend_groups(self):
        # Causal extend rows of every request. Groups of up to 2 rows and room
        # for 2 top-k rows split groups and launches; a request's last group of
        # one row past index_topk keys takes the union (not dense) conversion.
        self._use_nvfp4_cache(launch_rows=2)
        spans = [(0, 1, 1), (1, 2, 99), (3, 3, 2046), (6, 2, 2048), (8, 3, 2998)]
        requests = [r for r, (_, n, _) in enumerate(spans) for _ in range(n)]
        context_lens = [k + j for _, n, k in spans for j in range(n)]
        self._check(requests, context_lens, tol=8e-2, spans=spans)
        # Score chunks of 3 rows clip groups at chunk boundaries.
        width = self.backend.score_width
        with patch(
            "sglang.srt.layers.attention.sdsa_backend._SCORE_CHUNK_BYTES",
            3 * 4 * width,
        ):
            self._check(requests, context_lens, tol=8e-2, spans=spans)

    def test_nvfp4_index_keys(self):
        self._use_nvfp4_index()
        self._check(list(range(len(self.lens))), self.lens)
        self._use_nvfp4_cache(launch_rows=32)
        self._check(list(range(len(self.lens))), self.lens, tol=8e-2)


@unittest.skipUnless(_has_sdsa(), "needs SM100 and FlashInfer >= 0.7.4 (sdsa)")
class TestNvfp4FusedPageStore(CustomTestCase):
    def test_store_matches_flat_layout(self):
        """Writing K/V into the fused page layout puts every byte where the flat
        layout puts it (data rows and native scales, K linear and V swizzled)."""
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            NVFP4KVCacheMethod,
        )

        torch.manual_seed(0)
        pages = 4
        buffers = {}
        for fused in (False, True):
            method = NVFP4KVCacheMethod(
                num_layers=1, device="cuda", page_size=PAGE, native_scale_layout=True
            )
            method.configure_attention_backends("trtllm_mha", "trtllm_mha")
            method.fused_page_layout = fused
            buffers[fused] = (
                method,
                method.create_buffers(pages * PAGE, 1, HEAD_DIM, 1, "cuda"),
            )
        loc = torch.tensor([3, 64, 65, 130, 255, 70], dtype=torch.int64, device="cuda")
        cache_k = torch.randn(
            len(loc), 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16
        )
        cache_v = torch.randn_like(cache_k)
        for method, buf in buffers.values():
            method.quantize_and_store(
                buf["k_buffer"][0],
                buf["v_buffer"][0],
                None,
                None,
                loc,
                cache_k,
                cache_v,
                k_scale=method.k_scales_gpu,
                v_scale=method.v_scales_gpu,
                native_k_scale_buffer=buf["native_k_scale_buffer"][0],
                native_v_scale_buffer=buf["native_v_scale_buffer"][0],
            )
        flat, fused = buffers[False][1], buffers[True][1]
        for name, width in (
            ("k_buffer", 128),
            ("v_buffer", 128),
            ("native_k_scale_buffer", 16),
            ("native_v_scale_buffer", 16),
        ):
            expected = flat[name][0].view(torch.uint8).view(pages, 1, PAGE, width)
            self.assertTrue(
                torch.equal(fused[name][0].view(torch.uint8), expected), name
            )


if __name__ == "__main__":
    unittest.main()
