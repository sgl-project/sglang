"""GPU unit tests wiring HiSparseGlobalLRUBuffer into QwenSparseAttnBackend / QSATokenToKVPool."""

from __future__ import annotations

import unittest
from itertools import product
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.mem_cache.hisparse_global_lru import HiSparseGlobalLRUBuffer
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-small")

_PAGE = 64
_RATIO = 4
_LAYERS = [3, 7, 11, 15]


def _make_qsa_pool(
    *,
    dtype: torch.dtype = torch.bfloat16,
    num_device_pages: int = 16,
    layers: list[int] = _LAYERS,
    head_num: int = 2,
    head_dim: int = 256,
    qsa_token_topk: int = 64,
    qsa_indexer_dtype: torch.dtype = torch.float8_e4m3fn,
) -> QSATokenToKVPool:
    return QSATokenToKVPool(
        size=_PAGE * num_device_pages,
        dtype=dtype,
        page_size=_PAGE,
        head_num=head_num,
        head_dim=head_dim,
        full_attention_layer_ids=layers,
        start_layer=0,
        device="cuda",
        mamba_pool=None,
        qsa_index_kv_heads=1,
        qsa_index_head_dim=128,
        qsa_compress_ratio=_RATIO,
        qsa_token_topk=qsa_token_topk,
        num_request_slots=8,
        qsa_indexer_dtype=qsa_indexer_dtype,
        # Device and 2x host pools each reserve one padding page.
        qsa_index_buf_size=_PAGE * (3 * num_device_pages + 2),
    )


def _make_host_pool(
    qsa_pool: QSATokenToKVPool, *, layout: str = "layer_first", ratio: float = 2.0
) -> MHATokenToKVPoolHost:
    full_pool = qsa_pool.full_kv_pool
    return MHATokenToKVPoolHost(
        full_pool.get_device_pool_infos()[0].buffer_info,
        ratio,
        0,
        _PAGE,
        layout,
        device_capacity_tokens=full_pool.size,
        start_layer=full_pool.start_layer,
        end_layer=full_pool.end_layer,
        write_back_staging=None,
    )


def _make_backend(
    qsa_pool: QSATokenToKVPool,
    req_pool: ReqToTokenPool,
    *,
    hisparse_buffer=None,
) -> QwenSparseAttnBackend:
    hf_config = SimpleNamespace(
        indexer_compress_ratio=qsa_pool.qsa_compress_ratio,
        qsa_token_topk=qsa_pool.qsa_token_topk,
    )
    runner = SimpleNamespace(
        token_to_kv_pool=qsa_pool,
        req_to_token_pool=req_pool,
        device="cuda",
        is_draft_worker=False,
        model_config=SimpleNamespace(hf_text_config=hf_config, hf_config=hf_config),
    )
    backend = QwenSparseAttnBackend(runner)
    if hisparse_buffer is not None:
        backend.attach_hisparse_buffer(hisparse_buffer)
    return backend


def _make_decode_batch(
    *,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    out_cache_loc: torch.Tensor,
):
    bs = int(req_pool_indices.numel())
    return SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        batch_size=bs,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens.detach().cpu(),
        out_cache_loc=out_cache_loc,
        positions=(seq_lens - 1).to(torch.int64),
        mrope_positions=None,
        extend_seq_lens=None,
        extend_seq_lens_cpu=None,
        spec_info=None,
        attn_cp_metadata=None,
        num_padding=0,
    )


class TestQSAHiSparseGlobalLRU(CustomTestCase):
    def setUp(self):
        if not is_cuda():
            self.skipTest("QSA HiSparseGlobalLRUBuffer tests require CUDA.")
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def test_qsa_preserve_index_and_indexer_page_table_across_demoted_pages(self):
        pool = _make_qsa_pool()
        req_pool = ReqToTokenPool(
            size=4, row_width=512, device="cuda", enable_memory_saver=False
        )
        host_pool = _make_host_pool(pool, layout="layer_first")
        self.addCleanup(host_pool.destroy)

        pool_slots = torch.arange(512, 640, dtype=torch.int32, device="cuda")
        cache = HiSparseGlobalLRUBuffer(
            req_to_token_pool=req_pool,
            token_to_kv_pool=pool,
            top_k=64,
            pool_slots=pool_slots,
            max_host_slots=host_pool.size,
            device="cuda",
        )
        cache.attach_host_pool(host_pool)

        # Populate 4 device pages (256 tokens = 64 compressed blocks) in index pool.
        dev_pages = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device="cuda")
        dev_tokens = (
            dev_pages[:, None] * _PAGE + torch.arange(_PAGE, device="cuda")
        ).reshape(-1)
        cps = pool.qsa_compressed_page_size
        gen = torch.Generator(device="cuda").manual_seed(11)
        expected_idx = []
        for l_idx in range(len(_LAYERS)):
            buf = pool.qsa_compressed_k_buffer_pool[l_idx]
            rows = (
                dev_pages[:, None] * cps + torch.arange(cps, device="cuda")
            ).reshape(-1)
            vals = torch.randn((rows.numel(), 1, 128), device="cuda", generator=gen).to(
                buf.dtype
            )
            buf.view(torch.uint8)[rows] = vals.view(torch.uint8)
            expected_idx.append(vals)

        # Include the last host page in the demotion and keep page 4 resident.
        demote_dev = dev_tokens[: 3 * _PAGE]
        last_host_page = host_pool.size // _PAGE - 1
        host_pages = torch.tensor(
            [5, 8, last_host_page], dtype=torch.int64, device="cuda"
        )
        demote_host = (
            host_pages[:, None] * _PAGE + torch.arange(_PAGE, device="cuda")
        ).reshape(-1)
        cache.preserve_index(demote_dev, demote_host)

        req_pool.req_to_token[1, : 4 * _PAGE] = -1
        req_pool.req_to_token[1, 3 * _PAGE : 4 * _PAGE] = dev_tokens[3 * _PAGE :]
        cache.host_locs[1, : 3 * _PAGE] = demote_host
        cache.protected_lens[1] = 4 * _PAGE

        table = cache.indexer_page_table(
            req_pool_indices=torch.tensor([1], device="cuda"), num_pages=4
        )
        expected_pages = [
            cache.base_pages + 5,
            cache.base_pages + 8,
            pool.qsa_index_pages - 1,
            4,
        ]
        self.assertEqual(table[0].tolist(), expected_pages)

        # Verify compressed-K bytes at every expanded host page match original.
        for l_idx in range(len(_LAYERS)):
            buf = pool.qsa_compressed_k_buffer_pool[l_idx]
            for p_i, dst_page in enumerate(expected_pages[:3]):
                got = buf[dst_page * cps : (dst_page + 1) * cps]
                exp = expected_idx[l_idx][p_i * cps : (p_i + 1) * cps]
                torch.testing.assert_close(got.view(torch.uint8), exp.view(torch.uint8))

    def test_qsa_mha_host_pool_layouts_and_shared_prefix_dedup_bf16_and_fp8(self):
        for layout in ("layer_first", "page_first"):
            for dtype in (torch.bfloat16, torch.float8_e4m3fn):
                with self.subTest(layout=layout, dtype=dtype):
                    pool = _make_qsa_pool(dtype=dtype, layers=_LAYERS)
                    req_pool = ReqToTokenPool(
                        size=4, row_width=512, device="cuda", enable_memory_saver=False
                    )
                    host_pool = _make_host_pool(pool, layout=layout)
                    try:
                        pool_slots = torch.arange(
                            512, 640, dtype=torch.int32, device="cuda"
                        )
                        cache = HiSparseGlobalLRUBuffer(
                            req_to_token_pool=req_pool,
                            token_to_kv_pool=pool,
                            top_k=64,
                            pool_slots=pool_slots,
                            max_host_slots=host_pool.size,
                            device="cuda",
                        )
                        cache.attach_host_pool(host_pool)
                        cache.prepare_decode_rows(2)

                        host_tokens = torch.arange(
                            _PAGE, _PAGE + 256, dtype=torch.int64, device="cuda"
                        )
                        gen = torch.Generator(device="cuda").manual_seed(29)
                        exp_k, exp_v = [], []
                        for l_idx in range(len(_LAYERS)):
                            k_vals = torch.randint(
                                256,
                                (256, 2, 256 * pool.dtype.itemsize),
                                dtype=torch.uint8,
                                device="cuda",
                                generator=gen,
                            ).view(pool.dtype)
                            v_vals = torch.randint(
                                256,
                                (256, 2, 256 * pool.dtype.itemsize),
                                dtype=torch.uint8,
                                device="cuda",
                                generator=gen,
                            ).view(pool.dtype)
                            host_dtype = host_pool.k_data_refs[l_idx].dtype
                            host_pool.k_data_refs[l_idx][host_tokens.cpu()] = (
                                k_vals.view(host_dtype).cpu()
                            )
                            host_pool.v_data_refs[l_idx][host_tokens.cpu()] = (
                                v_vals.view(host_dtype).cpu()
                            )
                            exp_k.append(k_vals)
                            exp_v.append(v_vals)

                        for rid in (1, 2):
                            req_pool.req_to_token[rid, :256] = -1
                            cache.host_locs[rid, :256] = host_tokens

                        req_ids = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
                        seq_lens = torch.full(
                            (2,), 256, dtype=torch.int32, device="cuda"
                        )
                        sel = (
                            torch.arange(64, dtype=torch.int32, device="cuda")
                            .unsqueeze(0)
                            .expand(2, -1)
                            .contiguous()
                        )
                        for l_idx, layer_id in enumerate(_LAYERS):
                            locs = cache.swap_in_selected_pages(
                                req_ids, seq_lens, sel, layer_id
                            )
                            torch.cuda.synchronize()
                            # Shared prefix deduplicates to 64 misses (not 128).
                            self.assertEqual(int(cache.miss_count.item()), 64)
                            self.assertTrue(torch.equal(locs[0], locs[1]))
                            k_buf, v_buf = cache.decode_kv_buffers(layer_id)
                            self.assertEqual(k_buf.dtype, dtype)
                            self.assertEqual(v_buf.dtype, dtype)
                            torch.testing.assert_close(
                                k_buf.view(torch.uint8)[locs[0].long()],
                                exp_k[l_idx][:64].view(torch.uint8),
                            )
                            torch.testing.assert_close(
                                v_buf.view(torch.uint8)[locs[0].long()],
                                exp_v[l_idx][:64].view(torch.uint8),
                            )
                            # Repeat selection hits with 0 misses.
                            locs2 = cache.swap_in_selected_pages(
                                req_ids, seq_lens, sel, layer_id
                            )
                            torch.cuda.synchronize()
                            self.assertEqual(int(cache.miss_count.item()), 0)
                            self.assertTrue(torch.equal(locs2, locs))
                    finally:
                        host_pool.destroy()

    def test_qsa_backend_forward_decode_parity_per_layer_and_unified(self):
        layers = [3, 7]
        head_num = 2
        head_dim = 256
        num_q_heads = 24
        topk = 64
        ctx_len = 256

        for unified, dtype in product(
            (False, True), (torch.bfloat16, torch.float8_e4m3fn)
        ):
            with self.subTest(unified=unified, dtype=dtype):
                # Reference all-resident QSA backend vs demoted-host HiSparse backend.
                ref_pool = _make_qsa_pool(
                    layers=layers,
                    dtype=dtype,
                    head_num=head_num,
                    head_dim=head_dim,
                    qsa_token_topk=topk,
                )
                ref_reqs = ReqToTokenPool(
                    size=4, row_width=512, device="cuda", enable_memory_saver=False
                )
                ref_backend = _make_backend(ref_pool, ref_reqs)

                hi_pool = _make_qsa_pool(
                    layers=layers,
                    dtype=dtype,
                    head_num=head_num,
                    head_dim=head_dim,
                    qsa_token_topk=topk,
                )
                hi_reqs = ReqToTokenPool(
                    size=4, row_width=512, device="cuda", enable_memory_saver=False
                )
                host_pool = _make_host_pool(hi_pool, layout="page_first")
                try:
                    if unified:
                        unified_k = torch.zeros(
                            (256, head_num, head_dim),
                            dtype=hi_pool.full_kv_pool.store_dtype,
                            device="cuda",
                        )
                        unified_v = torch.zeros_like(unified_k)
                        pool_slots = torch.arange(256, dtype=torch.int32, device="cuda")
                        unified_pair = (unified_k, unified_v)
                    else:
                        pool_slots = torch.arange(
                            512, 768, dtype=torch.int32, device="cuda"
                        )
                        unified_pair = None

                    cache = HiSparseGlobalLRUBuffer(
                        req_to_token_pool=hi_reqs,
                        token_to_kv_pool=hi_pool,
                        top_k=topk,
                        pool_slots=pool_slots,
                        max_host_slots=host_pool.size,
                        device="cuda",
                        unified_cross_layer_pool=unified_pair,
                    )
                    cache.attach_host_pool(host_pool)
                    hi_backend = _make_backend(hi_pool, hi_reqs, hisparse_buffer=cache)

                    # Seed identical K/V history for 2 requests (256 tokens = 4 pages).
                    gen = torch.Generator(device="cuda").manual_seed(42)
                    dev_slots = torch.arange(
                        _PAGE, _PAGE + ctx_len, dtype=torch.int32, device="cuda"
                    )
                    host_slots = torch.arange(
                        2 * _PAGE, 2 * _PAGE + ctx_len, dtype=torch.int64, device="cuda"
                    )
                    for l_idx in range(len(layers)):
                        k_hist, v_hist = (
                            torch.randn(
                                (2, ctx_len, head_num, head_dim),
                                dtype=torch.bfloat16,
                                device="cuda",
                                generator=gen,
                            )
                            .to(dtype)
                            .view(ref_pool.full_kv_pool.store_dtype)
                        )
                        ref_pool.full_kv_pool.k_buffer[l_idx][dev_slots.long()] = k_hist
                        ref_pool.full_kv_pool.v_buffer[l_idx][dev_slots.long()] = v_hist
                        # On hi_pool: only last page [192..255] stays resident on GPU;
                        # [0..191] live solely in pinned host DRAM.
                        hi_pool.full_kv_pool.k_buffer[l_idx][dev_slots[192:].long()] = (
                            k_hist[192:]
                        )
                        hi_pool.full_kv_pool.v_buffer[l_idx][dev_slots[192:].long()] = (
                            v_hist[192:]
                        )
                        host_pool.k_data_refs[l_idx][host_slots.cpu()] = k_hist.cpu()
                        host_pool.v_data_refs[l_idx][host_slots.cpu()] = v_hist.cpu()

                    for rid in (1, 2):
                        ref_reqs.req_to_token[rid, :ctx_len] = dev_slots
                        hi_reqs.req_to_token[rid, :192] = -1
                        hi_reqs.req_to_token[rid, 192:ctx_len] = dev_slots[192:]
                        cache.host_locs[rid, :192] = host_slots[:192]
                        cache.protected_lens[rid] = ctx_len

                    req_ids = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
                    seq_lens = torch.full(
                        (2,), ctx_len, dtype=torch.int32, device="cuda"
                    )
                    out_loc = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
                    fb_ref = _make_decode_batch(
                        req_pool_indices=req_ids,
                        seq_lens=seq_lens,
                        out_cache_loc=out_loc,
                    )
                    fb_hi = _make_decode_batch(
                        req_pool_indices=req_ids,
                        seq_lens=seq_lens,
                        out_cache_loc=out_loc,
                    )
                    ref_backend.init_forward_metadata(fb_ref)
                    hi_backend.init_forward_metadata(fb_hi)

                    # Indexer page table must map demoted pages to expanded index pages.
                    self.assertEqual(
                        hi_backend.forward_metadata.indexer_metadata.decode_page_table[
                            0
                        ].tolist()[:4],
                        [
                            cache.base_pages + 2,
                            cache.base_pages + 3,
                            cache.base_pages + 4,
                            4,
                        ],
                    )

                    # Select 48 demoted host tokens + 16 resident GPU tokens.
                    sel = (
                        torch.cat(
                            [
                                torch.arange(0, 48, dtype=torch.int32, device="cuda"),
                                torch.arange(
                                    200, 216, dtype=torch.int32, device="cuda"
                                ),
                            ]
                        )
                        .unsqueeze(0)
                        .expand(2, -1)
                        .contiguous()
                    )
                    q = torch.randn(
                        (2, num_q_heads, head_dim),
                        dtype=torch.bfloat16,
                        device="cuda",
                        generator=gen,
                    )
                    for layer_id in layers:
                        layer = SimpleNamespace(
                            layer_id=layer_id,
                            tp_q_head_num=num_q_heads,
                            head_dim=head_dim,
                            scaling=head_dim**-0.5,
                        )
                        out_ref = ref_backend.forward_decode(
                            q,
                            None,
                            None,
                            layer,
                            fb_ref,
                            save_kv_cache=False,
                            topk_indices=sel,
                        )
                        out_hi = hi_backend.forward_decode(
                            q,
                            None,
                            None,
                            layer,
                            fb_hi,
                            save_kv_cache=False,
                            topk_indices=sel,
                        )
                        torch.cuda.synchronize()
                        k_buf, v_buf = cache.decode_kv_buffers(layer_id)
                        self.assertEqual(k_buf.dtype, dtype)
                        self.assertEqual(v_buf.dtype, dtype)
                        torch.testing.assert_close(
                            out_hi, out_ref, atol=1e-3, rtol=1e-3
                        )
                        # Repeat step: host tokens hit in global LRU.
                        out_hi_2 = hi_backend.forward_decode(
                            q,
                            None,
                            None,
                            layer,
                            fb_hi,
                            save_kv_cache=False,
                            topk_indices=sel,
                        )
                        torch.cuda.synchronize()
                        if not unified:
                            self.assertEqual(int(cache.miss_count.item()), 0)
                        torch.testing.assert_close(
                            out_hi_2, out_ref, atol=1e-3, rtol=1e-3
                        )
                finally:
                    host_pool.destroy()

    def test_qsa_backend_cuda_graph_capture_and_replay_with_hisparse_global_lru(self):
        layers = [3]
        head_num = 2
        head_dim = 256
        num_q_heads = 24
        topk = 64
        ctx_len = 256

        ref_pool = _make_qsa_pool(
            layers=layers, head_num=head_num, head_dim=head_dim, qsa_token_topk=topk
        )
        ref_reqs = ReqToTokenPool(
            size=4, row_width=512, device="cuda", enable_memory_saver=False
        )
        ref_backend = _make_backend(ref_pool, ref_reqs)

        hi_pool = _make_qsa_pool(
            layers=layers, head_num=head_num, head_dim=head_dim, qsa_token_topk=topk
        )
        hi_reqs = ReqToTokenPool(
            size=4, row_width=512, device="cuda", enable_memory_saver=False
        )
        host_pool = _make_host_pool(hi_pool, layout="layer_first")
        self.addCleanup(host_pool.destroy)

        pool_slots = torch.arange(512, 768, dtype=torch.int32, device="cuda")
        cache = HiSparseGlobalLRUBuffer(
            req_to_token_pool=hi_reqs,
            token_to_kv_pool=hi_pool,
            top_k=topk,
            pool_slots=pool_slots,
            max_host_slots=host_pool.size,
            device="cuda",
        )
        cache.attach_host_pool(host_pool)
        hi_backend = _make_backend(hi_pool, hi_reqs, hisparse_buffer=cache)
        hi_backend.init_cuda_graph_state(max_bs=2, max_num_tokens=2)

        gen = torch.Generator(device="cuda").manual_seed(73)
        dev_slots = torch.arange(
            _PAGE, _PAGE + ctx_len, dtype=torch.int32, device="cuda"
        )
        host_slots = torch.arange(
            2 * _PAGE, 2 * _PAGE + ctx_len, dtype=torch.int64, device="cuda"
        )
        k_hist = torch.randn(
            (ctx_len, head_num, head_dim),
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )
        v_hist = torch.randn(
            (ctx_len, head_num, head_dim),
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )
        ref_pool.full_kv_pool.k_buffer[0][dev_slots.long()] = k_hist
        ref_pool.full_kv_pool.v_buffer[0][dev_slots.long()] = v_hist
        host_pool.k_data_refs[0][host_slots.cpu()] = k_hist.cpu()
        host_pool.v_data_refs[0][host_slots.cpu()] = v_hist.cpu()

        for rid in (1, 2):
            ref_reqs.req_to_token[rid, :ctx_len] = dev_slots
            hi_reqs.req_to_token[rid, :ctx_len] = -1
            cache.host_locs[rid, :ctx_len] = host_slots
            cache.protected_lens[rid] = ctx_len

        req_ids = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
        seq_lens = torch.full((2,), ctx_len, dtype=torch.int32, device="cuda")
        out_loc = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
        fb = _make_decode_batch(
            req_pool_indices=req_ids, seq_lens=seq_lens, out_cache_loc=out_loc
        )
        q_buf = torch.randn(
            (2, num_q_heads, head_dim),
            dtype=torch.bfloat16,
            device="cuda",
            generator=gen,
        )
        sel_buf = (
            torch.arange(0, topk, dtype=torch.int32, device="cuda")
            .unsqueeze(0)
            .expand(2, -1)
            .contiguous()
        )
        layer = SimpleNamespace(
            layer_id=3,
            tp_q_head_num=num_q_heads,
            head_dim=head_dim,
            scaling=head_dim**-0.5,
        )

        # Capture decode forward inside a real CUDA Graph.
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            hi_backend._capture_cuda_graph_metadata(
                bs=2,
                num_tokens=2,
                req_pool_indices=req_ids,
                seq_lens=seq_lens,
                forward_mode=ForwardMode.DECODE,
                spec_info=None,
            )
            hi_backend._refresh_hisparse_replay_metadata(
                hi_backend.forward_metadata,
                bs=2,
                forward_mode=ForwardMode.DECODE,
                spec_info=None,
            )
            # Warm up Triton / FlashAttention JIT before capture.
            _ = hi_backend.forward_decode(
                q_buf, None, None, layer, fb, save_kv_cache=False, topk_indices=sel_buf
            )
        stream.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            graph_out = hi_backend.forward_decode(
                q_buf, None, None, layer, fb, save_kv_cache=False, topk_indices=sel_buf
            )
        torch.cuda.synchronize()

        # Replay across 3 waves: hit [0..63], miss [64..127], hit [64..127].
        ref_backend.init_forward_metadata(fb)
        for start, expected_misses in ((0, 0), (64, 64), (64, 0)):
            sel_buf.copy_(
                torch.arange(start, start + topk, dtype=torch.int32, device="cuda")
                .unsqueeze(0)
                .expand(2, -1)
            )
            hi_backend._replay_cuda_graph_metadata(
                bs=2,
                req_pool_indices=req_ids,
                seq_lens=seq_lens,
                forward_mode=ForwardMode.DECODE,
                spec_info=None,
                seq_lens_cpu=seq_lens.cpu(),
            )
            self.assertEqual(
                hi_backend.forward_metadata.indexer_metadata.graph_compressed_page_table[
                    0, :4
                ].tolist(),
                [
                    cache.base_pages + 2,
                    cache.base_pages + 3,
                    cache.base_pages + 4,
                    cache.base_pages + 5,
                ],
            )
            g.replay()
            torch.cuda.synchronize()
            self.assertEqual(int(cache.miss_count.item()), expected_misses)
            ref_out = ref_backend.forward_decode(
                q_buf, None, None, layer, fb, save_kv_cache=False, topk_indices=sel_buf
            )
            torch.cuda.synchronize()
            torch.testing.assert_close(graph_out, ref_out, atol=1e-3, rtol=1e-3)

    def test_qsa_global_lru_validation_guards(self):
        pool = _make_qsa_pool(layers=[3, 7])
        req_pool = ReqToTokenPool(
            size=4, row_width=512, device="cuda", enable_memory_saver=False
        )
        pool_slots = torch.arange(512, 640, dtype=torch.int32, device="cuda")

        # QSA unified mode requires a (unified_k, unified_v) 2-tuple.
        with self.assertRaises(ValueError):
            HiSparseGlobalLRUBuffer(
                req_to_token_pool=req_pool,
                token_to_kv_pool=pool,
                top_k=64,
                pool_slots=pool_slots,
                max_host_slots=1024,
                device="cuda",
                unified_cross_layer_pool=torch.zeros((128, 2, 256), device="cuda"),
            )

        with self.assertRaisesRegex(ValueError, "dtype"):
            HiSparseGlobalLRUBuffer(
                req_to_token_pool=req_pool,
                token_to_kv_pool=pool,
                top_k=64,
                pool_slots=pool_slots,
                max_host_slots=1024,
                device="cuda",
                unified_cross_layer_pool=(
                    torch.empty((128, 2, 256), dtype=pool.dtype, device="cuda"),
                    torch.empty((128, 2, 256), dtype=torch.uint8, device="cuda"),
                ),
            )

        cache = HiSparseGlobalLRUBuffer(
            req_to_token_pool=req_pool,
            token_to_kv_pool=pool,
            top_k=64,
            pool_slots=pool_slots,
            max_host_slots=1024,
            device="cuda",
        )
        with self.assertRaisesRegex(ValueError, "index expansion"):
            cache.attach_host_pool(
                SimpleNamespace(layout="layer_first", size=34 * _PAGE)
            )
        with self.assertRaisesRegex(ValueError, "page_head"):
            cache.attach_host_pool(SimpleNamespace(layout="page_head", size=1024))

        unpinned = SimpleNamespace(
            layout="layer_first",
            size=1024,
            k_data_refs=[
                torch.zeros((1024, 2, 256), dtype=torch.bfloat16) for _ in range(2)
            ],
            v_data_refs=[
                torch.zeros((1024, 2, 256), dtype=torch.bfloat16) for _ in range(2)
            ],
        )
        with self.assertRaisesRegex(ValueError, "pinned"):
            cache.attach_host_pool(unpinned)


if __name__ == "__main__":
    unittest.main()
