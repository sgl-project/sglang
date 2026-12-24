# SPDX-License-Identifier: Apache-2.0
"""SAIL MiniMax MSA planning, metadata kernels and packed page-table bounds."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.attention.msa import (
    _aligned_max_k_tiles,
    _decode_layer,
    _extend_build,
    _PpuMsaForwardState,
    msa_ppu_forward_decode,
    msa_ppu_forward_extend,
    msa_ppu_warmup,
    ppu_msa_available,
)
from sglang.srt.hardware_backend.sail.kernels.msa_metadata import (
    _force_init_local_scores_into,
    _pack_len_meta_into,
)
from sglang.srt.utils.device import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.kernels.sail_msa import make_sail_msa_backend
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=120, suite="extra-test-1-gpu-ppu")

PAGE = 128
HEAD_DIM = 128
HAS_GPU = torch.cuda.is_available()


@unittest.skipUnless(is_sail(), "Requires SAIL")
class TestSailMsaDependency(CustomTestCase):
    def test_required_api(self):
        import msa_for_sail

        self.assertTrue(
            ppu_msa_available(),
            f"Incompatible graph-safe MSA API in {msa_for_sail.__file__}",
        )


@unittest.skipUnless(
    HAS_GPU and ppu_msa_available(),
    "msa_for_sail/CUDA unavailable",
)
class TestPlanWorkspaceIsolation(CustomTestCase):
    def test_decode_graph_survives_large_prefill(self):
        import msa_for_sail.api as api

        # Isolate the global cache from earlier tests that may have grown it.
        cache = [[None] * len(row) for row in api._workspace_cache]
        with (
            mock.patch.object(api, "_workspace_cache", cache),
            envs.SGLANG_SAIL_MINIMAX_M3_MSA_INDEXER_MEM_BUDGET_MB.override(16),
        ):
            self._check_decode_after_prefill(api)

    def _check_decode_after_prefill(self, api):
        import weakref

        device = torch.device("cuda", torch.cuda.current_device())
        backend = make_sail_msa_backend(device, attend=True)
        backend.max_kv_len = 1048704
        backend.req_to_token = torch.arange(
            backend.max_kv_len, dtype=torch.int32, device=device
        )[None, :]
        backend._ppu_msa_dec = _PpuMsaForwardState(backend, device, torch.bfloat16)
        msa_ppu_warmup(backend)

        # FP32 scores at K=128 and T=4096 fill exactly half the 16 MiB budget.
        n = 4096
        q = torch.randn(n, 64, HEAD_DIM, dtype=torch.bfloat16, device=device)
        idx_q = torch.randn_like(q[:, :4])
        k = torch.randn(n, 4, HEAD_DIM, dtype=q.dtype, device=device)
        v = torch.randn_like(k)
        idx_k = torch.randn(n, 1, HEAD_DIM, dtype=q.dtype, device=device)
        batch = SimpleNamespace(
            seq_lens=torch.tensor([n], device=device, dtype=torch.int32),
            seq_lens_cpu=torch.tensor([n]),
            req_pool_indices=torch.zeros(1, device=device, dtype=torch.int64),
        )

        def decode():
            return msa_ppu_forward_decode(
                backend, q[-1:], idx_q[-1:], idx_k, k, v, batch
            )[1]

        expected = decode().clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = decode()
        tag = api._BuffTag.sparse_topk_workspace
        captured = weakref.ref(api._get_workspace_buf(tag, device))
        lengths = batch.seq_lens
        msa_ppu_forward_extend(
            backend,
            q,
            idx_q,
            idx_k,
            k,
            v,
            batch,
            torch.tensor([0, n], dtype=torch.int32, device=device),
            lengths,
            torch.zeros_like(lengths),
            lengths,
            [n],
            n,
        )
        self.assertIs(captured(), api._get_workspace_buf(tag, device))
        # Evict the cache without keeping a strong reference in this test.
        api._workspace_cache[device.index][tag] = None
        self.assertIsNotNone(captured())
        out.zero_()
        graph.replay()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_triton_short_decode_replay(self):
        # With eight real pages and top-k 16, unfiltered padding can send
        # an entire decode split through a fully masked softmax.
        for fp8 in (False, True):
            if fp8 and get_device_sm() < 89:
                continue
            with self.subTest(fp8_index=fp8):
                self._check_triton_short_decode(fp8)

    def _check_triton_short_decode(self, fp8):
        device = torch.device("cuda")
        backend = make_sail_msa_backend(device, fp8_index=fp8, attend=False)
        n = 8 * PAGE
        backend.max_kv_len = n
        backend.req_to_token = torch.arange(n, dtype=torch.int32, device=device)[
            None, :
        ]
        backend._ppu_msa_dec = _PpuMsaForwardState(backend, device, torch.bfloat16)
        batch = SimpleNamespace(
            seq_lens=torch.tensor([n], device=device, dtype=torch.int32),
            req_pool_indices=torch.zeros(1, device=device, dtype=torch.int64),
        )
        q = torch.zeros(1, 64, HEAD_DIM, dtype=torch.bfloat16, device=device)
        k = torch.zeros(n, 4, HEAD_DIM, dtype=q.dtype, device=device)
        v = (
            (torch.arange(n, device=device) // PAGE)
            .to(q.dtype)[:, None, None]
            .expand_as(k)
            .contiguous()
        )
        idx_k = torch.zeros(
            n, 1, HEAD_DIM, dtype=backend.kv_pool.index_k_pool.dtype, device=device
        )

        def decode():
            return msa_ppu_forward_decode(backend, q, q[:, :4], idx_k, k, v, batch)[1]

        decode()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = decode()
        # Zero queries give uniform weights over exactly the visible tokens.
        for length in (n, 1, PAGE + 1):
            batch.seq_lens.fill_(length)
            graph.replay()
            expected = v[:length, 0, 0].float().mean()
            torch.testing.assert_close(
                out.float(), expected.expand_as(out), rtol=0.01, atol=1e-4
            )

    def test_verify_graph_replay_crosses_page_boundary(self):
        for attend in (False, True):
            with self.subTest(attend=attend):
                self._check_verify_replay(attend)

    def _check_verify_replay(self, attend):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        device = torch.device("cuda")
        backend = make_sail_msa_backend(device, attend=attend)
        self.assertTrue(backend.use_msa_ppu)
        state = backend._ppu_msa_ver = _PpuMsaForwardState(
            backend, device, torch.bfloat16, qo_len=4
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens=torch.tensor([10], dtype=torch.int32, device=device),
            req_pool_indices=torch.zeros(1, dtype=torch.int64, device=device),
        )

        q = torch.randn(4, 64, HEAD_DIM, dtype=torch.bfloat16, device=device)
        idx_q = torch.randn_like(q[:, :4])
        idx_k = torch.randn(4 * PAGE, 1, HEAD_DIM, dtype=q.dtype, device=device)
        k = torch.randn(4 * PAGE, 4, HEAD_DIM, dtype=q.dtype, device=device)
        v = torch.randn_like(k)

        def run_verify():
            backend.init_forward_metadata_in_graph(batch)
            return msa_ppu_forward_decode(
                backend, q, idx_q, idx_k, k, v, batch, verify_meta=backend._verify_meta
            )[1]

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run_verify()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = run_verify()
        for prefix, expected in [(126, [1, 1, 2, 2]), (255, [2, 3, 3, 3])]:
            batch.seq_lens.fill_(prefix)
            graph.replay()
            self.assertEqual(state.kv_buf.tolist(), [prefix + 4])
            self.assertEqual(state.tok_pages.tolist(), expected)
            if not attend:
                for row, count in zip(state.topk_buf.tolist(), expected):
                    self.assertEqual(
                        row, [list(range(count)) + [-1] * (16 - count)] * 4
                    )
            self.assertEqual(
                state.kv_indices[: expected[-1]].tolist(), list(range(expected[-1]))
            )
            state.need_build = True
            torch.testing.assert_close(output.clone(), run_verify(), rtol=0, atol=0)

    @mock.patch(
        "sglang.srt.hardware_backend.sail.attention.msa._prefill_chunk_token_cap",
        return_value=3,
    )
    def test_direct_nhd_against_pytorch(self, _cap):
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            if dtype == torch.float8_e4m3fn and get_device_sm() < 89:
                continue
            with self.subTest(dtype=dtype):
                self._check_direct_nhd(dtype)

    def _check_direct_nhd(self, dtype):
        device = torch.device("cuda")
        backend = make_sail_msa_backend(device, attend=True, kv_dtype=dtype)
        self.assertTrue(backend.use_msa_ppu and backend._ppu_msa_attend)
        # Increasing index scores plus a forced sink select all but page 1
        # when the last three queries cross from 16 to 17 visible pages.
        length = 16 * PAGE + 3
        backend.max_kv_len = 17 * PAGE
        pages = torch.arange(17, device=device)
        slots = (
            (pages * 7 % 17)[:, None] * PAGE + torch.arange(PAGE, device=device)
        ).flatten()
        backend.req_to_token = slots.unsqueeze(0)
        idx_k = torch.empty(
            slots.numel(), 1, HEAD_DIM, dtype=torch.bfloat16, device=device
        )
        idx_k[slots] = pages.repeat_interleave(PAGE)[:, None, None].to(idx_k.dtype)
        q = torch.randn(4, 64, HEAD_DIM, device=device, dtype=torch.bfloat16)
        idx_q = torch.ones_like(q[:, :4])
        k = torch.randn(slots.numel(), 4, HEAD_DIM, device=device, dtype=q.dtype)
        v = torch.randn_like(k)
        # Make a dropped-page or future-token leak visible at low precision.
        v[slots[PAGE : 2 * PAGE]] += 4
        q[:, :, 0] = 4
        k[slots[length - 3 : length], :, 0] = 16
        k, v = k.to(dtype), v.to(dtype)
        batch = SimpleNamespace(
            seq_lens_cpu=torch.tensor([length]),
            seq_lens=torch.tensor([length], device=device, dtype=torch.int32),
            req_pool_indices=torch.zeros(1, dtype=torch.int64, device=device),
        )
        # Gather in logical order independently of the packed MSA page table.
        pos = torch.arange(length, device=device)
        visible = pos[None, :] <= pos[-4:, None]
        visible[1:, PAGE : 2 * PAGE] = False
        logits = (
            torch.einsum(
                "thgd,shd->thgs",
                q.to(dtype).float().view(4, 4, 16, HEAD_DIM),
                k.float()[slots[:length]],
            )
            * HEAD_DIM**-0.5
        )
        logits.masked_fill_(~visible[:, None, None, :], -torch.inf)
        expected = torch.einsum(
            "thgs,shd->thgd", logits.softmax(-1), v.float()[slots[:length]]
        ).reshape_as(q)
        tol = 0.025 if dtype == torch.float8_e4m3fn else 0.005
        cu = torch.tensor([0, 4], device=device, dtype=torch.int32)
        prefix = batch.seq_lens - 4
        _, out = msa_ppu_forward_extend(
            backend,
            q,
            idx_q,
            idx_k,
            k,
            v,
            batch,
            cu,
            batch.seq_lens,
            prefix,
            cu[1:],
            [4],
            4,
        )
        self.assertIsNotNone(backend._ppu_msa_state["attend_workspace"])
        # The two unequal prefill chunks must use the same score storage.
        first, last = backend._ppu_msa_state["chunks"]
        self.assertEqual(first["max_score"].data_ptr(), last["max_score"].data_ptr())
        torch.testing.assert_close(out.float(), expected, atol=tol, rtol=tol)
        for width in (1, 4):
            state = _PpuMsaForwardState(backend, device, q.dtype, qo_len=width)
            if width == 1:
                backend._ppu_msa_dec = state
            else:
                backend._ppu_msa_ver = state
            _, out = msa_ppu_forward_decode(
                backend,
                q[-width:],
                idx_q[-width:],
                idx_k,
                k,
                v,
                batch,
                verify_meta=(prefix, batch.seq_lens, cu) if width == 4 else None,
            )
            torch.testing.assert_close(
                out.float().view_as(q[-width:]), expected[-width:], atol=tol, rtol=tol
            )

    def test_prefill_workspace_isolation(self):
        from msa_for_sail.api import _prefill_qlen_threshold

        device = torch.device("cuda")
        backend = make_sail_msa_backend(device, attend=True)
        backend.max_kv_len = 5120
        backend.req_to_token = torch.arange(
            64 * 5120, dtype=torch.int32, device=device
        ).view(64, 5120)
        threshold = _prefill_qlen_threshold(True)
        for lengths in ([1, threshold], [1, threshold + 1], [1024] + [1] * 63):
            with self.subTest(max_q=max(lengths)):
                batch = SimpleNamespace(
                    seq_lens_cpu=torch.tensor(lengths) + 4096,
                    req_pool_indices=torch.arange(len(lengths), device=device),
                )
                state = _extend_build(
                    backend,
                    torch.empty(sum(lengths), dtype=torch.bfloat16, device=device),
                    batch,
                    batch.seq_lens_cpu.to(device),
                    None,
                    lengths,
                    n_phys_pages=backend.req_to_token.numel() // PAGE,
                )
                # Building the attend plan must not overwrite the indexer metadata.
                indexer = state["chunks"][0]["plan"][3]
                self.assertEqual(
                    indexer["qo_segment_lens"].tolist(),
                    [n * indexer["pack_factor"] for n in lengths],
                )
                if max(lengths) <= threshold:
                    self.assertIsNotNone(state["attend_workspace"])
                    self.assertNotEqual(
                        state["attend_workspace"].data_ptr(),
                        state["indexer_workspace"].data_ptr(),
                    )
                else:
                    self.assertIsNone(state["attend_workspace"])
                    self.assertEqual(
                        state["attend_plan"][3]["qo_segment_lens"].tolist(), lengths
                    )


@unittest.skipUnless(HAS_GPU, "CUDA/PPU device unavailable")
class TestGpuMetadataKernels(CustomTestCase):
    def test_pack_len_meta_matches_reference(self):
        page_counts = [2, 3]
        seq_lens = torch.tensor(
            [PAGE + 1, 2 * PAGE + 1], dtype=torch.int32, device="cuda"
        )
        req_to_token = torch.zeros(2, 3 * PAGE, dtype=torch.int64, device="cuda")
        physical_pages = [[4, 1], [2, 5, 3]]
        for request, pages in enumerate(physical_pages):
            for logical_page, physical_page in enumerate(pages):
                tokens = torch.arange(
                    physical_page * PAGE,
                    (physical_page + 1) * PAGE,
                    dtype=torch.int64,
                    device="cuda",
                )
                req_to_token[
                    request, logical_page * PAGE : (logical_page + 1) * PAGE
                ] = tokens

        out = torch.full((sum(page_counts),), -1, dtype=torch.int32, device="cuda")
        kv_lens = torch.empty(2, dtype=torch.int32, device="cuda")
        tok_pages = torch.empty(2, dtype=torch.int32, device="cuda")
        requests = torch.arange(2, device="cuda")
        for limit, expected in [(8, [4, 1, 2, 5, 3]), (4, [3, 1, 2, 3, 3])]:
            # Check decode, verify and prefill, including clamping to the last page.
            for outputs in (
                {"kv_lens": kv_lens, "tok_pages": tok_pages},
                {"kv_lens": kv_lens},
                {},
            ):
                out.fill_(-1)
                kv_lens.fill_(-1)
                tok_pages.fill_(-1)
                _pack_len_meta_into(
                    out, req_to_token, requests, seq_lens, 2, 3, limit, **outputs
                )
                self.assertEqual(out.tolist(), expected)
                if "kv_lens" in outputs:
                    self.assertEqual(kv_lens.tolist(), seq_lens.tolist())
                if "tok_pages" in outputs:
                    self.assertEqual(tok_pages.tolist(), page_counts)

    def test_force_init_local_scores_matches_reference(self):
        pages = [0, 1, 5, 40, 1024, 1025, 12160]
        tok_pages = torch.tensor(pages, dtype=torch.int32, device="cuda")
        for dtype in (torch.float32, torch.bfloat16):
            for init, local in ((2, 3), (1025, 1), (2, 1025), (12160, 1 << 24)):
                with self.subTest(dtype=dtype, init=init, local=local):
                    expected = torch.full(
                        (2, max(pages), len(pages)), -torch.inf, dtype=dtype
                    )
                    scores = expected.cuda()
                    _force_init_local_scores_into(scores, tok_pages, init, local)
                    for token, count in enumerate(pages):
                        expected[:, : min(init, count), token] = 1.0e30
                        expected[:, max(count - local, 0) : count, token] = 1.0e29
                    self.assertTrue(torch.equal(scores.cpu(), expected))


@unittest.skipUnless(
    HAS_GPU and ppu_msa_available(),
    "msa_for_sail, or CUDA/PPU device unavailable",
)
class TestDecodeFp8AttendStaging(CustomTestCase):
    def test_direct_attend_stages_bf16_q_to_fixed_fp8_buffer(self):
        import msa_for_sail

        device = torch.device("cuda")
        backend = make_sail_msa_backend(
            device, attend=True, kv_dtype=torch.float8_e4m3fn
        )
        state = _PpuMsaForwardState(backend, device, torch.bfloat16)
        state.max_score_active = torch.empty(4, state.k_tiles, 1, device=device)
        q = torch.randn(1, 64, HEAD_DIM, dtype=torch.bfloat16, device=device)
        idx_q = q[:, :4]
        idx_k = torch.empty(PAGE, 1, HEAD_DIM, dtype=q.dtype, device=device)
        kv = torch.empty(PAGE, 4, HEAD_DIM, dtype=torch.float8_e4m3fn, device=device)
        with (
            mock.patch.object(msa_for_sail, "fmha_sail") as run_mock,
            mock.patch("sglang.srt.hardware_backend.sail.attention.msa._select_topk"),
        ):
            out = _decode_layer(backend, state, 1, q, idx_q, idx_k, kv, kv)

        self.assertEqual(run_mock.call_count, 2)
        self.assertIs(run_mock.call_args_list[0].args[0], idx_q)
        attend_call = run_mock.call_args_list[1]
        attend_q = attend_call.args[0]
        self.assertEqual(attend_q.dtype, torch.float8_e4m3fn)
        self.assertEqual(attend_q.data_ptr(), state.attend_q_fp8.data_ptr())
        self.assertTrue(torch.equal(attend_q, q.to(torch.float8_e4m3fn)))
        self.assertEqual(attend_call.args[1].dtype, torch.float8_e4m3fn)
        self.assertEqual(attend_call.args[2].dtype, torch.float8_e4m3fn)
        self.assertEqual(attend_call.kwargs["out"].dtype, torch.bfloat16)
        self.assertEqual(out.dtype, torch.bfloat16)


@unittest.skipUnless(
    HAS_GPU and ppu_msa_available(),
    "msa_for_sail/CUDA unavailable",
)
class TestPrefillPlanReuse(CustomTestCase):
    """Single-chunk plans are reusable. Multi-chunk indexers reuse storage."""

    def test_multi_chunk_workspace_bytes(self):
        # Four 128-token chunks with a 1M KV prefix. Build metadata only.
        device = torch.device("cuda")
        backend = make_sail_msa_backend(device)
        backend.max_kv_len = 1 << 20
        backend._ppu_msa_score_dtype = torch.bfloat16
        backend.req_to_token = torch.arange(
            backend.max_kv_len, dtype=torch.int32, device=device
        )[None, :]
        batch = SimpleNamespace(
            seq_lens_cpu=torch.tensor([backend.max_kv_len]),
            req_pool_indices=torch.zeros(1, dtype=torch.int64, device=device),
        )
        q = torch.empty(512, device=device)
        kv = batch.seq_lens_cpu.to(device)
        with envs.SGLANG_SAIL_MINIMAX_M3_MSA_INDEXER_MEM_BUDGET_MB.override(16):
            before = torch.cuda.memory_allocated()
            state = _extend_build(
                backend,
                q,
                batch,
                kv,
                None,
                [512],
                n_phys_pages=backend.max_kv_len // PAGE,
            )
            live_bytes = torch.cuda.memory_allocated() - before
        self.assertEqual(len(state["chunks"]), 4)
        # One adaptive workspace (256 MiB split budget + 32 MiB CUTE),
        # one 8 MiB score buffer, plus metadata and allocator rounding.
        self.assertLessEqual(state["indexer_workspace"].nbytes, 300 << 20)
        self.assertLess(live_bytes, 320 << 20)

    def test_fmha_sail_plan_runs_once_per_forward_not_per_layer(self):
        import msa_for_sail

        device = torch.device("cuda")
        backend = make_sail_msa_backend(device, attend=True)
        n = 64
        q = torch.randn(n, 64, HEAD_DIM, dtype=torch.bfloat16, device=device)
        kv = torch.randn(2 * PAGE, 4, HEAD_DIM, dtype=q.dtype, device=device)
        lens = torch.tensor([2 * PAGE], dtype=torch.int32, device=device)
        batch = SimpleNamespace(
            seq_lens=lens,
            seq_lens_cpu=lens.cpu(),
            req_pool_indices=torch.zeros(1, dtype=torch.int64, device=device),
        )
        new_batch = SimpleNamespace(**vars(batch))
        plans = []
        with mock.patch.object(
            msa_for_sail, "fmha_sail_plan", wraps=msa_for_sail.fmha_sail_plan
        ) as plan:
            for current, expected in ((batch, 2), (batch, 2), (new_batch, 4)):
                cu = torch.tensor([0, n], dtype=torch.int32, device=device)
                msa_ppu_forward_extend(
                    backend,
                    q,
                    q[:, :4].contiguous(),
                    kv[:, :1].contiguous(),
                    kv,
                    kv,
                    current,
                    cu,
                    lens,
                    lens - n,
                    cu[1:],
                    [n],
                    n,
                )
                plans.append(backend._ppu_msa_state["attend_plan"])
                self.assertEqual(plan.call_count, expected)
            self.assertIs(plans[0], plans[1])
            self.assertIsNot(plans[1], plans[2])
            self.assertTrue(plan.call_args_list[0].kwargs["output_maxscore"])
            self.assertEqual(
                plan.call_args_list[1].kwargs["kv_block_num"], backend.topk_blocks
            )


def _table_capacity(bs: int, max_ctx: int) -> int:
    return (bs - 1) * ((max_ctx + PAGE - 1) // PAGE) + _aligned_max_k_tiles(max_ctx)


def _run_mixed_length_extend(lens, exts, max_ctx):
    """Run msa_ppu_forward_extend on a mixed-length batch; return (out, state, pages, sum_pages, capacity)."""
    device = torch.device("cuda")
    h_idx, h_q, h_kv, topk = 2, 32, 2, 16

    pages = [(kv + PAGE - 1) // PAGE for kv in lens]
    page_starts = [sum(pages[:i]) for i in range(len(pages))]
    sum_pages = sum(pages)
    pool_slots = sum_pages * PAGE
    req_to_token = torch.zeros(len(lens), max_ctx, dtype=torch.int64, device=device)
    for i, n in enumerate(pages):
        req_to_token[i, : n * PAGE] = (
            torch.arange(n * PAGE, dtype=torch.int64, device=device)
            + page_starts[i] * PAGE
        )

    # Poison the size class the capacity-sized page table is allocated from
    # so an undersized or uninitialized table would hand back stale non-zero
    # page ids, as a long-lived server allocator does.
    capacity = _table_capacity(len(lens), max_ctx)
    poison = [
        torch.empty(capacity, dtype=torch.int32, device=device) for _ in range(16)
    ]
    for buf in poison:
        buf.fill_(0x7FFFFFFF)
    del poison

    fp8_index = get_device_sm() >= 89
    backend = SimpleNamespace(
        _ppu_msa_state=None,
        _ppu_msa_attend=True,
        _ppu_msa_use_fp8_kvcache=False,
        _ppu_msa_indexer_fp8=fp8_index,
        _ppu_msa_score_dtype=torch.bfloat16 if fp8_index else torch.float32,
        _ppu_msa_num_idx_heads=h_idx,
        _ppu_msa_num_q_heads=h_q,
        num_kv_heads=h_kv,
        topk_blocks=topk,
        max_kv_len=max_ctx,
        init_blocks=0,
        local_blocks=1,
        req_to_token=req_to_token,
        kv_pool=SimpleNamespace(main_pool=SimpleNamespace(size=pool_slots)),
        _ppu_msa_idx_scale=HEAD_DIM**-0.5,
        _ppu_msa_scale=HEAD_DIM**-0.5,
    )
    total_q = sum(exts)
    forward_batch = SimpleNamespace(
        seq_lens=torch.tensor(lens, dtype=torch.int32, device=device),
        seq_lens_cpu=torch.tensor(lens, dtype=torch.int64),
        req_pool_indices=torch.arange(len(lens), dtype=torch.int64, device=device),
    )
    q = torch.randn(total_q, h_q, HEAD_DIM, dtype=torch.bfloat16, device=device)
    idx_q = torch.randn(total_q, h_idx, HEAD_DIM, dtype=torch.bfloat16, device=device)
    idx_k_cache = torch.randn(
        pool_slots, 1, HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    if fp8_index:
        idx_k_cache = idx_k_cache.to(torch.float8_e4m3fn)
    k_cache = torch.randn(
        pool_slots, h_kv, HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    v_cache = torch.randn_like(k_cache)
    cu_seqlens = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(exts), 0).tolist()),
        dtype=torch.int32,
        device=device,
    )
    prefix_lens = torch.tensor(
        [kv - e for kv, e in zip(lens, exts)], dtype=torch.int32, device=device
    )

    _, out = msa_ppu_forward_extend(
        backend,
        q,
        idx_q,
        idx_k_cache,
        k_cache,
        v_cache,
        forward_batch,
        cu_seqlens,
        forward_batch.seq_lens,
        prefix_lens,
        torch.tensor(exts, dtype=torch.int32, device=device),
        exts,
        max_seqlen_q=max(exts),
    )
    torch.cuda.synchronize()
    return out, backend._ppu_msa_state, pages, sum_pages, capacity


@unittest.skipUnless(
    HAS_GPU and ppu_msa_available(),
    "msa_for_sail, or CUDA/PPU device unavailable",
)
class TestPrefillPackedPageTableTail(CustomTestCase):
    def test_mixed_length_batch_resolves_padding_pages_to_page_zero(self):
        out, state, pages, sum_pages, capacity = _run_mixed_length_extend(
            [8192, 1536], [512, 1536], 1 << 20
        )
        self.assertTrue(torch.isfinite(out.float()).all())
        # Premise: the short request really selected padding tiles past its
        # own page count, i.e. the tail of the table is reachable.
        short_rows = state["topk_buf"][512:]
        self.assertGreaterEqual(int(short_rows.max()), pages[1])
        # The unwritten tail must read as physical page 0, not stale garbage.
        table = state["kv_indices"]
        self.assertEqual(table.numel(), capacity)
        self.assertEqual(int(table[sum_pages:].abs().max()), 0)

    def test_small_context_aligned_candidates_stay_in_table(self):
        # One 1024-token request: 8 pages, but the selector window is the
        # aligned tile count (128), so padding ids far exceed the request's
        # page count. The table must be sized and zero-filled for that.
        out, state, pages, sum_pages, capacity = _run_mixed_length_extend(
            [1024], [1024], 1024
        )
        self.assertTrue(torch.isfinite(out.float()).all())
        topk_rows = state["topk_buf"]
        self.assertGreaterEqual(int(topk_rows.max()), pages[0])
        table = state["kv_indices"]
        self.assertEqual(table.numel(), capacity)
        self.assertEqual(int(table[sum_pages:].abs().max()), 0)


if __name__ == "__main__":
    unittest.main()
