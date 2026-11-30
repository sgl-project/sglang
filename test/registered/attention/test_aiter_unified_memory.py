"""AITER reads BF16/FP8 full/window arenas across compaction and graph replay."""

import unittest
from contextlib import ExitStack, contextmanager
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")

_LAYERS = (0, 2)
_HEADS, _KV_HEADS, _DIM = 16, 4, 256
_SCALE, _DTYPE = _DIM**-0.5, torch.bfloat16
_ROWS = [5, 2, 4]  # Request-pool indices are not batch lanes.
_tensor = partial(torch.tensor, device="cuda")
_randn = partial(torch.randn, device="cuda", dtype=_DTYPE)


def _pages(n, page_size):
    return (n + page_size - 1) // page_size


@unittest.skipUnless(
    envs.SGLANG_ENABLE_AITER_UNIFIED_MEMORY.get(),
    "requires SGLANG_ENABLE_AITER_UNIFIED_MEMORY=1 and the documented AITER fixes",
)
@unittest.skipUnless(torch.cuda.is_available() and torch.version.hip, "requires ROCm")
class TestAiterUnifiedMemory(CustomTestCase):
    @contextmanager
    def _arena(self, fp8, window, page_size):
        from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
        from sglang.srt import runtime_context as rt
        from sglang.srt.configs.model_config import AttentionArch
        from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
        from sglang.srt.server_args import ServerArgs
        from sglang.test import unified_allocator_fixtures as fixtures

        dtype = fp8_dtype if fp8 else _DTYPE
        args = ServerArgs(model_path="dummy", device="cuda", page_size=page_size)
        args.enable_unified_memory, args.attention_backend = True, "aiter"
        args._mamba_cache_chunk_size = 64
        rt.reset_context()
        with ExitStack() as stack:
            stack.callback(rt.reset_context)
            stack.callback(setattr, self, "a", None)
            rt.publish(args, role="test")
            parallel = rt.get_parallel()
            stack.enter_context(parallel.override(attn_dcp_size=1, dcp_enabled=False))
            stack.enter_context(envs.SGLANG_USE_AITER_UNIFIED_ATTN.override(False))
            g = fixtures.UnifiedGeometry(
                chain="swa" if window else "mamba",
                full_layer_ids=(0,) if window else _LAYERS,
                swa_layer_ids=(2,) if window else (),
                state_layer_ids=() if window else (1,),
                head_num=_KV_HEADS, head_dim=_DIM,
                swa_head_num=_KV_HEADS, swa_head_dim=_DIM,
                kv_cache_dtype=dtype, page_size=page_size,
                full_tokens=2048 if window else (600_000 if fp8 else 300_000),
                swa_tokens=2048, state_slots=64,
                context_len=256 if window else 128, max_num_reqs=6, device="cuda",
            )  # fmt: skip
            a = self.a = fixtures.build_unified_bundle(g)
            a.alloc, a.reqs = (
                a.token_to_kv_pool_allocator,
                a.req_to_token_pool.req_to_token,
            )
            a.runner_ids = RunnerIds(
                req_to_token=a.reqs, page_size=page_size, device="cuda",
                token_to_kv_pool=a.token_to_kv_pool, token_to_kv_pool_allocator=a.alloc,
            )  # fmt: skip
            a.model_config = SimpleNamespace(
                dtype=_DTYPE, is_multimodal=True,
                num_attention_heads=_HEADS, head_dim=_DIM,
                attention_arch=AttentionArch.MHA, context_len=g.context_len,
                get_num_kv_heads=lambda tp: _KV_HEADS // tp,
                hf_config=SimpleNamespace(model_type="qwen3_5"),
            )  # fmt: skip
            a.device, a.kv_cache_dtype, a.is_draft_worker = "cuda", dtype, False
            a.fp8, a.window, a.page_size = fp8, window, page_size
            yield

    def _populate(self, scales):
        from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend
        from sglang.srt.layers.radix_attention import RadixAttention
        from sglang.srt.utils import is_gfx95_supported

        a = self.a
        torch.manual_seed(123)
        a.backend = AiterAttnBackend(a)
        self.assertTrue(a.backend.use_triton_unified_attention)
        a.fp8_prefill_q = a.fp8 and is_gfx95_supported()
        a.bands = (a.alloc.full_attn_allocator,)
        if a.window:
            a.bands += (a.alloc.swa_attn_allocator,)
        a.layers = [RadixAttention(_HEADS, _DIM, _SCALE, _KV_HEADS, i) for i in _LAYERS]
        a.layers[1].sliding_window_size = a.window or -1
        if a.fp8:
            a.backend.q_scale = _tensor([0.25])
            for layer, pair in zip(a.layers, scales):
                layer.k_scale, layer.v_scale = map(_tensor, pair)
        sizes = (37, 31, 131, 85) if a.window else (37, 31, 67, 53)
        a.groups = [a.alloc.alloc(_pages(n, a.page_size) * a.page_size) for n in sizes]
        self.assertTrue(all(g is not None for g in a.groups))
        a.lengths = [sizes[i] for i in (0, 2, 3)]
        a.live = [a.groups[i][: sizes[i]] for i in (0, 2, 3)]
        for row, slots in zip(_ROWS, a.live):
            a.reqs[row, : len(slots)] = slots

        # Logical values never depend on the arena or its physical tables.
        def pair(n):
            return torch.stack([_randn(n, _KV_HEADS, _DIM) for _ in range(2)])

        a.logical = [[pair(n) for n in a.lengths] for _ in _LAYERS]
        self._check_layout()

    def _cache(self, i):
        return self.a.token_to_kv_pool.layer_router.read(_LAYERS[i]).kv()

    def _physical(self, slots, i):
        a = self.a
        p = a.page_size
        ids = a.bands[i if a.window else 0].ids.virtual_to_physical
        return ids[slots // p] * p + slots % p

    def _check_layout(self):
        a = self.a
        full = self._physical(torch.cat(a.live), 0)
        if a.window:
            swa = self._physical(torch.cat(a.live), 1)
            self.assertFalse(torch.equal(full, swa))
            return
        # FULL grows down; real writes touch offsets above signed int32.
        first = full.min().item()
        for cache in (*self._cache(0), *self._cache(1)):
            row_stride = cache.stride(0) * cache.element_size()
            span = 1 + sum((n - 1) * s for n, s in zip(cache.shape, cache.stride()))
            self.assertGreater(span * cache.element_size(), 2**31)
            self.assertGreater(first * row_stride, 2**31)
            self.assertLess(cache.numel() * cache.element_size(), 2**31)

    def _batch(self, lengths, queries=None):
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import ForwardMode

        mode = ForwardMode.EXTEND if queries else ForwardMode.DECODE
        queries = queries or [1] * len(lengths)
        prefixes = [n - q for n, q in zip(lengths, queries)]
        locs = torch.cat([s[p:n] for s, p, n in zip(self.a.live, prefixes, lengths)])
        fb = ForwardBatch(
            forward_mode=mode, batch_size=len(lengths),
            input_ids=_tensor([0] * sum(queries)), out_cache_loc=locs,
            req_pool_indices=_tensor(_ROWS[:len(lengths)]),
            seq_lens=_tensor(lengths), seq_lens_cpu=torch.tensor(lengths),
            seq_lens_sum=sum(lengths),
        )  # fmt: skip
        fb.extend_seq_lens, fb.extend_prefix_lens = map(_tensor, (queries, prefixes))
        fb.extend_seq_lens_cpu, fb.extend_prefix_lens_cpu = queries, prefixes
        self.a.runner_ids.bind_own_plan(fb)
        return fb

    def _encoded_kv(self, values, scale):
        # The shared writer rounds the 0-D divisor to the BF16 input dtype.
        divisor = scale.to(torch.result_type(values, scale)).float()
        return (values.float() / divisor).to(_DTYPE).to(self.a.kv_cache_dtype)

    def _reference(self, q, i, lengths, queries, decode):
        a = self.a
        window = a.window if i else None
        q = q.view(-1, _HEADS, _DIM).float()
        if a.fp8 and (decode or (a.fp8_prefill_q and not window)):
            scale = a.backend.q_scale
            limit = torch.finfo(a.kv_cache_dtype).max
            q = (q / scale).clamp(-limit, limit).to(a.kv_cache_dtype).float() * scale
        out = []
        for (k, v), n, qn in zip(a.logical[i], lengths, queries):
            if a.fp8:
                ks, vs = a.layers[i].k_scale, a.layers[i].v_scale
                k = self._encoded_kv(k, ks).float() * ks
                v = self._encoded_kv(v, vs).float() * vs
            repeat = _HEADS // _KV_HEADS
            k, v = (x[:n].float().repeat_interleave(repeat, 1) for x in (k, v))
            scores = torch.einsum("qhd,khd->hqk", q[:qn], k) * _SCALE
            pos = torch.arange(n, device="cuda")
            dist = pos[-qn:, None] - pos
            mask = (dist < 0) | (dist >= window) if window else dist < 0
            scores.masked_fill_(mask, float("-inf"))
            out.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), v))
            q = q[qn:]
        return torch.cat(out).flatten(1)

    def _check(self, actual, q, i, lengths, queries=None):
        self.assertTrue(torch.isfinite(actual).all().item())
        qn = queries or [1] * len(lengths)
        ref = self._reference(q, i, lengths, qn, decode=queries is None)
        valid = actual[: sum(qn)]
        if self.a.fp8:
            relative_l2 = (valid.float() - ref).norm() / ref.norm().clamp_min(1e-12)
            self.assertLess(relative_l2.item(), 0.15)
        else:
            torch.testing.assert_close(valid, ref.to(_DTYPE), atol=0.015, rtol=0.01)

    def _eager(self, queries=None, *, write=False):
        a = self.a
        fb = self._batch(a.lengths, queries)
        a.backend.init_forward_metadata(fb)
        q = _randn(fb.input_ids.numel(), _HEADS * _DIM)
        forward = a.backend.forward_extend if queries else a.backend.forward_decode
        for i, layer in enumerate(a.layers):
            k, v = torch.cat(a.logical[i], dim=1) if write else (None, None)
            out = forward(q, k, v, layer, fb, write)
            self._check(out, q, i, a.lengths, queries)

    def _poison_sink(self):
        from sglang.srt.mem_cache.memory_pool import KVWriteLoc

        a = self.a
        bad = torch.full((1, _KV_HEADS, _DIM), torch.nan, device="cuda", dtype=_DTYPE)
        zero = _tensor([0])
        window_locs = {a.alloc.roles.window: zero} if a.window else None
        sink = KVWriteLoc(zero, physical=True, window_locs=window_locs)
        for layer in a.layers:
            a.token_to_kv_pool.set_kv_buffer(layer, sink, bad, bad)

    def _compact(self):
        a = self.a
        live = torch.cat(a.live)
        before = [self._physical(live, i) for i in range(len(a.bands))]
        torch.cuda.synchronize()  # Finish attention before moving pages.
        a.alloc.free(a.groups[1])
        for band in a.bands:
            self.assertGreater(band.flush_for_allocation(), 0)
        reused = a.alloc.alloc(len(a.groups[1]))
        self.assertIsNotNone(reused)
        for i, old in enumerate(before):
            vacated = old[~torch.isin(old, self._physical(live, i))]
            self.assertTrue(torch.isin(self._physical(reused, i), vacated).any().item())
        retired = 0
        if a.window:
            # Retire whole pages older than the first of the five cached queries.
            retired = (a.lengths[1] - 5 - a.window + 1) // a.page_size
            self.assertGreater(retired, 0)
            slots = a.live[1][: retired * a.page_size]
            a.alloc.free_swa(slots)
            pages = slots[:: a.page_size] // a.page_size
            full, swa = (band.ids.virtual_to_physical[pages] for band in a.bands)
            self.assertTrue((full > 0).all().item())
            self.assertTrue((swa == -1).all().item())
        self._check_layout()
        return reused, retired

    def _check_stored_values(self, values, slots, i):
        a = self.a
        _, cache = self._cache(i)
        physical = self._physical(slots, i)
        if a.fp8:
            # ROCm advanced indexing does not support every FP8 dtype.
            cache = cache.view(torch.uint8)
            values = self._encoded_kv(values, a.layers[i].v_scale).view(torch.uint8)
        torch.testing.assert_close(cache[physical], values, rtol=0, atol=0)

    def _capture_decode(self, fb, q, kv):
        a = self.a
        forward = a.backend.forward_decode

        def decode():
            # Refresh the in-place writer's inputs on each replay.
            return [forward(q, *d.clone(), l, fb) for d, l in zip(kv, a.layers)]

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                decode()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = decode()
        return graph, outputs

    def _shrink(self, fb, kv, reused):
        a = self.a
        # Include masked tokens *inside* the last owned page.
        ignored = torch.cat((a.groups[0][5:], reused))
        dtype = torch.uint8 if a.fp8 else _DTYPE
        nan = torch.tensor(torch.nan, dtype=a.kv_cache_dtype).view(dtype).item()
        for i, data in enumerate(kv):
            physical = self._physical(ignored, i)
            for cache in self._cache(i):
                cache.view(dtype)[physical] = nan
            live = a.logical[i][0][:, 4]
            live[1].add_(1)
            data[:, 0].copy_(live)
            data[:, 1:].fill_(torch.nan)
        fb.seq_lens_cpu, fb.seq_lens_sum = torch.tensor([5, 1, 1]), 7
        fb.seq_lens.copy_(fb.seq_lens_cpu)
        fb.req_pool_indices[1:] = 0

    def _graph_decode(self):
        from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind

        a = self.a
        backend = a.backend
        backend.init_cuda_graph_state(3, 3)
        fb = self._batch(a.lengths)
        slots = torch.empty_like(fb.out_cache_loc)
        q = _randn(3, _HEADS * _DIM)
        kv = [torch.stack([p[:, -1] for p in pairs], 1) for pairs in a.logical]

        def tables():
            m = backend.forward_metadata
            return (m.kv_indices, m.swa_page_table) if a.window else (m.kv_indices,)

        def prepare(fresh):
            slots.zero_()
            slots[: fresh.batch_size].copy_(fresh.out_cache_loc)
            fresh.iteration_ids.bind_replay(fb, a.runner_ids, slots=slots)
            backend.init_forward_metadata_out_graph(fb)

        prepare(fb)
        pointers = [t.data_ptr() for t in tables()]
        saved = tuple(t.clone() for t in tables())
        backend.init_forward_metadata_out_graph(fb)
        torch.testing.assert_close(tables(), saved, rtol=0, atol=0)
        graph, outputs = self._capture_decode(fb, q, kv)

        def replay(lengths):
            self.assertEqual([t.data_ptr() for t in tables()], pointers)
            graph.replay()
            last = torch.stack([s[n - 1] for s, n in zip(a.live, lengths)])
            for i, out in enumerate(outputs):
                self._check(out, q, i, lengths)
                self._check_stored_values(kv[i][1, : len(lengths)], last, i)

        replay(a.lengths)
        reused, retired = self._compact()
        self._eager([3, 5, 4])
        self._eager()
        for pairs, (_, v) in zip(a.logical, kv):
            v.add_(1)  # Prove replay wrote to the relocated rows.
            for pair, value in zip(pairs, v):
                pair[1, -1].copy_(value)
        fresh = self._batch(a.lengths)
        # Exercise a table populated by another reader this iteration.
        a.runner_ids.read_table(fresh.iteration_ids)
        if a.window:
            a.runner_ids.read_table(
                fresh.iteration_ids, kind=IdSpaceKind.SLIDING_WINDOW
            )
        prepare(fresh)
        if retired:
            full, swa = tables()
            self.assertTrue((full[1, :retired] > 0).all().item())
            self.assertTrue((swa[1, :retired] == 0).all().item())
        replay(a.lengths)
        self._shrink(fb, kv, reused)
        prepare(self._batch([5]))
        backend.init_forward_metadata_out_graph(fb)
        used = _pages(5, a.page_size)
        for table in tables():
            self.assertFalse(table[0, used:].any().item())
            self.assertFalse(table[1:].any().item())
        replay([5])
        for cache in (*self._cache(0), *self._cache(1)):
            self.assertTrue(torch.isfinite(cache[0].float()).all().item())

    def test_relocation_prefill_and_captured_decode(self):
        # (fp8, window, page_size)
        cases = ((False, None, 1), (False, 32, 16), (True, None, 16),
                 (True, 32, 16), (True, 32, 64))  # fmt: skip
        for case in cases:
            with self.subTest(case=case), self._arena(*case):
                scales = ((0.25, 0.5), (0.5, 0.125))
                if case == (True, 32, 16):
                    scales = ((0.3, 0.7), (0.7, 0.3))
                self._populate(scales)
                self._eager(self.a.lengths, write=True)  # Cold prefill, real writer.
                self._eager([6, 7, 5])  # Cached/chunked prefill.
                self._eager()
                self._poison_sink()
                self._graph_decode()

    def test_unavailable_sink_safe_writer_is_rejected(self):
        from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend

        target = "sglang.kernels.ops.kvcache.kvcache.can_use_store_cache"
        for window in (None, 32):
            writer = patch(target, side_effect=[True, False] if window else [False])
            with self.subTest(window=window), self._arena(False, window, 1), writer:
                with self.assertRaisesRegex(RuntimeError, "JIT KV writer"):
                    AiterAttnBackend(self.a)


if __name__ == "__main__":
    unittest.main()
