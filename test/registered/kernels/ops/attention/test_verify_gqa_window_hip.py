"""Correctness tests for the ROCm gfx950 split-KV windowed GQA verify kernel."""

import gc
import unittest
import weakref
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.kernels.ops.attention.verify_gqa_window_hip import (
    GqaWindowVerifyHip,
    _get_runner,
    _is_gfx950_device,
    verify_gqa_window_hip_fwd,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.verify_gqa_window_hip_utils import (
    BF16_ATOL,
    BF16_RTOL,
)
from sglang.test.kernels.verify_gqa_window_hip_utils import (
    build_verify_gqa_inputs as _build_inputs,
)
from sglang.test.kernels.verify_gqa_window_hip_utils import (
    run_verify_gqa_window_hip,
)
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=25, suite="base-b-test-1-gpu-small-amd-mi35x")


@unittest.skipUnless(
    torch.cuda.is_available() and _is_gfx950_device(torch.cuda.current_device()),
    "verify_gqa_window_hip requires ROCm gfx950",
)
class TestVerifyGqaWindowHip(CustomTestCase):
    _run_verify = staticmethod(run_verify_gqa_window_hip)

    def test_kimi_k31_dspark_windowed_causal_and_noncausal_fp8_bf16_dot(self):
        h_q, h_kv, head_dim, swa = 12, 2, 64, 2047
        sm_scale = head_dim**-0.5
        cache = {}
        for is_causal in (True, False):
            for l_ext in (7, 5):
                for prefix_lens in (
                    [1],
                    [7],
                    [63],
                    [64],
                    [512],
                    [2047],
                    [0, 7, 512, 2047],
                ):
                    with self.subTest(
                        is_causal=is_causal, l_ext=l_ext, prefix_lens=prefix_lens
                    ):
                        (
                            q,
                            k,
                            v,
                            k_buffer,
                            v_buffer,
                            qo_indptr,
                            kv_indptr,
                            kv_indices,
                        ) = _build_inputs(
                            prefix_lens=prefix_lens,
                            l_ext=l_ext,
                            h_q=h_q,
                            head_dim=head_dim,
                            v_head_dim=head_dim,
                            h_kv=h_kv,
                            cache_dtype=torch.float8_e4m3fn,
                        )
                        ref = torch.empty_like(q)
                        extend_attention_fwd(
                            q,
                            k,
                            v,
                            ref,
                            k_buffer,
                            v_buffer,
                            qo_indptr,
                            kv_indptr,
                            kv_indices,
                            None,
                            is_causal,
                            None,
                            l_ext,
                            1.0,
                            1.0,
                            sm_scale=sm_scale,
                            sliding_window_size=swa,
                            bf16_dot=True,
                        )
                        out = torch.full_like(q, float("nan"))
                        ran = verify_gqa_window_hip_fwd(
                            q,
                            k,
                            v,
                            out,
                            k_buffer,
                            v_buffer,
                            qo_indptr,
                            kv_indptr,
                            kv_indices,
                            None,
                            is_causal,
                            None,
                            l_ext,
                            1.0,
                            1.0,
                            sm_scale=sm_scale,
                            sliding_window_size=swa,
                            allow_sliding_window=True,
                            bf16_dot=True,
                            runner_cache=cache,
                        )
                        self.assertTrue(ran)
                        torch.testing.assert_close(
                            out, ref, atol=BF16_ATOL, rtol=BF16_RTOL
                        )

    def test_int64_kv_indptr_large_batch_parity_and_graph_replay(self):
        """int64 index rails must stay finite and match extend_attention_fwd across
        all multi-tile split counts (bs 1..70) and distinct-layer HIP graph replays."""
        h_q, h_kv, head_dim, swa = 12, 2, 64, 2047
        sm_scale = head_dim**-0.5
        cache = {}
        cases = [
            (1, 7),
            (16, 7),
            (24, 7),
            (32, 7),
            (40, 5),
            (48, 4),
            (56, 4),
            (64, 4),
            (70, 4),
        ]
        for cache_dtype in (torch.float8_e4m3fn, torch.bfloat16):
            for bs, rows in cases:
                with self.subTest(cache_dtype=cache_dtype, bs=bs, rows=rows):
                    (
                        q,
                        k,
                        v,
                        k_buffer,
                        v_buffer,
                        qo_indptr,
                        kv_indptr,
                        kv_indices,
                    ) = _build_inputs(
                        prefix_lens=[swa] * bs,
                        l_ext=rows,
                        h_q=h_q,
                        head_dim=head_dim,
                        v_head_dim=head_dim,
                        h_kv=h_kv,
                        cache_dtype=cache_dtype,
                        idx_dtype=torch.int64,
                        shuffle_slots=True,
                    )
                    ref = torch.empty_like(q)
                    extend_attention_fwd(
                        q,
                        k,
                        v,
                        ref,
                        k_buffer,
                        v_buffer,
                        qo_indptr,
                        kv_indptr,
                        kv_indices,
                        None,
                        True,
                        None,
                        rows,
                        1.0,
                        1.0,
                        sm_scale=sm_scale,
                        sliding_window_size=swa,
                        bf16_dot=True,
                    )
                    out = torch.full_like(q, float("nan"))
                    ran = verify_gqa_window_hip_fwd(
                        q,
                        k,
                        v,
                        out,
                        k_buffer,
                        v_buffer,
                        qo_indptr,
                        kv_indptr,
                        kv_indices,
                        None,
                        True,
                        None,
                        rows,
                        1.0,
                        1.0,
                        sm_scale=sm_scale,
                        sliding_window_size=swa,
                        max_bs=bs + 8,
                        allow_sliding_window=True,
                        bf16_dot=True,
                        runner_cache=cache,
                    )
                    self.assertTrue(ran)
                    self.assertTrue(torch.isfinite(out).all())
                    torch.testing.assert_close(out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)
                    self.assertLess(
                        (out.float() - ref.float()).abs().max().item(), 5e-3
                    )

        # Capture 5 layers with distinct static inputs, mutate every layer in place,
        # poison all 5 outputs with NaN, replay, and check each against its own ref.
        for bs, rows, cache_dtype in (
            (48, 4, torch.float8_e4m3fn),
            (70, 4, torch.float8_e4m3fn),
            (48, 4, torch.bfloat16),
        ):
            with self.subTest(graph_bs=bs, rows=rows, cache_dtype=cache_dtype):
                layers = [
                    _build_inputs(
                        prefix_lens=[swa] * bs,
                        l_ext=rows,
                        h_q=h_q,
                        head_dim=head_dim,
                        v_head_dim=head_dim,
                        h_kv=h_kv,
                        cache_dtype=cache_dtype,
                        idx_dtype=torch.int64,
                        shuffle_slots=True,
                        seed=layer_idx,
                    )
                    for layer_idx in range(5)
                ]
                outs = [torch.full_like(layer[0], float("nan")) for layer in layers]
                graph_cache = {}
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for layer, o_buf in zip(layers, outs):
                        q, k, v, kb, vb, qo, kvp, kvi = layer
                        self.assertTrue(
                            verify_gqa_window_hip_fwd(
                                q,
                                k,
                                v,
                                o_buf,
                                kb,
                                vb,
                                qo,
                                kvp,
                                kvi,
                                None,
                                True,
                                None,
                                rows,
                                1.0,
                                1.0,
                                sm_scale=sm_scale,
                                sliding_window_size=swa,
                                max_bs=bs + 8,
                                allow_sliding_window=True,
                                bf16_dot=True,
                                runner_cache=graph_cache,
                            )
                        )
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    for layer, o_buf in zip(layers, outs):
                        q, k, v, kb, vb, qo, kvp, kvi = layer
                        self.assertTrue(
                            verify_gqa_window_hip_fwd(
                                q,
                                k,
                                v,
                                o_buf,
                                kb,
                                vb,
                                qo,
                                kvp,
                                kvi,
                                None,
                                True,
                                None,
                                rows,
                                1.0,
                                1.0,
                                sm_scale=sm_scale,
                                sliding_window_size=swa,
                                max_bs=bs + 8,
                                allow_sliding_window=True,
                                bf16_dot=True,
                                runner_cache=graph_cache,
                            )
                        )

                fresh_refs = []
                for layer_idx, (layer, o_buf) in enumerate(zip(layers, outs)):
                    q, k, v, kb, vb, qo, kvp, kvi = layer
                    q2, k2, v2, _, _, _, _, kvi2 = _build_inputs(
                        prefix_lens=[swa] * bs,
                        l_ext=rows,
                        h_q=h_q,
                        head_dim=head_dim,
                        v_head_dim=head_dim,
                        h_kv=h_kv,
                        cache_dtype=cache_dtype,
                        idx_dtype=torch.int64,
                        shuffle_slots=True,
                        seed=100 + layer_idx,
                    )
                    q.copy_(q2)
                    k.copy_(k2)
                    v.copy_(v2)
                    kvi.copy_(kvi2)
                    o_buf.fill_(float("nan"))
                    ref_i = torch.empty_like(q)
                    extend_attention_fwd(
                        q,
                        k,
                        v,
                        ref_i,
                        kb,
                        vb,
                        qo,
                        kvp,
                        kvi,
                        None,
                        True,
                        None,
                        rows,
                        1.0,
                        1.0,
                        sm_scale=sm_scale,
                        sliding_window_size=swa,
                        bf16_dot=True,
                    )
                    fresh_refs.append(ref_i)

                graph.replay()
                torch.cuda.synchronize()
                for o_buf, ref_i in zip(outs, fresh_refs):
                    self.assertTrue(torch.isfinite(o_buf).all())
                    torch.testing.assert_close(
                        o_buf, ref_i, atol=BF16_ATOL, rtol=BF16_RTOL
                    )

                # Mutate the captured int64 kv_indptr rail in place to mixed lengths
                # spanning empty, sub-tile, exact-tile, multi-tile, and full-window
                # prefixes, then replay the same graph and check full parity.
                mixed_cycle = (0, 63, 64, 65, swa)
                mixed_lens = [mixed_cycle[i % len(mixed_cycle)] for i in range(bs)]
                mixed_refs = []
                for layer_idx, (layer, o_buf) in enumerate(zip(layers, outs)):
                    q, k, v, kb, vb, qo, kvp, kvi = layer
                    q3, k3, v3, _, _, _, kvp3, kvi3 = _build_inputs(
                        prefix_lens=mixed_lens,
                        l_ext=rows,
                        h_q=h_q,
                        head_dim=head_dim,
                        v_head_dim=head_dim,
                        h_kv=h_kv,
                        cache_dtype=cache_dtype,
                        idx_dtype=torch.int64,
                        shuffle_slots=True,
                        seed=200 + layer_idx,
                    )
                    q.copy_(q3)
                    k.copy_(k3)
                    v.copy_(v3)
                    kvp.copy_(kvp3)
                    kvi[: kvi3.numel()].copy_(kvi3)
                    o_buf.fill_(float("nan"))
                    ref_i = torch.empty_like(q)
                    extend_attention_fwd(
                        q,
                        k,
                        v,
                        ref_i,
                        kb,
                        vb,
                        qo,
                        kvp,
                        kvi,
                        None,
                        True,
                        None,
                        rows,
                        1.0,
                        1.0,
                        sm_scale=sm_scale,
                        sliding_window_size=swa,
                        bf16_dot=True,
                    )
                    mixed_refs.append(ref_i)

                graph.replay()
                torch.cuda.synchronize()
                for o_buf, ref_i in zip(outs, mixed_refs):
                    self.assertTrue(torch.isfinite(o_buf).all())
                    torch.testing.assert_close(
                        o_buf, ref_i, atol=BF16_ATOL, rtol=BF16_RTOL
                    )

    def test_captured_graph_isolation_and_shared_pool_replay(self):
        """Captured graphs own isolated exact-sized scratch in their private graph
        pool: back-to-back captures on the same stream do not alias each other or
        eager scratch, eager growth frees old eager buffers without invalidating
        captured graphs, and destroying captured graphs releases their scratch."""
        h_q, h_kv, head_dim, rows, swa = 12, 2, 64, 7, 2047
        sm_scale = head_dim**-0.5
        local_cache = {}
        stream = torch.cuda.Stream()
        replay_stream = torch.cuda.Stream()

        q1, k1, v1, kb1, vb1, qo1, kvp1, kvi1 = _build_inputs(
            prefix_lens=[512, 512],
            l_ext=rows,
            h_q=h_q,
            head_dim=head_dim,
            v_head_dim=head_dim,
            h_kv=h_kv,
            cache_dtype=torch.float8_e4m3fn,
            seed=1,
        )
        q2, k2, v2, kb2, vb2, qo2, kvp2, kvi2 = _build_inputs(
            prefix_lens=[512, 512],
            l_ext=rows,
            h_q=h_q,
            head_dim=head_dim,
            v_head_dim=head_dim,
            h_kv=h_kv,
            cache_dtype=torch.float8_e4m3fn,
            seed=2,
        )
        o1 = torch.full_like(q1, float("nan"))
        o2 = torch.full_like(q2, float("nan"))

        # Warm up once on stream so Triton kernels are compiled before capture.
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.assertTrue(
                verify_gqa_window_hip_fwd(
                    q1,
                    k1,
                    v1,
                    o1,
                    kb1,
                    vb1,
                    qo1,
                    kvp1,
                    kvi1,
                    None,
                    True,
                    None,
                    rows,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    sliding_window_size=swa,
                    max_bs=4,
                    allow_sliding_window=True,
                    bf16_dot=True,
                    runner_cache=local_cache,
                )
            )
            eager_runner = next(iter(local_cache.values()))
            eager_refs = (
                weakref.ref(eager_runner.att_out),
                weakref.ref(eager_runner.att_max),
                weakref.ref(eager_runner.att_sum),
            )
            del eager_runner
        torch.cuda.synchronize()

        # Back-to-back captures on the same stream with NO eager call between them.
        graph1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph1, stream=stream):
            self.assertTrue(
                verify_gqa_window_hip_fwd(
                    q1,
                    k1,
                    v1,
                    o1,
                    kb1,
                    vb1,
                    qo1,
                    kvp1,
                    kvi1,
                    None,
                    True,
                    None,
                    rows,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    sliding_window_size=swa,
                    max_bs=4,
                    allow_sliding_window=True,
                    bf16_dot=True,
                    runner_cache=local_cache,
                )
            )
        graph2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph2, stream=stream):
            self.assertTrue(
                verify_gqa_window_hip_fwd(
                    q2,
                    k2,
                    v2,
                    o2,
                    kb2,
                    vb2,
                    qo2,
                    kvp2,
                    kvi2,
                    None,
                    True,
                    None,
                    rows,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    sliding_window_size=swa,
                    max_bs=4,
                    allow_sliding_window=True,
                    bf16_dot=True,
                    runner_cache=local_cache,
                )
            )

        # Grow eager workspace on stream; old eager buffers are freed immediately
        # while graph1/graph2 retain their own private pool allocations.
        q_big, k_big, v_big, kb_big, vb_big, qo_big, kvp_big, kvi_big = _build_inputs(
            prefix_lens=[512] * 10,
            l_ext=rows,
            h_q=h_q,
            head_dim=head_dim,
            v_head_dim=head_dim,
            h_kv=h_kv,
            cache_dtype=torch.float8_e4m3fn,
            seed=3,
        )
        o_big = torch.full_like(q_big, float("nan"))
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.assertTrue(
                verify_gqa_window_hip_fwd(
                    q_big,
                    k_big,
                    v_big,
                    o_big,
                    kb_big,
                    vb_big,
                    qo_big,
                    kvp_big,
                    kvi_big,
                    None,
                    True,
                    None,
                    rows,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    sliding_window_size=swa,
                    max_bs=16,
                    allow_sliding_window=True,
                    bf16_dot=True,
                    runner_cache=local_cache,
                )
            )
        torch.cuda.synchronize()
        gc.collect()
        for ref in eager_refs:
            self.assertIsNone(ref())

        # Replay graph1 and graph2 concurrently on separate streams with mutated inputs.
        q1_new, k1_new, v1_new, _, _, _, _, _ = _build_inputs(
            prefix_lens=[512, 512],
            l_ext=rows,
            h_q=h_q,
            head_dim=head_dim,
            v_head_dim=head_dim,
            h_kv=h_kv,
            cache_dtype=torch.float8_e4m3fn,
            seed=11,
        )
        q2_new, k2_new, v2_new, _, _, _, _, _ = _build_inputs(
            prefix_lens=[512, 512],
            l_ext=rows,
            h_q=h_q,
            head_dim=head_dim,
            v_head_dim=head_dim,
            h_kv=h_kv,
            cache_dtype=torch.float8_e4m3fn,
            seed=12,
        )
        q1.copy_(q1_new)
        k1.copy_(k1_new)
        v1.copy_(v1_new)
        q2.copy_(q2_new)
        k2.copy_(k2_new)
        v2.copy_(v2_new)
        o1.fill_(float("nan"))
        o2.fill_(float("nan"))

        ref1 = torch.empty_like(q1)
        ref2 = torch.empty_like(q2)
        extend_attention_fwd(
            q1,
            k1,
            v1,
            ref1,
            kb1,
            vb1,
            qo1,
            kvp1,
            kvi1,
            None,
            True,
            None,
            rows,
            1.0,
            1.0,
            sm_scale=sm_scale,
            sliding_window_size=swa,
            bf16_dot=True,
        )
        extend_attention_fwd(
            q2,
            k2,
            v2,
            ref2,
            kb2,
            vb2,
            qo2,
            kvp2,
            kvi2,
            None,
            True,
            None,
            rows,
            1.0,
            1.0,
            sm_scale=sm_scale,
            sliding_window_size=swa,
            bf16_dot=True,
        )
        ready = torch.cuda.current_stream().record_event()
        with torch.cuda.stream(stream):
            stream.wait_event(ready)
            graph1.replay()
        with torch.cuda.stream(replay_stream):
            replay_stream.wait_event(ready)
            graph2.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.isfinite(o1).all())
        self.assertTrue(torch.isfinite(o2).all())
        torch.testing.assert_close(o1, ref1, atol=BF16_ATOL, rtol=BF16_RTOL)
        torch.testing.assert_close(o2, ref2, atol=BF16_ATOL, rtol=BF16_RTOL)

        # Two graphs sharing an explicit pool replay sequentially without error.
        shared_pool = torch.cuda.graph_pool_handle()
        shared_g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(shared_g1, pool=shared_pool, stream=stream):
            self.assertTrue(
                verify_gqa_window_hip_fwd(
                    q1,
                    k1,
                    v1,
                    o1,
                    kb1,
                    vb1,
                    qo1,
                    kvp1,
                    kvi1,
                    None,
                    True,
                    None,
                    rows,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    sliding_window_size=swa,
                    max_bs=4,
                    allow_sliding_window=True,
                    bf16_dot=True,
                    runner_cache=local_cache,
                )
            )
        shared_g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(shared_g2, pool=shared_pool, stream=stream):
            self.assertTrue(
                verify_gqa_window_hip_fwd(
                    q2,
                    k2,
                    v2,
                    o2,
                    kb2,
                    vb2,
                    qo2,
                    kvp2,
                    kvi2,
                    None,
                    True,
                    None,
                    rows,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    sliding_window_size=swa,
                    max_bs=4,
                    allow_sliding_window=True,
                    bf16_dot=True,
                    runner_cache=local_cache,
                )
            )
        with torch.cuda.stream(stream):
            o1.fill_(float("nan"))
            o2.fill_(float("nan"))
            shared_g1.replay()
            shared_g2.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(o1, ref1, atol=BF16_ATOL, rtol=BF16_RTOL)
        torch.testing.assert_close(o2, ref2, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_destroying_captured_graphs_releases_pool_memory(self):
        """Destroying captured graphs must release all scratch pool segments."""
        h_q, h_kv, head_dim, rows, swa = 12, 2, 64, 7, 2047
        sm_scale = head_dim**-0.5
        stream = torch.cuda.Stream()
        q1, k1, v1, kb1, vb1, qo1, kvp1, kvi1 = _build_inputs(
            prefix_lens=[512, 512],
            l_ext=rows,
            h_q=h_q,
            head_dim=head_dim,
            v_head_dim=head_dim,
            h_kv=h_kv,
            cache_dtype=torch.float8_e4m3fn,
            seed=1,
        )
        o1 = torch.full_like(q1, float("nan"))
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        def _pool_reserved_bytes(pool_ids):
            return sum(
                seg["total_size"]
                for seg in torch.cuda.memory_snapshot()
                if tuple(seg["segment_pool_id"]) in pool_ids
            )

        cycle_cache = {}
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.assertTrue(
                verify_gqa_window_hip_fwd(
                    q1,
                    k1,
                    v1,
                    o1,
                    kb1,
                    vb1,
                    qo1,
                    kvp1,
                    kvi1,
                    None,
                    True,
                    None,
                    rows,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    sliding_window_size=swa,
                    max_bs=256,
                    allow_sliding_window=True,
                    bf16_dot=True,
                    runner_cache=cycle_cache,
                )
            )
        torch.cuda.synchronize()
        seen_pools = set()
        for _ in range(5):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                self.assertTrue(
                    verify_gqa_window_hip_fwd(
                        q1,
                        k1,
                        v1,
                        o1,
                        kb1,
                        vb1,
                        qo1,
                        kvp1,
                        kvi1,
                        None,
                        True,
                        None,
                        rows,
                        1.0,
                        1.0,
                        sm_scale=sm_scale,
                        sliding_window_size=swa,
                        max_bs=256,
                        allow_sliding_window=True,
                        bf16_dot=True,
                        runner_cache=cycle_cache,
                    )
                )
            pool_id = tuple(g.pool())
            seen_pools.add(pool_id)
            g.replay()
            torch.cuda.synchronize()
            self.assertGreater(_pool_reserved_bytes({pool_id}), 0)
            del g
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self.assertEqual(_pool_reserved_bytes({pool_id}), 0)
        self.assertEqual(_pool_reserved_bytes(seen_pools), 0)

    def test_large_row_tiles_compile_and_match_reference(self):
        """Admitted shapes with BLOCK_H * L_EXT > 64 use num_stages=1 and match
        extend_attention_fwd without aborting Triton 3.7.0 LLVM compilation."""
        for head_dim, h_q, h_kv, bs, rows in (
            (128, 16, 1, 1, 64),
            (64, 12, 2, 2, 16),
            (64, 12, 2, 1, 64),
            (64, 12, 2, 24, 33),
            (64, 12, 3, 2, 64),
            (128, 16, 1, 2, 32),
        ):
            with self.subTest(head_dim=head_dim, h_q=h_q, h_kv=h_kv, bs=bs, rows=rows):
                q, k, v, kb, vb, qo, kvp, kvi = _build_inputs(
                    prefix_lens=[128] * bs,
                    l_ext=rows,
                    h_q=h_q,
                    head_dim=head_dim,
                    v_head_dim=head_dim,
                    h_kv=h_kv,
                    cache_dtype=torch.bfloat16,
                )
                ref = torch.empty_like(q)
                extend_attention_fwd(
                    q,
                    k,
                    v,
                    ref,
                    kb,
                    vb,
                    qo,
                    kvp,
                    kvi,
                    None,
                    True,
                    None,
                    rows,
                    1.0,
                    1.0,
                    sm_scale=head_dim**-0.5,
                    sliding_window_size=127,
                    bf16_dot=True,
                )
                out = torch.full_like(q, float("nan"))
                ran = verify_gqa_window_hip_fwd(
                    q,
                    k,
                    v,
                    out,
                    kb,
                    vb,
                    qo,
                    kvp,
                    kvi,
                    None,
                    True,
                    None,
                    rows,
                    1.0,
                    1.0,
                    sm_scale=head_dim**-0.5,
                    sliding_window_size=127,
                    allow_sliding_window=True,
                    bf16_dot=True,
                )
                self.assertTrue(ran)
                self.assertTrue(torch.isfinite(out).all())
                torch.testing.assert_close(out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_failed_growth_preserves_capacity_and_retry_succeeds(self):
        """A mid-growth allocation failure must leave max_bs and all three partial
        buffers at the previous generation so a later retry grows cleanly."""
        runner = GqaWindowVerifyHip(
            4, 12, 64, 64, 7, device="cuda", block_h=8, kv_group_num=6
        )
        orig_out, orig_max, orig_sum = runner.att_out, runner.att_max, runner.att_sum
        real_empty = torch.empty
        call_count = 0

        def _flaky_empty(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise MemoryError("injected OOM on second buffer")
            return real_empty(*args, **kwargs)

        with patch("torch.empty", side_effect=_flaky_empty):
            with self.assertRaises(MemoryError):
                runner.grow_buffers(16)

        self.assertEqual(runner.max_bs, 4)
        self.assertIs(runner.att_out, orig_out)
        self.assertIs(runner.att_max, orig_max)
        self.assertIs(runner.att_sum, orig_sum)

        runner.grow_buffers(16)
        self.assertEqual(runner.max_bs, 16)
        self.assertIsNot(runner.att_out, orig_out)
        self.assertIsNot(runner.att_max, orig_max)
        self.assertIsNot(runner.att_sum, orig_sum)

    def test_captured_graph_replay_on_other_stream_isolated_from_eager_scratch(self):
        """Eager scratch and captured-graph partials must never alias across streams."""
        h_q, h_kv, head_dim, rows, swa = 12, 2, 64, 4, 127
        sm_scale = head_dim**-0.5
        capture_stream = torch.cuda.Stream()
        replay_stream = torch.cuda.Stream()
        cache = {}
        q_g, k_g, v_g, kb_g, vb_g, qo_g, kvp_g, kvi_g = _build_inputs(
            prefix_lens=[128],
            l_ext=rows,
            h_q=h_q,
            head_dim=head_dim,
            v_head_dim=head_dim,
            h_kv=h_kv,
            cache_dtype=torch.bfloat16,
            seed=21,
        )
        q_e, k_e, v_e, kb_e, vb_e, qo_e, kvp_e, kvi_e = _build_inputs(
            prefix_lens=[128],
            l_ext=rows,
            h_q=h_q,
            head_dim=head_dim,
            v_head_dim=head_dim,
            h_kv=h_kv,
            cache_dtype=torch.bfloat16,
            seed=22,
        )
        o_g = torch.full_like(q_g, float("nan"))
        o_e = torch.full_like(q_e, float("nan"))
        ref_g = torch.empty_like(q_g)
        ref_e = torch.empty_like(q_e)
        extend_attention_fwd(
            q_g,
            k_g,
            v_g,
            ref_g,
            kb_g,
            vb_g,
            qo_g,
            kvp_g,
            kvi_g,
            None,
            True,
            None,
            rows,
            1.0,
            1.0,
            sm_scale=sm_scale,
            sliding_window_size=swa,
            bf16_dot=True,
        )
        extend_attention_fwd(
            q_e,
            k_e,
            v_e,
            ref_e,
            kb_e,
            vb_e,
            qo_e,
            kvp_e,
            kvi_e,
            None,
            True,
            None,
            rows,
            1.0,
            1.0,
            sm_scale=sm_scale,
            sliding_window_size=swa,
            bf16_dot=True,
        )

        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            self.assertTrue(
                verify_gqa_window_hip_fwd(
                    q_g,
                    k_g,
                    v_g,
                    o_g,
                    kb_g,
                    vb_g,
                    qo_g,
                    kvp_g,
                    kvi_g,
                    None,
                    True,
                    None,
                    rows,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    sliding_window_size=swa,
                    max_bs=4,
                    allow_sliding_window=True,
                    bf16_dot=True,
                    runner_cache=cache,
                )
            )
        capture_stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            self.assertTrue(
                verify_gqa_window_hip_fwd(
                    q_g,
                    k_g,
                    v_g,
                    o_g,
                    kb_g,
                    vb_g,
                    qo_g,
                    kvp_g,
                    kvi_g,
                    None,
                    True,
                    None,
                    rows,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    sliding_window_size=swa,
                    max_bs=4,
                    allow_sliding_window=True,
                    bf16_dot=True,
                    runner_cache=cache,
                )
            )

        o_g.fill_(float("nan"))
        o_e.fill_(float("nan"))
        ready = torch.cuda.current_stream().record_event()
        with torch.cuda.stream(capture_stream):
            capture_stream.wait_event(ready)
            self.assertTrue(
                verify_gqa_window_hip_fwd(
                    q_e,
                    k_e,
                    v_e,
                    o_e,
                    kb_e,
                    vb_e,
                    qo_e,
                    kvp_e,
                    kvi_e,
                    None,
                    True,
                    None,
                    rows,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    sliding_window_size=swa,
                    max_bs=4,
                    allow_sliding_window=True,
                    bf16_dot=True,
                    runner_cache=cache,
                )
            )
        with torch.cuda.stream(replay_stream):
            replay_stream.wait_event(ready)
            graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(o_g, ref_g, atol=BF16_ATOL, rtol=BF16_RTOL)
        torch.testing.assert_close(o_e, ref_e, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_noncontiguous_metadata_rails_sm_scale_zero_and_validation_gates(self):
        h_q, h_kv, head_dim, rows = 12, 2, 64, 4
        sm_scale = head_dim**-0.5
        q, k, v, kb, vb, qo, kvp, kvi = _build_inputs(
            prefix_lens=[64],
            l_ext=rows,
            h_q=h_q,
            head_dim=head_dim,
            v_head_dim=head_dim,
            h_kv=h_kv,
            cache_dtype=torch.bfloat16,
        )
        # Stride-2 kv_indices view must produce the same result as contiguous.
        kvi_padded = torch.zeros(kvi.numel() * 2, dtype=kvi.dtype, device=kvi.device)
        kvi_padded[::2] = kvi
        kvi_strided = kvi_padded[::2]
        self.assertEqual(kvi_strided.stride(0), 2)

        ref = torch.empty_like(q)
        extend_attention_fwd(
            q,
            k,
            v,
            ref,
            kb,
            vb,
            qo,
            kvp,
            kvi,
            None,
            True,
            None,
            rows,
            1.0,
            1.0,
            sm_scale=sm_scale,
            sliding_window_size=2047,
            bf16_dot=True,
        )
        out = torch.full_like(q, float("nan"))
        self.assertTrue(
            verify_gqa_window_hip_fwd(
                q,
                k,
                v,
                out,
                kb,
                vb,
                qo,
                kvp,
                kvi_strided,
                None,
                True,
                None,
                rows,
                1.0,
                1.0,
                sm_scale=sm_scale,
                sliding_window_size=2047,
                allow_sliding_window=True,
                bf16_dot=True,
            )
        )
        torch.testing.assert_close(out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)

        # Explicit sm_scale=0.0 must match extend_attention_fwd (falls back to 1/sqrt(D)).
        ref_zero = torch.empty_like(q)
        extend_attention_fwd(
            q,
            k,
            v,
            ref_zero,
            kb,
            vb,
            qo,
            kvp,
            kvi,
            None,
            True,
            None,
            rows,
            1.0,
            1.0,
            sm_scale=0.0,
            sliding_window_size=2047,
            bf16_dot=True,
        )
        out_zero = torch.full_like(q, float("nan"))
        self.assertTrue(
            verify_gqa_window_hip_fwd(
                q,
                k,
                v,
                out_zero,
                kb,
                vb,
                qo,
                kvp,
                kvi,
                None,
                True,
                None,
                rows,
                1.0,
                1.0,
                sm_scale=0.0,
                sliding_window_size=2047,
                allow_sliding_window=True,
                bf16_dot=True,
            )
        )
        torch.testing.assert_close(out_zero, ref_zero, atol=BF16_ATOL, rtol=BF16_RTOL)

        # Custom mask must be declined for both windowed and non-windowed causal calls.
        custom_mask = torch.ones((rows * (64 + rows),), dtype=torch.bool, device="cuda")
        for swa, allow_swa in ((2047, True), (-1, False)):
            self.assertFalse(
                verify_gqa_window_hip_fwd(
                    q,
                    k,
                    v,
                    out,
                    kb,
                    vb,
                    qo,
                    kvp,
                    kvi,
                    custom_mask,
                    True,
                    None,
                    rows,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    sliding_window_size=swa,
                    allow_sliding_window=allow_swa,
                )
            )

        # FP8 KV cache without bf16_dot must be declined.
        self.assertFalse(
            verify_gqa_window_hip_fwd(
                q,
                k,
                v,
                out,
                kb.to(torch.float8_e4m3fn),
                vb.to(torch.float8_e4m3fn),
                qo,
                kvp,
                kvi,
                None,
                True,
                None,
                rows,
                1.0,
                1.0,
                sm_scale=sm_scale,
                sliding_window_size=2047,
                allow_sliding_window=True,
                bf16_dot=False,
            )
        )

        # Mismatched draft V head count and unsupported int32 Q/K/V must be declined.
        self.assertFalse(
            verify_gqa_window_hip_fwd(
                q,
                k,
                v[:, :1, :],
                out,
                kb,
                vb,
                qo,
                kvp,
                kvi,
                None,
                True,
                None,
                rows,
                1.0,
                1.0,
                sm_scale=sm_scale,
                sliding_window_size=2047,
                allow_sliding_window=True,
            )
        )
        self.assertFalse(
            verify_gqa_window_hip_fwd(
                q.to(torch.int32),
                k.to(torch.int32),
                v.to(torch.int32),
                out.to(torch.int32),
                kb,
                vb,
                qo,
                kvp,
                kvi,
                None,
                True,
                None,
                rows,
                1.0,
                1.0,
                sm_scale=sm_scale,
                sliding_window_size=2047,
                allow_sliding_window=True,
            )
        )

        # Unvalidated large head dims (e.g. D=Dv=512 exceeding 160 KB LDS) must decline.
        d512_q = torch.empty((rows, 8, 512), dtype=q.dtype, device="cuda")
        d512_kv = torch.empty((rows, 1, 512), dtype=q.dtype, device="cuda")
        d512_buf = torch.empty((64, 1, 512), dtype=q.dtype, device="cuda")
        self.assertFalse(
            verify_gqa_window_hip_fwd(
                d512_q,
                d512_kv,
                d512_kv,
                torch.empty_like(d512_q),
                d512_buf,
                d512_buf,
                qo,
                kvp,
                kvi,
                None,
                True,
                None,
                rows,
                1.0,
                1.0,
                sm_scale=512**-0.5,
                sliding_window_size=-1,
                allow_sliding_window=False,
            )
        )

        # Oversized max_len_extend must be declined before compilation.
        big_rows = 2048
        big_q = torch.empty((big_rows, h_q, head_dim), dtype=q.dtype, device="cuda")
        big_k = torch.empty((big_rows, h_kv, head_dim), dtype=q.dtype, device="cuda")
        big_v = torch.empty((big_rows, h_kv, head_dim), dtype=q.dtype, device="cuda")
        big_o = torch.empty_like(big_q)
        big_qo = torch.tensor([0, big_rows], dtype=torch.int32, device="cuda")
        self.assertFalse(
            verify_gqa_window_hip_fwd(
                big_q,
                big_k,
                big_v,
                big_o,
                kb,
                vb,
                big_qo,
                kvp,
                kvi,
                None,
                True,
                None,
                big_rows,
                1.0,
                1.0,
                sm_scale=sm_scale,
                sliding_window_size=-1,
                allow_sliding_window=False,
            )
        )

        # Device scalars and non-finite / overflowing scales must decline without sync.
        dev_one = torch.tensor(1.0, device="cuda")
        dev_int = torch.tensor(rows, dtype=torch.int32, device="cuda")
        bad_kwargs_list = [
            {"max_len_extend": dev_int},
            {"k_scale": dev_one},
            {"v_scale": "bad"},
            {"k_scale": float("nan")},
            {"v_scale": float("inf")},
            {"k_scale": 10**400},
            {"k_scale": 2.0**128},
            {"v_scale": 2.0**128},
            {"sm_scale": 2.0**128},
            {"sm_scale": 1.0 + 5 * 2**-26, "k_scale": 3.402823212855202e38},
            {"sliding_window_size": dev_int},
            {"logit_cap": dev_one},
            {"xai_temperature_len": dev_int},
            {"max_bs": dev_int},
            {"sliding_window_size": 2**100},
            {"max_bs": 2**100},
            {"max_bs": 0},
        ]
        for bad_kw in bad_kwargs_list:
            call_kw = dict(
                max_len_extend=rows,
                k_scale=1.0,
                v_scale=1.0,
                sm_scale=sm_scale,
                logit_cap=0.0,
                sliding_window_size=2047,
                xai_temperature_len=-1,
                max_bs=8,
                allow_sliding_window=True,
            )
            call_kw.update(bad_kw)
            self.assertFalse(
                verify_gqa_window_hip_fwd(
                    q,
                    k,
                    v,
                    out,
                    kb,
                    vb,
                    qo,
                    kvp,
                    kvi,
                    None,
                    True,
                    None,
                    call_kw["max_len_extend"],
                    call_kw["k_scale"],
                    call_kw["v_scale"],
                    sm_scale=call_kw["sm_scale"],
                    logit_cap=call_kw["logit_cap"],
                    sliding_window_size=call_kw["sliding_window_size"],
                    xai_temperature_len=call_kw["xai_temperature_len"],
                    max_bs=call_kw["max_bs"],
                    allow_sliding_window=call_kw["allow_sliding_window"],
                ),
                f"expected decline for {bad_kw}",
            )

    def test_kimi_k31_dspark_windowed_padded_six_head_tile_large_bs(self):
        h_q, h_kv, head_dim, l_ext, swa = 12, 2, 64, 7, 2047
        sm_scale = head_dim**-0.5
        cache = {}
        for bs in (2, 8, 32):
            with self.subTest(bs=bs):
                prefix_lens = [((i * 197 + 63) % swa) + 1 for i in range(bs)]
                (
                    q,
                    k,
                    v,
                    k_buffer,
                    v_buffer,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                ) = _build_inputs(
                    prefix_lens=prefix_lens,
                    l_ext=l_ext,
                    h_q=h_q,
                    head_dim=head_dim,
                    v_head_dim=head_dim,
                    h_kv=h_kv,
                    cache_dtype=torch.float8_e4m3fn,
                )
                ref = torch.empty_like(q)
                extend_attention_fwd(
                    q,
                    k,
                    v,
                    ref,
                    k_buffer,
                    v_buffer,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    None,
                    True,
                    None,
                    l_ext,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    sliding_window_size=swa,
                    bf16_dot=True,
                )
                out = torch.full_like(q, float("nan"))
                ran = verify_gqa_window_hip_fwd(
                    q,
                    k,
                    v,
                    out,
                    k_buffer,
                    v_buffer,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    None,
                    True,
                    None,
                    l_ext,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    sliding_window_size=swa,
                    allow_sliding_window=True,
                    bf16_dot=True,
                    runner_cache=cache,
                )
                self.assertTrue(ran)
                torch.testing.assert_close(out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)

        runner_bs1 = _get_runner(
            256,
            12,
            64,
            64,
            7,
            torch.device("cuda"),
            kv_group_num=6,
            bs=1,
            runner_cache=cache,
        )
        runner_bs2 = _get_runner(
            256,
            12,
            64,
            64,
            7,
            torch.device("cuda"),
            kv_group_num=6,
            bs=2,
            runner_cache=cache,
        )
        self.assertIsNotNone(runner_bs1)
        self.assertIsNotNone(runner_bs2)
        self.assertEqual(runner_bs1.block_h, 2)
        self.assertEqual(runner_bs1.max_bs, 1)
        self.assertEqual(runner_bs2.block_h, 8)
        self.assertEqual(runner_bs2.tiles_per_group, 1)
        self.assertEqual(runner_bs2.n_head_blocks, 2)
        self.assertGreaterEqual(runner_bs2.max_bs, 256)

    def test_kimi_k31_dspark_window_2047_boundary_and_wrapped_ring(self):
        h_q, h_kv, head_dim, l_ext, swa = 12, 2, 64, 7, 2047
        sm_scale = head_dim**-0.5
        (
            q,
            k,
            v,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            kv_indices,
        ) = _build_inputs(
            prefix_lens=[swa],
            l_ext=l_ext,
            h_q=h_q,
            head_dim=head_dim,
            v_head_dim=head_dim,
            h_kv=h_kv,
            cache_dtype=torch.bfloat16,
        )
        ring_order = torch.roll(kv_indices, shifts=513)
        q.zero_()
        q[:, :, 0] = 4.0
        k.zero_()
        v.zero_()
        k_buffer.zero_()
        v_buffer.zero_()
        for pos in range(6):
            slot = int(ring_order[pos].item())
            k_buffer[slot, :, 0] = 4.0
            v_buffer[slot, :, 0] = float(pos + 1)

        ref = torch.empty_like(q)
        extend_attention_fwd(
            q,
            k,
            v,
            ref,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            ring_order,
            None,
            True,
            None,
            l_ext,
            1.0,
            1.0,
            sm_scale=sm_scale,
            sliding_window_size=swa,
            bf16_dot=True,
        )
        out = torch.full_like(q, float("nan"))
        ran = verify_gqa_window_hip_fwd(
            q,
            k,
            v,
            out,
            k_buffer,
            v_buffer,
            qo_indptr,
            kv_indptr,
            ring_order,
            None,
            True,
            None,
            l_ext,
            1.0,
            1.0,
            sm_scale=sm_scale,
            sliding_window_size=swa,
            allow_sliding_window=True,
            bf16_dot=True,
        )
        self.assertTrue(ran)
        torch.testing.assert_close(out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)
        torch.testing.assert_close(
            out[6, :, 0], torch.zeros_like(out[6, :, 0]), atol=1e-3, rtol=0.0
        )

    def test_non_windowed_empty_prefix_row_and_mha_group_one(self):
        for h_q, h_kv in ((12, 2), (2, 2)):
            with self.subTest(h_q=h_q, h_kv=h_kv):
                (
                    q,
                    k,
                    v,
                    k_buffer,
                    v_buffer,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                ) = _build_inputs(
                    prefix_lens=[0, 128],
                    l_ext=7,
                    h_q=h_q,
                    head_dim=64,
                    v_head_dim=64,
                    h_kv=h_kv,
                    cache_dtype=torch.bfloat16,
                )
                ref = torch.empty_like(q)
                extend_attention_fwd(
                    q,
                    k,
                    v,
                    ref,
                    k_buffer,
                    v_buffer,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    None,
                    True,
                    None,
                    7,
                    1.0,
                    1.0,
                    sm_scale=64**-0.5,
                    sliding_window_size=-1,
                )
                out = torch.full_like(q, float("nan"))
                ran = verify_gqa_window_hip_fwd(
                    q,
                    k,
                    v,
                    out,
                    k_buffer,
                    v_buffer,
                    qo_indptr,
                    kv_indptr,
                    kv_indices,
                    None,
                    True,
                    None,
                    7,
                    1.0,
                    1.0,
                    sm_scale=64**-0.5,
                    sliding_window_size=-1,
                    allow_sliding_window=False,
                )
                self.assertTrue(ran)
                torch.testing.assert_close(out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_eager_scratch_grows_from_live_batch_size(self):
        """Eager scratch must size from live bs rather than pool capacity max_bs."""
        l_ext, h_q, h_kv, hd = 7, 12, 2, 64
        demand_cache = {}
        q2, k2, v2, kb2, vb2, qo2, kvp2, kvi2 = _build_inputs(
            prefix_lens=[64, 64],
            l_ext=l_ext,
            h_q=h_q,
            head_dim=hd,
            v_head_dim=hd,
            h_kv=h_kv,
            cache_dtype=torch.bfloat16,
        )
        ran2, _ = self._run_verify(
            q2,
            k2,
            v2,
            kb2,
            vb2,
            qo2,
            kvp2,
            kvi2,
            l_ext=l_ext,
            sm_scale=hd**-0.5,
            max_bs=4096,
            runner_cache=demand_cache,
        )
        self.assertTrue(ran2)
        self.assertEqual(len(demand_cache), 1)
        runner = next(iter(demand_cache.values()))
        scratch_bytes = (
            runner.att_out.nbytes + runner.att_max.nbytes + runner.att_sum.nbytes
        )
        self.assertEqual(runner.max_bs, 2)
        self.assertLess(scratch_bytes, 16 * 1024 * 1024)

        q16, k16, v16, kb16, vb16, qo16, kvp16, kvi16 = _build_inputs(
            prefix_lens=[64] * 16,
            l_ext=l_ext,
            h_q=h_q,
            head_dim=hd,
            v_head_dim=hd,
            h_kv=h_kv,
            cache_dtype=torch.bfloat16,
        )
        ref16 = torch.empty_like(q16)
        extend_attention_fwd(
            q16,
            k16,
            v16,
            ref16,
            kb16,
            vb16,
            qo16,
            kvp16,
            kvi16,
            None,
            True,
            None,
            l_ext,
            1.0,
            1.0,
            sm_scale=hd**-0.5,
            sliding_window_size=-1,
            bf16_dot=True,
        )
        ran16, out16 = self._run_verify(
            q16,
            k16,
            v16,
            kb16,
            vb16,
            qo16,
            kvp16,
            kvi16,
            l_ext=l_ext,
            sm_scale=hd**-0.5,
            max_bs=4096,
            runner_cache=demand_cache,
        )
        self.assertTrue(ran16)
        self.assertEqual(runner.max_bs, 16)
        torch.testing.assert_close(out16, ref16, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_mismatched_non_fp8_query_cache_dtypes_declined(self):
        """Mismatched non-FP8 query/cache dtypes (e.g. FP16 Q + BF16 cache) decline."""
        h_q, h_kv, hd = 12, 2, 64
        for q_dtype, c_dtype in (
            (torch.float16, torch.bfloat16),
            (torch.bfloat16, torch.float16),
        ):
            with self.subTest(q_dtype=q_dtype, c_dtype=c_dtype):
                qm = torch.ones((1, h_q, hd), device="cuda", dtype=q_dtype)
                km = torch.ones((1, h_kv, hd), device="cuda", dtype=q_dtype)
                vm = torch.zeros((1, h_kv, hd), device="cuda", dtype=q_dtype)
                kbm = torch.ones((1, h_kv, hd), device="cuda", dtype=c_dtype)
                vbm = torch.full(
                    (1, h_kv, hd),
                    65536.0 if c_dtype == torch.bfloat16 else 1.0,
                    device="cuda",
                    dtype=c_dtype,
                )
                ran, _ = self._run_verify(
                    qm,
                    km,
                    vm,
                    kbm,
                    vbm,
                    torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
                    torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
                    torch.tensor([0], dtype=torch.int32, device="cuda"),
                    l_ext=1,
                    sm_scale=1.0,
                )
                self.assertFalse(ran)


if __name__ == "__main__":
    unittest.main()
