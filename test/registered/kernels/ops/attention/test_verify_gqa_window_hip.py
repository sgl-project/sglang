"""Correctness tests for the ROCm gfx950 split-KV windowed GQA verify kernel."""

import gc
import unittest
import weakref
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.verify_gqa_window_hip import (
    GqaWindowVerifyHip,
    is_gfx950_device,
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
    run_extend_attention_reference,
    run_verify_gqa_window_hip,
)
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=25, suite="base-b-test-1-gpu-small-amd-mi35x")

# Kimi K3.1 DSpark draft attention: 12 query heads over 2 KV heads, D=64, window 2047.
_H_Q, _H_KV, _HEAD_DIM, _SWA = 12, 2, 64, 2047
_SM_SCALE = _HEAD_DIM**-0.5
_FP8 = torch.float8_e4m3fn


def _kimi_inputs(prefix_lens, l_ext, **kwargs):
    return _build_inputs(
        prefix_lens=prefix_lens,
        l_ext=l_ext,
        h_q=_H_Q,
        head_dim=_HEAD_DIM,
        v_head_dim=_HEAD_DIM,
        h_kv=_H_KV,
        **kwargs,
    )


def _reference(layer, *, l_ext, swa=_SWA, sm_scale=_SM_SCALE, **kwargs):
    return run_extend_attention_reference(
        *layer, l_ext=l_ext, sm_scale=sm_scale, swa=swa, **kwargs
    )


def _verify(layer, *, l_ext, swa=_SWA, sm_scale=_SM_SCALE, **kwargs):
    return run_verify_gqa_window_hip(
        *layer, l_ext=l_ext, sm_scale=sm_scale, swa=swa, **kwargs
    )


def _refresh_inputs(layer, out, fresh, *, l_ext, swa=_SWA):
    """Copy fresh q/k/v/kv rails into the captured layer in place; return its reference."""
    q, k, v, _, _, _, kvp, kvi = layer
    q2, k2, v2, _, _, _, kvp2, kvi2 = fresh
    q.copy_(q2)
    k.copy_(k2)
    v.copy_(v2)
    kvp.copy_(kvp2)
    kvi[: kvi2.numel()].copy_(kvi2)
    out.fill_(float("nan"))
    return _reference(layer, l_ext=l_ext, swa=swa)


def _fp8_pair_inputs(seed, bs=2):
    return _kimi_inputs([512] * bs, 7, cache_dtype=_FP8, seed=seed)


def _nan_like(layer):
    return torch.full_like(layer[0], float("nan"))


@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx950_device(torch.cuda.current_device()),
    "verify_gqa_window_hip requires ROCm gfx950",
)
class TestVerifyGqaWindowHip(CustomTestCase):
    def _assert_matches_reference(
        self, layer, *, l_ext, swa=_SWA, sm_scale=_SM_SCALE, **kwargs
    ):
        verify_only = {
            key: kwargs.pop(key) for key in ("runner_cache", "max_bs") if key in kwargs
        }
        ref = _reference(layer, l_ext=l_ext, swa=swa, sm_scale=sm_scale, **kwargs)
        ran, out = _verify(
            layer, l_ext=l_ext, swa=swa, sm_scale=sm_scale, **verify_only, **kwargs
        )
        self.assertTrue(ran)
        torch.testing.assert_close(out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)
        return out, ref

    def _run_on(self, stream, pairs, *, l_ext, runner_cache, swa=_SWA):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for layer, out in pairs:
                ran, _ = _verify(
                    layer, l_ext=l_ext, swa=swa, out=out, runner_cache=runner_cache
                )
                self.assertTrue(ran)

    def _capture(self, stream, pairs, *, l_ext, runner_cache, swa=_SWA, pool=None):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, stream=stream):
            for layer, out in pairs:
                ran, _ = _verify(
                    layer, l_ext=l_ext, swa=swa, out=out, runner_cache=runner_cache
                )
                self.assertTrue(ran)
        return graph

    def _assert_outputs_match(self, outs, refs):
        for out, ref in zip(outs, refs):
            self.assertTrue(torch.isfinite(out).all())
            torch.testing.assert_close(out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_kimi_k31_dspark_windowed_causal_and_noncausal_fp8_bf16_dot(self):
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
                        self._assert_matches_reference(
                            _kimi_inputs(prefix_lens, l_ext, cache_dtype=_FP8),
                            l_ext=l_ext,
                            is_causal=is_causal,
                            runner_cache=cache,
                        )

    def test_int64_rails_eager_parity_across_split_counts(self):
        """int64 index rails must match extend_attention_fwd at bs 1, 16, 24, 32, 40, 48,
        56, 64 and 70, which reach distinct multi-tile split counts."""
        cache = {}
        cases = ((1, 7), (16, 7), (24, 7), (32, 7), (40, 5), (48, 4), (56, 4))
        cases += ((64, 4), (70, 4))
        for cache_dtype in (_FP8, torch.bfloat16):
            for bs, rows in cases:
                with self.subTest(cache_dtype=cache_dtype, bs=bs, rows=rows):
                    layer = _kimi_inputs(
                        [_SWA] * bs,
                        rows,
                        cache_dtype=cache_dtype,
                        idx_dtype=torch.int64,
                        shuffle_slots=True,
                    )
                    out, ref = self._assert_matches_reference(
                        layer, l_ext=rows, runner_cache=cache
                    )
                    self.assertLess(
                        (out.float() - ref.float()).abs().max().item(), 5e-3
                    )

    def _check_int64_graph_replay(self, bs, rows, cache_dtype, replay_prefix_sets):
        build_kw = dict(
            l_ext=rows,
            cache_dtype=cache_dtype,
            idx_dtype=torch.int64,
            shuffle_slots=True,
        )
        layers = [_kimi_inputs([_SWA] * bs, seed=i, **build_kw) for i in range(5)]
        pairs = [(layer, _nan_like(layer)) for layer in layers]
        stream, cache = torch.cuda.Stream(), {}
        self._run_on(stream, pairs, l_ext=rows, runner_cache=cache)
        torch.cuda.synchronize()
        graph = self._capture(stream, pairs, l_ext=rows, runner_cache=cache)
        # Consecutive replays of one graph: each must use only its own partials.
        for step, prefix_lens in enumerate(replay_prefix_sets):
            refs = [
                _refresh_inputs(
                    layer,
                    out,
                    _kimi_inputs(prefix_lens, seed=100 * (step + 1) + i, **build_kw),
                    l_ext=rows,
                )
                for i, (layer, out) in enumerate(pairs)
            ]
            graph.replay()
            torch.cuda.synchronize()
            self._assert_outputs_match([out for _, out in pairs], refs)

    _INT64_GRAPH_CASES = ((48, 4, _FP8), (70, 4, _FP8), (48, 4, torch.bfloat16))

    def test_int64_graph_replay_tracks_in_place_input_updates(self):
        """A 5-layer graph replayed after in-place q/k/v/kv_indices updates must match
        each layer's own fresh reference, not the captured inputs."""
        for bs, rows, cache_dtype in self._INT64_GRAPH_CASES:
            with self.subTest(bs=bs, rows=rows, cache_dtype=cache_dtype):
                self._check_int64_graph_replay(bs, rows, cache_dtype, [[_SWA] * bs])

    def test_int64_graph_replay_tracks_in_place_kv_indptr_updates(self):
        """Replaying one graph with full-window prefixes, then with kv_indptr rewritten to
        mixed empty, sub-tile, exact-tile, multi-tile and full-window prefixes,
        must not reuse the first replay's partials."""
        mixed_cycle = (0, 63, 64, 65, _SWA)
        for bs, rows, cache_dtype in self._INT64_GRAPH_CASES:
            with self.subTest(bs=bs, rows=rows, cache_dtype=cache_dtype):
                mixed = [mixed_cycle[i % len(mixed_cycle)] for i in range(bs)]
                self._check_int64_graph_replay(
                    bs, rows, cache_dtype, [[_SWA] * bs, mixed]
                )

    def test_back_to_back_captures_replay_concurrently_without_aliasing(self):
        """Two graphs captured back to back on one stream own distinct scratch, so
        replaying them concurrently on two streams stays exact."""
        stream, replay_stream, cache = torch.cuda.Stream(), torch.cuda.Stream(), {}
        pairs = [(layer, _nan_like(layer)) for layer in map(_fp8_pair_inputs, (1, 2))]
        self._run_on(stream, pairs[:1], l_ext=7, runner_cache=cache)
        torch.cuda.synchronize()
        graphs = [
            self._capture(stream, [pair], l_ext=7, runner_cache=cache) for pair in pairs
        ]
        refs = [
            _refresh_inputs(layer, out, _fp8_pair_inputs(11 + i), l_ext=7)
            for i, (layer, out) in enumerate(pairs)
        ]
        ready = torch.cuda.current_stream().record_event()
        for graph, replay_on in zip(graphs, (stream, replay_stream)):
            with torch.cuda.stream(replay_on):
                replay_on.wait_event(ready)
                graph.replay()
        torch.cuda.synchronize()
        self._assert_outputs_match([out for _, out in pairs], refs)

    def test_eager_growth_frees_old_scratch_without_invalidating_graphs(self):
        """Growing eager scratch must free the old generation while a graph captured
        before the growth keeps replaying correctly from its own pool."""
        stream, cache = torch.cuda.Stream(), {}
        layer = _fp8_pair_inputs(1)
        pair = (layer, _nan_like(layer))
        self._run_on(stream, [pair], l_ext=7, runner_cache=cache)
        torch.cuda.synchronize()
        runner = next(iter(cache.values()))
        old_scratch = [
            weakref.ref(t) for t in (runner.att_out, runner.att_max, runner.att_sum)
        ]
        del runner
        graph = self._capture(stream, [pair], l_ext=7, runner_cache=cache)

        big = _fp8_pair_inputs(3, bs=10)
        self._run_on(stream, [(big, _nan_like(big))], l_ext=7, runner_cache=cache)
        torch.cuda.synchronize()
        gc.collect()
        for scratch_ref in old_scratch:
            self.assertIsNone(scratch_ref())

        ref = _refresh_inputs(layer, pair[1], _fp8_pair_inputs(11), l_ext=7)
        with torch.cuda.stream(stream):
            stream.wait_stream(torch.cuda.default_stream())
            graph.replay()
        torch.cuda.synchronize()
        self._assert_outputs_match([pair[1]], [ref])

    def test_graphs_sharing_pool_replay_sequentially(self):
        stream, cache = torch.cuda.Stream(), {}
        pairs = [(layer, _nan_like(layer)) for layer in map(_fp8_pair_inputs, (1, 2))]
        self._run_on(stream, pairs[:1], l_ext=7, runner_cache=cache)
        torch.cuda.synchronize()
        shared_pool = torch.cuda.graph_pool_handle()
        graphs = [
            self._capture(stream, [p], l_ext=7, runner_cache=cache, pool=shared_pool)
            for p in pairs
        ]
        refs = [
            _refresh_inputs(layer, out, _fp8_pair_inputs(11 + i), l_ext=7)
            for i, (layer, out) in enumerate(pairs)
        ]
        with torch.cuda.stream(stream):
            stream.wait_stream(torch.cuda.default_stream())
            for graph in graphs:
                graph.replay()
        torch.cuda.synchronize()
        self._assert_outputs_match([out for _, out in pairs], refs)

    def test_destroying_captured_graphs_releases_pool_memory(self):
        """Destroying captured graphs must release all scratch pool segments."""
        stream, cache = torch.cuda.Stream(), {}
        layer = _fp8_pair_inputs(1)
        pair = (layer, _nan_like(layer))
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        def _pool_reserved_bytes(pool_ids):
            return sum(
                seg["total_size"]
                for seg in torch.cuda.memory_snapshot()
                if tuple(seg["segment_pool_id"]) in pool_ids
            )

        self._run_on(stream, [pair], l_ext=7, runner_cache=cache)
        torch.cuda.synchronize()
        seen_pools = set()
        for _ in range(5):
            g = self._capture(stream, [pair], l_ext=7, runner_cache=cache)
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
                layer = _build_inputs(
                    prefix_lens=[128] * bs,
                    l_ext=rows,
                    h_q=h_q,
                    head_dim=head_dim,
                    v_head_dim=head_dim,
                    h_kv=h_kv,
                )
                self._assert_matches_reference(
                    layer, l_ext=rows, swa=127, sm_scale=head_dim**-0.5
                )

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
        rows, swa = 4, 127
        capture_stream, replay_stream, cache = (
            torch.cuda.Stream(),
            torch.cuda.Stream(),
            {},
        )
        graph_layer, eager_layer = (
            _kimi_inputs([128], rows, seed=seed) for seed in (21, 22)
        )
        graph_pair = (graph_layer, _nan_like(graph_layer))
        eager_pair = (eager_layer, _nan_like(eager_layer))
        refs = [
            _reference(layer, l_ext=rows, swa=swa)
            for layer in (graph_layer, eager_layer)
        ]

        self._run_on(
            capture_stream, [graph_pair], l_ext=rows, swa=swa, runner_cache=cache
        )
        capture_stream.synchronize()
        graph = self._capture(
            capture_stream, [graph_pair], l_ext=rows, swa=swa, runner_cache=cache
        )

        graph_pair[1].fill_(float("nan"))
        self._run_on(
            capture_stream, [eager_pair], l_ext=rows, swa=swa, runner_cache=cache
        )
        with torch.cuda.stream(replay_stream):
            replay_stream.wait_stream(torch.cuda.default_stream())
            graph.replay()
        torch.cuda.synchronize()
        self._assert_outputs_match([graph_pair[1], eager_pair[1]], refs)

    def test_strided_kv_indices_match_contiguous(self):
        layer = _kimi_inputs([64], 4)
        kvi = layer[7]
        kvi_padded = torch.zeros(kvi.numel() * 2, dtype=kvi.dtype, device=kvi.device)
        kvi_padded[::2] = kvi
        kvi_strided = kvi_padded[::2]
        self.assertEqual(kvi_strided.stride(0), 2)
        ref = _reference(layer, l_ext=4)
        ran, out = _verify((*layer[:7], kvi_strided), l_ext=4)
        self.assertTrue(ran)
        torch.testing.assert_close(out, ref, atol=BF16_ATOL, rtol=BF16_RTOL)

    def test_sm_scale_zero_falls_back_to_default_scale(self):
        """sm_scale=0.0 means 1/sqrt(D) in extend_attention_fwd, not a zero logit scale."""
        self._assert_matches_reference(_kimi_inputs([64], 4), l_ext=4, sm_scale=0.0)

    def test_unsupported_configs_are_declined(self):
        """Configurations the kernel would silently compute wrong must return False
        so the caller falls back to extend_attention_fwd."""
        rows = 4
        layer = _kimi_inputs([64], rows)
        q, k, v, kb, vb, qo, kvp, kvi = layer
        mask = torch.ones((rows * (64 + rows),), dtype=torch.bool, device="cuda")
        fp8_cache = (q, k, v, kb.to(_FP8), vb.to(_FP8), qo, kvp, kvi)
        fp16_query = (q.half(), k.half(), v.half(), kb, vb, qo, kvp, kvi)
        fp16_cache = (q, k, v, kb.half(), vb.half(), qo, kvp, kvi)
        cases = {
            "custom_mask_windowed": (layer, dict(custom_mask=mask)),
            "custom_mask_full_prefix": (layer, dict(custom_mask=mask, swa=-1)),
            "fp8_cache_without_bf16_dot": (fp8_cache, dict(bf16_dot=False)),
            "window_shorter_than_draft": (layer, dict(swa=rows - 1)),
            "non_unit_v_scale_on_bf16_cache": (layer, dict(v_scale=2.0)),
            "fp16_query_bf16_cache": (fp16_query, {}),
            "bf16_query_fp16_cache": (fp16_cache, {}),
            # Each scale is finite but their FP32 product rounds to inf.
            "sm_k_scale_product_overflows_fp32": (
                layer,
                dict(sm_scale=1.0 + 5 * 2**-26, k_scale=3.402823212855202e38),
            ),
            "v_heads_differ_from_k_heads": ((q, k, v[:, :1], kb, vb, qo, kvp, kvi), {}),
            "untiled_head_dim": (
                tuple(t[..., :48].contiguous() for t in layer[:5]) + layer[5:],
                {},
            ),
            "extend_len_above_max": (_kimi_inputs([64], 65), dict(l_ext=65)),
            "nan_k_scale": (layer, dict(k_scale=float("nan"))),
            "inf_sm_scale": (layer, dict(sm_scale=float("inf"))),
            # A device scale would be read once and baked into a captured graph.
            "device_tensor_k_scale": (
                layer,
                dict(k_scale=torch.tensor(1.0, device="cuda")),
            ),
        }
        for name, (case_layer, kwargs) in cases.items():
            with self.subTest(name):
                ran, _ = _verify(case_layer, **{"l_ext": rows, **kwargs})
                self.assertFalse(ran)

    def test_kimi_k31_dspark_windowed_padded_six_head_tile_large_bs(self):
        # bs=1 takes the default 2-head tile; bs >= 2 takes the padded 8-head tile.
        cache = {}
        for bs in (1, 2, 8, 32):
            with self.subTest(bs=bs):
                prefix_lens = [((i * 197 + 63) % _SWA) + 1 for i in range(bs)]
                self._assert_matches_reference(
                    _kimi_inputs(prefix_lens, 7, cache_dtype=_FP8),
                    l_ext=7,
                    runner_cache=cache,
                )

    def test_kimi_k31_dspark_window_2047_boundary_and_wrapped_ring(self):
        q, k, v, kb, vb, qo, kvp, kvi = _kimi_inputs([_SWA], 7)
        ring_order = torch.roll(kvi, shifts=513)
        for t in (q, k, v, kb, vb):
            t.zero_()
        q[:, :, 0] = 4.0
        for pos in range(6):
            slot = int(ring_order[pos].item())
            kb[slot, :, 0] = 4.0
            vb[slot, :, 0] = float(pos + 1)
        out, _ = self._assert_matches_reference(
            (q, k, v, kb, vb, qo, kvp, ring_order), l_ext=7
        )
        torch.testing.assert_close(
            out[6, :, 0], torch.zeros_like(out[6, :, 0]), atol=1e-3, rtol=0.0
        )

    def test_non_windowed_empty_prefix_row_and_mha_group_one(self):
        for h_q, h_kv in ((12, 2), (2, 2)):
            with self.subTest(h_q=h_q, h_kv=h_kv):
                layer = _build_inputs(
                    prefix_lens=[0, 128],
                    l_ext=7,
                    h_q=h_q,
                    head_dim=64,
                    v_head_dim=64,
                    h_kv=h_kv,
                )
                self._assert_matches_reference(layer, l_ext=7, swa=-1, bf16_dot=False)

    def test_eager_scratch_grows_from_live_batch_size(self):
        """Eager scratch must size from live bs rather than pool capacity max_bs."""
        demand_cache = {}
        ran, _ = _verify(
            _kimi_inputs([64, 64], 7),
            l_ext=7,
            swa=-1,
            max_bs=4096,
            runner_cache=demand_cache,
        )
        self.assertTrue(ran)
        self.assertEqual(len(demand_cache), 1)
        runner = next(iter(demand_cache.values()))
        scratch_bytes = (
            runner.att_out.nbytes + runner.att_max.nbytes + runner.att_sum.nbytes
        )
        self.assertEqual(runner.max_bs, 2)
        self.assertLess(scratch_bytes, 16 * 1024 * 1024)

        self._assert_matches_reference(
            _kimi_inputs([64] * 16, 7),
            l_ext=7,
            swa=-1,
            max_bs=4096,
            runner_cache=demand_cache,
        )
        self.assertEqual(runner.max_bs, 16)


if __name__ == "__main__":
    unittest.main()
