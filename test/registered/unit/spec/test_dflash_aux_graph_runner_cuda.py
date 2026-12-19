import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton

from sglang.kernels.ops.kvcache.cache_move import set_kv_buffer_prefix_valid_tiled
from sglang.kernels.ops.speculative.fused_kv_materialize import (
    FusedKVMaterializeHelper,
)
from sglang.srt.speculative.dflash_aux_graph_runner import DFlashAuxGraphRunner
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

_BLOCK = 4
_WIDTH = 64
_SLOTS = 512
_CORRECTOR_ROWS = 256


class _DraftState:
    """A draft KV written with the prefix-valid store the DFLASH append uses, plus a
    corrector table written at every location given, as DominoCorrector.write."""

    def __init__(self, device):
        self.k = torch.zeros((_SLOTS, _WIDTH), dtype=torch.bfloat16, device=device)
        self.v = torch.zeros_like(self.k)
        self.corrector = torch.zeros(
            (_CORRECTOR_ROWS, _WIDTH // 2), dtype=torch.bfloat16, device=device
        )

    def append(self, hidden, cache_loc, positions, cache_loc_2d, commit_lens, corr):
        bs, block = cache_loc_2d.shape
        k = hidden * 2
        v = hidden + positions[:, None].to(hidden.dtype)
        row_bytes = _WIDTH * hidden.element_size()
        tile = 128
        set_kv_buffer_prefix_valid_tiled[(bs, block, triton.cdiv(row_bytes, tile))](
            k,
            v,
            self.k,
            self.v,
            cache_loc_2d,
            commit_lens,
            k.stride(0) * k.element_size(),
            v.stride(0) * v.element_size(),
            self.k.stride(0) * self.k.element_size(),
            self.v.stride(0) * self.v.element_size(),
            block,
            ROW_BYTES=row_bytes,
            BYTES_PER_TILE=tile,
        )
        if corr is not None:
            self.corrector[corr] = hidden[:, : _WIDTH // 2] - 1

    def assert_equal(self, test, other):
        test.assertTrue(torch.equal(self.k, other.k))
        test.assertTrue(torch.equal(self.v, other.v))
        # Row 0 is the corrector sink: padding requests may write it.
        test.assertTrue(torch.equal(self.corrector[1:], other.corrector[1:]))


def _batch(bs, *, gen, device, with_corrector):
    rows = bs * _BLOCK
    # Distinct real slots (slot 0 is the dummy) so every write lands once.
    cache_loc = torch.randperm(_SLOTS - 1, generator=gen)[:rows] + 1
    corrector = None
    if with_corrector:
        corrector = torch.randperm(_CORRECTOR_ROWS - 1, generator=gen)[:rows] + 1
        # verify_locs points rows outside the kept window at the sink.
        corrector[torch.rand(rows, generator=gen) < 0.3] = 0
    return dict(
        target_hidden=torch.randn((rows, _WIDTH), generator=gen)
        .to(torch.bfloat16)
        .to(device),
        cache_loc=cache_loc.to(device),
        positions=torch.randint(0, 4096, (rows,), generator=gen).to(device),
        commit_lens=torch.randint(0, _BLOCK + 1, (bs,), generator=gen).int().to(device),
        corrector_locs=None if corrector is None else corrector.to(device),
    )


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestDFlashAuxGraphRunnerReplay(CustomTestCase):
    def _check(self, *, with_corrector, batch_sizes):
        device = torch.device("cuda")
        graph_state, eager_state = _DraftState(device), _DraftState(device)
        runner = DFlashAuxGraphRunner(
            graph_state.append,
            capture_bs=[1, 2, 4, 8, 16],
            block_size=_BLOCK,
            hidden_width=_WIDTH,
            hidden_dtype=torch.bfloat16,
            with_corrector=with_corrector,
            device=device,
            batched_small_copy=True,
        )
        runner.capture()
        self.assertEqual(sorted(runner.graphs), [1, 2, 4, 8, 16])
        self.assertFalse(graph_state.k.any())
        gen = torch.Generator().manual_seed(0)
        for step, bs in enumerate(batch_sizes):
            with self.subTest(step=step, bs=bs):
                batch = _batch(
                    bs, gen=gen, device=device, with_corrector=with_corrector
                )
                self.assertTrue(runner.can_run_graph(bs, batch["target_hidden"]))
                runner.load_batch(**batch).replay()
                rows = bs * _BLOCK
                eager_state.append(
                    batch["target_hidden"],
                    batch["cache_loc"],
                    batch["positions"],
                    batch["cache_loc"].view(bs, _BLOCK),
                    batch["commit_lens"],
                    batch["corrector_locs"],
                )
                torch.cuda.synchronize()
                self.assertEqual(batch["target_hidden"].shape[0], rows)
                graph_state.assert_equal(self, eager_state)
        self.assertFalse(graph_state.k[0].any())

    def test_replay_matches_eager_across_buckets(self):
        # Exact buckets, padded batches, and smaller batches after larger ones so
        # stale static inputs from the larger batch sit in the padding.
        sizes = [16, 3, 1, 8, 5, 2, 13, 4, 7, 1, 16, 9]
        for with_corrector in (False, True):
            with self.subTest(with_corrector=with_corrector):
                self._check(with_corrector=with_corrector, batch_sizes=sizes)


_HIDDEN = 32
_HEAD_DIM = 8
_KV_HEADS = 1
_KV_WIDTH = _KV_HEADS * _HEAD_DIM
_LAYERS = 2
_MAX_POS = 4096
_AUX_BLOCK = 4
_CAPTURE_BS = [1, 2, 4, 8]


class _KVState:
    """Per-layer K/V slot rows, written through the same prefix-valid store the
    DFLASH append uses."""

    def __init__(self, device):
        self.k = torch.zeros(
            (_LAYERS, _SLOTS, _KV_WIDTH), dtype=torch.bfloat16, device=device
        )
        self.v = torch.zeros_like(self.k)

    def assert_equal(self, test, other):
        test.assertTrue(torch.equal(self.k, other.k))
        test.assertTrue(torch.equal(self.v, other.v))


class _Access:
    def __init__(self, state, layer_id):
        self.state = state
        self.layer_id = layer_id

    def store_prefix(self, attn, loc_info, commit_lens, cache_k, cache_v, *_):
        loc = loc_info.loc
        bs, block = loc.shape
        row_bytes = _KV_WIDTH * cache_k.element_size()
        tile = 128
        set_kv_buffer_prefix_valid_tiled[(bs, block, triton.cdiv(row_bytes, tile))](
            cache_k,
            cache_v,
            self.state.k[self.layer_id],
            self.state.v[self.layer_id],
            loc,
            commit_lens,
            cache_k.stride(0) * cache_k.element_size(),
            cache_v.stride(0) * cache_v.element_size(),
            self.state.k[self.layer_id].stride(0)
            * self.state.k[self.layer_id].element_size(),
            self.state.v[self.layer_id].stride(0)
            * self.state.v[self.layer_id].element_size(),
            block,
            ROW_BYTES=row_bytes,
            BYTES_PER_TILE=tile,
        )

    def store(self, attn, loc_info, cache_k, cache_v, *_):
        loc = loc_info.loc if hasattr(loc_info, "loc") else loc_info
        self.state.k[self.layer_id][loc] = cache_k.view(-1, _KV_WIDTH)
        self.state.v[self.layer_id][loc] = cache_v.view(-1, _KV_WIDTH)


class _Pool:
    def __init__(self, state):
        self.state = state
        self.layer_router = SimpleNamespace(layer=self._layer)

    def _layer(self, layer_id):
        return _Access(self.state, layer_id)


def _cuda_fixture(device):
    """Tiny two-layer DFlashAttention stand-in backed by real CUDA tensors."""
    gen = torch.Generator().manual_seed(0)
    q_size = _HEAD_DIM
    half = _HEAD_DIM // 2
    freq = torch.arange(half, dtype=torch.float32)[None, :] * 0.01
    pos = torch.arange(_MAX_POS, dtype=torch.float32)[:, None]
    rotary = SimpleNamespace(
        rotary_dim=_HEAD_DIM,
        is_neox_style=True,
        cos_sin_cache=torch.cat(
            [torch.cos(pos * freq), torch.sin(pos * freq)], dim=1
        ).to(device),
    )
    layers = []
    for layer_id in range(_LAYERS):
        weight = (
            torch.randn(
                (q_size + 2 * _KV_WIDTH, _HIDDEN),
                generator=gen,
                dtype=torch.float32,
            )
            .to(torch.bfloat16)
            .to(device)
            * 0.02
        )
        layers.append(
            SimpleNamespace(
                self_attn=SimpleNamespace(
                    attn=SimpleNamespace(layer_id=layer_id, k_scale=None, v_scale=None),
                    v_scale=None,
                    num_kv_heads=_KV_HEADS,
                    head_dim=_HEAD_DIM,
                    q_size=q_size,
                    kv_size=_KV_WIDTH,
                    qkv_proj=SimpleNamespace(weight=weight),
                    k_norm=SimpleNamespace(
                        weight=torch.ones(
                            _HEAD_DIM, dtype=torch.bfloat16, device=device
                        ),
                        variance_epsilon=1e-6,
                    ),
                    rotary_emb=rotary,
                    kv_proj_only=None,
                    apply_k_norm=lambda k: k,
                    apply_k_rope=lambda positions, k: k,
                )
            )
        )
    helper = FusedKVMaterializeHelper(
        layers=layers,
        rotary_emb=rotary,
        num_kv_heads=_KV_HEADS,
        head_dim=_HEAD_DIM,
        device=device,
        max_position_hint=_MAX_POS,
    )
    return layers, helper


def _worker(pool, layers, helper):
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    worker = object.__new__(DFlashWorkerV2)
    worker.draft_model_runner = SimpleNamespace(token_to_kv_pool=pool)
    worker.draft_model = SimpleNamespace(
        layers=layers,
        prepare_context_hidden_for_kv=lambda layer, hidden: hidden,
    )
    worker._fused_kv_helper = helper
    worker._use_fused_kv_materialize = True
    worker.draft_parallel_layout = None
    return worker


def _fused_batch(bs, *, gen, device):
    rows = bs * _AUX_BLOCK
    return dict(
        target_hidden=torch.randn((rows, _HIDDEN), generator=gen)
        .to(torch.bfloat16)
        .to(device),
        cache_loc=(torch.randperm(_SLOTS - 1, generator=gen)[:rows] + 1).to(device),
        positions=torch.randint(0, _MAX_POS, (rows,), generator=gen).to(device),
        # Full commits: the sequential reference has no commit mask, so both
        # paths must cover every row. Masked prefix commits are covered on CPU.
        commit_lens=torch.full((bs,), _AUX_BLOCK, dtype=torch.int32, device=device),
        corrector_locs=None,
    )


def _capture_raw_kv(helper, hidden, positions):
    """The helper's unscaled per-layer K/V, before the write-side v_scale."""
    raw = [None] * _LAYERS

    def write_layer_kv(layer_idx, cache_k, cache_v):
        raw[layer_idx] = (cache_k.clone(), cache_v.clone())

    helper.materialize(
        ctx_hidden=hidden, positions=positions, write_layer_kv=write_layer_kv
    )
    return raw


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestDFlashFusedKVValueScale(CustomTestCase):
    def test_graph_replay_matches_eager_and_sequential_with_value_scale(self):
        """Real FusedKVMaterializeHelper writes under DFlashAuxGraphRunner replay
        must be bitwise equal to eager fused and to the sequential v_scale path."""
        from sglang.srt.speculative import dflash_worker_v2

        device = torch.device("cuda")
        gen = torch.Generator().manual_seed(0)
        for v_scale in (None, 1.0, 0.612):
            with self.subTest(v_scale=v_scale):
                layers, helper = _cuda_fixture(device)
                for layer in layers:
                    layer.self_attn.v_scale = v_scale

                graph_state, eager_state, seq_state = (
                    _KVState(device) for _ in range(3)
                )
                graph_pool = _Pool(graph_state)
                eager_pool = _Pool(eager_state)
                seq_pool = _Pool(seq_state)
                worker = _worker(graph_pool, layers, helper)
                seq_worker = _worker(seq_pool, layers, helper)

                def append(
                    hidden,
                    cache_loc,
                    positions,
                    cache_loc_2d,
                    commit_lens,
                    corrector_locs,
                ):
                    worker._append_target_hidden_fused(
                        ctx_hidden=hidden,
                        ctx_positions=positions,
                        ctx_cache_loc=cache_loc,
                        ctx_cache_loc_2d=cache_loc_2d,
                        commit_lens=commit_lens,
                    )

                runner = DFlashAuxGraphRunner(
                    append,
                    capture_bs=_CAPTURE_BS,
                    block_size=_AUX_BLOCK,
                    hidden_width=_HIDDEN,
                    hidden_dtype=torch.bfloat16,
                    with_corrector=False,
                    device=device,
                )
                runner.capture()
                self.assertFalse(graph_state.k.any())

                # Exact buckets: the graph and eager references must project the
                # same row count, or a different GEMM M can change rounding.
                for step, bs in enumerate((8, 4, 2, 1)):
                    with self.subTest(v_scale=v_scale, step=step, bs=bs):
                        batch = _fused_batch(bs, gen=gen, device=device)
                        for layer, (raw_k, raw_v) in zip(
                            layers,
                            _capture_raw_kv(
                                helper, batch["target_hidden"], batch["positions"]
                            ),
                        ):
                            # DFlashAttention.kv_proj_only applies v_scale to V;
                            # reusing the helper's raw K/V isolates that scaling.
                            layer.self_attn.kv_proj_only = (
                                lambda hidden, k=raw_k, v=raw_v, s=v_scale: (
                                    k,
                                    v if s is None else v * s,
                                )
                            )

                        worker.draft_model_runner.token_to_kv_pool = graph_pool
                        runner.load_batch(**batch).replay()

                        worker.draft_model_runner.token_to_kv_pool = eager_pool
                        worker._append_target_hidden_fused(
                            ctx_hidden=batch["target_hidden"],
                            ctx_positions=batch["positions"],
                            ctx_cache_loc=batch["cache_loc"],
                            ctx_cache_loc_2d=batch["cache_loc"].view(bs, _AUX_BLOCK),
                            commit_lens=batch["commit_lens"],
                        )

                        with patch.object(dflash_worker_v2, "_is_npu", False):
                            seq_worker._append_target_hidden_sequential(
                                ctx_hidden=batch["target_hidden"],
                                ctx_positions=batch["positions"],
                                ctx_cache_loc=batch["cache_loc"],
                                ctx_swa_cache_loc=None,
                            )
                        torch.cuda.synchronize()

                        graph_state.assert_equal(self, eager_state)
                        graph_state.assert_equal(self, seq_state)
                # The batches above committed real rows, so scaling was exercised.
                self.assertTrue(graph_state.v.any())


if __name__ == "__main__":
    unittest.main()
