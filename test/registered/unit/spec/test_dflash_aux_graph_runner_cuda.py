import unittest
from types import SimpleNamespace

import torch
import triton

from sglang.kernels.ops.kvcache.cache_move import set_kv_buffer_prefix_valid_tiled
from sglang.kernels.ops.speculative.fused_kv_materialize import (
    FusedKVMaterializeHelper,
)
from sglang.srt.speculative.dflash_aux_graph_runner import DFlashAuxGraphRunner
from sglang.srt.utils import get_device
from sglang.test.ci.ci_register import register_cuda_ci, register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")
register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")

DEVICE = torch.device(get_device())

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


@unittest.skipUnless(DEVICE.type in ("cuda", "xpu"), "needs CUDA or XPU")
class TestDFlashAuxGraphRunnerReplay(CustomTestCase):
    def _check(self, *, with_corrector, batch_sizes):
        device = DEVICE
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
                torch.get_device_module(device).synchronize()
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

    @unittest.skipUnless(
        DEVICE.type == "cuda", "only CUDA captures on the global capture stream"
    )
    def test_capture_reuses_global_capture_stream(self):
        from sglang.srt.model_executor.runner_utils.pool import (
            get_or_create_global_graph_capture_stream,
        )

        device = torch.device("cuda")
        cap_stream = get_or_create_global_graph_capture_stream()
        observed_streams = []
        state = _DraftState(device)

        def tracked_append(*args):
            observed_streams.append(torch.cuda.current_stream(device).cuda_stream)
            state.append(*args)

        runner = DFlashAuxGraphRunner(
            tracked_append,
            capture_bs=[1, 4],
            block_size=_BLOCK,
            hidden_width=_WIDTH,
            hidden_dtype=torch.bfloat16,
            with_corrector=False,
            device=device,
        )
        runner.capture()
        self.assertTrue(observed_streams)
        self.assertTrue(all(sid == cap_stream.cuda_stream for sid in observed_streams))


_FUSED_HIDDEN = 128
_FUSED_KV_HEADS = 2
_FUSED_HEAD_DIM = 64
_FUSED_MAX_POS = 8192


def _fused_kv_helper(device):
    kv_size = _FUSED_KV_HEADS * _FUSED_HEAD_DIM
    rope = SimpleNamespace(
        rotary_dim=_FUSED_HEAD_DIM,
        is_neox_style=True,
        cos_sin_cache=torch.randn((_FUSED_MAX_POS, _FUSED_HEAD_DIM), device=device),
    )
    layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(
                num_kv_heads=_FUSED_KV_HEADS,
                head_dim=_FUSED_HEAD_DIM,
                rotary_emb=rope,
                q_size=kv_size,
                kv_size=kv_size,
                qkv_proj=SimpleNamespace(
                    weight=torch.randn(
                        (3 * kv_size, _FUSED_HIDDEN),
                        dtype=torch.bfloat16,
                        device=device,
                    )
                ),
                k_norm=SimpleNamespace(
                    weight=torch.ones(
                        _FUSED_HEAD_DIM, dtype=torch.bfloat16, device=device
                    ),
                    variance_epsilon=1e-6,
                ),
            )
        )
        for _ in range(2)
    ]
    return FusedKVMaterializeHelper(
        layers=layers,
        rotary_emb=rope,
        num_kv_heads=_FUSED_KV_HEADS,
        head_dim=_FUSED_HEAD_DIM,
        device=device,
        max_position_hint=_FUSED_MAX_POS,
    )


@unittest.skipUnless(DEVICE.type in ("cuda", "xpu"), "needs CUDA or XPU")
class TestDFlashAuxGraphFusedMaterialize(CustomTestCase):
    def test_replay_leaves_the_eager_workspace_alone(self):
        """An aux graph over the fused KV materialize must not write the helper's eager
        workspace: a larger eager append frees and regrows it, so such replays write
        freed memory (seen on XPU as an engine reset / DEVICE_LOST)."""
        device = DEVICE
        helper = _fused_kv_helper(device)
        bf16 = dict(dtype=torch.bfloat16, device=device)

        def append(hidden, cache_loc, positions, cache_loc_2d, commit_lens, corr):
            helper.materialize(
                ctx_hidden=hidden,
                positions=positions,
                write_layer_kv=lambda layer, k, v: None,
            )

        bs = 4
        runner = DFlashAuxGraphRunner(
            append,
            capture_bs=[1, bs],
            block_size=_BLOCK,
            hidden_width=_FUSED_HIDDEN,
            hidden_dtype=torch.bfloat16,
            with_corrector=False,
            device=device,
            batched_small_copy=False,
        )
        # The capture warm-up sizes the eager workspace for the largest bucket.
        runner.capture()
        rows = bs * _BLOCK
        positions = torch.arange(rows, device=device)
        append(
            torch.randn((rows, _FUSED_HIDDEN), **bf16),
            None,
            positions,
            None,
            None,
            None,
        )
        workspace = [helper._proj_workspace, helper._k_workspace, helper._v_workspace]
        before = [w.clone() for w in workspace]
        runner.load_batch(
            target_hidden=torch.randn((rows, _FUSED_HIDDEN), **bf16),
            cache_loc=torch.arange(1, rows + 1, device=device),
            positions=positions,
            commit_lens=torch.full((bs,), _BLOCK, dtype=torch.int32, device=device),
        ).replay()
        torch.get_device_module(device).synchronize()
        for after, snapshot in zip(workspace, before):
            self.assertTrue(torch.equal(after, snapshot))


if __name__ == "__main__":
    unittest.main()
