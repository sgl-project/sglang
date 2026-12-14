"""GDN ReplaySSM spec-verify ring: configuration checks and commit routing.

Under ``--enable-linear-replayssm-spec`` a GDN verify appends the draft window
to a compact request ring of ``--linear-replayssm-cache-len`` positions and the
commit folds the accepted prefix into the checkpoint. DSPARK and DFLASH commit
through ``HybridLinearAttnBackend.update_mamba_state_after_mtp_verify``, which
goes through the same ring commit as the generic spec commit.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.configs.mamba_utils import (
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.linear.gdn_backend import (
    _validate_gdn_target_verify_layout,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_KERNELS = "sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode"
_BACKEND = "sglang.srt.layers.attention.hybrid_linear_attn_backend"
_LINEAR_UTILS = "sglang.srt.layers.attention.linear.utils"
_GDN_COMMIT = f"{_KERNELS}.commit_gdn_replayssm_after_verify"
DRAFT_TOKENS = 8


def _gdn_cache_params(num_layers=2):
    shape = Mamba2StateShape.create(
        tp_world_size=1,
        intermediate_size=64,
        n_groups=2,
        num_heads=4,
        head_dim=16,
        state_size=16,
        conv_kernel=4,
    )
    dtype = Mamba2StateDType(conv=torch.bfloat16, temporal=torch.bfloat16)
    return Mamba2CacheParams(shape=shape, dtype=dtype, layers=list(range(num_layers)))


def _spec_state(*, intermediate_ssm=None, temporal_dtype=torch.bfloat16):
    temporal = torch.zeros(1, 8, 2, 4, 4, dtype=temporal_dtype)
    return MambaPool.SpeculativeState(
        conv=[torch.zeros(1, 8, 3, 2)],
        temporal=temporal,
        intermediate_ssm=intermediate_ssm,
        intermediate_conv_window=[torch.zeros(1, 4, DRAFT_TOKENS, 3, 2)],
        replayssm_d=torch.zeros(1, 4, 2, 16, 4),
    )


def _gdn_pool():
    return SimpleNamespace(
        replayssm_is_kda=False,
        replayssm_is_mamba2=False,
        verify_scratch_by_request_unit=False,
        replayssm_spec_fold=False,
        replayssm_spec_write_pos=torch.zeros(40, dtype=torch.int32),
        replayssm_cache_base=torch.zeros(40, dtype=torch.int32),
        replayssm_is_flush=torch.zeros(40, dtype=torch.int8),
    )


def _hybrid_backend(mamba_pool, spec_state, cache_indices, track_slots=None):
    """A HybridLinearAttnBackend whose forward resolved ``cache_indices`` (and
    ``track_slots``) as its state slots."""
    mamba_pool.get_speculative_mamba2_params_all_layers = lambda: spec_state

    def forward_state_slots(num_requests, track_ids):
        track = None
        if track_ids is not None:
            track = track_slots[:num_requests]
        units = hybrid.linear_attn_backend.request_units
        return ForwardStateSlots(
            cache_indices[:num_requests],
            track,
            None if units is None else units[:num_requests],
        )

    hybrid = HybridLinearAttnBackend.__new__(HybridLinearAttnBackend)
    hybrid.linear_attn_backend = SimpleNamespace(
        state_pool=mamba_pool,
        forward_state_slots=forward_state_slots,
        # The ring rows the verify resolved; on static pools, the request rows.
        request_units=None,
        accept_count=None,
        token_to_kv_pool=SimpleNamespace(
            layer_router=SimpleNamespace(part_view=lambda part: None)
        ),
    )
    return hybrid


class TestGDNReplaySSMRingLength(CustomTestCase):
    @staticmethod
    def _pool(ring_len, draft_tokens=DRAFT_TOKENS):
        return MambaPool(
            size=4,
            spec_state_size=3,
            cache_params=_gdn_cache_params(),
            mamba_layer_ids=[0, 1],
            device="cpu",
            speculative_num_draft_tokens=draft_tokens,
            speculative_eagle_topk=None,
            linear_replayssm_cache_len=ring_len,
            enable_linear_replayssm_spec=True,
        )

    def test_ring_must_hold_the_draft_window(self):
        with self.assertRaisesRegex(ValueError, "ring too small"):
            self._pool(ring_len=16, draft_tokens=24)
        # The compact commit needs at least 16 ring positions.
        with self.assertRaisesRegex(ValueError, "ring too small"):
            self._pool(ring_len=DRAFT_TOKENS)
        with self.assertRaisesRegex(ValueError, "power of two"):
            self._pool(ring_len=12)

    def test_ring_without_snapshots(self):
        for ring_len in (16, 32):
            with self.subTest(ring_len=ring_len):
                pool = self._pool(ring_len=ring_len)
                state = pool.get_speculative_mamba2_params_all_layers()
                hv, v_dim, _ = state.temporal.shape[2:]
                self.assertIsNone(state.intermediate_ssm)
                # Ring rows follow request rows (spec_state_size + 1).
                self.assertEqual(
                    tuple(state.replayssm_d.shape), (2, 4, hv, ring_len, v_dim)
                )
                self.assertEqual(pool.replayssm_cache_base.shape[0], 4)


class TestGDNReplaySSMBackendCommit(CustomTestCase):
    def _commit(self, hybrid, last_correct, req_rows, **kwargs):
        hybrid.linear_attn_backend.request_units = req_rows
        hybrid.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=last_correct,
            mamba_track_indices=kwargs.get("track_indices"),
            mamba_steps_to_track=kwargs.get("track_steps"),
            model=None,
            req_pool_indices=req_rows,
        )

    def test_gdn_ring_commit_takes_the_resolved_ring_rows(self):
        """Under unified memory the ring rows are units of the request sub-pool
        the verify resolved, not the request rows: the commit writes those."""
        pool, state = _gdn_pool(), _spec_state()
        hybrid = _hybrid_backend(pool, state, torch.tensor([5, 9]))
        req_rows = torch.tensor([17, 23])
        with (
            patch(_GDN_COMMIT) as commit,
            patch(f"{_BACKEND}.scatter_mamba_states_after_mtp_verify"),
        ):
            hybrid.linear_attn_backend.request_units = torch.tensor([3, 8])
            hybrid.update_mamba_state_after_mtp_verify(
                last_correct_step_indices=torch.tensor([1, 0]),
                mamba_track_indices=None,
                mamba_steps_to_track=None,
                model=None,
                req_pool_indices=req_rows,
            )
        self.assertEqual(commit.call_args.kwargs["replay_indices"].tolist(), [3, 8])

    def test_pp_rows_and_forward_track_slots(self):
        pool, state = _gdn_pool(), _spec_state()
        hybrid = _hybrid_backend(
            pool,
            state,
            torch.tensor([107, 111, 115]),
            track_slots=torch.tensor([140, 141, 142]),
        )
        req_rows = torch.tensor([14, 22, 30])
        track_steps = torch.tensor([1, -1, 5])
        with (
            patch(_GDN_COMMIT) as commit,
            patch(f"{_LINEAR_UTILS}.pp_spec_stable_rows_enabled", return_value=True),
        ):
            self._commit(
                hybrid,
                torch.tensor([3, 0, 6]),
                req_rows,
                track_indices=torch.tensor([40, 41, 42]),
                track_steps=track_steps,
            )

        kwargs = commit.call_args.kwargs
        # The commit writes the slots the verify forward resolved; PP stable
        # rows only pick the delayed batch's scratch rows.
        self.assertEqual(kwargs["state_batch_indices"].tolist(), [107, 111, 115])
        self.assertEqual(kwargs["src_indices_raw"].tolist(), [14, 22, 30])
        self.assertEqual(kwargs["replay_indices"].tolist(), [14, 22, 30])
        self.assertEqual(kwargs["mamba_track_indices"].tolist(), [140, 141, 142])
        self.assertIs(kwargs["mamba_steps_to_track"], track_steps)
        self.assertEqual(kwargs["accept_lens"].tolist(), [4, 1, 7])


class TestGDNReplaySSMPendingFoldRouting(CustomTestCase):
    @staticmethod
    def _target_worker(pool):
        target_worker = MagicMock()
        router = target_worker.model_runner.token_to_kv_pool.layer_router
        router.part_view.return_value = pool
        req_pool = target_worker.model_runner.req_to_token_pool
        req_pool.get_mamba_indices.side_effect = lambda rows: rows + 100
        runner_ids = target_worker.model_runner.runner_ids
        runner_ids.state_ids.return_value.ids.side_effect = lambda ids: ids + 1000
        runner_ids.request_ids.return_value.ids.side_effect = lambda rows: rows + 10
        return target_worker

    @staticmethod
    def _batch(mixed=True):
        # Two prefill rows, then the two running requests mix_with_running appended.
        batch = MagicMock()
        batch.forward_mode.is_mixed.return_value = mixed
        batch.req_pool_indices = torch.tensor([2, 5, 3, 7])
        batch.decoding_reqs = ["tail0", "tail1"] if mixed else None
        return batch

    def _fold(self, pool, batch=None, folds_every_commit=False):
        from sglang.srt.speculative.spec_utils import (
            fold_pending_replayssm_before_extend,
        )

        state = SimpleNamespace(temporal=torch.zeros(1, dtype=torch.float32))
        pool.get_speculative_mamba2_params_all_layers = lambda: state
        with (
            patch(
                "sglang.srt.speculative.spec_utils.mambaish_config",
                return_value={"some": "config"},
            ),
            patch(
                "sglang.srt.speculative.spec_utils._gdn_ring_folds_every_commit",
                side_effect=lambda dtype: folds_every_commit,
            ),
            patch(f"{_KERNELS}.fold_gdn_replayssm_pending") as fold,
        ):
            fold_pending_replayssm_before_extend(
                self._target_worker(pool), batch or self._batch()
            )
        return fold

    def test_folds_only_the_decode_tails_at_their_slots_and_ring_rows(self):
        pool = _gdn_pool()
        fold = self._fold(pool)
        fold.assert_called_once()
        kwargs = fold.call_args.kwargs
        self.assertEqual(kwargs["state_batch_indices"].tolist(), [1103, 1107])
        self.assertEqual(kwargs["replay_indices"].tolist(), [13, 17])
        self.assertIs(kwargs["write_pos"], pool.replayssm_spec_write_pos)

    def test_rings_without_a_lazy_checkpoint_are_left_alone(self):
        # A ring that folds every commit has nothing pending.
        self._fold(_gdn_pool(), folds_every_commit=True).assert_not_called()
        # A pure prefill has no decode tails with ring history.
        self._fold(_gdn_pool(), self._batch(mixed=False)).assert_not_called()
        not_mixed = self._batch()
        not_mixed.forward_mode.is_mixed.return_value = False
        self._fold(_gdn_pool(), not_mixed).assert_not_called()
        # Fold-every-commit rings, KDA rings and pools without a compact ring
        # keep `temporal` current already.
        for name, value in (
            ("replayssm_spec_fold", True),
            ("replayssm_is_kda", True),
            ("replayssm_cache_base", None),
        ):
            with self.subTest(name=name):
                pool = _gdn_pool()
                setattr(pool, name, value)
                self._fold(pool).assert_not_called()

    def test_prefill_batch_folds_before_the_target_forward(self):
        from sglang.srt.speculative import eagle_worker_v2

        worker = eagle_worker_v2.EAGLEWorkerV2.__new__(eagle_worker_v2.EAGLEWorkerV2)
        worker.speculative_algorithm = MagicMock()
        worker._draft_worker = None
        worker._target_worker = MagicMock()
        calls = []
        worker._target_worker.forward_batch_generation.side_effect = (
            lambda *args, **kwargs: calls.append("target") or MagicMock()
        )
        with patch.object(
            eagle_worker_v2,
            "fold_pending_replayssm_before_extend",
            side_effect=lambda *args: calls.append("fold"),
        ):
            worker._forward_prefill_batch(self._batch())
        self.assertEqual(calls, ["fold", "target"])

    def test_multi_layer_prefill_folds_before_the_target_forward(self):
        from sglang.srt.speculative import multi_layer_eagle_worker_v2 as ml

        worker = ml.MultiLayerEagleWorkerV2.__new__(ml.MultiLayerEagleWorkerV2)
        worker.speculative_algorithm = MagicMock()
        worker._draft_worker = MagicMock()
        worker._target_worker = MagicMock()
        calls = []

        def target_forward(*args, **kwargs):
            calls.append("target")
            raise StopIteration  # The draft extend after it is out of scope.

        worker._target_worker.forward_batch_generation.side_effect = target_forward
        batch = self._batch()
        batch.forward_mode.is_extend.return_value = True
        with (
            patch.object(
                ml,
                "fold_pending_replayssm_before_extend",
                side_effect=lambda *args: calls.append("fold"),
            ),
            self.assertRaises(StopIteration),
        ):
            worker.forward_batch_generation(batch)
        self.assertEqual(calls, ["fold", "target"])


class TestGDNReplaySSMCommitFoldPolicy(CustomTestCase):
    def test_lazy_fp32_ring_only_where_nothing_reads_temporal_unfolded(self):
        """Mixed steps fold their tails first, but no_buffer radix donates
        `temporal` at finish, so it must fold every commit."""
        from sglang.srt.speculative import spec_utils

        def folds(dtype, *, radix_off=False, extra_buffer=False):
            with (
                patch.object(
                    spec_utils,
                    "get_memory",
                    return_value=SimpleNamespace(disable_radix_cache=radix_off),
                ),
                patch.object(
                    spec_utils,
                    "get_exec",
                    return_value=SimpleNamespace(
                        mamba=SimpleNamespace(enable_mamba_extra_buffer=extra_buffer)
                    ),
                ),
            ):
                return spec_utils._gdn_ring_folds_every_commit(dtype)

        self.assertTrue(folds(torch.bfloat16, extra_buffer=True))
        self.assertFalse(folds(torch.float32, extra_buffer=True))
        self.assertFalse(folds(torch.float32, radix_off=True))
        self.assertTrue(folds(torch.float32))


class TestGDNRaggedVerifyRefusal(CustomTestCase):
    @staticmethod
    def _runner(ragged_verify=True, is_draft_worker=False):
        # The check keys on supports_ragged_verify(), not on algorithm names.
        algorithm = SimpleNamespace(supports_ragged_verify=lambda: ragged_verify)
        return SimpleNamespace(
            spec_algorithm=algorithm, is_draft_worker=is_draft_worker
        )

    def test_gdn_target_refuses_compact_verify(self):
        with (
            envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"),
            self.assertRaisesRegex(ValueError, "SGLANG_RAGGED_VERIFY_MODE=compact"),
        ):
            _validate_gdn_target_verify_layout(self._runner())

    def test_dense_verify_layouts_pass(self):
        # Cap-accept verifies the dense window and only trims acceptance.
        for mode in ("static", "cap-accept"):
            with self.subTest(mode=mode), envs.SGLANG_RAGGED_VERIFY_MODE.override(mode):
                _validate_gdn_target_verify_layout(self._runner())
        with envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"):
            # Only ragged-verify algorithms build ragged layouts, and only
            # the target runs the verify.
            _validate_gdn_target_verify_layout(self._runner(ragged_verify=False))
            _validate_gdn_target_verify_layout(self._runner(is_draft_worker=True))


if __name__ == "__main__":
    unittest.main()
