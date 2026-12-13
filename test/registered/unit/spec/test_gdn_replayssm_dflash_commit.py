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


class TestGDNReplaySSMGenericCommitFold(CustomTestCase):
    def test_fp32_ring_folds_every_commit_under_mixed_chunk(self):
        """A mixed step runs a running request's bonus token through the extend
        kernels, which read `temporal`, not the ring. With mixed chunk on, an
        fp32 ring must fold every commit so `temporal` is the committed state."""
        from sglang.srt.speculative.spec_utils import commit_mamba_states_after_verify

        def fold_flag(temporal_dtype, enable_mixed_chunk):
            target_worker = MagicMock()
            pool = _gdn_pool()
            state = _spec_state(temporal_dtype=temporal_dtype)
            pool.get_speculative_mamba2_params_all_layers = lambda: state
            router = target_worker.model_runner.token_to_kv_pool.layer_router
            router.part_view.return_value = pool
            batch = MagicMock()
            batch.forward_mode.is_idle.return_value = False
            batch.req_pool_indices = torch.tensor([17])
            batch.mamba_track_indices = None
            with (
                patch(
                    "sglang.srt.speculative.spec_utils.mambaish_config",
                    return_value={"some": "config"},
                ),
                patch(
                    "sglang.srt.speculative.spec_utils.get_schedule",
                    return_value=SimpleNamespace(enable_mixed_chunk=enable_mixed_chunk),
                ),
                patch(_GDN_COMMIT) as commit,
                patch(f"{_BACKEND}.commit_ple_states_after_verify"),
            ):
                commit_mamba_states_after_verify(
                    target_worker,
                    batch,
                    torch.tensor([2], dtype=torch.int32),
                    torch.tensor([[0, 1, -1]], dtype=torch.int32),
                    draft_token_num=3,
                    state_slots=ForwardStateSlots(
                        torch.tensor([5]), request_units=batch.req_pool_indices
                    ),
                )
            commit.assert_called_once()
            return commit.call_args.kwargs["fold_every_commit"]

        self.assertTrue(fold_flag(torch.float32, enable_mixed_chunk=True))
        self.assertFalse(fold_flag(torch.float32, enable_mixed_chunk=False))
        self.assertTrue(fold_flag(torch.bfloat16, enable_mixed_chunk=False))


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
