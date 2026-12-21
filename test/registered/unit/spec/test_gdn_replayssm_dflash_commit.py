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

from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
    GDNReplaySSMDispatcher,
)
from sglang.srt.configs.mamba_utils import (
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
    MambaAttnBackendBase,
)
from sglang.srt.layers.attention.linear.gdn_backend import (
    GDNAttnBackend,
    _validate_gdn_target_verify_layout,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_KERNELS = "sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode"
_BACKEND = "sglang.srt.layers.attention.hybrid_linear_attn_backend"
_LINEAR_UTILS = "sglang.srt.layers.attention.linear.utils"
_GDN_COMMIT = f"{_KERNELS}.GDNReplaySSMDispatcher.commit_after_verify"
_GDN_BACKEND = "sglang.srt.layers.attention.linear.gdn_backend"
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
        replayssm_dispatcher=GDNReplaySSMDispatcher,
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
    def _backend(pool, is_draft_worker=False, dflash=False):
        backend = GDNAttnBackend.__new__(GDNAttnBackend)
        backend.is_draft_worker = is_draft_worker
        backend._model_runner = SimpleNamespace(
            spec_algorithm=SimpleNamespace(is_dflash_family=lambda: dflash)
        )
        backend.state_pool = pool
        backend.req_to_token_pool = SimpleNamespace(get_mamba_indices=lambda r: r + 100)
        backend._state_ids = SimpleNamespace(ids=lambda ids: ids + 1000)
        backend._request_ids = SimpleNamespace(ids=lambda rows: rows + 10)
        return backend

    @staticmethod
    def _batch(mode=ForwardMode.MIXED, real_bs=None):
        # Two prefill rows, then the two running requests mix_with_running appended.
        return SimpleNamespace(
            forward_mode=mode,
            req_pool_indices=torch.tensor([2, 5, 3, 7]),
            _original_batch_size=real_bs,
        )

    def _fold(
        self,
        pool,
        batch=None,
        *,
        leaves_history=True,
        is_draft_worker=False,
        dflash=False,
        speculative=True,
        mixed_chunk=True,
        streaming_session=False,
        mlp_sync=False,
    ):
        state_type = MambaPool.SpeculativeState if speculative else MambaPool.State
        pool.mamba_cache = state_type.__new__(state_type)
        state = SimpleNamespace(temporal=torch.zeros(1, dtype=torch.float32))
        pool.get_speculative_mamba2_params_all_layers = lambda: state
        with (
            patch(
                "sglang.srt.speculative.spec_utils.gdn_ring_commit_leaves_history",
                return_value=leaves_history,
            ),
            patch(
                f"{_GDN_BACKEND}.get_schedule",
                return_value=SimpleNamespace(enable_mixed_chunk=mixed_chunk),
            ),
            patch(
                f"{_GDN_BACKEND}.get_serving",
                return_value=SimpleNamespace(
                    enable_streaming_session=streaming_session
                ),
            ),
            patch(f"{_GDN_BACKEND}.require_mlp_sync", return_value=mlp_sync),
            patch(f"{_KERNELS}.fold_gdn_replayssm_pending") as fold,
        ):
            self._backend(pool, is_draft_worker, dflash)._fold_pending_spec_ring(
                batch or self._batch()
            )
        return fold

    def test_folds_every_extend_row_at_its_slot_and_ring_row(self):
        # A mixed batch can replay a prefill graph under the EXTEND label.
        for mode in (ForwardMode.MIXED, ForwardMode.EXTEND):
            with self.subTest(mode=mode):
                pool = _gdn_pool()
                fold = self._fold(pool, self._batch(mode))
                fold.assert_called_once()
                kwargs = fold.call_args.kwargs
                self.assertEqual(
                    kwargs["state_batch_indices"].tolist(), [1102, 1105, 1103, 1107]
                )
                self.assertEqual(kwargs["replay_indices"].tolist(), [12, 15, 13, 17])
                self.assertIs(kwargs["write_pos"], pool.replayssm_spec_write_pos)
                # The fold uses the backend's ring kernels, as verify and commit do.
                self.assertIs(
                    kwargs["commit_circular"],
                    GDNAttnBackend.replayssm_dispatcher.commit_circular,
                )

    def test_skips_only_where_no_extend_row_can_have_decoded(self):
        """Mixed chunking and streaming sessions bring decoded rows into an
        extend; without either, one rank extends only fresh prefills."""
        off = dict(mixed_chunk=False, streaming_session=False)
        self._fold(_gdn_pool(), **off).assert_not_called()
        for name, overrides in (
            ("mixed_chunk", dict(off, mixed_chunk=True)),
            ("streaming_session", dict(off, streaming_session=True)),
            # MLP-sync padding can relabel batches across ranks.
            ("mlp_sync", dict(off, mlp_sync=True)),
        ):
            with self.subTest(enabled=name):
                self._fold(_gdn_pool(), **overrides).assert_called_once()

    def test_padding_rows_are_not_folded(self):
        fold = self._fold(_gdn_pool(), self._batch(real_bs=2))
        self.assertEqual(fold.call_args.kwargs["replay_indices"].tolist(), [12, 15])
        # An idle DP rank has no real rows to launch the fold over.
        self._fold(_gdn_pool(), self._batch(real_bs=0)).assert_not_called()

    def test_rings_without_pending_history_are_left_alone(self):
        # Verify reconstructs from the ring itself; decode never reads it unfolded.
        for mode in (ForwardMode.TARGET_VERIFY, ForwardMode.DECODE, ForwardMode.IDLE):
            with self.subTest(mode=mode):
                self._fold(_gdn_pool(), self._batch(mode)).assert_not_called()
        self._fold(_gdn_pool(), leaves_history=False).assert_not_called()
        self._fold(_gdn_pool(), is_draft_worker=True).assert_not_called()
        # DFlash and DSpark fold every commit; the spec-ring flag without spec
        # decoding has no ring state.
        self._fold(_gdn_pool(), dflash=True).assert_not_called()
        self._fold(_gdn_pool(), speculative=False).assert_not_called()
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

    def test_every_extend_metadata_entry_folds_before_the_layers(self):
        batch = SimpleNamespace(
            forward_mode=ForwardMode.MIXED,
            mamba_track_indices=None,
            mamba_track_mask=None,
            extend_seq_lens_cpu=[3, 1],
            extend_prefix_lens=None,
            multi_item_delimiter_indices=None,
        )
        metadata = SimpleNamespace(has_mamba_track_mask=False)

        def eager(backend):
            backend.kernel_dispatcher = SimpleNamespace(extend_kernel=None)
            with (
                patch.object(
                    MambaAttnBackendBase,
                    "init_forward_metadata",
                    lambda self, fb: setattr(self, "forward_metadata", metadata),
                ),
                patch.object(GDNAttnBackend, "_init_target_verify_qkv_routing"),
                patch.object(GDNAttnBackend, "_init_prefill_conv_block_table"),
            ):
                backend.init_forward_metadata(batch)

        def graph(backend):
            with patch.object(
                GDNAttnBackend,
                "_prefill_graph_cache_indices",
                return_value=torch.tensor([0, 1]),
            ):
                backend.refresh_prefill_graph_metadata(MagicMock(), batch)

        def full_graph(backend):
            with (
                patch.object(MambaAttnBackendBase, "init_forward_metadata_out_graph"),
                patch.object(GDNAttnBackend, "_init_target_verify_qkv_routing"),
            ):
                backend.init_forward_metadata_out_graph(batch)

        for name, entry in (
            ("eager", eager),
            ("graph", graph),
            ("full_graph", full_graph),
        ):
            with (
                self.subTest(entry=name),
                patch.object(GDNAttnBackend, "_fold_pending_spec_ring") as fold,
            ):
                entry(GDNAttnBackend.__new__(GDNAttnBackend))
                fold.assert_called_once_with(batch)


class TestGDNReplaySSMRingFlushRule(CustomTestCase):
    def test_fixed_draft_of_half_the_ring_flushes_every_commit(self):
        """The cursor rule flushes when new_wp + 2 * draft > ring; with at least one
        accepted token that holds on every commit once 2 * draft >= ring."""
        from sglang.srt.speculative import spec_utils

        ring = 16
        state = SimpleNamespace(replayssm_d=torch.zeros(1, 1, 1, ring, 1))

        def flushes(num_draft, adaptive=False):
            spec = SimpleNamespace(
                speculative_num_draft_tokens=num_draft, speculative_adaptive=adaptive
            )
            with patch.object(spec_utils, "get_spec", return_value=spec):
                return spec_utils._gdn_ring_flushes_every_commit(state)

        self.assertTrue(flushes(ring // 2))
        self.assertFalse(flushes(ring // 2 - 1))
        # An adaptive width can drop below half the ring between steps.
        self.assertFalse(flushes(ring // 2, adaptive=True))
        self.assertFalse(flushes(None))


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
