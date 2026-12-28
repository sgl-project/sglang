"""Unit tests for AscendMambaAttnBackendBase and AscendHybridLinearAttnBackend."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.hardware_backend.npu.attention import (  # noqa: E402
    ascend_hybrid_linear_attn_backend as hla_mod,
)
from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (  # noqa: E402
    _ASCEND_UB_BYTES,
    AscendHybridLinearAttnBackend,
    AscendMambaAttnBackendBase,
    _mamba_scatter_h_block_size,
)
from sglang.srt.mem_cache.ple_state_pool import (  # noqa: E402
    NGRAM_PART,
    SHORT_CONV_PART,
    NGramPool,
    ShortConvPool,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.runtime_context import get_context  # noqa: E402

_MAX_BS = 2


_DRAFT_TOKEN_NUM = 2


_PAD_SLOT = 99


def _mode(*, decode=False, verify=False) -> Any:
    return type(
        "_Mode",
        (),
        {
            "is_decode_or_idle": lambda self: decode,
            "is_target_verify": lambda self: verify,
            "__repr__": lambda self: f"mode(decode={decode}, verify={verify})",
        },
    )()


def _backend(mamba_indices):
    """Hand-built backend with the buffers ``init_cuda_graph_state`` allocates."""
    backend = object.__new__(AscendMambaAttnBackendBase)
    backend.pad_slot_id = _PAD_SLOT
    backend.device = torch.device("cpu")
    backend.state_indices_list = []
    backend.state_indices_list_gdn = []
    backend.query_start_loc_list = []
    backend.retrieve_next_token_list = []
    backend.retrieve_next_sibling_list = []
    backend.retrieve_parent_token_list = []
    for i in range(_MAX_BS):
        backend.state_indices_list.append(
            torch.full((i + 1,), _PAD_SLOT, dtype=torch.int32, device=backend.device)
        )
        backend.state_indices_list_gdn.append(
            torch.full(
                ((i + 1) * _DRAFT_TOKEN_NUM,),
                _PAD_SLOT,
                dtype=torch.int32,
                device=backend.device,
            )
        )
        backend.query_start_loc_list.append(
            torch.zeros((i + 2,), dtype=torch.int32, device=backend.device)
        )
        for name in (
            "retrieve_next_token_list",
            "retrieve_next_sibling_list",
            "retrieve_parent_token_list",
        ):
            getattr(backend, name).append(
                torch.zeros(
                    (i + 1, _DRAFT_TOKEN_NUM),
                    dtype=torch.int32,
                    device=backend.device,
                )
            )
    backend.cached_cuda_graph_decode_query_start_loc = torch.arange(
        0, _MAX_BS + 1, dtype=torch.int32, device=backend.device
    )
    backend.cached_cuda_graph_verify_query_start_loc = torch.arange(
        0,
        _MAX_BS * _DRAFT_TOKEN_NUM + 1,
        step=_DRAFT_TOKEN_NUM,
        dtype=torch.int32,
        device=backend.device,
    )
    backend.req_to_token_pool = type(
        "_ReqToToken", (), {"get_mamba_indices": lambda self, idx: mamba_indices}
    )()
    return backend


class TestCaptureMetadata(CustomTestCase):
    def _mamba_indices(self, bs):
        return torch.arange(10, 10 + bs, dtype=torch.int32)

    def test_decode_fills_query_start_loc(self):
        backend = _backend(self._mamba_indices(2))

        metadata = backend._capture_metadata(
            bs=2,
            req_pool_indices=torch.tensor([3, 4]),
            forward_mode=_mode(decode=True),
            spec_info=None,
        )

        self.assertEqual(metadata.query_start_loc.tolist(), [0, 1, 2])
        self.assertEqual(metadata.mamba_cache_indices.tolist(), [10, 11])
        # GDN slots are allocated but not filled for plain decode.
        self.assertIsNotNone(metadata.mamba_cache_indices_gdn)
        self.assertEqual(metadata.mamba_cache_indices_gdn.tolist(), [_PAD_SLOT] * 4)
        self.assertIsNone(metadata.retrieve_next_token)

    def test_target_verify_fills_gdn_slots(self):
        backend = _backend(self._mamba_indices(2))
        spec_info: Any = type(
            "_Spec", (), {"draft_token_num": _DRAFT_TOKEN_NUM, "topk": 1}
        )()

        metadata = backend._capture_metadata(
            bs=2,
            req_pool_indices=torch.tensor([3, 4]),
            forward_mode=_mode(verify=True),
            spec_info=spec_info,
        )

        self.assertEqual(metadata.query_start_loc.tolist(), [0, 2, 4])
        self.assertEqual(metadata.mamba_cache_indices.tolist(), [10, 11])
        self.assertIsNotNone(metadata.mamba_cache_indices_gdn)
        self.assertEqual(metadata.mamba_cache_indices_gdn.tolist(), [0, 1, 2, 3])
        self.assertIsNone(metadata.retrieve_next_token)

    def test_target_verify_topk_tree_returns_retrieve_buffers(self):
        backend = _backend(self._mamba_indices(1))
        spec_info: Any = type(
            "_Spec", (), {"draft_token_num": _DRAFT_TOKEN_NUM, "topk": 2}
        )()

        metadata = backend._capture_metadata(
            bs=1,
            req_pool_indices=torch.tensor([3]),
            forward_mode=_mode(verify=True),
            spec_info=spec_info,
        )

        self.assertIsNotNone(metadata.retrieve_next_token)
        self.assertIsNotNone(metadata.retrieve_next_sibling)
        self.assertIsNotNone(metadata.retrieve_parent_token)
        self.assertIsNone(metadata.mamba_cache_indices_gdn)

    def test_invalid_mode_raises(self):
        backend = _backend(self._mamba_indices(1))

        with self.assertRaisesRegex(ValueError, "Invalid forward mode"):
            backend._capture_metadata(
                bs=1,
                req_pool_indices=torch.tensor([3]),
                forward_mode=_mode(),
                spec_info=None,
            )


def _make_model_runner(mamba_map):
    state_pool = SimpleNamespace()
    router = SimpleNamespace(
        part_view=lambda _part: state_pool,
        part_indices=lambda _part: [0],
    )
    return SimpleNamespace(
        server_args=SimpleNamespace(enable_mis=False),
        device=torch.device("cpu"),
        is_draft_worker=False,
        req_to_token_pool=SimpleNamespace(
            state_sub_pool=object(),
            holds_state_slots=False,
            get_mamba_indices=lambda req_idx: mamba_map[req_idx],
        ),
        token_to_kv_pool=SimpleNamespace(layer_router=router),
        runner_ids=SimpleNamespace(
            state_ids=lambda _sp: object(),
            request_ids=lambda: object(),
        ),
    )


class TestMambaScatterHBlockSize(CustomTestCase):
    def test_power_of_two_and_non_power_of_two_shapes(self):
        cache_f16 = torch.empty((1, 1, 2, 4, 16, 16), dtype=torch.float16)
        # 16 * 16 * 2 bytes = 512 bytes/plane -> (96 KiB) // 512 = 192
        self.assertEqual(
            _mamba_scatter_h_block_size(cache_f16), (_ASCEND_UB_BYTES // 2) // 512
        )

        cache_f32 = torch.empty((1, 1, 2, 4, 12, 20), dtype=torch.float32)
        # next_pow2(12)=16, next_pow2(20)=32 -> 512 * 4 = 2048 bytes -> 48
        self.assertEqual(
            _mamba_scatter_h_block_size(cache_f32), (_ASCEND_UB_BYTES // 2) // 2048
        )

    def test_ub_overflow_clamps_to_one_and_warns_once(self):
        cache_big = torch.empty((1, 1, 2, 1, 256, 128), dtype=torch.float32)
        with patch.object(hla_mod.logger, "warning_once") as warn:
            self.assertEqual(_mamba_scatter_h_block_size(cache_big), 1)
        warn.assert_called_once()
        self.assertIn("Ascend UB tile budget", warn.call_args.args[0])


class TestAscendMambaBackendInitAndReplay(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(get_context().override_server_args(device="cpu"))

    def _build_backend(self, mamba_map):
        backend = AscendMambaAttnBackendBase(_make_model_runner(mamba_map))
        backend.init_cuda_graph_state(max_bs=3, max_num_tokens=6)
        return backend

    def test_init_and_init_cuda_graph_state(self):
        mamba_map = torch.tensor([10, 11, 12, 13], dtype=torch.int32)
        backend = AscendMambaAttnBackendBase(_make_model_runner(mamba_map))
        self.assertEqual(backend.state_indices_list_gdn, [])
        self.assertEqual(backend.get_cuda_graph_seq_len_fill_value(), 0)
        self.assertEqual(backend._graph_seq_len_fill_value, 0)

        with self.assertRaisesRegex(AssertionError, "must be divisible"):
            backend.init_cuda_graph_state(max_bs=3, max_num_tokens=5)

        backend.init_cuda_graph_state(max_bs=3, max_num_tokens=6)
        self.assertEqual(len(backend.state_indices_list), 3)
        self.assertEqual(len(backend.state_indices_list_gdn), 3)
        self.assertEqual(tuple(backend.state_indices_list[1].shape), (2,))
        self.assertEqual(tuple(backend.state_indices_list_gdn[1].shape), (4,))
        self.assertTrue(
            torch.all(backend.state_indices_list_gdn[2] == backend.pad_slot_id)
        )
        self.assertEqual(tuple(backend.query_start_loc_list[2].shape), (4,))
        self.assertEqual(tuple(backend.retrieve_next_token_list[2].shape), (3, 2))
        torch.testing.assert_close(
            backend.cached_cuda_graph_decode_query_start_loc,
            torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        )
        torch.testing.assert_close(
            backend.cached_cuda_graph_verify_query_start_loc,
            torch.tensor([0, 2, 4, 6], dtype=torch.int32),
        )

    def test_replay_metadata_decode_verify_tree_and_errors(self):
        mamba_map = torch.tensor([0, 10, 20, 30], dtype=torch.int32)
        backend = self._build_backend(mamba_map)

        with self.assertRaises(NotImplementedError):
            backend._replay_metadata(
                bs=2,
                req_pool_indices=torch.tensor([1, 2], dtype=torch.int32),
                forward_mode=ForwardMode.DECODE,
                spec_info=None,
                seq_lens_cpu=None,
                ragged_verify_layout=object(),
            )

        # Decode with seq_lens_cpu=None -> num_padding = 0
        req_decode = torch.tensor([1, 2, 3], dtype=torch.int32)
        meta_dec = backend._replay_metadata(
            bs=3,
            req_pool_indices=req_decode,
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
            seq_lens_cpu=None,
        )
        torch.testing.assert_close(
            meta_dec.query_start_loc, torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        )
        torch.testing.assert_close(
            meta_dec.mamba_cache_indices,
            torch.tensor([10, 20, 30], dtype=torch.int32),
        )

        # Decode with 2 padded slots (seq_lens == 0)
        req_padded = torch.tensor([1, 2, 3], dtype=torch.int32)
        meta_pad = backend._replay_metadata(
            bs=3,
            req_pool_indices=req_padded,
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
            seq_lens_cpu=torch.tensor([5, 0, 0], dtype=torch.int32),
        )
        torch.testing.assert_close(
            req_padded, torch.tensor([1, 0, 0], dtype=torch.int32)
        )
        torch.testing.assert_close(
            meta_pad.mamba_cache_indices,
            torch.tensor([10, 0, 0], dtype=torch.int32),
        )
        torch.testing.assert_close(
            meta_pad.query_start_loc, torch.tensor([0, 1, 1, 1], dtype=torch.int32)
        )

        # Target verify without and with padding, topk=1
        spec_topk1 = SimpleNamespace(draft_token_num=2, topk=1)
        meta_v0 = backend._replay_metadata(
            bs=2,
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int32),
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=spec_topk1,
            seq_lens_cpu=torch.tensor([4, 6], dtype=torch.int32),
        )
        torch.testing.assert_close(
            meta_v0.query_start_loc, torch.tensor([0, 2, 4], dtype=torch.int32)
        )
        torch.testing.assert_close(
            meta_v0.mamba_cache_indices_gdn,
            torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        )

        meta_v1 = backend._replay_metadata(
            bs=2,
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int32),
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=spec_topk1,
            seq_lens_cpu=torch.tensor([4, 0], dtype=torch.int32),
        )
        torch.testing.assert_close(
            meta_v1.query_start_loc, torch.tensor([0, 2, 2], dtype=torch.int32)
        )

        # Target verify with topk > 1 and track indices
        next_tok = torch.tensor([[1, -1]], dtype=torch.int32)
        next_sib = torch.tensor([[-1, -1]], dtype=torch.int32)
        track = torch.tensor([7, 8], dtype=torch.int32)
        spec_tree = SimpleNamespace(
            draft_token_num=2,
            topk=2,
            retrive_next_token=next_tok,
            retrive_next_sibling=next_sib,
        )
        meta_tree = backend._replay_metadata(
            bs=2,
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int32),
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=spec_tree,
            seq_lens_cpu=torch.tensor([4, 4], dtype=torch.int32),
            mamba_track_indices=track,
        )
        self.assertIs(meta_tree.mamba_track_indices, track)
        torch.testing.assert_close(meta_tree.retrieve_next_token[:1], next_tok)
        torch.testing.assert_close(meta_tree.retrieve_next_sibling[:1], next_sib)

        with self.assertRaisesRegex(ValueError, "Invalid forward mode"):
            backend._replay_metadata(
                bs=1,
                req_pool_indices=torch.tensor([1], dtype=torch.int32),
                forward_mode=ForwardMode.EXTEND,
                spec_info=None,
                seq_lens_cpu=None,
            )


class TestAscendHybridMtpVerifyUpdate(CustomTestCase):
    def test_update_mamba_state_after_mtp_verify_with_and_without_tracking(self):
        """Check state updates after MTP verify.

        - Mamba calls the state copy and rollback kernels.
        - PLE reads the right rows with PP speculation on or off.
        - PLE saves the accepted short-conv and N-gram states.
        - Tracking saves an extra copy only for selected requests.
        """
        # 1 layer, 6 state slots, conv channels=2, width=3; intermediate draft_token_num=3
        conv_states = torch.arange(36, dtype=torch.float32).reshape(1, 6, 2, 3)
        ssm_states = torch.zeros((1, 6, 2, 8, 8), dtype=torch.float16)
        intermediate_ssm = torch.zeros((1, 2, 3, 2, 8, 8), dtype=torch.float16)

        # Set up the two PLE history pools.
        ple_pool_kwargs = dict(
            size=5, device="cpu", spec_state_size=5, speculative_num_draft_tokens=3
        )
        ple_conv = ShortConvPool(
            state_shape=(2, 3), layer_ids=[0], dtype=torch.float32, **ple_pool_kwargs
        )
        ple_ngram = NGramPool(context_len=2, eos_token_id=17, **ple_pool_kwargs)
        router = SimpleNamespace(
            part_view={SHORT_CONV_PART: ple_conv, NGRAM_PART: ple_ngram}.get
        )
        ple_histories = (
            (ple_conv.layer_cache(0), ple_conv.layer_intermediate_cache(0)),
            (ple_ngram.context, ple_ngram.intermediate_context),
        )
        # Real N-gram histories overlap between steps, e.g. [8, 9] then [9, 10].
        # Use unique values here to catch copies from the wrong row or step.
        for state, draft in ple_histories:
            state.fill_(-1)
            draft.copy_(torch.arange(draft.numel()).reshape_as(draft))

        backend = object.__new__(AscendHybridLinearAttnBackend)
        backend.linear_attn_backend = SimpleNamespace(
            # PLE gets its short-conv and N-gram histories through the router.
            token_to_kv_pool=SimpleNamespace(layer_router=router),
            # Mamba gets its conv and SSM states from the state pool.
            state_pool=SimpleNamespace(
                get_speculative_mamba2_params_all_layers=lambda: SimpleNamespace(
                    conv=[conv_states],
                    temporal=ssm_states,
                    intermediate_ssm=intermediate_ssm,
                )
            ),
        )
        slots = SimpleNamespace(
            working=torch.tensor([0, 1, 2], dtype=torch.int32),
            track=torch.tensor([4, 5, 3], dtype=torch.int32),
        )
        backend.forward_state_slots = MagicMock(return_value=slots)
        req_pool_indices = torch.tensor([3, 2], dtype=torch.int32)

        with (
            envs.SGLANG_ENABLE_PP_SPEC.override(False),
            patch.object(hla_mod, "move_intermediate_cache") as move_mock,
            patch.object(hla_mod, "conv_state_rollback") as rollback_mock,
        ):
            # Case 1: no track indices, resolves state_slots via forward_state_slots
            backend.update_mamba_state_after_mtp_verify(
                last_correct_step_indices=torch.tensor([1, 2], dtype=torch.int32),
                mamba_track_indices=None,
                mamba_steps_to_track=None,
                req_pool_indices=req_pool_indices,
                model=None,
            )
            backend.forward_state_slots.assert_called_once_with(2, None)
            self.assertEqual(move_mock.call_count, 1)
            self.assertEqual(rollback_mock.call_count, 1)
            self.assertEqual(
                move_mock.call_args.kwargs["h_block_size"],
                _mamba_scatter_h_block_size(intermediate_ssm),
            )
            self.assertEqual(rollback_mock.call_args.args[3], 3)
            # Without PP speculation, PLE reads batch rows 0 and 1.
            for state, draft in ple_histories:
                expected = torch.full_like(state, -1)
                expected[0], expected[1] = draft[0, 1], draft[1, 2]
                torch.testing.assert_close(state, expected)

        with (
            envs.SGLANG_ENABLE_PP_SPEC.override(True),
            patch.object(hla_mod, "move_intermediate_cache") as move_mock,
            patch.object(hla_mod, "conv_state_rollback") as rollback_mock,
        ):
            # Case 2: with track indices, slot 0 (>=0) copies working slot 0; slot 1 (<0) stays untouched
            expected_working0 = conv_states[:, 0].clone()
            expected_track5 = conv_states[:, 5].clone()
            backend.update_mamba_state_after_mtp_verify(
                last_correct_step_indices=torch.tensor([1, 0], dtype=torch.int32),
                mamba_track_indices=torch.tensor([4, 5], dtype=torch.int32),
                mamba_steps_to_track=torch.tensor([0, -1], dtype=torch.int32),
                req_pool_indices=req_pool_indices,
                model=None,
                state_slots=slots,
            )
            self.assertEqual(move_mock.call_count, 2)
            self.assertEqual(rollback_mock.call_count, 2)
            torch.testing.assert_close(conv_states[:, 4], expected_working0)
            torch.testing.assert_close(conv_states[:, 5], expected_track5)
            # With PP speculation, PLE reads request pool rows 3 and 2.
            for state, draft in ple_histories:
                expected = torch.full_like(state, -1)
                expected[0], expected[1] = draft[3, 1], draft[2, 0]
                expected[4] = draft[3, 0]
                torch.testing.assert_close(state, expected)


class TestAscendReplaySSMMetadata(CustomTestCase):
    def test_graph_cursor_advance_and_padding(self):
        with get_context().override_server_args(
            device="cpu", mamba_track_interval=8, disable_radix_cache=False
        ):
            mamba_map = torch.tensor([0, 2, 4, 5], dtype=torch.int32)
            runner = _make_model_runner(mamba_map)
            pool = runner.token_to_kv_pool.layer_router.part_view(None)
            pool.enable_linear_replayssm = True
            pool.linear_replayssm_cache_len = 3
            pool.replayssm_is_kda = False
            pool.replayssm_write_pos = torch.zeros((6,), dtype=torch.int32)

            backend = AscendMambaAttnBackendBase(runner)
            backend.init_cuda_graph_state(max_bs=3, max_num_tokens=6)

            meta_cap = backend._capture_metadata(
                bs=3,
                req_pool_indices=torch.tensor([1, 2, 3], dtype=torch.int32),
                forward_mode=ForwardMode.DECODE,
                spec_info=None,
            )
            self.assertIs(
                meta_cap.replayssm_write_pos, backend.replayssm_write_pos_list[2]
            )

            # Active req 1 -> slot 2; two padded rows -> -1; L=3 wraps 0, 1, 2 -> 0.
            seen = []
            for seq_len in (5, 6, 7):
                meta = backend._replay_metadata(
                    bs=3,
                    req_pool_indices=torch.tensor([1, 2, 3], dtype=torch.int32),
                    forward_mode=ForwardMode.DECODE,
                    spec_info=None,
                    seq_lens_cpu=torch.tensor([seq_len, 0, 0], dtype=torch.int32),
                )
                self.assertEqual(meta.mamba_cache_indices.tolist(), [2, -1, -1])
                seen.append(int(meta.replayssm_write_pos[0].item()))
            self.assertEqual(seen, [0, 1, 2])
            self.assertEqual(pool.replayssm_write_pos.tolist(), [0] * 6)

            # Track boundary (seq_len=8 % 8 == 0) force-flushes mid-ring and resets to 0.
            pool.replayssm_write_pos[2] = 1
            meta_ff = backend._replay_metadata(
                bs=3,
                req_pool_indices=torch.tensor([1, 2, 3], dtype=torch.int32),
                forward_mode=ForwardMode.DECODE,
                spec_info=None,
                seq_lens_cpu=torch.tensor([8, 0, 0], dtype=torch.int32),
            )
            self.assertEqual(int(meta_ff.replayssm_force_flush[0].item()), 1)
            self.assertTrue(backend._replayssm_ff_dirty[2])
            self.assertEqual(int(pool.replayssm_write_pos[2].item()), 0)

            # Next non-flush step clears dirty force_flush buffer back to 0 (even with padded rows).
            meta_clear = backend._replay_metadata(
                bs=3,
                req_pool_indices=torch.tensor([1, 2, 3], dtype=torch.int32),
                forward_mode=ForwardMode.DECODE,
                spec_info=None,
                seq_lens_cpu=torch.tensor([9, 0, 0], dtype=torch.int32),
            )
            self.assertEqual(meta_clear.replayssm_force_flush.tolist(), [0, 0, 0])
            self.assertFalse(backend._replayssm_ff_dirty[2])
            self.assertEqual(int(meta_clear.replayssm_write_pos[0].item()), 0)
            self.assertEqual(int(pool.replayssm_write_pos[2].item()), 1)

    def test_disable_radix_cache_skips_force_flush_allocation(self):
        with get_context().override_server_args(
            device="cpu", mamba_track_interval=8, disable_radix_cache=True
        ):
            mamba_map = torch.tensor([0, 2, 4, 5], dtype=torch.int32)
            runner = _make_model_runner(mamba_map)
            pool = runner.token_to_kv_pool.layer_router.part_view(None)
            pool.enable_linear_replayssm = True
            pool.linear_replayssm_cache_len = 3
            pool.replayssm_is_kda = False
            pool.replayssm_write_pos = torch.zeros((6,), dtype=torch.int32)

            backend = AscendMambaAttnBackendBase(runner)
            backend.init_cuda_graph_state(max_bs=3, max_num_tokens=6)
            self.assertIsNone(backend.replayssm_force_flush_list)
            self.assertIsNone(backend._replayssm_ff_dirty)

            seen = []
            for seq_len in (7, 8, 9, 10):
                meta = backend._replay_metadata(
                    bs=3,
                    req_pool_indices=torch.tensor([1, 2, 3], dtype=torch.int32),
                    forward_mode=ForwardMode.DECODE,
                    spec_info=None,
                    seq_lens_cpu=torch.tensor([seq_len, 0, 0], dtype=torch.int32),
                )
                self.assertIsNone(meta.replayssm_force_flush)
                seen.append(int(meta.replayssm_write_pos[0].item()))
            self.assertEqual(seen, [0, 1, 2, 0])
            self.assertEqual(int(pool.replayssm_write_pos[2].item()), 1)

            # Non-decode modes (e.g. TARGET_VERIFY) must not populate ReplaySSM
            # metadata or launch the cursor helper.
            spec_info = SimpleNamespace(draft_token_num=2, topk=1)
            meta_verify_cap = backend._capture_metadata(
                bs=3,
                req_pool_indices=torch.tensor([1, 2, 3], dtype=torch.int32),
                forward_mode=ForwardMode.TARGET_VERIFY,
                spec_info=spec_info,
            )
            self.assertIsNone(meta_verify_cap.replayssm_write_pos)
            self.assertIsNone(meta_verify_cap.replayssm_force_flush)

            before_verify = pool.replayssm_write_pos.clone()
            with patch.object(
                hla_mod, "snapshot_and_advance_replayssm_write_pos"
            ) as cursor_mock:
                meta_verify = backend._replay_metadata(
                    bs=3,
                    req_pool_indices=torch.tensor([1, 2, 3], dtype=torch.int32),
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    spec_info=spec_info,
                    seq_lens_cpu=torch.tensor([10, 0, 0], dtype=torch.int32),
                )
            cursor_mock.assert_not_called()
            self.assertIsNone(meta_verify.replayssm_write_pos)
            self.assertIsNone(meta_verify.replayssm_force_flush)
            self.assertTrue(torch.equal(pool.replayssm_write_pos, before_verify))


if __name__ == "__main__":
    unittest.main()
