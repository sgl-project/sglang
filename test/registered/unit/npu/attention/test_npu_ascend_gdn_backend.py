"""Unit tests for the Ascend GDN linear attention backend."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

# Loaded before the torch_npu stub below: importing transformers runs
# accelerate's find_spec("torch_npu"), which fails on a mock without __spec__.
import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=9, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention import (  # noqa: E402
    ascend_gdn_backend as gdn_mod,
)
from sglang.srt.hardware_backend.npu.attention.ascend_gdn_backend import (  # noqa: E402
    AscendGDNAttnBackend,
)
from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (  # noqa: E402
    AscendMambaAttnBackendBase,
)
from sglang.srt.layers.attention.linear.gdn_backend import (  # noqa: E402
    GDNKernelDispatcher,
)
from sglang.srt.mem_cache.memory_pool import MambaPool  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402


class _FakeLinearAttnBackend:
    """Triton-only linear attention kernel backend for dispatcher wiring."""

    def is_triton(self):
        return True

    def is_intel_xpu(self):
        return False

    def is_cutedsl(self):
        return False

    def is_flashinfer(self):
        return False

    def is_helion(self):
        return False

    def is_aiter(self):
        return False


def _make_layer(**overrides) -> Any:
    layer = SimpleNamespace(
        layer_id=0,
        conv_weights=torch.randn(24, 4),
        bias=torch.randn(24),
        q_dim=8,
        k_dim=8,
        v_dim=8,
        num_q_heads=2,
        head_q_dim=4,
        num_k_heads=2,
        head_k_dim=4,
        num_v_heads=2,
        head_v_dim=4,
        A_log=torch.randn(2),
        dt_bias=torch.randn(2),
    )
    for key, value in overrides.items():
        setattr(layer, key, value)
    return layer


def _make_layer_cache(
    conv_slots=4, window=4, channels=24, heads=2, k_dim=4, v_dim=4
) -> Any:
    return SimpleNamespace(
        conv=[torch.zeros(conv_slots, window, channels)],
        temporal=torch.zeros(conv_slots, heads, k_dim, v_dim),
        intermediate_ssm=torch.zeros(conv_slots, 1, 3, heads, k_dim, v_dim),
        intermediate_conv_window=[torch.zeros(conv_slots, 3, window, channels)],
    )


def _make_backend():
    """Build an instance without the heavy NPU base __init__."""
    backend = object.__new__(AscendGDNAttnBackend)
    backend.forward_metadata = None
    backend.graph_mode = False
    backend.conv_states_shape = torch.Size((2, 4, 24))
    backend.kernel_dispatcher = MagicMock()
    backend.num_accept_tokens = None
    backend.actual_seq_lengths = None
    backend.ssm_state_indices = None
    return backend


def _make_metadata(
    *,
    cache_indices=None,
    query_start_loc=None,
    has_mamba_track_mask=False,
    cache_indices_gdn=None,
) -> Any:
    return SimpleNamespace(
        mamba_cache_indices=(
            torch.tensor([0, 1], dtype=torch.int32)
            if cache_indices is None
            else cache_indices
        ),
        query_start_loc=(
            torch.tensor([0, 1, 2], dtype=torch.int32)
            if query_start_loc is None
            else query_start_loc
        ),
        has_mamba_track_mask=has_mamba_track_mask,
        cache_indices_gdn=cache_indices_gdn,
        mamba_cache_indices_gdn=cache_indices_gdn,
        retrieve_next_token=None,
        retrieve_next_sibling=None,
        retrieve_parent_token=None,
        track_conv_indices=None,
        conv_states_mask_indices=None,
    )


class TestInit(CustomTestCase):
    def test_conv_states_shape_and_dispatcher(self):
        conv = torch.zeros(2, 3, 5)
        model_runner: Any = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(
                mamba_pool=SimpleNamespace(
                    mamba_cache=SimpleNamespace(conv=[conv]),
                )
            ),
            linear_attn_backends=SimpleNamespace(
                decode=_FakeLinearAttnBackend(), prefill=_FakeLinearAttnBackend()
            ),
        )
        bound = SimpleNamespace(
            decode=_FakeLinearAttnBackend(),
            prefill=_FakeLinearAttnBackend(),
            verify=_FakeLinearAttnBackend(),
        )
        with (
            patch.object(AscendMambaAttnBackendBase, "__init__", lambda self, mr: None),
            patch(
                "sglang.srt.hardware_backend.npu.attention.ascend_gdn_backend.bound_linear_attn_backends",
                return_value=bound,
            ),
        ):
            backend = AscendGDNAttnBackend(model_runner)

        # [layers, pool, window, channels] is transposed to [..., channels, window].
        self.assertEqual(backend.conv_states_shape, torch.Size((2, 5, 3)))
        self.assertIsInstance(backend.kernel_dispatcher, GDNKernelDispatcher)


class TestPrepareGdnInputs(CustomTestCase):
    def setUp(self):
        self.backend = _make_backend()
        self.backend.forward_metadata = _make_metadata()

    def test_target_verify(self):
        # TARGET_VERIFY also reports is_prefill(), so actual_seq_lengths ends up
        # coming from the query_start_loc diff rather than batch_size * draft.
        self.backend.forward_metadata = _make_metadata(
            query_start_loc=torch.tensor([0, 3, 6], dtype=torch.int32)
        )
        forward_mode = ForwardMode.TARGET_VERIFY
        spec_info = SimpleNamespace(draft_token_num=3)
        self.backend.prepare_gdn_inputs(2, forward_mode, spec_info)
        self.assertTrue(
            torch.equal(
                self.backend.actual_seq_lengths,
                torch.tensor([3, 3], dtype=torch.int32),
            )
        )
        # One state index per (request, draft token).
        self.assertEqual(self.backend.ssm_state_indices.numel(), 6)
        self.assertTrue(
            torch.equal(
                self.backend.num_accept_tokens,
                torch.tensor([1, 1], dtype=torch.int32),
            )
        )

    def test_prefill_uses_query_start_loc_diff(self):
        self.backend.forward_metadata = _make_metadata(
            query_start_loc=torch.tensor([0, 3, 5], dtype=torch.int32)
        )
        self.backend.prepare_gdn_inputs(2, ForwardMode.EXTEND, None)
        self.assertTrue(
            torch.equal(
                self.backend.actual_seq_lengths,
                torch.tensor([3, 2], dtype=torch.int32),
            )
        )
        self.assertTrue(
            torch.equal(
                self.backend.ssm_state_indices,
                torch.tensor([0, 1], dtype=torch.int32),
            )
        )

    def test_decode_uses_cache_indices(self):
        self.backend.prepare_gdn_inputs(2, ForwardMode.DECODE, None)
        self.assertTrue(
            torch.equal(
                self.backend.actual_seq_lengths,
                torch.tensor([1, 1], dtype=torch.int32),
            )
        )
        self.assertTrue(
            torch.equal(
                self.backend.ssm_state_indices,
                torch.tensor([0, 1], dtype=torch.int32),
            )
        )


class TestPrepareMambaTrackMetadata(CustomTestCase):
    def test_mask_present_selects_indices(self):
        backend = _make_backend()
        backend.forward_metadata = SimpleNamespace(has_mamba_track_mask=True)
        forward_batch: Any = SimpleNamespace(
            mamba_track_mask=torch.tensor([True, False, True]),
            mamba_track_indices=torch.tensor([10, 11, 12]),
        )
        backend._prepare_mamba_track_metadata(forward_batch)
        mask_indices = backend.forward_metadata.conv_states_mask_indices
        self.assertIsNotNone(mask_indices)
        self.assertTrue(
            torch.equal(
                mask_indices,
                torch.tensor([10, 12]),
            )
        )

    def test_mask_absent_is_noop(self):
        backend = _make_backend()
        backend.forward_metadata = SimpleNamespace(has_mamba_track_mask=False)
        backend._prepare_mamba_track_metadata(SimpleNamespace())
        self.assertFalse(hasattr(backend.forward_metadata, "conv_states_mask_indices"))


class TestInitForwardMetadata(CustomTestCase):
    def _forward_batch(self, mode) -> Any:
        return SimpleNamespace(
            batch_size=2,
            forward_mode=mode,
            spec_info=None,
            seq_lens=torch.tensor([4, 5], dtype=torch.int32),
        )

    def test_draft_extend_v2_returns_early(self):
        backend = _make_backend()
        with patch.object(AscendMambaAttnBackendBase, "init_forward_metadata") as base:
            backend.init_forward_metadata(
                self._forward_batch(ForwardMode.DRAFT_EXTEND_V2)
            )
        base.assert_not_called()
        self.assertIsNone(backend.forward_metadata)

    def test_eager_sets_inputs_and_graph_mode(self):
        backend = _make_backend()
        backend.prepare_gdn_inputs = MagicMock()
        backend._prepare_mamba_track_metadata = MagicMock()

        def _base(self, forward_batch):
            self.forward_metadata = _make_metadata()

        with patch.object(AscendMambaAttnBackendBase, "init_forward_metadata", _base):
            backend.init_forward_metadata(self._forward_batch(ForwardMode.EXTEND))
        self.assertFalse(backend.graph_mode)
        backend.prepare_gdn_inputs.assert_called_once()
        backend._prepare_mamba_track_metadata.assert_called_once()

    def test_out_graph_sets_graph_mode(self):
        backend = _make_backend()
        backend.prepare_gdn_inputs = MagicMock()
        backend._prepare_mamba_track_metadata = MagicMock()

        def _base(self, forward_batch, in_capture=False):
            self.forward_metadata = _make_metadata()

        with patch.object(
            AscendMambaAttnBackendBase, "init_forward_metadata_out_graph", _base
        ):
            backend.init_forward_metadata_out_graph(
                self._forward_batch(ForwardMode.DECODE), in_capture=True
            )
        self.assertTrue(backend.graph_mode)
        backend.prepare_gdn_inputs.assert_called_once()

    def test_out_graph_draft_extend_v2_returns_early(self):
        backend = _make_backend()
        backend.prepare_gdn_inputs = MagicMock()
        backend.init_forward_metadata_out_graph(
            self._forward_batch(ForwardMode.DRAFT_EXTEND_V2)
        )
        backend.prepare_gdn_inputs.assert_not_called()


class TestGetConvWeightsT(CustomTestCase):
    def test_caches_transposed_weights(self):
        backend = _make_backend()
        layer = _make_layer()
        first = backend._get_conv_weights_t(layer)
        second = backend._get_conv_weights_t(layer)
        self.assertIs(first, second)
        self.assertEqual(first.shape, (4, 24))
        self.assertTrue(torch.equal(first, layer.conv_weights.transpose(0, 1)))


class TestForwardDecode(CustomTestCase):
    def test_decode_shapes_and_tracking(self):
        backend = _make_backend()
        backend.forward_metadata = _make_metadata()
        layer = _make_layer()
        layer_cache = _make_layer_cache()
        backend.state_layer_cache = MagicMock(return_value=layer_cache)
        backend.track_mamba_state_decode = MagicMock()
        backend.kernel_dispatcher.decode = MagicMock(return_value="core_out")

        with patch.object(
            gdn_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(2, 24))
        ) as conv:
            out = backend.forward_decode(
                layer,
                SimpleNamespace(batch_size=2),
                torch.zeros(2, 24),
                torch.zeros(2),
                torch.zeros(2),
            )

        self.assertEqual(out, "core_out")
        self.assertEqual(conv.call_args.kwargs["run_mode"], 1)
        kwargs = backend.kernel_dispatcher.decode.call_args.kwargs
        self.assertEqual(kwargs["q"].shape, (1, 2, 2, 4))
        self.assertEqual(kwargs["v"].shape, (1, 2, 2, 4))
        backend.track_mamba_state_decode.assert_called_once()


class TestForwardExtend(CustomTestCase):
    def _backend(self, mode, **batch_kwargs):
        backend = _make_backend()
        backend.forward_metadata = _make_metadata()
        backend.state_layer_cache = MagicMock(return_value=_make_layer_cache())
        backend.chunk_gdn = MagicMock()
        backend._track_mamba_state_extend = MagicMock()
        forward_batch: Any = SimpleNamespace(
            forward_mode=mode,
            extend_prefix_lens=torch.tensor([0, 1]),
            input_ids=torch.zeros(6, dtype=torch.long),
            global_num_token_non_padded_cpu=6,
            spec_info=SimpleNamespace(draft_token_num=3),
        )
        for key, value in batch_kwargs.items():
            setattr(forward_batch, key, value)
        return backend, forward_batch

    def test_prefill_without_track(self):
        backend, forward_batch = self._backend(ForwardMode.EXTEND)
        # No final state and no chunk states: both optional writebacks are skipped.
        backend.chunk_gdn.return_value = (
            torch.zeros(6, 2, 4),
            None,
            None,
        )
        with (
            patch.object(
                gdn_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(6, 24))
            ) as conv,
            patch.object(
                gdn_mod,
                "fused_gdn_gating",
                MagicMock(return_value=(torch.zeros(6, 2), torch.zeros(6, 2))),
            ),
        ):
            out = backend.forward_extend(
                _make_layer(),
                forward_batch,
                torch.zeros(6, 24),
                torch.zeros(6),
                torch.zeros(6),
            )

        self.assertEqual(out.shape, (6, 2, 4))
        self.assertEqual(conv.call_args.kwargs["run_mode"], 0)
        backend._track_mamba_state_extend.assert_not_called()

    def test_prefill_with_track_and_final_state(self):
        backend, forward_batch = self._backend(ForwardMode.EXTEND)
        backend.forward_metadata.has_mamba_track_mask = True
        # Advanced indexing with a [N, window] index yields [N, window, channels].
        backend.forward_metadata.track_conv_indices = torch.tensor(
            [[0, 1, 2, 3], [0, 1, 2, 3]]
        )
        backend.forward_metadata.conv_states_mask_indices = torch.tensor([0, 1])
        backend.chunk_gdn.return_value = (
            torch.zeros(6, 2, 4),
            torch.zeros(2, 2, 4, 4),
            torch.zeros(2, 2, 4, 4),
        )
        with (
            patch.object(
                gdn_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(6, 24))
            ),
            patch.object(
                gdn_mod,
                "fused_gdn_gating",
                MagicMock(return_value=(torch.zeros(6, 2), torch.zeros(6, 2))),
            ),
        ):
            backend.forward_extend(
                _make_layer(),
                forward_batch,
                torch.zeros(6, 24),
                torch.zeros(6),
                torch.zeros(6),
            )
        backend._track_mamba_state_extend.assert_called_once()

    def test_target_verify_without_padding(self):
        backend, forward_batch = self._backend(ForwardMode.TARGET_VERIFY)
        backend.fused_recurrent_gated_delta_rule_update = MagicMock(
            return_value=torch.zeros(6, 2, 4)
        )
        with (
            patch.object(
                gdn_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(6, 24))
            ),
            patch.object(
                gdn_mod,
                "fused_gdn_gating_without_sigmoid",
                MagicMock(return_value=(torch.zeros(4), torch.zeros(4))),
            ),
            patch.object(MambaPool, "SpeculativeState", (SimpleNamespace,)),
        ):
            out = backend.forward_extend(
                _make_layer(),
                forward_batch,
                torch.zeros(6, 24),
                torch.zeros(6),
                torch.zeros(6),
            )
        self.assertEqual(out.shape, (6, 2, 4))
        backend.fused_recurrent_gated_delta_rule_update.assert_called_once()

    def test_graph_falls_back_for_three_token_verify(self):
        backend, batch = self._backend(ForwardMode.TARGET_VERIFY)
        backend.graph_mode = True
        backend.is_draft_worker = False
        backend.enable_unified_memory = False
        backend._cube_graphs = {}
        backend.topk = 1
        backend.fused_recurrent_gated_delta_rule_update = MagicMock(
            return_value=torch.zeros(2, 3, 2, 4)
        )
        with (
            gdn_mod.envs.SGLANG_NPU_CUBE_GDN_VERIFY.override(True),
            patch.object(
                gdn_mod, "get_parallel", return_value=SimpleNamespace(pp_size=1)
            ),
            patch.object(
                gdn_mod,
                "get_spec",
                return_value=SimpleNamespace(
                    speculative_algorithm="EAGLE", speculative_num_steps=2
                ),
            ),
            patch.object(gdn_mod, "causal_conv1d", return_value=torch.zeros(6, 24)),
            patch.object(
                gdn_mod,
                "fused_gdn_gating_without_sigmoid",
                return_value=(torch.zeros(6, 2), torch.zeros(6, 2)),
            ),
            patch.object(MambaPool, "SpeculativeState", (SimpleNamespace,)),
        ):
            out = backend.forward_extend(
                _make_layer(), batch, torch.zeros(6, 24), torch.zeros(6), torch.zeros(6)
            )
        backend.fused_recurrent_gated_delta_rule_update.assert_called_once()
        self.assertIsNone(backend.cube_verify)
        self.assertEqual(out.shape, (6, 2, 4))

    def test_target_verify_trims_and_pads(self):
        backend, forward_batch = self._backend(
            ForwardMode.TARGET_VERIFY, global_num_token_non_padded_cpu=4
        )
        # Fewer output rows than the padded query length exercises the pad-to-len.
        backend.fused_recurrent_gated_delta_rule_update = MagicMock(
            return_value=torch.zeros(5, 2, 4)
        )
        with (
            patch.object(
                gdn_mod, "causal_conv1d", MagicMock(return_value=torch.zeros(4, 24))
            ),
            patch.object(
                gdn_mod,
                "fused_gdn_gating_without_sigmoid",
                MagicMock(return_value=(torch.zeros(4), torch.zeros(4))),
            ),
            patch.object(MambaPool, "SpeculativeState", (SimpleNamespace,)),
        ):
            out = backend.forward_extend(
                _make_layer(),
                forward_batch,
                torch.zeros(6, 24),
                torch.zeros(6),
                torch.zeros(6),
            )
        # num_token_padding is captured before the trim, so the pad restores it.
        self.assertEqual(out.shape, (6, 2, 4))


class TestChunkGdn(CustomTestCase):
    def test_chunk_gdn_returns_state_and_h(self):
        backend = _make_backend()
        backend.actual_seq_lengths = torch.tensor([3, 3], dtype=torch.int32)
        q = torch.zeros(6, 2, 4)
        k = torch.zeros(6, 2, 4)
        v = torch.zeros(6, 2, 2, 4)
        chunk_out = (torch.zeros(6, 2, 4), torch.zeros(2, 2, 4, 4))
        with (
            patch.object(gdn_mod, "l2norm_fwd", MagicMock(side_effect=lambda t: t)),
            patch.object(
                gdn_mod, "prepare_chunk_indices", MagicMock(return_value=[0, 1])
            ) as prep,
            patch.object(
                gdn_mod, "chunk_gated_delta_rule", MagicMock(return_value=chunk_out)
            ) as kernel,
        ):
            out, last_state, h = backend.chunk_gdn(
                q,
                k,
                v,
                torch.zeros(6, 2),
                torch.zeros(6, 2),
                torch.zeros(2, 2, 4, 4),
                torch.tensor([0, 3, 6], dtype=torch.int32),
            )
        self.assertIs(out, chunk_out[0])
        self.assertIs(last_state, chunk_out[1])
        self.assertEqual(h.shape, (2, 2, 4, 4))
        prep.assert_called_once()
        kernel.assert_called_once()


class TestFusedRecurrentGatedDeltaRuleUpdate(CustomTestCase):
    def _run(self, graph_mode, intermediate_state):
        backend = _make_backend()
        backend.graph_mode = graph_mode
        backend.num_accept_tokens = torch.tensor([3, 3], dtype=torch.int32)
        backend.actual_seq_lengths = torch.tensor([3, 3], dtype=torch.int32)
        backend.ssm_state_indices = torch.arange(6, dtype=torch.int32)
        backend.forward_metadata = _make_metadata(
            cache_indices_gdn=torch.arange(6, dtype=torch.int32)
        )
        out = torch.zeros(2, 3, 2, 4)
        with patch.object(
            gdn_mod, "recurrent_gated_delta_rule", MagicMock(return_value=out)
        ) as kernel:
            result = backend.fused_recurrent_gated_delta_rule_update(
                torch.zeros(2, 3, 24),
                2,
                2,
                4,
                4,
                torch.zeros(4, 2, 4, 4),
                beta=torch.zeros(2, 3, 2),
                g=torch.zeros(2, 3, 2),
                cache_indices=torch.tensor([0, 1], dtype=torch.int32),
                intermediate_state=intermediate_state,
            )
        return result, kernel

    def test_eager_with_intermediate_state(self):
        result, kernel = self._run(
            graph_mode=False, intermediate_state=torch.zeros(6, 2, 4, 4)
        )
        self.assertEqual(result.shape, (2, 3, 2, 4))
        kwargs = kernel.call_args.kwargs
        self.assertTrue(
            torch.equal(
                kwargs["num_accepted_tokens"],
                torch.tensor([3, 3], dtype=torch.int32),
            )
        )
        self.assertEqual(kwargs["ssm_state_indices"].shape, (2, 3))

    def test_graph_mode_without_intermediate_state(self):
        result, kernel = self._run(graph_mode=True, intermediate_state=None)
        self.assertEqual(result.shape, (2, 3, 2, 4))
        self.assertIsNone(kernel.call_args.kwargs["intermediate_state"])
        self.assertTrue(
            torch.equal(
                kernel.call_args.kwargs["num_accepted_tokens"],
                torch.tensor([1, 1], dtype=torch.int32),
            )
        )


class TestCubeVerify(CustomTestCase):
    def test_shape_gate(self):
        eligible = gdn_mod.supports_cube_verify
        for nk, nv in [(16, 16), (16, 32), (16, 48), (16, 64), (1, 2), (2, 6)]:
            self.assertTrue(eligible(8, nk, nv, 4, 128, 128, 1, torch.bfloat16))
        for args in [
            (8, 16, 32, 3, 128, 128, 1, torch.bfloat16),
            (8, 16, 32, 4, 128, 128, 2, torch.bfloat16),
            (8, 16, 32, 4, 128, 128, 1, torch.float32),
            (8, 16, 32, 4, 64, 128, 1, torch.bfloat16),
            (8, 16, 32, 4, 128, 64, 1, torch.bfloat16),
            (8, 1, 3, 4, 128, 128, 1, torch.bfloat16),
            (8, 3, 8, 4, 128, 128, 1, torch.bfloat16),
            (65, 16, 32, 4, 128, 128, 1, torch.bfloat16),
        ]:
            self.assertFalse(eligible(*args))

    def test_disabled_cube_skips_plan_creation(self):
        backend = _make_backend()
        backend._cube_graphs = {}
        x = torch.empty(8, 4, 1024, dtype=torch.bfloat16)
        with (
            gdn_mod.envs.SGLANG_NPU_CUBE_GDN_VERIFY.override(False),
            patch.object(gdn_mod, "CubeVerify") as plan,
        ):
            self.assertFalse(backend._use_cube_verify(_make_layer(), x))
            plan.assert_not_called()
        self.assertIsNone(backend.cube_verify)

    def test_replay_selects_captured_bucket_then_eager_clears_it(self):
        backend = _make_backend()
        marker = object()
        backend._cube_graphs = {(4, 4): marker, (8, 4): None}
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=4,
            spec_info=SimpleNamespace(draft_token_num=4),
        )
        backend.forward_metadata = _make_metadata()
        with (
            patch.object(AscendMambaAttnBackendBase, "init_forward_metadata_out_graph"),
            patch.object(AscendMambaAttnBackendBase, "init_forward_metadata"),
        ):
            backend.init_forward_metadata_out_graph(batch)
            self.assertIs(backend.cube_verify, marker)
            batch.batch_size = 8
            backend.init_forward_metadata_out_graph(batch)
            self.assertIsNone(backend.cube_verify)
            batch.batch_size = 4
            backend.init_forward_metadata_out_graph(batch)
            backend.init_forward_metadata(batch)
            self.assertIsNone(backend.cube_verify)

    @unittest.skipUnless(
        hasattr(torch, "npu")
        and torch.npu.is_available()
        and str(torch.npu.get_device_name()).startswith("Ascend910_93"),
        "requires Ascend 910 A3",
    )
    def test_padded_batch_with_shorter_checkpoint(self):
        # Compare the accepted and tracked states with independent fp32 recurrence.
        generator = torch.Generator().manual_seed(851)
        layers, batch, nk, nv = 3, 8, 2, 6
        state = (
            torch.randn(
                layers, 16, nv, 128, 128, dtype=torch.bfloat16, generator=generator
            )
            * 0.05
        )
        x = (
            torch.randn(
                layers,
                batch,
                4,
                (2 * nk + nv) * 128,
                dtype=torch.bfloat16,
                generator=generator,
            )
            * 0.05
        )
        beta = torch.randn(
            layers, batch, 4, nv, dtype=torch.bfloat16, generator=generator
        )
        g = -torch.rand(layers, batch, 4, nv, generator=generator)
        active = 5
        src = torch.tensor([3, 1, 5, 2, 4, 0, 0, 0], dtype=torch.int32)
        dst = torch.tensor([6, 9, 7, 8, 10], dtype=torch.int64)
        steps = torch.tensor([3, 2, 1, 0, -1])
        track = torch.tensor([1, 0, -1, 0, -1])
        device_state = state.npu()
        snapshots = device_state.new_empty(layers, batch, 4, nv, 128, 128)
        plan = gdn_mod.CubeVerify(device_state, snapshots, batch, nk)
        out = torch.stack(
            [
                plan.verify(
                    i, x[i].npu(), device_state[i], src.npu(), beta[i].npu(), g[i].npu()
                )
                for i in range(layers)
            ]
        )
        working = src[:active].long().npu()
        plan.publish(device_state, working, dst.npu(), track.npu())
        plan.publish(device_state, working, working, steps.npu())
        q, k, v = x.float().split([128 * nk, 128 * nk, 128 * nv], -1)

        def norm(a):
            a = a.unflatten(-1, (nk, 128))
            return (a * torch.rsqrt(a.square().sum(-1, True) + 1e-6)).repeat_interleave(
                nv // nk, dim=3
            )

        q, k = norm(q), norm(k)
        v = v.unflatten(-1, (nv, 128))
        ref = state.float()
        z = ref[:, src]
        expected = []
        for t in range(4):
            z = z * g[:, :, t].exp()[..., None, None]
            key = k[:, :, t]
            u = (v[:, :, t] - (z @ key.unsqueeze(-1)).squeeze(-1)) * beta[
                :, :, t
            ].float().sigmoid()[..., None]
            z = z + u[..., None] * key[..., None, :]
            expected.append((z @ q[:, :, t].unsqueeze(-1)).squeeze(-1) * (128**-0.5))
            for indices, accepted in [(src[:active], steps), (dst, track)]:
                mask = accepted == t
                ref[:, indices[mask]] = z[:, :active][:, mask]
        result = device_state.cpu()
        for actual, expected_tensor in [
            (out.cpu(), torch.stack(expected, 2)),
            (result[:, src[:active]], ref[:, src[:active]]),
            (result[:, dst], ref[:, dst]),
        ]:
            self.assertLess(
                float(
                    (actual.float() - expected_tensor).norm() / expected_tensor.norm()
                ),
                0.01,
            )
        untouched = torch.ones(state.shape[1], dtype=torch.bool)
        untouched[src[:active][steps >= 0]] = False
        untouched[dst[track >= 0]] = False
        self.assertTrue(torch.equal(result[:, untouched], state[:, untouched]))


if __name__ == "__main__":
    unittest.main()
