import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.layers.attention import hybrid_linear_attn_backend
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    MambaAttnBackendBase,
)
from sglang.srt.layers.attention.linear import gdn_backend, kda_backend
from sglang.srt.layers.attention.linear.gdn_backend import (
    GDNAttnBackend,
    GDNKernelDispatcher,
)
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.layers.attention.mamba import mamba
from sglang.srt.layers.attention.mamba.mamba import MambaMixer2
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

# Above the fp16 midpoint 1 + 2^-11 (single-rounds up to 1 + 2^-10) but below
# the bf16 midpoint 1 + 2^-8 (rounds to 1.0, which then stays 1.0 in fp16):
# any fp32 -> bf16 -> fp16 double rounding loses the increment. The 2^-23 tail
# is the last fp32 mantissa bit at 1.x, so the probe is fp32-exact (a 2^-24
# tail would round back to the midpoint itself).
DOUBLE_ROUND_PROBE = 1.0 + 2.0**-11 + 2.0**-23


class TestTrackMambaStateDtype(CustomTestCase):
    """The fp32 track snapshot is cast to the pool dtype exactly once.

    ``_track_mamba_state_extend`` reads the in-kernel fp32 snapshot
    (``h_track_buf``) and casts it to ``ssm_states.dtype`` in a single ``.to``.
    This must hold for every ``--mamba-ssm-dtype``: fp32 keeps full precision,
    bf16 matches the (already correct) legacy path, and fp16 must not inherit
    the old double rounding through the bf16 per-chunk states ``h``.
    """

    @staticmethod
    def _run_track_copy(pool_dtype, h_track_buf, dst_slots, batch_rows):
        metadata = ForwardMetadata(
            has_mamba_track_mask=True,
            # Only numel() gates the copy on this path; the h-row values
            # themselves are unused when h_track_buf is given.
            track_ssm_h_src=torch.zeros(len(dst_slots), dtype=torch.long),
            track_ssm_h_dst=torch.tensor(dst_slots),
            track_ssm_h_batch_src=torch.tensor(batch_rows),
            track_ssm_final_src=torch.empty(0, dtype=torch.long),
            track_ssm_final_dst=torch.empty(0, dtype=torch.long),
            # Required by the dataclass; unused on this path.
            query_start_loc=torch.zeros(1, dtype=torch.int32),
            mamba_cache_indices=torch.zeros(1, dtype=torch.long),
        )
        ssm_states = torch.zeros(8, *h_track_buf.shape[1:], dtype=pool_dtype)
        # The method touches no `self` state; call it unbound so this stays a
        # pure bookkeeping test.
        MambaAttnBackendBase._track_mamba_state_extend(
            None, None, None, ssm_states, metadata, h_track_buf=h_track_buf
        )
        return ssm_states

    def test_snapshot_cast_once_to_pool_dtype(self):
        torch.manual_seed(0)
        h_track_buf = torch.randn(3, 2, 4, 4, dtype=torch.float32)
        h_track_buf[0, 0, 0, 0] = DOUBLE_ROUND_PROBE
        for pool_dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(pool_dtype=pool_dtype):
                ssm_states = self._run_track_copy(
                    pool_dtype, h_track_buf, dst_slots=[5, 2], batch_rows=[0, 2]
                )
                # Single rounding of the fp32 snapshot, in batch-row order.
                self.assertTrue(
                    torch.equal(ssm_states[5], h_track_buf[0].to(pool_dtype))
                )
                self.assertTrue(
                    torch.equal(ssm_states[2], h_track_buf[2].to(pool_dtype))
                )
                untouched = torch.ones(8, dtype=torch.bool)
                untouched[[5, 2]] = False
                self.assertTrue(torch.all(ssm_states[untouched] == 0))

    def test_fp16_pool_is_not_double_rounded_through_bf16(self):
        h_track_buf = torch.full((1, 1, 1, 1), DOUBLE_ROUND_PROBE)
        ssm_states = self._run_track_copy(
            torch.float16, h_track_buf, dst_slots=[3], batch_rows=[0]
        )
        # fp32 -> fp16 rounds the probe UP to 1 + 2^-10; the legacy path
        # (fp32 -> bf16 h -> fp16) collapsed it to exactly 1.0.
        self.assertEqual(ssm_states[3, 0, 0, 0].item(), 1.0 + 2.0**-10)

    def test_no_unaligned_rows_leaves_pool_untouched(self):
        # Aligned-only tracking: the h branch is gated off entirely.
        h_track_buf = torch.randn(2, 1, 1, 1, dtype=torch.float32)
        ssm_states = self._run_track_copy(
            torch.float16, h_track_buf, dst_slots=[], batch_rows=[]
        )
        self.assertTrue(torch.all(ssm_states == 0))


class _BoundOperandDtypeRecorder(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.operand_dtypes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.overloadpacket in (torch.ops.aten.minimum, torch.ops.aten.clamp):
            self.operand_dtypes.append(
                {a.dtype for a in args if isinstance(a, torch.Tensor)}
            )
        return func(*args, **(kwargs or {}))


class TestTrackConvIndices(CustomTestCase):
    def test_bounds_without_mixing_index_dtypes(self):
        """The aligned lengths are int64 and query_start_loc is int32. A mixed
        integer minimum can fall back to CPU on accelerators that require
        matching input dtypes, so the positions are bounded to [0, num_tokens)
        by an op that takes one tensor dtype.
        """
        backend = SimpleNamespace(conv_states_shape=(8, 16, 3), device="cpu")
        forward_batch = SimpleNamespace(
            mamba_track_aligned_lens=lambda: torch.tensor(
                [0, 64, 128, 90], dtype=torch.int64
            ),
            mamba_track_mask=torch.tensor([True, False, True, True]),
        )
        query_start_loc = torch.tensor([0, 70, 90, 220, 300], dtype=torch.int32)
        recorder = _BoundOperandDtypeRecorder()
        with recorder:
            indices = MambaAttnBackendBase._init_track_conv_indices(
                backend, query_start_loc, 300, forward_batch
            )
        self.assertTrue(recorder.operand_dtypes)
        self.assertTrue(all(len(d) == 1 for d in recorder.operand_dtypes))
        # Below 0 and past the last token clamp to the ends.
        self.assertEqual(
            indices.tolist(), [[0, 0, 0], [215, 216, 217], [299, 299, 299]]
        )


class TestTrackConvStateDtype(CustomTestCase):
    """Prefill tracking writes activations into a conv pool whose dtype
    (SGLANG_MAMBA_CONV_DTYPE) can differ from the model dtype; the tracked rows
    must receive the activations cast to the pool dtype."""

    CONV_DTYPE = torch.bfloat16

    def test_gdn_prefill_tracks_cast_activations(self):
        layer = SimpleNamespace(
            layer_id=0,
            q_dim=2,
            k_dim=2,
            v_dim=2,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=1,
            head_q_dim=2,
            head_k_dim=2,
            head_v_dim=2,
            A_log=torch.zeros(1),
            dt_bias=torch.zeros(1),
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_prefix_lens=torch.tensor([0, 64]),
        )
        torch.manual_seed(0)
        qkv = torch.randn(4, 6, dtype=torch.float16)
        empty = torch.empty(0, dtype=torch.long)
        backend = object.__new__(GDNAttnBackend)
        backend.forward_metadata = ForwardMetadata(
            query_start_loc=torch.tensor([0, 2, 4]),
            mamba_cache_indices=torch.tensor([6, 2]),
            has_mamba_track_mask=True,
            conv_states_mask_indices=torch.tensor([4, 5]),
            track_conv_indices=torch.tensor([[0, 1], [2, 3]]),
            track_ssm_h_src=empty,
            track_ssm_h_dst=empty,
            track_ssm_h_batch_src=empty,
            track_ssm_final_src=empty,
            track_ssm_final_dst=empty,
        )
        backend.mis_metadata = None
        backend.requires_contiguous_prefill_state = False
        conv_states = torch.zeros(8, 6, 2, dtype=self.CONV_DTYPE)
        cache = SimpleNamespace(conv=[conv_states], temporal=torch.zeros(8, 1, 2, 2))
        backend.state_layer_cache = lambda _: cache
        backend._convolve_prefill = Mock(side_effect=lambda _l, _b, x, _s, _i: x)
        backend._prefill_gates = Mock(return_value=(None, None))
        backend.kernel_dispatcher = object.__new__(GDNKernelDispatcher)
        backend.kernel_dispatcher.extend_kernel = SimpleNamespace(
            supports_track_state_snapshot=False,
            defers_prefill_gates=False,
            extend=lambda q, k, v, g, beta, **kwargs: (v, None, None),
        )
        with (
            patch.object(gdn_backend, "is_cuda", return_value=False),
            patch.object(gdn_backend, "is_hip", return_value=False),
            patch.object(gdn_backend, "is_xpu", return_value=False),
            patch.object(gdn_backend, "is_npu", return_value=False),
        ):
            backend.forward_extend(layer, batch, qkv, None, None)
        expected = qkv.view(2, 2, 6).transpose(1, 2).to(self.CONV_DTYPE)
        self.assertTrue(torch.equal(conv_states[[4, 5]], expected))
        untouched = torch.ones(8, dtype=torch.bool)
        untouched[[4, 5]] = False
        self.assertTrue(torch.all(conv_states[untouched] == 0))

    def test_mamba2_prefill_tracks_cast_activations(self):
        # intermediate 4 = 2 heads x head_dim 2; conv_dim = 4 + 2 x (1 group x state 2).
        mixer = SimpleNamespace(
            tp_size=1,
            intermediate_size=4,
            conv_dim=8,
            num_heads=2,
            head_dim=2,
            n_groups=1,
            groups_ssm_state_size=2,
            activation="silu",
            conv1d=SimpleNamespace(weight=torch.zeros(8, 1, 4), bias=None),
            A=torch.zeros(2),
            D=torch.zeros(2),
            dt_bias=torch.zeros(2),
            # in_proj output is [gate 4 | B_C 8 | dt 2]; pass it through.
            in_proj=lambda hidden_states: (hidden_states, None),
            norm=lambda hidden_states, gate: hidden_states,
            out_proj=lambda hidden_states: (hidden_states, None),
        )
        torch.manual_seed(0)
        hidden_states = torch.randn(4, 14, dtype=torch.float16)
        conv_state = torch.zeros(8, 8, 3, dtype=self.CONV_DTYPE)
        metadata = SimpleNamespace(
            mamba_cache_indices=torch.tensor([6]),
            query_start_loc=torch.tensor([0, 4]),
            num_prefills=1,
            num_decodes=0,
            num_prefill_tokens=4,
            is_target_verify=False,
            draft_token_num=None,
            mixed_metadata=SimpleNamespace(
                has_initial_states=None,
                prep_initial_states=False,
                extend_seq_lens_cpu=[4],
                chunk_size=4,
                seq_idx=None,
                chunk_indices=None,
                chunk_offsets=None,
            ),
            has_mamba_track_mask=True,
            track_conv_indices=torch.tensor([[0, 1, 2], [1, 2, 3]]),
            conv_states_mask_indices=torch.tensor([5, 2]),
            track_ssm_seq_idx=None,
            track_ssm_end_locs=None,
        )
        with (
            patch.object(
                mamba, "causal_conv1d_fn", side_effect=lambda x, *a, **k: x, create=True
            ),
            patch.object(
                mamba, "mamba_chunk_scan_combined", return_value=(None, None, None)
            ),
        ):
            MambaMixer2.forward(
                mixer,
                hidden_states=hidden_states,
                layer_cache=SimpleNamespace(
                    conv=[conv_state], temporal=torch.zeros(8, 2, 2, 2)
                ),
                metadata=metadata,
            )
        x = hidden_states[:, 4:12]
        expected = x[metadata.track_conv_indices].transpose(1, 2).to(self.CONV_DTYPE)
        self.assertTrue(torch.equal(conv_state[[5, 2]], expected))
        untouched = torch.ones(8, dtype=torch.bool)
        untouched[[5, 2]] = False
        self.assertTrue(torch.all(conv_state[untouched] == 0))


class TestTritonGDNTrackSnapshot(CustomTestCase):
    def test_snapshot_policy(self):
        kernel = TritonGDNKernel()
        kernel.supports_track_state_snapshot = True
        for requested, invariant, activation_dtype, expected in (
            (False, False, torch.bfloat16, False),
            (True, False, torch.bfloat16, True),
            (True, False, torch.float32, False),
            (False, True, torch.float32, True),
        ):
            with (
                self.subTest(
                    requested=requested, invariant=invariant, dtype=activation_dtype
                ),
                get_context().override_server_args(enable_gdn_fp32_snapshots=requested),
                patch.object(
                    gdn_backend,
                    "is_batch_invariant_mode_enabled",
                    return_value=invariant,
                ),
            ):
                self.assertIs(
                    gdn_backend.use_track_state_snapshot(
                        kernel, torch.float32, activation_dtype
                    ),
                    expected,
                )


class TestKdaCutedslVerifyStateDtypeGate(CustomTestCase):
    """Which SSM-state pools may take the fused CuTe DSpARK verify.

    The kernel cp.async's the state in 16-byte vectors: 4 fp32 or 8 bf16
    elements, so a bf16 slot must start on an 8-element boundary while 4 is
    enough for fp32. fp16 is rejected, and the per-step snapshot buffer must
    share the state dtype because the kernel stores snapshots in it.
    """

    H = 2
    K = 128
    DRAFT = 5

    def _layer(self):
        dim = self.H * self.K
        return SimpleNamespace(
            bias=None,
            lower_bound=-5.0,
            head_q_dim=self.K,
            head_k_dim=self.K,
            head_v_dim=self.K,
            num_q_heads=self.H,
            num_k_heads=self.H,
            num_v_heads=self.H,
            q_dim=dim,
            k_dim=dim,
            v_dim=dim,
            conv_weights=torch.zeros(3 * dim, 4, dtype=torch.float32),
        )

    def _states(self, dtype, offset=0, slots=3):
        shape = (slots, self.H, self.K, self.K)
        numel = slots * self.H * self.K * self.K
        return torch.zeros(numel + offset, dtype=dtype)[offset:].view(shape)

    def _can_run(self, ssm_states, snapshot_dtype=None):
        layer = self._layer()
        tokens = 2 * self.DRAFT
        dim = 3 * layer.q_dim
        backend = SimpleNamespace(
            kernel_dispatcher=SimpleNamespace(
                verify_backend=SimpleNamespace(is_nv_cutedsl=lambda: True)
            ),
            state_pool=None,
        )
        snapshot_dtype = snapshot_dtype or ssm_states.dtype
        with (
            patch.object(kda_backend, "is_cuda", return_value=True),
            patch.object(
                kda_backend.importlib.util, "find_spec", return_value=object()
            ),
            patch.object(
                kda_backend,
                "current_arch",
                return_value=SimpleNamespace(cuda=SimpleNamespace(major=10)),
            ),
        ):
            return KDAAttnBackend._can_run_dspark_cutedsl_mtp(
                backend,
                layer=layer,
                mixed_qkv=torch.zeros(tokens, dim, dtype=torch.bfloat16),
                a=torch.zeros(tokens, self.H * self.K, dtype=torch.bfloat16),
                b=torch.zeros(tokens, self.H, dtype=torch.bfloat16),
                draft_token_num=self.DRAFT,
                ragged_layout=None,
                conv_states=torch.zeros(3, 3, dim, dtype=torch.bfloat16),
                ssm_states=ssm_states,
                intermediate_state_cache=torch.zeros(
                    2, self.DRAFT, self.H, self.K, self.K, dtype=snapshot_dtype
                ),
                intermediate_conv_window_cache=torch.zeros(
                    2, self.DRAFT, 3, dim, dtype=torch.bfloat16
                ),
                retrieve_parent_token=None,
                replayssm_rawv=None,
            )

    def test_state_dtype_gate(self):
        self.assertTrue(self._can_run(self._states(torch.float32)))
        self.assertTrue(self._can_run(self._states(torch.bfloat16)))
        self.assertFalse(self._can_run(self._states(torch.float16)))

    def test_slot_alignment_follows_state_dtype(self):
        # 4 elements = 16 bytes of fp32, but only 8 bytes of bf16.
        self.assertTrue(self._can_run(self._states(torch.float32, offset=4)))
        self.assertFalse(self._can_run(self._states(torch.bfloat16, offset=4)))
        self.assertTrue(self._can_run(self._states(torch.bfloat16, offset=8)))

    def test_snapshot_dtype_must_match_state(self):
        self.assertFalse(
            self._can_run(self._states(torch.bfloat16), snapshot_dtype=torch.float32)
        )
        self.assertFalse(
            self._can_run(self._states(torch.float32), snapshot_dtype=torch.bfloat16)
        )


class TestFullPrefillGraphConvTrack(CustomTestCase):
    def test_each_replay_tracks_conv_into_its_own_slots(self):
        # Full prefill graphs reuse one metadata object across replays.
        backend = SimpleNamespace(
            device="cpu",
            full_cg_prefill_metadata=None,
            supports_full_prefill_cuda_graph=True,
            conv_states_shape=(1, 2),
            req_to_token_pool=SimpleNamespace(get_mamba_indices=lambda i: i),
            _translate_mamba_indices=lambda i: i,
        )
        backend._fill_full_cg_track_metadata = lambda m, b: (
            MambaAttnBackendBase._fill_full_cg_track_metadata(backend, m, b)
        )
        inputs = torch.arange(64.0).view(-1, 1)

        def replay(track_slot):
            batch = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                batch_size=1,
                extend_seq_lens=torch.tensor([64]),
                extend_prefix_lens=torch.tensor([0]),
                req_pool_indices=torch.tensor([1]),
                mamba_track_mask=torch.tensor([True]),
                mamba_track_indices=torch.tensor([track_slot]),
                mamba_track_seqlens=torch.tensor([64]),
            )
            with patch.object(
                hybrid_linear_attn_backend, "mamba_cache_chunk_size", return_value=64
            ):
                MambaAttnBackendBase._init_full_cg_prefill_metadata(backend, batch)
            conv_states = torch.zeros(4, 2, 1)
            MambaAttnBackendBase.track_conv_states_extend(
                backend, batch, inputs, conv_states
            )
            return conv_states

        replay(track_slot=1)
        conv_states = replay(track_slot=2)
        self.assertTrue(torch.equal(conv_states[2], inputs[62:64]))
        self.assertFalse(conv_states[1].any())


if __name__ == "__main__":
    unittest.main()
