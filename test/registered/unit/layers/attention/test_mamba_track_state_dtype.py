import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    MambaAttnBackendBase,
)
from sglang.srt.layers.attention.linear import kda_backend
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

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


if __name__ == "__main__":
    unittest.main()
