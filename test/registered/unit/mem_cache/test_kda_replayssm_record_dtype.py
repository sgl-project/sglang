"""KDA ReplaySSM records follow the SSM state dtype, independent of the conv dtype.

Under ``--enable-linear-replayssm-spec`` a KDA verify stores per-step raw k/v
(``replayssm_rawk`` / ``replayssm_rawv``) and the commit folds them back into
the recurrent checkpoint. Those records, and the KDA d/k rings allocated beside
them, use the SSM dtype (``--mamba-ssm-dtype``, FP32 by default); the short-conv
state keeps ``SGLANG_MAMBA_CONV_DTYPE`` (BF16 by default). GDN keeps its
activation-dtype compact records. Both allocation paths (MambaPool and the
declarative unified-memory layout) and the memory accounting must agree.
"""

import os
import unittest
from unittest.mock import patch

import torch

from sglang.srt.configs.mamba_utils import (
    KimiLinearCacheParams,
    KimiLinearStateShape,
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
    mamba2_state_dtype,
)
from sglang.srt.mem_cache.kv.decl import StateGeometry, StateReplay, with_state_replay
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

DRAFT_TOKENS = 8
RING_LEN = 16
RECORDS = ("replayssm_rawv", "replayssm_rawk", "replayssm_d", "replayssm_k")
RING_PARTS = RECORDS + ("replayssm_g", "replayssm_beta")


def _kda_params(*, conv=torch.bfloat16, ssm=torch.float32, layers=2):
    shape = KimiLinearStateShape.create(
        tp_world_size=1, num_heads=2, head_dim=16, num_k_heads=2, head_k_dim=16
    )
    return KimiLinearCacheParams(
        shape=shape,
        dtype=Mamba2StateDType(conv=conv, temporal=ssm),
        layers=list(range(layers)),
    )


def _gdn_params(*, conv=torch.bfloat16, ssm=torch.float32):
    shape = Mamba2StateShape.create(
        tp_world_size=1,
        intermediate_size=64,
        n_groups=2,
        num_heads=4,
        head_dim=16,
        state_size=16,
        conv_kernel=4,
    )
    return Mamba2CacheParams(
        shape=shape, dtype=Mamba2StateDType(conv=conv, temporal=ssm), layers=[0, 1]
    )


def _pool(params, *, replay_spec=True, size=4):
    return MambaPool(
        size=size,
        spec_state_size=3,
        cache_params=params,
        mamba_layer_ids=list(range(len(params.layers))),
        device="cpu",
        speculative_num_draft_tokens=DRAFT_TOKENS,
        speculative_eagle_topk=None,
        linear_replayssm_cache_len=RING_LEN,
        enable_linear_replayssm_spec=replay_spec,
    )


class TestKdaReplayRecordDtype(CustomTestCase):
    def test_records_follow_ssm_dtype_not_conv_dtype(self):
        cases = [
            # (conv, ssm): the default is BF16 conv + FP32 SSM.
            (torch.bfloat16, torch.float32),
            (torch.float32, torch.float32),
            (torch.bfloat16, torch.bfloat16),
            (torch.float32, torch.bfloat16),
        ]
        for conv, ssm in cases:
            with self.subTest(conv=conv, ssm=ssm):
                state = _pool(
                    _kda_params(conv=conv, ssm=ssm)
                ).get_speculative_mamba2_params_all_layers()
                self.assertEqual(state.conv[0].dtype, conv)
                self.assertEqual(state.temporal.dtype, ssm)
                self.assertEqual(state.intermediate_conv_window[0].dtype, conv)
                # ReplaySSM replaces the per-step FP32 snapshots.
                self.assertIsNone(state.intermediate_ssm)
                for name in RECORDS:
                    self.assertEqual(getattr(state, name).dtype, ssm, name)
                self.assertEqual(state.replayssm_g.dtype, torch.float32)
                self.assertEqual(state.replayssm_beta.dtype, torch.float32)

    def test_default_k31_dtypes_are_fp32_records_bf16_conv(self):
        with patch.dict(os.environ, clear=False):
            os.environ.pop("SGLANG_MAMBA_SSM_DTYPE", None)
            os.environ.pop("SGLANG_MAMBA_CONV_DTYPE", None)
            dtype = mamba2_state_dtype()
        self.assertEqual(
            dtype, Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32)
        )
        state = _pool(
            _kda_params(conv=dtype.conv, ssm=dtype.temporal)
        ).get_speculative_mamba2_params_all_layers()
        self.assertEqual(state.replayssm_rawk.dtype, torch.float32)
        self.assertEqual(state.replayssm_rawv.dtype, torch.float32)
        self.assertEqual(state.conv[0].dtype, torch.bfloat16)

    def test_without_replay_spec_snapshots_stay_fp32(self):
        state = _pool(
            _kda_params(), replay_spec=False
        ).get_speculative_mamba2_params_all_layers()
        self.assertIsNone(state.replayssm_rawv)
        self.assertIsNone(state.replayssm_d)
        self.assertEqual(state.intermediate_ssm.dtype, torch.float32)
        layers, rows, steps = state.intermediate_ssm.shape[:3]
        self.assertEqual((layers, rows, steps), (2, 4, DRAFT_TOKENS))

    def test_accounting_matches_allocation(self):
        for ssm in (torch.float32, torch.bfloat16):
            with self.subTest(ssm=ssm):
                params = _kda_params(ssm=ssm)
                pool = _pool(params, size=5)
                state = pool.get_speculative_mamba2_params_all_layers()
                allocated = sum(
                    getattr(state, name).numel() * getattr(state, name).element_size()
                    for name in RING_PARTS
                )
                # KDA rings sit on every mamba slot: size + 1 (padding slot).
                slots = state.replayssm_rawv.shape[1]
                self.assertEqual(slots, 5 + 1)
                self.assertEqual(
                    allocated,
                    params.replayssm_ring_bytes_per_req(record_len=RING_LEN) * slots,
                )

    def test_gdn_records_keep_activation_dtype(self):
        state = _pool(_gdn_params()).get_speculative_mamba2_params_all_layers()
        self.assertEqual(state.replayssm_d.dtype, torch.bfloat16)
        self.assertEqual(state.replayssm_k.dtype, torch.bfloat16)
        # GDN's rawv/rawk are the low parts of its BF16 compact records.
        self.assertEqual(state.replayssm_rawv.dtype, torch.bfloat16)
        self.assertEqual(state.replayssm_rawk.dtype, torch.bfloat16)
        self.assertEqual(state.temporal.dtype, torch.float32)


class TestDeclaredReplayRecordDtype(CustomTestCase):
    @staticmethod
    def _parts(*, is_kda, speculative=True, decode=False):
        geometry = StateGeometry(
            conv_state_shapes=((3, 32),),
            conv_dtype=torch.bfloat16,
            temporal_state_shape=(2, 16, 16),
            temporal_dtype=torch.float32,
        )
        geometry = with_state_replay(
            geometry,
            StateReplay(
                decode=decode,
                speculative=speculative,
                is_kda=is_kda,
                cache_len=RING_LEN,
                key_heads=2,
            ),
            layer_ids=(0, 1),
            speculative_num_draft_tokens=DRAFT_TOKENS,
        )
        return {
            part.name: part.dtype
            for part in (*geometry.extra_parts, *geometry.request_parts)
        }

    def test_kda_spec_records_follow_temporal_dtype(self):
        parts = self._parts(is_kda=True)
        for name in RECORDS:
            self.assertEqual(parts[name], torch.float32, name)
        self.assertEqual(parts["replayssm_g"], torch.float32)
        self.assertEqual(parts["replayssm_beta"], torch.float32)

    def test_gdn_spec_records_follow_conv_dtype(self):
        parts = self._parts(is_kda=False)
        for name in RECORDS:
            self.assertEqual(parts[name], torch.bfloat16, name)

    def test_decode_ring_follows_temporal_dtype(self):
        for is_kda in (False, True):
            with self.subTest(is_kda=is_kda):
                parts = self._parts(is_kda=is_kda, speculative=False, decode=True)
                self.assertEqual(parts["replayssm_d"], torch.float32)
                self.assertEqual(parts["replayssm_k"], torch.float32)


if __name__ == "__main__":
    unittest.main()
