"""KDA ReplaySSM raw k/v records follow the SSM state dtype, not the conv dtype.

Under ``--enable-linear-replayssm-spec`` the KDA verify records each step's raw
k/v and the commit refolds the recurrent checkpoint from them. Records allocated
in the conv dtype (BF16 by default) made the commit refold the FP32 state from
BF16-rounded k/v. ``SGLANG_OPT_KDA_REPLAYSSM_CONV_DTYPE_RECORDS`` opts back into
conv-dtype records. The d/k rings and GDN's records keep the activation dtype.
MambaPool, the declared unified-memory layout and the ring accounting must agree.
"""

import unittest

import torch

from sglang.srt.configs.mamba_utils import (
    KimiLinearCacheParams,
    KimiLinearStateShape,
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.environ import envs
from sglang.srt.mem_cache.kv.decl import StateGeometry, StateReplay, with_state_replay
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

DRAFT_TOKENS = 8
RING_LEN = 16
RAW = ("replayssm_rawv", "replayssm_rawk")
DK = ("replayssm_d", "replayssm_k")
RING_PARTS = RAW + DK + ("replayssm_g", "replayssm_beta")
# (conv, ssm); the first is the default.
DTYPE_CASES = [
    (torch.bfloat16, torch.float32),
    (torch.float32, torch.float32),
    (torch.bfloat16, torch.bfloat16),
    (torch.float32, torch.bfloat16),
]


def _kda_params(*, conv, ssm):
    shape = KimiLinearStateShape.create(
        tp_world_size=1, num_heads=2, head_dim=16, num_k_heads=2, head_k_dim=16
    )
    return KimiLinearCacheParams(
        shape=shape, dtype=Mamba2StateDType(conv=conv, temporal=ssm), layers=[0, 1]
    )


def _gdn_params(*, conv, ssm):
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


def _pool_state(params, *, size=4):
    pool = MambaPool(
        size=size,
        spec_state_size=3,
        cache_params=params,
        mamba_layer_ids=list(range(len(params.layers))),
        device="cpu",
        speculative_num_draft_tokens=DRAFT_TOKENS,
        speculative_eagle_topk=None,
        linear_replayssm_cache_len=RING_LEN,
        enable_linear_replayssm_spec=True,
    )
    return pool.get_speculative_mamba2_params_all_layers()


def _declared_dtypes(*, conv, ssm, is_kda):
    geometry = StateGeometry(
        conv_state_shapes=((3, 32),),
        conv_dtype=conv,
        temporal_state_shape=(2, 16, 16),
        temporal_dtype=ssm,
    )
    geometry = with_state_replay(
        geometry,
        StateReplay(
            decode=False,
            speculative=True,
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


class TestKdaReplayRecordDtype(CustomTestCase):
    def test_pool_and_declared_layout_place_kda_records(self):
        for conv_records in (False, True):
            for conv, ssm in DTYPE_CASES:
                with (
                    self.subTest(conv_records=conv_records, conv=conv, ssm=ssm),
                    envs.SGLANG_OPT_KDA_REPLAYSSM_CONV_DTYPE_RECORDS.override(
                        conv_records
                    ),
                ):
                    raw = conv if conv_records else ssm
                    state = _pool_state(_kda_params(conv=conv, ssm=ssm))
                    declared = _declared_dtypes(conv=conv, ssm=ssm, is_kda=True)
                    self.assertEqual(state.conv[0].dtype, conv)
                    self.assertEqual(state.temporal.dtype, ssm)
                    for name in RAW:
                        self.assertEqual(getattr(state, name).dtype, raw, name)
                        self.assertEqual(declared[name], raw, name)
                    for name in DK:
                        self.assertEqual(getattr(state, name).dtype, conv, name)
                        self.assertEqual(declared[name], conv, name)

    def test_gdn_records_keep_activation_dtype(self):
        conv, ssm = torch.bfloat16, torch.float32
        state = _pool_state(_gdn_params(conv=conv, ssm=ssm))
        declared = _declared_dtypes(conv=conv, ssm=ssm, is_kda=False)
        for name in RAW + DK:
            self.assertEqual(getattr(state, name).dtype, conv, name)
            self.assertEqual(declared[name], conv, name)

    def test_accounting_matches_allocation(self):
        for conv_records in (False, True):
            for conv, ssm in DTYPE_CASES:
                with (
                    self.subTest(conv_records=conv_records, conv=conv, ssm=ssm),
                    envs.SGLANG_OPT_KDA_REPLAYSSM_CONV_DTYPE_RECORDS.override(
                        conv_records
                    ),
                ):
                    params = _kda_params(conv=conv, ssm=ssm)
                    state = _pool_state(params, size=5)
                    allocated = sum(
                        getattr(state, name).numel()
                        * getattr(state, name).element_size()
                        for name in RING_PARTS
                    )
                    # KDA rings sit on every mamba slot plus the padding slot.
                    slots = state.replayssm_rawv.shape[1]
                    self.assertEqual(slots, 5 + 1)
                    per_req = params.replayssm_ring_bytes_per_req(record_len=RING_LEN)
                    self.assertEqual(allocated, per_req * slots)


if __name__ == "__main__":
    unittest.main()
