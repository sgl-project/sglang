"""ReplaySSM ring per-slot byte accounting (BaseLinearStateParams.replayssm_ring_bytes_per_req).

The memory solver charges this on top of mamba_cache_per_req so num_slots is not
over-provisioned (the ring is allocated per slot but is NOT part of the state
cache cost). Pins the arithmetic against hand-computed byte counts for the
fold window (raw v / pre-norm k / g / beta) across both gate layouts: GDN
per-head scalar g vs KDA per-K vector g (KDA also keeps the chunked d/k rings
under spec, see MambaPool). If the MambaPool allocation changes shape, update
both the allocation and this expectation together.
"""

import pytest
import torch

from sglang.srt.configs.mamba_utils import (
    KimiLinearCacheParams,
    KimiLinearStateShape,
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.mem_cache.kv_cache_configurator import (  # noqa: F401
    _pp_local_per_request_bytes,
    replayssm_ring_memory_charge,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

# temporal = (hv=4, v_dim=8, k_dim=8), num_k_heads_per_tp = 4, record_len = 8,
# 2 layers. GDN records follow the conv dtype (bf16, 2B); KDA records follow
# the SSM dtype (fp32 here, 4B). Gate/beta stay fp32 (4B). Ring tensors (per
# slot, per layer):
# GDN stores compact d/k plus scalar g. KDA stores raw v/k, vector g, beta,
# and its existing d/k rings.
DTYPE = Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32)
RL = 8
LAYERS = [0, 1]


def _kda_params(dtype=DTYPE):
    shape = KimiLinearStateShape.create(
        tp_world_size=1, num_heads=4, head_dim=8, num_k_heads=4, head_k_dim=8
    )
    return KimiLinearCacheParams(shape=shape, dtype=dtype, layers=LAYERS)


def _gdn_params(temporal_dtype=torch.float32):
    # Only shape.temporal and shape.num_k_heads_per_tp are read here; the rest
    # are dummy (the accounting does not depend on them).
    shape = Mamba2StateShape(
        conv=[(4, 3)],
        temporal=(4, 8, 8),
        intermediate_size=0,
        conv_dim=0,
        ssm_state_size=0,
        num_heads=0,
        head_dim=0,
        state_size=0,
        conv_kernel=0,
        num_k_heads_per_tp=4,
    )
    dtype = Mamba2StateDType(conv=torch.bfloat16, temporal=temporal_dtype)
    return Mamba2CacheParams(shape=shape, dtype=dtype, layers=LAYERS)


class TestReplaySSMRingAccounting(CustomTestCase):
    def test_gdn_fold(self):
        # d 512 + normalized k 512 + scalar g 128 + d/k low parts 1024 = 2176
        self.assertEqual(
            _gdn_params().replayssm_ring_bytes_per_req(record_len=RL),
            2176 * len(LAYERS),
        )
        self.assertEqual(
            _gdn_params(torch.bfloat16).replayssm_ring_bytes_per_req(record_len=RL),
            2176 * len(LAYERS),
        )

    def test_kda_fold(self):
        # rawv/rawk/d/k (KDA keeps the chunked d/k rings under spec): four
        # 4*8*8-element rings in the SSM dtype; per-K g (4*8*8*4) 1024 and
        # beta 128 bytes are fp32 regardless. fp32 SSM: 4*1024 + 1152 = 5248;
        # bf16 SSM: 4*512 + 1152 = 3200. The conv dtype does not enter.
        for ssm, expected in [(torch.float32, 5248), (torch.bfloat16, 3200)]:
            for conv in (torch.float32, torch.bfloat16):
                with self.subTest(ssm=ssm, conv=conv):
                    dtype = Mamba2StateDType(conv=conv, temporal=ssm)
                    self.assertEqual(
                        _kda_params(dtype).replayssm_ring_bytes_per_req(record_len=RL),
                        expected * len(LAYERS),
                    )

    def test_kda_host_only_ring_follows_requests(self):
        per_req = _kda_params().replayssm_ring_bytes_per_req(record_len=RL)
        # A slot-scoped ring charges every mamba slot.
        self.assertEqual(
            replayssm_ring_memory_charge(
                per_req,
                request_scoped=False,
                max_running_requests=96,
                attn_dp_size=1,
            ),
            (0, per_req),
        )
        # Host-only: 96 live requests plus the pool padding slot.
        self.assertEqual(
            replayssm_ring_memory_charge(
                per_req,
                request_scoped=True,
                max_running_requests=96,
                attn_dp_size=1,
            ),
            (per_req * 97, 0),
        )

    def test_zero_len_ring(self):
        self.assertEqual(_gdn_params().replayssm_ring_bytes_per_req(record_len=0), 0)
        self.assertEqual(_kda_params().replayssm_ring_bytes_per_req(record_len=0), 0)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
