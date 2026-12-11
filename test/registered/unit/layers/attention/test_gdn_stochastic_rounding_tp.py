"""Under tensor parallelism, `--enable-mamba-cache-stochastic-rounding` keys each
GDN state element by its global value-head index: `hv_offset` is the index of
this rank's first head in the split the GDN layers use.

    python -m pytest test/registered/unit/layers/attention/test_gdn_stochastic_rounding_tp.py -v
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.layers.linear import resolve_linear_parallel_group
from sglang.srt.runtime_context import get_parallel, linear_attn_parallel_group
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

TOTAL_V_HEADS = 32


def _init_sr_backend():
    backend = object.__new__(GDNAttnBackend)
    backend.state_pool = SimpleNamespace(
        mamba_cache=SimpleNamespace(temporal=torch.empty(0, dtype=torch.bfloat16))
    )
    backend.kernel_dispatcher = SimpleNamespace(
        supports_packed_decode=True, verify_kernel=None, extend_kernel=None
    )
    backends = SimpleNamespace(decode=SimpleNamespace(is_triton=lambda: True))
    model_runner = SimpleNamespace(spec_algorithm=SimpleNamespace(is_none=lambda: True))
    mamba = SimpleNamespace(
        enable_mamba_cache_stochastic_rounding=True,
        enable_linear_replayssm=False,
        enable_int8_mamba_checkpoint=False,
        mamba_cache_philox_rounds=0,
    )
    with (
        patch.object(
            gdn_backend, "get_exec", return_value=SimpleNamespace(mamba=mamba)
        ),
        patch.object(
            gdn_backend, "get_device", return_value=SimpleNamespace(random_seed=1234)
        ),
        patch.object(gdn_backend, "rank0_log"),
    ):
        backend._init_stochastic_rounding(model_runner, backends)
    return backend


class TestGDNStochasticRoundingTP(CustomTestCase):
    def _check(self, **parallel):
        with get_parallel().override(**parallel):
            # The rank and width the GDN layers split their heads with.
            rank, size = resolve_linear_parallel_group(linear_attn_parallel_group())
            backend = _init_sr_backend()
        layer = SimpleNamespace(layer_id=3, num_v_heads=TOTAL_V_HEADS // size)
        forward_batch = SimpleNamespace(
            mamba_sr_keys=torch.tensor([7, 9]), positions=torch.tensor([0, 1])
        )
        kwargs = backend._sr_kwargs(forward_batch, layer)
        self.assertEqual((rank, size), (1, 2))
        self.assertNotEqual(kwargs["hv_offset"], 0)
        self.assertEqual(kwargs["hv_offset"], rank * layer.num_v_heads)
        self.assertEqual(kwargs["sr_seed"], 1234)

    def test_hv_offset_attn_tp_rank1_of_2(self):
        self._check(enable_cp_tp_group_sharing=False, attn_tp_rank=1, attn_tp_size=2)

    def test_hv_offset_cp_tp_group_sharing_rank1_of_2(self):
        # Under CP-TP group sharing the GDN heads split over the TP group.
        self._check(
            enable_cp_tp_group_sharing=True,
            tp_rank=1,
            tp_size=2,
            attn_tp_rank=0,
            attn_tp_size=1,
        )


if __name__ == "__main__":
    unittest.main()
