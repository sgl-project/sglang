"""CPU unit tests for the NPU shared-expert DWDP helpers.

The real HCCL/CANN paths are covered by the Ascend manual harness; these tests
pin the device-independent selection/layout logic that can regress silently.
"""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from sglang.srt.hardware_backend.npu import dense_dwdp
from sglang.srt.hardware_backend.npu.kda_vmm import NpuVmmShardStore
from sglang.srt.layers.communication.dense_dwdp.manager import DwdpWeights
from sglang.srt.layers.communication.dense_dwdp.store import ShardStore
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.modelslim.schemes.modelslim_mxfp8 import (
    ModelSlimMXFP8Scheme,
)
from sglang.srt.layers.quantization.modelslim.schemes.modelslim_w8a8_int8 import (
    ModelSlimW8A8Int8,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")


class _FakeLinear(LinearBase):
    """Only the attributes consulted by ``_supports_projection``."""

    def __init__(self, scheme=None, quant_method=None):
        nn.Module.__init__(self)
        self.scheme = scheme
        self.quant_method = quant_method or object()


def _scheme(cls, **attrs):
    # Avoid constructing the NPU kernels in these pure selection tests.
    scheme = object.__new__(cls)
    for key, value in attrs.items():
        setattr(scheme, key, value)
    return scheme


class TestNpuDenseDwdpSelection(unittest.TestCase):
    def _weights(self):
        return DwdpWeights(
            "shared experts",
            [0],
            group=None,
            group_rank=0,
            group_size=2,
            device=torch.device("cpu"),
            dummy_load=False,
        )

    def test_store_classes_are_distinct(self):
        self.assertIs(DwdpWeights.store_cls, ShardStore)
        self.assertIs(dense_dwdp.NpuDwdpWeights.store_cls, dense_dwdp.NpuShardStore)
        self.assertTrue(issubclass(dense_dwdp.NpuShardStore, ShardStore))
        self.assertIsNot(dense_dwdp.NpuShardStore, NpuVmmShardStore)

    def test_npu_supports_modelslim_quantization_only_when_expected(self):
        npu = dense_dwdp.NpuDwdpWeights
        base = DwdpWeights

        unquantized = _FakeLinear(quant_method=UnquantizedLinearMethod())
        self.assertTrue(base._supports_projection(unquantized))
        self.assertTrue(npu._supports_projection(unquantized))

        mxfp8 = _FakeLinear(scheme=_scheme(ModelSlimMXFP8Scheme))
        dynamic_int8 = _FakeLinear(
            scheme=_scheme(ModelSlimW8A8Int8, is_dynamic=True)
        )
        static_int8 = _FakeLinear(
            scheme=_scheme(ModelSlimW8A8Int8, is_dynamic=False)
        )
        unknown = _FakeLinear(scheme=object())

        for proj in (mxfp8, dynamic_int8, static_int8, unknown):
            self.assertFalse(base._supports_projection(proj))
        self.assertTrue(npu._supports_projection(mxfp8))
        self.assertTrue(npu._supports_projection(dynamic_int8))
        self.assertFalse(npu._supports_projection(static_int8))
        self.assertFalse(npu._supports_projection(unknown))

    def test_row_projection_prefers_columns_only_for_tp_view(self):
        weights = self._weights()
        proj = SimpleNamespace(weight=torch.empty(8, 4))

        # Without a TP view, contiguous row shards are preferred.
        self.assertEqual(weights._proj_blocks(proj, "row"), 1)
        # The TP fallback view is column-sharded, so row shards are forbidden.
        self.assertEqual(weights._proj_blocks(proj, "row", tp_split=True), 0)

        # Fall back to columns when rows do not divide the group.
        self.assertEqual(
            weights._proj_blocks(SimpleNamespace(weight=torch.empty(3, 4)), "row"),
            0,
        )
        # A TP view with unaligned columns cannot be sharded.
        self.assertIsNone(
            weights._proj_blocks(
                SimpleNamespace(weight=torch.empty(8, 3)), "row", tp_split=True
            )
        )

    def test_mxfp8_column_split_down_proj_uses_transposed_physical_layout(self):
        store = dense_dwdp.NpuShardStore(
            unit_layers=[0],
            slot_numel=16,
            num_slots=2,
            dtype=torch.float32,
            device=torch.device("cpu"),
            dummy_load=False,
        )
        store.dtype = torch.float8_e4m3fn
        store.layouts[0] = SimpleNamespace(
            specs=[SimpleNamespace(row_blocks=0), SimpleNamespace(row_blocks=1)]
        )
        weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)

        # Logical [N, K] = [2, 3], physical [K, N] = [3, 2].
        out = store._weight_view(0, 0, weight)
        self.assertEqual(tuple(out.shape), (2, 3))
        self.assertEqual(tuple(out.stride()), (1, 2))
        self.assertEqual(out.tolist(), [[0, 2, 4], [1, 3, 5]])

        # Row-sharded projections keep their contiguous layout.
        self.assertIs(store._weight_view(0, 1, weight), weight)


if __name__ == "__main__":
    unittest.main()
