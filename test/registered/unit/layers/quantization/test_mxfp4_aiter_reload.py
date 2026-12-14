"""CPU tests for reloading MXFP4 MoE weights on the aiter path.

A reload (update_weights_from_disk) loads checkpoint values into the same
parameters and runs process_weights_after_loading again, with the CUDA graphs
captured at startup still reading the parameters' storage. So post-processing must
keep each parameter object (its weight_loader) and its storage, and the restore
step must hand the loader the create_weights shapes and values again.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.quantization import mxfp4
from sglang.test.test_utils import CustomTestCase

E, N, K = 2, 64, 64


def _param(t):
    p = torch.nn.Parameter(t, requires_grad=False)
    p.weight_loader = object()
    return p


class TestMxfp4AiterReload(CustomTestCase):
    def test_write_in_place_keeps_parameter_and_storage(self):
        param = _param(torch.zeros(E, N, K // 32, dtype=torch.uint8))
        loader, ptr = param.weight_loader, param.data_ptr()
        shuffled = torch.arange(E * N * K // 32, dtype=torch.uint8).view(E * N, -1)
        mxfp4._write_in_place(param, shuffled)
        self.assertIs(param.weight_loader, loader)
        self.assertEqual(param.data_ptr(), ptr)
        self.assertEqual(tuple(param.shape), (E * N, K // 32))
        self.assertTrue(torch.equal(param.data, shuffled))
        with self.assertRaises(AssertionError):
            mxfp4._write_in_place(param, shuffled.to(torch.int32))

    def test_restore_gives_back_create_weights_shapes_and_values(self):
        """The loader writes only the unpadded part, so values the shuffle moved
        into the padding must not survive into the next post-processing."""
        layer = SimpleNamespace(
            w13_weight=_param(torch.randint(0, 255, (E, N, K // 2), dtype=torch.uint8)),
            w2_weight=_param(torch.randint(0, 255, (E, K, N // 2), dtype=torch.uint8)),
            w13_weight_bias=_param(torch.randn(E, N)),
            w2_weight_bias=_param(torch.randn(E, K)),
            w13_weight_scale=_param(
                torch.randint(0, 255, (E * N, K // 32), dtype=torch.uint8)
            ),
            w2_weight_scale=_param(
                torch.randint(0, 255, (E * K, N // 32), dtype=torch.uint8)
            ),
            aiter_mxfp4_scale_shapes=(
                torch.Size((E, N, K // 32)),
                torch.Size((E, K, N // 32)),
            ),
        )
        ptrs = {
            n: getattr(layer, n).data_ptr() for n in vars(layer) if n.startswith("w")
        }
        method = mxfp4.Mxfp4MoEMethod.__new__(mxfp4.Mxfp4MoEMethod)
        method.use_aiter_moe = True
        method.restore_weights_before_loading(layer)

        self.assertEqual(tuple(layer.w13_weight_scale.shape), (E, N, K // 32))
        self.assertEqual(tuple(layer.w2_weight_scale.shape), (E, K, N // 32))
        for name in ("w13_weight_scale", "w2_weight_scale"):
            self.assertTrue(bool((getattr(layer, name).data == mxfp4._UE8M0_ONE).all()))
        for name in ("w13_weight", "w2_weight", "w13_weight_bias", "w2_weight_bias"):
            self.assertTrue(bool((getattr(layer, name).data == 0).all()))
        for name, ptr in ptrs.items():
            self.assertEqual(getattr(layer, name).data_ptr(), ptr, name)


if __name__ == "__main__":
    unittest.main()
