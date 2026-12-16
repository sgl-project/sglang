"""Regression tests for replace_parameter() in-place weight reloads.

Captured CUDA graphs read a parameter's backing storage directly. Reloading a
parameter through replace_parameter() must keep that storage address stable
when the new tensor fits, or captured graphs silently read stale or reused
memory after the old storage is freed.
"""

import gc
import unittest

import torch
import torch.nn as nn

from sglang.srt.layers.parameter import ModelWeightParameter, RowvLLMParameter
from sglang.srt.layers.quantization.utils import replace_parameter
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


def _dummy_weight_loader(*args, **kwargs):
    return None


def _default_weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor):
    assert param.size() == loaded_weight.size()
    param.data.copy_(loaded_weight)


def _make_model_weight_parameter(data, loader=_dummy_weight_loader):
    return ModelWeightParameter(
        data=data, input_dim=1, output_dim=0, weight_loader=loader
    )


class TestReplaceParameter(unittest.TestCase):
    def test_plain_parameter_tensor_reload_keeps_cuda_graph_valid(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")

        dev = torch.device("cuda")
        torch.manual_seed(0)
        mod = nn.Module()
        init_w = torch.randn((256, 256), dtype=torch.bfloat16, device=dev) * 0.05
        mod.register_parameter("weight", nn.Parameter(init_w, requires_grad=False))

        x = torch.randn((4, 256), dtype=torch.bfloat16, device=dev)
        out = torch.empty((4, 256), dtype=torch.bfloat16, device=dev)
        torch.matmul(x, mod.weight, out=out)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            torch.matmul(x, mod.weight, out=out)
        torch.cuda.synchronize()

        old_ptr = mod.weight.data_ptr()
        old_storage_ptr = mod.weight.untyped_storage().data_ptr()
        old_nbytes = mod.weight.untyped_storage().nbytes()

        reloaded = torch.randn((256, 256), dtype=torch.bfloat16, device=dev) * 0.05
        replace_parameter(mod, "weight", reloaded)
        gc.collect()
        torch.cuda.synchronize()

        self.assertIs(type(mod.weight), nn.Parameter)
        self.assertEqual(mod.weight.data_ptr(), old_ptr)
        self.assertEqual(mod.weight.untyped_storage().data_ptr(), old_storage_ptr)
        torch.testing.assert_close(mod.weight, reloaded, rtol=0, atol=0)

        graph.replay()
        torch.cuda.synchronize()
        eager = torch.matmul(x, mod.weight)
        self.assertEqual(float((out - eager).abs().max().item()), 0.0)

        # Allocate a same-size block that would reclaim the old storage if it
        # had been released, then replay again.
        probe = torch.full((old_nbytes // 2,), 3.5, dtype=torch.bfloat16, device=dev)
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(float((out - eager).abs().max().item()), 0.0)
        self.assertEqual(probe.numel(), old_nbytes // 2)

    def test_parameter_subclass_reload_keeps_storage_and_normalizes(self):
        mod = nn.Module()
        old = _make_model_weight_parameter(
            torch.arange(12, dtype=torch.float32).reshape(3, 4), _dummy_weight_loader
        )
        mod.register_parameter("weight", old)
        old_ptr = old.data_ptr()
        old_storage_ptr = old.untyped_storage().data_ptr()

        new = torch.arange(12, dtype=torch.float32).reshape(3, 4) + 100
        replace_parameter(mod, "weight", new)

        self.assertIs(type(mod.weight), nn.Parameter)
        self.assertIsNot(mod.weight, old)
        self.assertEqual(mod.weight.data_ptr(), old_ptr)
        self.assertEqual(mod.weight.untyped_storage().data_ptr(), old_storage_ptr)
        torch.testing.assert_close(mod.weight, new, rtol=0, atol=0)
        # Do not attach BasevLLMParameter's weight_loader onto a plain Parameter
        # that lacks subclass methods (e.g. load_row_parallel_weight).
        self.assertFalse(hasattr(mod.weight, "weight_loader"))

    def test_parameter_subclass_relayout_normalizes_without_dangling_loader(self):
        def _v2_like_weight_loader(param, loaded_weight):
            param.load_row_parallel_weight(loaded_weight, tp_rank=0)

        mod = nn.Module()
        old = RowvLLMParameter(
            data=torch.arange(6, dtype=torch.float32).reshape(3, 2),
            input_dim=1,
            weight_loader=_v2_like_weight_loader,
        )
        mod.register_parameter("weight", old)
        old_ptr = old.data_ptr()
        old_storage_ptr = old.untyped_storage().data_ptr()
        old_nbytes = old.untyped_storage().nbytes()
        new = old.detach().t().contiguous()
        expected = new.clone()

        replace_parameter(mod, "weight", new)

        self.assertIs(type(mod.weight), nn.Parameter)
        self.assertIsNot(mod.weight, old)
        self.assertEqual(mod.weight.data_ptr(), old_ptr)
        self.assertEqual(mod.weight.untyped_storage().data_ptr(), old_storage_ptr)
        self.assertEqual(mod.weight.untyped_storage().nbytes(), old_nbytes)
        self.assertEqual(tuple(mod.weight.shape), (2, 3))
        torch.testing.assert_close(mod.weight, expected, rtol=0, atol=0)
        self.assertFalse(hasattr(mod.weight, "weight_loader"))

        # Subsequent fallback lookup must resolve to _default_weight_loader and
        # reload cleanly instead of invoking weight_loader_v2 on a plain Parameter.
        loader = getattr(mod.weight, "weight_loader", _default_weight_loader)
        self.assertIs(loader, _default_weight_loader)
        reloaded = expected + 7
        loader(mod.weight, reloaded)
        torch.testing.assert_close(mod.weight, reloaded, rtol=0, atol=0)

    def test_plain_parameter_inplace_paths_preserve_object_and_attrs(self):
        mod = nn.Module()
        old = nn.Parameter(
            torch.arange(6, dtype=torch.float32).reshape(3, 2), requires_grad=False
        )
        old.weight_loader = _default_weight_loader
        mod.register_parameter("weight", old)
        old_ptr = old.data_ptr()

        # Exact-layout in-place update keeps object and attributes
        same = torch.arange(6, dtype=torch.float32).reshape(3, 2) + 10
        replace_parameter(mod, "weight", same)
        self.assertIs(mod.weight, old)
        self.assertEqual(mod.weight.data_ptr(), old_ptr)
        self.assertIs(mod.weight.weight_loader, _default_weight_loader)

        # Same-byte re-layout in-place update keeps object and attributes
        transposed = same.detach().t().contiguous()
        replace_parameter(mod, "weight", transposed)
        self.assertIs(mod.weight, old)
        self.assertEqual(mod.weight.data_ptr(), old_ptr)
        self.assertEqual(tuple(mod.weight.shape), (2, 3))
        self.assertIs(mod.weight.weight_loader, _default_weight_loader)

    def test_relayout_same_bytes_transpose_keeps_data_ptr(self):
        mod = nn.Module()
        old = nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(3, 2))
        mod.register_parameter("weight", old)
        old_ptr = old.data_ptr()
        old_storage_ptr = old.untyped_storage().data_ptr()
        new = old.detach().t().contiguous()
        expected = new.clone()

        replace_parameter(mod, "weight", new)

        self.assertIs(type(mod.weight), nn.Parameter)
        self.assertIs(mod.weight, old)
        self.assertEqual(mod.weight.data_ptr(), old_ptr)
        self.assertEqual(mod.weight.untyped_storage().data_ptr(), old_storage_ptr)
        self.assertEqual(tuple(mod.weight.shape), (2, 3))
        self.assertEqual(mod.weight.stride(), new.stride())
        torch.testing.assert_close(mod.weight, expected, rtol=0, atol=0)

    def test_relayout_same_bytes_dtype_repack_keeps_data_ptr(self):
        mod = nn.Module()
        old = nn.Parameter(torch.zeros(64, dtype=torch.uint8), requires_grad=False)
        mod.register_parameter("weight", old)
        old_ptr = old.data_ptr()
        old_storage_ptr = old.untyped_storage().data_ptr()
        new = torch.arange(16, dtype=torch.int32)  # 64 bytes, different shape/dtype

        replace_parameter(mod, "weight", new)

        self.assertIs(type(mod.weight), nn.Parameter)
        self.assertIs(mod.weight, old)
        self.assertEqual(mod.weight.data_ptr(), old_ptr)
        self.assertEqual(mod.weight.untyped_storage().data_ptr(), old_storage_ptr)
        self.assertEqual(mod.weight.dtype, torch.int32)
        self.assertEqual(tuple(mod.weight.shape), (16,))
        self.assertEqual(old.untyped_storage().nbytes(), 64)
        torch.testing.assert_close(mod.weight, new, rtol=0, atol=0)

    def test_relayout_smaller_bytes_keeps_data_ptr(self):
        mod = nn.Module()
        old = nn.Parameter(
            torch.zeros((4, 8), dtype=torch.int32), requires_grad=False
        )  # 128 bytes
        mod.register_parameter("weight", old)
        old_ptr = old.data_ptr()
        old_storage_ptr = old.untyped_storage().data_ptr()
        new = torch.arange(12, dtype=torch.int16).reshape(3, 4)  # 24 bytes

        replace_parameter(mod, "weight", new)

        self.assertIs(type(mod.weight), nn.Parameter)
        self.assertIs(mod.weight, old)
        self.assertEqual(mod.weight.data_ptr(), old_ptr)
        self.assertEqual(mod.weight.untyped_storage().data_ptr(), old_storage_ptr)
        self.assertEqual(mod.weight.untyped_storage().nbytes(), 128)
        self.assertEqual(mod.weight.dtype, torch.int16)
        self.assertEqual(tuple(mod.weight.shape), (3, 4))
        torch.testing.assert_close(mod.weight, new, rtol=0, atol=0)

    def test_fallback_when_new_is_larger(self):
        mod = nn.Module()
        old = nn.Parameter(torch.zeros((2, 2), dtype=torch.float32))
        mod.register_parameter("weight", old)
        new = torch.arange(16, dtype=torch.float32).reshape(4, 4)

        replace_parameter(mod, "weight", new)

        self.assertIs(type(mod.weight), nn.Parameter)
        self.assertIsNot(mod.weight, old)
        self.assertEqual(mod.weight.data_ptr(), new.data_ptr())
        torch.testing.assert_close(mod.weight, new, rtol=0, atol=0)

    def test_fallback_on_cross_device(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        for old_dev, new_dev in (("cuda", "cpu"), ("cpu", "cuda")):
            with self.subTest(old_device=old_dev, new_device=new_dev):
                mod = nn.Module()
                old = nn.Parameter(
                    torch.zeros((2, 2), dtype=torch.float32, device=old_dev)
                )
                mod.register_parameter("weight", old)
                new = (
                    torch.arange(4, dtype=torch.float32, device=new_dev).reshape(2, 2)
                    + 10
                )

                replace_parameter(mod, "weight", new)

                self.assertIs(type(mod.weight), nn.Parameter)
                self.assertIsNot(mod.weight, old)
                self.assertEqual(mod.weight.device, new.device)
                self.assertEqual(mod.weight.data_ptr(), new.data_ptr())
                torch.testing.assert_close(mod.weight, new, rtol=0, atol=0)

    def test_fallback_on_meta_parameter(self):
        mod = nn.Module()
        old = nn.Parameter(
            torch.empty((2, 2), dtype=torch.float32, device="meta"),
            requires_grad=False,
        )
        mod.register_parameter("weight", old)
        new = torch.arange(4, dtype=torch.float32).reshape(2, 2)

        replace_parameter(mod, "weight", new)

        self.assertIs(type(mod.weight), nn.Parameter)
        self.assertIsNot(mod.weight, old)
        self.assertFalse(mod.weight.is_meta)
        self.assertEqual(mod.weight.data_ptr(), new.data_ptr())
        torch.testing.assert_close(mod.weight, new, rtol=0, atol=0)

    def test_fallback_when_new_is_meta(self):
        mod = nn.Module()
        old = nn.Parameter(torch.zeros((2, 2), dtype=torch.float32))
        mod.register_parameter("weight", old)
        new = torch.empty((2, 2), dtype=torch.float32, device="meta")

        replace_parameter(mod, "weight", new)

        self.assertIs(type(mod.weight), nn.Parameter)
        self.assertIsNot(mod.weight, old)
        self.assertTrue(mod.weight.is_meta)

    def test_fallback_on_self_alias_same_storage(self):
        mod = nn.Module()
        old = nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(3, 2))
        mod.register_parameter("weight", old)
        new = old.detach().t()  # view sharing old storage, different layout
        expected = new.contiguous().clone()

        replace_parameter(mod, "weight", new)

        self.assertIs(type(mod.weight), nn.Parameter)
        self.assertIsNot(mod.weight, old)
        self.assertEqual(tuple(mod.weight.shape), (2, 3))
        torch.testing.assert_close(mod.weight, expected, rtol=0, atol=0)

    def test_fallback_on_unaligned_first_element(self):
        base = torch.zeros(20, dtype=torch.uint8)
        old = nn.Parameter(base[1:], requires_grad=False)
        self.assertEqual(old.storage_offset(), 1)
        mod = nn.Module()
        mod.register_parameter("weight", old)
        new = torch.arange(4, dtype=torch.int32).reshape(
            2, 2
        )  # 16 bytes, needs offset % 4 == 0

        replace_parameter(mod, "weight", new)

        self.assertIs(type(mod.weight), nn.Parameter)
        self.assertIsNot(mod.weight, old)
        self.assertEqual(mod.weight.data_ptr(), new.data_ptr())
        torch.testing.assert_close(mod.weight, new, rtol=0, atol=0)

    def test_fallback_normalizes_new_parameter_subclass_to_plain_parameter(self):
        mod = nn.Module()
        old = nn.Parameter(torch.zeros((2, 2), dtype=torch.float32))
        mod.register_parameter("weight", old)
        new_data = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        new = _make_model_weight_parameter(new_data)

        replace_parameter(mod, "weight", new)

        self.assertIs(type(mod.weight), nn.Parameter)
        self.assertIsNot(mod.weight, old)
        self.assertEqual(mod.weight.data_ptr(), new.data_ptr())
        torch.testing.assert_close(mod.weight, new_data, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
