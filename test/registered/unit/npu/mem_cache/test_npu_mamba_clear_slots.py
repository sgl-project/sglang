import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.mem_cache import memory_pool as mp
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=3, suite="extra-a-test-npu")


class _FakeUnsupportedGenerationError(RuntimeError):
    pass


def _make_fake_sgl_kernel_npu_modules(clear_fn, registry_mod=None):
    root = ModuleType("sgl_kernel_npu")
    operators = ModuleType("sgl_kernel_npu.operators")
    mem_cache = ModuleType("sgl_kernel_npu.operators.mem_cache")
    mem_cache.clear_mamba_slots = clear_fn
    root.operators = operators
    operators.mem_cache = mem_cache

    modules = {
        "sgl_kernel_npu": root,
        "sgl_kernel_npu.operators": operators,
        "sgl_kernel_npu.operators.mem_cache": mem_cache,
    }
    if registry_mod is not None:
        utils = ModuleType("sgl_kernel_npu.operators.utils")
        utils.registry = registry_mod
        operators.utils = utils
        modules["sgl_kernel_npu.operators.utils"] = utils
        modules["sgl_kernel_npu.operators.utils.registry"] = registry_mod
    else:
        modules["sgl_kernel_npu.operators.utils.registry"] = None
    return modules


def _has_sgl_kernel_clear_mamba_slots() -> bool:
    if not is_npu():
        return False
    try:
        from sgl_kernel_npu.operators.mem_cache import clear_mamba_slots

        return clear_mamba_slots is not None
    except ImportError:
        return False


def _make_dummy_mamba_pool(device: str = "cpu"):
    pool = MambaPool.__new__(MambaPool)
    pool._slot_siblings = []
    pool._should_fuse_slot_ops = lambda: False
    pool.mamba_cache = SimpleNamespace(
        conv=[torch.ones((4, 8, 3, 16), device=device, dtype=torch.bfloat16)],
        temporal=torch.ones((4, 8, 4, 8, 8), device=device, dtype=torch.bfloat16),
    )
    return pool


class TestNPUMambaClearSlots(CustomTestCase):
    def test_clear_slots_dispatches_to_sgl_kernel_npu_when_available(self):
        pool = _make_dummy_mamba_pool(device="cpu")
        indices = torch.tensor([1, 5], dtype=torch.int32)
        mock_clear = MagicMock()

        with (
            patch.object(mp, "_is_npu", True),
            patch.object(mp, "_get_npu_clear_mamba_slots", return_value=mock_clear),
        ):
            pool.clear_slots(indices)

        self.assertEqual(mock_clear.call_count, 2)
        self.assertIs(mock_clear.call_args_list[0].args[0], pool.mamba_cache.conv[0])
        self.assertEqual(mock_clear.call_args_list[0].args[1].dtype, torch.int64)
        self.assertEqual(mock_clear.call_args_list[0].args[1].tolist(), [1, 5])
        self.assertIs(mock_clear.call_args_list[1].args[0], pool.mamba_cache.temporal)

    def test_clear_slots_falls_back_when_sgl_kernel_npu_unavailable(self):
        pool = _make_dummy_mamba_pool(device="cpu")
        indices = torch.tensor([2, 6], dtype=torch.int32)

        with (
            patch.object(mp, "_is_npu", True),
            patch.object(mp, "_get_npu_clear_mamba_slots", return_value=None),
        ):
            pool.clear_slots(indices)

        self.assertEqual(pool.mamba_cache.conv[0][:, indices].abs().max().item(), 0.0)
        self.assertEqual(pool.mamba_cache.temporal[:, indices].abs().max().item(), 0.0)
        self.assertEqual(pool.mamba_cache.conv[0][:, 0].min().item(), 1.0)
        self.assertEqual(pool.mamba_cache.temporal[:, 0].min().item(), 1.0)

    def test_clear_slots_non_contiguous_int64_indices(self):
        pool = _make_dummy_mamba_pool(device="cpu")
        indices = torch.tensor([0, 1, 2, 5, 6], dtype=torch.int64)[1::2]
        self.assertFalse(indices.is_contiguous())
        mock_clear = MagicMock()

        with (
            patch.object(mp, "_is_npu", True),
            patch.object(mp, "_get_npu_clear_mamba_slots", return_value=mock_clear),
        ):
            pool.clear_slots(indices)

        self.assertEqual(mock_clear.call_count, 2)
        passed = mock_clear.call_args_list[0].args[1]
        self.assertTrue(passed.is_contiguous())
        self.assertEqual(passed.tolist(), [1, 5])

    def test_clear_slots_empty_indices_noop(self):
        pool = _make_dummy_mamba_pool(device="cpu")
        indices = torch.empty((0,), dtype=torch.int64)
        mock_clear = MagicMock()

        with (
            patch.object(mp, "_is_npu", True),
            patch.object(mp, "_get_npu_clear_mamba_slots", return_value=mock_clear),
        ):
            pool.clear_slots(indices)

        mock_clear.assert_not_called()
        self.assertEqual(pool.mamba_cache.temporal.min().item(), 1.0)

    def test_clear_slots_falls_back_when_get_impl_raises_unsupported_generation(self):
        pool = _make_dummy_mamba_pool(device="cpu")
        mock_clear = MagicMock()
        mock_get_impl = MagicMock(
            side_effect=_FakeUnsupportedGenerationError("arch22 unsupported")
        )
        registry = ModuleType("sgl_kernel_npu.operators.utils.registry")
        registry.UnsupportedGenerationError = _FakeUnsupportedGenerationError
        registry.get_impl = mock_get_impl
        fake_modules = _make_fake_sgl_kernel_npu_modules(mock_clear, registry)

        indices_1 = torch.tensor([1, 4], dtype=torch.int32)
        indices_2 = torch.tensor([2, 6], dtype=torch.int32)

        with (
            patch.dict(sys.modules, fake_modules),
            patch.object(mp, "_is_npu", True),
            patch.object(
                mp, "_npu_clear_mamba_slots_fn", mp._NPU_CLEAR_MAMBA_SLOTS_UNSET
            ),
        ):
            pool.clear_slots(indices_1)
            pool.clear_slots(indices_2)
            self.assertIsNone(mp._npu_clear_mamba_slots_fn)

        mock_get_impl.assert_called_once_with(mock_clear, "auto")
        mock_clear.assert_not_called()
        all_cleared = torch.tensor([1, 2, 4, 6], dtype=torch.int64)
        self.assertEqual(
            pool.mamba_cache.conv[0][:, all_cleared].abs().max().item(), 0.0
        )
        self.assertEqual(
            pool.mamba_cache.temporal[:, all_cleared].abs().max().item(), 0.0
        )
        self.assertEqual(pool.mamba_cache.conv[0][:, 0].min().item(), 1.0)
        self.assertEqual(pool.mamba_cache.temporal[:, 0].min().item(), 1.0)

    def test_clear_slots_falls_back_on_runtime_unsupported_generation_error(self):
        pool = _make_dummy_mamba_pool(device="cpu")
        mock_clear = MagicMock(
            side_effect=_FakeUnsupportedGenerationError("arch22 unsupported")
        )
        registry = ModuleType("sgl_kernel_npu.operators.utils.registry")
        registry.UnsupportedGenerationError = _FakeUnsupportedGenerationError
        fake_modules = _make_fake_sgl_kernel_npu_modules(mock_clear, registry)

        indices_1 = torch.tensor([1, 5], dtype=torch.int32)
        indices_2 = torch.tensor([3, 7], dtype=torch.int32)

        with (
            patch.dict(sys.modules, fake_modules),
            patch.object(mp, "_is_npu", True),
            patch.object(mp, "_npu_clear_mamba_slots_fn", mock_clear),
        ):
            pool.clear_slots(indices_1)
            self.assertIsNone(mp._npu_clear_mamba_slots_fn)
            pool.clear_slots(indices_2)

        self.assertEqual(mock_clear.call_count, 1)
        all_cleared = torch.tensor([1, 3, 5, 7], dtype=torch.int64)
        self.assertEqual(
            pool.mamba_cache.conv[0][:, all_cleared].abs().max().item(), 0.0
        )
        self.assertEqual(
            pool.mamba_cache.temporal[:, all_cleared].abs().max().item(), 0.0
        )
        self.assertEqual(pool.mamba_cache.conv[0][:, 0].min().item(), 1.0)
        self.assertEqual(pool.mamba_cache.temporal[:, 0].min().item(), 1.0)

    def test_clear_slots_reraises_unrelated_runtime_error(self):
        pool = _make_dummy_mamba_pool(device="cpu")
        mock_clear = MagicMock(side_effect=RuntimeError("unexpected NPU failure"))
        registry = ModuleType("sgl_kernel_npu.operators.utils.registry")
        registry.UnsupportedGenerationError = _FakeUnsupportedGenerationError
        fake_modules = _make_fake_sgl_kernel_npu_modules(mock_clear, registry)

        indices = torch.tensor([1, 5], dtype=torch.int32)

        with (
            patch.dict(sys.modules, fake_modules),
            patch.object(mp, "_is_npu", True),
            patch.object(mp, "_npu_clear_mamba_slots_fn", mock_clear),
        ):
            with self.assertRaisesRegex(RuntimeError, "unexpected NPU failure"):
                pool.clear_slots(indices)
            self.assertIs(mp._npu_clear_mamba_slots_fn, mock_clear)

    def test_get_npu_clear_mamba_slots_tolerates_unregistered_stub_or_missing_registry(
        self,
    ):
        mock_clear = MagicMock()
        registry = ModuleType("sgl_kernel_npu.operators.utils.registry")
        registry.UnsupportedGenerationError = _FakeUnsupportedGenerationError
        registry.get_impl = MagicMock(side_effect=ValueError("unregistered stub"))

        with (
            patch.dict(
                sys.modules, _make_fake_sgl_kernel_npu_modules(mock_clear, registry)
            ),
            patch.object(
                mp, "_npu_clear_mamba_slots_fn", mp._NPU_CLEAR_MAMBA_SLOTS_UNSET
            ),
        ):
            self.assertIs(mp._get_npu_clear_mamba_slots(), mock_clear)

        with (
            patch.dict(
                sys.modules, _make_fake_sgl_kernel_npu_modules(mock_clear, None)
            ),
            patch.object(
                mp, "_npu_clear_mamba_slots_fn", mp._NPU_CLEAR_MAMBA_SLOTS_UNSET
            ),
        ):
            self.assertIs(mp._get_npu_clear_mamba_slots(), mock_clear)

    @unittest.skipUnless(
        _has_sgl_kernel_clear_mamba_slots(),
        "Requires Ascend NPU hardware with sgl_kernel_npu.operators.mem_cache.clear_mamba_slots",
    )
    def test_clear_slots_npu_integration(self):
        pool = _make_dummy_mamba_pool(device="npu")
        indices = torch.tensor([0, 3, 7], device="npu", dtype=torch.int32)
        pool.clear_slots(indices)
        torch.npu.synchronize()

        self.assertEqual(pool.mamba_cache.conv[0][:, indices].abs().max().item(), 0.0)
        self.assertEqual(pool.mamba_cache.temporal[:, indices].abs().max().item(), 0.0)
        self.assertEqual(pool.mamba_cache.temporal[:, 1].min().item(), 1.0)


if __name__ == "__main__":
    unittest.main()
