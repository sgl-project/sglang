import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def _load_autotune_module():
    path = (
        Path(__file__).resolve().parents[4]
        / "python/sglang/kernels/ops/mamba/triton_ops/autotune.py"
    )
    stub_pkg = types.ModuleType("sglang.kernels.ops.attention.fla.utils")
    stub_pkg.autotune_cache_kwargs = {}

    class _DummyConfig:
        def __init__(self, kwargs, num_stages=2, num_warps=4):
            self.kwargs = kwargs
            self.num_stages = num_stages
            self.num_warps = num_warps

    stub_triton = types.ModuleType("triton")
    stub_triton.Config = _DummyConfig
    stub_triton.next_power_of_2 = lambda n: 1 << (n - 1).bit_length() if n > 0 else 1

    stub_torch = types.ModuleType("torch")
    stub_torch.version = types.SimpleNamespace(hip=None)
    stub_torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        get_device_properties=lambda idx: types.SimpleNamespace(gcnArchName=""),
    )

    with patch.dict(
        sys.modules,
        {
            "triton": stub_triton,
            "torch": stub_torch,
            "sglang.kernels.ops.attention.fla.utils": stub_pkg,
        },
    ):
        spec = importlib.util.spec_from_file_location("_mamba_autotune_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, _DummyConfig


class TestMambaAutotuneRdna4(unittest.TestCase):
    def setUp(self):
        self.mod, self.Config = _load_autotune_module()
        self.configs = [
            self.Config({"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32}, num_stages=1, num_warps=4),
            self.Config({"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32}, num_stages=2, num_warps=4),
            self.Config({"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32}, num_stages=3, num_warps=4),
            self.Config({"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32}, num_stages=4, num_warps=4),
            self.Config({"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32}, num_stages=5, num_warps=2),
        ]
        self.tiled_dims = {
            "BLOCK_SIZE_M": ("chunk_size",),
            "BLOCK_SIZE_N": ("hdim",),
            "BLOCK_SIZE_K": ("chunk_size",),
        }
        self.named_args = {"chunk_size": 128, "hdim": 64}

    def _set_arch(self, hip_ver, arch_name):
        self.mod._is_rdna4.cache_clear()
        self.mod.torch.version.hip = hip_ver
        self.mod.torch.cuda.is_available = lambda: True
        self.mod.torch.cuda.get_device_properties = lambda idx: types.SimpleNamespace(
            gcnArchName=arch_name
        )

    def test_prunes_high_stages_on_gfx1200_and_gfx1201(self):
        prune = self.mod.prune_oversized_tiles(self.tiled_dims, max_num_stages_on_rdna4=2)
        for arch in ("gfx1200", "gfx1201:sramecc-:xnack-"):
            self._set_arch("7.14.1", arch)
            kept = prune(self.configs, self.named_args)
            self.assertEqual([c.num_stages for c in kept], [1, 2])

    def test_keeps_all_stages_on_non_rdna4_and_gfx1250(self):
        prune = self.mod.prune_oversized_tiles(self.tiled_dims, max_num_stages_on_rdna4=2)
        for hip_ver, arch in (
            (None, ""),
            ("7.14.1", "gfx942:sramecc+:xnack-"),
            ("7.14.1", "gfx950"),
            ("7.14.1", "gfx1100"),
            ("7.14.1", "gfx1250"),
        ):
            self._set_arch(hip_ver, arch)
            kept = prune(self.configs, self.named_args)
            self.assertEqual([c.num_stages for c in kept], [1, 2, 3, 4, 5])

    def test_fallback_when_no_low_stage_config_exists(self):
        prune = self.mod.prune_oversized_tiles(self.tiled_dims, max_num_stages_on_rdna4=2)
        self._set_arch("7.14.1", "gfx1201")
        high_only = [c for c in self.configs if c.num_stages >= 3]
        kept = prune(high_only, self.named_args)
        self.assertEqual([c.num_stages for c in kept], [3, 4, 5])

    def test_default_none_does_not_prune_stages(self):
        prune = self.mod.prune_oversized_tiles(self.tiled_dims)
        self._set_arch("7.14.1", "gfx1201")
        kept = prune(self.configs, self.named_args)
        self.assertEqual([c.num_stages for c in kept], [1, 2, 3, 4, 5])


if __name__ == "__main__":
    unittest.main()
