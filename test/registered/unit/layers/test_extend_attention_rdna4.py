import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def _load_extend_attention(*, is_hip: bool, is_gfx95: bool, gcn_arch: str):
    path = (
        Path(__file__).resolve().parents[4]
        / "python/sglang/kernels/ops/attention/extend_attention.py"
    )

    stub_triton = types.ModuleType("triton")
    stub_triton.__version__ = "3.8.0"
    stub_triton.jit = lambda fn=None, **kw: fn if fn is not None else (lambda f: f)
    stub_triton.next_power_of_2 = lambda n: 1 << (n - 1).bit_length() if n > 0 else 1

    stub_tl = types.ModuleType("triton.language")
    stub_tl.constexpr = lambda x: x

    stub_torch = types.ModuleType("torch")
    stub_torch.Tensor = object
    stub_torch.cuda = types.SimpleNamespace(
        is_available=lambda: is_hip,
        get_device_properties=lambda idx: types.SimpleNamespace(gcnArchName=gcn_arch),
    )

    stub_arch = types.ModuleType("sglang.kernels.arch")
    stub_arch.current_arch = lambda: None

    stub_decode = types.ModuleType("sglang.kernels.ops.attention.decode_attention")
    stub_decode._extract_kv_strides = lambda *a, **kw: (0, 0, 0, 0)

    stub_dflash = types.ModuleType("sglang.kernels.ops.attention.dflash_block_splitkv")
    stub_dflash.dflash_block_splitkv = None

    stub_score = types.ModuleType("sglang.kernels.ops.attention.score_mod")
    stub_score.unpack_aux_tensors = lambda *a, **kw: (None, 0, 0, 0)

    class _EnvFlag:
        def get(self):
            return False

    stub_env = types.ModuleType("sglang.srt.environ")
    stub_env.envs = types.SimpleNamespace(
        SGLANG_ROCM_MUSE_DFLASH_SPLITKV=_EnvFlag(),
        SGLANG_TRITON_COMPACT_EXTEND_ATTENTION=_EnvFlag(),
    )

    stub_utils = types.ModuleType("sglang.srt.utils")
    stub_utils.is_hip = lambda: is_hip
    stub_utils.is_gfx95_supported = lambda: is_gfx95
    stub_utils.is_gfx1250_supported = lambda: gcn_arch.startswith("gfx1250")

    with patch.dict(
        sys.modules,
        {
            "triton": stub_triton,
            "triton.language": stub_tl,
            "torch": stub_torch,
            "sglang.kernels.arch": stub_arch,
            "sglang.kernels.ops.attention.decode_attention": stub_decode,
            "sglang.kernels.ops.attention.dflash_block_splitkv": stub_dflash,
            "sglang.kernels.ops.attention.score_mod": stub_score,
            "sglang.srt.environ": stub_env,
            "sglang.srt.utils": stub_utils,
        },
    ):
        spec = importlib.util.spec_from_file_location("_extend_attn_rdna4_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


class TestExtendAttentionRdna4(unittest.TestCase):
    def test_rdna4_arch_gating_excludes_gfx1250_and_cdna(self):
        for arch in ("gfx1200", "gfx1201", "gfx1201:sramecc-:xnack-"):
            mod = _load_extend_attention(is_hip=True, is_gfx95=False, gcn_arch=arch)
            self.assertTrue(mod._is_rdna4, f"Expected True for {arch}")

        for is_hip, is_gfx95, arch in (
            (True, True, "gfx950"),
            (True, False, "gfx942:sramecc+:xnack-"),
            (True, False, "gfx1100"),
            (True, False, "gfx1250"),
            (False, False, "gfx1201"),
        ):
            mod = _load_extend_attention(
                is_hip=is_hip, is_gfx95=is_gfx95, gcn_arch=arch
            )
            self.assertFalse(mod._is_rdna4, f"Expected False for {is_hip}/{arch}")

    def test_rdna4_block_sizes_by_head_dim(self):
        mod = _load_extend_attention(
            is_hip=True, is_gfx95=False, gcn_arch="gfx1201:sramecc-:xnack-"
        )
        # D=64 keeps default (64, 64, 4)
        self.assertEqual(mod._get_block_sizes_for_extend_attention(64, 64)[3:], (64, 64, 4))
        # D=128 and MLA 192/128 use (128, 32, 8)
        self.assertEqual(mod._get_block_sizes_for_extend_attention(128, 128)[3:], (128, 32, 8))
        self.assertEqual(mod._get_block_sizes_for_extend_attention(192, 128)[3:], (128, 32, 8))
        # D=256 uses (32, 32, 4)
        self.assertEqual(mod._get_block_sizes_for_extend_attention(256, 256)[3:], (32, 32, 4))
        # D=512 and MLA 576/512 use (64, 32, 8)
        self.assertEqual(mod._get_block_sizes_for_extend_attention(512, 512)[3:], (64, 32, 8))
        self.assertEqual(mod._get_block_sizes_for_extend_attention(576, 512)[3:], (64, 32, 8))

    def test_non_rdna4_rocm_block_sizes_unchanged(self):
        for is_gfx95, arch in (
            (False, "gfx942:sramecc+:xnack-"),
            (False, "gfx1100"),
            (False, "gfx1250"),
        ):
            mod = _load_extend_attention(is_hip=True, is_gfx95=is_gfx95, gcn_arch=arch)
            for lq, lv in ((64, 64), (128, 128), (192, 128), (256, 256), (512, 512), (576, 512)):
                self.assertEqual(
                    mod._get_block_sizes_for_extend_attention(lq, lv)[3:],
                    (64, 64, 4),
                )

        # gfx950 keeps its own tuned table
        mod950 = _load_extend_attention(is_hip=True, is_gfx95=True, gcn_arch="gfx950")
        self.assertEqual(mod950._get_block_sizes_for_extend_attention(128, 128)[3:], (128, 64, 8))
        self.assertEqual(mod950._get_block_sizes_for_extend_attention(576, 512)[3:], (64, 32, 4))


if __name__ == "__main__":
    unittest.main()
