import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _make_stub_triton():
    class _DummyConfig:
        def __init__(self, kwargs, num_stages=2, num_warps=4):
            self.kwargs = kwargs
            self.num_stages = num_stages
            self.num_warps = num_warps

    class _DummyAutotuner:
        def __init__(self, fn, configs):
            self.fn = fn
            self.configs = configs

    def _autotune(configs, key=None, **kwargs):
        def _wrap(fn):
            return _DummyAutotuner(fn, list(configs))

        return _wrap

    def _heuristics(values):
        def _wrap(fn):
            return fn

        return _wrap

    def _jit(fn=None, **kwargs):
        if fn is not None:
            return fn
        return lambda f: f

    stub_triton = types.ModuleType("triton")
    stub_triton.Config = _DummyConfig
    stub_triton.autotune = _autotune
    stub_triton.heuristics = _heuristics
    stub_triton.jit = _jit
    stub_triton.next_power_of_2 = lambda n: 1 << (n - 1).bit_length() if n > 0 else 1
    stub_triton.runtime = types.SimpleNamespace(
        driver=types.SimpleNamespace(
            active=types.SimpleNamespace(
                get_current_target=lambda: types.SimpleNamespace(backend="cpu"),
                utils=types.SimpleNamespace(
                    get_device_properties=lambda i: {"max_shared_mem": 65536}
                ),
            )
        )
    )

    stub_tl = types.ModuleType("triton.language")
    stub_tl.constexpr = lambda x: x
    stub_tl.extra = types.ModuleType("triton.language.extra")
    stub_tl.extra.libdevice = types.SimpleNamespace()
    stub_triton.language = stub_tl
    return stub_triton, stub_tl, stub_tl.extra


def _load_fla_utils(backend: str, gcn_arch: str):
    path = _repo_root() / "python/sglang/kernels/ops/attention/fla/utils.py"
    stub_triton, stub_tl, stub_extra = _make_stub_triton()
    stub_triton.runtime.driver.active.get_current_target = lambda: types.SimpleNamespace(
        backend=backend
    )

    stub_torch = types.ModuleType("torch")
    stub_torch.Tensor = object
    stub_torch.cuda = types.SimpleNamespace(
        is_available=lambda: backend in ("hip", "cuda"),
        get_device_properties=lambda idx: types.SimpleNamespace(gcnArchName=gcn_arch),
        get_device_name=lambda idx=0: "AMD Radeon AI PRO R9700"
        if backend == "hip"
        else "NVIDIA H100",
        get_device_capability=lambda idx=0: (9, 0),
        device_count=lambda: 1,
    )
    stub_torch.cpu = types.SimpleNamespace(device_count=lambda: 1)
    stub_torch.amp = types.SimpleNamespace(
        custom_fwd=lambda **kw: (lambda fn: fn),
        custom_bwd=lambda **kw: (lambda fn: fn),
    )

    stub_common = types.ModuleType("sglang.srt.utils.common")
    stub_common.torch_release = (2, 11)

    stub_packaging = types.ModuleType("packaging")
    stub_packaging.version = types.SimpleNamespace(parse=lambda s: tuple(int(x) for x in s.split(".")[:3]))

    with patch.dict(
        sys.modules,
        {
            "packaging": stub_packaging,
            "triton": stub_triton,
            "triton.language": stub_tl,
            "triton.language.extra": stub_extra,
            "torch": stub_torch,
            "sglang.srt.utils.common": stub_common,
        },
    ):
        spec = importlib.util.spec_from_file_location("_fla_utils_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def _load_kda_and_chunk_intra(is_rdna4: bool):
    fla_dir = _repo_root() / "python/sglang/kernels/ops/attention/fla"
    stub_triton, stub_tl, stub_extra = _make_stub_triton()

    stub_torch = types.ModuleType("torch")
    stub_torch.Tensor = object
    stub_torch.LongTensor = object
    stub_torch.dtype = object
    stub_torch.device = object
    stub_torch.float = "float32"
    stub_torch.float32 = "float32"
    stub_torch.bfloat16 = "bfloat16"
    stub_torch.float16 = "float16"
    stub_torch.inference_mode = lambda: (lambda fn: fn)

    stub_sym = types.ModuleType("torch.fx.experimental.symbolic_shapes")
    stub_sym.guard_or_false = lambda x: False

    stub_utils = types.ModuleType("sglang.kernels.ops.attention.fla.utils")
    stub_utils.autotune_cache_kwargs = {}
    stub_utils.check_shared_mem = lambda *a, **kw: False
    stub_utils.is_amd_rdna4 = is_rdna4
    stub_utils.is_intel = False
    stub_utils.is_nvidia = False
    stub_utils.is_gather_supported = False
    stub_utils.is_tf32_supported = False

    def _empty_mod(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        return m

    modules = {
        "triton": stub_triton,
        "triton.language": stub_tl,
        "triton.language.extra": stub_extra,
        "torch": stub_torch,
        "torch.fx.experimental.symbolic_shapes": stub_sym,
        "sglang.kernels.ops.attention.fla.utils": stub_utils,
        "sglang.kernels.ops.attention.fla.op": _empty_mod(
            "sglang.kernels.ops.attention.fla.op",
            exp=None,
            exp2=None,
            log=None,
            gather=None,
        ),
        "sglang.kernels.ops.attention.fla.index": _empty_mod(
            "sglang.kernels.ops.attention.fla.index",
            prepare_chunk_indices=None,
        ),
        "sglang.kernels.ops.attention.fla.chunk_intra_token_parallel": _empty_mod(
            "sglang.kernels.ops.attention.fla.chunk_intra_token_parallel",
            chunk_kda_fwd_intra_token_parallel=None,
        ),
        "sglang.kernels.ops.attention.fla.chunk_delta_h": _empty_mod(
            "sglang.kernels.ops.attention.fla.chunk_delta_h",
            chunk_gated_delta_rule_fwd_h=None,
        ),
        "sglang.kernels.ops.attention.fla.cumsum": _empty_mod(
            "sglang.kernels.ops.attention.fla.cumsum",
            chunk_local_cumsum=None,
        ),
        "sglang.kernels.ops.attention.fla.fused_norm_gate": _empty_mod(
            "sglang.kernels.ops.attention.fla.fused_norm_gate",
            layer_norm_gated_fwd=None,
        ),
        "sglang.kernels.ops.attention.fla.fused_recurrent": _empty_mod(
            "sglang.kernels.ops.attention.fla.fused_recurrent",
            fused_recurrent_gated_delta_rule_fwd_kernel=None,
        ),
        "sglang.kernels.ops.attention.fla.l2norm": _empty_mod(
            "sglang.kernels.ops.attention.fla.l2norm",
            l2norm_fwd=None,
        ),
    }

    with patch.dict(sys.modules, modules):
        ci_spec = importlib.util.spec_from_file_location(
            "sglang.kernels.ops.attention.fla.chunk_intra",
            fla_dir / "chunk_intra.py",
        )
        chunk_intra_mod = importlib.util.module_from_spec(ci_spec)
        ci_spec.loader.exec_module(chunk_intra_mod)
        sys.modules["sglang.kernels.ops.attention.fla.chunk_intra"] = chunk_intra_mod

        kda_spec = importlib.util.spec_from_file_location(
            "sglang.kernels.ops.attention.fla.kda",
            fla_dir / "kda.py",
        )
        kda_mod = importlib.util.module_from_spec(kda_spec)
        kda_spec.loader.exec_module(kda_mod)
        return kda_mod, chunk_intra_mod


class TestFlaKdaAutotuneRdna4(unittest.TestCase):
    def test_is_amd_rdna4_matches_gfx1200_and_gfx1201_only(self):
        for arch in ("gfx1200", "gfx1201", "gfx1201:sramecc-:xnack-"):
            mod = _load_fla_utils("hip", arch)
            self.assertTrue(mod.is_amd_rdna4, f"Expected True for {arch}")

        for backend, arch in (
            ("hip", "gfx942:sramecc+:xnack-"),
            ("hip", "gfx950"),
            ("hip", "gfx1100"),
            ("hip", "gfx1151"),
            ("hip", "gfx1250"),
            ("cuda", "gfx1201"),
            ("cpu", ""),
        ):
            mod = _load_fla_utils(backend, arch)
            self.assertFalse(mod.is_amd_rdna4, f"Expected False for {backend}/{arch}")

    def test_kda_configs_use_single_stage_on_rdna4(self):
        kda_mod, ci_mod = _load_kda_and_chunk_intra(is_rdna4=True)
        self.assertEqual(len(kda_mod.recompute_w_u_fwd_kernel.configs), 12)
        self.assertEqual(
            {c.num_stages for c in kda_mod.recompute_w_u_fwd_kernel.configs}, {1}
        )
        self.assertEqual(len(kda_mod.chunk_gla_fwd_kernel_o.configs), 12)
        self.assertEqual(
            {c.num_stages for c in kda_mod.chunk_gla_fwd_kernel_o.configs}, {1}
        )
        self.assertEqual(len(ci_mod.chunk_kda_fwd_kernel_intra_sub_chunk.configs), 4)
        self.assertEqual(
            {c.num_stages for c in ci_mod.chunk_kda_fwd_kernel_intra_sub_chunk.configs},
            {1},
        )

    def test_kda_configs_unchanged_off_rdna4(self):
        kda_mod, ci_mod = _load_kda_and_chunk_intra(is_rdna4=False)
        self.assertEqual(len(kda_mod.recompute_w_u_fwd_kernel.configs), 36)
        self.assertEqual(
            {c.num_stages for c in kda_mod.recompute_w_u_fwd_kernel.configs}, {2, 3, 4}
        )
        self.assertEqual(len(kda_mod.chunk_gla_fwd_kernel_o.configs), 36)
        self.assertEqual(
            {c.num_stages for c in kda_mod.chunk_gla_fwd_kernel_o.configs}, {2, 3, 4}
        )
        self.assertEqual(len(ci_mod.chunk_kda_fwd_kernel_intra_sub_chunk.configs), 12)
        self.assertEqual(
            {c.num_stages for c in ci_mod.chunk_kda_fwd_kernel_intra_sub_chunk.configs},
            {2, 3, 4},
        )


if __name__ == "__main__":
    unittest.main()
