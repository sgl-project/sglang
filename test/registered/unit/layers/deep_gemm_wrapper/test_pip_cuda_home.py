"""DeepGEMM must find nvcc on an install whose only CUDA toolkit is the pip wheels."""

import builtins
import importlib.machinery
import os
import sys
import tempfile
import types
import unittest
from typing import List, Optional
from unittest.mock import patch

from sglang.kernels.jit.utils.compile import toolchain
from sglang.srt.layers.deep_gemm_wrapper import configurer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_nvcc(root: str) -> None:
    os.makedirs(os.path.join(root, "bin"))
    nvcc = os.path.join(root, "bin", "nvcc")
    with open(nvcc, "w") as f:
        f.write("#!/bin/sh\n")
    os.chmod(nvcc, 0o755)


class TestDeepGemmPipCudaHome(CustomTestCase):
    def _cuda_home_at_import(
        self, tmp: str, *, sm: int, cuda_home: Optional[str], system_nvcc: bool
    ) -> List[Optional[str]]:
        """CUDA_HOME as each `import deep_gemm` sees it, with torch on CUDA 13,
        no nvcc on PATH and the pip toolkit at `<tmp>/nvidia/cu13`."""
        _make_nvcc(os.path.join(tmp, "nvidia", "cu13"))
        # /usr/local/cuda exists without nvcc, as in a CUDA runtime image.
        system_root = os.path.join(tmp, "usr-local-cuda")
        os.makedirs(system_root)
        if system_nvcc:
            _make_nvcc(system_root)

        nvidia = types.ModuleType("nvidia")
        nvidia.__spec__ = importlib.machinery.ModuleSpec(
            "nvidia", None, is_package=True
        )
        nvidia.__spec__.submodule_search_locations = [os.path.join(tmp, "nvidia")]

        deep_gemm = types.ModuleType("deep_gemm")
        for name in (
            "fp8_einsum",
            "m_grouped_fp8_fp4_gemm_nt_contiguous",
            "transform_sf_into_required_layout",
        ):
            setattr(deep_gemm, name, lambda: None)

        seen = []
        real_import = builtins.__import__

        def record_import(name, *args, **kwargs):
            if name == "deep_gemm":
                seen.append(os.environ.get("CUDA_HOME"))
                return deep_gemm
            return real_import(name, *args, **kwargs)

        with (
            patch.dict(os.environ, {"PATH": tmp}),
            patch.dict(sys.modules, {"nvidia": nvidia}),
            patch.object(toolchain.torch.version, "cuda", "13.0"),
            patch.object(toolchain, "_DEFAULT_CUDA_HOME", system_root),
            # Bypass the process-wide cache of the resolved toolkit.
            patch.object(toolchain, "cuda_home", toolchain.cuda_home.__wrapped__),
            patch.multiple(configurer, _is_cuda=True, _is_musa=False, _is_sail=False),
            patch.object(configurer, "get_device_sm", return_value=sm),
            configurer.envs.SGLANG_ENABLE_JIT_DEEPGEMM.override(True),
        ):
            os.environ.pop("CUDA_PATH", None)
            os.environ.pop("CUDA_HOME", None)
            if cuda_home is not None:
                os.environ["CUDA_HOME"] = cuda_home
            with patch("builtins.__import__", side_effect=record_import):
                self.assertTrue(configurer._compute_enable_deep_gemm())
        return seen

    def test_wheel_only_install_exports_pip_toolkit(self):
        """With only the pip CUDA wheels, `import deep_gemm` must see their root in
        CUDA_HOME; DeepGEMM pins CUDA_HOME on import and finds no nvcc otherwise."""
        for sm in (90, 120):
            with self.subTest(sm=sm), tempfile.TemporaryDirectory() as tmp:
                seen = self._cuda_home_at_import(
                    tmp, sm=sm, cuda_home=None, system_nvcc=False
                )
                self.assertEqual(set(seen), {os.path.join(tmp, "nvidia", "cu13")})

    def test_system_toolkit_and_explicit_cuda_home_are_kept(self):
        """The pip fallback must not replace a system toolkit or a user's CUDA_HOME."""
        with tempfile.TemporaryDirectory() as tmp:
            seen = self._cuda_home_at_import(
                tmp, sm=90, cuda_home=None, system_nvcc=True
            )
            self.assertEqual(set(seen), {None})
        with tempfile.TemporaryDirectory() as tmp:
            seen = self._cuda_home_at_import(
                tmp, sm=90, cuda_home="/opt/cuda", system_nvcc=False
            )
            self.assertEqual(set(seen), {"/opt/cuda"})


if __name__ == "__main__":
    unittest.main()
