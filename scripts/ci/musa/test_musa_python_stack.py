from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from unittest import mock

from packaging.tags import Tag

MODULE_PATH = Path(__file__).with_name("musa_python_stack.py")
SPEC = importlib.util.spec_from_file_location("musa_python_stack", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
musa_python_stack = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(musa_python_stack)


class MusaPythonStackTest(unittest.TestCase):
    def test_select_compatible_wheel_skips_other_platforms_and_abis(self) -> None:
        supported = frozenset({Tag("cp312", "cp312", "manylinux_2_17_x86_64")})
        wrong_arch = Path("triton-3.2.0-cp312-cp312-manylinux_2_17_aarch64.whl")
        wrong_abi = Path("triton-3.2.0-cp310-cp310-manylinux_2_17_x86_64.whl")
        compatible = Path("triton-3.2.0-cp312-cp312-manylinux_2_17_x86_64.whl")

        selected = musa_python_stack.select_compatible_wheel(
            [wrong_arch, wrong_abi, compatible],
            supported_tags=supported,
        )

        self.assertEqual(selected, compatible)

    def test_select_compatible_wheel_accepts_pure_python(self) -> None:
        supported = frozenset({Tag("py3", "none", "any")})
        compatible = Path("torchada-0.1.118-py3-none-any.whl")

        selected = musa_python_stack.select_compatible_wheel(
            [compatible],
            supported_tags=supported,
        )

        self.assertEqual(selected, compatible)

    def test_select_compatible_wheel_returns_none_without_matching_tags(
        self,
    ) -> None:
        supported = frozenset({Tag("cp312", "cp312", "manylinux_2_17_x86_64")})
        incompatible = Path("triton-3.2.0-cp312-cp312-manylinux_2_17_aarch64.whl")

        selected = musa_python_stack.select_compatible_wheel(
            [incompatible],
            supported_tags=supported,
        )

        self.assertIsNone(selected)

    def test_select_compatible_wheel_ignores_invalid_wheel_names(self) -> None:
        supported = frozenset({Tag("cp312", "cp312", "manylinux_2_17_x86_64")})

        selected = musa_python_stack.select_compatible_wheel(
            [Path("triton-3.2.0.whl")],
            supported_tags=supported,
        )

        self.assertIsNone(selected)

    def test_compressed_tensors_for_torch_29(self) -> None:
        self.assertEqual(
            musa_python_stack.compressed_tensors_version("2.9.0+musa"),
            "0.15.0",
        )

    def test_compressed_tensors_for_torch_211(self) -> None:
        self.assertEqual(
            musa_python_stack.compressed_tensors_version("2.11.0.post1+musa5.2.0"),
            "0.17.0",
        )

    def test_compressed_tensors_for_torch_213(self) -> None:
        self.assertEqual(
            musa_python_stack.compressed_tensors_version("2.13.0.post1+musa5.2.0"),
            "0.17.0",
        )

    def test_unknown_torch_line_fails_closed(self) -> None:
        with self.assertRaisesRegex(
            musa_python_stack.StackError, "unsupported MUSA Torch line 2.10"
        ):
            musa_python_stack.compressed_tensors_version("2.10.0")

    def test_mismatched_torch_and_torch_musa_lines_fail(self) -> None:
        with self.assertRaisesRegex(
            musa_python_stack.StackError,
            "Torch and Torch-MUSA lines do not match",
        ):
            musa_python_stack.validate_core_versions(
                {
                    "torch": "2.11.0.post1+musa5.2.0",
                    "torch-musa": "2.9.0+musa4.3.0",
                }
            )

    def test_constraints_pin_core_and_optional_vendor_packages(self) -> None:
        versions = {
            "torch": "2.9.0",
            "torch-musa": "2.9.0",
            "torchada": "0.1.82",
            "triton": "3.2.0",
            "apache-tvm-ffi": "0.1.9.post3+musa.1",
            "deep-gemm": "0.2.4+musa",
            "mate": "0.2.0+musa",
        }

        def version(name: str) -> str:
            try:
                return versions[name]
            except KeyError as exc:
                raise musa_python_stack.importlib.metadata.PackageNotFoundError(
                    name
                ) from exc

        with mock.patch.object(
            musa_python_stack.importlib.metadata, "version", side_effect=version
        ):
            pins = musa_python_stack.build_constraints()

        self.assertIn("torch==2.9.0", pins)
        self.assertIn("torch-musa==2.9.0", pins)
        self.assertIn("torchada==0.1.82", pins)
        self.assertIn("triton==3.2.0", pins)
        self.assertIn("apache-tvm-ffi==0.1.9.post3+musa.1", pins)
        self.assertIn("deep-gemm==0.2.4+musa", pins)
        self.assertIn("mate==0.2.0+musa", pins)
        self.assertIn("compressed-tensors==0.15.0", pins)
        self.assertIn("datasets==4.0.0", pins)
        self.assertIn("pyarrow<16", pins)

    def test_constraints_preserve_torch_213_vendor_versions(self) -> None:
        versions = {
            "torch": "2.13.0.post1+musa5.2.0",
            "torch-musa": "2.13.0.post1+musa5.2.0",
            "torchada": "0.1.118",
            "triton": "3.2.0",
            "torchaudio": "2.11.0.post2+musa5.2.0",
            "torchvision": "0.28.0.post1+musa5.2.0",
        }

        def version(name: str) -> str:
            try:
                return versions[name]
            except KeyError as exc:
                raise musa_python_stack.importlib.metadata.PackageNotFoundError(
                    name
                ) from exc

        with mock.patch.object(
            musa_python_stack.importlib.metadata, "version", side_effect=version
        ):
            pins = musa_python_stack.build_constraints()

        self.assertEqual(
            pins,
            sorted(
                [f"{name}=={value}" for name, value in versions.items()]
                + ["compressed-tensors==0.17.0", "datasets==4.0.0", "pyarrow<16"],
                key=str.casefold,
            ),
        )


if __name__ == "__main__":
    unittest.main()
