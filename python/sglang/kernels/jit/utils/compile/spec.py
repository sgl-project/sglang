"""One fully-resolved JIT build, described in one place.

``BuildSpec`` is the hand-off between the halves of ``load_jit``: the cache has
to see *every* input that could change the output in order to key it, and the
ninja generator has to feed those same inputs to the compiler.

Anything added here that affects the generated code must also reach
``cache.compute_build_key``.
"""

from __future__ import annotations

import pathlib
from typing import List, Optional, Tuple

import msgspec

from sglang.kernels.jit.utils.arch import CompileArch
from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

_MODULE_NAME_PREFIX = "sgl_kernel_jit_"


class TranslationUnit(msgspec.Struct, frozen=True):
    """One file handed to the compiler.

    ``source`` is set for the wrapper units sglang generates and left None for
    sources that already exist on disk; the ninja layer writes the former into
    the build directory and points at the latter where they are.
    """

    filename: str
    is_cuda: bool
    source: Optional[str] = None

    @property
    def stem(self) -> str:
        return pathlib.Path(self.filename).stem


class BuildSpec(msgspec.Struct, frozen=True):
    """Everything needed to either key or run one build."""

    module_args: Tuple[str, ...]
    cpp_files: Tuple[str, ...]
    cuda_files: Tuple[str, ...]
    cpp_wrappers: Tuple[Tuple[str, str], ...]
    cuda_wrappers: Tuple[Tuple[str, str], ...]
    cflags: Tuple[str, ...]
    cuda_cflags: Tuple[str, ...]
    ldflags: Tuple[str, ...]
    include_paths: Tuple[str, ...]
    header_only: bool
    # Extra header-only device units: the macros each defines before including
    # the CUDA sources. They export nothing.
    cuda_units: Tuple[Tuple[str, ...], ...] = ()
    # The CUDA compile target (load_jit's cuda_arch_policy resolved); None
    # means the local GPU's.
    compile_arch: Optional[CompileArch] = None

    @property
    def module_name(self) -> str:
        """Derived: the args are the module's identity, the name just spells it."""
        return _MODULE_NAME_PREFIX + "_".join(self.module_args)

    @property
    def sources(self) -> Tuple[str, ...]:
        return self.cpp_files + self.cuda_files

    @property
    def wrappers(self) -> Tuple[Tuple[str, str], ...]:
        return self.cpp_wrappers + self.cuda_wrappers

    @property
    def has_device_code(self) -> bool:
        """Whether the device compiler runs at all; a host-only module never invokes it."""
        return any(unit.is_cuda for unit in self.translation_units())

    def translation_units(self) -> List[TranslationUnit]:
        """What the compiler is actually invoked on.

        Header-only modules are compiled through a generated wrapper that
        includes the sources and exports the requested entry points; everything
        else is compiled in place and exports from the C++ side itself.
        """
        if not self.header_only:
            return [
                TranslationUnit(filename=path, is_cuda=path.endswith(".cu"))
                for path in self.sources
            ]

        emit_anchor = False
        if not self.cuda_units:
            try:
                from sglang.srt.environ import envs

                emit_anchor = bool(envs.SGLANG_LIVE_UPDATE_CUDA_GRAPH.get())
            except Exception:
                import os

                emit_anchor = os.environ.get(
                    "SGLANG_LIVE_UPDATE_CUDA_GRAPH", ""
                ).strip().lower() in ("1", "true", "yes")

        units: List[TranslationUnit] = []
        for name, is_cuda, files, wrappers in (
            ("main.cpp", False, self.cpp_files, self.cpp_wrappers),
            ("cuda.cu", True, self.cuda_files, self.cuda_wrappers),
        ):
            if not files and not wrappers:
                continue
            units.append(
                TranslationUnit(
                    filename=name,
                    is_cuda=is_cuda,
                    source=_wrapper_source(
                        files,
                        wrappers,
                        emit_module_anchor=bool(is_cuda and emit_anchor),
                    ),
                )
            )
        units += [
            TranslationUnit(
                filename=f"cuda_unit{index}.cu",
                is_cuda=True,
                source=_unit_source(self.cuda_files, defines),
            )
            for index, defines in enumerate(self.cuda_units)
        ]
        return units


# What tvm-ffi's own `_decorate_with_tvm_ffi` prepends to every generated unit.
# The wrapper below uses TVM_FFI_DLL_EXPORT_TYPED_FUNC, so it has to include the
# header that defines it rather than rely on the kernel's own include chain
# happening to drag it in — that dependency held for every kernel in tree, but
# it is not something a new kernel's author would know to preserve.
_FFI_INCLUDES = (
    "#include <tvm/ffi/container/tensor.h>",
    "#include <tvm/ffi/dtype.h>",
    "#include <tvm/ffi/error.h>",
    "#include <tvm/ffi/extra/c_env_api.h>",
    "#include <tvm/ffi/function.h>",
)


def _wrapper_source(
    files: Tuple[str, ...],
    wrappers: Tuple[Tuple[str, str], ...],
    *,
    emit_module_anchor: bool = False,
) -> str:
    lines = list(_FFI_INCLUDES)
    if emit_module_anchor:
        lines += [
            "#include <cstdint>",
            "#include <cuda_runtime_api.h>",
        ]
    lines += [f'#include "{path}"' for path in files]
    lines.append("namespace sglang {")
    lines += [
        f"TVM_FFI_DLL_EXPORT_TYPED_FUNC({export_name}, ({kernel_name}));"
        for export_name, kernel_name in wrappers
    ]
    if emit_module_anchor:
        lines += [
            "namespace _lu_anchor {",
            "__global__ void _lu_module_anchor_kernel() {}",
            "inline int64_t _lu_query_module_function() {",
            "  cudaFunction_t fn = nullptr;",
            "  cudaError_t err = cudaGetFuncBySymbol(",
            "      &fn, reinterpret_cast<const void*>(&_lu_module_anchor_kernel));",
            "  if (err != cudaSuccess) return 0;",
            "  return reinterpret_cast<int64_t>(fn);",
            "}",
            "}  // namespace _lu_anchor",
            "TVM_FFI_DLL_EXPORT_TYPED_FUNC("
            "_lu_query_module_function, (_lu_anchor::_lu_query_module_function));",
        ]
    lines.append("}  // namespace sglang")
    return "\n".join(lines) + "\n"


def _unit_source(files: Tuple[str, ...], defines: Tuple[str, ...]) -> str:
    lines = []
    for define in defines:
        name, _, value = define.partition("=")
        lines.append(f"#define {name} {value}".rstrip())
    lines += [f'#include "{path}"' for path in files]
    return "\n".join(lines) + "\n"


def resolve_sources(files: List[str] | None) -> Tuple[str, ...]:
    """Absolute paths pass through; anything else is relative to ``csrc/``."""
    return tuple(
        str(
            path.resolve()
            if path.is_absolute()
            else (KERNEL_PATH / "csrc" / path).resolve()
        )
        for path in map(pathlib.Path, files or [])
    )
