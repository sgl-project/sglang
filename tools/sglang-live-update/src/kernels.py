"""Kernel build records and ownership matching for update planning."""

from __future__ import annotations

import ast
import sys
from collections import defaultdict
from types import FunctionType
from typing import Protocol

import msgspec


class KernelBuild(msgspec.Struct, frozen=True, kw_only=True):
    name: str  # what the engine loads the kernel by
    path: str  # the built library, named by digest and never overwritten ("" for baseline)
    digest: str  # binary/source digest verified on activation
    family: str = ""
    is_baseline: bool = False
    symbols: tuple[str, ...] = ()


class KernelFamily(Protocol):
    """Planning only needs to identify the owner of a kernel source or header."""

    @property
    def family(self) -> str:
        """Return the identifier shared by kernel diffs, plans and builds."""
        ...

    def owns(self, path: str) -> bool:
        """Match a package-relative source or header without compiling it."""
        ...


class TritonKernelAdapter:
    family = "triton.jit"

    def owns(self, path: str) -> bool:
        return path.endswith(".py") and path.startswith(("srt/", "kernels/"))


def jit_function(binding: object) -> FunctionType:
    # Only touch an already loaded, direct @triton.jit binding.
    runtime = sys.modules.get("triton.runtime.jit")
    if runtime is None or type(binding) is not vars(runtime).get("JITFunction"):
        raise ValueError("Expected a direct Triton JITFunction")
    return vars(binding)["fn"]


def check_jit_callers(binding: object) -> None:
    # An already compiled caller can retain an inlined copy across launches.
    runtime = sys.modules["triton.runtime.jit"]
    registry = vars(runtime).get("_triton_jit_function_registry")
    if not isinstance(registry, dict):
        raise TypeError("Unsupported Triton JIT registry")
    for caller in tuple(registry.values()):
        if caller is binding or type(caller) is not type(binding):
            continue
        fn = vars(caller)["fn"]
        if any(fn.__globals__.get(name) is binding for name in fn.__code__.co_names):
            raise ValueError(f"Triton helper referenced by {fn.__qualname__}")


def jit_state(binding: object) -> dict:
    state = vars(binding)
    fields = (
        "_src",
        "raw_src",
        "starting_line_number",
        "device_caches",
        "hash",
        "used_global_vals",
    )
    if not all(key in state for key in fields) or not isinstance(
        state["device_caches"], defaultdict
    ):
        raise ValueError("Unsupported Triton JIT state")
    return {
        key: state[key]
        for key in (*fields, "def_file_line_number", "def_file_col_number")
        if key in state
    }


def _definition(source: str, name: str) -> ast.FunctionDef:
    matches = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one module-level Triton definition: {name}")
    return matches[0]


def replacement_state(previous: dict, name: str, old: str, new: str) -> dict:
    before = _definition(old, name)
    after = _definition(new, name)
    state = previous.copy()
    before.decorator_list = []
    live = ast.parse(state["_src"])
    if len(live.body) != 1 or ast.dump(before) != ast.dump(live.body[0]):
        raise ValueError(f"Triton source drift: {name}")

    start = after.decorator_list[0].lineno
    lines = new.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    # Keep the original cache alive for graphs and rollback. The binder is
    # bound to the same JITFunction and will populate a fresh cache on launch.
    state.update(
        _src=ast.get_source_segment(new, after) + "\n",
        raw_src=[line + "\n" for line in lines[start - 1 : after.end_lineno]],
        starting_line_number=start,
        device_caches=defaultdict(state["device_caches"].default_factory),
        hash=None,
        used_global_vals={},
    )
    if "def_file_line_number" in state:
        state["def_file_line_number"] = after.lineno
        state["def_file_col_number"] = after.col_offset
    return state
