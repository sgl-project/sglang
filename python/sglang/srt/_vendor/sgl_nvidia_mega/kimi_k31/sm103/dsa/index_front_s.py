# SPDX-License-Identifier: Apache-2.0
"""JIT loader of the 64-CTA index front (index_front_s.cuh); index_front.SmallIndexFront drives it."""

from functools import cache
from pathlib import Path

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("load_jit",),
}


@cache
def load():
    import sglang
    from sglang.kernels.jit.utils import load_jit

    return load_jit(
        "k31_index_front_s",
        cuda_files=[_cuh_file()],
        cuda_wrappers=[("run", "k31_index_front_s::Binding::run")],
        extra_include_paths=[str(Path(sglang.__file__).parent / "kernels/jit/csrc")],
    )


def _cuh_file() -> str:
    """index_front_s.cuh, written from its vendored string constant (``index_front_s_cuh``) for load_jit."""
    from . import index_front_s_cuh
    from ._cuh import materialize

    return materialize(index_front_s_cuh)
