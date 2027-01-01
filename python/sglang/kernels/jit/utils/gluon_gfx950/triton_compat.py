# Adapted from TokenSpeed (LightSeek Foundation, MIT License):
#   package tokenspeed-kernel-amd 0.1.4.post20261130, file
#   tokenspeed_kernel_amd/_triton.py
#   (built from lightseekorg commit 60509dc6a9b4945090c5b6097d72e03140a5866c).
# Changes: keeps only compile_ahead, and adds cumsum for upstream Gluon, which lacks gl.cumsum.
#
# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Upstream-Triton shims for the gfx950 kernels in this package."""

from dataclasses import fields
from functools import lru_cache

import triton.experimental.gluon.language as gl
from triton.experimental import gluon


@lru_cache(maxsize=1)
def max_ilp_options() -> dict:
    """ROCm 7.2 Triton rejects unknown launch keywords, even scheduling hints."""
    from triton.backends.amd.compiler import HIPOptions

    if any(field.name == "llvm_fn_attrs" for field in fields(HIPOptions)):
        return {"llvm_fn_attrs": "amdgpu-sched-strategy=max-ilp"}
    return {}


def compile_ahead(kernel, *args, **kwargs) -> None:
    """Compile and load ``kernel`` for these arguments without launching it."""
    compiled = kernel.warmup(*args, **kwargs, grid=(1,))
    if compiled is not None:
        compiled._init_handles()


@gluon.jit
def _add_combine(a, b):
    return a + b


@gluon.jit
def cumsum(x, axis: gl.constexpr):
    return gl.associative_scan(x, axis, _add_combine)
