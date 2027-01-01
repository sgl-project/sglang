# SPDX-License-Identifier: Apache-2.0
"""Blackwell SM100a (B200) JIT 4-bit Sol-Attn2 forward (arXiv:2612.45446).

Approximate 4-bit attention with Hadamard rotation, block-16 sign-magnitude INT4
QK and E2M1 PV on tcgen05, online block-64 adaptive sparse routing, and optional
packed routing/LSE state output for sink-based models. Requires SM100a (B200),
contiguous 16-byte aligned CUDA BF16 [1, T, H, 128] inputs, and fixed
head_dim=128 (scale = 1/sqrt(128)). Verified on B200 across dense 4-bit,
structured sparse + LSE, non-aligned tails (T=65..262145), and cross-attention.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HEAD_DIM = 128


class SolAttn2State(msgspec.Struct, frozen=True):
    """Packed K64 selection mask, log2 row basis, and unnormalized denominator."""

    words: torch.Tensor
    basis: torch.Tensor
    denominator: torch.Tensor


def _require_sm100() -> None:
    arch = current_arch()
    if not arch.is_sm(10, 0):
        raise RuntimeError(f"sol_attn2_sm100 requires SM100 (B200); got {arch}")


@cache_once
def _prep_module() -> Module:
    _require_sm100()
    return load_jit(
        "sol_attn2_sm100_prep",
        cuda_files=["diffusion/sol_attn2_sm100_prep.cuh"],
        cuda_wrappers=[
            ("prep", "SolAttn2Sm100PrepKernel::prep"),
            ("decode_mean", "SolAttn2Sm100PrepKernel::decode_mean"),
            ("center_keys", "SolAttn2Sm100PrepKernel::center_keys"),
            ("moment_dots", "SolAttn2Sm100PrepKernel::moment_dots"),
        ],
        extra_cuda_cflags=["--use_fast_math"],
        cuda_arch_policy="specific",
    )


@cache_once
def _core_module(return_state: bool) -> Module:
    _require_sm100()
    args = make_cpp_args(return_state)
    wrapper_cls = "SolAttn2Sm100State" if return_state else "SolAttn2Sm100Deploy"
    return load_jit(
        "sol_attn2_sm100",
        *args,
        cuda_files=["diffusion/sol_attn2_sm100.cuh"],
        cuda_wrappers=[("run", f"{wrapper_cls}<{args}>::run")],
        extra_cuda_cflags=["--use_fast_math"],
        cuda_arch_policy="specific",
    )


def can_use_sol_attn2_sm100(
    dtype: torch.dtype = torch.bfloat16,
    head_dim: int = _HEAD_DIM,
) -> bool:
    """Return True when the in-tree SM100a (B200) Sol-Attn2 JIT kernel can run."""
    if dtype != torch.bfloat16 or head_dim != _HEAD_DIM:
        return False
    if torch.compiler.is_compiling():
        return False
    return current_arch().is_sm(10, 0)


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: float,
    prefix: int,
) -> tuple[int, int, int]:
    if (
        isinstance(beta, bool)
        or not isinstance(beta, Real)
        or not math.isfinite(beta)
        or abs(beta) > 1.0e10
    ):
        raise ValueError("beta must be a finite real scalar with abs(beta) <= 1e10")
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v)):
        raise RuntimeError(
            "sol_attn2_sm100 is inference-only; call under torch.no_grad()"
        )
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must be 4D tensors of shape [1, T, H, 128]")
    t_q = int(q.shape[1])
    t_k = int(k.shape[1])
    heads = int(q.shape[2])
    if type(prefix) is not int or not 0 <= prefix <= t_k:
        raise ValueError(f"prefix must be an int in [0, {t_k}], got {prefix!r}")
    if (
        q.shape != (1, t_q, heads, _HEAD_DIM)
        or k.shape != (1, t_k, heads, _HEAD_DIM)
        or v.shape != k.shape
    ):
        raise ValueError(
            f"expected [1, T, H, {_HEAD_DIM}] with matching H and K/V shapes; "
            f"got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    return t_q, t_k, heads


def _prepare_moments(
    prep_mod: Module,
    q4_pack: torch.Tensor,
    kc256: torch.Tensor,
    q8_mu: torch.Tensor,
    t_q: int,
    t_k: int,
    nb64: int,
    prefix: int,
) -> None:
    if prefix >= t_k:
        q8_mu.zero_()
        return
    heads, nq = q4_pack.shape[0], q4_pack.shape[1]
    dev = q4_pack.device
    qc = torch.empty((heads, nq, _HEAD_DIM), dtype=torch.float32, device=dev)
    kc = torch.empty((heads, nb64, _HEAD_DIM), dtype=torch.float32, device=dev)
    kmu = torch.empty((heads, 1, _HEAD_DIM), dtype=torch.float32, device=dev)
    prep_mod.decode_mean(q4_pack, kc256, qc, kc, t_q)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        if not prep_mod.center_keys(kc, kmu):
            torch.mean(kc, dim=1, keepdim=True, out=kmu)
            kc.sub_(kmu)
        cov = torch.bmm(kc.transpose(1, 2), kc).div_(nb64)
        qcov = torch.bmm(qc, cov)
        prep_mod.moment_dots(qc, kmu, qcov, q8_mu)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def sol_attn2_sm100(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: float,
    *,
    prefix: int = 0,
    return_state: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, SolAttn2State]:
    """Run Blackwell SM100a (B200) 4-bit Sol-Attn2 on contiguous CUDA BF16 [1, T, H, 128]."""
    t_q, t_k, heads = _validate_inputs(q, k, v, beta, prefix)
    prep_mod = _prep_module()
    core_mod = _core_module(bool(return_state))

    dev = q.device
    nq = (t_q + 127) // 128
    nb64 = (t_k + 63) // 64
    nb256 = (t_k + 255) // 256
    nb_a256 = (nb64 + 255) // 256
    nb_a128 = (nb64 + 127) // 128

    with torch.autocast("cuda", enabled=False), torch.no_grad():
        q4_pack = torch.empty((heads, nq, 11264), dtype=torch.uint8, device=dev)
        k64_data = torch.empty((heads, nb256 * 4, 4096), dtype=torch.uint8, device=dev)
        sfk64 = torch.empty((heads, nb64, 512), dtype=torch.uint8, device=dev)
        v64t_pack = torch.empty((heads, nb256 * 4, 4608), dtype=torch.uint8, device=dev)
        v64_bar = torch.empty(
            (heads, nb64, _HEAD_DIM), dtype=torch.bfloat16, device=dev
        )
        kc256 = torch.empty((heads, nb_a256, 18432), dtype=torch.uint8, device=dev)
        vc4t = torch.empty((heads, nb_a128, 9216), dtype=torch.uint8, device=dev)

        prep_mod.prep(
            q, k, v, q4_pack, k64_data, sfk64, v64t_pack, v64_bar, kc256, vc4t
        )
        del v64_bar

        q8_mu = torch.empty((heads, nq, 2), dtype=torch.float32, device=dev)
        _prepare_moments(prep_mod, q4_pack, kc256, q8_mu, t_q, t_k, nb64, prefix)

        out = torch.empty((1, t_q, heads, _HEAD_DIM), dtype=torch.bfloat16, device=dev)
        ctr = torch.zeros((2,), dtype=torch.int32, device=dev)

        if return_state:
            words = torch.empty(
                (heads, nq, (nb64 + 31) // 32), dtype=torch.uint32, device=dev
            )
            basis = torch.empty((heads, t_q), dtype=torch.float32, device=dev)
            denom = torch.empty((heads, t_q), dtype=torch.float32, device=dev)
            core_mod.run(
                q4_pack,
                k64_data,
                sfk64,
                v64t_pack,
                kc256,
                vc4t,
                q8_mu,
                out,
                ctr,
                words,
                basis,
                denom,
                t_q,
                t_k,
                prefix,
                float(beta),
            )
            return out, SolAttn2State(words=words, basis=basis, denominator=denom)

        core_mod.run(
            q4_pack,
            k64_data,
            sfk64,
            v64t_pack,
            kc256,
            vc4t,
            q8_mu,
            out,
            ctr,
            t_q,
            t_k,
            prefix,
            float(beta),
        )
        return out
