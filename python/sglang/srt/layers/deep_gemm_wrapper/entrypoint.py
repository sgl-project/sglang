import logging
from contextlib import contextmanager
from typing import Any, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.deep_gemm_wrapper import compile_utils
from sglang.srt.layers.deep_gemm_wrapper.configurer import (  # noqa: F401
    DEEPGEMM_BLACKWELL,
    DEEPGEMM_NEED_TMA_ALIGNED_SCALES,
    DEEPGEMM_SCALE_UE8M0,
    ENABLE_JIT_DEEPGEMM,
)
from sglang.srt.utils import is_sail

logger = logging.getLogger(__name__)

_is_sail = is_sail()

if ENABLE_JIT_DEEPGEMM:
    import deep_gemm

    # Only the SAIL build lacks this helper: it applies the layout inside its
    # GEMMs. Everywhere else the wrapper must stay importable -- MUSA and
    # Blackwell with UE8M0 scales also report
    # DEEPGEMM_NEED_TMA_ALIGNED_SCALES as False while still calling it.
    if not _is_sail:
        from deep_gemm.utils.layout import (
            get_mn_major_tma_aligned_tensor as _get_mn_major_tma_aligned_tensor,
        )

        def get_mn_major_tma_aligned_tensor(sf: torch.Tensor) -> torch.Tensor:
            """Transform ``sf`` into an MN-major, TMA-aligned layout for DeepGEMM.

            When ``sf`` is already in that layout, sgl-deep-gemm's fast path
            (<= 0.1.4.post1) returns a NON-OWNING ``torch::from_blob`` alias of
            ``sf`` across the TVM-FFI boundary. Callers rebind the result over
            their only reference (``x = get_mn_major_tma_aligned_tensor(x)``),
            which frees the storage while the GEMM still reads through the alias
            -- a use-after-free that surfaces as NaN logits or "pointer resides
            on host memory" during CUDA graph capture once the allocator reuses
            the block. Hand back ``sf`` itself in that case so ownership is
            preserved.
            """
            out = _get_mn_major_tma_aligned_tensor(sf)
            if out.data_ptr() == sf.data_ptr():
                assert out.shape == sf.shape and out.stride() == sf.stride()
                return sf
            return out


_SANITY_CHECK = envs.SGLANG_DEEPGEMM_SANITY_CHECK.get()


# TODO maybe rename these functions
def grouped_gemm_nt_f8f8bf16_masked(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
    overlap_args: Optional[Any] = None,
    max_block_n: int = 256,
    recipe_a: Optional[Tuple[int, int]] = None,
    recipe_b: Optional[Tuple[int, int]] = None,
):
    num_groups, _, k = lhs[0].shape
    _, n, _ = rhs[0].shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_MASKED

    _sanity_check_input(lhs)
    _sanity_check_input(rhs)

    lhs = _ensure_cuda(lhs)
    rhs = _ensure_cuda(rhs)

    with compile_utils.deep_gemm_execution_hook(
        expected_m,
        n,
        k,
        num_groups,
        kernel_type,
        **_warmup_kwargs(rhs, recipe_a, recipe_b),
    ):
        with configure_deep_gemm_num_sms(
            overlap_args.num_sms if overlap_args is not None else None
        ):
            fp4_kwargs = {}
            if recipe_a is not None:
                fp4_kwargs["recipe_a"] = recipe_a
            if recipe_b is not None:
                fp4_kwargs["recipe_b"] = recipe_b

            return deep_gemm.fp8_m_grouped_gemm_nt_masked(
                lhs,
                rhs,
                out,
                masked_m,
                expected_m,
                **fp4_kwargs,
                **(
                    dict(
                        enable_overlap=True,
                        max_block_n=max_block_n,
                        signal=overlap_args.signal,
                    )
                    if overlap_args is not None
                    else {}
                ),
            )


def _warmup_kwargs(
    rhs: Tuple[torch.Tensor, torch.Tensor],
    recipe_a: Optional[Tuple[int, int]],
    recipe_b: Optional[Tuple[int, int]],
) -> dict:
    """Warm up on the caller's weights and scale recipes: a stand-in would hold
    a second copy of the weights and, for MXFP4, compile an FP8 kernel."""
    recipes = tuple(
        (name, recipe)
        for name, recipe in (("recipe_a", recipe_a), ("recipe_b", recipe_b))
        if recipe is not None
    )
    return {"rhs": rhs, "recipes": recipes}


def _ensure_cuda(
    pair: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        pair[0].cuda() if not pair[0].is_cuda else pair[0],
        pair[1].cuda() if not pair[1].is_cuda else pair[1],
    )


def grouped_gemm_nt_bf16_masked(
    a: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    masked_m: torch.Tensor,
    expected_m: int,
):
    num_groups, _, k = a.shape
    _, n, _ = b.shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_BF16_MASKED

    with compile_utils.deep_gemm_execution_hook(
        expected_m, n, k, num_groups, kernel_type
    ):
        return deep_gemm.m_grouped_bf16_gemm_nt_masked(
            a,
            b,
            d,
            masked_m,
            expected_m,
        )


def grouped_gemm_nt_f8f8bf16_contig(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    m_indices: torch.Tensor,
    recipe_a: Optional[Tuple[int, int]] = None,
    recipe_b: Optional[Tuple[int, int]] = None,
):
    m, k = lhs[0].shape
    num_groups, n, _ = rhs[0].shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_CONTIG

    if m == 0:
        return

    _sanity_check_input(lhs)
    _sanity_check_input(rhs)

    fp4_kwargs = {}
    if recipe_a is not None:
        fp4_kwargs["recipe_a"] = recipe_a
    if recipe_b is not None:
        fp4_kwargs["recipe_b"] = recipe_b

    with compile_utils.deep_gemm_execution_hook(
        m, n, k, num_groups, kernel_type, **_warmup_kwargs(rhs, recipe_a, recipe_b)
    ):
        deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
            lhs, rhs, out, m_indices, **fp4_kwargs
        )


def grouped_gemm_nt_bf16_contig(
    a: torch.Tensor, b: torch.Tensor, d: torch.Tensor, m_indices: torch.Tensor
):
    m, k = a.shape
    num_groups, n, _ = b.shape
    kernel_type = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_BF16_CONTIG

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(a, b, d, m_indices)


def get_contiguous_layout_alignment(
    expected_m: int, num_groups: int, base_alignment: Optional[int] = None
) -> int:
    alignment = base_alignment or compile_utils.contiguous_m_alignment()

    theoretical_alignment = getattr(
        deep_gemm, "get_theoretical_mk_alignment_for_contiguous_layout", None
    )
    if theoretical_alignment is None:
        return alignment

    per_group_m = (expected_m + num_groups - 1) // num_groups
    try:
        try:
            candidate = theoretical_alignment(per_group_m)
        except TypeError:
            candidate = theoretical_alignment(
                expected_m=expected_m, num_groups=num_groups
            )
    except Exception:
        return alignment
    return candidate if 0 < candidate <= alignment else alignment


# Alignment each active scope replaced, outermost first.
_replaced_alignments = []


def base_contiguous_layout_alignment() -> int:
    """The alignment outside every active scope: the one
    get_contiguous_layout_alignment starts from when the MoE runner calls it."""
    if _replaced_alignments:
        return _replaced_alignments[0]
    return compile_utils.contiguous_m_alignment()


@contextmanager
def contiguous_layout_alignment_scope(alignment: Optional[int]):
    if alignment is None:
        yield
        return

    getter = getattr(deep_gemm, "get_mk_alignment_for_contiguous_layout", None)
    setter = getattr(deep_gemm, "set_mk_alignment_for_contiguous_layout", None)
    if getter is None or setter is None:
        yield
        return

    previous = getter()
    if isinstance(previous, tuple):
        previous = previous[0]
    _replaced_alignments.append(previous)
    setter(alignment)
    try:
        yield
    finally:
        setter(previous)
        _replaced_alignments.pop()


def gemm_nt_f8f8bf16(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    recipe: Optional[Tuple[int, int, int]] = None,
):
    m, k = lhs[0].shape
    n, _ = rhs[0].shape
    num_groups = 1
    kernel_type = (
        compile_utils.DeepGemmKernelType.GEMM_NT_F8F8BF16_BLOCK32
        if recipe == (1, 32, 32)
        else compile_utils.DeepGemmKernelType.GEMM_NT_F8F8BF16
    )
    if _is_sail and recipe is None and lhs[1].shape[-1] == rhs[1].shape[-1] == 1:
        # The vendor build is the only one that reads per-channel weight scales.
        from sglang.srt.hardware_backend.sail.deep_gemm.kernel_types import (
            SailDeepGemmKernelType,
        )

        kernel_type = SailDeepGemmKernelType.GEMM_NT_F8F8BF16_CHANNEL

    _sanity_check_input(lhs)
    _sanity_check_input(rhs)

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        deep_gemm.fp8_gemm_nt(
            lhs,
            rhs,
            out,
            **({"recipe": recipe} if recipe is not None else {}),
        )


def gemm_nt_mxfp8_f8f8bf16(
    lhs: Tuple[torch.Tensor, torch.Tensor],
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
):
    m, k = lhs[0].shape
    n, _ = rhs[0].shape
    num_groups = 1
    kernel_type = compile_utils.DeepGemmKernelType.GEMM_NT_F8F8BF16

    _sanity_check_input(lhs)
    _sanity_check_input(rhs)

    disable_cast = lhs[1].dtype == torch.int and rhs[1].dtype == torch.int

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        deep_gemm.fp8_fp4_gemm_nt(
            lhs,
            rhs,
            out,
            recipe_a=(1, 32),
            recipe_b=(1, 32),
            disable_ue8m0_cast=disable_cast,
        )


def gemm_nt_bf16bf16f32(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    out: torch.Tensor,
):
    m, k = lhs.shape
    n, _ = rhs.shape
    num_groups = 1
    kernel_type = compile_utils.DeepGemmKernelType.GEMM_NT_BF16BF16F32

    with compile_utils.deep_gemm_execution_hook(m, n, k, num_groups, kernel_type):
        deep_gemm.bf16_gemm_nt(lhs, rhs, out)


def tf32_hc_prenorm_gemm(
    x: torch.Tensor,
    fn: torch.Tensor,
    out: torch.Tensor,
    sqrsum: torch.Tensor,
    num_splits: Optional[int],
):
    if x.shape[0] == 0:
        return
    if _is_sail:
        raise NotImplementedError(
            "This SAIL adaptation does not enable the DeepGEMM TF32 MHC contract; "
            "please use the existing TileLang/PyTorch MHC path."
        )
    deep_gemm.tf32_hc_prenorm_gemm(x, fn, out, sqrsum, num_splits=num_splits)


def tf32_hc_prenorm_gemm_dual(
    x: torch.Tensor,
    fn: torch.Tensor,
    fn2: torch.Tensor,
    out: torch.Tensor,
    out2: torch.Tensor,
    sqrsum: torch.Tensor,
    num_splits: Optional[int],
):
    if x.shape[0] == 0:
        return
    deep_gemm.tf32_hc_prenorm_gemm_dual(
        x, fn, fn2, out, out2, sqrsum, num_splits=num_splits
    )


def update_deep_gemm_config(gpu_id: int):
    # deep_gemm.set_pdl can initialize CUDA state, so run it only after the
    # scheduler/TP worker has been forked and assigned a GPU.
    if envs.SGLANG_DEEPGEMM_PDL.get() and hasattr(deep_gemm, "set_pdl"):
        deep_gemm.set_pdl(True)

    compile_utils.update_deep_gemm_config(gpu_id)


@contextmanager
def configure_deep_gemm_num_sms(num_sms):
    if num_sms is None or not ENABLE_JIT_DEEPGEMM:
        yield
    else:
        original_num_sms = deep_gemm.get_num_sms()
        deep_gemm.set_num_sms(num_sms)
        try:
            yield
        finally:
            deep_gemm.set_num_sms(original_num_sms)


def _sanity_check_input(x_fp8: Tuple[torch.Tensor, torch.Tensor]):
    if not _SANITY_CHECK:
        return

    x, x_scale = x_fp8

    if x_scale.dtype == torch.int:
        return
    if not DEEPGEMM_SCALE_UE8M0:
        return

    from sglang.srt.layers.quantization.fp8_utils import ceil_to_ue8m0

    x_scale_ceil = ceil_to_ue8m0(x_scale)
    assert torch.all(x_scale == x_scale_ceil), f"{x_scale=} {x_scale_ceil=}"
