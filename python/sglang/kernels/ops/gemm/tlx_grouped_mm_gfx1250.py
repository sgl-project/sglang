"""Experimental FLUX.2 grouping over the vendored gfx1250 uTLX kernels."""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils.tlx_runtime import InvalidInput
from sglang.kernels.ops.gemm.tlx_mm_gfx1250 import (
    _small_tail_kernel,
    grouped_gemm_tdm_list_kernel,
    launch_stream_k,
    stream_k_plan,
)


@triton.jit
def _initialize_image_qkv(
    storage,
    a,
    wq,
    wk,
    wv,
    cq,
    ck,
    cv,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
):
    for group in tl.static_range(3):
        tl.store(storage + group, a.to(tl.int64))
        sizes = (storage + 12).to(tl.pointer_type(tl.int32)) + 3 * group
        strides = (storage + 18).to(tl.pointer_type(tl.int32)) + 3 * group
        tl.store(sizes, M)
        tl.store(sizes + 1, N)
        tl.store(sizes + 2, K)
        tl.store(strides, K)
        tl.store(strides + 1, K)
        tl.store(strides + 2, N)
    tl.store(storage + 4, wq.to(tl.int64))
    tl.store(storage + 5, wk.to(tl.int64))
    tl.store(storage + 6, wv.to(tl.int64))
    tl.store(storage + 8, cq.to(tl.int64))
    tl.store(storage + 9, ck.to(tl.int64))
    tl.store(storage + 10, cv.to(tl.int64))


@triton.jit
def _image_qkv_row_tail(A, WQ, WK, WV, CQ, CK, CV, N: tl.constexpr, K: tl.constexpr):
    group = tl.program_id(1)
    weight = tl.where(group == 0, WQ, tl.where(group == 1, WK, WV))
    output = tl.where(group == 0, CQ, tl.where(group == 1, CK, CV))
    _small_tail_kernel(A, weight, output, 16, N, K, 128, 256)


def grouped_image_qkv(a, weights, *, stream_k=True, split_tail=False):
    """Three [3600, 6144] products with independent [6144, 6144] weights.

    At 256x256, each matrix has 360 tiles. The combined complete-round prefix
    covers 1024 tiles: all Q/K and the first 304 V tiles. Only V needs Stream-K
    completion, so the existing single-matrix partial/reduction kernels apply.

    With split_tail=True, the main covers 3584 rows and one launch handles all
    three 16-row tails. The measured row-tail policy uses stream_k=False:
    its 1008 main tiles fit in four rounds without partial-output workspace.
    """
    if len(weights) != 3 or a.shape != (3600, 6144):
        raise InvalidInput("image QKV requires three weights and a [3600, 6144] input")
    if a.device.type != "cuda" or a.dtype != torch.bfloat16 or a.stride() != (6144, 1):
        raise InvalidInput("image QKV requires a canonical BF16 GPU input")
    for weight in weights:
        if (
            weight.shape != (6144, 6144)
            or weight.dtype != a.dtype
            or weight.device != a.device
            or weight.stride() != (6144, 1)
        ):
            raise InvalidInput(
                "image QKV weights must be canonical BF16 [6144, 6144] on the input GPU"
            )
    if any(t.data_ptr() % 16 for t in (a, *weights)):
        raise InvalidInput("image QKV inputs must be 16-byte aligned")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (a, *weights)):
        raise InvalidInput("image QKV is forward-only")
    if torch.cuda.get_device_properties(a.device).multi_processor_count != 256:
        raise InvalidInput("image QKV is measured only on the 256-WGP gfx1250 device")

    m, n, k = 3600, 6144, 6144
    block_m = 256
    main_rows = m - 16 if split_tail else m
    tiles_per_matrix = triton.cdiv(main_rows, block_m) * triton.cdiv(n, 256)
    tiles = 3 * tiles_per_matrix
    full_tiles, stream_tiles, workers = (
        stream_k_plan(tiles, k, 256) if stream_k else (tiles, 0, 0)
    )
    # This bounded experiment requires the remainder to fit wholly within V.
    assert full_tiles >= 2 * tiles_per_matrix and stream_tiles < tiles_per_matrix
    with torch.cuda.device(a.device):
        outputs = tuple(
            torch.empty((m, n), dtype=a.dtype, device=a.device) for _ in weights
        )
        storage = torch.empty(24, dtype=torch.int64, device=a.device)
        ints = storage.view(torch.int32)
        _initialize_image_qkv[(1,)](
            storage, a, *weights, *outputs, main_rows, n, k, num_warps=4
        )
        grouped_gemm_tdm_list_kernel[(256,)](
            storage[:3],
            storage[4:7],
            storage[8:11],
            ints[24:33],
            ints[36:45],
            tl.constexpr(3),
            K=k,
            NUM_PROGRAMS=256,
            BLOCK_M=256,
            BLOCK_N=256,
            BLOCK_K=128,
            GROUP_M=4,
            NUM_BUFFERS=2,
            L2_PREFETCH_DISTANCE=0,
            C_STAGING_MODE=0,
            CROSS_TILE_PREFETCH=True,
            XCD_REMAP_MODE=2,
            NUM_XCDS=8,
            XCD_CHUNK=2,
            CLUSTER_SIZE=1,
            CLUSTER_MULTICAST=False,
            ALLOW_MN_TAILS=bool(main_rows % block_m),
            TABLE_DTYPE=tl.bfloat16,
            TILE_LIMIT=full_tiles if stream_tiles else 0,
            TILE_LIMIT_IS_GLOBAL=bool(stream_tiles),
            num_warps=4,
            waves_per_eu=1,
            ENABLE_WMMA_QUEUING=True,
        )
        if stream_tiles:
            launch_stream_k(
                a,
                weights[2].T,
                outputs[2],
                main_rows,
                n,
                k,
                block_m,
                full_tiles - 2 * tiles_per_matrix,
                stream_tiles,
                workers,
            )
        if split_tail:
            _image_qkv_row_tail[(triton.cdiv(n, 128), 3)](
                a[main_rows:],
                *weights,
                *(out[main_rows:] for out in outputs),
                n,
                k,
                num_warps=4,
                num_stages=3,
            )
    return outputs


@triton.jit
def _initialize_ff_input(storage, image, text, wi, wt, ci, ct):
    tl.store(storage, image.to(tl.int64))
    tl.store(storage + 1, text.to(tl.int64))
    tl.store(storage + 2, wi.to(tl.int64))
    tl.store(storage + 3, wt.to(tl.int64))
    tl.store(storage + 4, ci.to(tl.int64))
    tl.store(storage + 5, ct.to(tl.int64))
    for group in tl.static_range(2):
        sizes = (storage + 6).to(tl.pointer_type(tl.int32)) + 3 * group
        strides = (storage + 9).to(tl.pointer_type(tl.int32)) + 3 * group
        tl.store(sizes, 3584 if group == 0 else 512)
        tl.store(sizes + 1, 36864)
        tl.store(sizes + 2, 6144)
        tl.store(strides, 6144)
        tl.store(strides + 1, 6144)
        tl.store(strides + 2, 36864)


def grouped_ff_input(image, text, image_weight, text_weight):
    """Pool 2016 image and 288 text main tiles into nine complete rounds.

    Each input has its own weight. The existing small-tail kernel computes
    the last 16 image rows; all outputs are fresh and metadata is graph-safe.
    """
    tensors = (image, text, image_weight, text_weight)
    shapes = ((3600, 6144), (512, 6144), (36864, 6144), (36864, 6144))
    for tensor, shape in zip(tensors, shapes):
        if (
            tensor.shape != shape
            or tensor.dtype != torch.bfloat16
            or tensor.device.type != "cuda"
            or tensor.device != image.device
            or tensor.stride() != (6144, 1)
            or tensor.data_ptr() % 16
        ):
            raise InvalidInput(
                "FF-input grouping requires aligned canonical BF16 FLUX.2 operands on one GPU"
            )
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise InvalidInput("FF-input grouping is forward-only")
    props = torch.cuda.get_device_properties(image.device)
    if props.multi_processor_count != 256 or not props.gcnArchName.startswith(
        "gfx1250"
    ):
        raise InvalidInput(
            "FF-input grouping is measured only on the 256-WGP gfx1250 device"
        )

    with torch.cuda.device(image.device):
        ci = torch.empty((3600, 36864), dtype=image.dtype, device=image.device)
        ct = torch.empty((512, 36864), dtype=image.dtype, device=image.device)
        storage = torch.empty(12, dtype=torch.int64, device=image.device)
        ints = storage.view(torch.int32)
        _initialize_ff_input[(1,)](
            storage, image, text, image_weight, text_weight, ci, ct, num_warps=4
        )
        grouped_gemm_tdm_list_kernel[(256,)](
            storage[:2],
            storage[2:4],
            storage[4:6],
            ints[12:18],
            ints[18:24],
            tl.constexpr(2),
            K=6144,
            NUM_PROGRAMS=256,
            BLOCK_M=256,
            BLOCK_N=256,
            BLOCK_K=128,
            GROUP_M=4,
            NUM_BUFFERS=2,
            L2_PREFETCH_DISTANCE=0,
            C_STAGING_MODE=0,
            CROSS_TILE_PREFETCH=True,
            XCD_REMAP_MODE=2,
            NUM_XCDS=8,
            XCD_CHUNK=2,
            CLUSTER_SIZE=1,
            CLUSTER_MULTICAST=False,
            ALLOW_MN_TAILS=False,
            TABLE_DTYPE=tl.bfloat16,
            num_warps=4,
            waves_per_eu=1,
            ENABLE_WMMA_QUEUING=True,
        )
        _small_tail_kernel[(288,)](
            image[3584:],
            image_weight,
            ci[3584:],
            16,
            36864,
            6144,
            BLOCK_N=128,
            BLOCK_K=128,
            num_warps=4,
            num_stages=3,
        )
    return ci, ct


@triton.jit
def _initialize_output(
    storage, text, image, wt, wi, ct, ci, M: tl.constexpr, K: tl.constexpr
):
    tl.store(storage, text.to(tl.int64))
    tl.store(storage + 1, image.to(tl.int64))
    tl.store(storage + 2, wt.to(tl.int64))
    tl.store(storage + 3, wi.to(tl.int64))
    tl.store(storage + 4, ct.to(tl.int64))
    tl.store(storage + 5, ci.to(tl.int64))
    for group in tl.static_range(2):
        sizes = (storage + 6).to(tl.pointer_type(tl.int32)) + 3 * group
        strides = (storage + 10).to(tl.pointer_type(tl.int32)) + 3 * group
        tl.store(sizes, 512 if group == 0 else M)
        tl.store(sizes + 1, 6144)
        tl.store(sizes + 2, K)
        tl.store(strides, K)
        tl.store(strides + 1, K)
        tl.store(strides + 2, 6144)


def grouped_output(
    image,
    text,
    image_weight,
    text_weight,
    *,
    block_m=256,
    stream_k=True,
    split_tail=False,
):
    """Place text first so pooled Stream-K completion lies entirely in image."""
    if (
        image.ndim != 2
        or image.shape[1] not in (6144, 18432)
        or block_m not in (128, 256)
    ):
        raise InvalidInput(
            "output grouping requires FLUX.2 FF/attention shapes and BM128/256"
        )
    k = image.shape[1]
    tensors = (image, text, image_weight, text_weight)
    for tensor, shape in zip(tensors, ((3600, k), (512, k), (6144, k), (6144, k))):
        if (
            tensor.shape != shape
            or tensor.dtype != torch.bfloat16
            or tensor.device.type != "cuda"
            or tensor.device != image.device
            or tensor.stride() != (k, 1)
            or tensor.data_ptr() % 16
        ):
            raise InvalidInput(
                "output grouping requires aligned canonical BF16 operands on one GPU"
            )
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise InvalidInput("output grouping is forward-only")
    props = torch.cuda.get_device_properties(image.device)
    if props.multi_processor_count != 256 or not props.gcnArchName.startswith(
        "gfx1250"
    ):
        raise InvalidInput(
            "output grouping is measured only on the 256-WGP gfx1250 device"
        )

    main_rows = 3584 if split_tail else 3600
    text_tiles = (512 // block_m) * 24
    tiles = text_tiles + triton.cdiv(main_rows, block_m) * 24
    full, remainder, workers = (
        stream_k_plan(tiles, k, 256) if stream_k else (tiles, 0, 0)
    )
    assert full >= text_tiles
    with torch.cuda.device(image.device):
        ci = torch.empty((3600, 6144), dtype=image.dtype, device=image.device)
        ct = torch.empty((512, 6144), dtype=image.dtype, device=image.device)
        storage = torch.empty(14, dtype=torch.int64, device=image.device)
        ints = storage.view(torch.int32)
        _initialize_output[(1,)](
            storage,
            text,
            image,
            text_weight,
            image_weight,
            ct,
            ci,
            main_rows,
            k,
            num_warps=4,
        )
        grouped_gemm_tdm_list_kernel[(256,)](
            storage[:2],
            storage[2:4],
            storage[4:6],
            ints[12:18],
            ints[20:26],
            tl.constexpr(2) if block_m == 256 else 2,
            K=k,
            NUM_PROGRAMS=256,
            BLOCK_M=block_m,
            BLOCK_N=256,
            BLOCK_K=128,
            GROUP_M=4,
            NUM_BUFFERS=2,
            L2_PREFETCH_DISTANCE=0,
            C_STAGING_MODE=0 if block_m == 256 else 1,
            CROSS_TILE_PREFETCH=True,
            XCD_REMAP_MODE=2,
            NUM_XCDS=8,
            XCD_CHUNK=2,
            CLUSTER_SIZE=1,
            CLUSTER_MULTICAST=False,
            ALLOW_MN_TAILS=bool(main_rows % block_m),
            TABLE_DTYPE=tl.bfloat16,
            TILE_LIMIT=full if remainder else 0,
            TILE_LIMIT_IS_GLOBAL=bool(remainder),
            num_warps=4,
            waves_per_eu=1,
            ENABLE_WMMA_QUEUING=block_m == 256,
        )
        if remainder:
            launch_stream_k(
                image,
                image_weight.T,
                ci,
                main_rows,
                6144,
                k,
                block_m,
                full - text_tiles,
                remainder,
                workers,
            )
        if split_tail:
            _small_tail_kernel[(48,)](
                image[3584:],
                image_weight,
                ci[3584:],
                16,
                6144,
                k,
                BLOCK_N=128,
                BLOCK_K=128,
                num_warps=4,
                num_stages=3,
            )
    return ci, ct
