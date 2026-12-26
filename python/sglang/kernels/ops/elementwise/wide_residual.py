"""Three FP32 residual streams with learned read, write and retention gates."""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl


@triton.jit
def _rmsnorm_store_row(
    mix,
    norm_weight_ptr,
    out_ptr,
    row,
    out_row_stride,
    cols,
    mask,
    eps,
    HIDDEN_SIZE: tl.constexpr,
    USE_CUDA_LIBDEVICE: tl.constexpr = True,
) -> None:
    w = tl.load(norm_weight_ptr + cols, mask=mask, other=0.0)
    # Match eager path: wide-residual read casts to norm dtype before RMSNorm.
    x = tl.where(mask, mix.to(w.dtype).to(tl.float32), 0.0)
    if USE_CUDA_LIBDEVICE:
        var = tl.extra.cuda.libdevice.div_rn(
            tl.sum(x * x, axis=0), tl.full([], HIDDEN_SIZE, tl.float32)
        )
        rstd = tl.extra.cuda.libdevice.rsqrt(var + eps)
    else:
        var = tl.sum(x * x, axis=0) / HIDDEN_SIZE
        rstd = tl.rsqrt(var + eps)
    out = (x * rstd * w.to(tl.float32)).to(w.dtype)
    tl.store(out_ptr + row * out_row_stride + cols, out, mask=mask)


@triton.jit
def _normalize_tiles(
    out,
    weight,
    squares,
    eps,
    offsets,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
    TILES: tl.constexpr,
    USE_CUDA_LIBDEVICE: tl.constexpr = True,
):
    if USE_CUDA_LIBDEVICE:
        var = tl.extra.cuda.libdevice.div_rn(
            tl.sum(squares, axis=0), tl.full([], HIDDEN, tl.float32)
        )
        rstd = tl.extra.cuda.libdevice.rsqrt(var + eps)
    else:
        var = tl.sum(squares, axis=0) / HIDDEN
        rstd = tl.rsqrt(var + eps)
    for tile in tl.static_range(TILES):
        cols = tile * BLOCK + offsets
        value = tl.load(out + cols).to(tl.float32)
        tl.store(out + cols, value * rstd * tl.load(weight + cols).to(tl.float32))


@triton.jit
def _wide_residual_write_read_rmsnorm_kernel(
    streams_ptr,
    out_streams_ptr,
    update_ptr,
    extra_update_ptr,
    write_scale_ptr,
    retention_ptr,
    read_weight1_ptr,
    norm_weight1_ptr,
    out1_ptr,
    read_weight2_ptr,
    norm_weight2_ptr,
    out2_ptr,
    streams_row_stride,
    out_streams_row_stride,
    update_row_stride,
    extra_update_row_stride,
    out1_row_stride,
    out2_row_stride,
    eps1,
    eps2,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILES: tl.constexpr,
    DO_WRITE: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    DO_READ2: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    USE_CUDA_LIBDEVICE: tl.constexpr = True,
) -> None:
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    in_row = streams_ptr + row * streams_row_stride
    out_row = out_streams_ptr + row * out_streams_row_stride
    sq1 = tl.zeros((BLOCK_SIZE,), tl.float32)
    sq2 = tl.zeros((BLOCK_SIZE,), tl.float32)
    for tile in tl.static_range(TILES):
        cols = tile * BLOCK_SIZE + offsets
        mask = cols < HIDDEN_SIZE
        if DO_WRITE:
            u = tl.load(update_ptr + row * update_row_stride + cols, mask, 0.0)
            if HAS_EXTRA:
                # The shared and routed branches join in model precision.
                u += tl.load(
                    extra_update_ptr + row * extra_update_row_stride + cols, mask, 0.0
                )
            update = u.to(tl.float32)
        mix1 = tl.zeros((BLOCK_SIZE,), tl.float32)
        mix2 = tl.zeros((BLOCK_SIZE,), tl.float32)
        for i in tl.static_range(NUM_STREAMS):
            idx = i * HIDDEN_SIZE + cols
            x = tl.load(in_row + idx, mask, 0.0, eviction_policy="evict_first")
            if DO_WRITE:
                x = tl.fma(
                    update, tl.load(write_scale_ptr + i), x * tl.load(retention_ptr + i)
                )
                tl.store(out_row + idx, x, mask, eviction_policy="evict_first")
            mix1 = tl.fma(tl.load(read_weight1_ptr + i), x, mix1)
            if DO_READ2:
                mix2 = tl.fma(tl.load(read_weight2_ptr + i), x, mix2)
        if TILES == 1:
            _rmsnorm_store_row(
                mix1,
                norm_weight1_ptr,
                out1_ptr,
                row,
                out1_row_stride,
                cols,
                mask,
                eps1,
                HIDDEN_SIZE,
                USE_CUDA_LIBDEVICE,
            )
            if DO_READ2:
                _rmsnorm_store_row(
                    mix2,
                    norm_weight2_ptr,
                    out2_ptr,
                    row,
                    out2_row_stride,
                    cols,
                    mask,
                    eps2,
                    HIDDEN_SIZE,
                    USE_CUDA_LIBDEVICE,
                )
        else:
            # Stage the rounded reads in the output buffers to bound register use.
            first = mix1.to(out1_ptr.dtype.element_ty)
            tl.store(out1_ptr + row * out1_row_stride + cols, first)
            y = first.to(tl.float32)
            sq1 = tl.fma(y, y, sq1)
            if DO_READ2:
                second = mix2.to(out2_ptr.dtype.element_ty)
                tl.store(out2_ptr + row * out2_row_stride + cols, second)
                z = second.to(tl.float32)
                sq2 = tl.fma(z, z, sq2)
    if TILES > 1:
        _normalize_tiles(
            out1_ptr + row * out1_row_stride,
            norm_weight1_ptr,
            sq1,
            eps1,
            offsets,
            HIDDEN_SIZE,
            BLOCK_SIZE,
            TILES,
            USE_CUDA_LIBDEVICE,
        )
        if DO_READ2:
            _normalize_tiles(
                out2_ptr + row * out2_row_stride,
                norm_weight2_ptr,
                sq2,
                eps2,
                offsets,
                HIDDEN_SIZE,
                BLOCK_SIZE,
                TILES,
                USE_CUDA_LIBDEVICE,
            )


def wide_residual_norm(
    streams,
    read,
    norm,
    eps,
    *,
    update=None,
    extra=None,
    write=None,
    retain=None,
    read2=None,
    norm2=None,
    eps2=0.0,
):
    """Update three streams in place, then normalize one or both branch inputs."""
    tokens = streams.shape[0]
    hidden = norm.numel()
    out = norm.new_empty((tokens, hidden))
    second = torch.empty_like(out) if read2 is not None else None
    is_npu_dev = streams.device.type == "npu"
    tiled = (tokens > 512 or is_npu_dev) and hidden >= 2048 and hidden % 512 == 0
    block = 512 if tiled else triton.next_power_of_2(hidden)
    warps = (2 if tokens >= 2048 else 4) if tiled else (8 if block >= 4096 else 4)
    use_pdl = (streams.device.type == "cuda") and is_arch_support_pdl()
    _wide_residual_write_read_rmsnorm_kernel[(tokens,)](
        streams,
        streams,
        update,
        extra,
        write,
        retain,
        read,
        norm,
        out,
        read2,
        norm2,
        second,
        streams.stride(0),
        streams.stride(0),
        update.stride(0) if update is not None else 0,
        extra.stride(0) if extra is not None else 0,
        hidden,
        hidden,
        eps,
        eps2,
        3,
        hidden,
        block,
        hidden // block if tiled else 1,
        update is not None,
        extra is not None,
        second is not None,
        USE_CUDA_LIBDEVICE=not is_npu_dev,
        num_warps=warps,
        **({"USE_PDL": True, "launch_pdl": True} if use_pdl else {}),
    )
    return out, second
