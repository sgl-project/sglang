"""Width-generic gated causal conv1d (CuTe DSL).

Fuses a depthwise causal conv1d with its B/C gates: the input is packed
`[B_gate | C_gate | x]`, so the kernel forms `Bx = B_gate * x`, runs the depthwise
conv over the K-tap causal window, and multiplies the result by `C_gate` -- no
transpose or permutation. Width-generic in K: the in-tree sgl_kernel C++
causal_conv1d (widths 2-4) and the shared Triton kernel (widths 2-5) don't cover
wider taps such as K=7 (e.g. LFM3's conv_L_cache=7), which this kernel serves. The
conv is channel-parallel and memory-bound, so this is a SIMT kernel (no MMA/TMA): a
prefill thread owns a short vector of adjacent channels and loads each gate as one
vector, and a warp's threads cover adjacent vectors, so each per-token read is
coalesced. Each thread keeps the K-1 causal window for its channels in registers (no
shared memory, no barrier).

Layout is token-major (T, dim) with `dim` contiguous -- sglang's native hidden-state
layout, so no transpose is needed. Kernels are compiled once per shape key with the
TVM-FFI host path and called with torch tensors directly; only the token dim of the
streamed tensors is dynamic. The conv-state cache is left static so its slot offset
folds to a compile-time stride and the int64 slot keeps the offset 64-bit (the cache
can exceed 2**31 elements).

Math is done in fp32 -- the operands are bf16/fp16, and fp32 accumulation matches the
torch reference, whose `F.conv1d` / `.sum` reduce bf16 inputs in fp32 -- and the
result is cast back to the tensor dtype.

  decode : (B, dim) one token/req + (slots, dim, K-1) state -> (B, dim), state updated
  prefill: (T, dim) varlen token-major + state + has_initial_state -> (T, dim)
"""

from __future__ import annotations

import logging

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack

logger = logging.getLogger(__name__)

# Single compile cache for both ops, mirroring cutedsl_gdn / cutedsl_kda's
# `_compiled_kernels`. `_compiled` is the one place that calls `cute.compile`.
_compiled_kernels: dict = {}


def _compiled(key, host_fn, *compile_args):
    kernel = _compiled_kernels.get(key)
    if kernel is None:
        kernel = cute.compile(
            host_fn, *compile_args, options="--enable-tvm-ffi --opt-level 3"
        )
        _compiled_kernels[key] = kernel
        logger.info(f"CuTe DSL gated conv kernel compiled: {key}")
    return kernel


def _zero_bias(dim: int, device, dtype) -> torch.Tensor:
    # Checkpoints with conv_bias=False (e.g. LFM3) give the wrappers bias=None; they
    # pass this cached zero tensor (allocated once per (dim, device, dtype)) instead --
    # the kernel keeps an unconditional `+ bias` so it stays branch-free, and a
    # conv_bias=True checkpoint still works by passing a real bias.
    key = (dim, str(device), dtype)
    b = _zero_bias_cache.get(key)
    if b is None:
        b = torch.zeros(dim, device=device, dtype=dtype)
        _zero_bias_cache[key] = b
    return b


_zero_bias_cache: dict = {}


@cute.kernel
def _decode_kernel(
    mProj: cute.Tensor,  # (B, 3*dim)        packed in_proj output [B_gate | C_gate | x]
    mW: cute.Tensor,  # (dim, K)          conv taps, static layout
    mBias: cute.Tensor,  # (dim,)            conv bias (zeros when conv_bias=False)
    mOut: cute.Tensor,  # (B, dim)          C_gate-gated conv output
    mState: cute.Tensor,  # (slots, dim, K-1) rolling Bx window, static layout, mutated
    mSlot: cute.Tensor,  # (B,)              per-request state-slot index
    dim: cutlass.Int32,
    SLOTS: cutlass.Constexpr,
    K: cutlass.Constexpr,
    BLOCK: cutlass.Constexpr,
):
    """One thread per channel for a one-token-per-request decode step.

    For its (slot, channel) the thread loads the K-1 cached Bx values and the K conv
    taps into fp32 registers, forms `Bx = B_gate * x` for the new token, computes the
    depthwise dot (+bias), multiplies by `C_gate`, writes the output, and rolls the
    state forward to `[old[1:], Bx]`. mProj columns are [0:dim)=B_gate, [dim:2dim)=C_gate,
    [2dim:3dim)=x. Slots that are padded/out-of-range (<0 or >=SLOTS) are skipped.
    """
    tidx, _, _ = cute.arch.thread_idx()
    bx, bb, _ = cute.arch.block_idx()
    d = bx * BLOCK + tidx  # channel
    cute.arch.griddepcontrol_wait()
    slot = mSlot[bb].to(cutlass.Int64)
    if d < dim and slot >= 0 and slot < SLOTS:
        mss = mState[slot, None, None]  # (dim, K-1) at the 64-bit slot offset
        wv = cute.make_rmem_tensor(K, cutlass.Float32)
        for k in cutlass.range_constexpr(K):
            wv[k] = mW[d, k].to(cutlass.Float32)
        win = cute.make_rmem_tensor(K - 1, cutlass.Float32)
        for j in cutlass.range_constexpr(K - 1):
            win[j] = mss[d, j].to(cutlass.Float32)
        bxv = mProj[bb, d].to(cutlass.Float32) * mProj[bb, 2 * dim + d].to(
            cutlass.Float32
        )
        cgate = mProj[bb, dim + d].to(cutlass.Float32)
        acc = mBias[d].to(cutlass.Float32)
        for j in cutlass.range_constexpr(K - 1):
            acc = acc + win[j] * wv[j]
        acc = acc + bxv * wv[K - 1]
        mOut[bb, d] = (acc * cgate).to(mOut.element_type)
        for j in cutlass.range_constexpr(K - 2):
            mss[d, j] = win[j + 1].to(mState.element_type)
        mss[d, K - 2] = bxv.to(mState.element_type)
    cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _decode_host(
    mProj,
    mW,
    mBias,
    mOut,
    mState,
    mSlot,
    dim: cutlass.Int32,
    B: cutlass.Int32,
    SLOTS: cutlass.Constexpr,
    K: cutlass.Constexpr,
    BLOCK: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    grid_d = (dim + BLOCK - 1) // BLOCK
    _decode_kernel(mProj, mW, mBias, mOut, mState, mSlot, dim, SLOTS, K, BLOCK).launch(
        grid=[grid_d, B, 1],
        block=[BLOCK, 1, 1],
        stream=stream,
        use_pdl=True,
    )


def gated_causal_conv1d_decode(proj, conv_state, weight, bias, slot_idx, block=128):
    """C-gated depthwise conv decode (one token per request).

    Args:
        proj: (B, 3*dim) packed in_proj output [B_gate | C_gate | x].
        conv_state: (slots, dim, K-1) per-request rolling Bx window, mutated in place.
        weight: (dim, K) conv taps.
        bias: (dim,) conv bias, or None (conv_bias=False checkpoints).
        slot_idx: (B,) state-slot index per request.
        block: threads per block (channels per block).

    Returns:
        (B, dim) the C_gate-gated conv output. Bx=B_gate*x and the C_gate output gate
        are fused into the kernel.
    """
    B = proj.shape[0]
    dim = weight.shape[0]
    K = weight.shape[-1]
    slots = conv_state.shape[0]
    out = proj.new_empty(B, dim)
    bias_t = bias if bias is not None else _zero_bias(dim, proj.device, proj.dtype)
    key = (
        "decode",
        block,
        proj.dtype,
        slot_idx.dtype,
        _layout_key(weight),
        _layout_key(bias_t),
        _layout_key(conv_state),
    )
    kernel = _compiled_kernels.get(key)
    if kernel is None:
        kernel = _compiled(
            key,
            _decode_host,
            _token_dynamic(proj, _PROJ_ALIGN),
            from_dlpack(weight.detach(), enable_tvm_ffi=True),
            from_dlpack(bias_t.detach(), enable_tvm_ffi=True),
            _token_dynamic(out, _PROJ_ALIGN),
            from_dlpack(conv_state.detach(), enable_tvm_ffi=True),
            _token_dynamic(slot_idx, slot_idx.element_size()),
            dim,
            B,
            slots,
            K,
            block,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        )
    # Launches on torch's current stream (correct ordering + cuda-graph capture).
    kernel(proj, weight, bias_t, out, conv_state, slot_idx, dim, B)
    return out


@cute.kernel
def _prefill_kernel(
    mProj: cute.Tensor,  # (T_total, 3*dim)  packed in_proj output [B_gate | C_gate | x]
    mW: cute.Tensor,  # (dim, K)          conv taps
    mBias: cute.Tensor,  # (dim,)            conv bias (zeros when conv_bias=False)
    mOut: cute.Tensor,  # (T_total, dim)    C_gate-gated conv output
    mState: cute.Tensor,  # (slots, dim, K-1) static, mutated
    mQsl: cute.Tensor,  # (B+1,)            cumulative per-request token offsets
    mSlot: cute.Tensor,  # (B,)              per-request state-slot index
    mHasInit: cute.Tensor,  # (B,)              nonzero if conv_state holds a real prefix
    DIM: cutlass.Constexpr,
    SLOTS: cutlass.Constexpr,
    K: cutlass.Constexpr,
    CHUNK: cutlass.Constexpr,
    VEC: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    UNROLL: cutlass.Constexpr,
):
    """VEC adjacent channels per thread, gridded over (d-tile, token-chunk, request).

    Each thread streams CHUNK tokens of one request for its VEC channels with one
    vector load per gate and one vector store per token, keeping the K-1 causal window
    of `Bx = B_gate * x` in fp32 registers; the per-channel math is the scalar fp32
    chain of the decode kernel. The window is seeded from conv_state when has_initial
    (chunked prefill / carried prefix) else zero. Chunk 0, the only reader of the
    initial state, also writes the final state, so no other CTA touches the slot.
    mProj columns are [0:dim)=B_gate, [dim:2dim)=C_gate, [2dim:3dim)=x. Out-of-range
    slots are skipped.
    """
    tidx, _, _ = cute.arch.thread_idx()
    bdx, bc, bb = cute.arch.block_idx()  # d-tile, token-chunk, request
    vi = bdx * THREADS + tidx  # index of this thread's VEC-channel group
    d0 = vi * VEC
    cute.arch.griddepcontrol_wait()
    s = mQsl[bb]
    treq = mQsl[bb + 1] - s
    c0 = bc * CHUNK  # first token of this chunk within the request
    slot = mSlot[bb].to(cutlass.Int64)
    if d0 < DIM and c0 < treq and slot >= 0 and slot < SLOTS:
        mss = mState[slot, None, None]  # (dim, K-1) at the 64-bit slot offset
        # Taps and C_gate stay in their storage dtype until used: widening is exact,
        # and the narrow copies halve the registers VEC channels need.
        wv = cute.make_rmem_tensor(K * VEC, mW.element_type)
        bias = cute.make_rmem_tensor(VEC, cutlass.Float32)
        for v in cutlass.range_constexpr(VEC):
            bias[v] = mBias[d0 + v].to(cutlass.Float32)
            for k in cutlass.range_constexpr(K):
                wv[k * VEC + v] = mW[d0 + v, k]
        fb = cute.make_rmem_tensor(VEC, mProj.element_type)
        fc = cute.make_rmem_tensor(VEC, mProj.element_type)
        fx = cute.make_rmem_tensor(VEC, mProj.element_type)
        win = cute.make_rmem_tensor((K - 1) * VEC, cutlass.Float32)
        has_init = mHasInit[bb].to(cutlass.Int32)
        for j in cutlass.range_constexpr(K - 1):
            r = c0 - (K - 1) + j  # req-token index for window slot j (oldest first)
            if r >= 0:
                _load_gates(mProj, s + r, vi, DIM, VEC, fb, None, fx)
                for v in cutlass.range_constexpr(VEC):
                    win[j * VEC + v] = fb[v].to(cutlass.Float32) * fx[v].to(
                        cutlass.Float32
                    )
            else:
                for v in cutlass.range_constexpr(VEC):
                    win[j * VEC + v] = cutlass.Float32(0.0)
                if has_init != 0:
                    for v in cutlass.range_constexpr(VEC):
                        win[j * VEC + v] = mss[d0 + v, (K - 1) + r].to(cutlass.Float32)
        cend = c0 + CHUNK
        if cend > treq:
            cend = treq
        fo = cute.make_rmem_tensor(VEC, mOut.element_type)
        bxs = cute.make_rmem_tensor(UNROLL * VEC, cutlass.Float32)
        cgs = cute.make_rmem_tensor(UNROLL * VEC, mProj.element_type)
        t = c0
        while t < cend:
            # Issue the loads of up to UNROLL tokens before their stores: the compiler
            # must assume the output may alias mProj.
            n = cend - t
            if n > UNROLL:
                n = UNROLL
            for u in cutlass.range_constexpr(UNROLL):
                if u < n:
                    _load_gates(mProj, s + t + u, vi, DIM, VEC, fb, fc, fx)
                    for v in cutlass.range_constexpr(VEC):
                        bxs[u * VEC + v] = fb[v].to(cutlass.Float32) * fx[v].to(
                            cutlass.Float32
                        )
                        cgs[u * VEC + v] = fc[v]
            for u in cutlass.range_constexpr(UNROLL):
                if u < n:
                    for v in cutlass.range_constexpr(VEC):
                        acc = bias[v]
                        for j in cutlass.range_constexpr(K - 1):
                            acc = acc + win[j * VEC + v] * wv[j * VEC + v].to(
                                cutlass.Float32
                            )
                        acc = acc + bxs[u * VEC + v] * wv[(K - 1) * VEC + v].to(
                            cutlass.Float32
                        )
                        fo[v] = (acc * cgs[u * VEC + v].to(cutlass.Float32)).to(
                            mOut.element_type
                        )
                        for j in cutlass.range_constexpr(K - 2):
                            win[j * VEC + v] = win[(j + 1) * VEC + v]
                        win[(K - 2) * VEC + v] = bxs[u * VEC + v]
                    cute.local_tile(mOut[s + t + u, None], (VEC,), (vi,)).store(
                        fo.load()
                    )
            t = t + n
        if bc == 0:
            if cend == treq:
                for j in cutlass.range_constexpr(K - 1):
                    for v in cutlass.range_constexpr(VEC):
                        mss[d0 + v, j] = win[j * VEC + v].to(mState.element_type)
            else:
                # A multi-chunk request is longer than the window: its last K-1 tokens
                # are the new state, written after this CTA read the old one.
                for j in cutlass.range_constexpr(K - 1):
                    _load_gates(
                        mProj, s + treq - (K - 1) + j, vi, DIM, VEC, fb, None, fx
                    )
                    for v in cutlass.range_constexpr(VEC):
                        mss[d0 + v, j] = (
                            fb[v].to(cutlass.Float32) * fx[v].to(cutlass.Float32)
                        ).to(mState.element_type)
    cute.arch.griddepcontrol_launch_dependents()


def _load_gates(mProj, row, vi, DIM, VEC, fb, fc, fx):
    # One vector load per gate of token `row`; channel group vi of each dim-wide part.
    mRow = mProj[row, None]
    fb.store(cute.local_tile(mRow, (VEC,), (vi,)).load())
    if fc is not None:
        fc.store(cute.local_tile(mRow, (VEC,), (DIM // VEC + vi,)).load())
    fx.store(cute.local_tile(mRow, (VEC,), (2 * DIM // VEC + vi,)).load())


@cute.jit
def _prefill_host(
    mProj,
    mW,
    mBias,
    mOut,
    mState,
    mQsl,
    mSlot,
    mHasInit,
    n_chunks: cutlass.Int32,
    B: cutlass.Int32,
    DIM: cutlass.Constexpr,
    SLOTS: cutlass.Constexpr,
    K: cutlass.Constexpr,
    CHUNK: cutlass.Constexpr,
    VEC: cutlass.Constexpr,
    THREADS: cutlass.Constexpr,
    UNROLL: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    grid_d = (DIM + THREADS * VEC - 1) // (THREADS * VEC)
    _prefill_kernel(
        mProj,
        mW,
        mBias,
        mOut,
        mState,
        mQsl,
        mSlot,
        mHasInit,
        DIM,
        SLOTS,
        K,
        CHUNK,
        VEC,
        THREADS,
        UNROLL,
    ).launch(
        grid=[grid_d, n_chunks, B], block=[THREADS, 1, 1], stream=stream, use_pdl=True
    )


_sm_count_cache: dict = {}
# Token chunks the auto pick chooses from, smallest first.
_AUTO_CHUNKS = (16, 32, 64, 128)


def _pick_chunk(total_tokens, dim, block_d, device):
    # Largest chunk whose grid still gives >= 3 CTAs per SM by total tokens (varlen
    # grids are sized by max_seq_len, but the CTAs past a short request exit at once).
    # Measured on B300 with LFM3-1.7B dims; re-tune when the kernel changes.
    sms = _sm_count_cache.get(device)
    if sms is None:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        _sm_count_cache[device] = sms
    d_tiles = (dim + block_d - 1) // block_d
    for chunk in reversed(_AUTO_CHUNKS[1:]):
        if d_tiles * ((total_tokens + chunk - 1) // chunk) >= 3 * sms:
            return chunk
    return _AUTO_CHUNKS[0]


def _vec_width(dim, dtype):
    # Channels per thread: one 8-byte vector per gate load when dim allows it. Measured
    # on B300: 16-byte vectors cost more in registers (occupancy) than they save.
    vec = 8 // dtype.itemsize
    while dim % vec:
        vec //= 2
    return vec


# Base-pointer alignment the proj / out descriptors promise to the vector loads.
_PROJ_ALIGN = 16


def _layout_key(t):
    # A static descriptor compiles in its tensor's dtype, shape and strides.
    return (t.dtype, tuple(t.shape), tuple(t.stride()))


def _token_dynamic(t, align):
    # Descriptor for compiling: only the leading (token / request) mode is dynamic, so
    # the row stride of a (T, n) tensor stays a compile-time constant. The TVM-FFI call
    # rejects a non-compact or misaligned argument at every launch.
    return from_dlpack(
        t.detach(), assumed_align=align, enable_tvm_ffi=True
    ).mark_compact_shape_dynamic(mode=0, stride_order=tuple(range(t.dim())))


def _compile_prefill(
    key,
    chunk,
    proj,
    weight,
    bias_t,
    out,
    conv_state,
    query_start_loc,
    slot_idx,
    has_initial_state,
    n_chunks,
    B,
    dim,
    slots,
    K,
    vec,
    block_d,
    unroll,
):
    return _compiled(
        key,
        _prefill_host,
        _token_dynamic(proj, _PROJ_ALIGN),
        from_dlpack(weight.detach(), enable_tvm_ffi=True),
        from_dlpack(bias_t.detach(), enable_tvm_ffi=True),
        _token_dynamic(out, _PROJ_ALIGN),
        from_dlpack(conv_state.detach(), enable_tvm_ffi=True),
        _token_dynamic(query_start_loc, query_start_loc.element_size()),
        _token_dynamic(slot_idx, slot_idx.element_size()),
        _token_dynamic(has_initial_state, has_initial_state.element_size()),
        n_chunks,
        B,
        dim,
        slots,
        K,
        chunk,
        vec,
        block_d // vec,
        unroll,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
    )


def gated_causal_conv1d_prefill(
    proj,
    conv_state,
    weight,
    bias,
    query_start_loc,
    slot_idx,
    has_initial_state,
    chunk=None,
    block_d=512,
    max_seq_len: int | None = None,
    unroll=4,
):
    """C-gated depthwise conv prefill (varlen, token-major).

    Args:
        proj: (T_total, 3*dim) packed in_proj output [B_gate | C_gate | x], contiguous
            and 16-byte aligned.
        conv_state: (slots, dim, K-1) per-request rolling Bx window, mutated in place.
        weight: (dim, K) conv taps.
        bias: (dim,) conv bias, or None (conv_bias=False checkpoints).
        query_start_loc: (B+1,) cumulative token offsets [0, t0, t0+t1, ...].
        slot_idx: (B,) state-slot index per request.
        has_initial_state: (B,) nonzero if conv_state holds a real prefix (chunked
            prefill).
        chunk: tokens streamed per block along the token axis, at least K-1; None
            picks it from the token count (`_pick_chunk`).
        block_d: channels per block (d-tile); each thread owns an 8-byte vector of them.
        max_seq_len: longest request length; defaults to the total token count.
        unroll: tokens whose loads are issued together before their stores.

    Returns:
        (T_total, dim) the C_gate-gated conv output. Bx=B_gate*x and the C_gate output
        gate are fused into the kernel.
    """
    T = proj.shape[0]
    dim = weight.shape[0]
    K = weight.shape[-1]
    B = query_start_loc.shape[0] - 1
    slots = conv_state.shape[0]
    out = proj.new_empty(T, dim)
    if unroll < 1:
        raise ValueError(f"unroll must be positive, got {unroll}")
    # Chunk 0 must be the only reader of the initial state and the window of a
    # multi-chunk request must lie inside it, so chunks span at least K-1 tokens.
    min_chunk = max(K - 1, 1)
    if chunk is not None and chunk < min_chunk:
        raise ValueError(f"chunk must be at least {min_chunk} for K={K}, got {chunk}")
    if T == 0:
        return out
    vec = _vec_width(dim, proj.dtype)
    if block_d % vec:
        raise ValueError(f"block_d={block_d} is not a multiple of {vec} channels")
    max_len = T if max_seq_len is None else max_seq_len
    auto_chunk = chunk is None
    if auto_chunk:
        chunk = max(
            _pick_chunk(total_tokens=T, dim=dim, block_d=block_d, device=proj.device),
            min_chunk,
        )
    n_chunks = (max_len + chunk - 1) // chunk
    bias_t = bias if bias is not None else _zero_bias(dim, proj.device, proj.dtype)
    layout = (
        block_d,
        unroll,
        proj.dtype,
        query_start_loc.dtype,
        slot_idx.dtype,
        has_initial_state.dtype,
        _layout_key(weight),
        _layout_key(bias_t),
        _layout_key(conv_state),
    )
    key = ("prefill", chunk) + layout
    kernel = _compiled_kernels.get(key)
    if kernel is None:
        # The auto chunk follows the token count, so compile every auto choice for this
        # layout on the first call (the server warmup) instead of when a new prefill size
        # first shows up while serving.
        chunks = (
            sorted({max(c, min_chunk) for c in _AUTO_CHUNKS}) if auto_chunk else [chunk]
        )
        for c in chunks:
            if ("prefill", c) + layout in _compiled_kernels:
                continue
            _compile_prefill(
                ("prefill", c) + layout,
                c,
                proj,
                weight,
                bias_t,
                out,
                conv_state,
                query_start_loc,
                slot_idx,
                has_initial_state,
                n_chunks,
                B,
                dim,
                slots,
                K,
                vec,
                block_d,
                unroll,
            )
        kernel = _compiled_kernels[key]
    kernel(
        proj,
        weight,
        bias_t,
        out,
        conv_state,
        query_start_loc,
        slot_idx,
        has_initial_state,
        n_chunks,
        B,
    )
    return out
