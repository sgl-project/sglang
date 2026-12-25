"""Pack Householder-major GDP inputs for the FlashInfer and FLA kernels."""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl


@triton.jit
def _fused_gdp_decode_prep_kernel(
    X,
    A,
    B,
    W,
    State,
    Slots,
    Window,
    WindowRows,
    Upper,
    Log,
    Dt,
    Q,
    K,
    V,
    Decay,
    Beta,
    stride_x,
    stride_a,
    stride_b,
    ss,
    sc,
    st,
    ws,
    wt,
    wc,
    ww,
    V_DIM: tl.constexpr,
    K_DIM: tl.constexpr,
    Q_DIM: tl.constexpr,
    H: tl.constexpr,
    N: tl.constexpr,
    STEPS: tl.constexpr,
    PREFILL: tl.constexpr,
    DEDUP: tl.constexpr,
    BLOCK: tl.constexpr,
    GATES: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    seq = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    dim: tl.constexpr = V_DIM + K_DIM + Q_DIM
    if block == tl.cdiv(dim, BLOCK):
        h = tl.arange(0, GATES)
        for step in tl.static_range(STEPS):
            row = seq * STEPS + step
            a = tl.load(A + row * stride_a + h, h < H, 0.0)
            b = tl.load(B + row * stride_b + h, h < N * H, 0.0)
            if Upper is not None:
                a = tl.minimum(a.to(tl.float32), tl.load(Upper + h, h < H, 0.0)).to(
                    A.dtype.element_ty
                )
            # Cake decode applies L2 normalization and both gates internally.
            if PREFILL:
                x = a.to(tl.float32) + tl.load(Dt + h, h < H, 0.0).to(tl.float32)
                softplus = tl.maximum(x, 0.0) + tl.extra.cuda.libdevice.log1p(
                    tl.exp(-tl.abs(x))
                )
                decay = tl.exp(
                    -tl.exp(tl.load(Log + h, h < H, 0.0).to(tl.float32)) * softplus
                )
                beta = tl.sigmoid(b.to(tl.float32))
            else:
                decay = a
                beta = b
            tl.store(Decay + row * H + h, decay, h < H)
            tl.store(Beta + row * N * H + h, beta, h < N * H)
        return

    c = block * BLOCK + tl.arange(0, BLOCK)
    valid = c < dim
    if not PREFILL:
        slot = tl.load(Slots + seq).to(tl.int64)
        valid = c < tl.where(slot >= 0, dim, 0)
        state = State + slot * ss + c * sc
        s0 = tl.load(state, valid, 0.0)
        s1 = tl.load(state + st, valid, 0.0)
        s2 = tl.load(state + 2 * st, valid, 0.0)
        w = tl.load(W + c[:, None] * 4 + tl.arange(0, 4)[None, :], valid[:, None], 0.0)
        even, odd = tl.split(tl.reshape(w, (BLOCK, 2, 2)))
        w0, w2 = tl.split(even)
        w1, w3 = tl.split(odd)
        if Window is not None:
            base = Window + tl.load(WindowRows + seq).to(tl.int64) * ws + c * wc
            if DEDUP:
                tl.store(base, s1, valid)
                tl.store(base + ww, s2, valid)
    for step in tl.static_range(STEPS):
        row = seq * STEPS + step
        x = tl.load(X + row * stride_x + c, valid, 0.0)
        if not PREFILL:
            # Match causal_conv1d_update: round each product in the operand
            # dtype before accumulating in FP32, including every verify step.
            acc = (s0 * w0).to(tl.float32)
            acc += s1 * w1
            acc += s2 * w2
            acc += x * w3
            s0, s1, s2 = s1, s2, x.to(State.dtype.element_ty)
            x = acc / (1 + tl.exp(-acc))
            if Window is not None:
                if not DEDUP:
                    tl.store(base + step * wt, s0, valid)
                    tl.store(base + step * wt + ww, s1, valid)
                tl.store(base + step * wt + 2 * ww, s2, valid)
        tl.store(V + row * V_DIM + c, x, c < V_DIM)
        tl.store(K + row * K_DIM + c - V_DIM, x, (c >= V_DIM) & (c < V_DIM + K_DIM))
        tl.store(
            Q + row * Q_DIM + c - V_DIM - K_DIM, x, (c >= V_DIM + K_DIM) & (c < dim)
        )
    if not PREFILL:
        tl.store(state, s0, valid)
        tl.store(state + st, s1, valid)
        tl.store(state + 2 * st, s2, valid)


def prepare_gdp(
    layer,
    mixed,
    a,
    b,
    n,
    *,
    state=None,
    slots=None,
    steps=1,
    window=None,
    window_rows=None,
):
    """Prefill packs a strided conv result. Decode and verify also advance the width-4 conv."""
    tokens = mixed.shape[0]
    heads = layer.num_v_heads
    q = mixed.new_empty((tokens, heads, layer.head_k_dim))
    k = mixed.new_empty((tokens, n, heads, layer.head_k_dim))
    v = mixed.new_empty((tokens, n, heads, layer.head_v_dim))
    prefill = state is None
    decay = torch.empty_like(
        a,
        dtype=torch.float32 if prefill else a.dtype,
        memory_format=torch.contiguous_format,
    )
    beta = torch.empty_like(
        b,
        dtype=torch.float32 if prefill else b.dtype,
        memory_format=torch.contiguous_format,
    )
    if tokens:
        assert tokens % steps == 0 and mixed.stride(1) == 1
        block = 256
        _fused_gdp_decode_prep_kernel[
            (tokens // steps, triton.cdiv(mixed.shape[1], block) + 1)
        ](
            mixed,
            a,
            b,
            layer.conv_weights,
            state,
            slots,
            window,
            window_rows,
            layer.decay_upper,
            layer.A_log,
            layer.dt_bias,
            q,
            k,
            v,
            decay,
            beta,
            mixed.stride(0),
            a.stride(0),
            b.stride(0),
            *(state.stride() if state is not None else (0, 0, 0)),
            *(window.stride() if window is not None else (0, 0, 0, 0)),
            n * heads * layer.head_v_dim,
            n * heads * layer.head_k_dim,
            heads * layer.head_k_dim,
            heads,
            n,
            steps,
            prefill,
            window is not None and window.stride(1) == window.stride(3),
            block,
            triton.next_power_of_2(n * heads),
            **({"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}),
        )
    return q, k, v, decay, beta.view(-1, heads) if prefill else beta


@triton.jit
def _seed_gdp_verify(
    State,
    Scratch,
    Slots,
    Rows,
    Initial,
    Dest,
    stride_state,
    stride_scratch,
    SIZE: tl.constexpr,
    STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
    WRITE_INDICES: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    slot = tl.load(Slots + row).to(tl.int64)
    base = tl.load(Rows + row).to(tl.int64) * STEPS
    offsets = tile * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(
        State + tl.maximum(slot, 0) * stride_state + offsets, offsets < SIZE, 0
    )
    tl.store(Scratch + base * stride_scratch + offsets, values, offsets < SIZE)
    if WRITE_INDICES and tile == 0:
        tl.store(Initial + row, tl.where(slot >= 0, base, -1))
        for step in tl.static_range(STEPS):
            tl.store(Dest + row * STEPS + step, base + step)


def seed_gdp_verify(
    states, scratch, slots, rows, steps, initial=None, dest=None
):
    """Copy live states directly to step zero and optionally build Cake's per-token indices."""
    batch = slots.numel()
    write_indices = initial is None or dest is None
    if write_indices:
        initial = slots.new_empty(batch, dtype=torch.int32)
        dest = slots.new_empty((batch, steps), dtype=torch.int32)
    size = states[0].numel()
    block = 1024
    _seed_gdp_verify[(batch, triton.cdiv(size, block))](
        states,
        scratch,
        slots,
        rows,
        initial,
        dest,
        states.stride(0),
        scratch.stride(0),
        size,
        steps,
        block,
        write_indices,
    )
    return initial, dest
