# SPDX-License-Identifier: Apache-2.0
"""SM120 GDN tree verify for BF16 QKV, FP32 state and 128-wide heads.

The convolution emits one topologically ordered parent table per forward.
Visit small subtrees first. The last child can overwrite its parent's state,
and a leaf only needs a readout. Each warp holds two or three live state tiles
and writes replay records in the original node order. The commit fold then
reads only the path selected by the sampler.

The plan is private to this forward. Each int32 packs a node id (bits 0-3),
a read slot (4-5) and a write slot (6-7, 3 discards the update).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _gdn_tree_order_kernel(
    parents,
    order,
    stride_seq,
    stride_tok,
    T: tl.constexpr,
    W: tl.constexpr,
    JUMPS: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, W)
    live = i < T
    p = tl.load(parents + n * stride_seq + i * stride_tok, mask=live, other=0).to(
        tl.int32
    )
    # Live trees have parent[i] < i except at the root. Padding may be stale.
    p = tl.where((p >= 0) & (p < i), p, 0)
    # Pointer doubling. Pack the jump target above the 16 ancestor bits.
    jump = p
    ancestors = (1 << i) | (1 << p)
    for _ in tl.static_range(JUMPS):
        packed = (jump << 16) | ancestors
        selected = tl.sum(
            tl.where(jump[:, None] == i[None, :], packed[None, :], 0), axis=1
        )
        jump = selected >> 16
        ancestors = ancestors | (selected & 65535)
    path = ((ancestors[:, None] & (1 << i)[None, :]) != 0) & live[:, None]
    size = tl.sum(path.to(tl.int32), axis=0)
    # Visit smaller sibling subtrees first, breaking ties by original id.
    # A preorder step skips the preceding sibling subtrees in their entirety.
    key = size * 16 + i
    sibling = (p[:, None] == p[None, :]) & (i[None, :] > 0) & live[None, :]
    before = sibling & (key[None, :] < key[:, None])
    after = sibling & (key[None, :] > key[:, None])
    nonlast = (tl.sum(after.to(tl.int32), axis=1) > 0) & (i > 0)
    skip = tl.sum(tl.where(before, size[None, :], 0), axis=1)
    step = tl.where(i == 0, 0, 1 + skip)
    rank = tl.sum(tl.where(path, step[None, :], 0), axis=1)
    # Last children reuse the parent slot. Leaves have no state to save.
    # Each non-last edge at least halves subtree size. A live third slot
    # needs 11 nodes (2 -> 5 -> 11), a fourth 23, outside the T <= 16 bound.
    depth = tl.sum((path & nonlast[None, :]).to(tl.int32), axis=1)
    read = depth - nonlast.to(tl.int32)
    write = tl.where(size > 1, depth, 3)
    tl.store(order + n * T + rank, i | (read << 4) | (write << 6), mask=live)


def _build_gdn_tree_order(parents: torch.Tensor) -> torch.Tensor:
    bs, T = parents.shape
    assert 1 <= T <= 16 and parents.dtype in (torch.int32, torch.int64)
    order = torch.empty((bs, T), device=parents.device, dtype=torch.int32)
    _gdn_tree_order_kernel[(bs,)](
        parents,
        order,
        parents.stride(0),
        parents.stride(1),
        T=T,
        W=8 if T <= 8 else 16,
        JUMPS=3 if T <= 8 else 4,
        num_warps=1,
    )
    return order


@triton.jit
def _gdn_tree_stack_kernel(
    Q,
    K,
    V,
    A,
    B,
    A_log,
    dt_bias,
    state,
    state_ids,
    ring_ids,
    order,
    out,
    rawv,
    rawk,
    ring_g,
    ring_beta,
    stride_q,
    stride_k,
    stride_v,
    stride_a,
    stride_b,
    stride_state,
    stride_rawv,
    stride_rawk,
    stride_g,
    stride_beta,
    T: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    BV: tl.constexpr,
    SCALE: tl.constexpr,
    RING_LEN: tl.constexpr,
    ROUND_BETA: tl.constexpr,
):
    tile = tl.program_id(0)
    n = tl.program_id(1).to(tl.int64)
    h = tl.program_id(2)
    kh = h // (HV // H)
    i = tl.arange(0, 128)
    j = tl.arange(0, BV) + tile * BV
    src = tl.load(state_ids + n).to(tl.int64)
    row = tl.load(ring_ids + n).to(tl.int64)
    if (src < 0) | (row < 0):
        for t in range(T):
            tl.store(out + ((n * T + t) * HV + h) * 128 + j, 0.0)
        return
    al = tl.load(A_log + h).to(tl.float32)
    dt = tl.load(dt_bias + h).to(tl.float32)
    s0 = tl.load(
        state + src * stride_state + (h * 128 + j[None, :]) * 128 + i[:, None]
    ).to(tl.float32)
    s1 = tl.zeros([128, BV], tl.float32)
    s2 = tl.zeros([128, BV], tl.float32)
    for z in range(T):
        code = tl.load(order + n * T + z)
        node = code & 15
        read = (code >> 4) & 3
        write = code >> 6
        tok = n * T + node
        q = tl.load(Q + tok * stride_q + kh * 128 + i).to(tl.float32)
        k = tl.load(K + tok * stride_k + kh * 128 + i).to(tl.float32)
        v = tl.load(V + tok * stride_v + h * 128 + j).to(tl.float32)
        x = tl.load(A + tok * stride_a + h).to(tl.float32) + dt
        b = tl.load(B + tok * stride_b + h).to(tl.float32)
        g = -tl.exp(al) * tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        beta = 1.0 / (1.0 + tl.exp(-b))

        if ROUND_BETA:
            beta = beta.to(B.dtype.element_ty).to(tl.float32)

        # Commit and tracking expect the original node ids, even for RL > T.
        slot = h * RING_LEN + node
        tl.store(rawv + row * stride_rawv + slot * 128 + j, v)
        if tile == 0:
            if h % (HV // H) == 0:
                k_slot = kh * RING_LEN + node
                tl.store(rawk + row * stride_rawk + k_slot * 128 + i, k)
            tl.store(ring_g + row * stride_g + slot, g)
            tl.store(ring_beta + row * stride_beta + slot, beta)

        # Keep the snapshot recurrence and the order of its FP32 operations.
        q *= 1.0 / tl.sqrt(tl.sum(q * q) + 1e-6)
        k *= 1.0 / tl.sqrt(tl.sum(k * k) + 1e-6)
        q = q * SCALE
        state_tile = tl.where(read == 0, s0, s1)
        if T > 10:
            state_tile = tl.where(read == 2, s2, state_tile)
        state_tile *= tl.exp(g)
        v -= tl.sum(state_tile * k[:, None], 0)
        v *= beta
        state_tile += k[:, None] * v[None, :]
        y = tl.sum(state_tile * q[:, None], 0)
        tl.store(out + (tok * HV + h) * 128 + j, y)
        s0 = tl.where(write == 0, state_tile, s0)
        s1 = tl.where(write == 1, state_tile, s1)
        if T > 10:
            s2 = tl.where(write == 2, state_tile, s2)


def _gdn_tree_stack_verify(
    *,
    A_log: torch.Tensor,
    a: torch.Tensor,  # [bs * T, HV]
    dt_bias: torch.Tensor,
    q: torch.Tensor,  # [1, bs * T, H, K]
    k: torch.Tensor,  # [1, bs * T, H, K]
    v: torch.Tensor,  # [1, bs * T, HV, V]
    b: torch.Tensor,  # [bs * T, HV]
    initial_state_source: torch.Tensor,  # [slots, HV, V, K], read only
    initial_state_indices: torch.Tensor,  # [bs]
    ring_indices: torch.Tensor,  # [bs]
    retrieve_parent_token: torch.Tensor,  # [bs, T]
    replayssm_rawv: torch.Tensor,  # [rows, HV, RL, V]
    replayssm_rawk: torch.Tensor,  # [rows, H, RL, K]
    replayssm_g: torch.Tensor,  # [rows, HV, RL]
    replayssm_beta: torch.Tensor,  # [rows, HV, RL]
    tree_order: torch.Tensor,
    round_beta_to_input_dtype: bool = False,
) -> torch.Tensor:
    _, T_all, H, K = k.shape
    HV, V = v.shape[2:]
    T = retrieve_parent_token.shape[1]
    bs = T_all // T
    assert T_all == bs * T, f"{T_all=} is not a multiple of the tree size {T}"
    ring_len = replayssm_rawv.shape[-2]
    assert ring_len >= T, f"{ring_len=} cannot hold a tree of {T} nodes"
    assert K == V == 128 and 1 <= T <= 16 and HV % H == 0
    assert retrieve_parent_token.shape == (bs, T)
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16
    assert initial_state_source.dtype == torch.float32
    assert initial_state_source.shape[1:] == (HV, V, K)
    assert initial_state_indices.numel() >= bs and ring_indices.numel() >= bs
    assert initial_state_indices.stride(0) == ring_indices.stride(0) == 1
    # The kernel uses stride(0) as the row pitch, so these must be layer views.
    rows = replayssm_rawv.shape[0]
    assert replayssm_rawv.shape == (rows, HV, ring_len, V)
    assert replayssm_rawk.shape == (rows, H, ring_len, K)
    assert replayssm_g.shape == replayssm_beta.shape == (rows, HV, ring_len)
    assert tree_order.shape == (bs, T) and tree_order.dtype == torch.int32
    assert tree_order.device == retrieve_parent_token.device == q.device
    assert tree_order.is_contiguous()
    o = q.new_empty(v.shape)
    BV = 8
    _gdn_tree_stack_kernel[(V // BV, bs, HV)](
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        initial_state_source,
        initial_state_indices,
        ring_indices,
        tree_order,
        o,
        replayssm_rawv,
        replayssm_rawk,
        replayssm_g,
        replayssm_beta,
        q.stride(1),
        k.stride(1),
        v.stride(1),
        a.stride(-2),
        b.stride(-2),
        initial_state_source.stride(0),
        replayssm_rawv.stride(0),
        replayssm_rawk.stride(0),
        replayssm_g.stride(0),
        replayssm_beta.stride(0),
        T=T,
        H=H,
        HV=HV,
        BV=BV,
        SCALE=K**-0.5,
        RING_LEN=ring_len,
        ROUND_BETA=round_beta_to_input_dtype,
        num_warps=1,
        num_stages=1,
    )
    return o
