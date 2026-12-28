# SPDX-License-Identifier: Apache-2.0
"""Fixed-width DFlash tree verification for Ascend GDN.

Node 0 consumes the current token using the persistent prefix. Each subsequent
node names an earlier node in its request. Verification only writes scratch
storage. A zero node count marks a padded graph row.
"""

import torch
import triton
import triton.language as tl

from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.speculative.dflash_tree_commit import _restore_raw_window


@triton.jit
def _tree_conv(
    X,
    Weight,
    Bias,
    Prefix,
    Windows,
    Slots,
    Parents,
    Counts,
    Out,
    PREFIX_STRIDE,
    X_STRIDE,
    N: tl.constexpr,
    C: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
    RAW: tl.constexpr,
    PLANAR: tl.constexpr,
):
    token = tl.program_id(0)
    row = token // N
    node = token % N
    count = tl.load(Counts + row)
    slot = tl.load(Slots + row).to(tl.int64)
    tile = tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    c = tile * BLOCK + lane
    mask = c < C
    if PLANAR:
        # One tile per Q/K row and three per V row. Emit [Q_all,K_all,V_all]
        # so normalization and recurrence can consume contiguous views.
        tokens = tl.num_programs(0)
        offset = tl.where(
            tile < 2, tile * tokens + token, 2 * tokens + 3 * token + tile - 2
        )
        dst = Out + offset * BLOCK + lane
    else:
        dst = Out + token * C + c
    if (count > 0) & (node <= count) & (slot >= 0):
        acc = tl.full((BLOCK,), 0.0, tl.float32)
        if Bias is not None:
            acc += tl.load(Bias + c, mask, 0).to(tl.float32)
        # Negative ancestor IDs index the prefix backwards from its newest tap.
        ancestor = node
        for lag in tl.static_range(W + 1):
            x = tl.load(
                X + (row * N + ancestor) * X_STRIDE + c, mask & (ancestor >= 0), 0
            )
            old = tl.load(
                Prefix + slot * PREFIX_STRIDE + (W + ancestor) * C + c,
                mask & (ancestor < 0),
                0,
            )
            tap = tl.where(ancestor >= 0, x.to(tl.float32), old.to(tl.float32))
            weight = tl.load(Weight + (W - lag) * C + c, mask, 0)
            acc += tap * weight.to(tl.float32)
            if lag < W:
                if RAW:
                    if lag == 0:
                        # Reuse the first C contiguous elements of each node.
                        tl.store(Windows + token.to(tl.int64) * C * W + c, x, mask)
                else:
                    offset = (token.to(tl.int64) * C + c) * W + W - lag - 1
                    tl.store(Windows + offset, tap, mask)
                parent = tl.load(
                    Parents + row * (N - 1) + ancestor - 1, ancestor > 0, -1
                )
                ancestor = tl.where(ancestor > 0, parent, ancestor - 1)
        tl.store(dst, acc * tl.sigmoid(acc), mask)
    else:
        tl.store(dst, 0.0, mask)


def tree_conv(
    x, weight_t, bias, conv, windows, slots, parents, counts, *, raw=False, split=None
):
    rows, budget = parents.shape
    width, channels = weight_t.shape
    history = width - 1
    assert x.shape[0] >= rows * (budget + 1) and x.stride(1) == 1
    assert windows.shape[0] >= rows and windows.shape[1:] == (
        budget + 1,
        channels,
        history,
    )
    assert windows.is_contiguous() and weight_t.is_contiguous()
    # Ascend extends the persistent window for linear speculative rollback.
    # Prefill and commit keep the latest history in its trailing positions.
    prefix = conv[:, -history:, :]
    tokens = rows * (budget + 1)
    out = x.new_empty((tokens, channels))
    # A5 can process the four taps in larger tiles for this BF16 layout.
    block = 512
    if (
        (channels, history) == (10240, 3)
        and bias is None
        and x.dtype == weight_t.dtype == windows.dtype == conv.dtype == torch.bfloat16
        and is_npu_arch35()
    ):
        block = 2048
    planar = block == 2048 and split == (2048, 2048, 6144)
    _tree_conv[(out.shape[0], triton.cdiv(channels, block))](
        x,
        weight_t,
        bias,
        prefix,
        windows,
        slots,
        parents,
        counts,
        out,
        prefix.stride(0),
        x.stride(0),
        budget + 1,
        channels,
        history,
        block,
        raw,
        planar,
    )
    if planar:
        parts = out.view(-1).split([tokens * size for size in split])
        return tuple(part.view(tokens, size) for part, size in zip(parts, split))
    if split is not None:
        return out.split(split, dim=-1)
    return out


@triton.jit
def _must_save(children, node):
    # Best-first prepends each new child. The list head is therefore the
    # largest child ID, including parents with just one non-adjacent child.
    return (node % 3 == 2) | (tl.load(children + node) > node + 1)


def use_sparse_tree(states, prefix):
    """Use identical eligibility checks for per-layer verify and global commit."""
    return (
        states is not None
        and states.shape[-4] in (8, 9, 16)
        and states.shape[-3:] == (48, 128, 128)
        and states.dtype == prefix.dtype == torch.bfloat16
        and states.is_contiguous()
        and prefix.is_contiguous()
        and is_npu_arch35()
    )


@triton.jit
def _tree_recurrent(
    Q,
    K,
    V,
    G,
    Beta,
    Prefix,
    States,
    Slots,
    Parents,
    Counts,
    Out,
    SCALE,
    N: tl.constexpr,
    NK: tl.constexpr,
    NV: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    REUSE_BF16: tl.constexpr = False,
    Children=None,
    Factors=None,
):
    row = tl.program_id(2)
    head = tl.program_id(1)
    count = tl.load(Counts + row)
    slot = tl.load(Slots + row).to(tl.int64)
    if (count > 0) & (slot >= 0):
        k = tl.arange(0, BK)
        v = tl.program_id(0) * BV + tl.arange(0, BV)
        mask = (v[:, None] < DV) & (k[None, :] < DK)
        plane = (head * DV + v[:, None]) * DK + k[None, :]
        stride = NV * DV * DK
        base = row.to(tl.int64) * N
        state = tl.load(Prefix + slot * stride + plane, mask, 0).to(tl.float32)
        for node in range(count + 1):
            # Each program owns the same (head, V tile) for the entire tree.
            if node > 0:
                parent = tl.load(Parents + row * (N - 1) + node - 1)
                if REUSE_BF16 and parent == node - 1:
                    # Match the snapshot read by siblings, including BF16 rounding.
                    state = state.to(tl.bfloat16).to(tl.float32)
                else:
                    tl.debug_barrier()
                    state = tl.load(
                        States + (base + parent) * stride + plane, mask, 0
                    ).to(tl.float32)
            token = base + node
            qk = (token * NK + head // (NV // NK)) * DK + k
            vh = token * NV + head
            query = tl.load(Q + qk, k < DK, 0).to(tl.float32) * SCALE
            key = tl.load(K + qk, k < DK, 0).to(tl.float32)
            value = tl.load(V + vh * DV + v, v < DV, 0).to(tl.float32)
            decay = tl.exp(tl.load(G + vh).to(tl.float32))
            state *= decay
            delta = (value - tl.sum(state * key[None, :], 1)) * tl.load(Beta + vh).to(
                tl.float32
            )
            state += delta[:, None] * key[None, :]
            if Children is None:
                tl.store(States + token * stride + plane, state, mask)
            else:
                if _must_save(Children + base, node):
                    tl.store(States + token * stride + plane, state, mask)
                else:
                    # Alias this skipped BF16 node as FP32. The first V tile
                    # owns the shared K and decay. Every tile owns its delta.
                    ptr = Factors + vh * (DV * DK // 2)
                    if tl.program_id(0) == 0:
                        tl.store(ptr + k, key)
                        tl.store(ptr + DK + DV, decay)
                    tl.store(ptr + DK + v, delta)
            tl.store(Out + vh * DV + v, tl.sum(state * query[None, :], 1), v < DV)


def tree_recurrent(
    q,
    k,
    v,
    g,
    beta,
    prefix,
    states,
    slots,
    parents,
    counts,
    padded_tokens,
    *,
    first_child=None,
):
    rows, budget = parents.shape
    tokens, nk, dk = k.shape
    _, nv, dv = v.shape
    assert tokens == rows * (budget + 1) and nv % nk == 0
    assert states.shape[0] >= rows and states.shape[1:] == (budget + 1, nv, dv, dk)
    assert prefix.shape[1:] == (nv, dv, dk)
    assert states.is_contiguous() and prefix.is_contiguous()
    out = v.new_zeros((padded_tokens, nv, dv))
    # On A5, wider V tiles reduce the number of programs rereading Q/K.
    # Keep more programs in flight for a single row and the smaller tile
    # for uncalibrated shapes, storage types and architectures.
    bv = 16
    reuse_bf16 = (
        (nk, nv, dk, dv) == (16, 48, 128, 128)
        and states.dtype == prefix.dtype == v.dtype == torch.bfloat16
        and is_npu_arch35()
    )
    if reuse_bf16:
        bv = 32 if rows == 1 else 64
    if first_child is not None:
        assert use_sparse_tree(states, prefix) and first_child.is_contiguous()
        assert first_child.shape == (rows, budget + 1)
        # The short replay requires the same rounded parent as a dense reload.
        reuse_bf16 = True
    _tree_recurrent[(triton.cdiv(dv, bv), nv, rows)](
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g.contiguous(),
        beta.contiguous(),
        prefix,
        states,
        slots,
        parents,
        counts,
        out,
        dk**-0.5,
        budget + 1,
        nk,
        nv,
        dk,
        dv,
        triton.next_power_of_2(dk),
        bv,
        REUSE_BF16=reuse_bf16,
        Children=first_child,
        Factors=states.view(torch.float32) if first_child is not None else None,
    )
    return out


@triton.jit
def _commit_windows(
    Dst,
    Src,
    Slots,
    Nodes,
    Path,
    Working,
    DST_LAYER,
    DST_SLOT,
    SRC_LAYER,
    N: tl.constexpr,
    C: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    layer = tl.program_id(1).to(tl.int64)
    slot = tl.load(Slots + row).to(tl.int64)
    # Raw windows are selected by a logical path offset, dense ones by node.
    index = tl.load(Nodes + row)
    if (slot >= 0) & (index >= 0) & (index < N):
        c = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
        dst = Dst + layer * DST_LAYER + slot * DST_SLOT
        if Path is not None:
            work = tl.load(Working + row).to(tl.int64)
            if (work >= 0) & (index < WIDTH):
                _restore_raw_window(
                    dst,
                    Dst + layer * DST_LAYER + work * DST_SLOT,
                    Src + layer * SRC_LAYER + row.to(tl.int64) * N * C * W,
                    Path + row * WIDTH,
                    index,
                    c,
                    C,
                    W,
                )
        else:
            src = Src + layer * SRC_LAYER + (row.to(tl.int64) * N + index) * C * W
            for i in tl.static_range(W):
                value = tl.load(src + c * W + i, c < C, 0)
                tl.store(dst + i * C + c, value, c < C)


def commit_tree_windows(conv, windows, slots, nodes, *, raw_path=None):
    """Copy by node ID, or by logical step for a raw (path, working slots) pair."""
    if not nodes.numel():
        return
    layers, _, n, channels, history = windows.shape
    dst = conv[:, :, -history:, :]
    path, working = raw_path or (None, None)
    _commit_windows[(nodes.numel(), layers, triton.cdiv(channels, 512))](
        dst,
        windows,
        slots.contiguous(),
        nodes.contiguous(),
        path.contiguous() if path is not None else None,
        working.contiguous() if working is not None else None,
        dst.stride(0),
        dst.stride(1),
        windows.stride(0),
        n,
        channels,
        history,
        512,
        path.shape[1] if path is not None else n,
    )


@triton.jit
def _plan_replay(Path, Children, Steps, Plan, N: tl.constexpr):
    row = tl.program_id(0)
    step = tl.load(Steps + row).to(tl.int32)
    path = Path + row * N
    children = Children + row * N
    # Encode the nearest snapshot (-1 for prefix) and two optional updates.
    node = tl.load(path + step, (step >= 0) & (step < N), other=0).to(tl.int32)
    for i in tl.static_range(2):
        update = (
            (step >= 0) & (node >= 0) & (~_must_save(children, tl.maximum(node, 0)))
        )
        tl.store(Plan + row * 3 + 2 - i, tl.where(update, node, -1))
        step -= update.to(tl.int32)
        parent = tl.load(path + step, (step >= 0) & (step < N), other=-1).to(tl.int32)
        node = tl.where(update, parent, node)
    tl.store(Plan + row * 3, node)


@triton.jit
def _commit_sparse(
    States,
    Factors,
    Prefix,
    Working,
    Dest,
    Plan,
    Steps,
    ROWS: tl.constexpr,
    SLOTS: tl.constexpr,
    N: tl.constexpr,
):
    row = tl.program_id(1)
    layer = (tl.program_id(2) // 48).to(tl.int64)
    head = tl.program_id(2) % 48
    dst = tl.load(Dest + row).to(tl.int64)
    work = tl.load(Working + row).to(tl.int64)
    step = tl.load(Steps + row)
    if (dst >= 0) & (work >= 0) & (step >= 0) & (step < N):
        k = tl.arange(0, 128)
        v = tl.program_id(0) * 64 + tl.arange(0, 64)
        plane = (head * 128 + v[:, None]) * 128 + k[None, :]
        stride = 48 * 128 * 128
        base = (layer * ROWS + row) * N
        node = tl.load(Plan + row * 3)
        if node >= 0:
            state = tl.load(States + (base + node) * stride + plane).to(tl.float32)
        else:
            state = tl.load(Prefix + (layer * SLOTS + work) * stride + plane).to(
                tl.float32
            )
        for i in tl.static_range(2):
            target = tl.load(Plan + row * 3 + 1 + i)
            if target >= 0:
                ptr = Factors + ((base + target) * 48 + head) * 8192
                key = tl.load(ptr + k)
                delta = tl.load(ptr + 128 + v)
                decay = tl.load(ptr + 256)
                state = state * decay + delta[:, None] * key[None, :]
                state = state.to(tl.bfloat16).to(tl.float32)
        tl.store(Prefix + (layer * SLOTS + dst) * stride + plane, state)


def commit_sparse_tree(cache, working, track, path, children, last, checkpoint):
    """Recover selected states without writing a dense snapshot for every node."""
    states, prefix = cache.intermediate_ssm, cache.temporal
    layers, rows, n = states.shape[:3]
    bs = path.shape[0]
    if not bs:
        return
    assert use_sparse_tree(states, prefix)
    assert path.shape == children.shape == (bs, n)
    assert (track is None) == (checkpoint is None)
    assert path.is_contiguous() and children.is_contiguous()
    working = working[:bs].contiguous()
    plan = path.new_empty((bs, 3), dtype=torch.int32)

    def restore(dest, steps):
        dest = dest[:bs].contiguous()
        steps = steps[:bs].contiguous()
        _plan_replay[(bs,)](path, children, steps, plan, n)
        _commit_sparse[(2, bs, layers * 48)](
            states,
            states.view(torch.float32),
            prefix,
            working,
            dest,
            plan,
            steps,
            rows,
            prefix.shape[1],
            n,
        )
        commit_tree_windows(
            cache.conv[0],
            cache.intermediate_conv_window[0],
            dest,
            steps,
            raw_path=(path, working),
        )

    if track is not None:
        restore(track, checkpoint)
    restore(working, last)
