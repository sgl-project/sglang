# SPDX-License-Identifier: Apache-2.0
"""Target-only DFlash MegaTree verification and accepted-path compaction."""

import msgspec
import torch
import triton
import triton.language as tl

from sglang.srt.speculative.dflash_tree_validation import validate_tree_sampling


def sample_tree_target(logits, info, positions, width, *, tp_group=None):
    """Sample unrestricted target rows after request-level admission checks."""
    if info.facts.all_greedy:
        result = logits.argmax(-1)
        if tp_group is not None and tp_group.world_size > 1:
            tp_group.broadcast(result, src=0)
        return result

    # A target draw at every parent suffices. Only the draw on the reached
    # branch is consumed, so draft probabilities never enter the distribution.
    # Bound temporary sampling tensors for large vocabularies.
    def expand(x):
        return x.reshape(-1).repeat_interleave(width)

    temperatures = expand(info.temperatures)
    top_k = expand(info.top_ks)
    seeds = expand(info.sampling_seeds) if info.sampling_seeds is not None else None
    chunk = max(1, (4 * 1024 * 1024) // logits.shape[-1])
    result = torch.empty(logits.shape[0], dtype=torch.int32, device=logits.device)
    for start in range(0, logits.shape[0], chunk):
        rows = slice(start, start + chunk)
        temp = temperatures[rows]
        greedy = (top_k[rows] == 1) | (temp == 0)
        scaled = logits[rows].float() / temp.masked_fill(greedy, 1.0)[:, None]
        # Seeded draws use the logical position, shared by sibling nodes.
        seed = None if seeds is None else seeds[rows]
        if seed is None:
            ids = torch.multinomial(scaled.softmax(-1), 1).flatten()
        else:
            from sglang.kernels.ops.sampling.murmur_hash import murmur_hash32

            # Match the sampler's seed/position/token key. Ascend supports
            # fp32 Gumbel arithmetic. Reinterpret unsigned bits before casting.
            cols = torch.arange(logits.shape[1], device=logits.device)
            bits = murmur_hash32(seed, positions[rows].contiguous(), cols).view(
                torch.int32
            )
            # Negative signed values encode the upper half of [0, 1).
            # log1p retains the upper tail where 1 + u rounds to 1 in fp32.
            u = bits.float().mul_(2.0**-32)
            log_u = torch.where(bits < 0, u.log1p(), u.clamp_min(2.0**-32).log())
            ids = (scaled - log_u.neg_().log_()).argmax(-1)
        if info.facts.any_greedy:
            ids = torch.where(greedy, logits[rows].argmax(-1), ids)
        result[rows] = ids
    # Rank-local RNG consumption can differ after graph warmup. All shards
    # must follow the same sampled branch and commit the same cache rows.
    if tp_group is not None and tp_group.world_size > 1:
        tp_group.broadcast(result, src=0)
    return result


@triton.jit
def _walk(
    tokens,
    first,
    sibling,
    target,
    output,
    lengths,
    path,
    token_stride,
    WIDTH: tl.constexpr,
):
    req = tl.program_id(0)
    base = req * WIDTH
    node = tl.full((), 0, tl.int32)
    count = tl.full((), 0, tl.int32)
    while (node >= 0) & (count < WIDTH):
        draw = tl.load(target + base + node)
        tl.store(output + base + count, draw)
        tl.store(path + base + count, node)
        count += 1
        child = tl.load(first + base + node).to(tl.int32)
        match = tl.full((), -1, tl.int32)
        while (child > 0) & (match < 0):
            token = tl.load(tokens + req * token_stride + child - 1)
            match = tl.where(token == draw, child, match)
            child = tl.load(sibling + base + child).to(tl.int32)
        node = match
    tl.store(lengths + req, count)


def verify_tree(tree, logits, sampling_info, positions, *, tp_group=None):
    """Return zero-padded emitted IDs, counts and local input node IDs.

    The first input node is the root. Its row and each matched child row
    predict one output token, including the final unmatched bonus token.
    """
    validate_tree_sampling(sampling_info)
    bs, width = tree.first_child.shape
    if logits.shape[0] != bs * width or positions.numel() != bs * width:
        raise ValueError("Expected one target logit row and position per tree node")
    output = torch.zeros((bs, width), dtype=torch.int32, device=logits.device)
    lengths = output.new_empty(bs)
    path = torch.zeros_like(output, dtype=torch.long)
    if not bs:
        return output, lengths, path

    target = sample_tree_target(
        logits, sampling_info, positions.flatten(), width, tp_group=tp_group
    )

    if logits.device.type == "cpu":
        for i, draws in enumerate(target.view(bs, width)):
            node = 0
            for j in range(width):
                path[i, j] = node
                output[i, j] = draws[node]
                child = int(tree.first_child[i, node])
                while child > 0 and tree.tokens[i, child - 1] != draws[node]:
                    child = int(tree.next_sibling[i, child])
                if child <= 0:
                    break
                node = child
            lengths[i] = j + 1
    else:
        _walk[(bs,)](
            tree.tokens,
            tree.first_child.contiguous(),
            tree.next_sibling.contiguous(),
            target,
            output,
            lengths,
            path,
            tree.tokens.stride(0),
            width,
        )
    return output, lengths, path


class TreeCommit(msgspec.Struct):
    """Physical rows needed after the sampling pipeline commits a linear output."""

    path: torch.Tensor
    children: torch.Tensor
    locations: torch.Tensor
    hidden: torch.Tensor
    lengths: torch.Tensor
    kv_pool: object
    fuse: bool

    def compact(self, state=None) -> bool:
        return compact_tree(
            self.kv_pool,
            self.locations,
            self.hidden,
            self.path,
            self.lengths,
            state=state,
            fuse=self.fuse,
            raw_windows=True,
        )


def accept_tree(
    tree,
    logits,
    info,
    positions,
    prefix_lens,
    hidden,
    locations,
    *,
    tp_group,
    kv_pool,
    fuse,
):
    """Expose the emitted block to the scheduler and keep the physical path for GDN."""
    from sglang.srt.sampling.verify_accept import BlockAccept

    if hidden is None:
        raise RuntimeError("MegaTree requires target hidden states")
    tokens, lengths, path = verify_tree(
        tree, logits, info, positions, tp_group=tp_group
    )
    matched = lengths - 1
    bonus = tokens.gather(1, matched.long()[:, None]).flatten().long()
    accept = BlockAccept(
        tokens=tokens.long(),
        accept_lens=lengths,
        num_correct_drafts=matched,
        bonus_tokens=bonus,
        new_seq_lens=prefix_lens + lengths.to(prefix_lens.dtype),
    )
    commit = TreeCommit(
        path=path,
        children=tree.first_child,
        locations=locations.view_as(path),
        hidden=hidden[: path.numel()],
        lengths=lengths,
        kv_pool=kv_pool,
        fuse=fuse,
    )
    return accept, commit


@triton.jit
def _move_rows(data, src, dst, active, row_stride, cols, mask):
    valid = active[:, None] & mask[None, :]
    # One program owns these columns for every row. Read the entire tile
    # before writing any overlapping destination.
    values = tl.load(data + src[:, None] * row_stride + cols[None, :], valid, other=0)
    tl.store(data + dst[:, None] * row_stride + cols[None, :], values, valid)


@triton.jit
def _restore_raw_window(
    dst, prefix, raw, path, step, channel, C: tl.constexpr, W: tl.constexpr
):
    # For an in-place update every prefix source is newer than its destination.
    # Each program owns its channel tile for all taps. Copy oldest first.
    for h in tl.static_range(W):
        index = step + 1 + h - W
        node = tl.load(path + index, index >= 0, other=0).to(tl.int64)
        old = tl.load(
            prefix + (W + index) * C + channel,
            (index < 0) & (channel < C),
            other=0,
        )
        value = tl.load(
            raw + node * C * W + channel,
            (index >= 0) & (channel < C),
            other=0,
        )
        tl.store(dst + h * C + channel, tl.where(index < 0, old, value), channel < C)


@triton.jit
def _scatter_state(
    snapshots,
    windows,
    temporal,
    conv,
    req,
    tile,
    node,
    slot,
    raw_path,
    step,
    working,
    SPEC_ROWS: tl.constexpr,
    NODES: tl.constexpr,
    SLOTS: tl.constexpr,
    STATE: tl.constexpr,
    CHANNELS: tl.constexpr,
    HISTORY: tl.constexpr,
    CONV_STRIDE: tl.constexpr,
):
    # A program copies a contiguous SSM slice or transposes one convolution
    # channel tile. Use large SSM tiles so wide recurrent layers need few jobs.
    state_tiles = tl.cdiv(STATE, 4096)
    per_layer = state_tiles + tl.cdiv(CHANNELS, 512)
    layer = (tile // per_layer).to(tl.int64)
    part = tile % per_layer
    src = (layer * SPEC_ROWS + req) * NODES + node
    dst = layer * SLOTS + slot
    if part < state_tiles:
        col = part * 4096 + tl.arange(0, 4096)
        value = tl.load(snapshots + src * STATE + col, col < STATE, other=0)
        tl.store(temporal + dst * STATE + col, value, col < STATE)
    else:
        channel = (part - state_tiles) * 512 + tl.arange(0, 512)
        if raw_path is not None:
            work = tl.load(working + req).to(tl.int64)
            if work >= 0:
                _restore_raw_window(
                    conv + dst * CONV_STRIDE,
                    conv + (layer * SLOTS + work) * CONV_STRIDE,
                    windows + (layer * SPEC_ROWS + req) * NODES * CHANNELS * HISTORY,
                    raw_path,
                    step,
                    channel,
                    CHANNELS,
                    HISTORY,
                )
        else:
            for h in tl.static_range(HISTORY):
                window_value = tl.load(
                    windows + (src * CHANNELS + channel) * HISTORY + h,
                    channel < CHANNELS,
                    other=0,
                )
                tl.store(
                    conv + dst * CONV_STRIDE + h * CHANNELS + channel,
                    window_value,
                    channel < CHANNELS,
                )


@triton.jit
def _compact(
    k,
    v,
    hidden,
    locations,
    path,
    lengths,
    k_stride,
    v_stride,
    hidden_stride,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    H: tl.constexpr,
    LAYERS: tl.constexpr,
    kv_tiles: tl.constexpr,
    BLOCK: tl.constexpr,
    snapshots,
    windows,
    temporal,
    conv,
    working,
    track,
    steps,
    SPEC_ROWS: tl.constexpr,
    NODES: tl.constexpr,
    SLOTS: tl.constexpr,
    STATE: tl.constexpr,
    CHANNELS: tl.constexpr,
    HISTORY: tl.constexpr,
    CONV_STRIDE: tl.constexpr,
    ROW_TILES: tl.constexpr,
    RAW: tl.constexpr,
):
    req = tl.program_id(0)
    tile = tl.program_id(1)
    base = req * WIDTH
    length = tl.load(lengths + req)
    if snapshots is not None:  # noqa: SIM102 (compile out absent pointers)
        if tile >= ROW_TILES:
            for checkpoint in tl.static_range(2 if track is not None else 1):
                # Restore any checkpoint before overwriting the working prefix.
                if track is None or checkpoint == 1:
                    step = (length - 1).to(tl.int64)
                    slot = tl.load(working + req).to(tl.int64)
                else:
                    step = tl.load(steps + req).to(tl.int64)
                    slot = tl.load(track + req).to(tl.int64)
                if (step >= 0) & (step < length) & (slot >= 0):
                    endpoint = tl.load(path + base + step)
                    _scatter_state(
                        snapshots,
                        windows,
                        temporal,
                        conv,
                        req,
                        tile - ROW_TILES,
                        endpoint,
                        slot,
                        path + base if RAW else None,
                        step,
                        working,
                        SPEC_ROWS,
                        NODES,
                        SLOTS,
                        STATE,
                        CHANNELS,
                        HISTORY,
                        CONV_STRIDE,
                    )
            return
    # Node IDs strictly increase from zero. If the last node is in place,
    # every preceding one is too. State tiles have already committed above.
    last = tl.load(path + base + length - 1, length > 0, other=-1)
    if last == length - 1:
        return
    # Best-first node IDs increase along every path. Forward tiles therefore
    # cannot overwrite a later tile's sources. Depth 15 fits in one tile.
    for start in range(1, length, 16):
        rows = start + tl.arange(0, 16)
        node = tl.load(path + base + rows, rows < length, other=0)
        active = (rows < length) & (node != rows)
        if tile < LAYERS * kv_tiles:
            layer = (tile // kv_tiles).to(tl.int64)
            cols = (tile % kv_tiles) * BLOCK + tl.arange(0, BLOCK)
            src = tl.load(locations + base + node, active, other=0).to(tl.int64)
            dst = tl.load(locations + base + rows, active, other=0).to(tl.int64)
            _move_rows(k + layer * k_stride, src, dst, active, K, cols, cols < K)
            _move_rows(v + layer * v_stride, src, dst, active, V, cols, cols < V)
        else:
            cols = (tile - LAYERS * kv_tiles) * BLOCK + tl.arange(0, BLOCK)
            _move_rows(
                hidden,
                base + node,
                (base + rows).to(tl.int64),
                active,
                hidden_stride,
                cols,
                cols < H,
            )


def _state_args(state, bs, width):
    """Describe dense Ascend GDN snapshots. Other layouts use backend commit."""
    fallback = (0, (None,) * 7 + (0,) * 7)
    if state is None:
        return fallback
    cache, working, track, steps = state
    snapshots, temporal = cache.intermediate_ssm, cache.temporal
    if snapshots is None or len(cache.conv) != 1:
        return fallback
    windows, conv = cache.intermediate_conv_window[0], cache.conv[0]
    if not all(t.is_contiguous() for t in (snapshots, temporal, windows, conv)):
        return fallback
    layers, rows, nodes, channels, history = windows.shape
    if (
        rows < bs
        or nodes < width
        or working.numel() < bs
        or (
            track is not None
            and (track.numel() < bs or steps is None or steps.numel() < bs)
        )
        or snapshots.shape[:3] != windows.shape[:3]
        or snapshots.shape[3:] != temporal.shape[2:]
        or conv.shape[:2] != temporal.shape[:2]
        or temporal.shape[0] != layers
        or conv.shape[2] < history
        or conv.shape[3] != channels
        or (track is None) != (steps is None)
    ):
        return fallback
    size = snapshots.stride(2)
    tiles = layers * (triton.cdiv(size, 4096) + triton.cdiv(channels, 512))
    return tiles, (
        snapshots,
        windows,
        temporal,
        conv[:, :, -history:, :],
        working.contiguous(),
        None if track is None else track.contiguous(),
        None if steps is None else steps.contiguous(),
        rows,
        nodes,
        temporal.shape[1],
        size,
        channels,
        history,
        conv.stride(1),
    )


def compact_tree(
    pool, locations, hidden, path, lengths, state=None, *, fuse=True, raw_windows=False
):
    """Compact KV and hidden in place. Return whether GDN was committed too.

    Optional state holds caches, working slots, checkpoint slots and logical
    checkpoint steps. A negative checkpoint step leaves that slot unchanged.
    """
    bs, width = path.shape
    if not bs:
        return False
    pool = getattr(pool, "full_kv_pool", pool)
    if getattr(pool, "is_modelslim_mxfp8", False):
        raise ValueError("DFlash MegaTree cannot compact MXFP8 KV scales")
    if locations.shape != path.shape or hidden.shape[0] != bs * width:
        raise ValueError("Expected one cache location and hidden row per tree node")

    # NPU FIA exposes lists of views over the same contiguous paged backing.
    if hasattr(pool, "get_hicache_transfer_buffers"):
        k, v = pool.get_hicache_transfer_buffers()
    else:
        k, v = pool.k_buffer, pool.v_buffer
    if isinstance(k, torch.Tensor) and k.ndim == 5:
        k = k.view(k.shape[0], k.shape[1] * k.shape[2], *k.shape[3:])
        v = v.view(v.shape[0], v.shape[1] * v.shape[2], *v.shape[3:])
    if (
        fuse
        and hidden.device.type == "npu"
        and isinstance(k, torch.Tensor)
        and k.is_contiguous()
        and v.is_contiguous()
        and hidden.ndim == 2
        and hidden.stride(1) == 1
    ):
        block = 128
        kd, vd, hd = k.stride(1), v.stride(1), hidden.shape[1]
        layers = k.shape[0]
        kv_tiles = triton.cdiv(max(kd, vd), block)
        tiles = layers * kv_tiles + triton.cdiv(hd, block)
        state_tiles, state_args = _state_args(state, bs, width)
        _compact[(bs, tiles + state_tiles)](
            k,
            v,
            hidden,
            locations.contiguous(),
            path.contiguous(),
            lengths.contiguous(),
            k.stride(0),
            v.stride(0),
            hidden.stride(0),
            width,
            kd,
            vd,
            hd,
            layers,
            kv_tiles,
            block,
            *state_args,
            tiles,
            raw_windows,
            enable_auto_bind_sub_block=False,
        )
        return state_tiles > 0

    rows = torch.arange(width, device=path.device)
    active = (rows < lengths[:, None]) & (path != rows)
    dst = locations[active].long()
    src = locations.gather(1, path)[active].long()
    for buffers in (k, v):
        for layer in buffers:
            if layer.ndim == 4:
                layer = layer.view(-1, *layer.shape[2:])
            layer.index_copy_(0, dst, layer.index_select(0, src))
    base = torch.arange(bs, device=path.device)[:, None] * width
    hidden.index_copy_(
        0, (base + rows)[active], hidden.index_select(0, (base + path)[active])
    )
    return False
