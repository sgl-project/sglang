"""Use the same BF16 short convolution and FP32 KDA recurrence at every split."""

import torch
import torch.nn.functional as F

from sglang.kernels.ops.mamba.kda_prefill_track import kda_track_conv_window


def _convolve(layer, windows):
    # Round the grouped convolution to BF16 *before* SiLU, as in training.
    weight = layer.conv_weights.to(windows.dtype)
    bias = layer.bias.to(windows.dtype) if layer.bias is not None else None
    out = F.conv1d(
        windows.transpose(1, 2).contiguous(),
        weight.unsqueeze(1),
        bias,
        groups=weight.shape[0],
    )
    return F.silu(out).transpose(1, 2).contiguous()


def decode_conv(layer, x, history, slots):
    """Advance live [slot, width - 1, channel] windows without dynamic indexing."""
    batch, dim = x.shape
    if batch != slots.numel():
        raise ValueError("KDA decode needs one token per state slot")
    if batch == 0:
        return x
    slots = slots.long().contiguous()
    live = slots >= 0
    prev = history.index_select(0, slots.clamp_min(0))
    prev.masked_fill_(~live[:, None, None], 0)
    windows = torch.cat((prev, x[:, None]), dim=1)
    # In a graph, repeated -1 rows must never overwrite the actual slot zero.
    # Start each new history one token into its own flattened window.
    width = windows.shape[1]
    starts = torch.arange(batch, device=x.device, dtype=torch.int32) * width + 1
    kda_track_conv_window(
        history,
        windows.view(-1, dim),
        live.int(),
        starts,
        slots,
        starts.new_full((1,), batch * width),
    )
    return _convolve(layer, windows).squeeze(1)


def prefill_kda(layer, batch, cache, slots, x, a, b, track, decode):
    """Split only at requested snapshots and continue on the same live slot."""
    history = cache.conv[0]
    states = cache.temporal
    lengths = batch.extend_seq_lens_cpu
    prefixes = batch.extend_prefix_lens_cpu
    if len(lengths) != slots.numel() or sum(lengths) > x.shape[0]:
        raise ValueError("Packed KDA lengths and cache slots do not agree")
    heads = layer.v_dim // layer.head_v_dim
    result = x.new_zeros((1, x.shape[0], heads, layer.head_v_dim))
    a = a.reshape(1, x.shape[0], heads, layer.head_k_dim)
    b = b.reshape(1, x.shape[0], heads)
    snapshots = dict(track.conv_rows) if track is not None else {}
    begin = 0
    for row, (length, prefix) in enumerate(zip(lengths, prefixes, strict=True)):
        if length == 0:
            continue
        end = begin + length
        slot = slots[row : row + 1].long()
        checkpoint = snapshots.get(row)
        if checkpoint is not None and not 0 < checkpoint <= length:
            raise ValueError("KDA checkpoint is outside this chunk")
        previous = history.index_select(0, slot)
        if not prefix:
            previous.zero_()
            states.index_fill_(0, slot, 0)
        window = torch.cat((previous, x[None, begin:end]), dim=1)
        history.index_copy_(0, slot, window[:, -history.shape[1] :])
        q, k, v = _convolve(layer, window).split(
            [layer.q_dim, layer.k_dim, layer.v_dim], dim=-1
        )
        q = q.unflatten(-1, (-1, layer.head_q_dim))
        k = k.unflatten(-1, (-1, layer.head_k_dim))
        v = v.unflatten(-1, (-1, layer.head_v_dim))
        start = 0
        stops = (
            (checkpoint, length) if checkpoint and checkpoint < length else (length,)
        )
        for stop in stops:
            part = slice(begin + start, begin + stop)
            result[:, part] = decode(
                q=q[:, start:stop],
                k=k[:, start:stop],
                v=v[:, start:stop],
                a=a[:, part],
                b=b[:, part],
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                lower_bound=layer.lower_bound,
                ssm_states=states,
                cache_indices=slot,
                query_start_loc=slots.new_tensor([0, stop - start], dtype=torch.int32),
            )
            if stop == checkpoint:
                dst = track.dst[row : row + 1].long()
                history.index_copy_(0, dst, window[:, stop : stop + history.shape[1]])
                states.index_copy_(0, dst, states.index_select(0, slot))
            start = stop
        begin = end
    return result
