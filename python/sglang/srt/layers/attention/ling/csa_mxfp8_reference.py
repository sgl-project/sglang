import torch

_ROW_TILE = 32
_KEY_TILE = 512
_HEAD_DIM = 128


def group32_logits_scratch_bytes(rows, columns, heads):
    """Upper bound on eager tile temporaries, excluding inputs and output logits."""
    r, c = min(rows, _ROW_TILE), min(columns, _KEY_TILE)
    if not r or not c:
        return 0
    # FP32 K, two int32 [c,4] buffers during scale unpack, int64 column IDs.
    keys = c * (4 * _HEAD_DIM + 2 * 4 * 4 + 8)
    # Contiguous FP32 Q, FP32 gates, one in-place dot/ReLU/product buffer.
    heads_bytes = 4 * r * heads * (_HEAD_DIM + 1 + c)
    # FP32 reduced scores and up to three bool comparison/union masks.
    return keys + heads_bytes + (4 + 3) * r * c


def pack_key_scales(scales):
    """Four positive power-of-two FP32 scales -> four bytes, no float math."""
    if scales.dtype != torch.float32 or scales.shape[-1] != 4:
        raise ValueError("expected four UE8M0 scales represented as float32")
    exponents = (scales.contiguous().view(torch.int32) >> 23).to(torch.uint8)
    return exponents.contiguous().view(torch.float32)


def unpack_key_scales(words):
    exponents = words.reshape(-1, 1).contiguous().view(torch.uint8).to(torch.int32)
    return (exponents << 23).view(torch.float32)


@torch.no_grad()
def group32_logits(query, key, words, weights, start, end):
    rows, heads, dim = query.shape
    blocks = key.shape[0]
    logits = query.new_empty((rows, blocks), dtype=torch.float32)
    if not rows or not blocks:
        return logits
    for j in range(0, blocks, _KEY_TILE):
        cols = slice(j, j + _KEY_TILE)
        k = key[cols].to(
            torch.float32, copy=True, memory_format=torch.contiguous_format
        )
        k = k.unflatten(-1, (4, 32))
        k.mul_(unpack_key_scales(words[cols])[:, :, None])
        k = k.flatten(-2)
        ids = torch.arange(j, j + k.shape[0], device=query.device)
        for i in range(0, rows, _ROW_TILE):
            r = slice(i, i + _ROW_TILE)
            q = query[r].to(dtype=torch.float32, memory_format=torch.contiguous_format)
            q = q.reshape(-1, dim)
            dots = (q @ k.T).view(-1, heads, k.shape[0])
            score = dots.relu_().mul_(weights[r, :, None].float()).sum(dim=1)
            invalid = (ids < start[r, None]) | (ids >= end[r, None])
            logits[r, cols] = score.masked_fill_(invalid, -torch.inf)
            # Do not keep the previous tile alive while allocating the next.
            del q, dots, score, invalid
        del k, ids
    return logits
