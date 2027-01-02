from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from sglang.kernels.ops.attention.dsv4 import (
    compress_norm_rope_store,
    fused_q_indexer_rope_hadamard_fp4_quant,
)
from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    _candidate_row_lens_kernel,
    candidate_row_lens,
    select_candidate_block_ids,
    select_candidate_block_ids_triton,
)
from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
    VerifyWorkspace,
    _finish_paged_indexer_topk_kernel,
    _fp4_index_k_tile,
    finish_paged_indexer_topk,
    finish_prefill_indexer_topk,
    fp4_index_logits_decode,
    fp4_index_logits_paged,
)
from sglang.kernels.ops.attention.dsv4.fp4_indexer_gluon import (
    _decode_key_words,
    _key_word_layout,
    _tile_key_words,
    fp4_index_logits_paged_gluon_supported,
)
from sglang.kernels.ops.attention.dsv4.rope import (
    apply_rotary_emb_triton,
    precompute_freqs_cis,
)
from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache import store_fp4_index_k_cache
from sglang.srt.utils import get_device, is_xpu
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.deepseek_v4.common import (
    make_legacy_context,
    quantize_fp4_indexer_ref,
    store_fp4_index_cache_ref,
)

register_cuda_ci(est_time=50, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="Hopper prefill selection",
)
@pytest.mark.parametrize("width,topk", [(21, 32), (1021, 16), (32781, 2048)])
def test_fused_prefill_candidate_selection(width, topk):
    # Distinct maxima make the selected set unambiguous.
    logits = torch.randperm(width, device="cuda").float().repeat(3, 1)
    lens = torch.tensor([0, width // 2, width], device="cuda")[:, None]
    logits.masked_fill_(torch.arange(width, device="cuda")[None, :] >= lens, -torch.inf)
    expected = select_candidate_block_ids(logits, lens, topk, 8)
    actual = select_candidate_block_ids_triton(logits, lens, topk, 8)
    torch.testing.assert_close(actual.sort().values, expected.sort().values)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="Hopper prefill selection",
)
def test_fused_prefill_writeback():
    idx = torch.tensor([[6, -1, 2], [4, 1, 0]], device="cuda")
    slots = torch.arange(50, 57, device="cuda")
    tokens = torch.tensor([3, 1], device="cuda")
    lens = torch.tensor([5, 3], device="cuda")
    raw = torch.full((4, 3), -1, device="cuda", dtype=torch.int32)
    pages = raw.clone()
    finish_prefill_indexer_topk(idx, slots, tokens, lens, raw, pages, 7)
    torch.testing.assert_close(
        raw, raw.new_tensor([[-1, -1, -1], [0, 1, -1], [-1, -1, -1], [2, -1, -1]])
    )
    torch.testing.assert_close(
        pages,
        pages.new_tensor([[-1, -1, -1], [50, 51, -1], [-1, -1, -1], [52, -1, -1]]),
    )


register_cuda_ci(est_time=50, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

_is_xpu = is_xpu()
if _is_xpu:
    from sgl_kernel import hadamard_transform
else:
    from sglang.kernels.ops.quantization.hadamard import hadamard_transform

HEAD_DIM = 128
FP4_DIM = HEAD_DIM // 2
SCALE_BYTES = 4
PAGE_SIZE = 64


@pytest.mark.parametrize("num_tokens", [1, 16, 96])
def test_fp4_fused_norm_rope_store_layout(num_tokens: int) -> None:
    torch.manual_seed(num_tokens + 100)
    num_pages = max(1, (num_tokens + PAGE_SIZE - 1) // PAGE_SIZE)
    compress_ratio = 4
    kv = torch.randn(num_tokens, HEAD_DIM, device=get_device(), dtype=torch.bfloat16)
    norm_weight = torch.randn(HEAD_DIM, device=get_device(), dtype=torch.bfloat16)
    seq_lens = (
        torch.arange(1, num_tokens + 1, device=get_device(), dtype=torch.int64)
        * compress_ratio
    )
    plan = make_legacy_context(num_tokens, compress_ratio).make_decode_plan(seq_lens)
    loc = torch.arange(num_tokens, device=get_device(), dtype=torch.int64)
    freqs_cis = precompute_freqs_cis(
        64, int(seq_lens.max().item()) + 1, 0, 10000, 1, 32, 1
    ).to(get_device())
    cache = torch.zeros(
        num_pages,
        PAGE_SIZE * (FP4_DIM + SCALE_BYTES),
        device=get_device(),
        dtype=torch.uint8,
    )

    compress_norm_rope_store(
        kv.clone(),
        plan,
        norm_weight=norm_weight,
        norm_eps=1.0e-6,
        freq_cis=freqs_cis,
        out_loc=loc,
        kvcache=cache,
        page_size=PAGE_SIZE,
        use_fp4=True,
    )

    ref = kv.float()
    ref = ref * torch.rsqrt((ref * ref).sum(dim=-1, keepdim=True) / HEAD_DIM + 1.0e-6)
    ref = ref * norm_weight.float()
    freqs = torch.view_as_real(freqs_cis).flatten(-2)[
        (seq_lens - compress_ratio).long()
    ]
    rope = ref[:, 64:].reshape(num_tokens, 32, 2)
    freqs = freqs.reshape(num_tokens, 32, 2)
    rope_out = torch.empty_like(rope)
    rope_out[..., 0] = rope[..., 0] * freqs[..., 0] - rope[..., 1] * freqs[..., 1]
    rope_out[..., 1] = rope[..., 0] * freqs[..., 1] + rope[..., 1] * freqs[..., 0]
    ref[:, 64:] = rope_out.reshape(num_tokens, 64)
    ref = hadamard_transform(ref.contiguous(), scale=HEAD_DIM**-0.5)
    ref_fp4, ref_sf = quantize_fp4_indexer_ref(ref)

    expected = store_fp4_index_cache_ref(
        ref_fp4,
        ref_sf,
        loc.to(torch.int64),
        num_pages,
    )
    torch.testing.assert_close(cache, expected)


@pytest.mark.skipif(
    _is_xpu,
    reason="fused_q_indexer_rope_hadamard_fp4_quant is not supported by Intel GPU",
)
@pytest.mark.parametrize("batch_size", [1, 5, 17])
def test_fp4_fused_q_indexer_rope_hadamard_quant(batch_size: int) -> None:
    torch.manual_seed(batch_size + 200)
    num_heads = 8
    rope_dim = 64
    weight_scale = HEAD_DIM**-0.5 * num_heads**-0.5
    q = torch.randn(
        batch_size, num_heads, HEAD_DIM, device=get_device(), dtype=torch.bfloat16
    )
    weight = torch.randn(
        batch_size, num_heads, device=get_device(), dtype=torch.bfloat16
    )
    positions = (
        torch.arange(batch_size, device=get_device(), dtype=torch.int32) * 7
    ) % 63
    freqs_cis = precompute_freqs_cis(rope_dim, 64, 0, 10000, 1, 32, 1).to(get_device())

    (q_fp4, q_sf), weights_out = fused_q_indexer_rope_hadamard_fp4_quant(
        q, weight, weight_scale, freqs_cis, positions
    )

    ref = q.clone()
    apply_rotary_emb_triton(ref[..., -rope_dim:], freqs_cis, positions=positions)
    ref = hadamard_transform(ref.contiguous(), scale=HEAD_DIM**-0.5)
    ref_fp4, ref_sf = quantize_fp4_indexer_ref(ref.view(-1, HEAD_DIM))
    ref_fp4 = ref_fp4.view(batch_size, num_heads, FP4_DIM)
    ref_sf = ref_sf.view(batch_size, num_heads)

    torch.testing.assert_close(q_fp4.view(torch.uint8), ref_fp4)
    torch.testing.assert_close(q_sf, ref_sf)
    torch.testing.assert_close(weights_out.squeeze(-1), weight.float() * weight_scale)


def _index_q_inputs(tokens: int, heads: int, kind: str, gen: torch.Generator):
    shape = (tokens, heads, HEAD_DIM)
    device = get_device()
    x = torch.randn(shape, device=device, generator=gen)
    if kind == "row_scales":
        x = x * torch.exp(
            torch.randn(tokens, heads, 1, device=device, generator=gen) * 6
        )
    elif kind == "sparse":
        x = x * (torch.rand(shape, device=device, generator=gen) < 0.1)
    elif kind == "tiny":
        # Below both fp4 amax floors.
        x = x * 1e-30
    elif kind == "grid_ties":
        grid = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0], device=device)
        x = x.sign() * grid[torch.randint(0, 8, shape, device=device, generator=gen)]
    elif kind == "extreme":
        # Per-row scales across the whole bf16 exponent range, subnormals included.
        exponent = torch.randint(
            -150, 126, (tokens, heads, 1), device=device, generator=gen
        )
        x = x * torch.exp2(exponent.float())
    elif kind == "nonfinite":
        u = torch.rand(shape, device=device, generator=gen)
        x = torch.where(u < 0.003, float("inf"), x)
        x = torch.where((u >= 0.003) & (u < 0.006), float("-inf"), x)
        x = torch.where((u >= 0.006) & (u < 0.009), float("nan"), x)
    x = x.bfloat16()
    if kind == "sparse":
        # Signed zeros: the packer clears the -0 code.
        negative = torch.rand(shape, device=device, generator=gen) < 0.5
        x = torch.where((x == 0) & negative, -0.0, x).bfloat16()
    positions = torch.randint(0, 200000, (tokens,), device=device, generator=gen)
    head_weights = (
        torch.randn(tokens, heads, device=device, generator=gen) * 3
    ).bfloat16()
    return x, positions, head_weights


@pytest.mark.skipif(
    _is_xpu
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] != 10,
    reason="Only SM100-family GPUs take the block kernel; elsewhere both calls use the warp kernel",
)
@pytest.mark.parametrize(
    "kind",
    ["normal", "row_scales", "sparse", "tiny", "grid_ties", "extreme", "nonfinite"],
)
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
def test_index_q_rope_pack_prefill_matches_decode_kernel(kind, pos_dtype) -> None:
    """Calls of >= 8192 (token, head) rows take the one-thread-per-fp4-block kernel
    on SM100-family GPUs; 128-token calls keep the warp-per-row kernel. Both must
    write the same bytes."""
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import (
        index_q_rope_pack_weights,
    )

    heads, tokens = 32, 4100
    gen = torch.Generator(device=get_device()).manual_seed(0)
    freqs = torch.randn(200000, 32, 2, device=get_device(), generator=gen)
    freqs = (freqs / freqs.norm(dim=-1, keepdim=True)).flatten(1).contiguous()
    x, positions, head_weights = _index_q_inputs(tokens, heads, kind, gen)
    positions = positions.to(pos_dtype)

    def call(rows: slice):
        return index_q_rope_pack_weights(
            x[rows], freqs, positions[rows], head_weights[rows], 0.0625
        )

    whole = call(slice(None))
    parts = [call(slice(i, i + 128)) for i in range(0, tokens, 128)]
    for j, name in enumerate(("payload", "scale", "weights")):
        assert torch.equal(whole[j], torch.cat([p[j] for p in parts])), name


def _make_logits_case(rows: int, heads: int, width: int, seed: int = 719):
    """Use exact dyadic inputs to isolate logits/masking from FP32 dot order."""
    torch.manual_seed(seed)
    device = get_device()
    q = (
        torch.randint(-8, 9, (rows, heads, HEAD_DIM), device=device).to(torch.bfloat16)
        / 8
    )
    weights = torch.randint(-8, 9, (rows, heads), device=device).to(torch.bfloat16) / 8
    # Six adjacent verify rows share one request, with shuffled physical pages.
    groups = (rows + 5) // 6
    padded = max(PAGE_SIZE, (width + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE)
    pages = torch.randperm(groups * padded // PAGE_SIZE, device=device)
    locations = (
        pages[:, None] * PAGE_SIZE + torch.arange(PAGE_SIZE, device=device)
    ).flatten()
    keys = (
        torch.randint(-8, 9, (groups * padded, HEAD_DIM), device=device).to(
            torch.bfloat16
        )
        / 8
    )
    table = torch.zeros(
        groups * padded // PAGE_SIZE,
        PAGE_SIZE * 68,
        device=device,
        dtype=torch.uint8,
    )
    store_fp4_index_k_cache(keys, table, locations, page_size=PAGE_SIZE, rne=True)
    slots = locations.reshape(groups, padded)[
        torch.arange(rows, device=device) // 6, :width
    ].contiguous()
    patterns = [0, 1, 63, 64, 65, max(0, width - 1), width]
    lens = torch.tensor(
        [min(width, patterns[i % len(patterns)]) for i in range(rows)],
        device=device,
        dtype=torch.int64,
    )
    lens[-1] = width
    return q, weights, slots, lens, table


def _reference_logits(q, weights, slots, lens, table):
    """Independent E2M1/UE8M0 decoding with the prescribed BF16 rounds."""
    rows, width = slots.shape
    position = torch.arange(width, device=q.device)
    # Invisible positions have no cache mapping contract.
    safe_slots = torch.where(position[None, :] < lens[:, None], slots, 0)
    page, offset = safe_slots // PAGE_SIZE, safe_slots % PAGE_SIZE
    payload = table[
        page[:, :, None],
        offset[:, :, None] * 64 + torch.arange(64, device=q.device),
    ]
    codes = torch.stack((payload & 15, payload >> 4), dim=-1).flatten(-2).long()
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=q.device)
    values = levels[codes & 7]
    values = torch.where((codes & 8) != 0, -values, values)
    exponents = table[
        page[:, :, None],
        PAGE_SIZE * 64 + offset[:, :, None] * 4 + torch.arange(4, device=q.device),
    ].int()
    scales = torch.ldexp(
        torch.ones_like(exponents, dtype=torch.float32), exponents - 127
    )
    keys = (values * scales.repeat_interleave(32, dim=-1)).to(torch.bfloat16)
    scores = torch.bmm(q.double(), keys.double().transpose(1, 2)).to(torch.bfloat16)
    products = (scores.double().clamp_min(0) * weights.double()[:, :, None]).to(
        torch.bfloat16
    )
    logits = products.double().sum(dim=1).to(torch.bfloat16).float()
    return logits.masked_fill(position[None, :] >= lens[:, None], -torch.inf)


def _assert_best_blocks(
    *, blocks: torch.Tensor, scores: torch.Tensor, topk_blocks: int
) -> None:
    """``blocks`` are the row's blocks of 8 with the largest maxima, the newest always
    among them; ``scores`` are its visible positions."""
    nblocks = (scores.numel() + 7) // 8
    kept = min(topk_blocks, nblocks)
    assert blocks.numel() == blocks.unique().numel() == kept
    if not kept:
        return
    maxima = torch.full((nblocks * 8,), -torch.inf, device=scores.device)
    maxima[: scores.numel()] = scores
    maxima = maxima.view(-1, 8).amax(-1)
    maxima[-1] = torch.inf
    torch.testing.assert_close(
        maxima[blocks].sort().values, maxima.topk(kept).values.sort().values
    )


@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("rows", [1, 6, 13])
@pytest.mark.parametrize("width", [0, 1, 63, 64, 65, 129])
def test_fp4_logits_visibility_boundaries(heads, rows, width):
    args = _make_logits_case(rows, heads, width)
    actual = fp4_index_logits_decode(*args, PAGE_SIZE)
    expected = _reference_logits(*args)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual.shape == (rows, width)
    assert actual.dtype == torch.float32


@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("rows", [1, 6])
def test_fp4_logits_noncontiguous_queries_and_weights(heads, rows):
    q, weights, slots, lens, table = _make_logits_case(rows, heads, 129)
    q_storage = torch.empty(rows, heads, HEAD_DIM * 2, device=q.device, dtype=q.dtype)
    q_view = q_storage[..., ::2]
    q_view.copy_(q)
    weight_storage = torch.empty(rows, heads * 2, device=q.device, dtype=weights.dtype)
    weight_view = weight_storage[:, ::2]
    weight_view.copy_(weights)
    actual = fp4_index_logits_decode(q_view, weight_view, slots, lens, table, PAGE_SIZE)
    expected = _reference_logits(q, weights, slots, lens, table)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    if rows == 1:
        # A singleton batch can be contiguous even with an arbitrary batch stride.
        q_view = q.as_strided(q.shape, (0, HEAD_DIM, 1))
        assert q_view.is_contiguous()
        actual = fp4_index_logits_decode(q_view, weights, slots, lens, table, PAGE_SIZE)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.skipif(_is_xpu, reason="CUDA graph replay requires a CUDA device")
def test_fp4_logits_graph_replay_updates_visibility_and_mapping(heads):
    args = _make_logits_case(13, heads, 193)
    for _ in range(3):
        fp4_index_logits_decode(*args, PAGE_SIZE)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = fp4_index_logits_decode(*args, PAGE_SIZE)
    q, weights, slots, lens, table = args
    full_slots = slots.clone()
    for step, visible in enumerate([193, 0, 1, 63, 64, 65, 129, 193]):
        lens.copy_((visible - torch.arange(13, device=q.device) % 6).clamp_min(0))
        slots.copy_(full_slots.roll(step, dims=1))
        q.neg_()
        weights.neg_()
        table.copy_(table.roll(1, dims=0))
        graph.replay()
        expected = _reference_logits(*args)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        invalid = torch.arange(193, device=q.device)[None, :] >= lens[:, None]
        assert torch.isneginf(actual[invalid]).all().item()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_fp4_logits_invisible_tiles_ignore_nonfinite_queries(value):
    args = _make_logits_case(6, 32, 129)
    q, weights, slots, lens, table = args
    q.fill_(value)
    weights.fill_(value)
    lens.zero_()
    slots.fill_(-1)
    actual = fp4_index_logits_decode(*args, PAGE_SIZE)
    assert torch.isneginf(actual).all().item()


@pytest.mark.skipif(_is_xpu, reason="Paged decode uses CUDA kernels")
def test_count_and_finish_kernels_compile_once_for_all_batch_sizes():
    """A batch size that no decode graph covers must not stall serving on a
    compilation."""
    device = torch.cuda.current_device()
    count_cache = _candidate_row_lens_kernel.device_caches[device][0]
    finish_cache = _finish_paged_indexer_topk_kernel.device_caches[device][0]
    req_table = torch.arange(16 * 8, device="cuda", dtype=torch.int32).view(16, 8)
    # CI can retry in the same process, where a failed attempt left its variants.
    with (
        patch.dict(count_cache, clear=True),
        patch.dict(finish_cache, clear=True),
    ):
        # Triton specializes integers on the value 1 and on multiples of 16.
        for batch in (3, 1, 16):
            _, lengths = candidate_row_lens(
                torch.full((batch,), 4, device="cuda", dtype=torch.int32), topk_blocks=1
            )
            pages = torch.empty((batch, 4), device="cuda", dtype=torch.int32)
            finish_paged_indexer_topk(
                indices=torch.tensor([[2, 0, 5, 1]], device="cuda", dtype=torch.int32)
                .expand(batch, -1)
                .contiguous(),
                scores=torch.zeros((batch, 8), device="cuda"),
                lengths=lengths,
                req=torch.arange(batch, device="cuda", dtype=torch.int32),
                req_table=req_table,
                page_indices=pages,
                raw_indices=None,
                ratio=1,
                mask_scores=False,
            )
            expected = req_table[:batch, [0, 1, 2, 0]].clone()
            expected[:, 3] = -1
            torch.testing.assert_close(pages, expected)
            assert len(count_cache) == len(finish_cache) == 1


@pytest.mark.skipif(_is_xpu, reason="Paged decode uses CUDA kernels")
def test_verify_shard_remaps_logical_positions():
    from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import (
        PagedDecodeScores,
        select_decode,
    )
    from sglang.srt.layers.attention.dsv4.v41_indexer.types import RowShard

    def ints(data):
        return torch.tensor(data, device="cuda", dtype=torch.int32)

    # Rank 1 owns the last of three rows. Its second gather row is padding.
    def gather(dst, local):
        torch.testing.assert_close(local, ints([[0, 2, -1, -1], [-1] * 4]))
        dst[:2] = ints([[1, 3, -1, -1], [2, -1, -1, -1]])
        dst[2:] = local

    def select(scores, lens, *, out, plan):
        out.copy_(ints([[2, 1, 3, 0]]))

    group = SimpleNamespace(all_gather_into_tensor=gather)
    req = ints([1, 0, 1])
    pages = torch.zeros((4, 4), device="cuda", dtype=torch.int32)
    inputs = SimpleNamespace(req_rows=req, out_page_indices=pages)
    data = PagedDecodeScores(
        bs=1,
        lmax=4,
        lens=ints([3]),
        scores=torch.tensor([[1.0, -torch.inf, 2.0, 0.0]], device="cuda"),
        req=req[2:],
        req_to_token=ints([[7, 1, 9, 6], [2, 5, 4, 3]]),
        ratio=1,
        plan=None,
        has_candidate_mask=True,
        row_shard=RowShard(group=group, rank=1, world=2, row_align=1),
    )
    select_decode(inputs, data, 4, selector=SimpleNamespace(raw=select))
    expected = ints([[5, 3, -1, -1], [9, -1, -1, -1], [2, 4, -1, -1], [-1] * 4])
    torch.testing.assert_close(pages, expected)


@pytest.mark.skipif(_is_xpu, reason="Paged decode uses CUDA persistent kernels")
@pytest.mark.parametrize(
    "batch,ratio,width,masked",
    [
        (6, 1, 193, False),
        (6, 2, 193, True),
        (6, 1, 16385, True),
        (6, 2, 8193, False),
        (6, 1, 32769, False),
        (64, 1, 32769, True),
    ],
)
def test_fp4_paged_logits_replay(batch, ratio, width, masked):
    from sglang.kernels.ops.attention.dsv4.candidate_blocks import amax_topk_blocks
    from sglang.kernels.ops.attention.dsv4.topk import (
        plan_topk_v2,
        topk_transform_paged_v2,
    )

    q, weights, slots, lens, table = _make_logits_case(batch, 32, width)
    capacity = 1048580 // ratio
    req = torch.arange(batch, device=q.device, dtype=torch.int32)
    req_table = torch.full(
        (batch, capacity * ratio), -1, device=q.device, dtype=torch.int32
    )
    req_table[:, : width * ratio : ratio] = (slots * ratio).to(torch.int32)
    lengths = lens.to(torch.int32)
    candidate_mask = (
        torch.rand(batch, capacity, device=q.device) > 0.3 if masked else None
    )
    k = min(512, width)

    def run():
        plan = plan_topk_v2(lengths)
        scores = fp4_index_logits_paged(
            q,
            weights,
            req,
            req_table,
            lengths,
            table,
            PAGE_SIZE,
            capacity,
            ratio,
            candidate_mask,
        )
        indices = torch.empty((batch, k), dtype=torch.int32, device=q.device)
        topk_transform_paged_v2(scores, lengths, None, indices, 1, plan)
        pages = torch.empty((batch + 1, 528), dtype=torch.int32, device=q.device)[
            :, :512
        ]
        raw = torch.empty_like(pages) if ratio == 1 else None
        finish_paged_indexer_topk(
            indices, scores, lengths, req, req_table, pages, raw, ratio, masked
        )
        return scores, indices, pages, raw

    for _ in range(3):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        scores, indices, pages, raw = run()
    for step, visible in enumerate([width, 0, 1, 63, 64, 65, width]):
        lens.copy_((visible - torch.arange(batch, device=q.device)).clamp_min(0))
        lengths.copy_(lens)
        req.copy_(req.roll(1))
        slots.copy_(slots.roll(step, dims=1))
        req_table[req.long(), : width * ratio : ratio] = (slots * ratio).to(torch.int32)
        q.neg_()
        # Poison the unused capacity: length-aware top-k must never select it.
        scores.fill_(torch.inf)
        graph.replay()
        expected = _reference_logits(q, weights, slots, lens, table)
        if masked:
            expected.masked_fill_(~candidate_mask[:, :width], -torch.inf)
        visible_mask = torch.arange(width, device=q.device)[None, :] < lens[:, None]
        torch.testing.assert_close(
            scores[:, :width][visible_mask], expected[visible_mask], atol=0, rtol=0
        )
        blocks = amax_topk_blocks(scores, lengths, (lengths + 7) // 8, 2048)
        assert (pages[batch] == -1).all().item()
        if raw is not None:
            assert (raw[batch] == -1).all().item()
        for row, length in enumerate(lens.tolist()):
            selected = indices[row][indices[row] >= 0].long()
            assert selected.numel() == selected.unique().numel() == min(k, length)
            assert not selected.numel() or selected.max().item() < length
            torch.testing.assert_close(
                expected[row, selected].sort().values,
                expected[row, :length].topk(min(k, length)).values.sort().values,
                atol=0,
                rtol=0,
            )
            kept = (
                selected[expected[row, selected] > -torch.inf] if masked else selected
            )
            kept = kept.sort().values
            expected_pages = torch.full_like(pages[row], -1)
            expected_pages[: kept.numel()] = slots[row, kept].to(torch.int32)
            torch.testing.assert_close(pages[row], expected_pages, rtol=0, atol=0)
            if raw is not None:
                expected_raw = torch.full_like(raw[row], -1)
                expected_raw[: kept.numel()] = kept.to(torch.int32)
                torch.testing.assert_close(raw[row], expected_raw, rtol=0, atol=0)
            nblocks = (length + 7) // 8
            chosen = blocks[row][blocks[row] >= 0].long()
            assert chosen.numel() == chosen.unique().numel() == min(2048, nblocks)
            if nblocks:
                assert chosen.max().item() < nblocks
                assert nblocks - 1 in chosen.tolist()
                padded = torch.full((nblocks * 8,), -torch.inf, device=q.device)
                padded[:length] = expected[row, :length]
                maxima = padded.view(-1, 8).amax(1)
                maxima[-1] = torch.inf
                torch.testing.assert_close(
                    maxima[chosen].sort().values,
                    maxima.topk(min(2048, nblocks)).values.sort().values,
                    atol=0,
                    rtol=0,
                )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="requires Hopper CUDA",
)
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("masked,width", [(False, 261), (True, 261), (True, 65543)])
def test_verify_reuses_key_tiles_under_replay(ratio, masked, width):
    batch, group = 12, 6
    q, weights, slots, lens, table = _make_logits_case(batch, 32, width)
    req = torch.arange(batch, device=q.device, dtype=torch.int32) // group
    req_table = torch.zeros((2, width * ratio), device=q.device, dtype=torch.int32)
    req_table[:, ::ratio] = (slots[::group] * ratio).to(torch.int32)
    # Candidate blocks of 8 positions, drawn per row as the consumer layers see them.
    mask = None
    if masked:
        keep = torch.rand((batch, (width + 7) // 8), device=q.device) < 0.25
        mask = keep.repeat_interleave(8, dim=1)[:, :width].contiguous()
    args = (q, weights, req, req_table, lens, table, PAGE_SIZE, width, ratio, mask)

    def score():
        workspace = VerifyWorkspace()
        first = fp4_index_logits_paged(
            -q, *args[1:], rows_per_request=group, workspace=workspace
        )
        second = fp4_index_logits_paged(
            *args, rows_per_request=group, workspace=workspace
        )
        assert (first is second) == (masked and width >= 65536)
        return second

    score()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = score()
    for offset in (0, width, 65, width - 1):
        lens.copy_((offset - torch.arange(batch, device=q.device) % group).clamp_min(0))
        if masked and offset == width:
            lens[group:] = 65  # Short and long requests in the same graph.
        if masked and offset == width - 1:
            # Rebuild on replay, including a long request with an empty union.
            mask[:group].logical_not_()
            mask[group:].zero_()
        graph.replay()
        expected = fp4_index_logits_paged(*args)
        visible = torch.arange(width, device=q.device)[None, :] < lens[:, None]
        assert torch.equal(
            actual[visible].view(torch.int32), expected[visible].view(torch.int32)
        )


@pytest.mark.skipif(_is_xpu, reason="Paged decode uses CUDA persistent kernels")
@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("ratio,masked", [(1, False), (2, True)])
def test_fp4_paged_logits_balanced_matches_per_row_replay(heads, ratio, masked):
    """One long verify group among short rows: the balanced split and the per-row grid
    must produce the same bits for every visible score, across graph replays."""
    from sglang.kernels.ops.attention.dsv4 import fp4_indexer

    batch, width = 40, 20000
    q, weights, slots, lens, table = _make_logits_case(batch, heads, width)
    capacity = 32768
    req = (torch.arange(batch, device=q.device) // 6).to(torch.int32)
    # Positions past ``width`` map to slot 0, so a length past max_len stays readable.
    req_table = torch.zeros(
        (req.max().item() + 1, capacity * ratio), device=q.device, dtype=torch.int32
    )
    req_table[req.long(), : width * ratio : ratio] = (slots * ratio).to(torch.int32)
    lengths = torch.zeros(batch, device=q.device, dtype=torch.int32)
    candidate_mask = (
        torch.rand(batch, capacity, device=q.device) > 0.3 if masked else None
    )
    args = (q, weights, req, req_table, lengths, table, PAGE_SIZE, capacity, ratio)

    def score(balanced):
        if balanced:
            return fp4_index_logits_paged(*args, candidate_mask)
        with patch.object(fp4_indexer, "_PAGED_BALANCED_MAX_BATCH", 0):
            return fp4_index_logits_paged(*args, candidate_mask)

    for _ in range(3):
        fp4_index_logits_paged(*args, candidate_mask)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = fp4_index_logits_paged(*args, candidate_mask)
    for step, long_len in enumerate([width, 0, 1, 129, 20000 - 63, width]):
        short = torch.tensor([0, 1, 63, 64, 65, 127, 128, 3000], device=q.device)
        lengths.copy_(short[torch.arange(batch, device=q.device) % 8].to(torch.int32))
        lengths[6 * (step % 6) : 6 * (step % 6) + 6] = long_len
        lengths[-1] = capacity + 7  # past max_len: clamped, not read past the table
        q.neg_()
        graph.replay()
        expected = score(False)
        visible = (
            torch.arange(capacity, device=q.device)[None, :]
            < lengths.clamp(max=capacity)[:, None]
        )
        assert torch.equal(
            actual[visible].view(torch.int32), expected[visible].view(torch.int32)
        )
        assert torch.equal(
            score(True)[visible].view(torch.int32), expected[visible].view(torch.int32)
        )


@triton.jit
def _decode_index_k_kernel(table, slots, valid, k_low, k_high, page_size, row_stride):
    rows = tl.program_id(0) * 64 + tl.arange(0, 64)
    cols = tl.arange(0, 64)
    low, high = _fp4_index_k_tile(
        table,
        tl.load(slots + rows).to(tl.int64),
        tl.load(valid + rows) != 0,
        page_size,
        row_stride,
        64,
        64,
    )
    tl.store(k_low + rows[:, None] * 64 + cols[None, :], low)
    tl.store(k_high + rows[:, None] * 64 + cols[None, :], high)


@gluon.jit
def _decode_index_k_gluon_kernel(
    table, slots, valid, k_low, k_high, row_stride, PAGE: gl.constexpr, WL: gl.constexpr
):
    MMA: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[1, 4], instr_shape=[16, 8]
    )
    KL: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=MMA, k_width=4)
    rows = gl.program_id(0) * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, WL))
    words = gl.arange(0, 16, layout=gl.SliceLayout(1, WL))
    pay, exps = _tile_key_words(
        table,
        gl.load(slots + rows),
        gl.load(valid + rows) != 0,
        words,
        PAGE,
        row_stride,
    )
    low, high = _decode_key_words(
        pay, exps, gl.expand_dims(8 * (words // 4), 1), KL, 128
    )
    cols = gl.arange(0, 64, layout=gl.SliceLayout(1, KL))
    rows = gl.program_id(0) * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, KL))
    offs = gl.expand_dims(rows, 0) * 64 + gl.expand_dims(cols, 1)
    gl.store(k_low + offs, low)
    gl.store(k_high + offs, high)


@pytest.mark.skipif(_is_xpu, reason="Paged decode decodes keys with CUDA inline PTX")
@pytest.mark.parametrize("decoder", ["triton", "gluon"])
def test_fp4_index_k_tile_decodes_every_code_and_exponent(decoder):
    """Every payload byte against every block exponent the quantizer writes (1..254),
    in every block position and byte lane, decodes to the bits of the fp32 reference;
    masked rows decode to +0. Both the Triton tile and the Gluon mma-operand decode."""
    if decoder == "gluon" and not fp4_index_logits_paged_gluon_supported(32):
        pytest.skip("Gluon paged Indexer needs SM80 / SM90")
    device = get_device()
    exponents = torch.arange(1, 255, device=device)
    # Slot 16e + 4r + j holds bytes 64j..64j+63 as four 16-byte groups, rotated by
    # r through the block positions and by r within each group (so through the
    # byte lanes of a word). Block b of the slot has exponent exponents[(e + b) %
    # 254]. Over (e, r, j), every block position sees every exponent with all 256
    # bytes.
    groups = torch.arange(256, device=device, dtype=torch.uint8).view(4, 4, 16)
    groups = groups[:, :, torch.randperm(16, device=device)]
    rows = torch.stack(
        [groups.roll(-r, dims=1).roll(-r, dims=2).reshape(4, 64) for r in range(4)]
    ).view(16, 64)
    pages = triton.cdiv(exponents.numel() * 16, PAGE_SIZE)
    payload = rows.repeat(pages * PAGE_SIZE // 16, 1)
    block = torch.arange(pages * PAGE_SIZE, device=device)[:, None] // 16
    exps = exponents[(block + torch.arange(4, device=device)) % exponents.numel()]
    table = torch.empty(pages, PAGE_SIZE * 68, device=device, dtype=torch.uint8)
    table[:, : PAGE_SIZE * 64] = payload.view(pages, -1)
    table[:, PAGE_SIZE * 64 :] = exps.to(torch.uint8).view(pages, -1)
    # Visit every slot once, plus two extra tiles' worth of masked rows, all in
    # shuffled order.
    extra = 128
    slots = torch.cat(
        [
            torch.arange(pages * PAGE_SIZE, device=device),
            torch.randint(pages * PAGE_SIZE, (extra,), device=device),
        ]
    )
    valid = torch.ones_like(slots, dtype=torch.int32)
    valid[-extra:] = 0
    order = torch.randperm(slots.numel(), device=device)
    slots, valid = slots[order].to(torch.int32), valid[order].contiguous()
    k_low = torch.empty(slots.numel(), 64, device=device, dtype=torch.bfloat16)
    k_high = torch.empty_like(k_low)
    if decoder == "triton":
        _decode_index_k_kernel[(slots.numel() // 64,)](
            table, slots, valid, k_low, k_high, PAGE_SIZE, table.stride(0)
        )
    else:
        _decode_index_k_gluon_kernel[(slots.numel() // 128,)](
            table,
            slots,
            valid,
            k_low,
            k_high,
            table.stride(0),
            PAGE=PAGE_SIZE,
            WL=_key_word_layout(128, 4),
            num_warps=4,
        )

    # The visible rows hold the full sweep: per block position, all 254 x 256
    # (exponent, byte) pairs; per byte lane, all 256 bytes.
    shown = slots.long()[valid.bool()]
    pairs = exps[shown].repeat_interleave(16, dim=-1) * 256 + payload[shown]
    for b in range(4):
        assert pairs[:, 16 * b : 16 * b + 16].unique().numel() == 254 * 256
    for lane in range(4):
        assert payload[shown][:, lane::4].unique().numel() == 256

    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=device)
    codes = payload[slots.long()].long()
    scales = torch.ldexp(
        torch.ones(codes.shape, device=device),
        exps[slots.long()].repeat_interleave(16, dim=-1) - 127,
    )

    def reference(code):
        value = torch.where((code & 8) != 0, -levels[code & 7], levels[code & 7])
        value = (value * scales).to(torch.bfloat16)
        return torch.where(valid.bool()[:, None], value, 0.0).view(torch.int16)

    assert torch.equal(k_low.view(torch.int16), reference(codes & 15))
    assert torch.equal(k_high.view(torch.int16), reference(codes >> 4))


@pytest.mark.skipif(
    not fp4_index_logits_paged_gluon_supported(32), reason="Gluon needs SM80 / SM90"
)
@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("ratio,masked", [(1, False), (2, False), (1, True)])
def test_fp4_paged_logits_gluon_matches_triton(heads, ratio, masked):
    """Quantized gaussian keys on shuffled pages, rows from empty to several shares
    long: the Gluon balanced kernel gives the Triton balanced kernel's bits."""
    from sglang.kernels.ops.attention.dsv4 import fp4_indexer

    torch.manual_seed(5)
    device = get_device()
    lengths = [0, 1, 63, 64, 65, 127, 128, 129, 3000, 40000, 70001, 5]
    batch, capacity = len(lengths), 70016
    pages = sum(triton.cdiv(n, PAGE_SIZE) for n in lengths) + 1
    table = torch.zeros(pages, PAGE_SIZE * 68, device=device, dtype=torch.uint8)
    order = torch.randperm(pages, device=device)
    req_table = torch.full(
        (batch, capacity * ratio), -1, device=device, dtype=torch.int32
    )
    used = 0
    for row, n in enumerate(lengths):
        count = triton.cdiv(n, PAGE_SIZE)
        loc = (
            order[used : used + count, None] * PAGE_SIZE
            + torch.arange(PAGE_SIZE, device=device)
        ).flatten()[:n]
        used += count
        keys = torch.randn(n, HEAD_DIM, device=device, dtype=torch.bfloat16) * 3
        store_fp4_index_k_cache(keys, table, loc, page_size=PAGE_SIZE, rne=True)
        req_table[row, : n * ratio : ratio] = (loc * ratio).to(torch.int32)
    q = torch.randn(batch, heads, HEAD_DIM, device=device, dtype=torch.bfloat16)
    weights = torch.randn(batch, heads, device=device, dtype=torch.bfloat16)
    req = torch.arange(batch, device=device, dtype=torch.int32)
    lens = torch.tensor(lengths, device=device, dtype=torch.int32)
    mask = torch.rand(batch, capacity, device=device) > 0.3 if masked else None
    args = (q, weights, req, req_table, lens, table, PAGE_SIZE, capacity, ratio, mask)

    actual = fp4_index_logits_paged(*args)
    with patch.object(fp4_indexer, "_paged_gluon_supported", lambda heads: False):
        expected = fp4_index_logits_paged(*args)
    visible = torch.arange(capacity, device=device)[None, :] < lens[:, None]
    assert torch.equal(
        actual[visible].view(torch.int32), expected[visible].view(torch.int32)
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="Hopper paged indexer dispatch",
)
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("is_verify", [True, False])
# 4 blocks are fewer positions than the consumer returns, so masked ones must not fill
# its output. From 12 blocks it has to choose by score. A row of 201 positions holds 26
# blocks, fewer than 2048.
@pytest.mark.parametrize(
    "capacity,topk_blocks,published_blocks",
    [(32772, 4, 4), (32772, 12, 12), (201, 2048, 26)],
)
def test_hopper_indexer_backends_replay(
    ratio, is_verify, capacity, topk_blocks, published_blocks
):
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
    from sglang.srt.layers.attention.dsv4.v41_indexer import TopKSelector, scoring
    from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import (
        DenseBlocksBackend,
    )
    from sglang.srt.layers.attention.dsv4.v41_indexer.full_topk import FullTopKIndexer
    from sglang.srt.layers.attention.dsv4.v41_indexer.types import (
        DecodeInputs,
    )

    batch, width, topk = 12, 200, 64
    q, weights, slots, lens, table = _make_logits_case(batch, 32, width)
    consumer_q = -q
    req = torch.arange(batch, device=q.device, dtype=torch.int32) // 6
    req_table = torch.full(
        (2, capacity * ratio), -1, device=q.device, dtype=torch.int32
    )
    req_table[:, : width * ratio : ratio] = (slots[::6] * ratio).int()
    positions = (lens * ratio - 1).clamp_min(0)
    pool = SimpleNamespace(get_index_k_with_scale_buffer=lambda layer: table)
    # A unit page keeps the per-row table valid under the shuffled slots below.
    page_table = torch.empty((batch, capacity), device=q.device, dtype=torch.int32)
    page_table.copy_(req_table[req.long(), ::ratio] // ratio)
    metadata = SimpleNamespace(
        max_compressed_seq_len=capacity,
        page_table=page_table,
        compressed_page_size=1,
        rows_per_request=1,  # Replay rolls request ids by one row.
    )
    indexer = SimpleNamespace(
        queries=lambda q, freqs: q, head_weights=lambda x: x, index_topk=topk
    )
    common = dict(
        indexer=indexer,
        layer_id=0,
        compress_ratio=ratio,
        freqs_cis=torch.zeros(width * ratio + 1, device=q.device),
        x=weights,
        positions=positions,
        req_rows=req,
        paged_metadata=metadata,
        is_verify=is_verify,
    )
    kwargs = dict(
        token_to_kv_pool=pool,
        req_to_token=req_table,
        selector=TopKSelector(DSATopKBackend.SGL_KERNEL),
    )
    full = FullTopKIndexer(
        **kwargs, use_deep_gemm_prefill=False, use_deep_gemm_decode=False
    )
    candidates = DenseBlocksBackend(
        **kwargs,
        candidate_topk_blocks=topk_blocks,
        candidate_block_size=8,
        use_deep_gemm_publish=False,
        use_deep_gemm_consume=False,
    )
    # DeepSelect fills a full top-k buffer of exactly live rows by topk, as at
    # runtime; the candidate paths also clear padded rows and columns.
    outputs = [
        SimpleNamespace(
            page_indices=torch.empty(shape, device=q.device, dtype=torch.int32),
            raw_indices=None,
        )
        for shape in ((batch, topk), (batch + 1, topk + 8), (batch + 1, topk + 8))
    ]
    decode_inputs = [
        DecodeInputs(
            q_lora=q if i < 2 else consumer_q,
            out_page_indices=out.page_indices,
            **common,
        )
        for i, out in enumerate(outputs)
    ]
    captured_scores = []
    captured_masks = []

    def record_scores(*args, **kwargs):
        result = fp4_index_logits_paged(*args, **kwargs)
        captured_scores.append(result)
        captured_masks.append(args[-1])
        return result

    def run():
        full.topk_decode(decode_inputs[0])
        published = candidates.publish_decode(decode_inputs[1])
        candidates.consume_decode(decode_inputs[2], published)
        return published

    for _ in range(3):
        run()
    graph = torch.cuda.CUDAGraph()
    with patch.object(scoring, "fp4_index_logits_paged", side_effect=record_scores):
        with torch.cuda.graph(graph):
            published = run()
    assert (
        len(captured_scores) == 3
    )  # all three runtime entrypoints took the paged path
    assert published.blocks.shape == (batch, published_blocks)
    mask = published.decode_candidates if is_verify else None
    assert captured_masks[:2] == [None, None]
    assert captured_masks[2] is mask
    for step, visible in enumerate([193, 0, 1, 7, 8, 9, 65, 193]):
        # -1 positions exercise zero-length padded rows, also for ratio 1.
        lens.copy_((visible - torch.arange(batch, device=q.device) % 6).clamp_min(0))
        positions.copy_(lens * ratio - 1)
        req.copy_(req.roll(1))
        # Decode relies on a block's positions being contiguous, verify does not.
        shuffled = slots[::6].roll(step if is_verify else step * 8, 1)
        req_table[:, : width * ratio : ratio] = (shuffled * ratio).int()
        page_table.copy_(req_table[req.long(), ::ratio] // ratio)
        q.neg_()
        for scores in captured_scores:
            scores.fill_(torch.inf)
        for out in outputs:
            out.page_indices.fill_(12345)
            if out.raw_indices is not None:
                out.raw_indices.fill_(12345)
        graph.replay()
        current_slots = req_table[req.long(), : width * ratio : ratio].long() // ratio
        source_scores = _reference_logits(q, weights, current_slots, lens, table)
        consumer_scores = _reference_logits(
            consumer_q, weights, current_slots, lens, table
        )
        for row, length in enumerate(lens.tolist()):
            blocks = published.blocks[row]
            blocks = blocks[blocks >= 0].long()
            _assert_best_blocks(
                blocks=blocks,
                scores=source_scores[row, :length],
                topk_blocks=topk_blocks,
            )
            keep = torch.isin(torch.arange(width, device=q.device) // 8, blocks)
            if is_verify:
                torch.testing.assert_close(mask[row, :width], keep)
            consumer_scores[row].masked_fill_(~keep, -torch.inf)
            for out, scores in zip(
                outputs, (source_scores, source_scores, consumer_scores)
            ):
                pages = out.page_indices[row]
                pages = pages[pages >= 0]
                # The shuffled request mapping is bijective within a row.
                selected = (current_slots[row, :, None] == pages[None, :]).nonzero()[
                    :, 0
                ]
                count = min(topk, int(torch.isfinite(scores[row]).sum()))
                assert pages.numel() == selected.unique().numel() == count
                torch.testing.assert_close(
                    scores[row, selected].sort().values,
                    scores[row].topk(count).values.sort().values,
                )
                expected_pages = torch.full_like(out.page_indices[row], -1)
                expected_pages[:count] = current_slots[
                    row, selected.sort().values
                ].int()
                torch.testing.assert_close(out.page_indices[row], expected_pages)
                if out.raw_indices is not None:
                    expected_raw = torch.full_like(out.raw_indices[row], -1)
                    expected_raw[:count] = selected.sort().values.int()
                    torch.testing.assert_close(out.raw_indices[row], expected_raw)
        for out in outputs[1:]:
            assert (out.page_indices[batch] == -1).all().item()
            if out.raw_indices is not None:
                assert (out.raw_indices[batch] == -1).all().item()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="Hopper paged indexer dispatch",
)
def test_hopper_decode_drops_blocks_past_the_budget():
    """Past 2,048 blocks a row loses whole blocks, while its partial newest block
    stays last: no position past the row's length may reach a consumer."""
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
    from sglang.srt.layers.attention.dsv4.v41_indexer import TopKSelector
    from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import (
        DenseBlocksBackend,
    )
    from sglang.srt.layers.attention.dsv4.v41_indexer.types import DecodeInputs

    width, topk, topk_blocks = 513 * PAGE_SIZE, 512, 2048
    q, weights, slots, lens, table = _make_logits_case(2, 32, width)
    req_table = slots[:1].int()
    positions = torch.empty_like(lens)
    out = torch.empty((2, 2, topk), device=q.device, dtype=torch.int32)
    source, consumer = (
        DecodeInputs(
            indexer=SimpleNamespace(
                queries=lambda q, freqs: q, head_weights=lambda x: x, index_topk=topk
            ),
            layer_id=0,
            compress_ratio=1,
            freqs_cis=torch.zeros(width, device=q.device),
            x=weights,
            q_lora=query,
            positions=positions,
            req_rows=torch.zeros(2, device=q.device, dtype=torch.int64),
            paged_metadata=SimpleNamespace(max_compressed_seq_len=width),
            is_verify=False,
            out_page_indices=pages,
        )
        for query, pages in zip((q, -q), out)
    )
    backend = DenseBlocksBackend(
        token_to_kv_pool=SimpleNamespace(
            get_index_k_with_scale_buffer=lambda layer: table
        ),
        req_to_token=req_table,
        candidate_topk_blocks=topk_blocks,
        candidate_block_size=8,
        use_deep_gemm_publish=False,
        use_deep_gemm_consume=False,
        selector=TopKSelector(DSATopKBackend.SGL_KERNEL),
    )

    def run():
        published = backend.publish_decode(source)
        backend.consume_decode(consumer, published)
        return published

    positions.copy_(lens - 1)
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        published = run()
    columns = torch.arange(width, device=q.device)
    position_of = torch.empty(
        table.shape[0] * PAGE_SIZE, device=q.device, dtype=torch.int64
    )
    for step, (visible, valid) in enumerate(
        [(16384, 16384), (16385, 16377), (32769, 16377)]
    ):
        live = (visible, 9)
        lens.copy_(torch.tensor(live))
        positions.copy_(lens - 1)
        req_table.copy_(slots[:1].roll(step * PAGE_SIZE, 1))
        graph.replay()
        rows = published.decode_candidates
        valid_lens = rows.valid_lens.tolist()
        assert valid_lens == [valid, 9]
        current = req_table.long().expand(2, -1)
        position_of[current[0]] = columns
        source_scores = _reference_logits(q, weights, current, lens, table)
        scores = _reference_logits(-q, weights, current, lens, table)
        for row, length in enumerate(valid_lens):
            blocks = published.blocks[row]
            blocks = blocks[blocks >= 0].sort().values.long()
            _assert_best_blocks(
                blocks=blocks,
                scores=source_scores[row, : live[row]],
                topk_blocks=topk_blocks,
            )
            candidates = (blocks[:, None] * 8 + columns[:8]).flatten()[:length]
            assert candidates[-1] == live[row] - 1
            assert torch.equal(
                rows.slots[row, :length].long(), current[row, candidates]
            )
            pages = consumer.out_page_indices[row]
            picked = position_of[pages[pages >= 0].long()]
            assert picked.numel() == min(topk, length)
            assert (picked.diff() > 0).all() and torch.isin(picked, candidates).all()
            torch.testing.assert_close(
                scores[row, picked].sort().values,
                scores[row, candidates].topk(picked.numel()).values.sort().values,
            )


@pytest.mark.parametrize(
    "bs,n,bpp",
    [(1024, 2049, 4), (1024, 2049, 2), (3, 17, 2), (0, 10, 4), (5, 9, 3)],
)
def test_expand_index_page_table_matches_cpu(bs, n, bpp):
    """The GPU expansion is bitwise the torch expression the CPU path runs; bpp 3
    stays on torch."""
    from sglang.srt.layers.attention.dsv4.metadata import expand_index_page_table

    def expand(t):
        return expand_index_page_table(
            t, full_page_size=64 * bpp, compress_ratio=1, index_page_size=64
        )

    torch.manual_seed(bs + n + bpp)
    t = torch.randint(0, 1 << 20, (2 * bs, n), device=get_device(), dtype=torch.int32)
    if bs and n >= 8:
        t[:, -3:] = -1
        t[0, :4] = t.new_tensor([2**31 - 1, 2**30, 2**29 + 7, -(2**31)])
    for table in (t[:bs], t[::2]):
        out = expand(table)
        assert out.dtype == torch.int32
        assert torch.equal(out.cpu(), expand(table.cpu()))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="Hopper FP8 decode",
)
@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("masked", [False, True])
def test_sm90_index_k_replay(ratio, masked):
    from sglang.kernels.ops.attention.dsv4 import sm90_index_k
    from sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant import (
        rope_tail_fake_quant_fp4,
    )

    batch, width, rope_dim = 8, 259, 64
    raw, weights, slots, lens, table = _make_logits_case(batch, 32, width)
    device = raw.device
    angle = torch.randn(batch, rope_dim // 2, device=device)
    freqs = torch.polar(torch.ones_like(angle), angle)
    page_scales = table[:, PAGE_SIZE * 64 :].view(-1, PAGE_SIZE, 4)
    page_scales.add_(torch.tensor([0, 3, 5, 7], device=device, dtype=torch.uint8))
    req = torch.arange(batch, device=device, dtype=torch.int32)
    mapping = torch.zeros((batch, width * ratio), device=device, dtype=torch.int32)
    mapping[:, ::ratio] = (slots * ratio).int()
    mask = torch.rand(batch, width, device=device) > 0.3 if masked else None
    if masked:
        mask[-1].zero_()
    side = table.new_empty((table.shape[0], PAGE_SIZE * 132))
    physical = torch.arange(table.shape[0] * PAGE_SIZE, device=device)

    def run():
        sm90_index_k.expand_keys(table, side, physical, PAGE_SIZE)
        query, scales = sm90_index_k.prepare_query(raw, freqs, rope_dim)
        return sm90_index_k.score(
            query,
            scales,
            weights,
            req,
            mapping,
            lens,
            side,
            PAGE_SIZE,
            width,
            ratio,
            mask,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    for _ in range(2):
        graph.replay()
        q = rope_tail_fake_quant_fp4(raw, freqs, rope_dim)
        expected = _reference_logits(q, weights, slots[req.long()], lens, table)
        visible = torch.arange(width, device=device)[None, :] < lens[:, None]
        if mask is not None:
            expected.masked_fill_(~mask, -torch.inf)
        torch.testing.assert_close(actual[visible], expected[visible], atol=0, rtol=0)
        # Reuse physical slots, change request order and advance ragged lengths
        # without changing graph pointers. Include a completely zero query.
        table[:, : PAGE_SIZE * 64].bitwise_xor_(0x88)
        req.copy_(req.roll(1))
        lens.copy_(lens.roll(2))
        if masked:
            mask.logical_not_()
        raw[0].zero_()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="Hopper FP8 decode",
)
def test_sm90_index_k_reserved_and_reused_slots():
    from sglang.kernels.ops.attention.dsv4.sm90_index_k import expand_keys

    page = PAGE_SIZE
    source = torch.zeros((2, page * 68), device="cuda", dtype=torch.uint8)
    side = source.new_full((2, page * 132), 0xAB)
    payload = side[:, : page * 128].view(2, page, 128)
    scales = side[:, page * 128 :].view(2, page, 4)
    slots = torch.tensor([-1, 0, 1, page], device=side.device)
    for byte, values, exponents in [
        (0x71, (0.5, 6.0), [123, 124, 125, 126]),
        (0x8E, (-4.0, -0.0), [127, 125, 128, 126]),
    ]:
        scale = torch.tensor(exponents, device=side.device)
        source[:, page * 64 :].view(2, page, 4)[:] = scale
        source[:, : page * 64].fill_(byte)
        expand_keys(source, side, slots, page, skip_zero=True)
        reference = torch.tensor(values, device=side.device).repeat(64)
        factors = torch.exp2((scale - scale.max() + 6).float())
        reference *= factors.repeat_interleave(32)
        expected = reference.to(torch.float8_e4m3fn).float()
        for p, pos in [(0, 1), (1, 0)]:
            torch.testing.assert_close(
                payload[p, pos].view(torch.float8_e4m3fn).float(), expected
            )
            assert scales[p, pos].tolist() == [max(exponents)] * 4
        untouched = torch.ones((2, page), device=side.device, dtype=torch.bool)
        untouched[0, 1] = untouched[1, 0] = False
        assert (payload[untouched] == 0xAB).all() and (scales[untouched] == 0xAB).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
