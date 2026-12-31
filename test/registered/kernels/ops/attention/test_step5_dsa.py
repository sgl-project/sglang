import sys

import pytest
import torch

from sglang.kernels.ops.attention.deep_select import is_deep_select_supported
from sglang.kernels.ops.attention.step5_dsa_indexer import (
    STEP5_PAGE_SIZE,
    deepselect_score_width,
    step5_dsa_append_ring,
    step5_dsa_indexer_norm_rope,
    step5_dsa_select_blocks,
)
from sglang.kernels.ops.attention.step5_dsa_sparse_attention import (
    step5_dsa_sparse_attention,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels import step5_dsa_reference as ref

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not is_deep_select_supported(), reason="requires a DeepSelect-capable GPU"
)

REGION, TOPK, INDEX_DIM, ROPE_DIM = 8, 512, 256, 32


def _request_mapping(num_requests: int, capacity: int) -> torch.Tensor:
    starts = STEP5_PAGE_SIZE * (1 + torch.arange(num_requests + 1) * capacity // 64)
    mapping = starts[:, None] + torch.arange(capacity)
    mapping[0] = 0
    return mapping.to(device="cuda", dtype=torch.int32)


def _rope_cache(max_positions: int) -> torch.Tensor:
    inv_freq = 1.0 / (10000 ** (torch.arange(0, ROPE_DIM, 2).float() / ROPE_DIM))
    angles = torch.arange(max_positions).float()[:, None] * inv_freq
    return torch.cat((angles.cos(), angles.sin()), -1).bfloat16().cuda()


@pytest.mark.parametrize("heads", [2, 4])
def test_indexer_norm_rope_matches_reference(heads):
    torch.manual_seed(0)
    tokens = 37
    q = torch.randn(tokens, heads, INDEX_DIM, device="cuda").bfloat16()
    k = torch.randn(tokens, 1, INDEX_DIM, device="cuda").bfloat16()
    weights = dict(
        q_weight=torch.randn(INDEX_DIM, device="cuda").bfloat16() * 0.1,
        k_weight=torch.randn(INDEX_DIM, device="cuda").bfloat16(),
        k_bias=torch.randn(INDEX_DIM, device="cuda").bfloat16() * 0.1,
        cache=_rope_cache(4096),
        positions=torch.randint(0, 4096, (tokens,), device="cuda"),
        eps=1e-5,
    )
    q_out, k_out = step5_dsa_indexer_norm_rope(q, k, **weights)
    q_ref, k_ref = ref.indexer_norm_rope(q, k, **weights)
    torch.testing.assert_close(q_out, q_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_out, k_ref, atol=2e-2, rtol=2e-2)


def _plan(*, slots, bases, lengths, mapping):
    rows = slots.numel()
    blocks = int(((bases % REGION + lengths) // REGION).max())
    offsets = torch.arange(blocks, device="cuda")[:, None]
    logical = (bases // REGION + offsets) * REGION
    physical = mapping[slots, logical.clamp_max(mapping.shape[1] - 1)].long()
    valid = torch.ones(rows, dtype=torch.bool, device="cuda")
    return dict(
        slots=slots,
        bases=bases,
        sources=torch.cumsum(lengths, 0) - lengths,
        lengths=lengths,
        active=valid,
        admitted=valid,
        count_valid=valid[:1],
        physical_blocks=(physical // REGION).contiguous(),
    )


def _append(plan, state, index_key, logits):
    rows = plan["slots"].numel()
    step5_dsa_append_ring(
        **plan,
        enabled=torch.empty(rows, dtype=torch.bool, device="cuda"),
        success=torch.empty(rows, dtype=torch.bool, device="cuda"),
        index_key=index_key,
        compression_logits=logits,
        **state,
        region_size=REGION,
    )


def test_ring_compression_matches_reference():
    torch.manual_seed(1)
    capacity, prefill, decode_steps = 256, (20, 13), 25
    mapping = _request_mapping(len(prefill), capacity)
    num_pages = int(mapping.max()) // STEP5_PAGE_SIZE + 2
    compressed = torch.zeros(
        num_pages, STEP5_PAGE_SIZE // REGION, 1, INDEX_DIM, dtype=torch.uint8
    ).cuda()
    num_slots = mapping.shape[0]
    state = dict(
        index_key_ring=torch.empty(num_slots, REGION, 1, INDEX_DIM).bfloat16().cuda(),
        compression_logits_ring=torch.empty(num_slots, REGION, 1, INDEX_DIM)
        .bfloat16()
        .cuda(),
        ring_positions=torch.full((num_slots, REGION), -1, device="cuda"),
        compressed_index_keys=compressed,
    )
    lengths = [n + decode_steps for n in prefill]
    keys = [torch.randn(n, 1, INDEX_DIM, device="cuda").bfloat16() for n in lengths]
    logits = [torch.randn(n, 1, INDEX_DIM, device="cuda").bfloat16() for n in lengths]
    slots = torch.arange(1, len(prefill) + 1, device="cuda")

    plan = _plan(
        slots=slots,
        bases=torch.zeros_like(slots),
        lengths=torch.tensor(prefill, device="cuda"),
        mapping=mapping,
    )
    _append(
        plan,
        state,
        torch.cat([k[:n] for k, n in zip(keys, prefill)]),
        torch.cat([z[:n] for z, n in zip(logits, prefill)]),
    )
    for step in range(decode_steps):
        plan = _plan(
            slots=slots,
            bases=torch.tensor([n + step for n in prefill], device="cuda"),
            lengths=torch.ones_like(slots),
            mapping=mapping,
        )
        _append(
            plan,
            state,
            torch.stack([k[n + step] for k, n in zip(keys, prefill)]).contiguous(),
            torch.stack([z[n + step] for z, n in zip(logits, prefill)]).contiguous(),
        )

    blocks = compressed.view(-1, INDEX_DIM).view(torch.float8_e4m3fn)
    for request, (key, logit) in enumerate(zip(keys, logits)):
        for region in range(key.shape[0] // REGION):
            tokens = slice(region * REGION, (region + 1) * REGION)
            address = int(mapping[request + 1, region * REGION]) // REGION
            expected = ref.compress_region(key[tokens, 0], logit[tokens, 0])
            torch.testing.assert_close(
                blocks[address].float(), expected.float(), atol=1e-2, rtol=0.13
            )


def _ring_state(num_slots, capacity, num_pages):
    return dict(
        index_key_ring=torch.empty(num_slots, capacity, 1, INDEX_DIM).bfloat16().cuda(),
        compression_logits_ring=torch.empty(num_slots, capacity, 1, INDEX_DIM)
        .bfloat16()
        .cuda(),
        ring_positions=torch.full((num_slots, capacity), -1, device="cuda"),
        compressed_index_keys=torch.zeros(
            num_pages, STEP5_PAGE_SIZE // REGION, 1, INDEX_DIM, dtype=torch.uint8
        ).cuda(),
    )


def test_rejected_verify_tokens_leave_compressed_keys_unchanged():
    torch.manual_seed(4)
    width, prefill, length = 4, (21, 30), 120
    mapping = _request_mapping(len(prefill), 256)
    num_pages = int(mapping.max()) // STEP5_PAGE_SIZE + 2
    num_slots = mapping.shape[0]
    slots = torch.arange(1, len(prefill) + 1, device="cuda")
    keys = [
        torch.randn(length, 1, INDEX_DIM, device="cuda").bfloat16() for _ in prefill
    ]
    logits = [
        torch.randn(length, 1, INDEX_DIM, device="cuda").bfloat16() for _ in prefill
    ]

    def prefill_into(state):
        plan = _plan(
            slots=slots,
            bases=torch.zeros_like(slots),
            lengths=torch.tensor(prefill, device="cuda"),
            mapping=mapping,
        )
        _append(
            plan,
            state,
            torch.cat([k[:n] for k, n in zip(keys, prefill)]),
            torch.cat([z[:n] for z, n in zip(logits, prefill)]),
        )

    decoded = _ring_state(num_slots, REGION, num_pages)
    prefill_into(decoded)
    for step in range(length - max(prefill)):
        plan = _plan(
            slots=slots,
            bases=torch.tensor([n + step for n in prefill], device="cuda"),
            lengths=torch.ones_like(slots),
            mapping=mapping,
        )
        _append(
            plan,
            decoded,
            torch.stack([k[n + step] for k, n in zip(keys, prefill)]).contiguous(),
            torch.stack([z[n + step] for z, n in zip(logits, prefill)]).contiguous(),
        )

    verified = _ring_state(num_slots, 16, num_pages)
    prefill_into(verified)
    bases = list(prefill)
    while max(bases) + width <= length:
        window_keys, window_logits = [], []
        accepted = torch.randint(1, width + 1, (len(prefill),)).tolist()
        for request, base in enumerate(bases):
            k = keys[request][base : base + width].clone()
            z = logits[request][base : base + width].clone()
            k[accepted[request] :] = torch.randn_like(k[accepted[request] :])
            z[accepted[request] :] = torch.randn_like(z[accepted[request] :])
            window_keys.append(k)
            window_logits.append(z)
        plan = _plan(
            slots=slots,
            bases=torch.tensor(bases, device="cuda"),
            lengths=torch.full_like(slots, width),
            mapping=mapping,
        )
        _append(plan, verified, torch.cat(window_keys), torch.cat(window_logits))
        bases = [base + a for base, a in zip(bases, accepted)]

    decoded_lengths = [n + length - max(prefill) for n in prefill]
    for request, base in enumerate(bases):
        for region in range(min(base, decoded_lengths[request]) // REGION):
            address = int(mapping[request + 1, region * REGION]) // REGION
            got = verified["compressed_index_keys"].view(-1, INDEX_DIM)[address]
            want = decoded["compressed_index_keys"].view(-1, INDEX_DIM)[address]
            assert torch.equal(got, want), (request, region)

    rollback = _ring_state(2, 16, num_pages)
    one = torch.tensor([1], device="cuda")
    for base, n in ((0, 68), (68, 4), (72, 4), (71, 4)):
        plan = _plan(
            slots=one,
            bases=torch.tensor([base], device="cuda"),
            lengths=torch.tensor([n], device="cuda"),
            mapping=mapping,
        )
        _append(plan, rollback, keys[0][base : base + n], logits[0][base : base + n])
    torch.cuda.synchronize()


def test_region_compression_shares_one_shift_across_channels():
    mapping = _request_mapping(1, 64)
    num_pages = int(mapping.max()) // STEP5_PAGE_SIZE + 2
    compressed = torch.zeros(
        num_pages, STEP5_PAGE_SIZE // REGION, 1, INDEX_DIM, dtype=torch.uint8
    ).cuda()
    state = dict(
        index_key_ring=torch.empty(2, REGION, 1, INDEX_DIM).bfloat16().cuda(),
        compression_logits_ring=torch.empty(2, REGION, 1, INDEX_DIM).bfloat16().cuda(),
        ring_positions=torch.full((2, REGION), -1, device="cuda"),
        compressed_index_keys=compressed,
    )
    keys = torch.ones(REGION, 1, INDEX_DIM, device="cuda").bfloat16()
    logits = torch.zeros(REGION, 1, INDEX_DIM, device="cuda").bfloat16()
    logits[:, :, 0] = 64
    slots = torch.ones(1, dtype=torch.int64, device="cuda")
    plan = _plan(
        slots=slots,
        bases=torch.zeros_like(slots),
        lengths=torch.full_like(slots, REGION),
        mapping=mapping,
    )
    _append(plan, state, keys, logits)

    address = int(mapping[1, 0]) // REGION
    got = compressed.view(-1, INDEX_DIM).view(torch.float8_e4m3fn)[address]
    expected = ref.compress_region(keys[:, 0], logits[:, 0])
    assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8))
    assert got[0].float() == 1 and not got[1:].float().any()


def _selection_inputs(positions):
    torch.manual_seed(2)
    rows = len(positions)
    capacity = (max(positions) // 64 + 2) * 64
    mapping = _request_mapping(rows, capacity)
    num_pages = int(mapping.max()) // STEP5_PAGE_SIZE + 2
    num_blocks = num_pages * (STEP5_PAGE_SIZE // REGION)
    compressed = torch.randn(num_blocks, INDEX_DIM, device="cuda").to(
        torch.float8_e4m3fn
    )
    return dict(
        mapping=mapping,
        compressed=compressed,
        row_to_req=torch.arange(1, rows + 1, dtype=torch.int32, device="cuda"),
        positions=torch.tensor(positions, dtype=torch.int32, device="cuda"),
        index_q=torch.randn(rows, 4, INDEX_DIM, device="cuda").bfloat16(),
        index_weights=torch.rand(rows, 4, device="cuda") + 0.1,
    )


def _select(inputs):
    positions, row_to_req = inputs["positions"], inputs["row_to_req"]
    rows = positions.numel()
    score_width = -(-(int(positions.max()) + 1) // REGION)
    use_deepselect = score_width > TOPK
    if use_deepselect:
        score_width = deepselect_score_width(score_width)
    workspace = dict(
        indexer_logits=torch.empty(rows, score_width, device="cuda"),
        ids=torch.empty(rows, TOPK + 1, dtype=torch.int32, device="cuda"),
        packed=torch.empty(rows, TOPK + 1, dtype=torch.int64, device="cuda"),
        counts=torch.empty(rows, dtype=torch.int32, device="cuda"),
        lengths=torch.empty(rows, dtype=torch.int32, device="cuda"),
        topk_lengths=torch.where(row_to_req > 0, positions // REGION, 0).int(),
        topk_ids=torch.empty(rows, TOPK, dtype=torch.int32, device="cuda"),
    )
    step5_dsa_select_blocks(
        index_q=inputs["index_q"],
        index_weights=inputs["index_weights"],
        compressed_index_keys=inputs["compressed"]
        .view(torch.uint8)
        .view(-1, STEP5_PAGE_SIZE // REGION, 1, INDEX_DIM),
        req_to_token=inputs["mapping"],
        row_to_req=row_to_req,
        positions=positions,
        tiles=((0, rows),),
        use_deepselect=use_deepselect,
        **workspace,
        topk_size=TOPK,
        region_size=REGION,
    )
    return workspace


def _expected_blocks(inputs, row):
    position = int(inputs["positions"][row])
    history = position // REGION
    if history <= TOPK:
        selected = list(range(history))
    else:
        mapping = inputs["mapping"][row + 1]
        addresses = mapping[torch.arange(history, device="cuda") * REGION].long()
        scores = ref.block_scores(
            inputs["index_q"][row],
            inputs["index_weights"][row],
            inputs["compressed"][addresses // REGION],
        )
        selected = sorted(scores.topk(TOPK).indices.tolist())
    return selected + [history]


@pytest.mark.parametrize("positions", [[5, 100, 300], [100, 4100, 6000]])
def test_selection_and_sparse_attention_match_reference(positions):
    inputs = _selection_inputs(positions)
    workspace = _select(inputs)
    rows, heads, head_dim = len(positions), 16, 192
    num_tokens = int(inputs["mapping"].max()) + 1
    q = torch.randn(rows, heads, head_dim, device="cuda").bfloat16()
    k_cache = torch.randn(num_tokens, 1, head_dim, device="cuda").bfloat16()
    v_cache = torch.randn(num_tokens, 1, head_dim, device="cuda").bfloat16()
    scale = head_dim**-0.5
    out = step5_dsa_sparse_attention(
        q,
        k_cache,
        v_cache,
        packed=workspace["packed"],
        counts=workspace["counts"],
        lengths=workspace["lengths"],
        out=torch.empty_like(q),
        scale=scale,
        region_size=REGION,
    )
    for row in range(rows):
        expected = _expected_blocks(inputs, row)
        count = int(workspace["counts"][row])
        assert workspace["ids"][row, :count].tolist() == expected
        position = int(inputs["positions"][row])
        logical = torch.tensor(expected, device="cuda")[:, None] * REGION
        logical = (logical + torch.arange(REGION, device="cuda")).flatten()
        logical = logical[logical <= position]
        slots = inputs["mapping"][row + 1, logical].long()
        expected_out = ref.sparse_attention(
            q[row], k_cache, v_cache, token_slots=slots, scale=scale
        )
        torch.testing.assert_close(out[row], expected_out, atol=2e-2, rtol=2e-2)


def test_selection_is_deterministic():
    inputs = _selection_inputs([100, 4100, 6000])
    first = _select(inputs)
    second = _select(inputs)
    assert torch.equal(first["packed"], second["packed"])
    assert torch.equal(first["counts"], second["counts"])


def test_sparse_attention_fp8_kv_with_scales_matches_reference():
    positions = [5, 100, 300]
    inputs = _selection_inputs(positions)
    workspace = _select(inputs)
    rows, heads, head_dim = len(positions), 16, 192
    num_tokens = int(inputs["mapping"].max()) + 1
    q = torch.randn(rows, heads, head_dim, device="cuda").bfloat16()
    k_cache = torch.randn(num_tokens, 1, head_dim, device="cuda").to(
        torch.float8_e4m3fn
    )
    v_cache = torch.randn(num_tokens, 1, head_dim, device="cuda").to(
        torch.float8_e4m3fn
    )
    k_scale, v_scale = 0.35, 0.65
    scale = head_dim**-0.5
    out = step5_dsa_sparse_attention(
        q,
        k_cache,
        v_cache,
        packed=workspace["packed"],
        counts=workspace["counts"],
        lengths=workspace["lengths"],
        out=torch.empty_like(q),
        scale=scale,
        region_size=REGION,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    k_ref = k_cache.bfloat16() * k_scale
    v_ref = v_cache.bfloat16() * v_scale
    for row in range(rows):
        expected = _expected_blocks(inputs, row)
        position = int(inputs["positions"][row])
        logical = torch.tensor(expected, device="cuda")[:, None] * REGION
        logical = (logical + torch.arange(REGION, device="cuda")).flatten()
        logical = logical[logical <= position]
        slots = inputs["mapping"][row + 1, logical].long()
        expected_out = ref.sparse_attention(
            q[row], k_ref, v_ref, token_slots=slots, scale=scale
        )
        torch.testing.assert_close(out[row], expected_out, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
