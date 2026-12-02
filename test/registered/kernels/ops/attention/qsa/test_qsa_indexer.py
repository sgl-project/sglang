"""Fused QSA indexer-prep kernels must match the eager indexer path bit-for-bit,
up to rare last-ulp RMSNorm flips (see assert_bit_comparable). With an fp8
indexer cache the same rows are cast to e4m3 at the store, so a bf16 last-ulp
flip may move the e4m3 code by one step (see assert_fp8_within_one_ulp)."""

from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")

from sglang.srt.layers.attention.qsa.kernel import (
    average_pool_qsa_keys,
    expand_qsa_block_indices,
    torch_expand_qsa_block_indices,
)
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs

HEAD_DIM = 128
NUM_Q_HEADS = 4
RATIO = 4
HIDDEN = 2560
EPS = 1e-6


@pytest.fixture(autouse=True)
def runtime_context():
    publish(ServerArgs(model_path="dummy"), role="test")
    try:
        yield
    finally:
        reset_context()


def _make_config():
    return SimpleNamespace(
        indexer_n_heads=NUM_Q_HEADS,
        indexer_kv_heads=1,
        indexer_head_dim=HEAD_DIM,
        indexer_budget=2048,
        indexer_compress_ratio=RATIO,
        hidden_size=HIDDEN,
        rms_norm_eps=EPS,
    )


def _make_rotary(mrope_section, mrope_interleaved, device, dtype=torch.bfloat16):
    return MRotaryEmbedding(
        head_size=HEAD_DIM,
        rotary_dim=HEAD_DIM,
        max_position_embeddings=32768,
        base=1000000,
        is_neox_style=True,
        dtype=dtype,
        mrope_section=mrope_section,
        mrope_interleaved=mrope_interleaved,
    )


def _make_indexer(rotary, device, dtype=torch.bfloat16):
    # Build under the model dtype like ModelRunner does; device-only .to()
    # afterwards so the fp32 cos_sin_cache buffer keeps its dtype.
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        indexer = QSAIndexer(
            _make_config(), layer_id=0, quant_config=None, rotary_emb=rotary
        )
        indexer.to(device=device)
    finally:
        torch.set_default_dtype(prev_dtype)
    with torch.no_grad():
        out_features = (NUM_Q_HEADS + 1) * HEAD_DIM
        indexer.index_qk_proj.weight.data.copy_(
            torch.randn(out_features, HIDDEN, device=device, dtype=dtype) * 0.02
        )
        for norm in (indexer.q_layernorm, indexer.k_layernorm):
            w = torch.randn(HEAD_DIM, device=device, dtype=dtype) * 0.1
            norm._weight_loader(norm.weight, w)
    return indexer


class FakePool:
    """Minimal stand-in for the QSA KV pool buffers used by the indexer."""

    index_state_dtype = torch.bfloat16

    def __init__(
        self,
        num_slots,
        num_compressed,
        device,
        dtype=torch.bfloat16,
        compressed_dtype=None,
    ):
        # Ring in the compute dtype, compressed cache and index Q in the storage dtype.
        self.qsa_compressed_dtype = compressed_dtype or dtype
        self.key_state = torch.zeros(num_slots, 1, HEAD_DIM, dtype=dtype, device=device)
        self.qsa_rope_position_buffer = torch.zeros(
            num_slots, 3, dtype=torch.int64, device=device
        )
        self.compressed = torch.zeros(
            num_compressed, 1, HEAD_DIM, dtype=self.qsa_compressed_dtype, device=device
        )

    def get_qsa_key_state_buffer(self, layer_id):
        return self.key_state

    def set_qsa_key_state_buffer(self, layer_id, loc, token_k):
        self.key_state[loc.long()] = token_k.to(self.key_state.dtype)

    def set_qsa_rope_position_buffer(self, loc, positions):
        positions = positions.long()
        if positions.ndim == 1:
            positions = positions.unsqueeze(0).expand(3, -1)
        self.qsa_rope_position_buffer[loc.long()] = positions.transpose(0, 1)

    def get_qsa_rope_position_buffer(self, loc):
        return self.qsa_rope_position_buffer[loc.long()]

    def get_qsa_compressed_k_buffer(self, layer_id):
        return self.compressed

    def set_qsa_compressed_k_buffer(self, layer_id, loc, compressed_k):
        self.compressed[loc.long()] = compressed_k.to(self.compressed.dtype)


def assert_bit_comparable(actual, expected, max_frac=1e-5, max_abs=0.02):
    """Eager RMSNorm (flashinfer CuTe DSL) reduces in an unreproducible order,
    so ~1 row in 30k flips by 1-2 bf16 ulp; max_frac and max_abs bound that."""
    diff = (actual.float() - expected.float()).abs()
    mismatches = int((diff > 0).sum())
    allowed = max(16, int(max_frac * actual.numel()))
    assert mismatches <= allowed, f"{mismatches} mismatched elements"
    if mismatches:
        peak = diff.max().item()
        assert peak <= max_abs, f"largest deviation {peak} exceeds {max_abs}"


def assert_fp8_within_one_ulp(actual, expected):
    """One e4m3 code step, or 2^-8 absolute for subnormals and sign crossings."""
    assert actual.dtype == expected.dtype == torch.float8_e4m3fn
    code_diff = (
        actual.view(torch.uint8).int() - expected.view(torch.uint8).int()
    ).abs()
    abs_diff = (actual.float() - expected.float()).abs()
    bad = int((~((code_diff <= 1) | (abs_diff <= 2**-8))).sum())
    assert bad == 0, f"{bad} fp8 elements differ by more than one ulp"


def _eager_compress_reference(indexer, pool, group_locs, write_locs):
    """The pre-fusion compression chain, via the indexer's own helpers."""
    key_groups = pool.get_qsa_key_state_buffer(0)[group_locs.long()]
    pooled = average_pool_qsa_keys(key_groups)
    rope_positions = indexer._rope_from_matrix(
        pool.get_qsa_rope_position_buffer(group_locs[:, 0])
    )
    normalized = indexer.normalize_compressed_keys(pooled, rope_positions)
    pool.set_qsa_compressed_k_buffer(0, write_locs, normalized)


@pytest.mark.parametrize("num_groups", [1, 5, 2000])
@pytest.mark.parametrize(
    "mrope_section, mrope_interleaved",
    [([24, 20, 20], True), ([24, 20, 20], False), (None, False)],
)
@pytest.mark.parametrize("compressed_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_fused_compress_matches_eager(
    num_groups, mrope_section, mrope_interleaved, compressed_dtype
):
    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.manual_seed(num_groups)
    rotary = _make_rotary(mrope_section, mrope_interleaved, device, dtype)
    indexer = _make_indexer(rotary, device, dtype)

    pool_ref = FakePool(8192, 4096, device, dtype, compressed_dtype)
    pool_new = FakePool(8192, 4096, device, dtype, compressed_dtype)
    pool_new.key_state.copy_(
        pool_ref.key_state.copy_(
            torch.randn(8192, 1, HEAD_DIM, device=device, dtype=dtype)
        )
    )
    positions = torch.randint(0, 30000, (8192, 3), device=device)
    pool_new.qsa_rope_position_buffer.copy_(positions)
    pool_ref.qsa_rope_position_buffer.copy_(positions)

    # Random groups; slot 0 doubles as the CUDA-graph dummy write target, so
    # allow repeats there too.
    group_locs = torch.randint(0, 8192, (num_groups, RATIO), device=device).to(
        torch.int32
    )
    write_locs = torch.randperm(4096, device=device)[:num_groups].to(torch.int32)

    _eager_compress_reference(indexer, pool_ref, group_locs, write_locs)
    indexer._fused_compress_store(pool_new, group_locs, write_locs)

    if compressed_dtype == torch.float8_e4m3fn:
        assert_fp8_within_one_ulp(pool_new.compressed, pool_ref.compressed)
    else:
        assert_bit_comparable(pool_new.compressed, pool_ref.compressed)


def _run_interleave_compress(indexer, pool, raw, members, rope, pending, writes):
    from sglang.kernels.ops.attention.qsa_indexer import (
        qsa_index_k_interleave_compress_store,
    )

    rotary = indexer.rotary_emb
    device = raw.device
    gathered = raw.new_zeros((4, (raw.shape[0] + 3) // 4, HEAD_DIM))
    for rank in range(4):
        shard = raw[rank::4, 0]
        gathered[rank, : shard.shape[0]].copy_(shard)
    qsa_index_k_interleave_compress_store(
        gathered.view(-1, HEAD_DIM),
        members,
        rope,
        pending,
        pool.key_state.view(-1, HEAD_DIM),
        pool.qsa_rope_position_buffer,
        rotary.cos_sin_cache,
        indexer._rope_axis_map(device),
        indexer.k_layernorm.weight.data,
        writes,
        pool.compressed.view(-1, HEAD_DIM),
        4,
        RATIO,
        RATIO,
        rotary.rotary_dim,
        indexer.k_layernorm.variance_epsilon,
        rotary.is_neox_style,
    )


@pytest.mark.parametrize("compressed_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_interleave_compress_matches_reference(compressed_dtype):
    device = torch.device("cuda")
    torch.manual_seed(1)
    rotary = _make_rotary([24, 20, 20], True, device)
    indexer = _make_indexer(rotary, device)
    ref = FakePool(16, 16, device, compressed_dtype=compressed_dtype)
    actual = FakePool(16, 16, device, compressed_dtype=compressed_dtype)
    raw = torch.randn(15, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
    positions = torch.arange(45, device=device).reshape(3, 15)
    rope = positions.T.contiguous()
    members = torch.tensor([0, 8], device=device)
    writes = torch.tensor([2, 6], dtype=torch.int32, device=device)
    pending = torch.tensor(
        [0, 1, 2, 3, 4, 8, 9, 10, 0, 1, 2, 3, 12, 13, 14], device=device
    )
    metadata = SimpleNamespace(
        token_to_kv_pool=ref,
        compress_member_rows=members,
        compress_group_positions=members + RATIO - 1,
        write_locs=writes,
        extend_rope_matrix=rope,
        is_cuda_graph=False,
    )
    indexer.update_key_state_and_compress(
        raw, positions[0], positions, metadata, state_slots=pending
    )
    _run_interleave_compress(indexer, actual, raw, members, rope, pending, writes)
    if compressed_dtype == torch.float8_e4m3fn:
        assert_fp8_within_one_ulp(actual.compressed, ref.compressed)
    else:
        assert_bit_comparable(actual.compressed, ref.compressed)
    torch.testing.assert_close(actual.key_state[RATIO:], ref.key_state[RATIO:])
    torch.testing.assert_close(
        actual.qsa_rope_position_buffer[RATIO:], ref.qsa_rope_position_buffer[RATIO:]
    )


@pytest.mark.parametrize("compressed_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("completion", ["extend", "paged"])
def test_interleave_pending_only_then_compress(compressed_dtype, completion):
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(4)
    indexer = _make_indexer(_make_rotary([24, 20, 20], True, device), device)
    reference = FakePool(12, 8, device, compressed_dtype=compressed_dtype)
    actual = FakePool(12, 8, device, compressed_dtype=compressed_dtype)
    raw = torch.randn(
        6, 1, HEAD_DIM, dtype=torch.bfloat16, device=device, generator=generator
    )
    rope = torch.arange(18, device=device).reshape(6, 3)
    pending_slots = torch.tensor([0, 1, 4, 5], device=device)
    no_members = pending_slots[:0]
    no_writes = no_members.to(torch.int32)
    reserved_keys = torch.full_like(actual.key_state[:RATIO], 7)
    reserved_rope = torch.full_like(actual.qsa_rope_position_buffer[:RATIO], 11)
    actual.key_state[:RATIO].copy_(reserved_keys)
    actual.qsa_rope_position_buffer[:RATIO].copy_(reserved_rope)

    _run_interleave_compress(
        indexer, actual, raw[:4], no_members, rope[:4], pending_slots, no_writes
    )
    reference.set_qsa_key_state_buffer(0, pending_slots[2:], raw[2:4])
    reference.set_qsa_rope_position_buffer(pending_slots[2:], rope[2:4].T)
    torch.testing.assert_close(actual.key_state[RATIO:], reference.key_state[RATIO:])
    torch.testing.assert_close(
        actual.qsa_rope_position_buffer[RATIO:],
        reference.qsa_rope_position_buffer[RATIO:],
    )
    torch.testing.assert_close(actual.compressed.float(), reference.compressed.float())

    writes = torch.tensor([2], dtype=torch.int32, device=device)
    group_positions = rope.new_tensor([RATIO - 1])
    if completion == "extend":
        # A group-aligned extend supplies all four keys in the new gather.
        members = rope.new_tensor([0])
        discard_slots = torch.arange(RATIO, device=device)
        metadata = SimpleNamespace(
            token_to_kv_pool=reference,
            compress_member_rows=members,
            compress_group_positions=group_positions,
            extend_rope_matrix=rope[2:],
            write_locs=writes,
            is_cuda_graph=False,
        )
        indexer.update_key_state_and_compress(
            raw[2:], discard_slots, rope[2:].T, metadata, state_slots=discard_slots
        )
        _run_interleave_compress(
            indexer, actual, raw[2:], members, rope[2:], discard_slots, writes
        )
    else:
        # Paged continuation completes the group from the ring.
        group_slots = torch.arange(4, 8, device=device)
        for pool in (reference, actual):
            metadata = SimpleNamespace(
                token_to_kv_pool=pool,
                compress_member_rows=None,
                compress_group_positions=group_positions,
                compress_group_ring_locs=group_slots[None, :],
                write_locs=writes,
                is_cuda_graph=False,
            )
            indexer.update_key_state_and_compress(
                raw[4:],
                group_slots[-2:] % RATIO,
                rope[4:].T,
                metadata,
                state_slots=group_slots[-2:],
            )
    assert torch.count_nonzero(reference.compressed[2].float()).item() > 0
    if compressed_dtype == torch.float8_e4m3fn:
        assert_fp8_within_one_ulp(actual.compressed, reference.compressed)
    else:
        assert_bit_comparable(actual.compressed, reference.compressed)
    torch.testing.assert_close(actual.key_state[:RATIO], reserved_keys)
    torch.testing.assert_close(actual.qsa_rope_position_buffer[:RATIO], reserved_rope)


def test_prepare_qsa_compacts_mapped_slots():
    from sglang.kernels.ops.attention.qsa_flashattn import _prepare_qsa

    device = torch.device("cuda")
    indices = torch.tensor(
        [
            [-1, 2, 0, 3, 1, -1, 5, 2],
            [-1, 2, 4, 3, 1, 7, -1, 0],
            [-1, -1, 3, 4, 5, 6, 7, 9],
            [4, 2, -1, 0, 1, -1, -1, -1],
        ],
        dtype=torch.int32,
        device=device,
    )
    table = torch.tensor([[2, 3, -1, 20, 5], [11, 8, 12, -1, 7]], device=device)
    batches = torch.tensor([0, 1, 0, 1], device=device)
    requests = torch.tensor([1, 0], device=device)
    lengths = torch.tensor([3, 5], device=device)
    slots = torch.full_like(indices, -1)
    counts = torch.empty(4, dtype=torch.int32, device=device)
    _prepare_qsa[(4,)](
        None,
        indices,
        table,
        batches,
        requests,
        lengths,
        None,
        slots,
        counts,
        1,
        8,
        table.shape[1],
        16,
        True,
        False,
        1,
        8,
    )
    assert counts.tolist() == [4, 3, 0, 3]
    assert slots.tolist() == [
        [12, 11, 8, 12, -1, -1, -1, -1],
        [5, 3, 2, -1, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1, -1, -1, -1],
        [5, 2, 3, -1, -1, -1, -1, -1],
    ]


def test_fused_q_prep_fp8_matches_eager_cast():
    """fp8 Q from the fused prep must match the eager Q cast at the end (one ulp)."""
    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.manual_seed(11)
    rotary = _make_rotary([24, 20, 20], True, device, dtype)
    indexer = _make_indexer(rotary, device, dtype)
    tokens = 300
    hidden = torch.randn(tokens, HIDDEN, device=device, dtype=dtype)
    positions = (
        torch.arange(5000, 5000 + tokens, device=device)
        .unsqueeze(0)
        .expand(3, -1)
        .contiguous()
    )
    qk, _ = indexer.index_qk_proj(hidden)
    q_ref = indexer.q_layernorm(qk[:, : NUM_Q_HEADS * HEAD_DIM].reshape(-1, HEAD_DIM))
    q_ref = indexer.apply_rope(positions, q_ref.reshape(tokens, NUM_Q_HEADS, HEAD_DIM))
    pool = FakePool(4096, 4096, device, dtype, torch.float8_e4m3fn)
    cache_loc = torch.arange(1, tokens + 1, device=device)
    q_new, _, stored = indexer.project_qk(
        hidden, positions, pool=pool, cache_loc=cache_loc
    )
    assert stored
    assert q_new.dtype == torch.float8_e4m3fn
    assert_fp8_within_one_ulp(q_new, q_ref.to(torch.float8_e4m3fn))


def _selected_score_multisets(logits, block_indices):
    """Sorted logits of the selected blocks per row, so tied blocks compare equal."""
    out = []
    for row in range(block_indices.shape[0]):
        picked = block_indices[row][block_indices[row] >= 0].long()
        out.append(logits[row, picked].sort().values)
    return out


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_tilelang_mqa_matches_torch_reference(dtype):
    """TileLang scoring vs the fp32 torch reference on the same operands. The
    selected blocks are compared as score multisets because fp8 ties at the
    top-k boundary."""
    from sglang.srt.layers.attention.qsa.kernel import qsa_fast_topk
    from sglang.srt.layers.attention.qsa.mqa import (
        HAS_TILELANG,
        tilelang_qsa_mqa_decode,
        tilelang_qsa_mqa_prefill,
        torch_qsa_mqa_decode,
        torch_qsa_mqa_prefill,
    )

    if not HAS_TILELANG:
        pytest.skip("tilelang unavailable")
    device = torch.device("cuda")
    torch.manual_seed(3)
    # Decode: paged compressed cache. qsa_fast_topk only supports the production
    # block budget (512).
    batch, max_pages, page_size, block_topk = 6, 256, 16, 512
    q = torch.randn(batch, NUM_Q_HEADS, HEAD_DIM, device=device).to(dtype)
    cache = torch.randn(512, page_size, 1, HEAD_DIM, device=device).to(dtype)
    page_table = torch.stack(
        [torch.randperm(512, device=device)[:max_pages] for _ in range(batch)]
    ).to(torch.int32)
    context_lens = torch.randint(
        600, max_pages * page_size + 1, (batch,), device=device
    ).to(torch.int32)
    max_model_len = max_pages * page_size
    ref = torch_qsa_mqa_decode(q, cache, page_table, context_lens, max_model_len)
    out = tilelang_qsa_mqa_decode(q, cache, page_table, context_lens, max_model_len)
    finite = torch.isfinite(ref)
    assert torch.equal(finite, torch.isfinite(out))
    torch.testing.assert_close(out[finite], ref[finite], rtol=2e-3, atol=2e-3)
    row_starts = torch.zeros_like(context_lens)
    sel_ref = _selected_score_multisets(
        ref, qsa_fast_topk(ref, row_starts, context_lens, topk=block_topk)
    )
    sel_out = _selected_score_multisets(
        ref, qsa_fast_topk(out, row_starts, context_lens, topk=block_topk)
    )
    for a, b in zip(sel_ref, sel_out):
        torch.testing.assert_close(a, b, rtol=2e-3, atol=2e-3)
    # Prefill: packed keys with ragged causal ranges.
    rows, keys = 70, 512
    qp = torch.randn(rows, NUM_Q_HEADS, HEAD_DIM, device=device).to(dtype)
    kp = torch.randn(keys, 1, HEAD_DIM, device=device).to(dtype)
    row_starts = torch.zeros(rows, dtype=torch.int32, device=device)
    row_ends = torch.randint(1, keys + 1, (rows,), device=device).to(torch.int32)
    ref_p = torch_qsa_mqa_prefill(qp, kp, row_starts, row_ends)
    out_p = tilelang_qsa_mqa_prefill(qp, kp, row_starts, row_ends)
    finite = torch.isfinite(ref_p)
    assert torch.equal(finite, torch.isfinite(out_p))
    torch.testing.assert_close(out_p[finite], ref_p[finite], rtol=2e-3, atol=2e-3)


def _packed_prefill_case(
    lengths, rows_per_block, device, dtype, seed, empty_rows=False
):
    """Packed compressed keys for requests of ``lengths`` blocks, and query rows in
    a CP-like order: each request contributes two row blocks (prev, next), laid
    out as [all prev blocks, all next blocks], so rows of different requests
    share 32-row kernel blocks whenever ``rows_per_block`` is not a multiple of
    32. Each row's range is [request start, start + causal count]; with
    ``empty_rows`` each request's first row sees no block, as the first
    ratio - 1 tokens of a fresh request do."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    offsets = [0]
    for n in lengths:
        offsets.append(offsets[-1] + n)
    k = torch.randn(offsets[-1], 1, HEAD_DIM, generator=gen).to(device).to(dtype)
    starts, ends = [], []
    for half in range(2):
        for req, n in enumerate(lengths):
            for i in range(rows_per_block):
                frac = (half * rows_per_block + i + 1) / (2 * rows_per_block)
                starts.append(offsets[req])
                empty = empty_rows and half == 0 and i == 0
                ends.append(offsets[req] + (0 if empty else max(1, int(n * frac))))
    rows = len(starts)
    q = torch.randn(rows, NUM_Q_HEADS, HEAD_DIM, generator=gen).to(device).to(dtype)
    as_tensor = lambda x: torch.tensor(x, dtype=torch.int32, device=device)
    return q, k, as_tensor(starts), as_tensor(ends), max(lengths)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "lengths, rows_per_block",
    [
        ([700, 3000, 1500], 37),  # row blocks straddle requests
        ([4096] * 6, 64),  # aligned blocks, equal lengths
        ([9000], 8),  # one short request: many key splits
    ],
)
def test_relative_prefill_scores_equal_absolute(dtype, lengths, rows_per_block):
    """Request-relative scoring puts the same fp32 values in each row's own
    window as the absolute-layout kernel does, bit for bit."""
    from sglang.srt.layers.attention.qsa.mqa import (
        HAS_TILELANG,
        tilelang_qsa_mqa_prefill,
        tilelang_qsa_mqa_prefill_relative,
        torch_qsa_mqa_prefill_relative,
    )

    if not HAS_TILELANG:
        pytest.skip("tilelang unavailable")
    q, k, starts, ends, width = _packed_prefill_case(
        lengths, rows_per_block, torch.device("cuda"), dtype, seed=11
    )
    absolute = tilelang_qsa_mqa_prefill(q, k, starts, ends)
    relative = tilelang_qsa_mqa_prefill_relative(q, k, starts, ends, width)
    assert relative.shape == (q.shape[0], width)
    for row in range(q.shape[0]):
        s, e = int(starts[row]), int(ends[row])
        assert torch.equal(relative[row, : e - s], absolute[row, s:e]), row
    # The torch reference agrees on the windows (and masks the rest).
    reference = torch_qsa_mqa_prefill_relative(q, k, starts, ends, width)
    lengths_t = (ends - starts).long().reshape(-1, 1)
    window = torch.arange(width, device=q.device) < lengths_t
    torch.testing.assert_close(
        relative[window], reference[window], rtol=2e-3, atol=2e-3
    )
    assert torch.isneginf(reference[~window]).all()


@pytest.mark.parametrize(
    "lengths, rows_per_block", [([700, 3000, 1500], 37), ([2600] * 8, 32)]
)
def test_select_prefill_tokens_relative_matches_absolute(
    lengths, rows_per_block, monkeypatch
):
    """select_prefill_tokens picks blocks of the same scores with request-relative
    logits (max_row_keys given) as with logits over the whole packed batch.
    Compared as per-row score multisets: the fast top-k breaks the ReLU-sum's
    exact-zero ties differently run to run, even between two absolute runs."""
    from sglang.srt.layers.attention.qsa.mqa import (
        HAS_TILELANG,
        tilelang_qsa_mqa_prefill,
    )

    if not HAS_TILELANG:
        pytest.skip("tilelang unavailable")
    device = torch.device("cuda")
    from sglang.srt.layers.attention.qsa import qsa_indexer as qsa_indexer_module

    q, k, starts, ends, width = _packed_prefill_case(
        lengths, rows_per_block, device, torch.bfloat16, seed=5, empty_rows=True
    )
    indexer = SimpleNamespace(token_topk=2048, compress_ratio=RATIO, block_topk=512)
    # Shrink the logits budget so the relative path runs as several row chunks,
    # with chunk boundaries inside requests, as large batches do.
    monkeypatch.setattr(
        qsa_indexer_module, "_QSA_PREFILL_LOGITS_BUDGET_BYTES", 64 * width * 4
    )
    assert (
        qsa_indexer_module._qsa_prefill_row_chunk_size(q.shape[0], width, NUM_Q_HEADS)
        < q.shape[0]
    )
    relative_calls = []
    relative_scoring = qsa_indexer_module.qsa_mqa_prefill_relative
    monkeypatch.setattr(
        qsa_indexer_module,
        "qsa_mqa_prefill_relative",
        lambda *args: relative_calls.append(1) or relative_scoring(*args),
    )
    # Rows sit at the last token of their causal range; sequence lengths follow.
    # An empty row is a token before the request's first complete block.
    lengths_t = (ends - starts).long()
    seq_lens = torch.where(lengths_t > 0, lengths_t * RATIO, 2).to(torch.int32)
    positions = (seq_lens - 1).long()
    absolute = QSAIndexer.select_prefill_tokens(
        indexer, q, k, starts, ends, positions, seq_lens
    )
    relative = QSAIndexer.select_prefill_tokens(
        indexer, q, k, starts, ends, positions, seq_lens, max_row_keys=width
    )
    assert len(relative_calls) >= 2, "the relative path did not run in chunks"
    scores = tilelang_qsa_mqa_prefill(q, k, starts, ends)
    longer_than_topk = 0
    for row in range(q.shape[0]):
        start, length = int(starts[row]), int(ends[row] - starts[row])
        picked = []
        for out in (absolute, relative):
            tokens = out[row][out[row] >= 0].long()
            blocks = torch.unique(tokens // RATIO)
            blocks = blocks[blocks < length]
            picked.append(scores[row, start + blocks].sort().values)
        assert torch.equal(picked[0], picked[1]), row
        longer_than_topk += length > indexer.block_topk
    assert longer_than_topk > 0, "no row exercises the top-k cut"


def test_prefill_max_row_keys_reads_host_lengths_only():
    """The relative logits width comes from host lengths: the prefill tuple when
    set, else the scheduler's seq_lens_cpu; with neither it is None (the
    absolute path), never a device read."""
    from sglang.srt.layers.attention.qsa.metadata import QSAIndexerMetadata

    def width(tuple_lengths, host_lengths):
        meta = SimpleNamespace(
            prefill_sequence_lengths_cpu=tuple_lengths, compress_ratio=RATIO
        )
        return QSAIndexerMetadata.prefill_max_row_keys(meta, host_lengths)

    host = torch.tensor([130, 7, 4099], dtype=torch.int64)
    assert width((130, 7, 4099), None) == 4099 // RATIO
    assert width(None, host) == 4099 // RATIO
    # The tuple wins over the scheduler lengths when both exist.
    assert width((16, 20), host) == 20 // RATIO
    assert width(None, None) is None
    assert width(None, torch.empty(0, dtype=torch.int64)) is None


def _decode_operands(rows, max_pages, page_size, context_lens, device):
    q = torch.randn(rows, NUM_Q_HEADS, HEAD_DIM, device=device).to(torch.bfloat16)
    cache = torch.randn(1024, page_size, 1, HEAD_DIM, device=device).to(torch.bfloat16)
    page_table = torch.randint(
        0, 1024, (rows, max_pages), device=device, dtype=torch.int32
    )
    return q, cache, page_table, context_lens.to(device=device, dtype=torch.int32)


@pytest.mark.parametrize("rows", [6, 100, 700])
def test_tilelang_mqa_decode_grid_covers_every_group(rows):
    """The decode kernel strides 256, 16 or 1 CTAs per row (by row count) over the
    row's 64-token groups. Every group of every row must be scored, and nothing
    is written past a row's context length."""
    from sglang.srt.layers.attention.qsa.mqa import (
        HAS_TILELANG,
        tilelang_qsa_mqa_decode,
        torch_qsa_mqa_decode,
    )

    if not HAS_TILELANG:
        pytest.skip("tilelang unavailable")
    device = torch.device("cuda")
    torch.manual_seed(rows)
    max_pages, page_size = 128, 16
    max_model_len = max_pages * page_size
    lens = torch.randint(1, max_model_len + 1, (rows,))
    lens[0] = max_model_len
    q, cache, page_table, lens = _decode_operands(
        rows, max_pages, page_size, lens, device
    )
    ref = torch_qsa_mqa_decode(q, cache, page_table, lens, max_model_len)
    out = tilelang_qsa_mqa_decode(q, cache, page_table, lens, max_model_len)
    finite = torch.isfinite(ref)
    assert torch.equal(finite, torch.isfinite(out))
    torch.testing.assert_close(out[finite], ref[finite], rtol=2e-3, atol=2e-3)


def test_tilelang_mqa_decode_skips_rows_that_fit_topk():
    """With min_scored_len = k the kernel leaves rows that fit k unscored and
    nothing past a row's length is set; fast_topk(k) must still select exactly
    what it selects on fully scored logits (every block of a row that fits k)."""
    from sglang.kernels.ops.attention.fast_topk import fast_topk
    from sglang.srt.layers.attention.qsa.mqa import (
        HAS_TILELANG,
        tilelang_qsa_mqa_decode,
        torch_qsa_mqa_decode,
    )

    if not HAS_TILELANG:
        pytest.skip("tilelang unavailable")
    device = torch.device("cuda")
    torch.manual_seed(5)
    max_pages, page_size, block_topk = 128, 16, 512
    max_model_len = max_pages * page_size
    lens = torch.tensor([1, 300, 511, 512, 513, 1000, 2047, 2048] * 4)
    rows = lens.numel()
    q, cache, page_table, lens = _decode_operands(
        rows, max_pages, page_size, lens, device
    )
    ref = torch_qsa_mqa_decode(q, cache, page_table, lens, max_model_len)
    # The caching allocator hands the NaN block to the unset logits, so a top-k
    # that read an unscored row or a column past a length would show it.
    poison = torch.full((rows, max_model_len), float("nan"), device=device)
    del poison
    out = tilelang_qsa_mqa_decode(
        q, cache, page_table, lens, max_model_len, min_scored_len=block_topk
    )
    sel_ref = fast_topk(ref, lens, topk=block_topk)
    sel_out = fast_topk(out, lens, topk=block_topk)
    for row in range(rows):
        length = int(lens[row])
        if length <= block_topk:
            assert torch.equal(sel_out[row], sel_ref[row])
            continue
        torch.testing.assert_close(
            out[row, :length], ref[row, :length], rtol=2e-3, atol=2e-3
        )
    for a, b in zip(
        _selected_score_multisets(ref, sel_ref), _selected_score_multisets(ref, sel_out)
    ):
        torch.testing.assert_close(a, b, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_expand_block_indices_int_inputs(dtype):
    device = torch.device("cuda")
    torch.manual_seed(0)
    rows, block_topk, token_topk, ratio = 37, 512, 2048, 4
    query_positions = torch.randint(0, 8000, (rows,), dtype=dtype, device=device)
    sequence_lengths = (
        query_positions + torch.randint(1, 9, (rows,), dtype=dtype, device=device)
    ).to(dtype)
    # Production contract: top-k only selects blocks inside [0, seq_len//4),
    # so no selected block ever masks out against sequence_lengths.
    counts = torch.randint(0, block_topk + 1, (rows,))
    block_indices = torch.full((rows, block_topk), -1, dtype=torch.int32)
    seq_lens_host = sequence_lengths.cpu()
    for r in range(rows):
        limit = max(int(seq_lens_host[r]) // ratio, 1)
        count = min(int(counts[r]), limit)
        if count:
            block_indices[r, :count] = torch.randperm(limit)[:count].to(torch.int32)
    block_indices = block_indices.to(device)
    out = expand_qsa_block_indices(
        block_indices, query_positions, sequence_lengths, ratio, token_topk
    )
    ref = torch_expand_qsa_block_indices(
        block_indices.cpu(),
        query_positions.cpu(),
        sequence_lengths.cpu(),
        ratio,
        token_topk,
    )
    assert torch.equal(out.cpu(), ref)


def test_decode_selection_equivalent():
    """Last-ulp norm flips must not change the selected blocks:
    scores are fp32 sums of 128-dim dots, so a 1-ulp flip only matters on exact ties."""
    from sglang.srt.layers.attention.qsa.kernel import qsa_fast_topk
    from sglang.srt.layers.attention.qsa.mqa import torch_qsa_mqa_decode

    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.manual_seed(7)
    rotary = _make_rotary([24, 20, 20], True, device, dtype)
    indexer = _make_indexer(rotary, device, dtype)

    batch, max_pages, page_size = 4, 32, 64
    max_model_len = max_pages * page_size
    hidden = torch.randn(batch, HIDDEN, device=device, dtype=dtype)
    positions = (
        torch.arange(8000, 8000 + batch, device=device)
        .unsqueeze(0)
        .expand(3, -1)
        .contiguous()
    )
    qk, _ = indexer.index_qk_proj(hidden)

    # Eager index q.
    q_ref = indexer.q_layernorm(qk[:, : NUM_Q_HEADS * HEAD_DIM].reshape(-1, HEAD_DIM))
    q_ref = q_ref.reshape(batch, NUM_Q_HEADS, HEAD_DIM)
    q_ref = indexer.apply_rope(positions, q_ref)

    # Fused index q.
    pool = FakePool(64, 4096, device, dtype)
    cache_loc = torch.arange(1, batch + 1, device=device)
    q_new, _, stored = indexer.project_qk(
        hidden, positions, pool=pool, cache_loc=cache_loc
    )
    assert stored

    compressed_cache = torch.randn(
        64, page_size, 1, HEAD_DIM, device=device, dtype=dtype
    )
    page_table = torch.arange(max_pages, dtype=torch.int32, device=device).repeat(
        batch, 1
    )
    context_lens = torch.full((batch,), 1500, dtype=torch.int32, device=device)

    def select(q):
        logits = torch_qsa_mqa_decode(
            q, compressed_cache, page_table, context_lens, max_model_len
        )
        row_starts = torch.zeros_like(context_lens)
        return qsa_fast_topk(logits, row_starts, context_lens, topk=512)

    idx_ref = select(q_ref)
    idx_new = select(q_new[:, :NUM_Q_HEADS].contiguous())
    for row in range(batch):
        ref_set = set(idx_ref[row][idx_ref[row] >= 0].tolist())
        new_set = set(idx_new[row][idx_new[row] >= 0].tolist())
        assert ref_set == new_set, f"row {row}: selection mismatch"


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
