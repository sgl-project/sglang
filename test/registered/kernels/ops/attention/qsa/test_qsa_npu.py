"""NPU QSA selection, KV layout and graph metadata updates."""

import sys
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend as backend_module
from sglang.srt.layers.attention.qsa import kernel, mqa, tp_shard
from sglang.srt.layers.attention.qsa.metadata import (
    QSAIndexerMetadata,
    build_qsa_row_ranges,
)
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.layers.attention.qsa.tp_shard import QSAPrefillTPLayout
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool, qsa_pending_ring_size
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel, get_spec, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=60, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not is_npu(), reason="NPU is required")


@pytest.fixture
def runtime_context():
    publish(ServerArgs(model_path="dummy", speculative_num_draft_tokens=4), role="test")
    try:
        yield
    finally:
        reset_context()


def _index_keys(count):
    # Two exactly representable BF16 channels give distinct scores at the cutoff.
    positions = torch.arange(count, device="npu")
    keys = torch.zeros(count, 1, 128, dtype=torch.bfloat16, device="npu")
    keys[:, 0, 0] = positions // 128
    keys[:, 0, 1] = (positions % 128) / 128
    return keys


def _check_selected(tokens, scores, starts, ends, positions, lengths):
    blocks = torch.full((scores.shape[0], 512), -1, dtype=torch.int32)
    for row, (start, end) in enumerate(zip(starts.tolist(), ends.tolist())):
        count = min(512, end - start)
        blocks[row, :count] = scores[row, start:end].topk(count).indices.int()
    expected = kernel.torch_expand_qsa_block_indices(
        blocks, positions.cpu(), lengths.cpu(), 4, 2048
    )
    # Top-k order is unspecified. Token membership and padding must agree.
    torch.testing.assert_close(
        tokens.cpu().sort(1).values, expected.sort(1).values, atol=0, rtol=0
    )


def test_qwen38_packed_prefill_selection():
    # Two requests share a packed cache; the second starts at compressed key 602.
    lengths = torch.tensor([2411, 31], dtype=torch.int32, device="npu")
    positions = torch.cat([torch.arange(2403, 2411), torch.arange(24, 31)]).to("npu")
    request_ids = torch.tensor([0] * 8 + [1] * 7, device="npu", dtype=torch.int32)
    q = torch.ones(15, 4, 128, device="npu", dtype=torch.bfloat16)
    keys = _index_keys(609)
    starts, ends, _ = build_qsa_row_ranges(lengths, positions, request_ids, 4)
    row_lengths = lengths[request_ids.long()]
    indexer = SimpleNamespace(token_topk=2048, block_topk=512, compress_ratio=4)
    actual = QSAIndexer.select_prefill_tokens(
        indexer,
        q,
        keys,
        starts,
        ends,
        positions,
        row_lengths,
        max_row_keys=602,
    )
    scores = mqa.torch_qsa_mqa_prefill(q.cpu(), keys.cpu(), starts.cpu(), ends.cpu())
    _check_selected(actual, scores, starts.cpu(), ends.cpu(), positions, row_lengths)


def test_qsa_tp_prefill_selection_matches_unsharded(monkeypatch):
    # Rank 7 exchanges compact blocks with three KV groups and pads three rows.
    rows = 8192 - 3
    layout = QSAPrefillTPLayout.build(rows, tp_size=8, rank=7, num_kv_groups=4)
    positions = torch.arange(rows, dtype=torch.int32, device="npu")
    request_ids = torch.zeros_like(positions)
    lengths = positions.new_tensor([rows])
    q = torch.ones(rows, 4, 128, dtype=torch.bfloat16, device="npu")
    keys = _index_keys(rows // 4)
    # Supply precomputed projections and compressed keys; exercise the real
    # metadata, row selection, scoring and exchange through the NPU entry point.
    indexer = SimpleNamespace(
        layer_id=0,
        index_n_heads=q.shape[1],
        token_topk=2048,
        block_topk=512,
        compress_ratio=4,
        project_qk=lambda hidden, positions, query_slice, **_: (
            hidden[query_slice],
            None,
            False,
        ),
        update_key_state_and_compress=lambda *args, **kwargs: None,
    )
    indexer._forward_impl = partial(QSAIndexer._forward_impl, indexer)
    indexer.select_prefill_tokens = partial(QSAIndexer.select_prefill_tokens, indexer)
    indexer._exchange_prefill_blocks = partial(
        QSAIndexer._exchange_prefill_blocks, indexer
    )
    metadata = QSAIndexerMetadata(
        sequence_lengths=lengths,
        token_to_batch_idx=request_ids,
        token_slot_table=positions.unsqueeze(0),
        out_cache_loc=positions,
        token_to_kv_pool=SimpleNamespace(get_qsa_compressed_k_buffer=lambda _: keys),
        compress_ratio=4,
        block_topk=512,
        pending_ring_slots=positions,
        prefill_sequence_lengths_cpu=(rows,),
        prefill_tp_layout=layout,
    )
    full_blocks = indexer.select_prefill_tokens(
        q,
        keys,
        request_ids,
        (positions + 1) // 4,
        positions,
        lengths.expand(rows),
        defer_expansion=True,
    )

    def exchange(blocks, splits):
        assert splits == [0, 1024, 0, 1024, 0, 1024, 0, 0]
        sent = blocks.view(3, 1024, 512)
        torch.testing.assert_close(sent[1:], sent[0].expand_as(sent[1:]))
        assert (sent[:, -3:] == -1).all().item()
        return full_blocks[4096:7168]

    monkeypatch.setattr(tp_shard, "qsa_all_to_all", exchange)
    actual = QSAIndexer.forward_npu(
        indexer,
        q,
        positions,
        SimpleNamespace(forward_mode=ForwardMode.EXTEND),
        metadata,
    )
    expected = kernel.torch_expand_qsa_block_indices(
        full_blocks[4096:].cpu(),
        positions[4096:].cpu(),
        lengths.expand(rows - 4096).cpu(),
        4,
        2048,
    )
    # The shard can select a different Top-K implementation. Compare membership.
    torch.testing.assert_close(
        actual.cpu().sort(dim=-1).values,
        expected.sort(dim=-1).values,
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize(
    "mode,batch_size,heads",
    [
        pytest.param(
            ForwardMode.DECODE,
            2,
            6,
            id="qwen3.8-flash-next-decode-b2-attn-tp4-cap65536",
        ),
        pytest.param(
            ForwardMode.TARGET_VERIFY,
            1,
            3,
            id="qwen3.8-flash-next-verify-t4-attn-tp8-cap65536",
        ),
    ],
)
def test_qsa_graph_request_updates(mode, batch_size, heads, runtime_context):
    torch.manual_seed(23)
    rows = batch_size if mode.is_decode() else 4 * batch_size
    requests, width = 3, 4096
    cache = _index_keys(requests * width // 4)
    k = torch.randn(requests * width, 1, 256, device="npu", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    q = torch.randn(rows, heads, 256, device="npu", dtype=k.dtype)
    index_q = torch.ones(rows, 4, 128, device="npu", dtype=k.dtype)
    pool = SimpleNamespace(
        qsa_compress_ratio=4,
        qsa_ring_size=qsa_pending_ring_size(4, 4),
        qsa_block_topk=512,
        qsa_index_kv_heads=1,
        qsa_index_head_dim=128,
        qsa_compressed_page_size=16,
        get_qsa_compressed_k_buffer=lambda _: cache,
        get_key_buffer=lambda _: k.reshape(-1, 64, 1, 256),
        get_value_buffer=lambda _: v.reshape(-1, 64, 1, 256),
        start_layer=0,
        layer_transfer_counter=None,
    )
    pool.layer_router = PlainPoolRouter(pool, "full")
    req_to_token = torch.arange(
        requests * width, device="npu", dtype=torch.int32
    ).reshape(requests, width)
    backend = QwenSparseAttnBackend()
    backend.device, backend.token_to_kv_pool = torch.device("npu"), pool
    backend.req_to_token = req_to_token
    # Graph capacity follows 262144 / 4 even when the live request is short.
    backend.req_to_token_pool = SimpleNamespace(row_width=262144)
    backend.init_cuda_graph_state(batch_size, rows)
    lengths_cpu = torch.full((batch_size,), 2405, dtype=torch.int32)
    batch = SimpleNamespace(
        forward_mode=mode,
        batch_size=batch_size,
        input_ids=torch.zeros(rows, dtype=torch.int64, device="npu"),
        req_pool_indices=torch.arange(
            1, batch_size + 1, dtype=torch.int32, device="npu"
        ),
        seq_lens=lengths_cpu.to("npu"),
        seq_lens_cpu=lengths_cpu,
        spec_info=SimpleNamespace(topk=1, draft_token_num=4),
        num_padding=0,
    )
    backend.init_forward_metadata_out_graph(batch, in_capture=True)
    backend.init_forward_metadata_out_graph(batch, in_capture=False)
    metadata = backend.forward_metadata
    index_metadata = metadata.indexer_metadata
    indexer = SimpleNamespace(
        token_topk=2048, block_topk=512, compress_ratio=4, index_n_heads=4
    )
    layer = SimpleNamespace(
        layer_id=0, scaling=1 / 16, tp_q_head_num=heads, head_dim=256
    )

    def forward():
        paged_cache, table, lengths, capacity = index_metadata.get_decode_mqa_inputs(0)
        tokens = QSAIndexer.select_decode_tokens(
            indexer,
            index_q,
            paged_cache,
            table,
            lengths,
            capacity,
            index_metadata.decode_logical_positions,
            metadata.sequence_lengths,
        )
        attention = (
            backend.forward_decode if mode.is_decode() else backend.forward_extend
        )
        output = attention(
            q, None, None, layer, batch, save_kv_cache=False, topk_indices=tokens
        )
        return tokens, output

    for _ in range(2):
        forward()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        tokens, output = forward()
    for step in range(2):
        if step:
            # Reuse the captured graph for different requests and physical pages.
            batch.req_pool_indices.copy_(3 - batch.req_pool_indices)
            batch.seq_lens_cpu.fill_(7)
            batch.seq_lens.copy_(batch.seq_lens_cpu.to("npu"))
            req_to_token.copy_(req_to_token.roll(64, dims=1))
            v.neg_()
            backend.init_forward_metadata_out_graph(batch, in_capture=False)
        graph.replay()
        torch.npu.synchronize()
        paged_cache, table, lengths, capacity = index_metadata.get_decode_mqa_inputs(0)
        assert capacity == 65536
        row_lengths = batch.seq_lens_cpu
        if mode.is_target_verify():
            row_lengths = row_lengths.repeat_interleave(4) + torch.arange(
                1, 5, dtype=torch.int32
            )
        torch.testing.assert_close(lengths.cpu(), row_lengths // 4, atol=0, rtol=0)
        scores = mqa.torch_qsa_mqa_decode(
            index_q.cpu(), paged_cache.cpu(), table.cpu(), lengths.cpu(), capacity
        )
        _check_selected(
            tokens,
            scores,
            torch.zeros_like(lengths.cpu()),
            lengths.cpu(),
            row_lengths - 1,
            row_lengths,
        )
        # Gather from the live table independently of the backend's mapping helper.
        logical = tokens.cpu().long()
        row_requests = (
            batch.req_pool_indices.cpu().long().repeat_interleave(rows // batch_size)
        )
        slots = req_to_token.cpu()[row_requests[:, None], logical.clamp_min(0)]
        slots[logical < 0] = -1
        expected = kernel.qsa_sparse_attention_reference(
            q.cpu(), k.cpu(), v.cpu(), slots, layer.scaling
        )
        torch.testing.assert_close(
            output.cpu(), expected.flatten(1), atol=2e-2, rtol=2e-2
        )


@pytest.mark.parametrize("fia", [False, True], ids=["paged", "fia"])
def test_qsa_pool_write_and_padding(monkeypatch, fia):
    from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMHATokenToKVPool
    from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype

    monkeypatch.setenv("ASCEND_USE_FIA", "True" if fia else "False")
    _, dtype = configure_kv_cache_dtype(
        server_args_kv_cache_dtype="auto",
        quant_config=None,
        model_dtype=torch.bfloat16,
        is_draft_worker=False,
        is_dflash=False,
        speculative_draft_attention_backend="ascend",
    )
    pool = NPUMHATokenToKVPool(
        size=128,
        page_size=64,
        dtype=dtype,
        head_num=1,
        head_dim=256,
        layer_num=2,
        device="npu",
        enable_memory_saver=False,
        enable_alt_stream=False,
    )
    backend = QwenSparseAttnBackend()
    backend.token_to_kv_pool = pool
    backend.forward_metadata = SimpleNamespace(
        is_cuda_graph=False,
        token_to_batch_idx=torch.zeros(3, dtype=torch.int32, device="npu"),
        sequence_lengths=torch.tensor([128], device="npu", dtype=torch.int32),
        token_slot_table=torch.arange(128, device="npu", dtype=torch.int32)[None],
    )
    layer = SimpleNamespace(layer_id=1, scaling=1 / 16, tp_q_head_num=3, head_dim=256)
    locations = torch.tensor([1, 2, 64, 65], dtype=torch.int32, device="npu")
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND, out_cache_loc=locations)
    q = torch.ones(4, 3, 256, dtype=dtype, device="npu")
    new_k = torch.zeros(4, 1, 256, dtype=dtype, device="npu")
    new_v = (
        torch.arange(1, 5, device="npu", dtype=dtype)[:, None, None]
        .expand_as(new_k)
        .contiguous()
    )
    tokens = torch.full((3, 2051), -1, dtype=torch.int32, device="npu")
    tokens[0, :2] = locations[:2]
    tokens[1, :4] = locations
    for shift in (0, 2):
        if shift:
            new_v.add_(shift)
        output = backend.forward_extend(
            q, new_k, new_v, layer, batch, topk_indices=tokens
        )
        # One fully masked semantic row and one DP padding row both return zero.
        expected = torch.zeros_like(output)
        expected[0] = 1.5 + shift
        expected[1] = 2.5 + shift
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
        for get_buffer, updates in (
            (pool.get_key_buffer, new_k),
            (pool.get_value_buffer, new_v),
        ):
            cache = get_buffer(1)
            flat = backend_module._flatten_qsa_kv_cache(cache, "cache")
            assert flat.data_ptr() == cache.data_ptr()
            torch.testing.assert_close(flat[locations.long()], updates, atol=0, rtol=0)


def _block_backend(width=4):
    # Interleave physical pages so neither cache can use logical positions as slots.
    page_size, pages_per_request = 128, 200
    pages = torch.arange(1, 3 * pages_per_request + 1).reshape(-1, 3).T
    slots = (pages[:, :, None] * page_size + torch.arange(page_size)).flatten(1)
    table = torch.cat([torch.zeros_like(slots[:1]), slots]).int()
    pool = QSATokenToKVPool(
        size=slots.numel(),
        page_size=page_size,
        device="npu",
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=256,
        full_attention_layer_ids=[0],
        mamba_pool=None,
        qsa_index_kv_heads=1,
        qsa_index_head_dim=128,
        qsa_compress_ratio=4,
        qsa_token_topk=2048,
        num_request_slots=4,
        qsa_max_rows_per_request=width,
    )
    config = SimpleNamespace(
        hidden_size=2560,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
    )
    return QwenSparseAttnBackend(
        SimpleNamespace(
            is_draft_worker=False,
            device=torch.device("npu"),
            token_to_kv_pool=pool,
            req_to_token_pool=SimpleNamespace(
                req_to_token=table.npu(), row_width=table.size(1)
            ),
            model_config=SimpleNamespace(
                hf_text_config=config,
                head_dim=256,
                get_num_attention_heads=lambda tp: 3,
                get_num_kv_heads=lambda tp: 1,
                get_total_num_kv_heads=lambda: 1,
            ),
        )
    )


@pytest.fixture
def block_backend(runtime_context):
    backend = _block_backend()
    pool = backend.token_to_kv_pool
    cache = pool.layer_router.read(0)
    cache.key().zero_()
    # Channels 0..127 identify the token within a page. The rest identify its request.
    slots = backend.req_to_token[1:].long()
    values = cache.value().view(-1, 256)
    offsets = torch.eye(128, dtype=values.dtype, device="npu") * 128
    values[slots, :128] = offsets.repeat(slots.size(1) // 128, 1)
    for req, row in enumerate(slots, start=1):
        values[row, 128:] = req
    # Increasing scores pick the newest blocks. Request 2 favors its first 512
    # instead, so using another request's indexer pages changes the selection.
    keys = pool.get_qsa_compressed_k_buffer(0)
    keys[slots[:, ::4] // 4] = _index_keys(slots.size(1) // 4)
    keys[slots[1, :2048:4] // 4, 0, 0] = 64
    return backend


def _block_forward(backend, batch):
    from sglang.srt.hardware_backend.npu.attention.qsa import select_blocks

    rows = batch.input_ids.numel()
    index_q = torch.ones(rows, 4, 128, device="npu", dtype=torch.bfloat16)
    q = torch.zeros(rows, 3, 256, device="npu", dtype=torch.bfloat16)
    layer = SimpleNamespace(layer_id=0, scaling=1 / 16, tp_q_head_num=3, head_dim=256)
    attention = (
        backend.forward_decode
        if batch.forward_mode.is_decode()
        else backend.forward_extend
    )

    def forward():
        metadata = backend.get_indexer_metadata(0, batch)
        blocks = select_blocks(index_q, backend.token_to_kv_pool, 0, metadata.npu_qsa)
        output = attention(
            q, None, None, layer, batch, save_kv_cache=False, topk_indices=blocks
        )
        return blocks, output

    return forward


def _check_block_attention(blocks, output, requests, visible):
    expected = torch.full((len(visible), 512), -1, dtype=torch.int32)
    means = torch.empty(len(visible), 256)
    for row, (req, length) in enumerate(zip(requests, visible, strict=True)):
        complete = length // 4
        candidates = torch.arange(complete)
        chosen = candidates[:512] if req == 2 else candidates[-512:]
        expected[row, : len(chosen)] = chosen
        # With Q=0 the output is the mean over all selected tokens, including the tail.
        full = (chosen[:, None] * 4 + torch.arange(4)).flatten()
        positions = torch.cat([full, torch.arange(complete * 4, length)])
        means[row, :128] = torch.bincount(positions % 128, minlength=128) * (
            128 / len(positions)
        )
        means[row, 128:] = req
    torch.testing.assert_close(blocks.cpu().sort(1).values, expected.sort(1).values)
    result = output.cpu().float().view(len(visible), 3, 256)
    torch.testing.assert_close(
        result, means[:, None, :].expand_as(result), atol=0.001, rtol=0.01
    )


def test_qwen38_block_prefill(block_backend):
    # A fits in top-k. B crosses 512 blocks at 2052 tokens. C has a long prefix.
    sizes = [3, 7, 3]
    prefixes = [128, 2048, 24576]
    lengths = torch.tensor(prefixes, dtype=torch.int32) + torch.tensor(
        sizes, dtype=torch.int32
    )
    positions = torch.cat([torch.arange(p, p + n) for p, n in zip(prefixes, sizes)])
    requests = torch.repeat_interleave(torch.arange(1, 4), torch.tensor(sizes))
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        _original_forward_mode=None,
        attn_cp_metadata=None,
        batch_size=3,
        input_ids=torch.zeros_like(positions, device="npu"),
        req_pool_indices=torch.arange(1, 4, device="npu", dtype=torch.int32),
        seq_lens=lengths.npu(),
        seq_lens_cpu=lengths,
        positions=positions.npu(),
        extend_seq_lens=torch.tensor(sizes, dtype=torch.int32, device="npu"),
        extend_seq_lens_cpu=sizes,
        spec_info=None,
        mrope_positions=None,
        out_cache_loc=block_backend.req_to_token[requests.npu(), positions.npu()],
    )
    block_backend.init_forward_metadata(batch)
    forward = _block_forward(block_backend, batch)
    _check_block_attention(*forward(), requests.tolist(), (positions + 1).tolist())


def _graph_batch(mode, width):
    lengths = torch.tensor([2405, 130], dtype=torch.int32)
    return SimpleNamespace(
        forward_mode=mode,
        batch_size=2,
        input_ids=torch.zeros(2 * width, dtype=torch.int64, device="npu"),
        req_pool_indices=torch.tensor([1, 2], dtype=torch.int32, device="npu"),
        seq_lens=lengths.npu(),
        seq_lens_cpu=lengths,
        spec_info=SimpleNamespace(topk=1, draft_token_num=width),
        num_padding=0,
    )


@pytest.mark.parametrize(
    "mode,width",
    [
        pytest.param(ForwardMode.DECODE, 1, id="decode-b2"),
        pytest.param(ForwardMode.TARGET_VERIFY, 4, id="verify-b2-w4"),
    ],
)
def test_qwen38_block_graph_replay(block_backend, mode, width):
    from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
        NPUCudaGraphBackend,
    )
    from sglang.srt.model_executor.runner.shape_key import ShapeKey

    batch = _graph_batch(mode, width)
    block_backend.init_cuda_graph_state(2, 2 * width)
    block_backend.init_forward_metadata_out_graph(batch, in_capture=True)
    # Hybrid attention still needs CPU lengths for its linear layers.
    runner = SimpleNamespace(
        device_module=torch.npu,
        model_runner=block_backend.runner,
        attn_backend=SimpleNamespace(
            full_attn_backend=block_backend, needs_cpu_seq_lens=True
        ),
    )
    key = ShapeKey(size=batch.batch_size)
    with get_parallel().override(tp_group=SimpleNamespace(barrier=lambda: None)):
        graph = NPUCudaGraphBackend(runner)
    graph.capture_one(key, _block_forward(block_backend, batch))
    for requests, lengths in [([1, 2], [2405, 130]), ([3, 1], [7, 2051])]:
        batch.req_pool_indices.copy_(torch.tensor(requests, dtype=torch.int32))
        batch.seq_lens_cpu.copy_(torch.tensor(lengths, dtype=torch.int32))
        batch.seq_lens.copy_(batch.seq_lens_cpu)
        block_backend.init_forward_metadata_out_graph(batch, in_capture=False)
        blocks, output = graph.replay(key, batch)
        visible = (
            [n + step + 1 for n in lengths for step in range(width)]
            if mode.is_target_verify()
            else lengths
        )
        _check_block_attention(
            blocks, output, [r for r in requests for _ in range(width)], visible
        )


@pytest.fixture(params=[4, 5, 6, 7, 8], ids=lambda width: f"verify-w{width}")
def verify_width(runtime_context, request):
    with get_spec().override(speculative_num_draft_tokens=request.param):
        yield request.param


@torch.no_grad()
def test_qwen38_verify_preserves_pending_keys(verify_width):
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding

    backend = _block_backend(verify_width)
    pool = backend.token_to_kv_pool
    rotary = MRotaryEmbedding(
        head_size=256,
        rotary_dim=64,
        max_position_embeddings=256,
        base=10000000,
        is_neox_style=True,
        dtype=torch.bfloat16,
        mrope_section=[11, 11, 10],
        mrope_interleaved=True,
    )
    indexer = QSAIndexer(
        backend.runner.model_config.hf_text_config, 0, rotary_emb=rotary
    ).npu()
    indexer.k_layernorm.bfloat16()
    indexer.k_layernorm.weight.zero_()
    # Request 1 has three pending keys. Verify starts at 103. The second request is padding.
    batch = _graph_batch(ForwardMode.TARGET_VERIFY, verify_width)
    batch.req_pool_indices[1] = 0
    batch.num_padding = 1
    batch.seq_lens_cpu[:] = torch.tensor([103, 0])
    batch.seq_lens.copy_(batch.seq_lens_cpu)
    backend.init_cuda_graph_state(2, 2 * verify_width)
    backend.init_forward_metadata_out_graph(batch, in_capture=True)
    backend.init_forward_metadata_out_graph(batch, in_capture=False)
    metadata = backend.get_indexer_metadata(0, batch)
    positions = torch.arange(100, 103 + 2 * verify_width, device="npu")
    keys = torch.eye(128, device="npu", dtype=torch.bfloat16)[: len(positions), None, :]
    pending = pool.qsa_ring_size + positions[:3] % pool.qsa_ring_size
    pool.set_qsa_key_state_buffer(0, pending, keys[:3])
    pool.set_qsa_rope_position_buffer(pending, positions[:3])
    indexer.update_key_state_and_compress(
        keys[3:],
        positions[3:],
        positions[3:],
        metadata,
        state_slots=metadata.pending_ring_slots,
    )

    # A write at 108 must not replace key 100 before the first block is pooled.
    complete = (3 + verify_width) // 4
    # Compute the means from the original keys, without reading any ring slots.
    means = keys[: 4 * complete].reshape(complete, 4, 1, 128).mean(1)
    starts = positions[: 4 * complete : 4]
    expected = indexer.normalize_compressed_keys(means, starts.expand(3, -1))
    compressed_slots = backend.req_to_token[1, starts].long() // 4
    actual = pool.get_qsa_compressed_k_buffer(0)[compressed_slots]
    torch.testing.assert_close(actual, expected)
    assert metadata.pending_ring_slots[verify_width:].tolist() == [0] * verify_width


def test_qwen38_single_token_rope_chunk(runtime_context):
    """A one-token chunk with strided RoPE axes used to crash on 950DT."""
    pool = _block_backend().token_to_kv_pool
    # Last token of a 129-token prefill. The three axes still have the full batch stride.
    positions = torch.arange(3 * 131072, device="npu").view(3, -1)
    loc = torch.tensor([5], device="npu")
    pool.set_qsa_rope_position_buffer(loc, positions[:, 128:129])
    actual = pool.get_qsa_rope_position_buffer(torch.tensor([4, 5, 6], device="npu"))
    expected = torch.zeros(3, 3, dtype=torch.long)
    expected[1] = torch.tensor([128, 131072 + 128, 2 * 131072 + 128])
    torch.testing.assert_close(actual.cpu(), expected)


def test_qwen38_draft_blocks_follow_request_ids():
    from sglang.srt.hardware_backend.npu.attention.qsa import DraftBlockIndices

    cache = DraftBlockIndices(
        layer_ids=[3],
        num_requests=6,
        tail_width=8,
        device="npu",
        token_topk=2051,
        compress_ratio=4,
    )
    requests = torch.tensor([5, 2], device="npu", dtype=torch.int32)
    blocks = torch.full((2, 512), -1, device="npu", dtype=torch.int32)
    blocks[0, 0] = 0
    # Of 1024 complete blocks, the indexer selected only the odd IDs.
    blocks[1] = torch.arange(1023, 0, -2, device="npu")
    cache.capture(blocks, requests, requests.new_tensor([7, 4099]), 3)

    result = cache.lookup(requests.flip(0), requests.new_tensor([4103, 10]), 3)
    assert result.shape == blocks.shape
    # Keep both new blocks and any 510 of the saved blocks.
    saved = set(blocks[1].tolist())
    full = set(result[0].tolist())
    assert len(full) == 512
    assert full - saved == {1024, 1025}
    # The short request completes block 1. Block 2 still has only three tokens.
    assert sorted(result[1].tolist()) == [-1] * 510 + [0, 1]
    # Looking up an earlier step must still start from the original selection.
    original = cache.lookup(requests, requests.new_tensor([6, 4098]), 3)
    torch.testing.assert_close(original.sort(1).values, blocks.sort(1).values)


@pytest.mark.parametrize("parts", (2, 8))
def test_prefill_indexer_shard_keeps_query_endpoints(parts, monkeypatch):
    from itertools import accumulate

    from sglang.srt.hardware_backend.npu.attention import qsa
    from sglang.srt.layers.attention.qsa.config import QSAProfile

    # The first shard starts below top-k. The last row of the long request and
    # the first of the next request can land on the same rank.
    sizes = [1025, 0, 7, 11]
    prefixes = [2049, 0, 2, 4095]
    lengths = [prefix + size for prefix, size in zip(prefixes, sizes)]
    ends = list(accumulate(sizes, initial=0))
    visible = torch.tensor(
        [p + row + 1 for p, size in zip(prefixes, sizes) for row in range(size)],
        dtype=torch.int32,
        device="npu",
    )
    pages_per_request = (max(lengths) + 127) // 128
    pages = torch.arange(
        len(sizes) * pages_per_request, dtype=torch.int32, device="npu"
    ).view(len(sizes), -1)
    cache = _index_keys(pages.numel() * 32).view(-1, 32, 1, 128)
    q = torch.ones(ends[-1], 4, 128, dtype=torch.bfloat16, device="npu")
    profile = QSAProfile(
        n_heads=4, kv_heads=1, head_dim=128, budget=2048, compress_ratio=4
    )
    metadata = SimpleNamespace(
        prefill_sequence_lengths_cpu=lengths,
        sequence_lengths=visible.new_tensor(lengths),
    )
    pool = SimpleNamespace(
        get_qsa_compressed_k_buffer=lambda _: cache,
        qsa_compressed_page_size=32,
        qsa_index_kv_heads=1,
        qsa_index_head_dim=128,
    )

    def prepare(layout=None):
        plan = qsa.NPUQSAIndexerMetadata(False, ForwardMode.EXTEND, None)
        plan.prepare_prefill(
            metadata, sizes, ends, pages, visible, profile, layout=layout
        )
        return plan

    gathered = []
    for rank in range(parts):
        layout = QSAPrefillTPLayout.build(ends[-1], parts, rank, num_kv_groups=2)
        plan = prepare(layout)
        assert plan.prefill_layout == layout
        local_q = q[layout.indexer_slice]
        blocks = (
            plan.short_blocks
            if plan.indexer is None
            else qsa._lightning_indexer(local_q, cache, plan.indexer)
        )
        gathered.append(
            torch.nn.functional.pad(
                blocks, (0, 0, 0, layout.rows_per_rank - blocks.size(0)), value=-1
            )
        )

    def exchange(blocks, splits):
        assert splits == layout.peer_splits
        torch.testing.assert_close(blocks.sort(1).values, gathered[-1].sort(1).values)
        return torch.cat([shard for shard, size in zip(gathered, splits) if size])

    monkeypatch.setattr(tp_shard, "qsa_all_to_all", exchange)
    actual = qsa.select_blocks(local_q, pool, 0, plan)
    expected = qsa.select_blocks(q, pool, 0, prepare())[layout.attention_slice]
    assert torch.equal(actual.sort(1).values, expected.sort(1).values)


def test_block_attention_tp_restores_sender_heads_and_padding():
    from itertools import accumulate

    from sglang.srt.hardware_backend.npu.attention.qsa import (
        NPUQSAAttentionMetadata,
        forward_npu_qsa_block_path,
    )
    from sglang.srt.layers.attention.qsa.config import QSAProfile

    # Rank 1 gets rows 4..6 plus one padding row from each of two Q-head owners.
    layout = QSAPrefillTPLayout.build(7, tp_size=4, rank=1, num_kv_groups=2)
    sizes, lengths = [5, 2], [80, 24578]  # FIA then GBSA
    visible = torch.tensor([76, 77, 78, 79, 80, 24577, 24578], device="npu")
    pages = torch.arange(386, device="npu", dtype=torch.int32).reshape(2, 193)
    ranks = torch.arange(512, device="npu", dtype=torch.int32)
    blocks = torch.where(ranks < (visible // 4)[:, None], ranks, -1)
    torch.manual_seed(42)
    k, v = [
        torch.randn(386, 128, 1, 256, device="npu", dtype=torch.bfloat16)
        for _ in range(2)
    ]
    q = torch.randn(2, 7, 3, 256, device="npu", dtype=torch.bfloat16)

    metadata = SimpleNamespace(
        prefill_sequence_lengths_cpu=lengths,
        sequence_lengths=pages.new_tensor(lengths),
    )
    profile = QSAProfile(
        n_heads=4, kv_heads=1, head_dim=128, budget=2048, compress_ratio=4
    )
    ends = list(accumulate(sizes, initial=0))

    def make_plan(tp_layout):
        plan = NPUQSAAttentionMetadata(128, visible.int())
        plan.prepare_prefill(
            metadata, sizes, ends, pages, (3, 1, 256), profile, layout=tp_layout
        )
        return plan

    full = make_plan(None)
    rows = layout.attention_slice
    expected = torch.stack(
        [
            forward_npu_qsa_block_path(peer, k, v, blocks, 256**-0.5, full)[rows]
            for peer in q
        ]
    )
    packed = torch.nn.functional.pad(q[:, rows], (0, 0, 0, 0, 0, 1)).flatten(0, 1)
    actual = forward_npu_qsa_block_path(
        packed, k, v, blocks[rows], 256**-0.5, make_plan(layout)
    )
    actual = actual.view(2, 4, 3, 256)
    torch.testing.assert_close(actual[:, :3], expected, atol=0.005, rtol=0.02)
    assert not actual[:, 3].count_nonzero().item()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
