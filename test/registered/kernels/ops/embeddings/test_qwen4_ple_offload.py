import os
import tempfile
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.layers.vocab_parallel_embedding import (
    VocabParallelEmbeddingShardIndices,
)
from sglang.srt.models import qwen4_exp as qwen4_exp_module
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpPinnedHostEmbedding,
    Qwen4ExpPLELayer,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_xpu_ci,
)

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_xpu_ci(est_time=45, suite="extra-test-1-gpu-xpu")
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")

_accelerator = torch.accelerator.current_accelerator()
DEVICE = _accelerator.type if _accelerator is not None else None

pytestmark = pytest.mark.skipif(
    DEVICE not in ("cuda", "xpu"), reason="a CUDA or XPU device is required."
)


def _make_source_embedding(
    *,
    dtype=torch.bfloat16,
    embedding_dim=7,
    vocab_start=0,
    vocab_end=8,
    org_vocab_size=8,
    tp_size=1,
    num_added_embeddings=0,
):
    local_rows = vocab_end - vocab_start
    weight = nn.Parameter(
        torch.empty((local_rows, embedding_dim), dtype=dtype, device=DEVICE),
        requires_grad=False,
    )
    set_weight_attrs(
        weight,
        {
            "input_dim": 1,
            "output_dim": 0,
            "weight_loader": lambda *_args, **_kwargs: None,
        },
    )
    shard_indices = VocabParallelEmbeddingShardIndices(
        padded_org_vocab_start_index=vocab_start,
        padded_org_vocab_end_index=vocab_end,
        padded_added_vocab_start_index=org_vocab_size,
        padded_added_vocab_end_index=org_vocab_size,
        org_vocab_start_index=vocab_start,
        org_vocab_end_index=vocab_end,
        added_vocab_start_index=org_vocab_size,
        added_vocab_end_index=org_vocab_size,
    )
    return SimpleNamespace(
        weight=weight,
        quant_config=None,
        enable_tp=True,
        use_attn_tp_group=False,
        tp_size=tp_size,
        num_embeddings=org_vocab_size + num_added_embeddings,
        org_vocab_size=org_vocab_size,
        padding_size=1,
        num_added_embeddings=num_added_embeddings,
        use_presharded_weights=False,
        org_vocab_size_padded=org_vocab_size,
        num_embeddings_padded=org_vocab_size + num_added_embeddings,
        shard_indices=shard_indices,
        embedding_dim=embedding_dim,
        weight_scale=None,
        quant_method=UnquantizedEmbeddingMethod(),
        num_embeddings_per_partition=local_rows,
        num_org_embeddings_per_partition=local_rows,
        num_added_embeddings_per_partition=0,
    )


def _load_rows(offloaded, rows, *, pinned=True):
    pointer = offloaded.weight.data_ptr()
    offloaded.weight_loader(offloaded.weight, rows)
    assert offloaded.weight.data_ptr() == pointer
    assert offloaded.weight.is_pinned() == pinned
    assert offloaded.weight.weight_loader.__self__ is offloaded
    assert offloaded.quant_method is None


@pytest.mark.parametrize("input_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("embedding_dim", [7, 64, 257])
def test_qwen4_ple_pinned_gather_tp1(input_dtype, embedding_dim):
    source = _make_source_embedding(embedding_dim=embedding_dim)
    offloaded = Qwen4ExpPinnedHostEmbedding(source)
    rows = torch.arange(8 * embedding_dim, dtype=torch.bfloat16, device=DEVICE).reshape(
        8, embedding_dim
    )
    _load_rows(offloaded, rows)

    ids = torch.tensor([[0, 7, 3], [4, 1, 6]], dtype=input_dtype, device=DEVICE)
    expected = rows.index_select(0, ids.long().flatten()).reshape(
        *ids.shape, embedding_dim
    )
    actual = offloaded(ids)

    assert actual.shape == expected.shape
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_qwen4_ple_pinned_gather_shard_boundaries_and_out_buffer():
    embedding_dim = 13
    source = _make_source_embedding(
        embedding_dim=embedding_dim,
        vocab_start=4,
        vocab_end=8,
        org_vocab_size=8,
        tp_size=2,
    )
    offloaded = Qwen4ExpPinnedHostEmbedding(source)
    rows = torch.arange(8 * embedding_dim, dtype=torch.bfloat16, device=DEVICE).reshape(
        8, embedding_dim
    )
    _load_rows(offloaded, rows)

    ids = torch.tensor([[-1, 3, 4], [7, 8, 100]], device=DEVICE)
    output = torch.full(
        (*ids.shape, embedding_dim),
        torch.nan,
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    actual = offloaded.gather(ids, out=output)
    expected = torch.zeros_like(output)
    expected[0, 2] = rows[4]
    expected[1, 0] = rows[7]

    assert actual.data_ptr() == output.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_qwen4_ple_pinned_gather_empty_input():
    offloaded = Qwen4ExpPinnedHostEmbedding(_make_source_embedding())
    _load_rows(offloaded, torch.zeros((8, 7), dtype=torch.bfloat16, device=DEVICE))
    ids = torch.empty((0, 3), dtype=torch.int64, device=DEVICE)
    actual = offloaded.gather(ids)
    assert actual.shape == (0, 3, 7)
    assert actual.numel() == 0


@pytest.mark.skipif(
    torch.version.cuda is None, reason="exact-size pinning is CUDA-only"
)
def test_qwen4_ple_pinned_table_bypasses_rounding_host_allocator():
    from sglang.srt.layers.ple_host_table import allocate_ple_host_table

    def torch_pinned_bytes():
        return torch.cuda.host_memory_stats().get("allocated_bytes.current", 0)

    # Repeat so a freed table's address range is handed out again.
    for _ in range(3):
        before = torch_pinned_bytes()
        table = allocate_ple_host_table((20, 150), torch.float8_e4m3fn, "pinned")
        assert table.is_pinned()
        # torch's pinned allocator would hand back a power-of-two block.
        assert torch_pinned_bytes() == before
        rows = torch.randint(0, 255, (20, 150), dtype=torch.uint8)
        table.view(torch.uint8).copy_(rows)
        assert torch.equal(table.view(torch.uint8).to(DEVICE).cpu(), rows)
        del table


def test_qwen4_ple_pinned_embedding_rejects_unsupported_weights():
    with pytest.raises(NotImplementedError, match="added vocabulary"):
        Qwen4ExpPinnedHostEmbedding(_make_source_embedding(num_added_embeddings=1))


def test_qwen4_ple_prefetch_buffer_lifecycle(monkeypatch):
    layer = Qwen4ExpPLELayer.__new__(Qwen4ExpPLELayer)
    nn.Module.__init__(layer)
    layer.ple_embed_dim = 7
    layer.ple_embedding = SimpleNamespace(
        ngram_embedding=Qwen4ExpPinnedHostEmbedding(
            _make_source_embedding(embedding_dim=layer.ple_embed_dim)
        )
    )
    layer._graph_prefetch_buffers = {}
    layer._eager_prefetch_buffer = None
    lookup_ids = torch.empty((0,), dtype=torch.int64, device=DEVICE)

    monkeypatch.setattr(qwen4_exp_module, "get_is_capture_mode", lambda: False)
    eager_large = layer._get_prefetch_buffer(8, lookup_ids)
    eager_small = layer._get_prefetch_buffer(3, lookup_ids)
    assert eager_small.data_ptr() == eager_large.data_ptr()
    assert layer._eager_prefetch_buffer.shape == (8, layer.ple_embed_dim)

    eager_grown = layer._get_prefetch_buffer(12, lookup_ids)
    eager_grown_small = layer._get_prefetch_buffer(4, lookup_ids)
    assert eager_grown_small.data_ptr() == eager_grown.data_ptr()
    assert layer._eager_prefetch_buffer.shape == (12, layer.ple_embed_dim)

    monkeypatch.setattr(qwen4_exp_module, "get_is_capture_mode", lambda: True)
    graph_three = layer._get_prefetch_buffer(3, lookup_ids)
    graph_five = layer._get_prefetch_buffer(5, lookup_ids)
    graph_three_reused = layer._get_prefetch_buffer(3, lookup_ids)
    assert graph_three_reused.data_ptr() == graph_three.data_ptr()
    assert graph_five.data_ptr() != graph_three.data_ptr()
    assert set(layer._graph_prefetch_buffers) == {3, 5}


@pytest.fixture
def single_rank_runtime_context():
    """``Qwen4ExpPLELayer.__init__`` reads the TP topology through
    ``VocabParallelEmbedding``; pin it to one rank without a process group."""
    override = get_context().override_server_args(tp_size=1)
    override.install()
    try:
        with get_parallel().override(
            tp_rank=0, tp_size=1, attn_tp_rank=0, attn_tp_size=1
        ):
            yield
    finally:
        override.restore()


def test_qwen4_ple_offload_avoids_device_table(single_rank_runtime_context):
    # sgl-project/sglang#39841: the table was built on the device before the
    # host table existed, so the flag needed a full per-rank shard of free VRAM.
    # Small everywhere except the n-gram table (16 heads x ~20k rows x 4 dims),
    # which must dominate the layer's footprint for the peak check to bite.
    config = Qwen4ExpTextConfig(
        vocab_size=64,
        hidden_size=16,
        hc_count=2,
        ple_embed_dim=64,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=20_000,
        eos_token_id=1,
        ple_offload_embedding=True,
    )
    torch.accelerator.synchronize()
    torch.accelerator.reset_peak_memory_stats()
    base = torch.accelerator.memory_allocated()
    with torch.device(DEVICE):  # the model loader builds every layer this way
        layer = Qwen4ExpPLELayer(config, prefix="ple", layer_id=0, ple_layer_index=0)
    peak = torch.accelerator.max_memory_allocated() - base

    emb = layer.ple_embedding.ngram_embedding
    table_bytes = emb.weight.numel() * emb.weight.element_size()
    assert peak < table_bytes // 2, (peak, table_bytes)
    assert emb.weight.device.type == "cpu" and emb.weight.is_pinned()
    assert emb.weight_scale.device.type == DEVICE
    assert not any(t.is_meta for t in (*layer.parameters(), *layer.buffers()))


def _file_backend_supported() -> bool:
    from sglang.srt.layers.ple_host_table import device_reads_pageable_memory

    return (
        torch.cuda.is_available()
        and device_reads_pageable_memory(torch.cuda.current_device()) is True
    )


@pytest.mark.skipif(
    not _file_backend_supported(),
    reason="the file backend needs a device that reads pageable host memory",
)
@pytest.mark.parametrize("embedding_dim", [7, 160])
def test_qwen4_ple_file_backend_matches_pinned(embedding_dim):
    with tempfile.TemporaryDirectory() as table_dir:
        pinned = Qwen4ExpPinnedHostEmbedding(
            _make_source_embedding(embedding_dim=embedding_dim)
        )
        filed = Qwen4ExpPinnedHostEmbedding(
            _make_source_embedding(embedding_dim=embedding_dim),
            backend="file",
            table_dir=table_dir,
        )
        assert pinned._file_prefetcher is None and filed._file_prefetcher is not None
        (name,) = os.listdir(table_dir)
        assert "rows0-8" in name  # this rank's vocabulary shard
        rows = torch.arange(
            8 * embedding_dim, dtype=torch.bfloat16, device="cuda"
        ).reshape(8, embedding_dim)
        _load_rows(pinned, rows)
        _load_rows(filed, rows, pinned=False)
        ids = torch.tensor([[0, 7, 3], [4, 1, 6]], dtype=torch.int64, device="cuda")
        torch.testing.assert_close(filed(ids), pinned(ids), rtol=0, atol=0)
        # A prefill-sized gather goes through the page-cache hint path.
        big = torch.randint(0, 8, (4096,), device="cuda")
        torch.testing.assert_close(
            filed(big), rows.index_select(0, big), rtol=0, atol=0
        )


@pytest.mark.skipif(
    not _file_backend_supported(),
    reason="the file backend needs a device that reads pageable host memory",
)
def test_qwen4_ple_file_backend_fp8_table():
    embedding_dim = 160
    with tempfile.TemporaryDirectory() as table_dir:
        filed = Qwen4ExpPinnedHostEmbedding(
            _make_source_embedding(
                embedding_dim=embedding_dim, dtype=torch.float8_e4m3fn
            ),
            backend="file",
            table_dir=table_dir,
        )
        assert filed.weight.dtype == torch.float8_e4m3fn
        rows = (
            torch.arange(8 * embedding_dim, dtype=torch.float32, device="cuda").reshape(
                8, embedding_dim
            )
            / 64
        ).to(torch.float8_e4m3fn)
        _load_rows(filed, rows, pinned=False)
        ids = torch.tensor([[0, 7, 3]], dtype=torch.int64, device="cuda")
        expected = (
            rows.index_select(0, ids.flatten())
            .to(torch.bfloat16)
            .reshape(1, 3, embedding_dim)
        )
        torch.testing.assert_close(filed(ids), expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not _file_backend_supported(),
    reason="the file backend needs a device that reads pageable host memory",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_qwen4_ple_file_backend_gathers_prefill_rows_on_the_host(monkeypatch, dtype):
    """A prefill-sized gather (>= PLE_FILE_PREFETCH_MIN_ROWS ids) from the file-backed
    table reads its rows on the host and gives the kernel's bytes: repeated ids, both
    shard edges, ids outside the shard (zero rows) and a shard none of the ids fall in.
    Control: a decode-sized gather stays in the kernel (no host staging). The GPU is taken
    as one that faults pageable pages through the driver (HMM), whatever this one does.
    Every staged gather first advises its rows' pages (WILLNEED), and the kernel takes
    the advice."""
    monkeypatch.setattr(
        qwen4_exp_module, "device_faults_pageable_pages", lambda device_index=0: True
    )
    embedding_dim = 160
    staged = []
    stage = Qwen4ExpPinnedHostEmbedding._stage_rows
    monkeypatch.setattr(
        Qwen4ExpPinnedHostEmbedding,
        "_stage_rows",
        lambda self, *a: staged.append(a[0].numel()) or stage(self, *a),
    )
    advised = []
    advise = qwen4_exp_module.advise_rows_willneed
    monkeypatch.setattr(
        qwen4_exp_module,
        "advise_rows_willneed",
        lambda fd, rows, row_bytes: (
            advised.append((rows.tolist(), advise(fd, rows, row_bytes)))
            or advised[-1][1]
        ),
    )
    with tempfile.TemporaryDirectory() as table_dir:
        filed = Qwen4ExpPinnedHostEmbedding(
            _make_source_embedding(
                embedding_dim=embedding_dim,
                dtype=dtype,
                vocab_start=4,
                vocab_end=8,
                org_vocab_size=8,
                tp_size=2,
            ),
            backend="file",
            table_dir=table_dir,
        )
        full = torch.randn(8, embedding_dim, dtype=torch.float32, device="cuda").to(
            dtype
        )
        _load_rows(filed, full, pinned=False)  # the loader keeps this rank's rows 4-7
        expected_row = full.to(torch.bfloat16)

        def gather(ids):
            # A sharded table: the output is preallocated (as the model does), since
            # allocating one goes through the TP group, which this test has none of.
            out = torch.empty(
                (*ids.shape, embedding_dim), dtype=torch.bfloat16, device="cuda"
            )
            return filed.gather(ids, out=out)

        def expected(ids):
            inside = (ids >= 4) & (ids < 8)
            rows = expected_row.index_select(0, ids.clamp(0, 7).flatten())
            return (rows * inside.flatten()[:, None]).reshape(*ids.shape, -1)

        big = torch.randint(-2, 12, (4096,), device="cuda")
        big[:4] = torch.tensor([4, 7, 3, 8], device="cuda")
        torch.testing.assert_close(gather(big), expected(big), rtol=0, atol=0)
        assert staged == [4096]
        in_shard = big[(big >= 4) & (big < 8)].unique().cpu() - 4
        assert advised == [(in_shard.tolist(), 1)]  # rows 0-3 share page 0
        outside = torch.full((2048,), 2, device="cuda")
        torch.testing.assert_close(
            gather(outside),
            torch.zeros(2048, embedding_dim, dtype=torch.bfloat16, device="cuda"),
            rtol=0,
            atol=0,
        )
        assert staged == [4096, 2048]
        assert advised[1:] == [([0], 1)]  # the row the kernel reads before zeroing
        small = torch.tensor([[4, 7, 3]], device="cuda")
        torch.testing.assert_close(gather(small), expected(small), rtol=0, atol=0)
        assert staged == [4096, 2048]  # decode-sized: the kernel reads the table
        assert len(advised) == 2


@pytest.mark.skipif(
    not _file_backend_supported(),
    reason="the file backend needs a device that reads pageable host memory",
)
def test_qwen4_ple_file_backend_keeps_gathers_in_kernel_with_host_page_tables(
    monkeypatch,
):
    """Control for the host gather: a GPU that reads pageable memory through the host's
    page tables (GB10) does not fault page by page, so a prefill-sized gather stays in
    the kernel, with the same bytes."""
    monkeypatch.setattr(
        qwen4_exp_module, "device_faults_pageable_pages", lambda device_index=0: False
    )
    staged = []
    stage = Qwen4ExpPinnedHostEmbedding._stage_rows
    monkeypatch.setattr(
        Qwen4ExpPinnedHostEmbedding,
        "_stage_rows",
        lambda self, *a: staged.append(a[0].numel()) or stage(self, *a),
    )
    embedding_dim = 160
    with tempfile.TemporaryDirectory() as table_dir:
        filed = Qwen4ExpPinnedHostEmbedding(
            _make_source_embedding(embedding_dim=embedding_dim, dtype=torch.bfloat16),
            backend="file",
            table_dir=table_dir,
        )
        rows = filed.weight.shape[0]
        full = torch.randn(rows, embedding_dim, device="cuda").to(torch.bfloat16)
        _load_rows(filed, full, pinned=False)
        big = torch.randint(0, rows, (4096,), device="cuda")
        torch.testing.assert_close(
            filed.gather(big), full.index_select(0, big), rtol=0, atol=0
        )
        assert staged == []


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_qwen4_ple_head_sharded_tp4_all_gather_parity(monkeypatch, dtype):
    # 8 n-gram heads with uneven boundaries sharded across TP4 (2 heads/rank).
    head_bounds = (0, 5, 12, 23, 31, 40, 53, 62, 75)
    total_vocab = head_bounds[-1]
    embedding_dim = 16
    tp_size = 4
    full = torch.randn(
        (total_vocab, embedding_dim), device=DEVICE, dtype=torch.float32
    ).to(dtype)

    tokens = 12
    ids = torch.empty((tokens, 8), dtype=torch.int64, device=DEVICE)
    for h in range(8):
        lo, hi = head_bounds[h], head_bounds[h + 1]
        ids[:, h] = torch.randint(lo, hi, (tokens,), device=DEVICE)
    ids[-1, :] = -1  # padding row must zero-fill

    monkeypatch.setattr(qwen4_exp_module, "is_dp_attention_enabled", lambda: False)
    local_outputs = []
    ranks = []
    for rank in range(tp_size):
        monkeypatch.setattr(
            qwen4_exp_module,
            "get_parallel",
            lambda r=rank: SimpleNamespace(tp_rank=r),
        )
        source = _make_source_embedding(
            dtype=dtype,
            embedding_dim=embedding_dim,
            vocab_start=rank * (total_vocab // tp_size),
            vocab_end=(rank + 1) * (total_vocab // tp_size),
            org_vocab_size=total_vocab,
            tp_size=tp_size,
        )
        emb = Qwen4ExpPinnedHostEmbedding(source, head_bounds=head_bounds)
        assert emb._use_head_sharding
        expected_start = head_bounds[rank * 2]
        expected_end = head_bounds[(rank + 1) * 2]
        assert emb.shard_indices.org_vocab_start_index == expected_start
        assert emb.shard_indices.org_vocab_end_index == expected_end
        assert emb.weight.shape == (expected_end - expected_start, embedding_dim)
        _load_rows(emb, full)
        out = torch.empty(
            (tokens, 2, embedding_dim), dtype=torch.bfloat16, device=DEVICE
        )
        local_outputs.append(emb.gather(ids, out=out))
        ranks.append(emb)

    def fake_all_gather(tensor, dim=-1):
        peers = [out.flatten(1) for out in local_outputs[1:]]
        return torch.cat([tensor, *peers], dim=dim)

    monkeypatch.setattr(
        qwen4_exp_module, "tensor_model_parallel_all_gather", fake_all_gather
    )
    reduced = ranks[0].reduce(local_outputs[0])
    assert reduced.shape == (tokens, 8, embedding_dim)

    expected = torch.zeros(
        (tokens, 8, embedding_dim), dtype=torch.bfloat16, device=DEVICE
    )
    full_bf16 = full.to(torch.bfloat16)
    valid = (ids >= 0) & (ids < total_vocab)
    expected[valid] = full_bf16[ids[valid]]
    torch.testing.assert_close(reduced, expected, rtol=0, atol=0)


def test_qwen4_ple_head_sharding_fallbacks_and_prefetch_size(monkeypatch):
    head_bounds = (0, 5, 12, 23, 31, 40, 53, 62, 75)
    total_vocab = head_bounds[-1]
    embedding_dim = 16
    monkeypatch.setattr(
        qwen4_exp_module, "get_parallel", lambda: SimpleNamespace(tp_rank=1)
    )

    def offload(tp_size, *, dp_attention=False):
        monkeypatch.setattr(
            qwen4_exp_module, "is_dp_attention_enabled", lambda: dp_attention
        )
        source = _make_source_embedding(
            embedding_dim=embedding_dim,
            vocab_end=total_vocab // tp_size,
            org_vocab_size=total_vocab,
            tp_size=tp_size,
        )
        return Qwen4ExpPinnedHostEmbedding(source, head_bounds=head_bounds)

    assert not offload(3)._use_head_sharding
    assert not offload(4, dp_attention=True)._use_head_sharding
    emb_hs = offload(4)
    assert emb_hs._use_head_sharding
    layer = SimpleNamespace(
        ple_embed_dim=8 * embedding_dim,
        ple_embedding=SimpleNamespace(ngram_embedding=emb_hs, ngram_heads=8),
    )
    monkeypatch.setattr(
        emb_hs,
        "allocate_output",
        lambda shape, device: torch.empty(shape, dtype=torch.bfloat16, device=device),
    )
    lookup_ids = torch.zeros((10, 8), dtype=torch.int64, device=DEVICE)
    buf = Qwen4ExpPLELayer._allocate_prefetch_buffer(layer, 10, lookup_ids)
    assert buf.shape == (10, 2 * embedding_dim)

    monkeypatch.setattr(
        qwen4_exp_module,
        "get_attn_tp_context",
        lambda: SimpleNamespace(input_scattered=True),
    )
    buf_sp = Qwen4ExpPLELayer._allocate_prefetch_buffer(layer, 10, lookup_ids)
    assert buf_sp.shape == (10, 8 * embedding_dim)


def _build_nvfp4_embedding_layer(
    vocab_size: int, hidden_size: int, group_size: int = 16
):
    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptFp4Config,
        ModelOptNvFp4EmbeddingMethod,
    )

    method = ModelOptNvFp4EmbeddingMethod(
        ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True, group_size=group_size)
    )
    layer = nn.Module()
    method.create_weights(
        layer,
        input_size_per_partition=hidden_size,
        output_partition_sizes=[vocab_size],
        input_size=hidden_size,
        output_size=vocab_size,
        params_dtype=torch.bfloat16,
    )
    generator = torch.Generator().manual_seed(0)
    layer.weight.data.copy_(
        torch.randint(
            0,
            256,
            (vocab_size, hidden_size // 2),
            dtype=torch.uint8,
            generator=generator,
        )
    )
    # Valid finite e4m3 bytes covering positive, negative, subnormal, and zero scales.
    valid_e4m3 = torch.tensor(
        [b for b in range(256) if (b & 0x7F) != 0x7F], dtype=torch.uint8
    )
    scale_idx = torch.randint(
        0,
        valid_e4m3.numel(),
        (vocab_size, hidden_size // group_size),
        generator=generator,
    )
    layer.weight_scale.data.copy_(valid_e4m3[scale_idx].view(torch.float8_e4m3fn))
    layer.weight_scale_2.data.fill_(0.125)
    return method, layer


@pytest.mark.skipif(
    torch.version.cuda is None, reason="NVFP4 Triton kernel is CUDA-only"
)
def test_nvfp4_embedding_cuda_triton_matches_reference():
    from sglang.kernels.ops.embeddings.nvfp4_embedding import nvfp4_embedding_lookup
    from sglang.test.quant_ref_utils import reference_dequant_nvfp4_embedding

    for hidden_size in (64, 128, 160, 2048):
        vocab_size = 32
        method, layer = _build_nvfp4_embedding_layer(vocab_size, hidden_size)
        layer = layer.cuda()
        ids = torch.tensor([[0, 7, 7, 31], [15, 2, 0, 19]], device="cuda")
        got = method.embedding(layer, ids)
        expected = reference_dequant_nvfp4_embedding(
            layer.weight.cpu()[ids.cpu().reshape(-1)],
            layer.weight_scale.cpu()[ids.cpu().reshape(-1)].float(),
            float(layer.weight_scale_2.cpu()),
        ).to(torch.bfloat16)
        assert tuple(got.shape) == (2, 4, hidden_size)
        assert got.dtype == torch.bfloat16
        torch.testing.assert_close(
            got.cpu().reshape(-1, hidden_size).float(),
            expected.float(),
            rtol=0,
            atol=0,
        )

    # Non-contiguous out must fail loudly via out.view(...) instead of writing to a copy.
    _, layer = _build_nvfp4_embedding_layer(16, 64)
    layer = layer.cuda()
    ids = torch.tensor([[0, 1], [2, 3]], device="cuda")
    for bad_out in (
        torch.empty((4, 2, 64), dtype=torch.bfloat16, device="cuda")[::2, :, :],
        torch.empty((2, 2, 128), dtype=torch.bfloat16, device="cuda")[:, :, ::2],
    ):
        with pytest.raises((RuntimeError, ValueError)):
            nvfp4_embedding_lookup(
                layer.weight,
                layer.weight_scale,
                layer.weight_scale_2,
                ids,
                out=bad_out,
            )


@pytest.mark.skipif(
    torch.version.cuda is None, reason="NVFP4 Triton kernel is CUDA-only"
)
def test_nvfp4_embedding_fp8_loads_from_bytes_parity(monkeypatch):
    """Force fp8_loads_from_bytes=True/False on both device and pinned-ptr paths."""
    from sglang.kernels.ops.embeddings import nvfp4_embedding as nvfp4_mod
    from sglang.test.quant_ref_utils import reference_dequant_nvfp4_embedding

    has_native_fp8 = torch.cuda.get_device_capability() >= (8, 9)
    modes = (True, False) if has_native_fp8 else (True,)
    vocab_size, hidden_size = 32, 160
    _, layer = _build_nvfp4_embedding_layer(vocab_size, hidden_size)
    layer_cuda = layer.cuda()
    ids = torch.tensor([[0, 7, 15, 31], [3, 19, 1, 24]], device="cuda")

    expected = reference_dequant_nvfp4_embedding(
        layer.weight.cpu()[ids.cpu().reshape(-1)],
        layer.weight_scale.cpu()[ids.cpu().reshape(-1)].float(),
        float(layer.weight_scale_2.cpu()),
    ).to(torch.bfloat16)

    # 1. RAW_PTRS=False (device tensor lookup)
    lookup_outputs = {}
    for from_bytes in modes:
        monkeypatch.setattr(nvfp4_mod, "fp8_loads_from_bytes", lambda _v=from_bytes: _v)
        got = nvfp4_mod.nvfp4_embedding_lookup(
            layer_cuda.weight,
            layer_cuda.weight_scale,
            layer_cuda.weight_scale_2,
            ids,
        )
        torch.testing.assert_close(
            got.cpu().reshape(-1, hidden_size).float(), expected.float(), rtol=0, atol=0
        )
        lookup_outputs[from_bytes] = got.view(torch.int16)
    if has_native_fp8:
        assert torch.equal(lookup_outputs[True], lookup_outputs[False])

    # 2. RAW_PTRS=True (pinned host/UVA gather with shard bounds & out-of-range zeroing)
    pinned_w = layer.weight.cpu().pin_memory()
    pinned_s = layer.weight_scale.cpu().pin_memory()
    vocab_start, vocab_end = 4, 20
    pinned_ids = torch.tensor([-1, 4, 10, 19, 20, 31], dtype=torch.int64, device="cuda")
    want_pinned = torch.zeros((pinned_ids.numel(), hidden_size), dtype=torch.bfloat16)
    for i, tid in enumerate(pinned_ids.cpu().tolist()):
        if vocab_start <= tid < vocab_end:
            local = tid - vocab_start
            want_pinned[i] = reference_dequant_nvfp4_embedding(
                pinned_w[local : local + 1],
                pinned_s[local : local + 1].float(),
                float(layer.weight_scale_2.cpu()),
            ).to(torch.bfloat16)[0]

    pinned_outputs = {}
    for from_bytes in modes:
        monkeypatch.setattr(nvfp4_mod, "fp8_loads_from_bytes", lambda _v=from_bytes: _v)
        out = torch.empty(
            (pinned_ids.numel(), hidden_size), dtype=torch.bfloat16, device="cuda"
        )
        nvfp4_mod.nvfp4_embedding_gather_pinned(
            pinned_w.data_ptr(),
            pinned_s.data_ptr(),
            layer_cuda.weight_scale_2,
            pinned_ids,
            out,
            embedding_dim=hidden_size,
            tp_vocab_start=vocab_start,
            tp_vocab_end=vocab_end,
            group_size=16,
        )
        torch.testing.assert_close(
            out.cpu().float(), want_pinned.float(), rtol=0, atol=0
        )
        pinned_outputs[from_bytes] = out.view(torch.int16)
    if has_native_fp8:
        assert torch.equal(pinned_outputs[True], pinned_outputs[False])


@pytest.mark.skipif(
    torch.version.cuda is None, reason="NVFP4 Triton kernel is CUDA-only"
)
def test_nvfp4_embedding_cuda_graph_capture_and_replay():
    vocab_size, hidden_size = 64, 128
    method, layer = _build_nvfp4_embedding_layer(vocab_size, hidden_size)
    layer = layer.cuda()
    static_ids = torch.tensor([1, 5, 19, 63], dtype=torch.int64, device="cuda")
    ref0 = method.embedding(layer, static_ids)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = method.embedding(layer, static_ids)

    graph.replay()
    torch.testing.assert_close(static_out, ref0, rtol=0, atol=0)

    new_ids = torch.tensor([0, 12, 33, 47], dtype=torch.int64, device="cuda")
    static_ids.copy_(new_ids)
    graph.replay()
    ref1 = method.embedding(layer, new_ids)
    torch.testing.assert_close(static_out, ref1, rtol=0, atol=0)


@pytest.mark.skipif(
    torch.version.cuda is None, reason="NVFP4 Triton kernel is CUDA-only"
)
def test_qwen4_ple_pinned_and_file_offload_nvfp4(single_rank_runtime_context):
    from sglang.srt.models.qwen4_exp import Qwen4ExpNGramEmbedding
    from sglang.test.quant_ref_utils import reference_dequant_nvfp4_embedding

    def run_offload(backend: str, table_dir: str | None = None):
        cfg = Qwen4ExpTextConfig(
            vocab_size=256,
            eos_token_id=0,
            hidden_size=64,
            num_hidden_layers=2,
            ple_embed_dim=256,
            ngram_size=2,
            heads_per_ngram=2,
            ngram_vocab_size_base=64,
            make_ngram_vocab_size_divisible_by=64,
            ple_embedding_dtype="nvfp4",
            ple_offload_embedding=True,
            ple_offload_backend=backend,
            ple_offload_dir=table_dir,
            split_ngram_parts=4,
        )
        ple_mod = Qwen4ExpNGramEmbedding(
            cfg,
            embedding_dim=cfg.ple_embed_dim,
            ple_layer_index=0,
            quant_config=None,
            prefix="model.layers.1.ple.ple_embedding",
        )
        emb = ple_mod.ngram_embedding
        try:
            assert isinstance(emb, Qwen4ExpPinnedHostEmbedding)
            assert emb.is_nvfp4
            assert emb.weight.is_pinned() == (backend == "pinned")
            assert emb.weight_scale.is_pinned() == (backend == "pinned")

            num_rows = emb.org_vocab_size
            head_dim = ple_mod.head_dim_per_ngram
            gen = torch.Generator().manual_seed(42)
            full_w = torch.randint(
                0, 256, (num_rows, head_dim // 2), dtype=torch.uint8, generator=gen
            )
            full_s = torch.randint(
                1, 8, (num_rows, head_dim // 16), dtype=torch.int32, generator=gen
            ).to(torch.float8_e4m3fn)
            emb.weight.data.copy_(full_w)
            emb.weight_scale.data.copy_(full_s)
            emb.weight_scale_2.data = torch.tensor(
                [0.25], dtype=torch.float32, device="cuda"
            )

            ids = torch.tensor(
                [[0, 11], [num_rows - 1, 77]], dtype=torch.long, device="cuda"
            )
            got = emb(ids)
            expected = reference_dequant_nvfp4_embedding(
                full_w[ids.cpu().reshape(-1)],
                full_s[ids.cpu().reshape(-1)].float(),
                0.25,
            ).to(torch.bfloat16)
            torch.testing.assert_close(
                got.cpu().reshape(-1, head_dim).float(),
                expected.float(),
                rtol=0,
                atol=0,
            )

            if backend == "file":
                # Prefill-sized gather exercises the shared _stage_table_rows host path.
                big = torch.randint(
                    0, num_rows, (4096,), dtype=torch.long, device="cuda"
                )
                got_big = emb(big)
                expected_big = reference_dequant_nvfp4_embedding(
                    full_w[big.cpu()[:8]],
                    full_s[big.cpu()[:8]].float(),
                    0.25,
                ).to(torch.bfloat16)
                torch.testing.assert_close(
                    got_big[:8].cpu().float(), expected_big.float(), rtol=0, atol=0
                )
        finally:
            emb.close()

    run_offload("pinned")
    if _file_backend_supported():
        with tempfile.TemporaryDirectory() as table_dir:
            run_offload("file", table_dir=table_dir)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
