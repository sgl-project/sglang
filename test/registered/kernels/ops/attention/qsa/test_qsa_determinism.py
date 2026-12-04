import sys
from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.batch_invariant_ops import (
    disable_batch_invariant_mode,
    enable_batch_invariant_mode,
)
from sglang.srt.layers.attention.qsa import kernel as qsa_kernel
from sglang.srt.layers.attention.qsa import qsa_indexer as qsa_indexer_module
from sglang.srt.layers.attention.qsa.kernel import qsa_fast_topk
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.layers.attention.qsa.sparse_attn import (
    sparse_gqa_fwd_interface_triton,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="nightly", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def batch_invariant_mode() -> Iterator[None]:
    enable_batch_invariant_mode()
    try:
        yield
    finally:
        disable_batch_invariant_mode()


@pytest.mark.parametrize(
    ("topk", "force_fallback", "stock_sm120"),
    [
        (512, False, False),
        (512, True, False),
        (2048, False, False),
        (2048, True, False),
        (512, False, True),
    ],
)
def test_qsa_topk_ragged_ties_and_graph(
    topk: int, force_fallback: bool, stock_sm120: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if stock_sm120:
        disable_batch_invariant_mode()
        monkeypatch.setattr(qsa_kernel, "is_sm120", lambda: True)
    elif force_fallback:
        monkeypatch.setattr(qsa_kernel, "is_sm120", lambda: False)
        import flashinfer

        def unsupported(*args, **kwargs):
            raise NotImplementedError("no deterministic graph-safe Top-K backend")

        monkeypatch.setattr(flashinfer, "top_k_ragged_transform", unsupported)
    torch.manual_seed(42)
    lengths = [0, 1, 31, 511, 512, 513, 2047, 2048, 2049]
    logits = torch.randint(0, 32, (len(lengths), 4096), device="cuda").float()
    starts = torch.arange(len(lengths), dtype=torch.int32, device="cuda") * 37
    ends = starts + torch.tensor(lengths, dtype=torch.int32, device="cuda")

    def reference() -> torch.Tensor:
        expected = torch.full(
            (len(lengths), topk), -1, dtype=torch.int32, device="cuda"
        )
        for row, (start, end) in enumerate(zip(starts.tolist(), ends.tolist())):
            order = logits[row, start:end].argsort(descending=True, stable=True)
            count = min(end - start, topk)
            expected[row, :count] = order[:count].sort().values.to(torch.int32)
        return expected

    torch.testing.assert_close(
        qsa_fast_topk(logits, starts, ends, topk), reference(), rtol=0, atol=0
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = qsa_fast_topk(logits, starts, ends, topk)
    graph.replay()
    torch.testing.assert_close(captured, reference(), rtol=0, atol=0)

    starts.add_(7)
    ends.copy_(starts + torch.tensor(lengths[::-1], dtype=torch.int32, device="cuda"))
    logits.neg_()
    graph.replay()
    torch.testing.assert_close(captured, reference(), rtol=0, atol=0)


@pytest.mark.parametrize("stock_sm120", [False, True])
def test_qsa_decode_topk_repeatability(
    stock_sm120: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if stock_sm120:
        disable_batch_invariant_mode()
    monkeypatch.setattr(qsa_kernel, "is_sm120", lambda: stock_sm120)
    torch.manual_seed(42)
    logits = torch.randn(16, 2048, device="cuda").round()

    def mock_mqa_decode(
        *args: object, min_scored_len: int, rows_per_request: int, num_query_heads: int
    ) -> torch.Tensor:
        assert min_scored_len == (512 if stock_sm120 else 0)
        assert rows_per_request == 1
        return logits

    monkeypatch.setattr(qsa_indexer_module, "qsa_mqa_decode", mock_mqa_decode)
    indexer = SimpleNamespace(block_topk=512, index_n_heads=4)
    lengths = torch.full((16,), 2048, dtype=torch.int32, device="cuda")
    results = [
        QSAIndexer.select_decode_tokens(
            indexer,
            q=logits,
            compressed_cache=logits,
            compressed_page_table=lengths,
            compressed_lengths=lengths,
            max_model_len=2048,
            query_positions=lengths,
            sequence_lengths=lengths,
            defer_expansion=True,
        )
        for _ in range(4)
    ]
    for actual in results[1:]:
        torch.testing.assert_close(actual, results[0], rtol=0, atol=0)


@pytest.mark.parametrize("force_wrong_cutoff", [False, True])
def test_qsa_sm120_full_precision_cutoff_and_graph(
    force_wrong_cutoff: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    disable_batch_invariant_mode()
    monkeypatch.setattr(qsa_kernel, "is_sm120", lambda: True)
    width = 8256
    # The long row's FP32 values differ but all map to the same FP16 bucket.
    # The native selector can discard valid entries when its 4096-ID bin fills.
    values = 1 + torch.arange(width, dtype=torch.float32, device="cuda") * (2**-25)
    assert torch.unique(values.half()).numel() == 1
    storage = values.repeat(5, 2)
    logits = storage[:, :width]
    logits[1, ::2] = -0.0
    logits[1, 1::2] = 0.0
    logits[2, 0::2] = -torch.inf
    logits[2, 1::2] = torch.inf
    logits[3:].fill_(float("nan"))
    starts = torch.tensor([17, 23, 31, 37, 0], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([8192, 4101, 513, 512, 0], dtype=torch.int32, device="cuda")
    if force_wrong_cutoff:
        from sglang.kernels.ops.attention import fast_topk as fast_topk_module

        def deliberately_wrong(score, lengths, topk, row_starts=None):
            indices = torch.arange(topk, dtype=torch.int32, device=score.device)
            return torch.where(indices < lengths[:, None], indices, -1)

        monkeypatch.setattr(fast_topk_module, "fast_topk", deliberately_wrong)

    def run():
        return qsa_fast_topk(logits, starts, starts + lengths, topk=512)

    def reference():
        return qsa_kernel._torch_deterministic_qsa_topk(logits, starts, lengths, 512)

    torch.testing.assert_close(run(), reference(), rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for _ in range(3):
        graph.replay()
        torch.testing.assert_close(captured, reference(), rtol=0, atol=0)
    starts.add_(7)
    logits[1, 900:1200] = float("nan")
    logits[0].neg_()
    lengths[0] = 9
    graph.replay()
    torch.testing.assert_close(captured, reference(), rtol=0, atol=0)


@pytest.mark.parametrize(("rows", "width"), [(0, 4096), (4, 0)])
def test_qsa_sm120_empty_scores(
    rows: int, width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    disable_batch_invariant_mode()
    monkeypatch.setattr(qsa_kernel, "is_sm120", lambda: True)
    logits = torch.empty((rows, width), device="cuda")
    lengths = torch.zeros(rows, dtype=torch.int32, device="cuda")
    torch.testing.assert_close(
        qsa_fast_topk(logits, lengths, lengths, topk=512),
        torch.full((rows, 512), -1, dtype=torch.int32, device="cuda"),
        rtol=0,
        atol=0,
    )


def test_qsa_prefill_batch_invariance() -> None:
    torch.manual_seed(42)
    seq, heads, dim = 256, 3, 256
    q = torch.randn(seq, heads, dim, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(seq, 1, dim, dtype=q.dtype, device=q.device)
    v = torch.randn_like(k)
    positions = torch.arange(seq, device=q.device)
    indices = positions.expand(seq, -1).to(torch.int32).contiguous()
    indices.masked_fill_(positions[None, :] > positions[:, None], -1)
    cu = torch.tensor([0, seq], dtype=torch.int32, device=q.device)
    reference = sparse_gqa_fwd_interface_triton(q, k, v, seq, indices, cu, dim**-0.5)
    for copies in (4, 8):
        actual = sparse_gqa_fwd_interface_triton(
            q.repeat(copies, 1, 1),
            k.repeat(copies, 1, 1),
            v.repeat(copies, 1, 1),
            seq,
            indices.repeat(copies, 1),
            torch.arange(copies + 1, dtype=torch.int32, device=q.device) * seq,
            dim**-0.5,
        )
        torch.testing.assert_close(actual[:seq], reference, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
