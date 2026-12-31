"""Ascend 950 HiF8 QSMLA capture and replay with a padded NEXTN bucket."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from sgl_kernel_npu.operators import attention

from sglang.srt.hardware_backend.npu.attention.hif8_sparse_mla import HiF8SparseMLA
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.quantization.modelslim.schemes.modelslim_qk_hif8_per_tensor import (
    ModelSlimQKHiF8PerTensorScheme,
)


@pytest.mark.parametrize("width", [1, 4], ids=["draft-aux-stream", "target-verify"])
def test_hif8_sparse_mla_graph(width, monkeypatch):
    if not torch.npu.is_available() or not is_npu_arch35():
        pytest.skip("HiF8 QSMLA requires Ascend 950")

    device = torch.device("npu")
    batch, heads, dim, page = 8, 16, 512, 128
    rows = batch * width
    topk = HiF8SparseMLA.FUSED_TOPK_WIDTH
    pages = (topk + width - 2) // page + 1
    scheme = ModelSlimQKHiF8PerTensorScheme("model.layers.2.self_attn", "hif8")
    layer = SimpleNamespace(layer_id=2, scaling=dim**-0.5, scheme=scheme)
    scheme.q_scale = torch.tensor([0.5], device=device)
    scheme.k_scale = torch.tensor([0.25], device=device)
    scheme.q_inv_scale = scheme.q_scale.reciprocal().bfloat16()
    scheme.k_inv_scale = scheme.k_scale.reciprocal().bfloat16()

    rng = torch.Generator().manual_seed(42)
    q = torch.randn(rows, heads, dim, generator=rng).bfloat16().to(device)
    kv = torch.randn(batch * pages, page, 1, dim, generator=rng).bfloat16().to(device)
    cache, _, _ = scheme.quantize_cache(kv, None)
    table = torch.arange(batch * pages, dtype=torch.int32, device=device).view(
        batch, pages
    )
    indices = torch.empty((rows, topk), dtype=torch.int32, device=device)
    ends = torch.empty(batch, dtype=torch.int64, device=device)
    lens = torch.empty(batch, dtype=torch.int32, device=device)
    state = HiF8SparseMLA(attention, device, batch, heads, rows)
    stream = torch.npu.Stream()
    draft = torch.npu.Stream() if width == 1 else None

    def update(active, keys):
        ends.copy_(torch.arange(1, batch + 1).clamp(max=active) * width)
        lens.fill_(keys + width - 1)
        lens[active:] = width + 1
        # Leave stale indices in inactive slots to exercise the live-row mask.
        indices.fill_(-1)
        indices[:, :keys].copy_(
            torch.arange(keys, dtype=torch.int32).expand(rows, keys)
        )

    def run(plan, aux=None):
        if aux is not None:
            plan.prepare_draft(aux, indices, ends, lens, pages * page, dim)
        return plan.forward(
            layer, q, cache, indices, table, ends, lens, width, fixed_width=True
        )

    def addresses():
        return tuple(
            x.data_ptr()
            for x in (
                state.plan,
                state.cu_q,
                state.used_q,
                state.lengths,
                state.empty_rows,
                state.sinks,
                indices,
                ends,
                lens,
            )
        )

    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        initial = addresses()
        update(batch, topk)
        for _ in range(3):
            run(state, draft)
        torch.npu.synchronize()

        # Capture must record exactly one producer, even after warmup on this state.
        producers = []
        metadata = attention.quant_sparse_flash_mla_metadata

        def record_stream(**kwargs):
            producers.append(torch.npu.current_stream())
            return metadata(**kwargs)

        graph = torch.npu.NPUGraph()
        with monkeypatch.context() as patch:
            patch.setattr(attention, "quant_sparse_flash_mla_metadata", record_stream)
            with torch.npu.graph(graph, stream=stream):
                output = run(state, draft)
        assert producers == [draft if draft is not None else stream]
        assert state.pending_draft is None

        # Change KV length independently of the live batch, then restore the bucket.
        for active, keys in [(8, topk), (5, 257), (5, 129), (3, 1), (8, topk)]:
            update(active, keys)
            graph.replay()
            live = active * width
            actual = output[:live].cpu()
            assert addresses() == initial
            assert state.cu_q.tolist() == list(range(0, rows + 1, width))
            assert state.used_q.tolist() == [width] * active + [0] * (batch - active)
            assert state.lengths.flatten().tolist() == [keys] * live + [0] * (
                rows - live
            )
            eager = HiF8SparseMLA(attention, device, batch, heads, rows)
            expected = run(eager)[:live].cpu()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
