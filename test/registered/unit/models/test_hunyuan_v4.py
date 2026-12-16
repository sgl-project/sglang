import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import hunyuan_v4, hunyuan_v4_flash
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TupleLinear(nn.Module):
    def __init__(self, input_size, output_size, dtype):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(output_size, input_size, dtype=dtype), requires_grad=False
        )

    def forward(self, inputs):
        return nn.functional.linear(inputs, self.weight), None


def test_attention_gate_non_bf16_model_fallback_parity():
    torch.manual_seed(0)
    attention = hunyuan_v4.HYV4Attention.__new__(hunyuan_v4.HYV4Attention)
    nn.Module.__init__(attention)
    attention.linear_gate = TupleLinear(8, 256, torch.float32)
    attention.local_gate_width = 256
    attention._gate_backend = "eager"
    attention._gate_fallback_backend = "eager"
    hidden_states = torch.randn(3, 8)
    attn_out = torch.randn(3, 256)

    gate = attention.prepare_attention_output_gate(hidden_states)
    actual = attention.apply_attention_output_gate(attn_out, gate)
    expected = attn_out * torch.sigmoid(
        nn.functional.linear(hidden_states, attention.linear_gate.weight)
    )

    torch.testing.assert_close(actual, expected)


def test_flash_window_indexer_shares_per_pass_indices_and_ragged_offsets(monkeypatch):
    attn_metadata = SimpleNamespace(
        topk_indices_offset=torch.tensor([0, 0, 128, 128], dtype=torch.int32),
    )
    pages_a = torch.arange(8, dtype=torch.int32).view(2, 4)
    pages_b = torch.arange(8, 16, dtype=torch.int32).view(2, 4)
    current_pages = {"table": pages_a}

    def make_metadata():
        return SimpleNamespace(
            attn_metadata=attn_metadata,
            topk_transform_method=TopkTransformMethod.RAGGED,
            get_seqlens_expanded=lambda: torch.tensor([3, 4, 5, 6], dtype=torch.int32),
            get_page_table_1=lambda: None,
            get_page_table_64=lambda: current_pages["table"],
        )

    backend = SimpleNamespace(get_indexer_metadata=lambda layer_id, fb: make_metadata())
    monkeypatch.setattr(hunyuan_v4_flash, "get_attn_backend", lambda: backend)
    calls = []

    def fake_window_indices(positions, pages, row_to_batch, offsets, window, topk):
        calls.append((positions, pages, row_to_batch, offsets, window, topk))
        return torch.full((positions.shape[0], topk), len(calls), dtype=torch.int32)

    monkeypatch.setattr(
        hunyuan_v4_flash.indexpool_kernels, "window_indices", fake_window_indices
    )

    forward_batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        batch_size=2,
        seq_lens=torch.tensor([4, 6], dtype=torch.int64),
        seq_lens_cpu=[4, 6],
        extend_seq_lens=torch.tensor([2, 2], dtype=torch.int64),
        hy4f_layouts={},
    )
    q_lora = torch.zeros(4, 16)
    indexer_0 = hunyuan_v4_flash.FlashWindowIndexer(window=512, index_topk=512)
    indexer_1 = hunyuan_v4_flash.FlashWindowIndexer(window=512, index_topk=512)

    out_0 = indexer_0(None, q_lora, None, forward_batch, layer_id=0)
    out_1 = indexer_1(None, q_lora, None, forward_batch, layer_id=1)
    assert out_0 is out_1
    assert len(calls) == 1

    layout = next(iter(forward_batch.hy4f_layouts.values()))
    off_0 = hunyuan_v4_flash._ragged_offsets(layout)
    off_1 = hunyuan_v4_flash._ragged_offsets(layout)
    assert off_0 is off_1
    assert torch.equal(off_0, torch.tensor([0, 0, 128, 128], dtype=torch.int64))

    current_pages["table"] = pages_b
    out_2 = indexer_1(None, q_lora, None, forward_batch, layer_id=2)
    assert out_2 is not out_0
    assert len(calls) == 2


def test_flash_window_indexer_distinguishes_page_views_at_same_address(monkeypatch):
    wide = torch.arange(8, dtype=torch.int32).view(2, 4)
    narrow = wide[:, :2]
    assert narrow.data_ptr() == wide.data_ptr()
    pages_by_layer = (narrow, wide)
    lengths = torch.tensor([193, 193], dtype=torch.int32)
    attn_metadata = object()

    def get_indexer_metadata(layer_id, _batch):
        return SimpleNamespace(
            attn_metadata=attn_metadata,
            topk_transform_method=TopkTransformMethod.PAGED,
            get_seqlens_int32=lambda: lengths,
            get_page_table_64=lambda: pages_by_layer[layer_id],
        )

    backend = SimpleNamespace(get_indexer_metadata=get_indexer_metadata)
    monkeypatch.setattr(hunyuan_v4_flash, "get_attn_backend", lambda: backend)

    def one_token_window(positions, pages, row_to_batch, offsets, window, topk):
        col = (positions // 64).clamp_max(pages.size(1) - 1)
        return (pages[row_to_batch, col] * 64 + positions % 64).int().unsqueeze(1)

    monkeypatch.setattr(
        hunyuan_v4_flash.indexpool_kernels, "window_indices", one_token_window
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        seq_lens=lengths,
        seq_lens_cpu=None,
        hy4f_layouts={},
    )
    indexer = hunyuan_v4_flash.FlashWindowIndexer(window=1, index_topk=1)
    q_lora = torch.empty(2, 1)

    for layer_id, expected in enumerate(([64, 320], [192, 448])):
        indices = indexer(None, q_lora, None, batch, layer_id=layer_id)
        assert indices.squeeze(1).tolist() == expected


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
