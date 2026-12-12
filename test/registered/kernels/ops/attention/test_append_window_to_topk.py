# Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsa.append_window_to_topk import append_window_to_topk
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-large")

PAGE_SIZE = 64


def _reference(topk_slots, seq_lens, page_table, page_rows, window, alignment):
    num_rows, topk = topk_slots.shape
    width = -(-(topk + window) // alignment) * alignment
    out = torch.full((num_rows, width), -1, dtype=torch.int32)
    lengths = torch.zeros(num_rows, dtype=torch.int32)
    for row in range(seq_lens.numel()):
        seq_len = int(seq_lens[row])
        topk_len = min(max(seq_len - window, 0), topk)
        window_len = min(seq_len, window)
        out[row, :topk_len] = topk_slots[row, :topk_len]
        table_row = int(page_rows[row]) if page_rows is not None else row
        for i in range(window_len):
            pos = seq_len - window_len + i
            page = int(page_table[table_row, pos // PAGE_SIZE])
            out[row, topk_len + i] = page * PAGE_SIZE + pos % PAGE_SIZE
        lengths[row] = topk_len + window_len
    return out, lengths


@pytest.mark.parametrize("use_page_rows", [False, True])
@pytest.mark.parametrize("seq_lens", [[1, 5, 128, 129, 700, 3000], [2200, 4096]])
def test_append_window_to_topk(seq_lens, use_page_rows):
    torch.manual_seed(0)
    topk, window, alignment = 2048, 128, 128
    live = len(seq_lens)
    num_rows = live + 2
    num_pages = 4096 // PAGE_SIZE + 1
    if use_page_rows:
        page_table = torch.randperm(4 * num_pages, dtype=torch.int32).view(4, num_pages)
        page_rows = torch.randint(0, 4, (live,), dtype=torch.int32)
    else:
        page_table = torch.randperm(live * num_pages, dtype=torch.int32).view(
            live, num_pages
        )
        page_rows = None
    topk_slots = torch.randint(0, 1 << 20, (num_rows, topk), dtype=torch.int32)
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32)

    out, lengths = append_window_to_topk(
        topk_slots.cuda(),
        seq_lens_t.cuda(),
        page_table.cuda(),
        window=window,
        page_size=PAGE_SIZE,
        alignment=alignment,
        page_rows=None if page_rows is None else page_rows.cuda(),
    )
    ref_out, ref_lengths = _reference(
        topk_slots, seq_lens_t, page_table, page_rows, window, alignment
    )
    torch.testing.assert_close(out.cpu(), ref_out, rtol=0, atol=0)
    torch.testing.assert_close(lengths.cpu()[:live], ref_lengths[:live], rtol=0, atol=0)
    assert (lengths.cpu()[live:] == 0).all()


def test_append_window_to_topk_ragged():
    torch.manual_seed(0)
    topk, window, alignment = 2048, 128, 128
    seq_lens = torch.tensor([3, 130, 2500], dtype=torch.int32)
    offsets = torch.tensor([0, 3, 133], dtype=torch.int32)
    topk_slots = torch.randint(0, 1 << 20, (4, topk), dtype=torch.int32)
    out, lengths = append_window_to_topk(
        topk_slots.cuda(),
        seq_lens.cuda(),
        torch.zeros(1, 1, dtype=torch.int32, device="cuda"),
        window=window,
        page_size=PAGE_SIZE,
        alignment=alignment,
        ragged_offsets=offsets.cuda(),
    )
    out, lengths = out.cpu(), lengths.cpu()
    for row, (seq_len, offset) in enumerate(zip(seq_lens.tolist(), offsets.tolist())):
        topk_len = min(max(seq_len - window, 0), topk)
        window_len = min(seq_len, window)
        assert lengths[row] == topk_len + window_len
        assert torch.equal(out[row, :topk_len], topk_slots[row, :topk_len])
        expected = torch.arange(seq_len - window_len, seq_len, dtype=torch.int32)
        assert torch.equal(
            out[row, topk_len : topk_len + window_len], expected + offset
        )
    assert lengths[3] == 0


def test_append_window_to_topk_negative_page_rows_and_strided_inputs():
    torch.manual_seed(7)
    # Place canary rows immediately before page_table in shared backing storage
    # so negative page_rows would silently read canary data without a >= 0 check.
    pt_backing = torch.full((8, 4), 7777, dtype=torch.int32, device="cuda")
    page_table = pt_backing[2:6]
    page_table[:] = torch.arange(16, dtype=torch.int32, device="cuda").view(4, 4)

    topk_backing = torch.randint(0, 1 << 16, (4, 12), dtype=torch.int32, device="cuda")
    topk_slots = topk_backing[:, :4]  # padded row stride
    seq_lens = torch.tensor([10, 10, 8, 12], dtype=torch.int32, device="cuda")
    page_rows = torch.tensor([0, -1, -5, 4], dtype=torch.int32, device="cuda")

    out, lengths = append_window_to_topk(
        topk_slots,
        seq_lens,
        page_table,
        window=4,
        page_size=PAGE_SIZE,
        alignment=4,
        page_rows=page_rows,
    )
    # Row 0 is valid (page_row=0, page 0, positions 6..9).
    assert torch.equal(out[0, :4], topk_slots[0])
    assert out[0, 4:8].tolist() == [6, 7, 8, 9]
    # Rows 1, 2 (negative page_rows) and row 3 (page_row >= page_table_rows)
    # must emit -1 for all window slots rather than reading OOB canary memory.
    for r in (1, 2, 3):
        assert out[r, 4:8].tolist() == [-1, -1, -1, -1]
    assert lengths.tolist() == [8, 8, 8, 8]

    # Strided 1D seq_lens, page_rows, and ragged_offsets must match contiguous.
    seq_backing = torch.tensor(
        [10, 999, 20, 888, 3, 777], dtype=torch.int32, device="cuda"
    )
    seq_strided = seq_backing[::2]
    pr_backing = torch.tensor([0, 3, 1, 2, 2, 0], dtype=torch.int32, device="cuda")
    pr_strided = pr_backing[::2]
    topk_3 = topk_slots[:3]
    out_s, len_s = append_window_to_topk(
        topk_3,
        seq_strided,
        page_table,
        window=4,
        page_size=PAGE_SIZE,
        alignment=4,
        page_rows=pr_strided,
    )
    out_c, len_c = append_window_to_topk(
        topk_3.contiguous(),
        seq_strided.contiguous(),
        page_table,
        window=4,
        page_size=PAGE_SIZE,
        alignment=4,
        page_rows=pr_strided.contiguous(),
    )
    assert torch.equal(out_s, out_c)
    assert torch.equal(len_s, len_c)

    rag_backing = torch.tensor(
        [0, 999, 100, 888, 250, 777], dtype=torch.int32, device="cuda"
    )
    rag_strided = rag_backing[::2]
    out_rs, len_rs = append_window_to_topk(
        topk_3,
        seq_strided,
        torch.empty((0, 0), dtype=torch.int32, device="cuda"),
        window=4,
        page_size=PAGE_SIZE,
        alignment=4,
        ragged_offsets=rag_strided,
    )
    out_rc, len_rc = append_window_to_topk(
        topk_3.contiguous(),
        seq_strided.contiguous(),
        torch.zeros((1, 1), dtype=torch.int32, device="cuda"),
        window=4,
        page_size=PAGE_SIZE,
        alignment=4,
        ragged_offsets=rag_strided.contiguous(),
    )
    assert torch.equal(out_rs, out_rc)
    assert torch.equal(len_rs, len_rc)


def test_append_window_to_topk_edge_shapes():
    page_table = torch.arange(8, dtype=torch.int32, device="cuda").view(2, 4)
    seq_lens = torch.tensor([10, 3], dtype=torch.int32, device="cuda")

    # window == 0 (no window slots, page_size unused)
    topk_4 = torch.randint(0, 100, (2, 4), dtype=torch.int32, device="cuda")
    out0, len0 = append_window_to_topk(
        topk_4, seq_lens, page_table, window=0, page_size=0, alignment=4
    )
    assert out0.shape == (2, 4)
    assert len0.tolist() == [4, 3]
    assert torch.equal(out0[0], topk_4[0])
    assert torch.equal(out0[1, :3], topk_4[1, :3])
    assert out0[1, 3].item() == -1

    # topk == 0 and window == 0 -> out_width == 0
    empty_topk = torch.empty((2, 0), dtype=torch.int32, device="cuda")
    out_z, len_z = append_window_to_topk(
        empty_topk, seq_lens, page_table, window=0, page_size=PAGE_SIZE, alignment=4
    )
    assert out_z.shape == (2, 0)
    assert len_z.tolist() == [0, 0]

    # Singleton inner width with non-unit stride(1) accepted
    topk_1 = torch.tensor([[11, 99], [22, 88]], dtype=torch.int32, device="cuda")[
        :, ::2
    ]
    pt_1 = torch.tensor([[0, 99], [1, 88]], dtype=torch.int32, device="cuda")[:, ::2]
    out_1, len_1 = append_window_to_topk(
        topk_1, seq_lens, pt_1, window=2, page_size=PAGE_SIZE, alignment=4
    )
    out_1c, len_1c = append_window_to_topk(
        topk_1.contiguous(),
        seq_lens,
        pt_1.contiguous(),
        window=2,
        page_size=PAGE_SIZE,
        alignment=4,
    )
    assert torch.equal(out_1, out_1c)
    assert torch.equal(len_1, len_1c)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
