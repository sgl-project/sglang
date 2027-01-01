"""Absolute-position checks for Ascend decoder SWA reads."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.hardware_backend.npu.dsv4.decoder_replay import (
    build_tail,
    replay_window,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")


@pytest.mark.parametrize(
    "seq,starts",
    [
        ([4096, 65], [3968, 0]),
        ([4097, 8191, 1], [3969, 8063, 0]),
        ([129, 300, 641], [1, 172, 129]),
    ],
)
def test_window_gathers_original_absolute_slots(seq, starts):
    page_size = 128
    width = (max(seq) + page_size - 1) // page_size
    ids = torch.arange(len(seq) * width).flip(0).view(len(seq), width).int()
    pool = torch.arange(ids.numel() * page_size).view(-1, page_size, 1, 1)
    window = replay_window(ids, seq, starts, page_size)
    actual = window.pages(pool)
    for i, (start, end) in enumerate(zip(starts, seq)):
        expected = pool[ids[i].long()].flatten()[start:end]
        result = actual[window.table[i].long()].flatten()[: window.lengths[i]]
        torch.testing.assert_close(result, expected)
    if all(s % page_size == 0 for s in starts):
        assert actual is pool


@pytest.mark.parametrize("dspark", [True, False])
def test_mixed_queries_and_full_readers(dspark):
    # A cold extend, an append with a cached window, and a prompt-logprob reader.
    seq, ext = [4097, 8224, 420], [4097, 32, 201]
    pos = torch.cat([torch.arange(n - e, n) for n, e in zip(seq, ext)])
    batch = SimpleNamespace(
        positions=pos,
        out_cache_loc=torch.arange(len(pos)) + 128,
        seq_lens_cpu=torch.tensor(seq),
        extend_seq_lens_cpu=ext,
        capture_hidden_mode=CaptureHiddenMode.FULL,
        return_logprob=True,
        extend_logprob_start_lens_cpu=[4097, 32, 0],
    )
    table = torch.arange(3 * 65, dtype=torch.int32).reshape(3, 65).flip(1)
    full = SimpleNamespace(swa_page_table=table)
    fm = build_tail(batch, full, 128, 128, 2, dspark)
    tail = fm.late_layer_tail
    kept = [128, 32, 201] if dspark else ext
    assert tail.extend_seq_lens_cpu == kept
    assert fm.actual_seq_lengths_q_pa.tolist() == [0, kept[0], sum(kept[:2]), sum(kept)]
    assert tail.rows(pos).equal(tail.positions)
    assert tail.rows(batch.out_cache_loc).equal(tail.swa_out_cache_loc)
    assert tail.positions.numel() % 2 == 0
    if dspark:
        assert tail.real_rows_count == 361
        assert tail.swa_out_cache_loc[-1] == 0
    assert full.swa_page_table is table
    pool = torch.arange(table.numel() * 128).view(-1, 128, 1, 1)
    local = fm.replay_window.pages(pool)
    for i, count in enumerate(kept):
        source = pool[table[i].long()].flatten()
        read = local[fm.swa_page_table[i].long()].flatten()
        width = int(fm.replay_window.lengths[i])
        first = seq[i] - count
        floor = seq[i] - 128 if dspark and i != 2 else 0
        for j in range(count):
            end = first + j + 1
            x = width - count + j + 1
            assert read[max(0, x - 128) : x].equal(source[max(floor, end - 128) : end])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
