import pytest
import torch
from sglang_activation_monitor_sidecar.pending import PendingRows

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def test_out_of_order_overlap_and_conflict_preserve_original_rows():
    pending = PendingRows()
    original = torch.arange(12).reshape(6, 2).float()
    assert pending.add(2, (2, 3), (original[2:4],), 10.0, 1.0) == 2
    assert not pending.peek(0, 6)
    assert pending.add(0, tuple(range(6)), (original + 100,), 20.0, 2.0) == 4
    assert len(pending) == 6 and 0 in pending and not pending.contains(6)
    batch = pending.peek(0, 6)
    expected = original + 100
    expected[2:4] = original[2:4]
    torch.testing.assert_close(batch.tensors[0], expected, rtol=0, atol=0)
    assert batch.tokens == tuple(range(6))
    assert batch.timings == ((2, 20.0, 2.0), (2, 10.0, 1.0), (2, 20.0, 2.0))
    before = pending.bytes
    with pytest.raises(ValueError, match="token mismatch"):
        pending.add(4, (4, 99, 6, 7), (torch.zeros(4, 2),), 30.0, 3.0)
    assert pending.bytes == before and len(pending) == 6 and 6 not in pending
    assert pending.add(0, tuple(range(6)), (original - 100,), 30.0, 3.0) == 0
    torch.testing.assert_close(pending.peek(0, 6).tensors[0], expected, rtol=0, atol=0)


def test_backing_storage_stays_charged_until_last_view_is_consumed():
    pending = PendingRows()
    backing = torch.zeros(4096, 64)
    allocation = backing.untyped_storage().nbytes()
    pending.add(0, (10, 11), (backing[:2],), 0.0, 0.0)
    assert pending.bytes >= allocation
    pending.add(4, (14,), (backing[4:5],), 0.0, 0.0)
    assert allocation <= pending.bytes < allocation * 2
    assert len(pending.peek(0, 10)) == 2  # Stop at the missing interval.
    pending.consume(0, 1)
    assert pending.bytes >= allocation and 0 not in pending and 1 in pending
    with pytest.raises(ValueError, match="missing pending rows"):
        pending.consume(1, 4)
    assert len(pending) == 2
    pending.consume(1, 1)
    assert pending.bytes >= allocation
    pending.consume(4, 1)
    assert pending.bytes == 0 and not pending


def test_chunk_boundaries_and_replay_match_dense_scoring_input():
    pending = PendingRows()
    values = torch.arange(64).reshape(16, 4).float()
    for start, end in ((8, 14), (0, 5), (3, 10), (14, 16), (2, 12)):
        pending.add(start, tuple(range(start, end)), (values[start:end],), 1.0, 2.0)
    consumed, position = [], 0
    for limit in (1, 7, 3, 5):
        batch = pending.peek(position, limit)
        assert batch.tokens == tuple(range(position, position + limit))
        consumed.append(batch.tensors[0])
        pending.consume(position, len(batch))
        position += len(batch)
    torch.testing.assert_close(torch.cat(consumed), values, rtol=0, atol=0)
    assert not pending and pending.bytes == 0
    pending.add(0, (0,), (values[:1],), 1.0, 2.0)
    pending.clear()
    assert not pending and pending.bytes == 0


def test_exact_history_boundaries_and_chunk_slices_are_preserved():
    pending = PendingRows()
    values = torch.ones(4, 1)
    origins = ((1, 1), (1, 2), (1, 3), (1, 4))
    pending.add(0, (1, 2), (values[:2],), 0, 0, origins[:2], (), 2)
    # Canonical KV adoption selected another computation for the earlier row.
    selected = ((2, 1), origins[1])
    pending.add(2, (3, 4), (values[2:],), 0, 0, origins[2:], selected, 2)
    with pytest.raises(ValueError, match="Immutable pending features"):
        pending.add(0, (1, 2), (values[:2] + 1,), 0, 0, origins[:2], (), 2)
    with pytest.raises(ValueError, match="Immutable pending history"):
        pending.add(2, (3, 4), (values[2:],), 0, 0, origins[2:], origins[:2], 2)
    assert pending.contiguous_length(0, 4) == 2
    first = pending.peek(0, 4)
    assert first.origins == origins[:2] and first.history_origins == ()
    pending.consume(0, 2)
    assert pending.peek(2, 2).history_origins == selected
    pending.consume(2, 1)
    tail = pending.peek(3, 1)
    assert tail.origins == origins[3:]
    assert tail.history_origins == origins[1:3]


@pytest.mark.parametrize(
    "page_sizes", [(4, 8), (4, None), (None, 4), (4, 4), (None, None)]
)
@pytest.mark.parametrize("arrival_order", [(0, 1), (1, 0)])
def test_page_hints_bound_batches_independently_of_arrival_order(
    page_sizes, arrival_order
):
    pending = PendingRows()
    values = torch.arange(6).reshape(6, 1).float()
    origins = tuple((1, index + 1) for index in range(6))
    for part in arrival_order:
        start, end = part * 3, (part + 1) * 3
        pending.add(
            start,
            tuple(range(start, end)),
            (values[start:end],),
            0,
            0,
            origins[start:end],
            origins[max(0, start - 2) : start],
            2,
            page_sizes[part],
        )
    first_count = 6 if page_sizes[0] == page_sizes[1] else 3
    assert pending.contiguous_length(0, 6) == first_count
    first = pending.peek(0, 6)
    assert first.cache_page_size == page_sizes[0]
    assert first.tokens == tuple(range(first_count))
    torch.testing.assert_close(first.tensors[0], values[:first_count], rtol=0, atol=0)
    pending.consume(0, 2)
    sliced = pending.peek(2, 6)
    assert sliced.cache_page_size == page_sizes[0]
    assert sliced.history_origins == origins[:2]
    assert len(sliced) == first_count - 2
    pending.consume(2, 1)
    second = pending.peek(3, 6)
    assert second.cache_page_size == page_sizes[1]
    assert second.history_origins == origins[1:3]
    assert second.origins == origins[3:]
    pending.consume(3, 3)
    assert not pending and pending.bytes == 0


def test_overlapping_replay_keeps_original_page_hint_when_splitting():
    pending = PendingRows()
    values = torch.arange(6).reshape(6, 1).float()
    origins = tuple((1, index + 1) for index in range(6))
    pending.add(2, (2, 3), (values[2:4],), 0, 0, origins[2:4], origins[:2], 2, 8)
    assert pending.add(0, tuple(range(6)), (values,), 0, 0, origins, (), 2, 4) == 4
    for start, page_size in ((0, 4), (2, 8), (4, 4)):
        batch = pending.peek(start, 6)
        assert batch.cache_page_size == page_size
        assert batch.tokens == (start, start + 1)
        assert batch.origins == origins[start : start + 2]
        assert batch.history_origins == origins[max(0, start - 2) : start]
        torch.testing.assert_close(
            batch.tensors[0], values[start : start + 2], rtol=0, atol=0
        )
        pending.consume(start, 2)
    assert not pending and pending.bytes == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
