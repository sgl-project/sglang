import sys

import pytest
import torch
from sglang_activation_monitor_sidecar.store import PrefixStore

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


@pytest.mark.parametrize("widths,page_size", [((1,), 16), ((2, 1), 128)])
def test_cached_scores_survive_state_eviction(widths, page_size):
    block_bytes = 512 + 64 * (8 + 4 * sum(widths))
    store = PrefixStore(1024 + 2 * block_bytes, input_score_cache_bytes=2 * block_bytes)
    tokens = list(range(192))
    origins = [(7, 500 + i) for i in tokens]
    scores = torch.arange(len(tokens) * sum(widths)).float().reshape(len(tokens), -1)
    columns = scores.split(widths, dim=1)

    def put(start, end):
        store.put_batch(
            b"root",
            origins[start:end],
            start,
            tokens[start:end],
            tuple({} for _ in widths),
            tuple(c[start:end] for c in columns),
            page_size=page_size,
            archive_input_scores=True,
        )

    def read(start, end):
        return torch.cat(
            store.scores(b"root", origins[start:end], start, tokens[start:end], widths),
            dim=1,
        )

    put(0, 128)
    assert store.restore(b"root", origins[:1], 0, tokens[:1]) is None
    assert torch.equal(read(60, 68), scores[60:68])
    assert torch.equal(read(0, 4), scores[:4])  # Keep the first block hot.
    put(128, 192)
    assert store.score_blocks.bytes == 2 * block_bytes
    assert torch.isnan(read(64, 128)).all()
    assert torch.equal(read(0, 64), scores[:64])
    mixed = [origins[0], (8, 501), origins[2]]
    actual = torch.cat(store.scores(b"root", mixed, 0, tokens[:3], widths), dim=1)
    assert torch.equal(actual[[0, 2]], scores[[0, 2]])
    assert torch.isnan(actual[1]).all()
    assert torch.isnan(
        store.scores(b"other", origins[:1], 0, tokens[:1], widths)[0]
    ).all()
    with pytest.raises(ValueError, match="token mismatch"):
        store.scores(b"root", origins[:1], 0, [-1], widths)


def test_incomplete_and_mixed_computations_stay_unknown_after_eviction():
    store = PrefixStore(4096, input_score_cache_bytes=2048)
    tokens = list(range(128))
    origins = [(7, i) for i in tokens]
    origins[90] = (8, 90)
    for start, end in [(0, 32), (32, 64), (64, 128)]:
        store.put_batch(
            b"root",
            origins[start:end],
            start,
            tokens[start:end],
            ({},),
            (torch.ones(end - start, 1),),
            archive_input_scores=True,
        )
    assert store.score_blocks.bytes == 0
    assert torch.isnan(
        store.scores(b"root", origins[:96], 0, tokens[:96], [1])[0]
    ).all()


def test_archive_must_leave_room_for_history():
    for reserve in (-1, 1024, 1025):
        with pytest.raises(ValueError, match="Input score cache"):
            PrefixStore(1024, input_score_cache_bytes=reserve)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
