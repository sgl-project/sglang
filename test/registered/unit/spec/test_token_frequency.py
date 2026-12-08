import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.speculative.spec_utils import load_token_map
from sglang.srt.speculative.token_frequency import (
    TokenFrequencyRecorder,
    build_token_map,
    counts_path,
    load_counts,
    main,
    map_coverage,
    merge_counts,
    save_counts,
    tokenizer_special_ids,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def test_recorder_counts_only_while_recording_and_drops_out_of_range_ids():
    rec = TokenFrequencyRecorder(vocab_size=8)
    rec.add([1, 1])
    assert rec.counts.sum() == 0
    rec.start()
    rec.add([1, 1, 3, -1, 8, 7])
    rec.add([])
    assert rec.counts.tolist() == [0, 2, 0, 1, 0, 0, 0, 1]
    rec.stop()
    rec.add([2])
    assert rec.counts[2] == 0
    rec.start()
    assert rec.counts.sum() == 0


def test_map_keeps_specials_then_frequency_then_lowest_unused_ids():
    counts = torch.tensor([0, 5, 0, 9, 1, 0, 0, 3, 0, 0], dtype=torch.int64)
    token_map = build_token_map(counts, size=4, special_ids=[9, 42])
    assert token_map.tolist() == [1, 3, 7, 9]
    assert token_map.dtype == torch.int64

    # More slots than seen ids: the rest are the lowest unused ids.
    assert build_token_map(counts, size=7, special_ids=[9]).tolist() == [
        0,
        1,
        2,
        3,
        4,
        7,
        9,
    ]
    # Ties keep the lower id.
    tied = torch.tensor([0, 2, 2, 2], dtype=torch.int64)
    assert build_token_map(tied, size=2).tolist() == [1, 2]


def test_prior_brings_in_tokens_the_recording_never_saw():
    counts = torch.tensor([10, 10, 0, 0, 0, 0], dtype=torch.int64)
    prior = torch.tensor([0, 0, 0, 0, 0, 100], dtype=torch.int64)
    assert build_token_map(counts, size=3).tolist() == [0, 1, 2]
    assert build_token_map(counts, size=3, prior=prior, prior_weight=0.5).tolist() == [
        0,
        1,
        5,
    ]


@pytest.mark.parametrize("size,special", [(0, []), (11, []), (1, [0, 1])])
def test_map_rejects_impossible_sizes(size, special):
    with pytest.raises(ValueError):
        build_token_map(torch.ones(10, dtype=torch.int64), size, special)


def test_dump_writes_a_loadable_map_and_mergeable_counts(tmp_path):
    rec = TokenFrequencyRecorder(vocab_size=16)
    rec.start()
    rec.add([4, 4, 4, 5, 6])
    out = str(tmp_path / "sub" / "hot.pt")
    info = rec.dump(out, size=3, special_ids=[15])

    assert torch.as_tensor(load_token_map(out)).tolist() == [4, 5, 15]
    assert info["map_size"] == 3
    assert info["recorded_tokens"] == 5
    assert info["distinct_tokens"] == 3
    assert info["coverage"] == pytest.approx(4 / 5)
    assert (
        info["counts_path"]
        == counts_path(out)
        == str(tmp_path / "sub" / "hot.counts.pt")
    )

    merged = merge_counts([load_counts(info["counts_path"]), torch.tensor([0, 7])])
    assert merged.numel() == 16
    assert merged[1] == 7 and merged[4] == 3
    assert map_coverage(merged, torch.tensor([1, 4])) == pytest.approx(10 / 12)


def test_cli_merges_count_files(tmp_path):
    a, b = str(tmp_path / "a.counts.pt"), str(tmp_path / "b.counts.pt")
    save_counts(a, torch.tensor([0, 3, 0, 0], dtype=torch.int64))
    save_counts(b, torch.tensor([0, 0, 0, 5], dtype=torch.int64))
    out = str(tmp_path / "map.pt")
    main(["--counts", a, b, "--size", "2", "--output", out])
    assert torch.as_tensor(load_token_map(out)).tolist() == [1, 3]


def test_special_ids_include_added_tokens():
    tok = SimpleNamespace(
        all_special_ids=[2, 0], added_tokens_decoder={7: None, 2: None}
    )
    assert tokenizer_special_ids(tok) == [0, 2, 7]
    assert tokenizer_special_ids(None) == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
