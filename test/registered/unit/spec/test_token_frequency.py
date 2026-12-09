import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.srt.speculative import spec_utils
from sglang.srt.speculative.token_frequency import (
    TokenFrequencyRecorder,
    build_token_map,
    create_recorder,
    is_token_frequency_record,
    load_record,
    main,
    make_record,
    map_coverage,
    maybe_create_recorder,
    merge_records,
    token_map_from_record,
    tokenizer_fingerprint,
    tokenizer_special_ids,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _hf_tokenizer(vocab=("a", "b", "c"), special=(3,)):
    return SimpleNamespace(
        all_special_ids=list(special),
        added_tokens_decoder={},
        get_vocab=lambda: {t: i for i, t in enumerate(vocab)},
    )


def test_recorder_counts_only_while_recording_and_drops_out_of_range_ids():
    rec = TokenFrequencyRecorder(vocab_size=8, special_ids=[7, 9, 2])
    assert rec.special_ids == [2, 7]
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


def test_beam_groups_count_their_returned_sequences_not_placeholders():
    rec = TokenFrequencyRecorder(vocab_size=8)
    rec.start()
    beam_req = SimpleNamespace(sampling_params={"beam_width": 2})
    plain_req = SimpleNamespace(sampling_params={"temperature": 0})
    rec.add_output(beam_req, [0, 0], None)  # running group: length placeholders
    rec.add_output(plain_req, [4, 5], None)
    finished = SimpleNamespace(
        sequences=[SimpleNamespace(tokens=[6, 6]), SimpleNamespace(tokens=[7])]
    )
    rec.add_output(beam_req, [0], finished)
    assert rec.counts.tolist() == [0, 0, 0, 0, 1, 1, 2, 1]


def test_launch_flag_creates_a_started_recorder():
    tok = _hf_tokenizer()
    assert maybe_create_recorder(False, 8, tok, 1) is None
    rec = maybe_create_recorder(True, 8, tok, 1)
    assert rec.recording and rec.special_ids == [3]
    assert rec.tokenizer_id == tokenizer_fingerprint(tok)


@pytest.mark.parametrize(
    "tokenizer,workers,match",
    [
        (_hf_tokenizer(), 2, "single tokenizer worker"),
        (None, 1, "skip-tokenizer-init"),
        (_hf_tokenizer(special=()), 1, "special tokens"),
    ],
)
def test_recorder_refuses_partial_or_unsafe_records(tokenizer, workers, match):
    with pytest.raises(ValueError, match=match):
        create_recorder(8, tokenizer, workers)


def test_special_ids_include_added_and_tiktoken_tokens():
    hf = SimpleNamespace(
        all_special_ids=[2, 0], added_tokens_decoder={7: None, 2: None}
    )
    assert tokenizer_special_ids(hf) == [0, 2, 7]
    assert tokenizer_special_ids(None) == []
    tiktoken_like = SimpleNamespace(
        tokenizer=SimpleNamespace(_special_tokens={"<|eos|>": 9, "<|sep|>": 10}),
        eos_token_id=9,
        bos_token_id=None,
        additional_stop_token_ids=[11],
    )
    assert tokenizer_special_ids(tiktoken_like) == [9, 10, 11]


def test_fingerprint_tells_tokenizers_apart():
    a = tokenizer_fingerprint(_hf_tokenizer(("a", "b")))
    assert a == tokenizer_fingerprint(_hf_tokenizer(("a", "b")))
    assert a != tokenizer_fingerprint(_hf_tokenizer(("b", "a")))


def test_map_keeps_specials_then_frequency_then_lowest_unused_ids():
    counts = torch.tensor([0, 5, 0, 9, 1, 0, 0, 3, 0, 0], dtype=torch.int64)
    token_map = build_token_map(counts, size=4, special_ids=[9, 42])
    assert token_map.tolist() == [1, 3, 7, 9]
    assert token_map.dtype == torch.int64
    # More slots than seen ids: the rest are the lowest unused ids.
    assert build_token_map(counts, 7, [9]).tolist() == [0, 1, 2, 3, 4, 7, 9]
    # Ties keep the lower id.
    tied = torch.tensor([0, 2, 2, 2], dtype=torch.int64)
    assert build_token_map(tied, size=2).tolist() == [1, 2]


@pytest.mark.parametrize("size,special", [(0, []), (11, []), (1, [0, 1])])
def test_map_rejects_impossible_sizes(size, special):
    with pytest.raises(ValueError):
        build_token_map(torch.ones(10, dtype=torch.int64), size, special)


def test_record_map_clamps_to_the_vocabulary_and_checks_the_target():
    record = make_record(torch.tensor([0, 9, 0, 4]), [0], "tok")
    assert token_map_from_record(record, 65536).tolist() == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="another tokenizer"):
        token_map_from_record(record, 2, vocab_size=32000)


def test_dump_writes_a_record_into_the_recorder_dir(tmp_path):
    rec = TokenFrequencyRecorder(vocab_size=16, special_ids=[15], tokenizer_id="tok")
    rec.start()
    rec.add([4, 4, 4, 5, 6])
    save_dir = str(tmp_path / "rec")
    with mock.patch.dict(os.environ, {"SGLANG_TOKEN_FREQUENCY_RECORDER_DIR": save_dir}):
        info = rec.dump()
    assert os.path.dirname(info["path"]) == save_dir
    assert info["recorded_tokens"] == 5 and info["distinct_tokens"] == 3
    record = load_record(info["path"])
    assert is_token_frequency_record(record)
    assert record["tokenizer"] == "tok"
    assert record["counts"].tolist()[4:7] == [3, 1, 1]
    assert record["special_ids"].tolist() == [15]
    token_map = token_map_from_record(record, 3)
    assert token_map.tolist() == [4, 5, 15]
    assert map_coverage(record["counts"], token_map) == pytest.approx(4 / 5)


def test_speculative_token_map_accepts_a_record_and_validates_both_ends(tmp_path):
    record_path = str(tmp_path / "record.pt")
    torch.save(make_record(torch.tensor([0, 9, 0, 4, 1]), [0]), record_path)
    plain_path = str(tmp_path / "plain.pt")
    torch.save([3, 1], plain_path)
    spec = SimpleNamespace(speculative_token_map_size=3, speculative_eagle_topk=2)
    with mock.patch.object(spec_utils, "get_spec", return_value=spec):
        assert spec_utils.load_token_map(record_path, 5).tolist() == [0, 1, 3]
        assert spec_utils.load_token_map(plain_path, 5).tolist() == [3, 1]
        with pytest.raises(ValueError, match="outside"):
            spec_utils.load_token_map(plain_path, 2)
        spec.speculative_eagle_topk = 4
        with pytest.raises(ValueError, match="top-k"):
            spec_utils.load_token_map(plain_path, 5)


def test_cli_merges_records_and_blends_a_prior(tmp_path):
    a, b, prior = (str(tmp_path / n) for n in ("a.pt", "b.pt", "prior.pt"))
    torch.save(make_record(torch.tensor([0, 3, 0, 0, 0, 0]), [0], "tok"), a)
    torch.save(make_record(torch.tensor([0, 0, 0, 5, 0, 0]), [2], "tok"), b)
    torch.save(make_record(torch.tensor([0, 0, 0, 0, 0, 100]), [], "tok"), prior)

    merged = str(tmp_path / "merged.pt")
    main(["--records", a, b, "--output", merged])
    record = load_record(merged)
    assert record["counts"].tolist() == [0, 3, 0, 5, 0, 0]
    assert record["special_ids"].tolist() == [0, 2]
    assert record["tokenizer"] == "tok"

    blended = str(tmp_path / "blended.pt")
    main(
        [
            "--records",
            a,
            b,
            "--output",
            blended,
            "--prior",
            prior,
            "--prior-weight",
            "1",
        ]
    )
    # The prior's only token now outranks both recorded ones.
    assert token_map_from_record(load_record(blended), 3).tolist() == [0, 2, 5]


def test_records_from_different_tokenizers_do_not_merge(tmp_path):
    same_size_other_tok = make_record(torch.tensor([1, 2, 3]), [], "other")
    with pytest.raises(ValueError, match="different tokenizers"):
        merge_records(
            [make_record(torch.tensor([1, 2, 3]), [], "tok"), same_size_other_tok]
        )
    with pytest.raises(ValueError, match="different tokenizers"):
        merge_records(
            [
                make_record(torch.tensor([1, 2]), [], "tok"),
                make_record(torch.tensor([1, 2, 3]), [], "tok"),
            ]
        )
    a, prior = str(tmp_path / "a.pt"), str(tmp_path / "prior.pt")
    torch.save(make_record(torch.tensor([1, 2, 3]), [], "tok"), a)
    torch.save(same_size_other_tok, prior)
    with pytest.raises(ValueError, match="different tokenizers"):
        main(["--records", a, "--output", str(tmp_path / "o.pt"), "--prior", prior])


def test_load_record_rejects_other_files(tmp_path):
    path = str(tmp_path / "plain.pt")
    torch.save([1, 2], path)
    with pytest.raises(ValueError):
        load_record(path)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
