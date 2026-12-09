import json
import pickle
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.srt.speculative import spec_utils, token_frequency
from sglang.srt.speculative.token_frequency import (
    blend_prior,
    build_token_map,
    count_outputs,
    iter_request_dump_outputs,
    iter_request_log_outputs,
    load_record,
    make_record,
    map_coverage,
    merge_records,
    output_token_ids,
    token_map_from_record,
    tokenizer_fingerprint,
    tokenizer_special_ids,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _out(ids, completion_tokens=None):
    meta = {} if completion_tokens is None else {"completion_tokens": completion_tokens}
    return {"output_ids": ids, "meta_info": meta}


def _beam_out(*seqs):
    return {"beam_results": [{"output_ids": s} for s in seqs]}


def _hf_tokenizer(vocab=("a", "b", "c"), special=(3,)):
    return SimpleNamespace(
        all_special_ids=list(special),
        added_tokens_decoder={},
        get_vocab=lambda: {t: i for i, t in enumerate(vocab)},
    )


def test_output_ids_cover_beams_and_reject_partial_outputs():
    assert output_token_ids(_out([4, 5], 2)) == [[4, 5]]
    # Beam search: every returned sequence, from the dump's or the log's layout.
    assert output_token_ids(_beam_out([6, 6], [7])) == [[6, 6], [7]]
    logged = {
        "output_ids": [6, 6],
        "meta_info": {"beam_results": [{"output_ids": [6, 6]}, {"output_ids": [7]}]},
    }
    assert output_token_ids(logged) == [[6, 6], [7]]
    # Incremental streaming keeps only the last chunk; logs below level 3 elide.
    assert output_token_ids(_out([5], 3)) is None
    assert output_token_ids(_out([1, "...", 2])) is None
    assert output_token_ids({"text": "x"}) is None


def test_count_outputs_reports_what_it_skipped():
    outs = [_out([1, 1, 3], 3), _out([9, 2], 2), _out([5], 4), {"embedding": [0.1]}]
    counts, stats = count_outputs(outs, vocab_size=8)
    assert counts.tolist() == [0, 2, 1, 1, 0, 0, 0, 0]  # id 9 is outside the vocabulary
    assert (stats.requests, stats.tokens) == (2, 4)
    assert (stats.skipped_partial, stats.skipped_no_ids) == (1, 1)


def test_reads_request_dumps_and_json_request_logs(tmp_path):
    dump_dir = tmp_path / "dumps"
    dump_dir.mkdir()
    for name, out in (("a.pkl", _out([1, 2], 2)), ("b.pkl", _beam_out([3], [4]))):
        with open(dump_dir / name, "wb") as f:
            pickle.dump({"requests": [(None, out, 0.0, 1.0)]}, f)
    assert [
        output_token_ids(o) for o in iter_request_dump_outputs([str(dump_dir)])
    ] == [[[1, 2]], [[3], [4]]]

    log = tmp_path / "server.log"
    finished = {"event": "request.finished", "rid": "r", "out": _out([7, 7], 2)}
    received = {"event": "request.received", "rid": "r", "obj": {}}
    log.write_text(
        "plain text line\n"
        f"[2026-12-09 10:00:00] {json.dumps(received)}\n"
        f"[2026-12-09 10:00:01] {json.dumps(finished)}\n"
    )
    assert list(iter_request_log_outputs([str(log)])) == [finished["out"]]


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
    assert build_token_map(counts, 7, [9]).tolist() == [0, 1, 2, 3, 4, 7, 9]
    tied = torch.tensor([0, 2, 2, 2], dtype=torch.int64)
    assert build_token_map(tied, size=2).tolist() == [1, 2]
    assert map_coverage(counts, token_map) == pytest.approx(17 / 18)


@pytest.mark.parametrize("size,special", [(0, []), (11, []), (1, [0, 1])])
def test_map_rejects_impossible_sizes(size, special):
    with pytest.raises(ValueError):
        build_token_map(torch.ones(10, dtype=torch.int64), size, special)


def test_record_map_clamps_to_the_vocabulary_and_checks_the_target():
    record = make_record(torch.tensor([0, 9, 0, 4]), [0], "tok")
    assert token_map_from_record(record, 65536).tolist() == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="another tokenizer"):
        token_map_from_record(record, 2, vocab_size=32000)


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


def test_records_merge_and_blend_only_within_one_tokenizer():
    a = make_record(torch.tensor([0, 3, 0, 0, 0, 0]), [0], "tok")
    b = make_record(torch.tensor([0, 0, 0, 5, 0, 0]), [2], "tok")
    merged = merge_records([a, b])
    assert merged["counts"].tolist() == [0, 3, 0, 5, 0, 0]
    assert merged["special_ids"].tolist() == [0, 2]
    prior = make_record(torch.tensor([0, 0, 0, 0, 0, 100]), [], "tok")
    # The prior's only token now outranks both recorded ones.
    assert token_map_from_record(blend_prior(merged, prior, 1.0), 3).tolist() == [
        0,
        2,
        5,
    ]
    other = make_record(torch.tensor([1, 2, 3, 4, 5, 6]), [], "other")
    with pytest.raises(ValueError, match="different tokenizers"):
        merge_records([a, other])
    with pytest.raises(ValueError, match="different tokenizers"):
        blend_prior(a, other, 1.0)
    with pytest.raises(ValueError, match="different tokenizers"):
        merge_records([a, make_record(torch.tensor([1, 2]), [], "tok")])


def test_cli_writes_a_record_from_dumps_logs_and_records(tmp_path):
    dump = tmp_path / "d.pkl"
    with open(dump, "wb") as f:
        pickle.dump({"requests": [(None, _out([1, 2, 2], 3), 0.0, 1.0)]}, f)
    log = tmp_path / "l.log"
    log.write_text(
        json.dumps({"event": "request.finished", "out": _out([4], 1)}) + "\n"
    )
    old = tmp_path / "old.pt"
    tok = _hf_tokenizer(special=(5,))
    torch.save(
        make_record(torch.tensor([0, 0, 0, 7, 0, 0]), [], tokenizer_fingerprint(tok)),
        old,
    )
    out = str(tmp_path / "record.pt")
    with mock.patch(
        "sglang.srt.hf_transformers.tokenizer.get_tokenizer", return_value=tok
    ):
        token_frequency.main(
            [
                "--model-path",
                "m",
                "--vocab-size",
                "6",
                "--request-dumps",
                str(dump),
                "--request-logs",
                str(log),
                "--records",
                str(old),
                "--output",
                out,
            ]
        )
    record = load_record(out)
    assert record["counts"].tolist() == [0, 1, 2, 7, 1, 0]
    assert record["special_ids"].tolist() == [5]
    assert token_map_from_record(record, 3).tolist() == [2, 3, 5]


def test_load_record_rejects_other_files(tmp_path):
    path = str(tmp_path / "plain.pt")
    torch.save([1, 2], path)
    with pytest.raises(ValueError):
        load_record(path)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
