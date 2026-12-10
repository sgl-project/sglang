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
    check_record_tokenizer,
    count_outputs,
    iter_request_dump_outputs,
    iter_request_log_outputs,
    load_record,
    make_record,
    map_coverage,
    merge_records,
    output_token_ids,
    request_beam_width,
    token_map_from_record,
    tokenizer_fingerprint,
    tokenizer_special_ids,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _out(ids, completion_tokens=None, finish="stop"):
    meta = {"finish_reason": {"type": finish}}
    if completion_tokens is not None:
        meta["completion_tokens"] = completion_tokens
    return {"output_ids": ids, "meta_info": meta}


def _beam_out(*seqs):
    return {"beam_results": [{"output_ids": s} for s in seqs]}


def _req(**params):
    return SimpleNamespace(sampling_params=params)


def _hf_tokenizer(vocab=("a", "b", "c"), special=(3,)):
    return SimpleNamespace(
        all_special_ids=list(special),
        added_tokens_decoder={},
        get_vocab=lambda: {t: i for i, t in enumerate(vocab)},
    )


def _tiktoken(ranks, special=None, name="enc"):
    encoding = SimpleNamespace(
        name=name, _mergeable_ranks=ranks, _special_tokens=special or {"<|eos|>": 9}
    )
    return SimpleNamespace(tokenizer=encoding, eos_token_id=9, bos_token_id=None)


def test_output_ids_cover_beams_and_reject_partial_outputs():
    assert output_token_ids(_out([4, 5], 2)) == [[4, 5]]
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


def test_beam_width_comes_from_the_request_or_the_server_defaults():
    assert request_beam_width(_req(beam_width=4)) == 4
    assert request_beam_width({"sampling_params": {"beam_width": 2}}) == 2
    assert request_beam_width(_req(temperature=0)) == 1
    assert request_beam_width(_req(temperature=0), {"beam_width": 2}) == 2
    # The request's own value wins over the server default.
    assert request_beam_width(_req(beam_width=1), {"beam_width": 2}) == 1


def test_count_skips_aborted_requests_and_beam_groups_without_results():
    items = [
        (_req(), _out([1, 1, 3], 3), None),
        (_req(), _out([9, 2], 2), None),  # id 9 is outside the vocabulary
        (_req(), _out([5], 4), None),  # partial
        (_req(), {"embedding": [0.1]}, None),  # no output ids
        (_req(), _out([4, 4], 2, finish="abort"), None),  # aborted
        # beam_width from preferred_sampling_params, group aborted: placeholders
        (_req(), _out([0, 0], 2), {"beam_width": 2}),
        (_req(), _beam_out([6], [7]), {"beam_width": 2}),
    ]
    counts, stats = count_outputs(items, vocab_size=8)
    assert counts.tolist() == [0, 2, 1, 1, 0, 0, 1, 1]
    assert (stats.requests, stats.tokens) == (3, 6)
    assert (stats.skipped_aborted, stats.skipped_partial, stats.skipped_no_ids) == (
        2,
        1,
        1,
    )
    # Without per-source defaults, the CLI's --preferred-sampling-params applies.
    counts, stats = count_outputs(
        [(_req(), _out([0, 0], 2), None)], 8, {"beam_width": 2}
    )
    assert counts.sum() == 0 and stats.skipped_aborted == 1


def test_reads_request_dumps_and_json_request_logs(tmp_path):
    dump_dir = tmp_path / "dumps"
    dump_dir.mkdir()
    server_args = {"preferred_sampling_params": json.dumps({"beam_width": 2})}
    for name, out in (("a.pkl", _out([1, 2], 2)), ("b.pkl", _beam_out([3], [4]))):
        with open(dump_dir / name, "wb") as f:
            pickle.dump(
                {"server_args": server_args, "requests": [(None, out, 0.0, 1.0)]}, f
            )
    items = list(iter_request_dump_outputs([str(dump_dir)]))
    assert [output_token_ids(o) for _, o, _ in items] == [[[1, 2]], [[3], [4]]]
    assert all(d == {"beam_width": 2} for _, _, d in items)

    log = tmp_path / "server.log"
    finished = {
        "event": "request.finished",
        "obj": {"rid": "r"},
        "out": _out([7, 7], 2),
    }
    received = {"event": "request.received", "rid": "r", "obj": {}}
    log.write_text(
        "plain text line\n"
        f"[2026-12-09 10:00:00] {json.dumps(received)}\n"
        f"[2026-12-09 10:00:01] {json.dumps(finished)}\n"
    )
    assert list(iter_request_log_outputs([str(log)])) == [
        (finished["obj"], finished["out"], None)
    ]


def test_logs_skip_warmup_and_health_checks(tmp_path):
    from sglang.srt.speculative.token_frequency import CountStats

    def finished(rid, ids):
        return json.dumps(
            {
                "event": "request.finished",
                "obj": {"rid": rid},
                "out": _out(ids, len(ids)),
            }
        )

    log = tmp_path / "server.log"
    log.write_text(
        "[t] server_args={'model_path': 'm'}\n"
        f"[t] {finished('warm', [5, 5])}\n"
        "[t] The server is fired up and ready to roll!\n"
        f"[t] {finished('a', [1])}\n"
        f"[t] {finished('HEALTH_CHECK_x', [6])}\n"
        "[t] server_args={'model_path': 'm'}\n"  # a restart in the same file
        f"[t] {finished('warm2', [5])}\n"
        "[t] The server is fired up and ready to roll!\n"
        f"[t] {finished('b', [2])}\n"
        '[t] {"event": "request.received", "obj": {"text": "server_args= in a prompt"}}\n'
        f"[t] {finished('c', [3])}\n"
        "[t] server_args={'model_path': 'm'}\n"  # a multi-worker launch
        f"[t] {finished('warm3', [6])}\n"
        "INFO:     The server is fired up and ready to roll!\n"
        f"[t] {finished('d', [7])}\n"
    )
    stats = CountStats()
    counts, stats = count_outputs(
        iter_request_log_outputs([str(log)], stats), 8, stats=stats
    )
    assert counts.tolist() == [0, 1, 1, 1, 0, 0, 0, 1]
    assert stats.skipped_warmup == 4 and stats.requests == 4


def test_special_ids_include_added_and_tiktoken_tokens():
    hf = SimpleNamespace(
        all_special_ids=[2, 0], added_tokens_decoder={7: None, 2: None}
    )
    assert tokenizer_special_ids(hf) == [0, 2, 7]
    assert tokenizer_special_ids(None) == []
    tiktoken_like = _tiktoken({b"a": 0}, {"<|eos|>": 9, "<|sep|>": 10})
    tiktoken_like.additional_stop_token_ids = [11]
    assert tokenizer_special_ids(tiktoken_like) == [9, 10, 11]


def test_fingerprint_follows_the_id_assignment_not_names():
    a = tokenizer_fingerprint(_hf_tokenizer(("a", "b")))
    assert a == tokenizer_fingerprint(_hf_tokenizer(("a", "b")))
    assert a != tokenizer_fingerprint(_hf_tokenizer(("b", "a")))
    ranks = {b"x": 0, b"y": 1}
    t = tokenizer_fingerprint(_tiktoken(ranks, name="/mnt/a/tok.json"))
    assert t == tokenizer_fingerprint(_tiktoken(dict(ranks), name="/mnt/b/tok.json"))
    assert t != tokenizer_fingerprint(_tiktoken({b"x": 1, b"y": 0}))
    assert t != tokenizer_fingerprint(_tiktoken(ranks, {"<|eos|>": 10}))


def test_record_must_match_the_target_tokenizer():
    tok = _hf_tokenizer(("a", "b"))
    record = make_record(torch.tensor([1, 2]), [], tokenizer_fingerprint(tok))
    check_record_tokenizer(record, tok)
    with pytest.raises(ValueError, match="wrong rows"):
        check_record_tokenizer(record, _hf_tokenizer(("b", "a")))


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


def test_speculative_token_map_loads_records_and_plain_lists(tmp_path):
    tok = _hf_tokenizer(("a", "b", "c", "d", "e"))
    record_path = str(tmp_path / "record.pt")
    torch.save(
        make_record(torch.tensor([0, 9, 0, 4, 1]), [0], tokenizer_fingerprint(tok)),
        record_path,
    )
    plain_path = str(tmp_path / "plain.pt")
    torch.save([3, 1], plain_path)
    spec = SimpleNamespace(speculative_token_map_size=3, speculative_eagle_topk=2)
    with (
        mock.patch.object(spec_utils, "get_spec", return_value=spec),
        mock.patch.object(spec_utils, "load_server_tokenizer", return_value=tok),
    ):
        assert spec_utils.load_token_map(record_path, 5).tolist() == [0, 1, 3]
        assert spec_utils.load_token_map(plain_path, 5).tolist() == [3, 1]
        # A record selecting the whole vocabulary means no token map at all.
        spec.speculative_token_map_size = 65536
        assert spec_utils.load_token_map(record_path, 5) is None
        spec.speculative_token_map_size = 3
        with pytest.raises(ValueError, match="outside"):
            spec_utils.load_token_map(plain_path, 2)
        spec.speculative_eagle_topk = 4
        with pytest.raises(ValueError, match="top-k"):
            spec_utils.load_token_map(plain_path, 5)
    other = _hf_tokenizer(("e", "d", "c", "b", "a"))
    with (
        mock.patch.object(spec_utils, "get_spec", return_value=spec),
        mock.patch.object(spec_utils, "load_server_tokenizer", return_value=other),
    ):
        with pytest.raises(ValueError, match="wrong rows"):
            spec_utils.load_token_map(record_path, 5)


def test_records_merge_and_blend_only_within_one_tokenizer():
    a = make_record(torch.tensor([0, 3, 0, 0, 0, 0]), [0], "tok")
    b = make_record(torch.tensor([0, 0, 0, 5, 0, 0]), [2], "tok")
    merged = merge_records([a, b])
    assert merged["counts"].tolist() == [0, 3, 0, 5, 0, 0]
    assert merged["special_ids"].tolist() == [0, 2]
    prior = make_record(torch.tensor([0, 0, 0, 0, 0, 100]), [], "tok")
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
        json.dumps({"event": "request.finished", "obj": {}, "out": _out([4], 1)})
        + "\n"
        + json.dumps({"event": "request.finished", "obj": {}, "out": _out([0, 0], 2)})
        + "\n"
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
                "--preferred-sampling-params",
                '{"beam_width": 2}',
                "--output",
                out,
            ]
        )
    record = load_record(out)
    # The dump carries no server defaults, so the CLI's beam_width=2 marks every
    # request as a beam group without results; only the old record remains.
    assert record["counts"].tolist() == [0, 0, 0, 7, 0, 0]
    out2 = str(tmp_path / "record2.pt")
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
                out2,
            ]
        )
    record = load_record(out2)
    assert record["counts"].tolist() == [2, 1, 2, 7, 1, 0]
    assert record["special_ids"].tolist() == [5]
    assert token_map_from_record(record, 3).tolist() == [0, 3, 5]


def test_profiling_run_record_counts_only_its_own_dumps(tmp_path):
    import os

    from sglang.srt.speculative.token_frequency import (
        record_dump_folder,
        record_run_dump_folder,
        write_record_from_dumps,
    )

    tok = _hf_tokenizer(vocab=("a", "b", "c", "d", "e", "f"), special=(5,))
    path = str(tmp_path / "run1" / "record.pt")
    run = record_run_dump_folder(path)
    assert os.path.dirname(run) == record_dump_folder(path) == path + ".dumps"
    old_run = os.path.join(record_dump_folder(path), "earlier-run")
    for folder, ids in ((run, [1, 2, 2]), (old_run, [4, 4, 4])):
        os.makedirs(folder)
        with open(os.path.join(folder, "batch.pkl"), "wb") as f:
            pickle.dump({"requests": [(_req(beam_width=1), _out(ids, 3), 0, 1)]}, f)
    pending = [
        (_req(), _out([0, 0], 2)),  # beam_width=2 by server default: placeholders
        (_req(beam_width=1), _out([3], 1)),
    ]
    assert (
        write_record_from_dumps(path, run, pending, 6, tok, {"beam_width": 2}) == path
    )
    record = load_record(path)
    # The earlier run's dump (three 4s) is not counted.
    assert record["counts"].tolist() == [0, 1, 2, 1, 0, 0]
    assert record["special_ids"].tolist() == [5]
    assert record["tokenizer"] == tokenizer_fingerprint(tok)
    other = str(tmp_path / "other.pt")
    assert write_record_from_dumps(other, run, [], 6, _hf_tokenizer(special=())) is None
    assert not os.path.exists(other)


def test_counting_folds_ids_in_bounded_chunks(monkeypatch):
    monkeypatch.setattr(token_frequency, "_COUNT_CHUNK", 3)
    items = [(_req(), _out([1, 1], 2), None)] * 5
    counts, stats = count_outputs(items, vocab_size=4)
    assert counts.tolist() == [0, 10, 0, 0] and stats.tokens == 10


def test_effective_token_map_drops_a_whole_vocabulary_record(tmp_path, monkeypatch):
    from sglang.srt.speculative.token_frequency import effective_token_map

    rec = str(tmp_path / "rec.pt")
    torch.save(make_record(torch.tensor([1, 2, 3, 4]), []), rec)
    plain = str(tmp_path / "plain.pt")
    torch.save([1, 2], plain)
    assert effective_token_map(rec, 65536) is None
    assert effective_token_map(rec, 2) == rec
    assert effective_token_map(plain, 65536) == plain
    assert effective_token_map(None, 65536) is None
    # A record on a model hub is resolved (downloaded) the way load_token_map does.
    monkeypatch.setattr(token_frequency, "resolve_token_map_path", lambda p: rec)
    assert effective_token_map("org/repo/record.pt", 65536) is None

    def offline(p):
        raise OSError("no network")

    monkeypatch.setattr(token_frequency, "resolve_token_map_path", offline)
    assert effective_token_map("org/repo/map.pt", 65536) == "org/repo/map.pt"


def test_a_failed_dump_write_stops_the_record():
    import concurrent.futures

    from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin

    def boom():
        raise OSError("No space left on device")

    pool = concurrent.futures.ThreadPoolExecutor(1)
    failed = pool.submit(boom)
    concurrent.futures.wait([failed])
    written = []
    for tm in (
        # Callback already ran: the future is gone, its error kept.
        SimpleNamespace(
            dump_write_futures=set(), dump_write_errors=[failed.exception()]
        ),
        # wait() returned before the callback: the error is read off the future.
        SimpleNamespace(dump_write_futures={failed}, dump_write_errors=[]),
    ):
        tm.dump_requests_folder = "/run"
        tm._write_token_map_record = lambda: written.append(True)
        with pytest.raises(RuntimeError, match="no record was written") as e:
            TokenizerControlMixin.finish_token_map_record(tm)
        assert isinstance(e.value.__cause__, OSError)
    assert written == []
    pool.shutdown()


def test_finishing_the_record_waits_for_dump_writes_without_an_event_loop():
    import concurrent.futures
    import threading

    from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin

    release, order = threading.Event(), []
    pool = concurrent.futures.ThreadPoolExecutor(1)
    write = pool.submit(lambda: (release.wait(5), order.append("dump written")))
    tm = SimpleNamespace(
        dump_requests_folder="/run",
        dump_write_futures={write},
        _write_token_map_record=lambda: order.append("record written"),
    )
    threading.Timer(0.2, release.set).start()
    TokenizerControlMixin.finish_token_map_record(tm)
    TokenizerControlMixin.finish_token_map_record(tm)  # written once
    assert order == ["dump written", "record written"]
    pool.shutdown()


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"tokenizer_worker_num": 2}, "single tokenizer worker"),
        ({"skip_tokenizer_init": True}, "skip-tokenizer-init"),
    ],
)
def test_record_flag_is_rejected_before_launch(overrides, match):
    from sglang.srt.arg_groups.serving_hook import handle_other_validations
    from sglang.srt.server_args import ServerArgs

    with pytest.raises(ValueError, match=match):
        handle_other_validations(
            ServerArgs(
                model_path="dummy", speculative_token_map_record=True, **overrides
            )
        )
    handle_other_validations(
        ServerArgs(model_path="dummy", speculative_token_map_record=True)
    )


def test_load_record_rejects_other_files(tmp_path):
    path = str(tmp_path / "plain.pt")
    torch.save([1, 2], path)
    with pytest.raises(ValueError):
        load_record(path)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
