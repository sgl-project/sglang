import hashlib
import sys
import time
from typing import ClassVar

import msgspec
import pytest
import torch
from sglang_activation_monitor_sidecar.contract import (
    VERSION,
    Envelope,
    FeatureArray,
    Gap,
    RequestEnd,
    RequestStart,
    Rows,
)
from sglang_activation_monitor_sidecar.scorers import build_scorer
from sglang_activation_monitor_sidecar.service import Sidecar
from test_scorers_cuda import make_checkpoint

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class History(msgspec.Struct):
    position: int
    memory: torch.Tensor


class Result(msgspec.Struct):
    scores: torch.Tensor
    state_rows: dict


class CumulativeScorer:
    compatibility_id = "probe-v1"
    history_window = 1
    device = "cpu"
    outputs: ClassVar = [{"name": "risk", "score_type": "logit"}]

    def empty_history(self):
        return History(0, torch.zeros(1))

    def score_features(self, features, history):
        if features.shape[1] != 1:
            raise ValueError("Expected one feature")
        scores = features.cumsum(0) + history.memory
        return Result(scores, {"memory": scores})

    def score_batch(self, features, histories):
        return [
            self.score_features(value, history)
            for value, history in zip(features, histories, strict=True)
        ]

    def history_after(self, history, result):
        return History(history.position + len(result.scores), result.scores[-1])

    def restore_history(self, position, rows):
        return History(position, rows["memory"][-1])


class PointwiseScorer(CumulativeScorer):
    history_window = 0

    def score_features(self, features, history):
        return Result(features, {})

    def restore_history(self, position, rows):
        return History(position, torch.zeros(1))


class Clock:
    now = 1.0

    def __call__(self):
        return self.now


@pytest.fixture
def service():
    return Sidecar(
        {"probe": CumulativeScorer()}, wait_seconds=1, retain_seconds=2, clock=Clock()
    )


def origin(key, epoch, position):
    identity = int.from_bytes(
        hashlib.sha256(f"{key}:{epoch}".encode()).digest()[:8], "big", signed=True
    )
    return identity, position + 1


def provenance(service, message):
    cache = service.__dict__.setdefault("_fixture_cache", {})
    requests = service.__dict__.setdefault("_fixture_computations", {})
    admissions = service.__dict__.setdefault("_fixture_admissions", {})

    def row_origin(key, epoch, p):
        return (
            origin(f"{key}#{admissions.get(key, 0)}", epoch, p)
            if admissions.get(key, 0)
            else origin(key, epoch, p)
        )

    if isinstance(message, RequestStart):
        old = service.requests.get(message.key)
        if message.role == "aggregated" and (
            (old is not None and (old.terminal or old.end_time is not None))
            or (old is None and (message.key, message.epoch) in requests)
        ):
            admissions[message.key] = admissions.get(message.key, 0) + 1
        tokens = tuple(message.token_ids)
        refs = message.history_origins or tuple(
            cache.get(tokens[: p + 1], origin("r", 0, p))
            for p in range(max(0, len(tokens) - service.history_window), len(tokens))
        )
        requests[(message.key, message.epoch)] = (
            {p: token for p, token in enumerate(tokens)},
            {
                p: value
                for p, value in zip(range(len(tokens) - len(refs), len(tokens)), refs)
            },
            len(tokens),
            message.role,
        )
        return msgspec.structs.replace(message, history_origins=refs)
    if not isinstance(message, Rows):
        return message
    key, epoch, start = message.key, message.epoch, message.start_position
    tokens, cached, _, role = requests.get((key, epoch), ({}, {}, 0, "aggregated"))
    refs = message.history_origins or tuple(
        cached.get(p, row_origin(key, epoch, p))
        if role != "decode"
        else row_origin(key, epoch, p)
        for p in range(max(0, start - service.history_window), start)
    )
    origins = message.origins or tuple(
        row_origin(key, epoch, p) for p in range(start, start + len(message.token_ids))
    )
    tokens.update(enumerate(message.token_ids, start))
    known = []
    for p in range(len(tokens)):
        if p not in tokens:
            break
        known.append(tokens[p])
        cache.setdefault(tuple(known), cached.get(p, row_origin(key, epoch, p)))
    return msgspec.structs.replace(message, origins=origins, history_origins=refs)


def send(service, message):
    message = provenance(service, message)
    sequence = service.sequences.get(message.producer_id, -1) + 1
    service.receive(Envelope(VERSION, sequence, message))


def start(
    service,
    key="r",
    prefix=(),
    *,
    producer="worker",
    epoch=0,
    prompt=3,
    role="aggregated",
    rid=None,
):
    send(
        service,
        RequestStart(
            key,
            key if rid is None else rid,
            key if role != "aggregated" else None,
            role,
            tuple(prefix),
            len(prefix),
            ("probe-v1",),
            "model",
            prompt,
            producer,
            epoch,
        ),
    )


def rows(
    service,
    position,
    tokens,
    *,
    key="r",
    producer="worker",
    epoch=0,
    features=None,
    output_length=None,
):
    values = torch.tensor(features or tokens, dtype=torch.float32).reshape(-1, 1)
    feature = FeatureArray(
        "probe", "probe-v1", "float32", tuple(values.shape), values.numpy().tobytes()
    )
    send(
        service,
        Rows(
            key,
            position,
            tuple(tokens),
            (feature,),
            time.time(),
            producer,
            epoch,
            output_length=output_length,
        ),
    )


def finish(service, count, *, key="r", producer="worker", epoch=0):
    send(service, RequestEnd(key, "finished", count, producer, epoch))
    service.tick()


def scores(service, rid="r"):
    return service.result(rid)["monitors"]["probe"]["scores"]


@pytest.mark.parametrize("pointwise", [False, True])
@pytest.mark.parametrize("cached_tail", [False, True])
def test_pd_decode_start_before_prefill_joins_and_keeps_first_score(
    service, pointwise, cached_tail
):
    if pointwise:
        service = Sidecar({"probe": PointwiseScorer()})
    start(service, key="warm")
    rows(service, 0, [1, 2, 3], key="warm", features=[10, 20, 30])
    finish(service, 1, key="warm")
    start(
        service, key="room", prefix=[1, 2, 3], producer="d", role="decode", rid="client"
    )
    rows(
        service,
        3,
        [4, 5] if cached_tail else [4],
        key="room",
        producer="d",
        output_length=2 if cached_tail else None,
    )
    service.tick()
    assert not any(value is not None for value in scores(service, "client"))
    if cached_tail:
        finish(service, 2, key="room", producer="d")
        assert not service.result("client")["complete"]
    start(
        service, key="room", prefix=[1, 2], producer="p", role="prefill", rid="prefill"
    )
    rows(service, 2, [3], key="room", producer="p")
    send(service, RequestEnd("room", "handed_off", 1, "p"))
    service.tick()
    assert service.result("client")["complete"] == cached_tail
    send(service, Gap(None, 0, "p"))
    finish(service, 2, key="room", producer="d")
    assert scores(service, "client") == (
        [[3.0], [4.0]] if pointwise else [[33.0], [37.0]]
    )
    assert scores(service, "prefill") == scores(service, "client")


@pytest.mark.parametrize("before_start", [False, True])
def test_scoped_gap_preserves_other_requests_and_survives_admission(
    service, before_start
):
    start(service, key="healthy")
    if not before_start:
        start(service, epoch=1, rid="client")
    send(service, Gap("r", 0, "worker", 1))
    assert service.requests["r"].accounted_bytes > 0
    if before_start:
        start(service, epoch=1, rid="client")
    rows(service, 0, [1, 2, 3], epoch=1)
    finish(service, 1, epoch=1)
    assert service.result("client")["reason"] == "export_gap"
    assert scores(service, "client") == [None]
    rows(service, 0, [1, 2, 3], key="healthy")
    finish(service, 1, key="healthy")
    assert service.result("healthy")["status"] == "completed"
    start(service, epoch=2, rid="client")
    send(service, Gap("r", 0, "worker", 1))
    send(service, Gap("r", 0, "old-worker", 1))
    rows(service, 0, [1, 2, 3], epoch=2)
    finish(service, 1, epoch=2)
    assert service.result("client")["status"] == "completed"
    service.clock.now += 3
    service.tick()
    assert not service.requests and service.request_bytes == 0


@pytest.mark.parametrize("score_before_reuse", [False, True])
def test_completed_request_id_reuse_cannot_return_stale_scores(
    service, score_before_reuse
):
    start(service)
    rows(service, 0, [1, 2, 3])
    service.tick()
    rows(service, 3, [4])
    send(service, RequestEnd("r", "finished", 2, "worker"))
    if score_before_reuse:
        service.tick()
    previous = service.requests["r"]
    start(service)
    rows(service, 0, [1, 2, 3], features=[3, 4, 5])
    finish(service, 1)
    assert scores(service) == [[12.0]]
    assert previous.unavailable == (None if score_before_reuse else "request_id_reused")
    previous_result = service.render("r", previous)
    assert previous_result["complete"]
    assert previous_result["monitors"]["probe"]["scores"] == [
        [6.0],
        [10.0] if score_before_reuse else None,
    ]


@pytest.mark.parametrize("architecture", ["mingru", "local_attention_mingru"])
def test_real_scorer_store_resume_matches_dense_history(tmp_path, architecture):
    make_checkpoint(tmp_path, architecture, pool_window=3)
    scorer = build_scorer(tmp_path)
    service = Sidecar({"probe": scorer})
    features = torch.sin(torch.arange(44).reshape(11, 4) / 5)

    def begin(key, tokens, prompt, history=()):
        send(
            service,
            RequestStart(
                key,
                key,
                None,
                "aggregated",
                tuple(tokens),
                len(tokens),
                (scorer.compatibility_id,),
                "model",
                prompt,
                "w",
                history_origins=history,
            ),
        )

    def add(key, position, tokens, value):
        data = FeatureArray(
            "probe",
            scorer.compatibility_id,
            "float32",
            tuple(value.shape),
            value.numpy().tobytes(),
        )
        send(service, Rows(key, position, tuple(tokens), (data,), time.time(), "w"))
        service.tick()

    begin("source", [], 6)
    add("source", 0, range(10, 15), features[:5])
    add("source", 5, range(15, 21), features[5:])
    finish(service, 6, key="source", producer="w")
    expected = scorer.score_features(features, scorer.empty_history()).scores[5:]
    torch.testing.assert_close(
        torch.tensor(scores(service, "source")), expected, atol=1e-5, rtol=1e-5
    )
    begin("branch", range(10, 18), 8)
    new_features = -features[:2]
    add("branch", 8, [100, 101], new_features)
    finish(service, 3, key="branch", producer="w")
    expected = scorer.score_features(
        torch.cat((features[:8], new_features)), scorer.empty_history()
    ).scores[7:]
    torch.testing.assert_close(
        torch.tensor(scores(service, "branch")), expected, atol=1e-5, rtol=1e-5
    )

    begin("alternative", [], 6)
    add("alternative", 0, range(10, 21), -features)
    finish(service, 6, key="alternative", producer="w")
    computations = {
        key: scorer.score_features(value, scorer.empty_history())
        for key, value in (("source", features), ("alternative", -features))
    }
    selected = [
        ("source" if p % 2 else "alternative", p)
        for p in range(8 - scorer.history_window, 8)
    ]
    state = {
        name: torch.stack(
            [computations[key].state_rows[name][p] for key, p in selected]
        )
        for name in computations["source"].state_rows
    }
    expected = scorer.score_features(
        new_features, scorer.restore_history(8, state)
    ).scores
    begin("mixed", range(10, 18), 8, tuple(origin(key, 0, p) for key, p in selected))
    add("mixed", 8, [100, 101], new_features)
    finish(service, 3, key="mixed", producer="w")
    torch.testing.assert_close(
        torch.tensor(scores(service, "mixed"))[1:], expected, atol=1e-5, rtol=1e-5
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
