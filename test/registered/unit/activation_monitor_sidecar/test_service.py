import gc
import hashlib
import struct
import time
from collections import OrderedDict
from dataclasses import dataclass
from functools import partial
from typing import ClassVar

import msgspec
import pytest
import torch
from fastapi.testclient import TestClient
from sglang_activation_monitor_sidecar.contract import (
    VERSION,
    Envelope,
    FeatureArray,
    Gap,
    RequestEnd,
    RequestStart,
    Rows,
    encoder,
)
from sglang_activation_monitor_sidecar.delivery import Scores
from sglang_activation_monitor_sidecar.scorers import build_scorer
from sglang_activation_monitor_sidecar.service import Sidecar, create_app
from sglang_activation_monitor_sidecar.store import PrefixStore
from test_features import (
    make_checkpoint,
    make_covariance_checkpoint,
    make_mlp_checkpoint,
)

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def test_packed_scores_skip_prompt_rows_and_preserve_delivered_replay():
    result = Scores(2)
    result.put_batch(-2, torch.arange(10).reshape(5, 2).float())
    result.put_batch(1, torch.full((2, 2), 100.0))
    assert result.render(4) == {
        "scores": [[4.0, 5.0], [6.0, 7.0], [8.0, 9.0], None],
        "valid": [True, True, True, False],
    }
    result.invalidate(2)
    result.put_batch(2, torch.tensor([[10.0, 11.0], [float("nan"), 0.0]]))
    assert result.render(4)["scores"] == [[4.0, 5.0], [6.0, 7.0], [10.0, 11.0], None]


@dataclass
class History:
    position: int
    memory: torch.Tensor


@dataclass
class Result:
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
    history_source=None,
    history_origins=(),
    input_scores=False,
    input_origins=(),
    cache_page_size=None,
):
    message = RequestStart(
        key,
        key if rid is None else rid,
        key if role != "aggregated" else None,
        role,
        tuple(prefix),
        len(prefix),
        service.identities,
        "model",
        prompt,
        producer,
        epoch,
        history_origins=history_origins,
        cache_page_size=cache_page_size,
        input_scores=input_scores,
        input_origins=torch.tensor(input_origins, dtype=torch.int64).numpy().tobytes(),
    )
    if history_source is not None:
        source, source_epoch = history_source
        message = msgspec.structs.replace(
            message,
            history_origins=tuple(
                origin(source, source_epoch, p)
                for p in range(
                    max(0, len(prefix) - service.history_window), len(prefix)
                )
            ),
        )
    send(service, message)


def origin(key, epoch, position):
    # Fixture computation identities are explicit and independent of token IDs.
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
    tokens, cached, prefix, role = requests.get((key, epoch), ({}, {}, 0, "aggregated"))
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
    values = torch.as_tensor(
        tokens if features is None else features, dtype=torch.float32
    )
    if values.ndim == 1:
        values = values[:, None]
    feature = FeatureArray(
        "probe",
        service.identities[0],
        "float32",
        tuple(values.shape),
        values.numpy().tobytes(),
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


def test_chunks_out_of_order_duplicates_and_final_inflight_tail(service):
    start(service)
    rows(service, 3, [4, 5])
    service.tick()
    assert scores(service) == []
    rows(service, 0, [1, 2, 3])
    rows(service, 0, [1, 2, 3])
    service.tick()
    rows(service, 3, [4, 5])
    finish(service, 2)
    assert scores(service) == [[6.0], [10.0]]
    assert service.result("r")["status"] == "completed"
    assert service.requests["r"].next_position == 5


@pytest.mark.parametrize("budget", [1, 8])
@pytest.mark.parametrize("tick_before_end", [False, True])
def test_final_cached_tail_is_stored_without_delivering_an_extra_score(
    service, budget, tick_before_end
):
    service.max_batch_rows = budget
    start(service)
    rows(service, 0, [1, 2, 3, 4, 5], output_length=2)
    if tick_before_end:
        service.tick()
        assert len(service.requests["r"].scores[0].valid) <= 2
        assert not service.result("r")["complete"]
    send(service, RequestEnd("r", "finished", 2, "worker"))
    for _ in range(5):
        service.tick()
        request = service.requests["r"]
        assert len(request.scores[0].valid) <= 2
        assert request.terminal == (request.next_position == 5)
    assert scores(service) == [[6.0], [10.0]]
    finish(service, 2)  # Duplicate terminal notification is harmless.
    start(service, key="branch", prefix=[1, 2, 3, 4, 5], prompt=6)
    rows(service, 5, [6], key="branch")
    finish(service, 1, key="branch")
    assert scores(service, "branch") == [[21.0]]
    assert service.result("branch")["status"] == "completed"


@pytest.mark.parametrize("length", [-1, 3])
def test_final_row_and_terminal_output_limits_must_agree(service, length):
    start(service)
    rows(service, 0, [1, 2, 3, 4, 5], output_length=2)
    finish(service, length)
    assert service.result("r")["reason"] == "invalid_output_length"


def test_fresh_sidecar_joins_an_existing_producer_sequence(service):
    message = RequestStart(
        "r", "r", None, "aggregated", (), 0, ("probe-v1",), "model", 3, "worker", 0
    )
    service.receive(Envelope(VERSION, 42, message))
    rows(service, 0, [1, 2, 3])
    service.tick()
    assert scores(service) == [[6.0]]
    assert service.gaps == 0
    service.receive(Envelope(VERSION, 45, message))
    assert service.gaps == 1
    assert service.result("r")["reason"] == "transport_gap"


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
    send(service, Gap(None, 0, "p"))  # A later prefill outage must not affect decode.
    finish(service, 2, key="room", producer="d")
    assert scores(service, "client") == (
        [[3.0], [4.0]] if pointwise else [[33.0], [37.0]]
    )
    assert scores(service, "prefill") == scores(service, "client")


@pytest.mark.parametrize("decode_first", [False, True])
@pytest.mark.parametrize("pointwise", [False, True])
@pytest.mark.parametrize("warm_store", [False, True])
def test_pd_handoff_only_request_finishes_without_decode_rows(
    service, decode_first, pointwise, warm_store
):
    if pointwise:
        service = Sidecar({"probe": PointwiseScorer()})

    if warm_store:
        start(service, key="warm")
        rows(service, 0, [1, 2, 3], key="warm", features=[10, 20, 30])
        finish(service, 1, key="warm")

    def prefill():
        start(service, key="room", producer="p", role="prefill", rid="prefill")
        rows(service, 0, [1, 2, 3], key="room", producer="p")
        send(service, RequestEnd("room", "handed_off", 1, "p"))
        service.tick()

    def decode():
        start(
            service,
            key="room",
            prefix=[1, 2, 3],
            producer="d",
            role="decode",
            rid="client",
        )
        finish(service, 1, key="room", producer="d")
        if decode_first:
            assert not service.result("client")["complete"]
            assert scores(service, "client") == [None]

    for deliver in (decode, prefill) if decode_first else (prefill, decode):
        deliver()
    assert service.result("client")["status"] == "completed"
    assert scores(service, "client") == ([[3.0]] if pointwise else [[6.0]])
    finish(service, 1, key="room", producer="d")
    assert service.result("client")["complete"]
    assert scores(service, "prefill") == scores(service, "client")


@pytest.mark.parametrize("incompatible", [False, True])
def test_pd_decode_cannot_restore_without_compatible_prefill(service, incompatible):
    start(service, key="warm")
    rows(service, 0, [1, 2, 3], key="warm")
    finish(service, 1, key="warm")
    start(service, key="room", prefix=[1, 2, 3], producer="d", role="decode")
    finish(service, 1, key="room", producer="d")
    if incompatible:
        start(service, key="room", prefix=[9], producer="p", role="prefill")
    service.clock.now += 1.1
    service.tick()
    assert service.result("room")["status"] == "unavailable"
    assert scores(service, "room") == [None]


@pytest.mark.parametrize("changed", [False, True])
def test_retraction_rebuilds_carry_without_rewriting_delivered_scores(service, changed):
    start(service)
    rows(service, 0, [1, 2, 3, 4])
    service.tick()
    send(service, RequestEnd("r", "retracted", 2, "worker"))
    start(service, prefix=[1, 2], epoch=1)
    rows(service, 2, [3, 4, 5], epoch=0)  # Stale producer epoch.
    rows(service, 2, [3, 4, 5], epoch=1, features=[30, 40, 50] if changed else None)
    finish(service, 3, epoch=1)
    assert scores(service) == [[6.0], [10.0], [123.0 if changed else 15.0]]


def test_changed_computation_requires_new_admission(service):
    start(service)
    rows(service, 0, [1, 2, 3])
    service.tick()
    values = torch.ones(3, 1)
    feature = FeatureArray(
        "probe", "probe-v1", "float32", (3, 1), values.numpy().tobytes()
    )
    send(
        service,
        Rows(
            "r",
            0,
            (1, 2, 3),
            (feature,),
            time.time(),
            "worker",
            origins=((42, 1), (42, 2), (42, 3)),
        ),
    )
    assert "new admission" in service.result("r")["reason"]
    assert scores(service) == [[6.0]]


@pytest.mark.parametrize("selected", ["r", "recomputed"])
def test_prefix_store_branch_uses_selected_computation_and_cached_first_score(
    service, selected
):
    for key, features in (("r", [1, 2, 3, 4]), ("recomputed", [10, 20, 30, 40])):
        start(service, key=key)
        rows(service, 0, [1, 2, 3, 4], key=key, features=features)
        finish(service, 2, key=key)
    start(service, key="branch", prefix=[1, 2, 3], history_source=(selected, 0))
    rows(service, 3, [10], key="branch")
    finish(service, 2, key="branch")
    first = 6.0 if selected == "r" else 60.0
    assert scores(service, "branch") == [[first], [first + 10.0]]
    assert service.store.hits == 1


@pytest.mark.parametrize("generation_finished", [False, True])
def test_prefix_wait_tracks_scoring_progress_after_generation(
    service, generation_finished
):
    service.max_batch_rows = 128
    tokens = list(range(1, 513))
    start(service, key="unrelated", prompt=1024)
    rows(service, 0, [900] * 1024, key="unrelated")
    start(service, key="branch", prefix=tokens, prompt=512, producer="second")
    rows(service, 512, [10], key="branch", producer="second")
    send(service, RequestEnd("branch", "finished", 2, "second"))
    start(service, prompt=512)
    rows(service, 0, tokens)
    if generation_finished:
        send(service, RequestEnd("r", "finished", 1, "worker"))
    service.tick()
    assert (
        service.requests["r"].next_position
        > service.requests["unrelated"].next_position
        > 0
    )
    for _ in range(10):
        service.clock.now += 0.9
        service.tick()
        assert service.requests["branch"].unavailable is None
        if service.result("branch")["complete"]:
            break
    assert service.clock.now > 6  # More than the former five-second wall limit.
    assert service.result("branch")["status"] == "completed"
    assert scores(service, "branch") == [
        [float(sum(tokens))],
        [float(sum(tokens) + 10)],
    ]


def test_prefix_waiters_share_one_pending_scan(service, monkeypatch):
    tokens = list(range(1, 513))
    start(service, prompt=len(tokens))
    rows(service, 0, tokens)
    for length in (128, 256, 512):
        key = f"branch-{length}"
        start(service, key=key, prefix=tokens[:length], prompt=length)
        rows(service, length, [10], key=key)
        send(service, RequestEnd(key, "finished", 2, "worker"))
    pending = service.requests["r"].pending
    scans = []
    original = type(pending).origin_positions

    def observe(queue, needed):
        scans.append(queue)
        yield from original(queue, needed)

    monkeypatch.setattr(type(pending), "origin_positions", observe)
    service.tick(max_requests=0)
    assert scans == [pending]
    service.tick()
    service.tick()
    for length in (128, 256, 512):
        total = float(sum(tokens[:length]))
        assert scores(service, f"branch-{length}") == [[total], [total + 10]]


def test_missing_selected_origin_cannot_use_progress_from_matching_tokens(service):
    service.retain_seconds = 10
    start(service, key="branch", prefix=range(1, 17), prompt=16)
    start(service, key="unrelated", prompt=16)
    for position in range(0, 16, 2):
        rows(service, position, [position + 1, position + 2], key="unrelated")
        service.clock.now += 0.8
        service.tick()
    assert service.result("branch")["reason"] == "missing_prefix"


def test_prefix_wait_tracks_transitive_producer_progress(service):
    service.max_batch_rows = 1
    start(
        service,
        key="branch",
        prefix=range(1, 11),
        prompt=10,
        history_source=("middle", 0),
    )
    rows(service, 10, [11], key="branch")
    send(service, RequestEnd("branch", "finished", 2, "worker"))
    start(
        service,
        key="middle",
        prefix=range(1, 6),
        prompt=10,
        history_source=("source", 0),
    )
    rows(service, 5, range(6, 11), key="middle")
    start(service, key="source", prompt=5)
    rows(service, 0, range(1, 6), key="source")
    for _ in range(12):
        service.clock.now += 0.8
        service.tick()
        assert service.requests["branch"].unavailable is None
        if service.result("branch")["complete"]:
            break
    assert service.clock.now > 6
    assert service.result("branch")["status"] == "completed"
    assert scores(service, "branch") == [[55.0], [66.0]]


def test_prefix_wait_never_substitutes_another_computation(service):
    start(service, key="source")
    rows(service, 0, [1, 2, 3], key="source", features=[10, 20, 30])
    finish(service, 1, key="source")
    start(service, key="branch", prefix=[1, 2, 3], history_source=("missing", 0))
    finish(service, 1, key="branch")
    service.clock.now += 1.1
    service.tick()
    assert service.result("branch")["reason"] == "missing_prefix"
    assert scores(service, "branch") == [None]


@pytest.mark.parametrize("producer", ["missing", "stalled", "failed"])
def test_prefix_wait_expires_without_scoring_progress(service, producer):
    start(service, key="branch", prefix=[1, 2, 3], producer="second")
    if producer != "missing":
        start(service)
        rows(service, 0, [1, 2, 3])
        if producer == "failed":
            send(service, Gap("r", 0, "worker"))
    service.tick(max_requests=0)
    service.clock.now += 1.1
    service.tick(max_requests=0)
    assert service.result("branch")["reason"] == "missing_prefix"


def test_prefix_wait_expires_despite_fresh_producers_at_same_position(service):
    service.wait_seconds = 5
    service.retain_seconds = 60
    start(service, key="stalled", prompt=16)
    rows(service, 0, [1], key="stalled")
    service.tick()
    start(service, key="branch", prefix=range(1, 17), prompt=16)
    service.tick()
    for i in range(2):
        service.clock.now += 4
        key = f"short-{i}"
        start(service, key=key, prompt=16)
        rows(service, 0, [1], key=key)
        service.tick()
    assert service.result("branch")["reason"] == "missing_prefix"
    assert service.requests["branch"].prefix_progress_position == 0


def test_missing_prefix_after_sidecar_restart_is_unavailable(service):
    start(service, prefix=[1, 2, 3])
    rows(service, 3, [4])
    finish(service, 2)
    service.clock.now += 1.1
    service.tick()
    assert service.result("r")["status"] == "unavailable"
    assert service.result("r")["reason"] == "missing_prefix"
    assert scores(service) == [None, None]


def test_eviction_is_bounded_and_misses_fail_closed(service):
    service.store.max_bytes = 1200
    start(service)
    rows(service, 0, [1, 2, 3, 4])
    finish(service, 2)
    assert service.store.bytes <= 1200
    assert service.store.evictions > 0
    start(service, key="branch", prefix=[1, 2])
    finish(service, 1, key="branch")
    service.clock.now += 1.1
    service.tick()
    assert service.result("branch")["reason"] == "missing_prefix"


@pytest.mark.parametrize("kind", ["gap", "sequence", "overflow", "nonfinite"])
def test_transport_failures_preserve_prior_scores_only(service, kind):
    start(service)
    rows(service, 0, [1, 2, 3])
    service.tick()
    if kind == "gap":
        send(service, Gap("r", 3, "worker"))
    elif kind == "sequence":
        service.receive(
            Envelope(VERSION, service.sequences["worker"] + 2, Gap(None, 3, "worker"))
        )
    elif kind == "overflow":
        service.pending_limit = 1
        rows(service, 3, [4])
    else:
        rows(service, 3, [4], features=[float("nan")])
    finish(service, 2)
    assert scores(service) == [[6.0], None]
    assert service.result("r")["status"] == "partial"


def test_gap_after_finish_does_not_change_stored_result(service):
    start(service)
    rows(service, 0, [1, 2, 3])
    finish(service, 1)
    send(service, Gap(None, 0, "worker"))
    assert service.result("r")["status"] == "completed"


@pytest.mark.parametrize("before_start", [False, True])
def test_scoped_gap_preserves_other_requests_and_survives_admission(
    service, before_start
):
    start(service, key="healthy")
    if not before_start:
        start(service, epoch=1, rid="client")
    send(service, Gap("r", 0, "worker", 1))
    failed = service.requests["r"]
    assert failed.accounted_bytes > 0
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
    send(service, Gap("r", 0, "worker", 1))  # Previous admission must stay stale.
    send(service, Gap("r", 0, "old-worker", 1))  # Unrelated producer cannot fail it.
    rows(service, 0, [1, 2, 3], epoch=2)
    finish(service, 1, epoch=2)
    assert service.result("client")["status"] == "completed"
    service.clock.now += 3
    service.tick()
    assert not service.requests and service.request_bytes == 0


def test_scoped_gap_waits_for_pd_producer_and_ignores_handoff(service):
    start(service, producer="d", role="decode", rid="client")
    send(service, Gap("r", 0, "p", 2))
    assert service.requests["r"].unavailable is None
    start(service, producer="p", epoch=2, role="prefill")
    assert service.result("client")["reason"] == "export_gap"
    start(service, key="healthy", producer="p", role="prefill")
    rows(service, 0, [1, 2, 3], key="healthy", producer="p")
    send(service, RequestEnd("healthy", "handed_off", 1, "p"))
    send(service, Gap("healthy", 0, "p"))
    assert service.requests["healthy"].unavailable is None


def test_scoped_gap_before_reused_admission_and_budget(service):
    start(service)
    rows(service, 0, [1, 2, 3])
    finish(service, 1)
    send(service, Gap("r", 0, "worker", 1))
    assert service.result("r")["status"] == "completed"
    start(service, epoch=1)
    assert service.result("r")["reason"] == "export_gap"
    service.request_limit = 4096
    for epoch in range(20):
        send(service, Gap(f"missing-{epoch}", 0, "worker", epoch))
    assert service.request_bytes <= service.request_limit


def test_scoped_gap_cannot_recover_delivered_scores_through_retraction(service):
    start(service)
    rows(service, 0, [1, 2, 3])
    service.tick()
    request = service.requests["r"]
    send(service, Gap("r", 3, "worker"))
    start(service, epoch=1)
    assert service.requests["r"] is request
    assert service.result("r")["reason"] == "export_gap"
    assert scores(service) == [[6.0]]
    send(service, Gap("missing", 0, "worker", 1))
    start(service, key="missing", epoch=2)
    assert service.requests["missing"].unavailable is None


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
    assert previous_result["complete"]  # An existing SSE can finish.
    assert previous_result["monitors"]["probe"]["scores"] == [
        [6.0],
        [10.0] if score_before_reuse else None,
    ]


@pytest.mark.parametrize("invalid", ["nonfinite", "shape", "overflow", "origin"])
def test_tick_batches_requests_with_global_budget_and_isolates_failures(
    service, invalid
):
    from unittest.mock import Mock

    service.max_batch_rows = 4
    scorer = service.scorers["probe"]
    original_score, original_batch = scorer.score_features, scorer.score_batch

    def overflowing_score(features, history):
        result = original_score(features, history)
        if (features == 99).any():
            result.scores.fill_(float("nan"))
        return result

    def contaminated_batch(features, histories):
        results = original_batch(features, histories)
        if any(not torch.isfinite(r.scores).all() for r in results):
            for result in results:
                result.scores.fill_(float("nan"))
        return results

    if invalid == "overflow":
        scorer.score_features = overflowing_score
    scorer.score_batch = Mock(side_effect=contaminated_batch)
    for key in ("first", "bad", "second"):
        start(service, key=key, prompt=1)
    rows(service, 0, [1, 2, 3], key="first")
    rows(service, 0, [10, 20, 30], key="second")
    values = torch.tensor(
        {
            "nonfinite": [[float("nan")]],
            "shape": [[1.0, 2.0]],
            "overflow": [[99.0]],
            "origin": [[99.0]],
        }[invalid]
    )
    feature = FeatureArray(
        "probe", "probe-v1", "float32", tuple(values.shape), values.numpy().tobytes()
    )
    send(
        service,
        Rows(
            "bad",
            0,
            (99,),
            (feature,),
            time.time(),
            "worker",
            origins=((1 << 63, 1),) if invalid == "origin" else (),
        ),
    )
    service.tick()
    assert service.result("bad")["status"] == "unavailable"
    assert scores(service, "first") == [[1.0], [3.0]]
    assert scores(service, "second") == [[10.0]]
    service.tick()
    finish(service, 3, key="first")
    finish(service, 3, key="second")
    assert scores(service, "first") == [[1.0], [3.0], [6.0]]
    assert scores(service, "second") == [[10.0], [30.0], [60.0]]
    assert len(scorer.score_batch.call_args_list[0].args[0]) == (
        2 if invalid == "nonfinite" else 3
    )
    assert all(
        sum(map(len, call.args[0])) <= 4 for call in scorer.score_batch.call_args_list
    )


def test_batch_redistributes_short_stream_capacity_and_rotates_prefills(service):
    service.max_batch_rows = 64
    for key in ("long_a", "long_b"):
        start(service, key=key, prompt=256)
        rows(service, 0, [1] * 256, key=key)
    for i in range(8):
        start(service, key=f"stream{i}", prompt=1)
    advances = []
    for position in range(2):
        before = {key: r.next_position for key, r in service.active.items()}
        for i in range(8):
            rows(service, position, [10], key=f"stream{i}")
        service.tick()
        delta = {
            key: r.next_position - before[key] for key, r in service.active.items()
        }
        assert sum(delta.values()) == 64
        assert min(delta.values()) > 0
        assert all(delta[f"stream{i}"] == 1 for i in range(8))
        advances.append(delta)
    assert advances[0]["long_a"] > advances[0]["long_b"]
    assert advances[1]["long_b"] > advances[1]["long_a"]
    assert scores(service, "stream0") == [[10.0], [20.0]]


@pytest.mark.parametrize("dependent", [False, True])
def test_capped_batch_admission_rotates_and_prioritizes_producers(service, dependent):
    service.max_batch_rows = 2
    for i in range(6):
        start(service, key=str(i), prompt=100)
        rows(service, 0, [i] * 100, key=str(i))
    if dependent:
        start(service, key="branch", prefix=[5] * 100, prompt=100)
    service.tick()
    assert service.requests["0"].next_position == 1
    assert service.requests["5" if dependent else "1"].next_position == 1
    for _ in range(4 if dependent else 2):
        service.tick()
    assert all(service.requests[str(i)].next_position > 0 for i in range(6))


def test_pending_conflict_and_missing_end_rows_fail_request(service):
    start(service)
    rows(service, 3, [4])
    rows(service, 3, [99])
    assert service.result("r")["status"] == "unavailable"
    start(service, key="next")
    rows(service, 0, [1, 2, 3], key="next")
    finish(service, 2, key="next")
    service.clock.now += 1.1
    service.tick()
    assert service.result("next")["reason"] == "missing_rows"


def test_finished_contiguous_backlog_does_not_expire_while_scoring(service):
    service.max_batch_rows = 1
    start(service)
    rows(service, 0, [1])
    service.tick()
    rows(service, 2, [3, 4, 5])
    rows(service, 1, [2])  # Missing row arrives while the actor has a backlog.
    send(service, RequestEnd("r", "finished", 3, "worker"))
    service.clock.now += service.wait_seconds + 0.1
    for _ in range(4):
        service.tick()
    assert service.result("r")["status"] == "completed"
    assert scores(service) == [[6.0], [10.0], [15.0]]


def test_api_sse_retention_and_metrics(service):
    start(service)
    rows(service, 0, [1, 2, 3, 4])
    finish(service, 2)
    assert not service.requests["r"].tokens
    assert service.requests["r"].history is None
    with TestClient(create_app(service)) as client:
        assert client.get("/health").json() == {
            "status": "ok",
            "scorer_instance_id": service.instance_id,
        }
        assert client.get("/v1/monitor_scores/r").json() == service.result("r")
        assert client.get("/v1/monitor_scores/r/stream").text.endswith(
            "data: [DONE]\n\n"
        )
        assert service.result("r")["scorer_instance_id"] == service.instance_id
        assert service.instance_id in client.get("/v1/monitor_scores/r/stream").text
        assert "store_bytes" in client.get("/metrics").text
        assert f"store_entries {len(service.store.rows)}" in client.get("/metrics").text
        assert client.get("/v1/monitor_scores/missing").status_code == 404
        assert client.get("/v1/monitor_scores/missing").json() == {
            "detail": "Unknown or expired request",
            "scorer_instance_id": service.instance_id,
        }
    service.clock.now += 2.1
    service.tick()
    with pytest.raises(KeyError):
        service.result("r")


def test_scorer_instance_changes_when_service_restarts(service):
    replacement = Sidecar({"probe": CumulativeScorer()})
    assert len(service.instance_id) == 32
    assert replacement.instance_id != service.instance_id
    with TestClient(create_app(replacement)) as client:
        assert (
            client.get("/health").json()["scorer_instance_id"]
            == replacement.instance_id
        )


def test_http_errors_preserve_headers_and_identify_scorer(service):
    from fastapi import HTTPException

    app = create_app(service)

    @app.get("/test-error")
    async def error():
        raise HTTPException(429, "busy", headers={"Retry-After": "1"})

    with TestClient(app) as client:
        response = client.get("/test-error")
        assert response.status_code == 429
        assert response.headers["Retry-After"] == "1"
        assert response.json() == {
            "detail": "busy",
            "scorer_instance_id": service.instance_id,
        }


def test_query_lookup_preserves_arbitrary_public_ids(service):
    for index, rid in enumerate(("client/a", "client/stream", "réq-%?", "")):
        key = f"internal-{index}"
        start(service, key=key, rid=rid)
        rows(service, 0, [1, 2, 3, 4], key=key)
        finish(service, 2, key=key)
        with TestClient(create_app(service)) as client:
            response = client.get("/v1/monitor_scores", params={"rid": rid})
            assert response.status_code == 200
            assert response.json() == service.result(rid)
            response = client.get(
                "/v1/monitor_scores", params={"rid": rid, "stream": "true"}
            )
            assert response.status_code == 200
            assert response.text.endswith("data: [DONE]\n\n")


def test_missing_terminal_event_expires_and_releases_history(service):
    start(service)
    rows(service, 0, [1, 2, 3])
    service.tick()
    service.clock.now += 301
    service.tick()
    assert service.result("r")["reason"] == "producer_idle"
    assert service.result("r")["complete"]
    assert service.requests["r"].history is None
    service.clock.now += 2.1
    service.tick()
    with pytest.raises(KeyError):
        service.result("r")


def test_slow_scoring_does_not_block_health(service):
    import threading

    entered, release = threading.Event(), threading.Event()

    def slow_tick(**kwargs):
        entered.set()
        release.wait(5)

    service.tick = slow_tick
    with TestClient(create_app(service)) as client:
        try:
            assert entered.wait(1)
            begin = time.monotonic()
            assert client.get("/health").status_code == 200
            assert time.monotonic() - begin < 1
        finally:
            release.set()


def test_hash_chain_namespaces_and_compact_rows(service):
    start(service)
    rows(service, 0, [1, 2, 3])
    service.tick()
    root = service.requests["r"].root
    assert service.store.matches(root, origin("r", 0, 2), 2, 3)
    assert len(root) >= 12
    for key, row in service.store.rows.items():
        assert isinstance(key, bytes) and isinstance(row, bytes)
        assert len(row) == 16 + service.store.row_bytes


@pytest.mark.parametrize("fraction", [0.0, 0.5])
def test_packed_store_owns_rows_and_restores_mixed_dtypes(fraction):
    store = PrefixStore(8192, protected_fraction=fraction)
    features = torch.arange(15).reshape(5, 3).to(torch.bfloat16)
    memory = torch.arange(10).reshape(5, 2).float()
    outputs = torch.arange(5).reshape(5, 1).float()
    states = ({"features": features, "memory": memory}, {})
    origins = tuple((-(1 << 63), p + 1) for p in range(5))
    tokens = [1, 2, 3, 4, 5]
    store.put_batch(b"root", origins, 0, tokens, states, (outputs, -outputs))
    expected = features.clone(), memory.clone(), outputs.clone()
    features.zero_()
    memory.zero_()
    outputs.zero_()
    # Origins are immutable; changed recomputation needs different identities.
    with pytest.raises(ValueError, match="Immutable computation"):
        store.put_batch(b"root", origins, 0, tokens, states, (outputs, outputs))
    restored = store.restore(b"root", origins, 0, tokens)
    torch.testing.assert_close(restored.states[0]["features"], expected[0])
    torch.testing.assert_close(restored.states[0]["memory"], expected[1])
    torch.testing.assert_close(restored.scores[0], expected[2])
    torch.testing.assert_close(restored.scores[1], -expected[2])
    restored.states[0]["memory"].zero_()
    torch.testing.assert_close(
        store.restore(b"root", origins[-2:], 3, tokens[-2:]).states[0]["memory"],
        expected[1][-2:],
    )
    other = tuple((2, p + 1) for p in range(5))
    store.put_batch(b"root", other, 0, tokens, states, (outputs, outputs))
    mixed = store.restore(b"root", (origins[0], other[1], origins[2]), 0, tokens[:3])
    torch.testing.assert_close(
        mixed.states[0]["memory"],
        torch.stack((expected[1][0], memory[1], expected[1][2])),
    )
    assert (
        store.bytes
        == len(store.rows) * (store.record_overhead + store.row_bytes)
        <= 8192
    )


@pytest.mark.parametrize("capacity", [1, 3])
def test_prefix_store_preserves_lru_without_gc_traversal(capacity):
    store, expected = PrefixStore(capacity * 520), OrderedDict()
    for operation, token in (
        ("put", 1),
        ("put", 2),
        ("put", 3),
        ("get", 1),
        ("put", 4),
        ("put", 3),
        ("get", 2),
        ("put", 5),
        ("get", 4),
        ("put", 6),
        ("put", 1),
        ("get", 1),
    ):
        origins = [(1, token)]
        if operation == "put":
            scores = torch.tensor([[float(token)]])
            store.put_batch(b"root", origins, 0, [token], ({},), (scores,))
            expected[token] = token
            expected.move_to_end(token)
            if len(expected) > capacity:
                expected.popitem(last=False)
        else:
            restored = store.restore(b"root", origins, 0, [token])
            assert (restored is not None) == (token in expected)
            if restored is not None:
                assert restored.scores[0].item() == token
                expected.move_to_end(token)
        assert {
            value
            for value in range(1, 7)
            if store.matches(b"root", (1, value), 0, value)
        } == set(expected)
        assert store.bytes == len(expected) * 520
        assert not any(
            gc.is_tracked(index) for index in (store.rows, store._previous, store._next)
        )


def test_concurrent_public_id_collision_is_explicit_and_reuse_recovers(service):
    from sglang_activation_monitor_sidecar.service import AmbiguousRequest

    start(service, key="same#0000000000000001", rid="same")
    start(service, key="same#0000000000000002", rid="same")
    with pytest.raises(AmbiguousRequest):
        service.result("same")
    with TestClient(create_app(service)) as client:
        assert client.get("/v1/monitor_scores/same").status_code == 409
        assert client.get("/v1/monitor_scores/same/stream").status_code == 409
    for key in tuple(service.requests):
        rows(service, 0, [1, 2, 3], key=key)
        finish(service, 1, key=key)
    start(service, key="same#0000000000000003", rid="same")
    rows(service, 0, [2, 3, 4], key="same#0000000000000003")
    finish(service, 1, key="same#0000000000000003")
    assert scores(service, "same") == [[9.0]]
    service.clock.now += 2.1
    service.tick()
    with pytest.raises(KeyError):
        service.result("same")


@pytest.mark.parametrize("replacement_key", ["same", "same#0000000000000002"])
def test_score_stream_remains_bound_to_request_after_public_id_reuse(
    service, replacement_key
):
    import asyncio
    import json

    async def check():
        start(service, key="same", rid="same")
        rows(service, 0, [1, 2, 3], key="same")
        service.tick()
        app = create_app(service)
        async with app.router.lifespan_context(app):
            endpoint = next(
                route.endpoint
                for route in app.routes
                if getattr(route, "path", None) == "/v1/monitor_scores/{rid}/stream"
            )
            events = (await endpoint("same")).body_iterator
            first = await anext(events)
            assert '"status":"running"' in first
            assert json.loads(first.split("data: ", 1)[1])["monitors"]["probe"][
                "scores"
            ] == [[6.0]]

            def reuse():
                finish(service, 1, key="same")
                service.clock.now += 2.1
                service.tick()  # Retention must not invalidate an open stream.
                start(service, key=replacement_key, rid="same")
                rows(service, 0, [4, 5, 6], key=replacement_key)
                service.tick()

            await asyncio.get_running_loop().run_in_executor(app.state.worker, reuse)
            final = json.loads((await anext(events)).split("data: ", 1)[1])
            assert final["status"] == "completed"
            assert final["offset"] == 1
            assert final["monitors"]["probe"]["scores"] == []
            assert await anext(events) == "data: [DONE]\n\n"
            assert scores(service, "same") == [[15.0]]
            await events.aclose()

    asyncio.run(check())


def test_real_transport_to_http_and_terminal_sse(service, tmp_path):
    import zmq

    endpoint = f"ipc://{tmp_path}/features.sock"
    values = torch.arange(1, 130).reshape(-1, 1).float()
    messages = [
        RequestStart(
            "r", "r", None, "aggregated", (), 0, ("probe-v1",), "model", 3, "w"
        ),
        *[
            Rows(
                "r",
                position,
                (position + 1,),
                (
                    FeatureArray(
                        "probe", "probe-v1", "float32", (1, 1), row.numpy().tobytes()
                    ),
                ),
                time.time(),
                "w",
            )
            for position, row in enumerate(values)
        ],
        RequestEnd("r", "finished", len(values) - 2, "w"),
    ]
    messages = [provenance(service, message) for message in messages]
    with TestClient(create_app(service, endpoint=endpoint)) as client:
        context = zmq.Context()
        socket = context.socket(zmq.PUSH)
        socket.setsockopt(zmq.SNDTIMEO, 1000)
        socket.connect(endpoint)
        try:
            for sequence, message in enumerate(messages):
                if sequence == 33:
                    socket.send(b"malformed envelope")
                socket.send(encoder.encode(Envelope(VERSION, sequence, message)))
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                response = client.get("/v1/monitor_scores/r")
                if response.status_code == 200 and response.json()["complete"]:
                    break
                time.sleep(0.01)
            assert (
                response.json()["monitors"]["probe"]["scores"]
                == values.cumsum(0)[2:].tolist()
            )
            assert response.json()["status"] == "completed"
            assert service.errors == 1
            assert service.gaps == service.dropped_rows == 0
            assert client.get("/health").status_code == 200
            assert "data: [DONE]" in client.get("/v1/monitor_scores/r/stream").text
        finally:
            socket.close(linger=0)
            context.term()


def test_lost_start_is_explicitly_unavailable_and_readmission_can_recover(service):
    feature = FeatureArray(
        "probe", "probe-v1", "float32", (1, 1), torch.tensor([3.0]).numpy().tobytes()
    )
    send(
        service,
        Rows(
            "r", 2, (3,), (feature,), time.time(), "worker", rid="client", prompt_len=3
        ),
    )
    assert service.result("client")["reason"] == "missing_start"
    start(service, epoch=1, rid="client")
    rows(service, 0, [1, 2, 3], epoch=1)
    finish(service, 1, epoch=1)
    assert service.result("client")["status"] == "completed"
    assert scores(service, "client") == [[6.0]]


@pytest.mark.parametrize(
    "checkpoint",
    [
        partial(make_checkpoint, pool_window=3),
        partial(make_checkpoint, architecture="local_attention_mingru"),
        make_covariance_checkpoint,
    ],
    ids=["mingru", "local_attention_mingru", "covariance"],
)
def test_real_scorer_store_resume_matches_dense_history(tmp_path, checkpoint):
    checkpoint(tmp_path)
    scorer = build_scorer(tmp_path)
    service = Sidecar({"probe": scorer})
    width = scorer.projector.output_width
    features = torch.sin(torch.arange(11 * width).reshape(11, width) / 5)

    def add(key, position, tokens, value):
        rows(service, position, tokens, key=key, features=value)
        service.tick()

    start(service, "source", prompt=6)
    add("source", 0, range(10, 15), features[:5])
    add("source", 5, range(15, 21), features[5:])
    finish(service, 6, key="source")
    expected = scorer.score_features(features, scorer.empty_history()).scores[5:]
    torch.testing.assert_close(
        torch.tensor(scores(service, "source")), expected, atol=1e-5, rtol=1e-5
    )
    start(service, "branch", range(10, 18), prompt=8)
    new_features = -features[:2]
    add("branch", 8, [100, 101], new_features)
    finish(service, 3, key="branch")
    expected = scorer.score_features(
        torch.cat((features[:8], new_features)), scorer.empty_history()
    ).scores[7:]
    torch.testing.assert_close(
        torch.tensor(scores(service, "branch")), expected, atol=1e-5, rtol=1e-5
    )

    # Canonical KV adoption can mix earlier rows while retaining the original
    # terminal memory. Restore the explicit window, not either parent chain.
    start(service, "alternative", prompt=6)
    add("alternative", 0, range(10, 21), -features)
    finish(service, 6, key="alternative")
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
    start(
        service,
        "mixed",
        range(10, 18),
        prompt=8,
        history_origins=tuple(origin(key, 0, p) for key, p in selected),
    )
    add("mixed", 8, [100, 101], new_features)
    finish(service, 3, key="mixed")
    torch.testing.assert_close(
        torch.tensor(scores(service, "mixed"))[1:], expected, atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("full_prompt_cached", [False, True])
def test_mlp_restart_requires_only_the_missing_first_score(
    tmp_path, full_prompt_cached
):
    make_mlp_checkpoint(tmp_path)
    scorer = build_scorer(tmp_path)
    service = Sidecar(
        {"probe": scorer}, state_store_bytes=0, clock=Clock(), wait_seconds=1
    )
    send(
        service,
        RequestStart(
            "r",
            "r",
            None,
            "aggregated",
            (1, 2, 3),
            3,
            (scorer.compatibility_id,),
            "model",
            3 if full_prompt_cached else 4,
            "w",
        ),
    )
    value = torch.tensor([[4.0, 40.0], [5.0, 50.0]])
    data = FeatureArray(
        "probe",
        scorer.compatibility_id,
        "float32",
        tuple(value.shape),
        value.numpy().tobytes(),
    )
    send(service, Rows("r", 3, (4, 5), (data,), time.time(), "w"))
    finish(service, 3 if full_prompt_cached else 2, producer="w")
    if full_prompt_cached:
        assert not service.result("r")["complete"]
        service.clock.now += 2
        service.tick()
        assert service.result("r")["status"] == "unavailable"
        assert service.result("r")["reason"] == "missing_prefix"
        assert scores(service) == [None, None, None]
    else:
        assert service.result("r")["status"] == "completed"
        assert scores(service) == [[4.0, 40.0], [5.0, 50.0]]
    assert service.store.bytes == 0


def test_delta_cursor_catches_up_without_skipping_pending_rows_and_invalidates(service):
    start(service)
    rows(service, 0, [1, 2, 3, 4])
    service.tick()
    first = service.snapshot("r", since="0", limit=1)
    assert first.render()["monitors"]["probe"]["scores"] == [[6.0]]
    assert first.metadata["has_more"]
    second = service.snapshot("r", since=first.metadata["cursor"])
    assert second.render()["monitors"]["probe"]["scores"] == [[10.0]]
    # A terminal envelope may arrive while feature rows are still in flight.
    send(service, RequestEnd("r", "finished", 4, "worker"))
    waiting = service.snapshot("r", since=second.metadata["cursor"])
    assert not waiting.metadata["complete"]
    assert waiting.metadata["cursor"] == second.metadata["cursor"]
    assert waiting.render()["monitors"]["probe"]["scores"] == []
    send(service, Gap("r", 3, "worker"))
    invalid = service.snapshot("r", since=second.metadata["cursor"])
    assert invalid.metadata["invalid_from"] == 1
    assert invalid.metadata["complete"]
    assert invalid.render()["monitors"]["probe"]["valid"] == [False, False]
    # Snapshots own their bytes, including already delivered now-invalid scores.
    assert second.render()["monitors"]["probe"]["scores"] == [[10.0]]
    with TestClient(create_app(service)) as client:
        response = client.get(
            "/v1/monitor_scores/r",
            params={"since": first.metadata["cursor"], "limit": 1},
        )
        assert response.json()["offset"] == 1
        assert response.json()["monitors"]["probe"]["valid"] == [False]
        assert (
            client.get(
                "/v1/monitor_scores/r", params={"since": "0", "limit": 0}
            ).status_code
            == 400
        )
    start(service)  # Reusing a RID never lets an old cursor read a new history.
    with TestClient(create_app(service)) as client:
        assert (
            client.get(
                "/v1/monitor_scores/r", params={"since": first.metadata["cursor"]}
            ).status_code
            == 409
        )


def test_request_budget_covers_active_covariance_history(tmp_path):
    """A rank-128 history alone exceeds 128 KiB, even with prefix caching off."""
    make_covariance_checkpoint(tmp_path, rank=128)
    service = Sidecar(
        {"probe": build_scorer(tmp_path)},
        state_store_bytes=0,
        request_state_bytes=128 << 10,
    )
    start(service)
    service.tick()
    assert service.result("r")["reason"] == "request_state_overflow"


def test_request_budget_covers_retained_results_and_pinned_streams(service):
    service.request_limit = 10000
    for key in ("a", "b"):
        start(service, key=key)
        rows(service, 0, [1, 2, 3], key=key)
        finish(service, 1, key=key)
    pinned = service.pin("a")
    start(service, key="c")
    rows(service, 0, [1, 2, 3], key="c")
    finish(service, 1, key="c")
    assert service.request_bytes <= service.request_limit
    assert scores(service, "a") == [[6.0]]
    with pytest.raises(KeyError):
        service.result("b")
    service.clock.now += 3
    service.tick()
    assert not service.active
    assert service.request_bytes == pinned.accounted_bytes > 0
    assert service.snapshot("a", request=pinned).render()["status"] == "completed"
    service.unpin(pinned)
    assert service.request_bytes == 0


def test_http_serialization_does_not_hold_the_scoring_actor(service, monkeypatch):
    import concurrent.futures
    import threading

    from sglang_activation_monitor_sidecar.delivery import Snapshot

    start(service)
    entered, release = threading.Event(), threading.Event()
    original = Snapshot.render

    def slow_render(snapshot):
        entered.set()
        assert release.wait(5)
        return original(snapshot)

    monkeypatch.setattr(Snapshot, "render", slow_render)
    with (
        TestClient(create_app(service)) as client,
        concurrent.futures.ThreadPoolExecutor() as callers,
    ):
        response = callers.submit(client.get, "/v1/monitor_scores/r")
        try:
            assert entered.wait(2)
            # A second actor operation completes while serialization is blocked.
            metrics = client.get("/metrics")
            assert metrics.status_code == 200
            assert "active_requests 1" in metrics.text
        finally:
            release.set()
        assert response.result().status_code == 200


@pytest.mark.parametrize("disconnect_on", ["http.response.start", "http.response.body"])
def test_score_stream_disconnect_releases_pin_before_or_during_body(
    service, disconnect_on
):
    import asyncio

    from fastapi import HTTPException

    async def check():
        start(service)
        rows(service, 0, [1, 2, 3])
        service.tick()
        request = service.requests["r"]
        app = create_app(service, max_score_streams=1)
        endpoint = next(
            route.endpoint
            for route in app.routes
            if getattr(route, "path", None) == "/v1/monitor_scores/{rid}/stream"
        )
        disconnected = asyncio.Event()
        frames = []

        async def receive():
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send_frame(message):
            frames.append(message["type"])
            if message["type"] == disconnect_on:
                assert request.pins == 1
                with pytest.raises(HTTPException) as rejected:
                    await endpoint("r")
                assert rejected.value.status_code == 503
                disconnected.set()
                # Let the ASGI disconnect cancel the response while this send
                # is suspended, including before the generator starts at all.
                await asyncio.sleep(1)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.0"},
            "method": "GET",
            "scheme": "http",
            "path": "/v1/monitor_scores/r/stream",
            "raw_path": b"/v1/monitor_scores/r/stream",
            "root_path": "",
            "query_string": b"",
            "headers": [],
            "client": ("localhost", 1),
            "server": ("localhost", 80),
            "http_version": "1.1",
        }
        async with app.router.lifespan_context(app):
            await asyncio.wait_for(app(scope, receive, send_frame), timeout=3)
            assert request.pins == 0
            assert not service.pinned
            assert frames[-1] == disconnect_on
            response = await endpoint("r")
            assert request.pins == 1
            await response.release()
            assert request.pins == 0

    asyncio.run(check())


def test_cancelled_http_render_releases_its_admission_only_after_encoding(
    service, monkeypatch
):
    import asyncio
    import threading

    from sglang_activation_monitor_sidecar.delivery import Snapshot

    entered, release = threading.Event(), threading.Event()
    render = Snapshot.render
    rendered = []

    def blocked(snapshot):
        rendered.append(snapshot)
        entered.set()
        assert release.wait(5)
        return render(snapshot)

    monkeypatch.setattr(Snapshot, "render", blocked)

    async def check():
        start(service)
        app = create_app(service, max_snapshot_operations=1)
        async with app.router.lifespan_context(app):
            endpoint = next(
                route.endpoint
                for route in app.routes
                if getattr(route, "path", None) == "/v1/monitor_scores/{rid}"
            )
            pending = asyncio.create_task(endpoint("r"))
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                pending.cancel()
                waiting = asyncio.create_task(endpoint("r"))
                await asyncio.sleep(0.01)
                assert not pending.done()
                assert not waiting.done()
                assert len(rendered) == 1
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert (await asyncio.wait_for(waiting, timeout=2)).status_code == 200
            assert len(rendered) == 2

    asyncio.run(check())


@pytest.mark.parametrize("option", ["max_score_streams", "max_snapshot_operations"])
@pytest.mark.parametrize("value", [0, -1])
def test_http_concurrency_limits_must_be_positive(service, option, value):
    from sglang_activation_monitor_sidecar.__main__ import main

    with pytest.raises(ValueError, match="must be positive"):
        create_app(service, **{option: value})
    with pytest.raises(SystemExit) as invalid:
        main(["--monitor", "probe=unused", f"--{option.replace('_', '-')}", str(value)])
    assert invalid.value.code == 2


def test_incompatible_feature_segments_fail_only_the_affected_request(service):
    start(service, key="bad")
    rows(service, 0, [1, 2], key="bad")
    values = torch.ones(2, 2)
    feature = FeatureArray(
        "probe", "probe-v1", "float32", (2, 2), values.numpy().tobytes()
    )
    send(service, Rows("bad", 2, (3, 4), (feature,), time.time(), "worker"))
    start(service, key="good")
    rows(service, 0, [1, 2, 3, 4], key="good")
    service.tick()
    assert service.result("bad")["status"] == "unavailable"
    assert scores(service, "good") == [[6.0], [10.0]]
    assert service.errors == 1


def input_start(service, key="r", prefix=(), source=None, enabled=True, **kwargs):
    start(
        service,
        key,
        prefix,
        history_source=(source, 0) if source else None,
        input_scores=enabled,
        input_origins=tuple(origin(source, 0, i) for i in range(len(prefix)))
        if source
        else (),
        **kwargs,
    )


def test_input_stream_has_unshifted_rows_and_scope_bound_cursor(service):
    input_start(service)
    rows(service, 0, [1, 2])
    service.tick()
    first = service.snapshot("r", scope="input", since="0").render()
    assert first["monitors"]["probe"]["scores"] == [[1.0], [3.0]]
    assert not first["complete"]
    rows(service, 2, [3, 4], output_length=2)
    finish(service, 2)
    with TestClient(create_app(service)) as client:
        value = client.get(
            "/v1/monitor_scores/r", params={"scope": "input", "since": first["cursor"]}
        ).json()
        assert value["monitors"]["probe"]["scores"] == [[6.0]]
        assert value["complete"] and value["alignment"] == "activation_position"
        assert service.result("r")["monitors"]["probe"]["scores"] == [[6.0], [10.0]]
        assert (
            client.get(
                "/v1/monitor_scores/r", params={"since": value["cursor"]}
            ).status_code
            == 400
        )
        events = client.get("/v1/monitor_scores/r/stream?scope=input&limit=2").text
        assert '"offset":0' in events and '"offset":2' in events and "[DONE]" in events


def test_cached_input_restores_exact_scores_and_eviction_is_input_only(service):
    input_start(service, key="producer")
    rows(service, 0, [1, 2, 3], key="producer", output_length=1)
    finish(service, 1, key="producer")
    input_start(service, key="cached", prefix=(1, 2), source="producer")
    rows(service, 2, [3], key="cached", output_length=1)
    finish(service, 1, key="cached")
    value = service.snapshot("cached", scope="input", since="0").render()
    assert value["monitors"]["probe"]["scores"] == [[1.0], [3.0], [6.0]]
    assert value["status"] == "completed"
    # Retention loss is unknown, never a recomputation or an invented score.
    input_start(service, key="evicted", prefix=(1, 2), source="producer")
    rows(service, 2, [3], key="evicted", output_length=1)
    finish(service, 1, key="evicted")
    service.store.rows.clear()
    value = service.snapshot("evicted", scope="input", since="0").render()
    assert value["monitors"]["probe"]["scores"] == [None, None, [6.0]]
    assert value["reason"] == "missing_input_scores"
    assert service.result("evicted")["status"] == "completed"
    suffix = service.snapshot("evicted", scope="input", since="2").render()
    assert suffix["status"] == "completed" and suffix["reason"] is None
    assert suffix["monitors"]["probe"]["scores"] == [[6.0]]


def test_input_opt_in_and_cached_identity_are_checked(service):
    input_start(service, enabled=False)
    with pytest.raises(ValueError, match="not enabled"):
        service.snapshot("r", scope="input")
    input_start(service, key="source")
    rows(service, 0, [1, 2, 3], key="source", output_length=1)
    finish(service, 1, key="source")
    input_start(service, key="bad", prefix=(9, 2), source="source")
    with pytest.raises(ValueError, match="token or position mismatch"):
        service.snapshot("bad", scope="input")


def test_only_requests_with_input_scores_write_archive_blocks(service):
    tokens = list(range(128))
    archive = service.store.score_blocks
    for key, enabled in (("off", False), ("on", True), ("off-again", False)):
        before = archive.bytes
        start(service, key=key, prompt=len(tokens), input_scores=enabled)
        rows(service, 0, tokens, key=key, output_length=1)
        finish(service, 1, key=key)
        assert (archive.bytes > before) == enabled
        assert scores(service, key) == [[sum(tokens)]]


@pytest.mark.parametrize("decode_first", [True, False])
def test_pd_input_scores_join_both_halves(service, decode_first):
    def prefill():
        start(
            service,
            key="room",
            producer="p",
            role="prefill",
            rid="p-rid",
            input_scores=True,
        )
        rows(service, 0, [1, 2, 3], key="room", producer="p")
        send(service, RequestEnd("room", "handed_off", 1, "p"))

    def decode():
        start(
            service,
            key="room",
            prefix=[1, 2, 3],
            producer="d",
            role="decode",
            rid="client",
            input_scores=True,
        )
        rows(service, 3, [4], key="room", producer="d")

    for half in (decode, prefill) if decode_first else (prefill, decode):
        half()
        service.tick()
    finish(service, 2, key="room", producer="d")
    for rid in ("p-rid", "client"):
        value = service.snapshot(rid, scope="input").render()
        assert value["monitors"]["probe"]["scores"] == [[1.0], [3.0], [6.0]]
        assert value["status"] == "completed"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))


@pytest.mark.parametrize("page_size,window", [(None, 1), (4, 1), (4, 3), (2, 4)])
def test_restart_windows_survive_churn_within_protected_budget(page_size, window):
    store = PrefixStore(8 * 584, protected_fraction=0.5)
    tokens = list(range(8))
    origins = tuple((1, p + 1) for p in tokens)
    values = torch.arange(8, dtype=torch.float32).reshape(-1, 1)
    store.put_batch(
        b"root",
        origins,
        0,
        tokens,
        ({},),
        (values,),
        page_size=page_size,
        history_window=window,
    )
    expected = [p for p in tokens if page_size and p % page_size >= page_size - window][
        -4:
    ]
    # Ordinary rows can use the entire budget; no space is reserved empty.
    assert len(store.rows) == 8
    for n in range(4):
        store.put_batch(
            b"root", tuple((n + 2, p + 1) for p in tokens), 0, tokens, ({},), (values,)
        )
        assert store.bytes <= store.max_bytes
        assert len(store._protected) <= 4
    for p in tokens:
        assert store.matches(b"root", origins[p], p, p) == (p in expected)
    for p in expected:
        restored = store.restore(
            b"root", origins[p : p + 1], p, tokens[p : p + 1], protect=True
        )
        assert restored.scores[0].item() == p
    assert not gc.is_tracked(store._protected)
    assert store.restore(b"other", origins[-1:], 7, [7], protect=True) is None


def test_restore_promotes_only_a_complete_matching_history():
    store = PrefixStore(4 * 584, protected_fraction=0.5)
    store.put_batch(
        b"root", ((1, 1), (1, 2)), 0, [1, 2], ({},), (torch.tensor([[1.0], [2.0]]),)
    )
    assert store.restore(b"root", ((1, 1), (1, 3)), 0, [1, 3], protect=True) is None
    assert not store._protected
    with pytest.raises(ValueError, match="token or position mismatch"):
        store.restore(b"root", ((1, 1),), 0, [99], protect=True)
    assert not store._protected
    store.restore(b"root", ((1, 1),), 0, [1], protect=True)
    assert len(store._protected) == 1


@pytest.mark.parametrize("decode_first", [False, True])
def test_pd_queued_rows_keep_the_originating_engines_page_size(service, decode_first):
    order = [("p", "prefill", 4), ("d", "decode", 8)]
    if decode_first:
        order.reverse()
    for producer, role, page_size in order:
        start(service, producer=producer, role=role, cache_page_size=page_size)
        if role == "prefill":
            rows(service, 0, [1, 2, 3, 4], producer=producer)
    assert service.requests["r"].pending.peek(0, 10).cache_page_size == 4
    rows(service, 4, [5, 6, 7, 8], producer="d")
    service.tick()
    service.tick()
    root = service.requests["r"].root
    protected = service.store._protected
    assert {
        p
        for p in range(8)
        if root + struct.pack("!qq", *origin("r", 0, p)) in protected
    } == {3, 7}
    assert scores(service) == [[6.0], [10.0], [15.0], [21.0], [28.0], [36.0]]
