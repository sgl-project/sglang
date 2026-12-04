import random
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.managers.io_struct import AbortReq
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import move
from sglang.srt.managers.utils import make_abort_req
from sglang.srt.utils.weight_versions import (
    WeightVersionEvent,
    WeightVersionSpan,
    add_weight_versions_to_meta_info,
    build_endpoint_weight_version_metadata,
    compute_weight_version_spans,
    record_weight_version_events,
    truncate_weight_version_events,
    weight_version_spans_to_json,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import (
    FakeReq,
    empty_request_lists,
    idle_sampling_params_pool,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _ReqStub(FakeReq):
    def __init__(self, output_len: int):
        self.output_ids = [0] * output_len
        self.weight_version_events = []
        self.prefill_weight_versions = None

    def record_weight_version_change(self, old_version):
        record_weight_version_events([self], old_version=old_version)

    def compute_weight_version_spans(self, current_version, num_output_tokens):
        return compute_weight_version_spans(
            self.weight_version_events,
            current_version=current_version,
            num_output_tokens=num_output_tokens,
        )


def _expected_spans(events, current_version, num_output_tokens):
    """Reference model: name the version that sampled each token, then run-length encode."""
    per_token = []
    for index in range(num_output_tokens):
        owner = next(
            (event.old_version for event in events if event.num_output_tokens > index),
            current_version,
        )
        per_token.append(owner)

    if not per_token:
        first_event_end_at_zero = next(
            (event for event in events if event.num_output_tokens >= 0), None
        )
        version = (
            first_event_end_at_zero.old_version
            if first_event_end_at_zero is not None
            else current_version
        )
        return [WeightVersionSpan(version=version, start=0, end=0)]

    spans = []
    for index, version in enumerate(per_token):
        if spans and spans[-1].version == version:
            spans[-1].end = index + 1
        else:
            spans.append(WeightVersionSpan(version=version, start=index, end=index + 1))
    return spans


class TestComputeWeightVersionSpans(CustomTestCase):
    def test_no_events_returns_single_span(self):
        """A request untouched by updates gets one span covering all output tokens."""
        self.assertEqual(
            _ReqStub(5).compute_weight_version_spans(
                current_version="v1", num_output_tokens=5
            ),
            [WeightVersionSpan(version="v1", start=0, end=5)],
        )

    def test_one_update_splits_into_two_spans(self):
        """An update at 3 output tokens attributes [0,3) to the old version and the rest to the new."""
        req = _ReqStub(3)
        req.record_weight_version_change(old_version="v1")
        req.output_ids.extend([0] * 4)
        self.assertEqual(
            req.compute_weight_version_spans(current_version="v2", num_output_tokens=7),
            [
                WeightVersionSpan(version="v1", start=0, end=3),
                WeightVersionSpan(version="v2", start=3, end=7),
            ],
        )

    def test_update_before_first_token_records_no_event(self):
        """An update while the request has no output leaves the whole output on the new version."""
        req = _ReqStub(0)
        req.record_weight_version_change(old_version="v1")
        self.assertEqual(req.weight_version_events, [])
        req.output_ids.extend([0] * 4)
        self.assertEqual(
            req.compute_weight_version_spans(current_version="v2", num_output_tokens=4),
            [WeightVersionSpan(version="v2", start=0, end=4)],
        )

    def test_version_returning_after_tokens_keeps_separate_spans(self):
        """A version that comes back after another one sampled tokens gets its own span."""
        req = _ReqStub(2)
        req.record_weight_version_change(old_version="v1")
        req.output_ids.extend([0] * 2)
        req.record_weight_version_change(old_version="v2")
        req.output_ids.extend([0] * 2)
        self.assertEqual(
            req.compute_weight_version_spans(current_version="v1", num_output_tokens=6),
            [
                WeightVersionSpan(version="v1", start=0, end=2),
                WeightVersionSpan(version="v2", start=2, end=4),
                WeightVersionSpan(version="v1", start=4, end=6),
            ],
        )

    def test_spans_are_never_empty_even_when_everything_is_clamped_away(self):
        """add_weight_versions_to_meta_info reads the newest span by index, so an empty list would crash it."""
        req = _ReqStub(3)
        req.record_weight_version_change(old_version="v1")
        req.record_weight_version_change(old_version="v2")

        for current_version in ("v1", "v3"):
            self.assertTrue(
                req.compute_weight_version_spans(
                    current_version=current_version, num_output_tokens=0
                )
            )
        self.assertTrue(
            _ReqStub(0).compute_weight_version_spans(
                current_version="v1", num_output_tokens=0
            )
        )

    def test_spans_satisfy_the_contract_for_random_event_sequences(self):
        """Randomized event sequences always yield ordered, contiguous, non-duplicated spans."""
        rng = random.Random(0)
        versions = ["v0", "v1", "v2"]
        for _ in range(300):
            counts = sorted(rng.randint(1, 8) for _ in range(rng.randint(0, 5)))
            events = [
                WeightVersionEvent(
                    old_version=rng.choice(versions), num_output_tokens=count
                )
                for count in counts
            ]
            current_version = rng.choice(versions)
            num_output_tokens = rng.randint(0, 10)
            spans = compute_weight_version_spans(
                events,
                current_version=current_version,
                num_output_tokens=num_output_tokens,
            )

            self.assertEqual(
                spans,
                _expected_spans(events, current_version, num_output_tokens),
            )
            self.assertTrue(spans)
            self.assertEqual(spans[0].start, 0)
            self.assertEqual(spans[-1].end, num_output_tokens)
            for previous, current in zip(spans, spans[1:]):
                self.assertEqual(previous.end, current.start)
                self.assertNotEqual(previous.version, current.version)
            if num_output_tokens == 0:
                self.assertEqual(len(spans), 1)
                self.assertEqual(spans[0].end, 0)
            else:
                for span in spans:
                    self.assertLess(span.start, span.end)


class _ServingStub:
    def __init__(self, weight_version):
        self.weight_version = weight_version


class _ContextStub:
    def __init__(self, serving: _ServingStub):
        self.serving = serving

    def override(self, source, **fields):
        self.serving.weight_version = fields["weight_version"]


class TestSchedulerRecordWeightVersionChange(CustomTestCase):
    def _scheduler(self, version, running=(), waiting=(), chunked=None):
        scheduler = Scheduler.__new__(Scheduler)
        empty_request_lists(scheduler)
        move(running, scheduler.running_reqs)
        scheduler.waiting_queue = list(waiting)
        if chunked is not None:
            move([chunked], scheduler.chunked_reqs)
        scheduler.serving = _ServingStub(version)
        for name, value in (
            ("get_serving", scheduler.serving),
            ("get_context", _ContextStub(scheduler.serving)),
        ):
            patcher = patch(f"sglang.srt.managers.scheduler.{name}", return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        return scheduler

    def test_records_on_every_request_list(self):
        """A version change records an event on every live request holding output
        tokens, whichever list holds it."""
        running_req = _ReqStub(3)
        waiting_req = _ReqStub(5)
        chunked_req = _ReqStub(2)
        grammar_req = _ReqStub(4)
        sending_req = _ReqStub(6)
        scheduler = self._scheduler(
            "v1", [running_req], [waiting_req], chunked=chunked_req
        )
        move([grammar_req], scheduler.grammar_manager.grammar_queue)
        move([sending_req], scheduler.disagg_prefill_transfer_queue)

        Scheduler.record_weight_version_change(scheduler, new_version="v2")

        self.assertEqual(scheduler.serving.weight_version, "v2")
        for req, output_len in (
            (running_req, 3),
            (waiting_req, 5),
            (chunked_req, 2),
            (grammar_req, 4),
            (sending_req, 6),
        ):
            self.assertEqual(len(req.weight_version_events), 1)
            self.assertEqual(req.weight_version_events[0].old_version, "v1")
            self.assertEqual(req.weight_version_events[0].num_output_tokens, output_len)

    def test_same_version_is_a_noop(self):
        """Re-announcing the current version must not record events."""
        req = _ReqStub(3)
        scheduler = self._scheduler("v1", [req])

        Scheduler.record_weight_version_change(scheduler, new_version="v1")

        self.assertEqual(scheduler.serving.weight_version, "v1")
        self.assertEqual(req.weight_version_events, [])


class TestRecordWeightVersionEvents(CustomTestCase):
    def test_records_only_for_requests_that_have_output(self):
        """Requests without output tokens are skipped without stopping the sweep."""
        empty_req = _ReqStub(0)
        started_req = _ReqStub(4)

        num_recorded = record_weight_version_events(
            [empty_req, started_req, _ReqStub(2)], old_version="v1"
        )

        self.assertEqual(num_recorded, 2)
        self.assertEqual(empty_req.weight_version_events, [])
        self.assertEqual(len(started_req.weight_version_events), 1)
        self.assertEqual(started_req.weight_version_events[0].old_version, "v1")
        self.assertEqual(started_req.weight_version_events[0].num_output_tokens, 4)


class TestTruncateWeightVersionEvents(CustomTestCase):
    def test_events_within_the_kept_prefix_are_preserved(self):
        """Events entirely inside the streamed prefix survive a retract untouched."""
        events = [WeightVersionEvent(old_version="v1", num_output_tokens=3)]
        self.assertEqual(
            truncate_weight_version_events(events, num_kept_tokens=5), events
        )

    def test_events_beyond_the_kept_prefix_are_clamped(self):
        """An event past the streamed prefix is clamped so re-generated tokens forget it."""
        events = [
            WeightVersionEvent(old_version="v1", num_output_tokens=3),
            WeightVersionEvent(old_version="v2", num_output_tokens=9),
        ]
        self.assertEqual(
            truncate_weight_version_events(events, num_kept_tokens=5),
            [
                WeightVersionEvent(old_version="v1", num_output_tokens=3),
                WeightVersionEvent(old_version="v2", num_output_tokens=5),
            ],
        )

    def test_zero_kept_tokens_drops_all_events(self):
        """With nothing streamed yet the whole history is discarded, as before the fix."""
        events = [WeightVersionEvent(old_version="v1", num_output_tokens=3)]
        self.assertEqual(truncate_weight_version_events(events, num_kept_tokens=0), [])


class TestSpanlessAbortPaths(CustomTestCase):
    def test_priority_disabled_rejection_attaches_spans(self):
        """The pre-scheduler priority rejection reports spans like every other abort."""
        req = _ReqStub(0)
        req.rid = "r0"
        req.priority = 5
        req.time_stats = SimpleNamespace(
            trace_ctx=SimpleNamespace(abort=lambda abort_info: None)
        )
        req.finished_reason = None
        req.finish_outside_step = lambda reason: None
        req.kv = SimpleNamespace(
            holds_kv=False, holds_mamba=False, retraction_backup=None
        )
        sent = []
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.enable_priority_scheduling = False
        scheduler.abort_on_priority_when_disabled = True
        scheduler.send_abort_output = lambda obj, req_arg: sent.append(obj)
        scheduler.tree_cache = scheduler.beam_coordinator = MagicMock()
        scheduler.output_streamer = MagicMock()
        scheduler.hisparse_coordinator = None
        scheduler.sampling_params_pool = idle_sampling_params_pool()
        scheduler.init_request_retirer()

        with patch(
            "sglang.srt.managers.utils.get_serving",
            return_value=SimpleNamespace(weight_version="v1"),
        ):
            accepted = Scheduler._set_or_validate_priority(scheduler, req)

        self.assertFalse(accepted)
        self.assertEqual(
            sent[0].weight_versions, [WeightVersionSpan(version="v1", start=0, end=0)]
        )


class TestMakeAbortReq(CustomTestCase):
    def test_abort_req_carries_spans_clamped_to_sampled_tokens(self):
        """An aborted request reports the versions that sampled the tokens it produced."""
        req = _ReqStub(4)
        req.rid = "r0"
        req.weight_version_events.append(
            WeightVersionEvent(old_version="v1", num_output_tokens=3)
        )
        with patch(
            "sglang.srt.managers.utils.get_serving",
            return_value=SimpleNamespace(weight_version="v2"),
        ):
            abort_req = make_abort_req(req)

        self.assertIsInstance(abort_req, AbortReq)
        self.assertEqual(abort_req.rid, "r0")
        self.assertEqual(
            abort_req.weight_versions,
            [
                WeightVersionSpan(version="v1", start=0, end=3),
                WeightVersionSpan(version="v2", start=3, end=4),
            ],
        )


class TestBuildEndpointWeightVersionMetadata(CustomTestCase):
    def test_metadata_projects_only_the_weight_fields(self):
        """Endpoint metadata exposes the version fields and nothing else from meta_info."""
        spans = [
            {"version": "v1", "start": 0, "end": 3},
            {"version": "v2", "start": 3, "end": 7},
        ]
        metadata = build_endpoint_weight_version_metadata(
            {
                "weight_version": "v2",
                "weight_versions": spans,
                "id": "r0",
                "completion_tokens": 7,
            }
        )
        self.assertEqual(metadata, {"weight_version": "v2", "weight_versions": spans})


class TestWeightVersionSpansToJson(CustomTestCase):
    def test_ends_are_clamped_to_the_limit(self):
        """With a limit every end is capped, matching the output-span clamp."""
        spans = [
            WeightVersionSpan(version="v1", start=0, end=5),
            WeightVersionSpan(version="v2", start=5, end=9),
        ]
        self.assertEqual(
            weight_version_spans_to_json(spans, end_limit=7),
            [
                {"version": "v1", "start": 0, "end": 5},
                {"version": "v2", "start": 5, "end": 7},
            ],
        )


class TestAddWeightVersionsToMetaInfo(CustomTestCase):
    def test_meta_info_gets_dict_spans_and_legacy_field(self):
        """Spans become dicts and the legacy weight_version reports the newest span."""
        meta_info = {"weight_version": "stale"}
        add_weight_versions_to_meta_info(
            meta_info,
            [
                WeightVersionSpan(version="v1", start=0, end=3),
                WeightVersionSpan(version="v2", start=3, end=7),
            ],
            num_output_tokens=7,
        )
        self.assertEqual(
            meta_info["weight_versions"],
            [
                {"version": "v1", "start": 0, "end": 3},
                {"version": "v2", "start": 3, "end": 7},
            ],
        )
        self.assertEqual(meta_info["weight_version"], "v2")

    def test_spans_are_clamped_to_returned_tokens(self):
        """Aborts returning fewer tokens than sampled clamp spans to the visible range."""
        meta_info = {}
        add_weight_versions_to_meta_info(
            meta_info,
            [
                WeightVersionSpan(version="v1", start=0, end=3),
                WeightVersionSpan(version="v2", start=3, end=7),
            ],
            num_output_tokens=5,
        )
        self.assertEqual(
            meta_info["weight_versions"],
            [
                {"version": "v1", "start": 0, "end": 3},
                {"version": "v2", "start": 3, "end": 5},
            ],
        )
        self.assertEqual(meta_info["weight_version"], "v2")

    def test_clamp_drops_trailing_spans_and_rewrites_the_legacy_field(self):
        """Dropping invisible spans also moves the legacy version back."""
        meta_info = {}
        add_weight_versions_to_meta_info(
            meta_info,
            [
                WeightVersionSpan(version="v1", start=0, end=3),
                WeightVersionSpan(version="v2", start=3, end=7),
            ],
            num_output_tokens=3,
        )
        self.assertEqual(
            meta_info["weight_versions"], [{"version": "v1", "start": 0, "end": 3}]
        )
        self.assertEqual(meta_info["weight_version"], "v1")


if __name__ == "__main__":
    unittest.main()
