from types import SimpleNamespace

import pytest

from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
    SharedReadEnds,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.shared_read_event import (
    maybe_publish_prefill_shared_read_done,
)
from sglang.srt.runtime_context import get_context, get_memory
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_registry import CustomSpecAlgo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase


@pytest.fixture(autouse=True)
def _published_server_args():
    with get_context().override_server_args():
        yield


register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _Event:
    def __init__(self):
        self.recorded = False

    def record(self):
        self.recorded = True


def _model_runner(
    *,
    spec_algorithm=SpeculativeAlgorithm.NONE,
    compliant=True,
    declared=None,
    offload_fenced=False,
    canary_manager=None,
):
    if declared is None:
        declared = SharedReadEnds.PRE_REPLAY if compliant else SharedReadEnds.UNKNOWN
    attn_backend = AttentionBackend()
    attn_backend.shared_read_ends = lambda _forward_mode: declared
    runner = SimpleNamespace(
        spec_algorithm=spec_algorithm,
        attn_backend=attn_backend,
        shared_read_done_event=None,
        kv_offload_fenced_on_forward_stream=offload_fenced,
        canary_manager=canary_manager,
    )
    return runner


_DEVICE_MODULE = SimpleNamespace(Event=_Event)


def _batch(mode=ForwardMode.EXTEND):
    return SimpleNamespace(forward_mode=mode)


def _prepare_and_publish(runner, batch, *, device_module=_DEVICE_MODULE, **kwargs):
    shared_read_ends = runner.attn_backend.resolve_prefill_shared_read_ends(batch)
    maybe_publish_prefill_shared_read_done(
        runner, shared_read_ends, device_module, **kwargs
    )


class _Canary:
    """The canary manager's fence surface: what it resolved, in order with the
    event."""

    def __init__(self, order, *, reads_later=False):
        self.order = order
        self.resolved = []
        self.reads_later = reads_later

    def resolve(self, batch):
        self.order.append("resolve")
        self.resolved.append(batch)

    @property
    def shared_reads_done(self):
        return bool(self.resolved) and not self.reads_later


@pytest.mark.parametrize(
    "memory",
    [
        {"enable_hierarchical_cache": True},
        {"hicache_storage_backend": "mooncake"},
        {"enable_lmcache": True},
    ],
)
def test_kv_offload_keeps_the_coarse_barrier(memory):
    runner = _model_runner()
    with get_memory().override(**memory):
        _prepare_and_publish(runner, _batch())
    assert runner.shared_read_done_event is None


@pytest.mark.parametrize(
    "memory",
    [
        {"enable_hierarchical_cache": True},
        {"enable_hierarchical_cache": True, "hicache_storage_backend": "mooncake"},
    ],
)
def test_fenced_kv_offload_publishes(memory):
    runner = _model_runner(offload_fenced=True)
    with get_memory().override(**memory):
        _prepare_and_publish(runner, _batch())
    published = runner.shared_read_done_event
    assert isinstance(published, _Event) and published.recorded


def test_kv_canary_resolves_before_the_read_done_event():
    """The KV canary reads the request and window tables when it resolves a
    forward; the event must follow that resolve, of the batch the forward runs,
    or the scheduler may rewrite a row the canary has yet to read."""
    order = []
    canary = _Canary(order)
    runner = _model_runner(canary_manager=canary)
    batch = _batch()

    class _OrderedEvent(_Event):
        def record(self):
            order.append("record")
            super().record()

    _prepare_and_publish(
        runner,
        batch,
        device_module=SimpleNamespace(Event=_OrderedEvent),
        canary_batch=batch,
    )
    assert order == ["resolve", "record"]
    assert canary.resolved == [batch]
    assert runner.shared_read_done_event.recorded


def test_kv_canary_keeps_the_coarse_barrier_when_it_cannot_resolve_first():
    """Without the forward's batch (prefill CP runs the canary on each rank's
    shard), or with a canary reader left after resolve, the barrier stays
    coarse."""
    for canary_batch, reads_later in ((None, False), (_batch(), True)):
        canary = _Canary([], reads_later=reads_later)
        runner = _model_runner(canary_manager=canary)
        _prepare_and_publish(runner, _batch(), canary_batch=canary_batch)
        assert runner.shared_read_done_event is None


def test_lmcache_keeps_the_coarse_barrier_when_hicache_is_fenced():
    runner = _model_runner(offload_fenced=True)
    with get_memory().override(enable_hierarchical_cache=True, enable_lmcache=True):
        _prepare_and_publish(runner, _batch())
    assert runner.shared_read_done_event is None


def test_gates_exclude_non_prefill_unsupported_algorithm_and_noncompliant_backend():
    with envs.SGLANG_ENABLE_PREFILL_WAR_READ_DONE.override(True):
        for runner, batch in (
            # Verify/mixed/decode publish through the decode graph runner.
            (_model_runner(), _batch(ForwardMode.TARGET_VERIFY)),
            (_model_runner(), _batch(ForwardMode.MIXED)),
            (_model_runner(), _batch(ForwardMode.DECODE)),
            # The algorithm has a later prefill reader.
            (_model_runner(spec_algorithm=SpeculativeAlgorithm.EAGLE), _batch()),
            (
                _model_runner(
                    spec_algorithm=CustomSpecAlgo("TEST_PREFILL", lambda _: object)
                ),
                _batch(),
            ),
            # Backend has not declared a pre-replay prefill read end.
            (_model_runner(compliant=False), _batch()),
        ):
            _prepare_and_publish(runner, batch)
            assert runner.shared_read_done_event is None


class _TargetOnlyPrefillAlgo(CustomSpecAlgo):
    def supports_prefill_shared_read_done(self) -> bool:
        return True


class TestPrefillReadDoneCapability(CustomTestCase):
    def test_custom_algorithm_requires_explicit_opt_in(self):
        for algorithm_type, expected in (
            (CustomSpecAlgo, False),
            (_TargetOnlyPrefillAlgo, True),
        ):
            with self.subTest(algorithm_type=algorithm_type):
                algorithm = algorithm_type(
                    "TEST_PREFILL", lambda _: object, supports_overlap=True
                )
                runner = _model_runner(spec_algorithm=algorithm)
                with envs.SGLANG_ENABLE_PREFILL_WAR_READ_DONE.override(True):
                    _prepare_and_publish(runner, _batch())
                event = runner.shared_read_done_event
                self.assertEqual(event is not None, expected)
                if expected:
                    self.assertTrue(event.recorded)

    def test_opt_in_does_not_bypass_mode_backend_or_flag(self):
        algorithm = _TargetOnlyPrefillAlgo("TEST_PREFILL", lambda _: object)
        cases = [(False, ForwardMode.EXTEND, SharedReadEnds.PRE_REPLAY)]
        cases.extend(
            (True, mode, SharedReadEnds.PRE_REPLAY)
            for mode in ForwardMode
            if mode != ForwardMode.EXTEND
        )
        cases.extend(
            (True, ForwardMode.EXTEND, declared)
            for declared in SharedReadEnds
            if declared != SharedReadEnds.PRE_REPLAY
        )
        for enabled, mode, declared in cases:
            with self.subTest(enabled=enabled, mode=mode, declared=declared):
                runner = _model_runner(spec_algorithm=algorithm, declared=declared)
                with envs.SGLANG_ENABLE_PREFILL_WAR_READ_DONE.override(enabled):
                    _prepare_and_publish(runner, _batch(mode))
                self.assertIsNone(runner.shared_read_done_event)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
