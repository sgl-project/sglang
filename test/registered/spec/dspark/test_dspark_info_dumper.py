import unittest

import torch

from sglang.srt.managers.io_struct import (
    GetInternalStateReqOutput,
    PickleWrapper,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.speculative.dspark_components.dspark_observability import (
    DecodeStepObservation,
    DsparkInfoDumper,
)
from sglang.srt.utils.msgspec_utils import msgspec_to_builtins
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_dumper(components, **kwargs):
    clock = FakeClock()
    dumper = DsparkInfoDumper(
        components=set(components),
        gamma=5,
        verify_num_draft_tokens=6,
        attn_tp_rank=0,
        device=torch.device("cpu"),
        mode_value="static",
        clock=clock,
        **kwargs,
    )
    return dumper, clock


def make_obs(
    *,
    forward_ct,
    bs=4,
    num_verify_tokens=24,
    predicted_step_ms=None,
    predicted_theta=None,
):
    return DecodeStepObservation(
        forward_ct=forward_ct,
        bs=bs,
        mode="static",
        budget=100,
        lag_steps=0,
        num_verify_tokens=num_verify_tokens,
        verify_tokens_local=num_verify_tokens,
        verify_tokens_dp_synced=num_verify_tokens,
        verify_tokens_graph_key=num_verify_tokens,
        predicted_step_ms=predicted_step_ms,
        predicted_theta=predicted_theta,
        verify_lens=torch.full((bs,), 6, dtype=torch.int32),
        confidence=torch.full((bs, 5), 0.9),
        req_pool_indices=torch.arange(bs, dtype=torch.int64),
        prefix_lens=torch.full((bs,), 128, dtype=torch.int64),
        draft_tokens=torch.zeros((bs, 5), dtype=torch.int64),
        bonus_tokens=torch.zeros((bs,), dtype=torch.int64),
        num_correct_drafts=torch.full((bs,), 3, dtype=torch.int32),
        cap_trim_lens=torch.zeros((bs,), dtype=torch.int32),
        accept_lens=torch.full((bs,), 4, dtype=torch.int32),
        rids=[f"r{i}" for i in range(bs)],
    )


class TestCoreAndCpuTiming(CustomTestCase):
    def test_step_cpu_ms_is_attributed_to_the_step_it_measures(self):
        dumper, clock = make_dumper({"core", "step_cpu_time"})
        dumper.observe_decode_step(make_obs(forward_ct=1))
        clock.advance(0.02)
        dumper.observe_decode_step(make_obs(forward_ct=2))
        records = dumper.dump()["records"]
        first = next(r for r in records if r["forward_ct"] == 1)
        second = next(r for r in records if r["forward_ct"] == 2)
        self.assertNotIn("step_cpu_ms", first)
        self.assertAlmostEqual(second["step_cpu_ms"], 20.0, places=3)

    def test_ring_buffer_evicts_oldest(self):
        dumper, clock = make_dumper({"core"}, max_records=3)
        for forward_ct in range(1, 8):
            dumper.observe_decode_step(make_obs(forward_ct=forward_ct))
            clock.advance(0.01)
        records = dumper.dump()["records"]
        self.assertEqual([r["forward_ct"] for r in records], [5, 6, 7])


class TestDumpCrossesMsgpackIpc(CustomTestCase):
    """Guard the DSpark -> GetInternalStateReqOutput serialization contract.

    `Scheduler.get_internal_state` stores `draft_worker.dump_info_records()` under
    `internal_state["dspark_info_record"]`, then ships the struct over the strict
    msgpack IPC path (issue #29465). That path has no PickleWrapper fallback: any
    value that is not msgpack-native (a numpy scalar, a torch tensor, an
    un-converted `msgspec.Struct`) raises at encode time. The dumper's own tests
    assert record *values* -- and `assertEqual(np.int64(3), 3)` passes -- so a
    scalar that silently became numpy would escape them but fail this round-trip.
    """

    def _real_dump(self):
        dumper, clock = make_dumper({"core"})
        dumper.observe_decode_step(make_obs(forward_ct=1))
        clock.advance(0.01)
        dumper.observe_decode_step(make_obs(forward_ct=2))
        dumped = dumper.dump()
        # DsparkObservability.dump_info_records appends this float onto the raw
        # dumper output before the scheduler reads it; mirror the full payload.
        dumped["simulate_acc_len"] = 4.0
        return dumped

    def test_real_dump_output_round_trips_natively(self):
        internal_state = msgspec_to_builtins(
            {"dspark_info_record": self._real_dump(), "max_running_requests": 256}
        )
        output = GetInternalStateReqOutput(internal_state=internal_state)

        decoded = msgpack_decode(msgpack_encode(output))
        self.assertNotIsInstance(decoded, PickleWrapper)
        self.assertEqual(decoded, output)


if __name__ == "__main__":
    unittest.main()
