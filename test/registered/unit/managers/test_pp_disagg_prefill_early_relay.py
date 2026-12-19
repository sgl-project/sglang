"""PP PD prefill: when a stage forwards an iteration's requests (SGLANG_PP_PD_EARLY_RELAY).

event_loop_pp_disagg_prefill passes host messages along the stages: the
iteration's requests and capacity digest (one untagged channel), PP0's bootstrap
consensus and transfer-release decision (one tagged channel each), the proxy
tensors and the output ring. Each channel is FIFO, so a stage reads it in the
order the previous stage wrote it.

The emulation runs the real loop, one thread per stage, over a FIFO queue per
channel and stage pair; batches, forwards and transfers are stand-ins. Stage 0's
result wait sleeps, as a pending micro-batch makes it block. It checks that every
stage sees the same messages at the same iteration with and without the early
relay, and that only the relay lets stage 1 take an iteration's requests while
stage 0 still waits on its result.
"""

import queue
import threading
import time
import unittest
from contextlib import nullcontext
from types import MethodType, SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.managers import scheduler_pp_mixin as pp_module
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_HANG_S = 20.0  # a hang guard only: a stage that waits this long is stuck
_RESULT_WAIT_S = 0.02  # stage 0's blocking wait on a pending micro-batch


class _Stop(Exception):
    pass


class _Deadlock(Exception):
    pass


class _Net:
    """FIFO channels from stage r to stage (r + 1) % pp, one per kind."""

    KINDS = ("obj", "boot", "rel", "proxy", "out")

    def __init__(self, pp):
        self.pp = pp
        self.q = {(kind, r): queue.Queue() for kind in self.KINDS for r in range(pp)}
        self.stopping = threading.Event()

    def send(self, kind, src, data):
        self.q[(kind, src)].put(data)
        return []

    def recv(self, kind, dst):
        src = (dst - 1) % self.pp
        t0 = time.monotonic()
        while True:
            try:
                return self.q[(kind, src)].get(timeout=0.005)
            except queue.Empty:
                if self.stopping.is_set():
                    raise _Stop()
                if time.monotonic() - t0 > _HANG_S:
                    raise _Deadlock(f"{kind} {src}->{dst}")


class _Stage:
    """The scheduler fields and calls the PD prefill loop touches, for one stage."""

    def __init__(self, net, rank, pp, depth, iters):
        self.net, self.rank, self.pp, self.depth = net, rank, pp, depth
        self.iters = iters
        self.it = -1
        self.rec = {}
        self.reqs_at = {}
        self.result_wait_end = {}
        s = SimpleNamespace()
        self.s = s
        s.pp_group = SimpleNamespace(
            is_first_rank=rank == 0, is_last_rank=rank == pp - 1, cpu_group=None
        )
        s.pp_comm_stream_ctx = nullcontext()
        s.pp_send_done_event = None
        s._pp_capacity_digest = None
        s._pp_capacity_send_work = []
        s._pp_reqs_awaiting_verdict = ()
        s.disagg_prefill_transfer_queue = []
        s.disagg_pp_send_on_transfer_info = False
        s.enable_staging = False
        s.enable_unified_cache_external_linker = False
        s.chunked_req = None
        s.pause_state = SimpleNamespace(may_launch=lambda: True)
        s.invariant_checker = SimpleNamespace(run=lambda phase, batch: None)
        s.dp_attn_adapter = SimpleNamespace(maybe_prepare_mlp_sync_batch=lambda b: b)
        s.forward_ct = 0
        for name in (
            "event_loop_pp_disagg_prefill",
            "_pp_pd_resolve_prefill_gates",
            "_pp_pd_log_parked_sends",
            "_pp_commit_comm_work",
            "_pp_check_capacity_digest",
            "_pp_send_capacity_digest",
            "_pp_answer_verdict_requests",
        ):
            setattr(s, name, MethodType(getattr(SchedulerPPMixin, name), s))
        for name in (
            "init_pp_loop_state",
            "increment_scheduler_iterations",
            "_pp_mark_capacity_digest",
            "_pp_ingest_requests",
            "_pp_send_reqs_to_next_stage",
            "_pp_send_pyobj_to_next_stage",
            "_pp_recv_pyobj_from_prev_stage",
            "process_bootstrapped_queue",
            "_pp_recv_proxy_tensors",
            "_pp_send_proxy_to_next_stage",
            "_pp_commit_send_output_work_and_preprocess_output_tensors",
            "_pp_launch_batch",
            "process_disagg_prefill_transfer_queue",
            "get_new_batch_prefill",
        ):
            setattr(s, name, getattr(self, name))
        for name in (
            "process_pending_chunked_abort",
            "_process_hicache_events",
            "_pp_commit_proxy_send_work",
            "_pp_apply_war_barrier",
            "_pp_finish_flush",
            "_pp_finish_checkpoint",
            "on_idle",
        ):
            setattr(s, name, lambda: None)
        s._pp_pd_early_send_enabled = lambda: False
        s.pace_decode_readiness = lambda batch: None
        s.process_prefill_chunk = lambda **kwargs: None
        s._pp_process_batch_result = lambda batch, result: None

    def record(self, key, value):
        self.rec.setdefault(self.it, {})[key] = value

    # --- loop calls
    def init_pp_loop_state(self):
        s = self.s
        s.pp_loop_size = self.pp + self.depth
        s.mbs = [None] * s.pp_loop_size
        s.last_mbs = [None] * s.pp_loop_size
        s.running_mbs = [
            SimpleNamespace(batch_is_full=False) for _ in range(s.pp_loop_size)
        ]
        s.mb_metadata = [None] * s.pp_loop_size
        s.pp_outputs = None
        s.last_rank_comm_queue = []
        s.send_req_work = []
        s.launch_event = None

    def increment_scheduler_iterations(self):
        self.it += 1
        if self.it >= self.iters:
            raise _Stop()

    def _pp_mark_capacity_digest(self):
        # Every stage made the same capacity decisions by this iteration.
        self.s._pp_capacity_digest = f"digest{self.it + 1}"

    def _pp_ingest_requests(self):
        if self.rank == 0:
            reqs = [f"req{self.it}"] if self.it % 3 else []
        else:
            reqs = self.net.recv("obj", self.rank)
            assert isinstance(reqs, list), reqs
            assert all(str(r).startswith("req") for r in reqs), reqs
        self.reqs_at[self.it] = time.monotonic()
        self.record("reqs", list(reqs))
        return reqs

    def _pp_send_reqs_to_next_stage(self, recv_reqs):
        return self.net.send("obj", self.rank, list(recv_reqs))

    def _pp_send_pyobj_to_next_stage(self, data, async_send=False, tag=0):
        assert tag == 0
        return self.net.send("obj", self.rank, data)

    def _pp_recv_pyobj_from_prev_stage(self, tag=0):
        assert tag == 0
        data = self.net.recv("obj", self.rank)
        # Only the capacity digest arrives on this path here.
        assert isinstance(data, list) and str(data[0]).startswith("digest"), data
        self.record("digest", data[0])
        return data

    def _sync(self, kind, payload):
        """pp_sync_polls: PP0's payload, forwarded down the stages."""
        if self.rank > 0:
            payload = self.net.recv(kind, self.rank)
        if self.rank + 1 < self.pp:
            self.net.send(kind, self.rank, payload)
        self.record(kind, payload)

    def process_bootstrapped_queue(self):
        self._sync("boot", f"boot{self.it}")

    def process_disagg_prefill_transfer_queue(self):
        self._sync("rel", f"rel{self.it}")

    def get_new_batch_prefill(self, running_batch):
        batch = SimpleNamespace(name=f"b{self.it}") if self.it % 5 != 4 else None
        return SimpleNamespace(batch_to_run=batch, running_batch=running_batch)

    def _pp_recv_proxy_tensors(self):
        if self.rank == 0:
            return None
        name = self.net.recv("proxy", self.rank)
        self.record("proxy", name)
        return name

    def _pp_send_proxy_to_next_stage(self, result):
        self.net.send("proxy", self.rank, result.batch.name)

    def _pp_commit_send_output_work_and_preprocess_output_tensors(
        self, next_first_rank_mb_id, next_mb_id
    ):
        # The output ring: the last stage starts it, the others pass on what they
        # got one iteration before; even stages send first.
        s, out = self.s, {}

        def send():
            if s.pp_group.is_last_rank:
                target = s.mbs[next_first_rank_mb_id]
                if target is not None:
                    self.net.send("out", self.rank, target.name)
            elif s.pp_outputs:
                self.net.send("out", self.rank, s.pp_outputs)

        def recv():
            if s.mbs[next_mb_id] is not None:
                out["v"] = self.net.recv("out", self.rank)

        if self.rank % 2 == 0:
            send()
            recv()
        else:
            recv()
            send()
        it = self.it

        def synchronize():
            if self.rank == 0:
                time.sleep(_RESULT_WAIT_S)
                self.result_wait_end[it] = time.monotonic()

        return out.get("v"), None, SimpleNamespace(synchronize=synchronize)

    def _pp_launch_batch(self, mb_id, batch, proxy, mb_metadata, comm_queue):
        return SimpleNamespace(batch=batch), None


def _run(pp, depth, relay, iters):
    net = _Net(pp)
    stages = [_Stage(net, r, pp, depth, iters) for r in range(pp)]
    errors = []

    def body(stage):
        try:
            stage.s.event_loop_pp_disagg_prefill()
        except _Stop:
            pass
        except BaseException as e:  # noqa: BLE001
            errors.append((stage.rank, repr(e)))
        finally:
            net.stopping.set()

    def all_gather_object(votes, mine, group):
        # Every stage runs with the same settings.
        votes[:] = [mine] * len(votes)

    # Each stage thread sees its own place in the pipeline.
    parallels = {
        f"stage{r}": SimpleNamespace(
            pp_size=pp,
            pp_rank=r,
            pp_async_batch_depth=depth,
            attn_tp_rank=0,
            attn_cp_rank=0,
        )
        for r in range(pp)
    }
    with (
        envs.SGLANG_PP_PD_EARLY_RELAY.override(relay),
        envs.SGLANG_PP_PD_SEND_ON_TRANSFER_INFO.override(False),
        patch.object(
            pp_module,
            "get_parallel",
            side_effect=lambda: parallels[threading.current_thread().name],
        ),
        patch.object(
            pp_module.torch.distributed,
            "all_gather_object",
            side_effect=all_gather_object,
        ),
    ):
        threads = [
            threading.Thread(target=body, args=(st,), name=f"stage{st.rank}")
            for st in stages
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=2 * _HANG_S)
    return stages, errors


class TestPPDisaggPrefillEarlyRelay(CustomTestCase):
    PP, DEPTH = 4, 1

    def _records(self, stages, upto):
        for st in stages:
            for i in range(upto):
                rec = st.rec.get(i, {})
                for key in ("reqs", "boot", "rel"):
                    self.assertIn(key, rec, (st.rank, i, key))
        return {st.rank: {i: st.rec[i] for i in range(upto)} for st in stages}

    def test_same_messages_at_the_same_iteration(self):
        loop = self.PP + self.DEPTH
        iters = 6 * loop + 12
        upto = iters - 2 * (self.PP + loop) - 2
        base, err0 = _run(self.PP, self.DEPTH, False, iters)
        early, err1 = _run(self.PP, self.DEPTH, True, iters)
        self.assertEqual(err0, [])
        self.assertEqual(err1, [])
        a = self._records(base, upto)
        self.assertEqual(a, self._records(early, upto))
        for i in range(upto):
            for key in ("reqs", "boot", "rel"):
                seen = [a[r][i][key] for r in range(self.PP)]
                self.assertTrue(all(x == seen[0] for x in seen), (i, key, seen))
            # Later stages check the digest that rides right after the requests.
            for r in range(1, self.PP):
                self.assertEqual(a[r][i]["digest"], f"digest{i + 1}")

    def test_only_the_relay_lets_stage_1_start_before_stage_0_waited(self):
        iters = 40
        for relay in (False, True):
            stages, errors = _run(self.PP, self.DEPTH, relay, iters)
            self.assertEqual(errors, [])
            first, second = stages[0], stages[1]
            waited = [
                i
                for i in first.result_wait_end
                if i in second.reqs_at and i < iters - self.PP
            ]
            self.assertGreater(len(waited), 10)
            ahead = sum(second.reqs_at[i] < first.result_wait_end[i] for i in waited)
            if relay:
                # Stage 1 blocks only on stage 0's earlier sends; a thread the
                # host deschedules for the whole wait may still miss one.
                self.assertGreaterEqual(ahead, 0.9 * len(waited), relay)
            else:
                # Stage 0 sends them only after its result wait.
                self.assertEqual(ahead, 0, relay)


if __name__ == "__main__":
    unittest.main()
