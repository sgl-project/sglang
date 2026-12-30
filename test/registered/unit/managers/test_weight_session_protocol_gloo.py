"""Actual frontend session decisions over PP2/local-DP2 CPU/Gloo workers."""

import asyncio
import datetime
import multiprocessing as mp
import sys
import tempfile
import time
import traceback
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch.distributed as dist

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, run_in_child

register_cpu_ci(est_time=18, suite="base-a-test-cpu")


def imports(root):
    sys.path.insert(0, str(Path(root) / "python"))
    from sglang.test.test_utils import maybe_stub_sgl_kernel

    maybe_stub_sgl_kernel()


def worker(rank, root, rendezvous, incoming, outgoing):
    try:
        imports(root)
        from sglang.srt.managers import io_struct as io
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.scheduler_components.pause_state import PauseState
        from sglang.srt.managers.scheduler_components.weight_updater import (
            SchedulerWeightUpdaterManager,
        )
        from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
        from sglang.srt.runtime_context import get_context, get_parallel

        dist.init_process_group(
            "gloo",
            init_method="file://" + rendezvous,
            rank=rank,
            world_size=4,
            timeout=datetime.timedelta(seconds=30),
        )
        pp_groups = [dist.new_group([d, d + 2], backend="gloo") for d in range(2)]
        stage, dp = divmod(rank, 2)
        solo = NS(cpu_group=None, device_group=None, world_size=1)
        with (
            get_context().override_server_args(pp_size=2, tp_size=2, attn_dp_size=2),
            get_parallel().override(
                pp_size=2,
                pp_rank=stage,
                tp_rank=dp,
                tp_size=2,
                attn_dp_rank=dp,
                attn_tp_rank=0,
                attn_cp_rank=0,
                attn_dp_enabled=True,
                enable_dp_attention_local_control_broadcast=True,
                attn_tp_size=1,
                attn_cp_size=1,
                num_dp_ranks=2,
                tp_group=NS(cpu_group=None, world_size=2),
                attn_tp_group=solo,
                attn_cp_group=solo,
            ),
        ):
            counts = {"restores": 0, "closes": 0}
            scenario = ""

            def restore():
                counts["restores"] += 1

            def close(**kwargs):
                counts["closes"] += 1

            updater = NS(
                load_rejection=lambda op: None,
                begin_weight_update=restore,
                end_weight_update=close,
            )
            runner = NS(device="cpu", weight_updater=updater)
            s = SchedulerPPMixin()
            s.mm_feature_receive_budget = None
            s.request_receiver = NS(
                send_pp_reqs=lambda reqs: s._pp_send_pyobj_to_next_stage(
                    reqs, async_send=True
                )
            )
            s.process_input_requests = Scheduler.process_input_requests.__get__(s)
            s._process_input_request = Scheduler._process_input_request.__get__(s)
            s._flush_linker_ingress_batch = (
                Scheduler._flush_linker_ingress_batch.__get__(s)
            )
            s._tokenized_requests = Scheduler._tokenized_requests
            s.kv_release_gate = None
            s.pp_group = NS(
                world_size=2,
                cpu_group=pp_groups[dp],
                is_first_rank=stage == 0,
                is_last_rank=stage == 1,
            )
            s.world_group = NS(cpu_group=dist.group.WORLD)
            s.tp_group = s.attn_tp_group = s.attn_cp_group = solo
            s.pause_state = PauseState()
            s.scheduler_stage_metrics = None
            s.session_controller = NS(maybe_reap=lambda now: None)
            s.flush_wrapper = s.checkpoint_manager = NS(check_pending=lambda: None)
            s.external_corpus_manager = s.rust_server = None
            s.enable_unified_cache_external_linker = False
            s._pp_reqs_awaiting_verdict = ()
            s._pp_verdict_send_work = []
            s.wait_for_launched_forward = lambda: None
            s.record_weight_version_change = lambda new_version: None
            s.send_control_output = lambda output, request: outgoing.put(
                {"kind": "reply", "rank": rank, "output": output}
            )
            m = s.weight_updater = SchedulerWeightUpdaterManager(
                tp_worker=NS(
                    model_runner=runner,
                    weight_update_runners=lambda: [("target", runner)],
                ),
                spec_worker=None,
                memory_saver_adapter=None,
                flush_cache=lambda **kwargs: True,
                is_fully_idle=lambda **kwargs: (
                    not (rank == 3 and scenario in ("busy-begin", "busy-end"))
                ),
                scheduler=s,
            )
            s._request_dispatcher = lambda req: (
                m.begin_weight_update(req)
                if isinstance(req, io.BeginWeightUpdateReqInput)
                else m.end_weight_update(req)
            )
            outgoing.put({"kind": "ready", "rank": rank})
            while True:
                scenario, request = incoming.get(timeout=45)
                if scenario == "stop":
                    break
                if stage == 0:
                    for w in s._pp_send_reqs_to_next_stage([request]):
                        w.work.wait()
                    requests = [request]
                else:
                    requests = s._pp_recv_pyobj_from_prev_stage()
                s.process_input_requests(m.take_held_control_requests(requests))
                deadline = time.monotonic() + 15
                while True:
                    s._pp_answer_verdict_requests()
                    prepared = m._prepared_session_control
                    protocol = s._pp_weight_session
                    pending = m._pending_session_control
                    done = protocol is None and (
                        pending is None
                        or (
                            getattr(request, "phase", "execute") == "prepare"
                            and prepared is not None
                        )
                    )
                    if done:
                        break
                    if time.monotonic() > deadline:
                        raise TimeoutError("session never completed")
                    time.sleep(0.001)
                outgoing.put(
                    {
                        "kind": "state",
                        "rank": rank,
                        "session": m._session is not None,
                        "prepared": getattr(m, "_prepared_session_control", None)
                        is not None,
                        **counts,
                    }
                )
    except Exception:
        outgoing.put({"kind": "error", "rank": rank, "error": traceback.format_exc()})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def exercise(root):
    root = Path(root).resolve()
    imports(root)
    import torch

    # Import scheduler/platform dependencies before forking so workers do not
    # initialize platform runtimes with inherited background threads.
    from sglang.srt.managers import scheduler as scheduler_module
    from sglang.srt.managers.io_struct import (
        BeginWeightUpdateReqInput,
        EndWeightUpdateReqInput,
    )
    from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
    from sglang.srt.runtime_context import get_context, get_parallel
    from sglang.srt.utils.aio_rwlock import RWLock

    torch.set_num_threads(1)
    _ = scheduler_module.Scheduler
    ctx = mp.get_context("fork")
    queues = [ctx.Queue() for _ in range(4)]
    out = ctx.Queue()
    rows = []

    def receive():
        item = out.get(timeout=45)
        if item["kind"] == "error":
            raise RuntimeError(item["error"])
        return item

    with tempfile.TemporaryDirectory() as tmp:
        ps = [
            ctx.Process(
                target=run_in_child,
                args=(worker, r, str(root), str(Path(tmp) / "rdzv"), queues[r], out),
            )
            for r in range(4)
        ]
        try:
            for p in ps:
                p.start()
            assert all(receive()["kind"] == "ready" for _ in ps)
            scenario = ""

            async def communicate(req):
                for q in queues:
                    q.put((scenario, req))
                messages = [receive() for _ in range(6)]
                replies = [x["output"] for x in messages if x["kind"] == "reply"]
                states = sorted(
                    [x for x in messages if x["kind"] == "state"],
                    key=lambda x: x["rank"],
                )
                assert len(replies) == 2 and len(states) == 4, messages
                rows.append(
                    {
                        "scenario": scenario,
                        "phase": getattr(req, "phase", "execute"),
                        "states": states,
                    }
                )
                return replies

            async def exercise():
                nonlocal scenario
                manager = TokenizerControlMixin()
                manager.auto_create_handle_loop = lambda: None
                manager.is_pause_cond = asyncio.Condition()
                manager.is_pause = False
                manager.model_update_lock = RWLock()
                manager.begin_weight_update_communicator = (
                    manager.end_weight_update_communicator
                ) = communicate
                scenario = "busy-begin"
                result = await manager.begin_weight_update(BeginWeightUpdateReqInput())
                assert not result[0], result
                assert all(
                    not x["session"] and x["restores"] == 0 and not x["prepared"]
                    for x in rows[-1]["states"]
                ), rows
                scenario = "retry-begin"
                assert (await manager.begin_weight_update(BeginWeightUpdateReqInput()))[
                    0
                ]
                assert all(
                    x["session"] and x["restores"] == 1 for x in rows[-1]["states"]
                )
                scenario = "busy-end"
                result = await manager.end_weight_update(EndWeightUpdateReqInput())
                assert not result[0]
                assert all(
                    x["session"] and x["closes"] == 0 and not x["prepared"]
                    for x in rows[-1]["states"]
                ), rows
                scenario = "retry-end"
                assert (await manager.end_weight_update(EndWeightUpdateReqInput()))[0]
                assert all(
                    not x["session"] and x["closes"] == 1 for x in rows[-1]["states"]
                )
                for row in rows:
                    if row["phase"] == "prepare":
                        expected = (
                            0 if row["scenario"] in ("busy-begin", "retry-begin") else 1
                        )
                        assert all(x["restores"] == expected for x in row["states"]), (
                            row
                        )
                        assert all(x["closes"] == 0 for x in row["states"]), row

            with (
                get_context().override_server_args(
                    pp_size=2, tp_size=2, attn_dp_size=2
                ),
                get_parallel().override(
                    num_dp_ranks=2,
                    pp_size=2,
                    attn_dp_enabled=True,
                    enable_dp_attention_local_control_broadcast=True,
                ),
            ):
                asyncio.run(exercise())
            for q in queues:
                q.put(("stop", None))
            for p in ps:
                p.join(timeout=10)
                assert p.exitcode == 0, p.exitcode
        finally:
            for p in ps:
                if p.is_alive():
                    p.terminate()
                p.join(timeout=2)
    return rows


class TestWeightSessionProtocolGloo(CustomTestCase):
    def test_late_shard_refusal_preserves_begin_and_end_retries(self):
        """PP2/local-DP2 must prepare every stage of both shards before
        unpacking or closing; a refused round leaves all four retryable."""
        exercise(Path(__file__).resolve().parents[4])


if __name__ == "__main__":
    unittest.main()
