"""Request migration between decode engines (srt/disaggregation/migrate.py), without a GPU: decode engines'
schedulers as far as migration touches them. Requests, finish reasons, request lists, the retirer, the output
streamer, the reasoning-token counter, the abort, idle and role-switch paths and, behind the output socket, the
detokenizer are the engine's own; the steps that need a model (the prefill engine, the transfer commit, a decode
step) and the HTTP between two engines are stood in for by ``Engine``.
"""

import contextlib
import dataclasses
import json
import os
import threading
import time
import unittest
from array import array
from types import SimpleNamespace as NS
from unittest import mock

from sglang.srt.disaggregation import migrate, role_switch
from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.environ import envs
from sglang.srt.managers.detokenizer_manager import DetokenizerManager
from sglang.srt.managers.incremental_detokenize import DetokenizeStateTable
from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchTokenIDOutput,
    MigrateRequestsReqOutput,
    PdRoleSwitchReqInput,
    row_output_ids,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.inflight_steps import InflightSteps
from sglang.srt.managers.scheduler_components.output_streamer import (
    SchedulerOutputStreamer,
)
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_list import (
    PD_KINDS,
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import (
    empty_request_lists,
    leaving_retirer,
    make_inflight_steps,
    release_only_retirer,
)
from sglang.test.test_utils import enter_scope, published_topology

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

VOCAB, EOS, THINK_END = 1000, 999, 500
PATIENCE = 5.0  # seconds a test waits for a thread
PROMPT = list(range(100, 110))
SCRIPT = [1, 2, 3, 4, THINK_END, 6, 7, 8, 9, 10, 11, 12, 13, 14]


class Tok:
    """A tokenizer whose text of a token depends on what stands before it (no space before the first word), as the
    incremental detokenizer's surrounding context exists for."""

    eos_token_id, additional_stop_token_ids = EOS, None

    def decode(self, ids, **kw):
        return " ".join("</s>" if t == EOS else f"w{t}" for t in ids)

    def encode(self, text, **kw):
        return [EOS if w == "</s>" else int(w[1:]) for w in text.split()]


def sampling(**kw):
    """Sampling parameters as the tokenizer manager hands them to the scheduler."""
    params = SamplingParams(**{"max_new_tokens": 12, **kw})
    params.normalize(Tok())
    return params


def request(rid, params=None, stream=True, prompt=PROMPT, **more):
    """A request as Scheduler.handle_generate_request builds it. ``more``: constructor arguments, or attributes
    the scheduler sets later (a grammar, a session, a pending abort, the tokens another engine handed over)."""
    made = {
        k: more.pop(k)
        for k in list(more)
        if k
        in (
            "return_logprob",
            "bootstrap_host",
            "bootstrap_port",
            "bootstrap_room",
            "disagg_prefill_dp_rank",
            "priority",
            "extra_key",
            "cache_salt",
            "bidir_prefix_len",
            "lora_id",
            "custom_logit_processor",
        )
    }
    req = Req(
        rid,
        "",
        array("q", prompt),
        params or sampling(),
        stream=stream,
        vocab_size=VOCAB,
        require_reasoning=True,
        http_worker_ipc="worker-3",
        **{
            "bootstrap_host": "p1",
            "bootstrap_port": 9000,
            "bootstrap_room": 77,
            **made,
        },
    )
    req.tokenizer = Tok()
    req.__dict__.update(more)
    return req


class Batch:
    """managers/schedule_batch.py ScheduleBatch as far as migration and the idle test go."""

    def __init__(self):
        self.reqs, self.batch_is_full = [], True

    def filter_batch(self, keep_indices):
        self.reqs = [self.reqs[i] for i in keep_indices]

    def is_empty(self):
        return not self.reqs


class Prealloc:
    """disaggregation/decode.py DecodePreallocQueue as far as migration and a role switch read it."""

    def __init__(self):
        self.queue = IndexedReqList(
            ListKind.PD_PREALLOC, req_of=lambda decode_req: decode_req.req
        )
        self.kv_manager = NS(
            prefill_info_table={"p1:9000": object()},
            teardown=lambda: None,
            supports_role_switch=True,
            enable_staging=False,
        )

    def request_lists(self):
        return {ListKind.PD_PREALLOC: self.queue}

    def _resolve_prefill_dp_rank(self, req):
        return 3


ENGINES, DOWN, POSTS, KEYS = (
    {},
    set(),
    [],
    [],
)  # KEYS: (endpoint, the headers a call between engines carried)
IDLE = []  # how long each relay let its target be silent


class BareScheduler(Scheduler):
    """A decode engine's scheduler without a model: ``Engine`` gives it what a hand-over reads."""

    def __init__(self):
        pass


class BareDetokenizer(DetokenizerManager):
    """The detokenizer behind the scheduler's output socket, without sockets or a model's tokenizer: ``Engine``
    gives it a table and a tokenizer of its own."""

    def __init__(self):
        pass


class PreallocQueue(DecodePreallocQueue):
    """The engine's preallocation queue as far as it names a request's prefill DP rank and builds its receiver."""

    def __init__(self, kv_manager, transfer_backend=None):
        self.kv_manager, self.transfer_backend = kv_manager, transfer_backend


class Engine:
    """A decode engine as far as migration touches it. ``s`` is a Scheduler with what migration and the output path
    use: its request lists, retirer, output streamer and reasoning-token counter. ``script[k]`` is the token the
    model gives at output position k. Behind the output socket are the engine's detokenizer and the front end's
    view of each request (``clients``), and what POST /generate streams back (``http``)."""

    def __init__(self, port, script, incremental=False, spec=False, patched=True):
        self.url, self.script, self.incremental, self.spec, self.patched = (
            f"http://127.0.0.1:{port}",
            script,
            incremental,
            spec,
            patched,
        )
        ENGINES[self.url] = self
        s = self.s = BareScheduler()
        empty_request_lists(s)
        s.server_args = NS(
            host="0.0.0.0", port=port, enable_pd_role_switch=True, url=lambda: self.url
        )
        s.running_batch, s.last_batch, s.inflight_steps, s.decode_offload_manager = (
            Batch(),
            None,
            InflightSteps(),
            None,
        )
        self.left = []
        s.spec_worker = NS(
            note_request_finished=lambda rid, natural_stop: self.left.append(
                (rid, natural_stop)
            )
        )
        s.ipc_channels = NS(send_to_detokenizer=NS(socket=object()))
        s.disagg_decode_prealloc_queue = Prealloc()
        s.disagg_decode_transfer_queue = NS(
            request_lists=lambda: {}, close=lambda: None
        )
        s.request_retirer = release_only_retirer()
        self.released, release = [], s.request_retirer.release

        def released(
            req, *, checkpoint
        ):  # what the retirer was asked to give back, and how
            self.released.append((req.rid, checkpoint))
            release(req, checkpoint=checkpoint)

        s.request_retirer.release = released
        # the reasoning-token counter reads the model's think ids; nothing else of the processor is run here
        components = dataclasses.fields(SchedulerBatchResultProcessor)
        s.batch_result_processor = SchedulerBatchResultProcessor(
            **{
                **dict.fromkeys(f.name for f in components if f.init),
                "model_config": NS(
                    think_end_ids=[THINK_END],
                    self_opened_think_start_ids=None,
                    think_end_lookahead_id=None,
                    think_start_ids=None,
                    think_implicit_end_ids=None,
                ),
            }
        )
        s.output_streamer = SchedulerOutputStreamer(
            send_to_detokenizer=NS(send_output=self.send),
            tree_cache=None,
            server_args=NS(
                enable_lmcache=False,
                enable_hierarchical_cache=False,
                enable_unified_cache_external_linker=False,
            ),
            is_generation=True,
            spec_algorithm=SpeculativeAlgorithm.DSPARK
            if spec
            else SpeculativeAlgorithm.NONE,
            skip_tokenizer_init=False,
            enable_hicache_storage=lambda: False,
        )
        # what Scheduler.is_fully_idle, abort_request and handle_pd_role_switch read
        s.request_receiver = SchedulerRequestReceiver(
            recv_from_tokenizer=None,
            recv_skipper=None,
            input_blocker=None,
            max_recv_per_poll=0,
            get_last_batch=lambda: None,
            rust_server_mode=False,
            use_multimodal_ipc=False,
        )
        (
            s.pause_state,
            s.mm_receiver,
            s.disable_radix_cache,
            s.enable_continuous_input_polling,
        ) = PauseState(), None, True, False
        s.enable_hierarchical_cache = s.enable_lmcache = (
            s.enable_unified_cache_external_linker
        ) = s.enable_hisparse = False
        s._pd_role_switch_unhealthy = s._pd_role_switch_in_progress = (
            s._event_loop_should_restart
        ) = False
        s.gc_controller, s.tp_worker, s.init_disaggregation = (
            mock.MagicMock(),
            mock.MagicMock(),
            mock.MagicMock(),
        )
        self.detokenizer = BareDetokenizer()
        self.detokenizer.detokenize_state_table = DetokenizeStateTable(capacity=1 << 16)
        (
            self.detokenizer.vocab_size,
            self.detokenizer.tokenizer,
            self.detokenizer.disable_tokenizer_batch_decode,
        ) = VOCAB, Tok(), True
        (
            self.detokenizer.is_tool_call_parser_gpt_oss,
            self.detokenizer.tool_close_token_ids,
        ) = False, ()
        self.loop, self.clients, self.http, self.recomputed, self.aborted = (
            None,
            {},
            {},
            [],
            [],
        )
        self.asked = []  # what this engine asked the prefill engine to recompute
        self.error, self.cut_after, self.aborts_after = None, None, None
        self.permits, self.parked = (
            None,
            False,
        )  # a test's gate on this engine's decode steps

    # the scheduler's output socket, and what is behind it
    def send(self, payload, *args):
        self.loop = self.loop or threading.current_thread()
        assert threading.current_thread() is self.loop, (
            "the detokenizer socket was used off the scheduler's loop thread"
        )
        if not isinstance(payload, BatchTokenIDOutput):
            return
        texts = self.detokenizer._decode_batch_token_id_output(
            payload, self.detokenizer._update_detokenize_states(payload)
        )
        for i, rid in enumerate(payload.rids):
            c = self.clients.setdefault(
                rid, NS(ids=[], text="", messages=0, stats=None, ipc=None)
            )
            ids = list(row_output_ids(payload, i))
            c.ids, c.text, c.messages, c.finish = (
                c.ids + ids,
                c.text + texts[i],
                c.messages + 1,
                payload.finished_reasons[i],
            )
            if (
                payload.request_stats is not None
                and payload.request_stats[i] is not None
            ):
                c.stats = payload.request_stats[
                    i
                ]  # TokenizerManager: ReqState.update_request_stats
            if (
                payload.detokenize_headers is not None
                and payload.detokenize_headers[i] is not None
            ):
                c.ipc = payload.detokenize_headers[i].http_worker_ipc
            c.usage = dict(
                prompt=c.stats.prompt_tokens,
                completion=payload.completion_tokens[i],
                reasoning=payload.reasoning_tokens[i],
                cached=c.stats.cached_tokens,
            )
            c.retractions = c.stats.retraction_count
            meta = {
                "id": rid,
                "finish_reason": c.finish,
                "prompt_tokens": c.usage["prompt"],
                "completion_tokens": c.usage["completion"],
                "reasoning_tokens": c.usage["reasoning"],
                "cached_tokens": c.usage["cached"],
            }
            if self.spec:
                c.verify_ct = payload.spec_verify_ct[i]
                if c.finish:  # TokenizerManager._calculate_spec_decoding_metrics
                    meta.update(
                        spec_verify_ct=c.verify_ct,
                        spec_num_correct_drafts=payload.spec_num_correct_drafts[i],
                    )
            # TokenizerManager._handle_batch_output for a streaming request: deltas, or the whole output so far
            self.http.setdefault(rid, []).append(
                {
                    "text": texts[i],
                    "meta_info": meta,
                    "output_ids": ids if self.incremental else list(c.ids),
                }
            )

    # the scheduler
    def admit(self, req):
        """Scheduler._add_request_to_queue on a decode engine, then what the prefill engine, the transfer commit
        (DecodeTransferQueue) and the prebuilt batch do to the request."""
        s = self.s
        is_rebootstrap = (
            self.patched and migrate.enabled() and migrate.resume_in(s, req)
        )
        if req.to_finish is not None:  # DecodePreallocQueue.add: refused at the door
            req.update_finish_state()
            return s.output_streamer.stream_output([req], False)
        # what the prefill engine computes: the prompt, or what a rebootstrap asks it for
        if is_rebootstrap:  # DecodePreallocQueue._submit_prefill_recompute
            self.asked.append(req.build_rebootstrap_payload())
            migrate.first_token_params(req, self.asked[-1])
        self.recomputed.append(
            len(self.asked[-1]["input_ids"])
            if is_rebootstrap
            else len(req.origin_input_ids)
        )
        # the commit keeps a rebootstrap's ids and drops the prefill engine's token, unless it has none to keep
        if not (is_rebootstrap and not migrate.takes_first_token(req)):
            req.output_ids.append(self.script[0])
            s.batch_result_processor._maybe_update_reasoning_tokens(req, self.script[0])
        req.cached_tokens = (
            self.recomputed[-1] - 1
        )  # the prefill engine's report: all but one token
        if migrate.enabled():
            migrate.clamp_cached_tokens(req)
        req.update_finish_state()
        move([req], s.running_reqs)
        s.running_batch.reqs.append(req)
        self.stream()

    def stream(self):
        """The end of SchedulerBatchResultProcessor.process_batch_result_decode: the output, then the finished go."""
        batch = self.s.running_batch
        self.s.output_streamer.stream_output(batch.reqs, False)
        for req in batch.reqs:
            if req.finished():
                self.s.request_retirer.release(req, checkpoint=False)
        batch.reqs = [req for req in batch.reqs if not req.finished()]

    def step(self):
        """One decode step and what the result processor does with it."""
        for req in self.s.running_batch.reqs:
            if req.rid in self.aborted:
                req.request_finish(
                    FINISH_ABORT()
                )  # Scheduler.abort_request on a running request
            token = self.script[len(req.output_ids) % len(self.script)]
            req.output_ids.append(token)
            req.spec_verify_ct += 1
            self.s.batch_result_processor._maybe_update_reasoning_tokens(req, [token])
            req.update_finish_state()
        self.stream()

    def ingest(self):
        """The hook after Scheduler.process_input_requests: once per loop iteration, in either role."""
        if self.s._pd_migrate_relays is not None:
            migrate.pump(self.s)

    def run(self, req, until=None):
        self.admit(req)
        while self.s.running_batch.reqs and (
            until is None or len(req.output_ids) < until
        ):
            self.step()
        return req

    @property
    def relays(self):
        """The relays of this engine's scheduler, in hand-over order."""
        held = self.s._pd_migrate_relays
        return [] if held is None else list(held.held.items())

    # the front end
    def generate(self, body):
        """POST /generate with stream=true -> the lines of its reply, the engine's loop turning in the caller's thread."""
        if self.error:
            yield (
                b"data: "
                + json.dumps({"error": {"message": self.error, "code": 400}}).encode()
            )
            return
        resume = body.get("pd_migrate_resume_ids") if self.patched else None
        adopt = body.get("pd_migrate_adopt") if self.patched else None
        if resume is not None or adopt:
            migrate.check_request(
                NS(
                    pd_migrate_resume_ids=resume,
                    pd_migrate_adopt=adopt,
                    is_single=True,
                    session_params=None,
                ),
                VOCAB,
            )
        params = SamplingParams(
            **body["sampling_params"]
        )  # the keys /generate's sampling_params takes
        params.normalize(Tok())
        req = request(
            body["rid"],
            params,
            body["stream"],
            body["input_ids"],
            bootstrap_host=body["bootstrap_host"],
            bootstrap_port=body["bootstrap_port"],
            bootstrap_room=body["bootstrap_room"],
            disagg_prefill_dp_rank=body["disagg_prefill_dp_rank"],
        )
        if resume is not None:
            req.pd_migrate_resume_ids = resume  # Scheduler.handle_generate_request
        if adopt:
            req.pd_migrate_adopt = True
        self.admit(req)
        told = 0
        while True:
            self.ingest()
            chunks = self.http.get(req.rid, [])
            for chunk in chunks[told:]:
                yield b"data: " + json.dumps(chunk).encode()
                yield b""
            told = len(chunks)
            if chunks and chunks[-1]["meta_info"]["finish_reason"]:
                break
            if self.cut_after is not None and told >= self.cut_after:
                return
            if self.aborts_after is not None and told >= self.aborts_after:
                # The request's wait in B's queue runs out (Scheduler._poll_timeout_aborts), new there or retracted:
                # the chunk of TokenizerManager._handle_abort_req, no token with it and the count as it stands.
                reason = {
                    "type": "abort",
                    "status_code": 503,
                    "message": "Request waiting timeout reached.",
                }
                meta = dict(chunks[-1]["meta_info"], finish_reason=reason)
                chunk = {"text": "", "output_ids": [], "meta_info": meta}
                yield b"data: " + json.dumps(chunk).encode()
                break
            if self.permits is not None:
                self.parked = True
                self.permits.acquire()
                self.parked = False
            self.step() if req in self.s.running_batch.reqs else time.sleep(0.001)
        yield b"data: [DONE]"

    def open(self):
        gate, self.permits = self.permits, None
        gate.release()


@contextlib.contextmanager
def post_stream(url, payload, headers, idle):
    target = url[: -len("/generate")]
    if target in DOWN:
        raise ConnectionError(f"{target} refused the connection")
    IDLE.append(idle)
    POSTS.append((target, payload))
    KEYS.append(("generate", headers))
    yield ENGINES[target].generate(payload)


def abort_remote(target, rid, headers):
    KEYS.append(("abort_request", headers))
    ENGINES[target].aborted.append(rid)


def command(*targets, prefill=None, rids=None):
    return NS(targets=[t.url for t in targets], prefill=prefill, rids=rids)


def view(engine, rid="r"):
    c = engine.clients[rid]
    return c.ids, c.text, c.finish, c.usage, c.ipc, c.retractions


def wait(what):
    deadline = time.monotonic() + PATIENCE
    while not what():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.001)


def alone(params, script=SCRIPT, stream=True, **engine):
    """The stream of a request that is never migrated."""
    e = Engine(30009, script, **engine)
    e.run(request("r", params, stream))
    return e


def handed_over(params, at, script=SCRIPT, stream=True, steps=None, **target):
    """A runs the request up to ``at`` output tokens and hands it to B, which may then do ``steps`` decode steps (None:
    all it wants) -> (A, B, A's reply, the relay)."""
    a, b = (
        Engine(30000, script, spec=target.get("spec", False)),
        Engine(30001, script, **target),
    )
    if steps is not None:
        b.permits = threading.Semaphore(steps)
    a.run(request("r", params, stream), until=at)
    reply = migrate.migrate_out(a.s, command(b))
    return a, b, reply, a.relays[0]


def finish(a, relay):
    relay.thread.join(PATIENCE)
    assert not relay.thread.is_alive()
    a.ingest()


class Case(unittest.TestCase):
    def setUp(self):
        ENGINES.clear(), DOWN.clear(), POSTS.clear(), KEYS.clear(), IDLE.clear()
        enter_scope(
            self,
            published_topology(
                disaggregation_mode="decode", enable_pd_role_switch=True
            ),
        )
        enter_scope(self, mock.patch.dict(os.environ, {migrate.ENV: "1"}))
        # as in CI: a request that exits or sends its final output twice, or whose output ids do not continue
        # what the detokenizer has, raises
        enter_scope(self, envs.SGLANG_ENABLE_RUNNING_REQS_CHECK.override(True))
        enter_scope(self, envs.SGLANG_IS_IN_CI.override(True))
        post_stream.__wrapped__, abort_remote.__wrapped__ = (
            migrate._stream,
            migrate._abort_remote,
        )  # the engine's own
        enter_scope(self, mock.patch.object(migrate, "_stream", post_stream))
        enter_scope(self, mock.patch.object(migrate, "_abort_remote", abort_remote))


class HandOver(Case):
    def test_the_client_gets_the_stream_it_would_have_got_without_migration(self):
        for params, script in (
            (dict(max_new_tokens=12), SCRIPT),
            (dict(max_new_tokens=40), SCRIPT[:9] + [EOS]),
        ):
            for interval in (1, 3):
                for stream in (True, False):
                    get_context().override("test", stream_interval=interval)
                    want = view(alone(sampling(**params), script, stream))
                    for at in (1, 2, 5, 8):
                        for incremental in (False, True):
                            with self.subTest(
                                params=params,
                                interval=interval,
                                stream=stream,
                                at=at,
                                incremental=incremental,
                            ):
                                a, b, reply, relay = handed_over(
                                    sampling(**params),
                                    at,
                                    script,
                                    stream,
                                    incremental=incremental,
                                )
                                self.assertEqual(
                                    (reply.success, reply.migrated, reply.skipped),
                                    (True, ["r"], {}),
                                )
                                self.assertEqual(
                                    a.released, [("r", False)]
                                )  # given back, no checkpoint
                                self.assertEqual(
                                    (
                                        a.s.running_batch.reqs,
                                        a.s.running_batch.batch_is_full,
                                    ),
                                    ([], False),
                                )
                                self.assertEqual(a.left, [("r", False)])
                                finish(a, relay)
                                self.assertEqual(
                                    view(a), want
                                )  # ids, text, finish, usage
                                self.assertEqual(POSTS[-1][1]["rid"], "m1-r")
                                self.assertEqual(
                                    list(a.clients), ["r"]
                                )  # under the original rid
                                self.assertGreater(
                                    relay.req.time_stats.completion_time, 0
                                )
                                self.assertFalse(migrate.relaying(a.s))
                                # B was asked for prompt + all but the last generated token, and reported only new ones
                                self.assertEqual(b.recomputed, [len(PROMPT) + at - 1])
                                self.assertEqual(b.clients["m1-r"].ids, want[0][at:])

    def test_a_stop_string_begun_before_the_hand_over_is_not_shown(self):
        params = dict(max_new_tokens=40, stop=["w7 w8"])
        want = view(alone(sampling(**params)))
        self.assertEqual(
            (want[0], want[1], want[2]["matched"]),
            (SCRIPT[:8], " w1 w2 w3 w4 w500 w6 ", "w7 w8"),
        )
        a, b, _, relay = handed_over(sampling(**params), 7)
        self.assertEqual(
            a.clients["r"].ids, SCRIPT[:6]
        )  # w7 may start the stop string: A held it back
        self.assertEqual(POSTS[0][1]["sampling_params"]["stop"], ["w7 w8"])
        finish(a, relay)
        self.assertEqual(view(a), want)

    def test_reasoning_tokens_and_speculative_counts_cover_both_engines(self):
        want = alone(sampling(), spec=True)
        self.assertEqual(
            (want.clients["r"].usage["reasoning"], want.clients["r"].verify_ct), (5, 11)
        )
        for at in (2, 5, 8):  # before, at and after the end of the reasoning
            with self.subTest(at=at):
                a, b, _, relay = handed_over(sampling(), at, spec=True)
                finish(a, relay)
                self.assertEqual((view(a), a.clients["r"].verify_ct), (view(want), 11))
                self.assertEqual(
                    b.clients["m1-r"].usage["reasoning"], 5
                )  # B counted the resumed tokens again
                self.assertEqual(b.clients["m1-r"].usage["completion"], 12)

    def test_a_relayed_request_can_be_handed_on_again(self):
        want = view(alone(sampling()))
        a, b, _, relay = handed_over(sampling(), 3, steps=2, incremental=True)
        c = Engine(30002, SCRIPT)
        wait(lambda: b.parked and len(b.s.running_batch.reqs[0].output_ids) == 5)
        reply = migrate.migrate_out(
            b.s, command(c)
        )  # B's loop is parked on its gate meanwhile
        self.assertEqual(reply.migrated, ["m1-r"])
        b.open()
        finish(a, relay)
        self.assertEqual(view(a), want)
        self.assertEqual(
            [(t, p["rid"], len(p["pd_migrate_resume_ids"])) for t, p in POSTS],
            [(b.url, "m1-r", 3), (c.url, "m2-r", 5)],
        )
        self.assertEqual(c.clients["m2-r"].ids, want[0][5:])

    def test_abort_stops_the_target_and_ends_the_stream(self):
        a, b, _, relay = handed_over(sampling(), 3, steps=2)
        wait(lambda: a.s._pd_migrate_relays.events.qsize() == 2 and b.parked)
        a.ingest()
        self.assertEqual(a.clients["r"].ids, SCRIPT[:5])
        a.s.abort_request(
            AbortReq(rid="r")
        )  # the client went away: Scheduler.abort_request
        wait(lambda: b.aborted == ["m1-r"])
        self.assertEqual(
            (a.clients["r"].finish["type"], a.clients["r"].ids), ("abort", SCRIPT[:5])
        )
        self.assertFalse(migrate.relaying(a.s))
        self.assertEqual(
            (relay.req.owner_list, relay.req.exit_via, relay.req.send_via),
            (None, "release", "stream"),
        )
        seen = a.clients["r"].messages
        b.open()
        finish(a, relay)
        self.assertEqual(
            a.clients["r"].messages, seen
        )  # nothing after the end, and no failure reported
        self.assertEqual(b.clients["m1-r"].finish["type"], "abort")
        a.s.abort_request(
            AbortReq(rid="r")
        )  # again, and for everything: nothing left to end
        a.s.abort_request(AbortReq(abort_all=True))
        self.assertEqual(a.clients["r"].messages, seen)

    def test_a_relay_that_fails_ends_the_request_with_an_error(self):
        def down(b):
            DOWN.add(b.url)

        def says_no(b):
            b.error = "pd_migrate_resume_ids needs SGLANG_PD_REQUEST_MIGRATION=1 on this engine"

        def cut(b):
            b.cut_after = 2

        def restarts(b):
            b.patched = False  # an engine that ignores the resumed tokens

        def gives_up(b):
            b.aborts_after = 1  # it queues the request and aborts it there

        for at, incremental in ((1, False), (1, True), (4, False)):
            for breaks, told, text in (
                (down, at, "refused the connection"),
                (says_no, at, "needs SGLANG_PD_REQUEST"),
                (cut, at + 1, "ended without a finish reason"),
                (restarts, at, "did not continue"),
                (gives_up, at, "aborted before a token: Request waiting timeout"),
            ):
                with self.subTest(
                    breaks=breaks.__name__, at=at, incremental=incremental
                ):
                    ENGINES.clear(), DOWN.clear(), POSTS.clear()
                    a, b = (
                        Engine(30000, SCRIPT),
                        Engine(30001, SCRIPT, incremental=incremental),
                    )
                    a.run(request("r"), until=at)
                    breaks(b)
                    a.error = "busy"  # nor does this engine take it back
                    migrate.migrate_out(a.s, command(b))
                    finish(a, a.relays[0])
                    c = a.clients["r"]
                    self.assertEqual(
                        (c.finish["type"], c.finish["status_code"], c.ids),
                        ("abort", 502, SCRIPT[:told]),
                    )
                    self.assertIn(b.url, c.finish["message"])
                    self.assertIn(text, c.finish["message"])
                    self.assertFalse(migrate.relaying(a.s))
                    # a target that gave no token back is passed over, and this engine itself is asked last
                    self.assertEqual(POSTS[-1][0], b.url if breaks is cut else a.url)
                    self.assertEqual("busy" in c.finish["message"], breaks is not cut)

    def test_a_request_goes_to_the_next_target_when_one_does_not_take_it(self):
        def down(b):
            DOWN.add(b.url)

        def says_no(b):
            b.error = "pd_migrate_resume_ids needs SGLANG_PD_REQUEST_MIGRATION=1 on this engine"

        def restarts(b):
            b.patched = False  # an engine that ignores the resumed tokens

        def gives_up(b):
            b.aborts_after = 1  # it queues the request and aborts it there

        want = view(alone(sampling()))
        for breaks in (down, says_no, restarts, gives_up):
            with (
                self.subTest(breaks=breaks.__name__),
                mock.patch.object(migrate, "_room", iter(range(1001, 1010)).__next__),
            ):
                ENGINES.clear(), DOWN.clear(), POSTS.clear()
                a, b, c = (
                    Engine(30000, SCRIPT),
                    Engine(30001, SCRIPT),
                    Engine(30002, SCRIPT),
                )
                a.run(request("r"), until=3)
                breaks(b)
                reply = migrate.migrate_out(a.s, command(b, c))
                self.assertEqual(reply.migrated, ["r"])
                finish(a, a.relays[0])
                self.assertEqual(view(a), want)  # the client sees nothing of it
                self.assertEqual(c.clients["m2-r"].ids, want[0][3:])
                # the same request under a room and a rid of its own (the prefill engine may still run what the
                # target that failed asked of it), and the target that failed is told to drop it
                target, body = POSTS[-1]
                self.assertEqual(
                    (
                        target,
                        body["rid"],
                        body["pd_migrate_resume_ids"],
                        body["bootstrap_room"],
                    ),
                    (c.url, "m2-r", SCRIPT[:3], 1002),
                )
                wait(lambda: b.aborted == ["m1-r"])
                self.assertFalse(migrate.relaying(a.s))

    def test_a_target_that_aborts_after_a_token_of_its_own_ends_the_request(self):
        a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
        b.aborts_after = 2  # after its first token
        a.run(request("r"), until=3)
        migrate.migrate_out(a.s, command(b))
        finish(a, a.relays[0])
        client = a.clients["r"]
        self.assertEqual(
            (client.finish["status_code"], client.finish["message"], client.ids),
            (503, "Request waiting timeout reached.", SCRIPT[:4]),
        )
        # the tokens are with the client: nobody else is asked, this engine neither
        self.assertEqual([target for target, _ in POSTS], [b.url])

    def test_calls_to_the_target_carry_this_engines_keys(self):
        """/generate on the target takes the API key; /abort_request, an admin endpoint, the admin key when the
        engines have one and else the API key; nothing where no key is configured."""
        bearer = lambda key: {"Authorization": f"Bearer {key}"}  # noqa: E731
        for keys, generate, abort in (
            (dict(api_key="k", admin_api_key="adm"), bearer("k"), bearer("adm")),
            (dict(admin_api_key="adm"), {}, bearer("adm")),
            (dict(api_key="k"), bearer("k"), bearer("k")),
            ({}, {}, {}),
        ):
            with self.subTest(keys=keys):
                ENGINES.clear(), POSTS.clear(), KEYS.clear()
                enter_scope(
                    self, published_topology(disaggregation_mode="decode", **keys)
                )
                a, b, _, relay = handed_over(sampling(), 3, steps=1)
                wait(lambda: b.parked)
                a.s.abort_request(AbortReq(rid="r"))
                wait(lambda: b.aborted == ["m1-r"])
                self.assertEqual(
                    KEYS, [("generate", generate), ("abort_request", abort)]
                )
                b.open()
                finish(a, relay)

    def test_the_http_calls_carry_the_keys_and_go_only_where_they_are_sent(self):
        """The engine's own calls, to a server on the loopback: the keys and the body arrive, a redirect is not
        followed (it would carry the prompt to an address the launch did not name) and a proxy the environment
        names is not used."""
        import http.server

        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                seen.append(
                    (self.path, self.headers["Authorization"], json.loads(body))
                )
                moved = self.path.startswith("/moved")
                self.send_response(307 if moved else 200)
                if moved:
                    self.send_header("Location", "/generate")
                self.end_headers()
                self.wfile.write(b"" if moved else b"data: [DONE]\n")

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url, key = (
            f"http://127.0.0.1:{server.server_port}",
            {"Authorization": "Bearer k"},
        )
        nowhere = {
            name: "http://127.0.0.1:9"
            for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY")
        }
        enter_scope(
            self,
            mock.patch.dict(os.environ, {**nowhere, "no_proxy": "", "NO_PROXY": ""}),
        )
        with migrate._stream.__wrapped__(
            f"{url}/generate", {"rid": "m1-r"}, key
        ) as lines:
            self.assertEqual(list(lines), [b"data: [DONE]"])
        migrate._abort_remote.__wrapped__(url, "m1-r", key)
        self.assertEqual(
            seen,
            [
                ("/generate", "Bearer k", {"rid": "m1-r"}),
                ("/abort_request", "Bearer k", {"rid": "m1-r"}),
            ],
        )
        with self.assertRaisesRegex(RuntimeError, "HTTP 307"):
            with migrate._stream.__wrapped__(f"{url}/moved/generate", {}, key):
                pass
        migrate._abort_remote.__wrapped__(f"{url}/moved", "m1-r", key)
        self.assertEqual(
            [path for path, _, _ in seen[2:]],
            ["/moved/generate", "/moved/abort_request"],
        )

    def test_the_targets_stream_is_read_line_by_line_and_a_long_line_in_few_pieces(
        self,
    ):
        """The engine's own reader, on a chunked reply from a server on the loopback, as the target's front end
        streams: every line is there before the next is sent, and a chunk with a long output so far (300 KiB) is
        read in pieces of 64 KiB, not of 512 bytes, each of which would join and split the line again."""
        import http.server

        import requests

        sent = [b'data: {"k": %d}' % k for k in range(3)] + [b"data: " + b"x" * 300000]
        read, late, pieces = [threading.Event() for _ in sent], [], []

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for k, line in enumerate(sent):
                    data = line + b"\n\n"
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                    if not read[k].wait(PATIENCE):
                        late.append(k)  # the reader held the line back
                self.wfile.write(b"0\r\n\r\n")

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        content = requests.Response.iter_content

        def counted(response, *args, **kw):
            for piece in content(response, *args, **kw):
                pieces.append(len(piece))
                yield piece

        got = []
        with (
            mock.patch.object(requests.Response, "iter_content", counted),
            migrate._stream.__wrapped__(
                f"http://127.0.0.1:{server.server_port}/generate", {"rid": "m1-r"}, {}
            ) as lines,
        ):
            for line in lines:
                if line:
                    got.append(line)
                    read[len(got) - 1].set()
        self.assertEqual((got, late), (sent, []))
        self.assertLess(len(pieces), 20)

    def test_what_a_relay_posted_since_the_last_turn_goes_out_as_one_output(self):
        """The target streamed the rest of the request, a chunk a token, before this engine's loop turned: the loop
        sends the client one output with all of it and the end, not one for every chunk."""
        want = view(alone(sampling()))
        a, b, _, relay = handed_over(sampling(), 3)
        relay.thread.join(PATIENCE)
        self.assertFalse(relay.thread.is_alive())
        self.assertGreater(a.s._pd_migrate_relays.events.qsize(), 2)
        seen = a.clients["r"].messages
        a.ingest()
        self.assertEqual((view(a), a.clients["r"].messages), (want, seen + 1))
        self.assertFalse(migrate.relaying(a.s))

    def test_relays_outlive_a_role_switch_and_idle_does_not_see_them(self):
        """With a request relayed and its output still coming, the engine counts as idle and may change role: the
        engine's own handler tears the decode role down (its queues must be empty, the relays' list is not one of
        them) and flips, and the relayed stream goes on to its end under the new role."""
        want = view(alone(sampling()))
        a, b, _, relay = handed_over(sampling(), 3)
        relay.thread.join(PATIENCE)  # B is done; what it sent waits for A's loop
        self.assertFalse(relay.thread.is_alive())
        self.assertEqual(a.clients["r"].ids, SCRIPT[:3])
        lists = a.s.request_lists()
        self.assertEqual(
            ([r.rid for r in lists[ListKind.RELAYED]], ListKind.RELAYED in PD_KINDS),
            (["r"], False),
        )
        self.assertTrue(
            a.s.is_fully_idle() and migrate.relaying(a.s)
        )  # idle with a relay: the engine may switch
        reply = role_switch.handle_pd_role_switch(
            a.s, PdRoleSwitchReqInput(new_role="prefill")
        )
        self.assertEqual(
            (reply.success, reply.message, a.s.disaggregation_mode.value),
            (True, "ok", "prefill"),
        )
        self.assertEqual(
            (a.s.disagg_decode_prealloc_queue, a.s._event_loop_should_restart),
            (None, True),
        )
        self.assertTrue(
            migrate.relaying(a.s) and a.s.is_fully_idle()
        )  # still there, still not in the way
        self.assertFalse(
            migrate.migrate_out(a.s, command(b)).success
        )  # a prefill engine has nothing to hand over
        a.ingest()  # the loop of the new role
        self.assertEqual(view(a), want)
        self.assertEqual(
            (
                a.s.request_lists().get(ListKind.RELAYED) is not None,
                len(a.s.request_lists()[ListKind.RELAYED]),
            ),
            (True, 0),
        )
        self.assertTrue(a.s.is_fully_idle() and not migrate.relaying(a.s))


class EngineA(Case):
    def quiet(self):
        """Targets that end every stream at once: these tests look at the hand-over itself."""

        @contextlib.contextmanager
        def ended(url, payload, headers, idle):
            POSTS.append((url[: -len("/generate")], payload))
            KEYS.append(("generate", headers))
            done = len(payload["pd_migrate_resume_ids"])
            yield [
                b"data: "
                + json.dumps(
                    {
                        "output_ids": [],
                        "meta_info": {
                            "completion_tokens": done,
                            "finish_reason": {"type": "length", "length": done},
                        },
                    }
                ).encode()
            ]

        enter_scope(self, mock.patch.object(migrate, "_stream", ended))

    def posted(self, a, relays):
        """The bodies the relays sent, by rid (a relay keeps its body only until it is sent)."""
        for relay in relays:
            relay.thread.join(PATIENCE)
        return {body["rid"]: body for _, body in POSTS}

    def running(self, a, rid, **more):
        req = request(rid, **more)
        req.output_ids.extend(SCRIPT[:3])
        move([req], a.s.running_reqs)
        a.s.running_batch.reqs.append(req)
        return req

    def test_what_is_handed_over_and_what_stays(self):
        self.quiet()
        a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
        stays = {
            "logprob": dict(return_logprob=True),
            "n": dict(params=sampling(n=2)),
            "beam": dict(beam_group=object()),
            "image": dict(multimodal_inputs=object()),
            "embeds": dict(input_embeds=[[0.0]]),
            "bidir": dict(bidir_prefix_len=4),
            "grammar": dict(grammar=object()),
            "session": dict(session=object()),
            "lora": dict(lora_id="x"),
            "processor": dict(custom_logit_processor="x"),
            "hidden": dict(return_hidden_states=True),
            "mask": dict(return_sampling_mask=True),
            "regex": dict(params=sampling(stop_regex=["x+"])),
            "stop in reasoning": dict(
                params=sampling(stop=["w7 w8"], ignore_stop_in_reasoning=True)
            ),
            "warmup": dict(bootstrap_host="2.2.2.2"),
            "aborting": dict(to_finish=FINISH_ABORT()),
        }
        for rid, more in stays.items():
            self.running(a, rid, **more)
        self.running(
            a, "done", finished_reason=FINISH_LENGTH(3)
        )  # not yet filtered out of the batch
        ok1, other, ok2 = (
            self.running(a, "ok1"),
            self.running(a, "other"),
            self.running(a, "ok2"),
        )
        reply = migrate.migrate_out(
            a.s, command(b, rids=["ok1", "ok2", "grammar", "gone"])
        )
        self.assertEqual((reply.success, reply.migrated), (True, ["ok1", "ok2"]))
        self.assertEqual(
            list(reply.skipped), ["grammar"]
        )  # asked for, and kept: with the reason
        self.assertIn("grammar state", reply.skipped["grammar"])
        self.assertEqual(
            [r.rid for r in a.s.running_batch.reqs], [*stays, "done", "other"]
        )
        relays = a.relays
        reply = migrate.migrate_out(a.s, command(b))
        self.assertEqual(
            (reply.migrated, sorted(reply.skipped)), (["other"], sorted(stays))
        )
        self.assertTrue(all(reply.skipped.values()))
        self.assertEqual([r.rid for r in a.s.running_batch.reqs], [*stays, "done"])
        self.assertEqual(a.released, [(rid, False) for rid in ("ok1", "ok2", "other")])
        relays += [r for r in a.relays if r not in relays]
        self.assertEqual(
            [(r.target, r.remote_rid) for r in relays],
            [(b.url, "m1-ok1"), (b.url, "m1-ok2"), (b.url, "m1-other")],
        )
        self.assertEqual(
            sorted(self.posted(a, relays)), ["m1-ok1", "m1-ok2", "m1-other"]
        )
        self.assertEqual(a.left, [(rid, False) for rid in ("ok1", "ok2", "other")])
        # the running list holds what stays; what left is in the relays' list until its last output is out
        self.assertEqual([r.rid for r in a.s.running_reqs], [*stays, "done"])
        self.assertTrue(all(r.exit_via == "release" for r in (ok1, other, ok2)))
        a.ingest()
        self.assertEqual(
            (
                [r.owner_list for r in (ok1, other, ok2)],
                [r.send_via for r in (ok1, other, ok2)],
            ),
            ([None] * 3, ["stream"] * 3),
        )

    def test_refused_without_the_switch_or_the_role(self):
        self.quiet()
        a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
        self.running(a, "r")

        def refused(text, **command_args):
            reply = migrate.migrate_out(a.s, command(*command_args.get("targets", [b])))
            self.assertEqual(
                (reply.success, reply.migrated, len(a.s.running_batch.reqs)),
                (False, [], 1),
            )
            self.assertIn(text, reply.message)

        with mock.patch.dict(os.environ):
            del os.environ[migrate.ENV]
            refused("is not set")
            a.ingest()  # off: the hooks run nothing
        with published_topology(disaggregation_mode="prefill"):
            refused("not a decode engine")
        enter_scope(self, published_topology(disaggregation_mode="decode"))
        with get_parallel().override(pp_size=2):
            refused("pipeline")
        refused("no target", targets=[])
        self.assertEqual(
            (len(a.s.running_batch.reqs), a.s._pd_migrate_relays), (1, None)
        )
        self.assertNotIn(
            ListKind.RELAYED, a.s.request_lists()
        )  # no list until a request is handed over

    def test_the_forward_in_flight_lands_before_rows_are_freed(self):
        self.quiet()
        a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
        req, order = self.running(a, "r"), []
        a.s.last_batch, a.s.inflight_steps = (
            a.s.running_batch,
            make_inflight_steps((a.s.running_batch, "result")),
        )
        a.s.process_batch_result = lambda batch, result: (
            order.append(result),
            req.output_ids.append(4),
        )
        a.s.request_retirer = (
            leaving_retirer()
        )  # its release only takes the request out of its list
        a.s.request_retirer.attach_mock(
            mock.Mock(side_effect=lambda *a, **kw: order.append("release")), "released"
        )
        leave = a.s.request_retirer.release.side_effect
        a.s.request_retirer.release.side_effect = lambda req, **kw: (
            a.s.request_retirer.released(),
            leave(req),
        )
        a.s.decode_offload_manager = NS(
            drain_before_retraction=lambda: order.append("drain"),
            request_lists=lambda: {},
        )
        migrate.migrate_out(a.s, command(b))
        self.assertEqual(
            (order, a.s.last_batch, len(a.s.inflight_steps)),
            (["result", "drain", "release"], None, 0),
        )
        self.assertEqual(
            POSTS[0][1]["pd_migrate_resume_ids"], SCRIPT[:4]
        )  # with that forward's token

    def test_two_ranks_seeded_alike_do_not_give_their_requests_the_same_room(self):
        import random

        self.quiet()
        rooms = []
        for port in (
            30000,
            30010,
        ):  # two ranks' processes: the engine seeds `random` alike in each
            a, b = Engine(port, SCRIPT), Engine(port + 1, SCRIPT)
            self.running(a, f"r{port}")
            random.seed(1234)
            migrate.migrate_out(a.s, command(b))
            rooms.append(self.posted(a, a.relays)[f"m1-r{port}"]["bootstrap_room"])
        self.assertNotEqual(rooms[0], rooms[1])

    def test_a_rank_without_the_output_socket_changes_its_batch_and_starts_nothing(
        self,
    ):
        self.quiet()
        a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
        req = self.running(a, "r")
        self.running(a, "kept", return_logprob=True)
        a.s.ipc_channels.send_to_detokenizer.socket = None
        reply = migrate.migrate_out(a.s, command(b))
        self.assertEqual((reply.migrated, list(reply.skipped)), (["r"], ["kept"]))
        self.assertEqual(
            ([r.rid for r in a.s.running_batch.reqs], a.released),
            (["kept"], [("r", False)]),
        )
        self.assertEqual(
            (a.left, a.s._pd_migrate_relays, POSTS), ([("r", False)], None, [])
        )
        # it owes the request nothing more: gone from every list, and its final output is the output rank's to send
        self.assertEqual(
            (req.owner_list, req.exit_via, req.send_via),
            (None, "release", "migrate_out"),
        )
        self.assertTrue(
            a.s.is_fully_idle(ignore_waiting=True) is False
            and [r.rid for r in a.s.running_reqs] == ["kept"]
        )

    def test_what_the_target_is_asked(self):
        self.quiet()
        a, b, c = Engine(30000, SCRIPT), Engine(30001, SCRIPT), Engine(30002, SCRIPT)
        params = sampling(
            max_new_tokens=40,
            min_new_tokens=10,
            stop=["w1 w2"],
            stop_token_ids=[9, 5],
            temperature=0.7,
            top_k=20,
            frequency_penalty=0.5,
            sampling_seed=42,
            stream_interval=4,
            custom_params={"k": 1},
        )
        self.running(
            a,
            "r",
            params=params,
            priority=2,
            extra_key="e",
            cache_salt="s",
            initial_reasoning_state="open",
        )
        self.running(
            a, "moved", bootstrap_host="p9"
        )  # this engine no longer has p9 as a prefill engine
        self.running(a, "third", extra_key="\x1fsglang_bidir of the client's own")
        migrate.migrate_out(a.s, command(b, c, prefill=[{"host": "p2", "port": 9002}]))
        relays = a.relays
        self.assertEqual(
            [r.target for r in relays], [b.url, c.url, b.url]
        )  # the targets in turn
        posted = self.posted(a, relays)
        body, moved = posted["m1-r"], posted["m1-moved"]
        self.assertEqual(
            (body["input_ids"], body["pd_migrate_resume_ids"], body["stream"]),
            (PROMPT, SCRIPT[:3], True),
        )
        self.assertEqual(
            body["sampling_params"],
            dict(
                max_new_tokens=40,
                min_new_tokens=10,
                frequency_penalty=0.5,
                presence_penalty=0.0,
                repetition_penalty=1.0,
                stop=["w1 w2"],
                stop_token_ids=[5, 9],
                temperature=0.7,
                top_p=1.0,
                top_k=20,
                min_p=0.0,
                ignore_eos=False,
                skip_special_tokens=True,
                spaces_between_special_tokens=True,
                no_stop_trim=False,
                stream_interval=4,
                sampling_seed=42,
                custom_params={"k": 1},
            ),
        )
        SamplingParams(**body["sampling_params"]).normalize(
            Tok()
        )  # what /generate makes of them
        self.assertEqual(
            (body["priority"], body["extra_key"], body["cache_salt"]), (2, "e", "s")
        )
        self.assertEqual(body["initial_reasoning_state"], "open")
        self.assertEqual(
            posted["m1-third"]["extra_key"], "\x1fsglang_bidir of the client's own"
        )  # not as this engine escaped it
        # the request's own prefill engine and the DP rank its room led to; a room of its own
        self.assertEqual(
            (
                body["bootstrap_host"],
                body["bootstrap_port"],
                body["disagg_prefill_dp_rank"],
            ),
            ("p1", 9000, 3),
        )
        self.assertTrue(
            0 < body["bootstrap_room"] < 1 << 63 and body["bootstrap_room"] != 77
        )
        self.assertEqual(
            (
                moved["bootstrap_host"],
                moved["bootstrap_port"],
                moved["disagg_prefill_dp_rank"],
            ),
            ("p2", 9002, None),
        )
        self.running(a, "no-fallback", bootstrap_host="p9")
        migrate.migrate_out(a.s, command(b))
        self.assertEqual(
            self.posted(a, a.relays)["m1-no-fallback"]["bootstrap_host"], "p9"
        )  # nothing else to try: B reports it

    def test_the_front_end_checks_the_command_and_leaves_this_engine_out(self):
        own = NS(host="0.0.0.0", port=30000)
        enter_scope(
            self,
            mock.patch.dict(
                os.environ,
                {
                    migrate.TARGETS_ENV: "127.0.0.1, d2:30000, d2:1, localhost, 10.1.0.0/16, "
                    "D3.Example:30000, [fd00::3]:30000, p2:9002"
                },
            ),
        )
        cmd = NS(
            targets=[
                "http://127.0.0.1:30000/",
                "http://d2:30000/",
                "http://localhost:30001",
                "http://10.1.2.3:8000",
                "http://d3.EXAMPLE:30000",  # a host name, in whatever case
                "http://[FD00::3]:30000",
            ],
            prefill=[{"host": "p2", "port": 9002}, {"host": "10.1.9.9", "port": 9002}],
        )
        migrate.check_command(cmd, own)
        self.assertEqual(
            cmd.targets,
            [
                "http://d2:30000",
                "http://localhost:30001",
                "http://10.1.2.3:8000",
                "http://d3.EXAMPLE:30000",
                "http://[FD00::3]:30000",
            ],
        )
        # A request carries its prompt: it goes only to engines the launch named. Not to another port of a named
        # host:port, not to an address outside a named network, and to nobody when the launch named none.
        for elsewhere in (
            "http://d2:30001",
            "http://10.2.0.1:8000",
            "http://attacker.example:80",
            "http://[fd00::4]:30000",
        ):
            with self.assertRaises(ValueError, msg=elsewhere):
                migrate.check_command(
                    NS(targets=["http://d2:30000", elsewhere], prefill=None), own
                )
        # nor through a prefill engine the launch did not name: the target would send the prompt there
        for elsewhere in ({"host": "p2", "port": 9003}, {"host": "p3", "port": 9002}):
            with self.assertRaisesRegex(ValueError, "prefill", msg=elsewhere):
                migrate.check_command(
                    NS(targets=["http://d2:30000"], prefill=[elsewhere]), own
                )
        # a target is scheme://host:port and nothing more: /generate is appended to it as it stands
        for more in ("/x", "/x?y=", "?y=", "?", "#", "/#x", "//", "/../x"):
            with self.assertRaises(ValueError, msg=more):
                migrate.check_command(
                    NS(targets=["http://d2:30000" + more], prefill=None), own
                )
        for user in ("http://d2:30000@d2:1", "http://u:p@d2:30000", "http://@d2:1"):
            with self.assertRaises(ValueError, msg=user):
                migrate.check_command(NS(targets=[user], prefill=None), own)
        with (
            mock.patch.dict(os.environ, {migrate.TARGETS_ENV: ""}),
            self.assertRaises(ValueError),
        ):
            migrate.check_command(NS(targets=["http://d2:30000"], prefill=None), own)
        # one decode engine alone, for a test: with the switch set it may be its own target
        with mock.patch.dict(os.environ, {migrate.SELF_ENV: "1"}):
            cmd = NS(targets=["http://127.0.0.1:30000"], prefill=None)
            migrate.check_command(cmd, own)
            self.assertEqual(cmd.targets, ["http://127.0.0.1:30000"])
        for bad in (
            dict(targets=["http://127.0.0.1:30000"]),
            dict(targets=[]),
            dict(targets=["d2:30000"]),
            dict(targets=["http://d2"]),
            dict(targets=["http://d2:x"]),
            dict(targets=["http://d2:1"], prefill=[{"host": "p"}]),
            dict(targets=["http://d2:1"], prefill=[{"host": "p", "port": "9"}]),
        ):
            with self.assertRaises(ValueError, msg=bad):
                migrate.check_command(NS(**{"prefill": None, **bad}), own)

    def test_the_reply_is_the_ranks_replies_together(self):
        Reply = MigrateRequestsReqOutput
        merged = migrate.merge(
            [
                Reply(success=True, message="ok", migrated=["a"], skipped={"x": "why"}),
                Reply(success=True, message="ok", migrated=["b"]),
            ]
        )
        self.assertEqual(
            merged,
            dict(success=True, message="ok", migrated=["a", "b"], skipped={"x": "why"}),
        )
        self.assertFalse(
            migrate.merge(
                [
                    Reply(success=True, message="ok"),
                    Reply(success=False, message="not a decode engine"),
                ]
            )["success"]
        )
        self.assertEqual(migrate.merge([])["success"], False)
        self.assertIn("is not set", migrate.merge([])["message"])

    def test_rids_on_the_target(self):
        self.assertEqual(
            [migrate.relay_rid(r) for r in ("abc", "m1-abc", "m9-abc", "m-abc")],
            ["m1-abc", "m2-abc", "m10-abc", "m1-m-abc"],
        )
        self.assertFalse(
            AbortReq(rid="abc").matches(migrate.relay_rid("abc"))
        )  # an abort of abc does not match it by prefix


class EngineB(Case):
    def resumed(self, ids, **params):
        return Engine(30001, SCRIPT), request(
            "m1-r", sampling(**params), pd_migrate_resume_ids=list(ids)
        )

    def test_a_resumed_request_is_as_a_retraction_leaves_it_and_reports_only_what_follows(
        self,
    ):
        b, req = self.resumed(SCRIPT[:6], max_new_tokens=9)
        self.assertTrue(migrate.resume_in(b.s, req))
        # every resumed token is on the request, the last as the pending decode input: the prefill engine is asked
        # for the prompt and the others, which is what the decode side preallocates for
        self.assertEqual(list(req.output_ids), SCRIPT[:6])
        self.assertEqual(
            req.build_rebootstrap_payload()["input_ids"], PROMPT + SCRIPT[:5]
        )
        self.assertEqual((req.send_token_offset, req.reasoning_tokens), (6, 5))
        self.assertFalse(
            migrate.resume_in(b.s, req)
        )  # once: a retraction queues the request again
        b, req = self.resumed(SCRIPT[:6], max_new_tokens=9)
        b.run(req)
        c = b.clients["m1-r"]
        self.assertEqual(
            (c.ids, c.text), (SCRIPT[6:9], " w7 w8 w9")
        )  # only new tokens, in ids and in text
        self.assertEqual(
            (c.finish["type"], c.finish["length"], c.usage["completion"]),
            ("length", 9, 9),
        )  # the total is kept
        self.assertEqual(
            (c.usage["reasoning"], c.usage["prompt"], c.ipc),
            (5, len(PROMPT), "worker-3"),
        )
        self.assertEqual(b.recomputed, [len(PROMPT) + 5])
        self.assertEqual(
            c.usage["cached"], len(PROMPT)
        )  # the prefill engine's 14, cut to the prompt
        self.assertEqual((req.exit_via, req.send_via), ("release", "stream"))
        b, req = self.resumed(SCRIPT[:1])
        b.run(req)  # one token: nothing but the pending input
        self.assertEqual(
            (b.clients["m1-r"].ids, b.recomputed), (SCRIPT[1:12], [len(PROMPT)])
        )

    def test_the_first_text_b_sends_is_decoded_after_the_resumed_tokens(self):
        """The detokenizer starts a request's state from its first output. For a resumed request that is the
        prompt's tail and the resumed tokens (build_detokenize_header's output prefix), so the first word B sends
        has the space a word in mid-sentence has; and its count of the ids received starts from the resumed ones,
        which completion_tokens goes on counting (in CI a count that does not continue raises). A stop string that
        began before the hand-over still stops B."""
        b, req = self.resumed(SCRIPT[:3], max_new_tokens=6)
        b.run(req)
        self.assertEqual(b.clients["m1-r"].text, " w4 w500 w6")
        self.assertEqual(
            [chunk["meta_info"]["completion_tokens"] for chunk in b.http["m1-r"]],
            [3, 4, 5, 6],
        )
        b, req = self.resumed(SCRIPT[:7], max_new_tokens=40, stop=["w7 w8"])
        b.run(req)  # w7 was A's, w8 is B's first token
        c = b.clients["m1-r"]
        self.assertEqual(
            (c.finish["type"], c.finish["matched"], c.ids), ("stop", "w7 w8", [8])
        )

    def test_penalties_and_min_new_tokens_count_the_tokens_of_both_engines(self):
        """The engine's own penalty state (PenaltyStatePool), filled as a decode engine fills it: a request's output
        ids are replayed when it is admitted, then every sampled token is counted. A request handed over with k
        tokens is penalized on B as on one engine alone, and a stop token stays barred below min_new_tokens."""
        import torch

        from sglang.srt.sampling.penalties import PenaltyStatePool
        from sglang.test.sampling_test_utils import build_penalty_rows

        def admit(req):  # SamplingParamsPool.admit
            pool = PenaltyStatePool(VOCAB, "cpu")
            pool.alloc([req])
            pool.reset_history([req])
            return pool

        params = dict(
            max_new_tokens=40,
            min_new_tokens=8,
            frequency_penalty=0.5,
            presence_penalty=0.25,
            repetition_penalty=1.3,
        )
        script = [1, 2, 1, 3, 1, 2, 4, 5]
        for at in (1, 4, 7, 8):
            with self.subTest(at=at):
                req = request("r", sampling(**params))
                req.output_ids.append(script[0])  # the prefill engine's token
                pool = admit(req)
                for token in script[1:at]:
                    build_penalty_rows([req], pool).commit(torch.tensor([token]))
                    req.output_ids.append(token)
                want = build_penalty_rows([req], pool).logit_penalties()

                a, b = Engine(30000, SCRIPT), Engine(30001, SCRIPT)
                body = migrate._payload(a.s, req, None, 0)
                sp = SamplingParams(**body["sampling_params"])
                sp.normalize(Tok())
                resumed = request(
                    "m1-r", sp, pd_migrate_resume_ids=body["pd_migrate_resume_ids"]
                )
                self.assertTrue(migrate.resume_in(b.s, resumed))
                got = build_penalty_rows([resumed], admit(resumed)).logit_penalties()
                for ours, theirs in zip(got, want):
                    torch.testing.assert_close(ours, theirs)
                self.assertEqual(bool(torch.isneginf(got[0][0, EOS])), at < 8)

    def test_what_cannot_continue_is_refused_at_intake(self):
        for more, text in (
            (dict(grammar=object()), "grammar"),
            (dict(return_logprob=True), "logprobs"),
            (dict(lora_id="x"), "LoRA"),
            (dict(params=sampling(max_new_tokens=3)), "max_new_tokens"),
            (dict(input_embeds=[[0.0]]), "only token ids"),
            (dict(bidir_prefix_len=4), "only token ids"),
            (dict(params=sampling(stop_regex=["x+"])), "stop regex"),
        ):
            with self.subTest(more=more):
                b = Engine(30001, SCRIPT)
                req = request("m1-r", pd_migrate_resume_ids=SCRIPT[:3], **more)
                b.admit(req)
                finish = b.clients["m1-r"].finish
                self.assertEqual(
                    (finish["type"], finish["status_code"], b.clients["m1-r"].ids),
                    ("abort", 400, []),
                )
                self.assertIn(text, finish["message"])
                self.assertEqual((b.recomputed, b.s.running_batch.reqs), ([], []))
        b, req = self.resumed(SCRIPT[:3])
        with published_topology(disaggregation_mode="prefill"):
            self.assertFalse(migrate.resume_in(b.s, req))
        self.assertIn("not a decode engine", req.to_finish.message)
        enter_scope(self, published_topology(disaggregation_mode="decode"))
        b, req = self.resumed(SCRIPT[:3])
        req.to_finish = FINISH_ABORT(
            "too long"
        )  # refused before: it stays that refusal
        self.assertFalse(migrate.resume_in(b.s, req))
        self.assertEqual(
            (req.to_finish.message, list(req.output_ids)), ("too long", [])
        )

    def test_the_front_end_refuses_resumed_tokens_it_cannot_honour(self):
        ok = dict(
            pd_migrate_resume_ids=[1, 2],
            pd_migrate_adopt=None,
            is_single=True,
            session_params=None,
        )
        migrate.check_request(NS(**ok), VOCAB)
        for bad in (
            dict(is_single=False),
            dict(session_params={"id": "s"}),
            dict(pd_migrate_resume_ids=[]),
            dict(pd_migrate_resume_ids=[1, VOCAB]),
            dict(pd_migrate_resume_ids=[-1]),
            dict(pd_migrate_resume_ids=[1.0]),
            dict(pd_migrate_resume_ids=[True]),
        ):
            with self.assertRaises(ValueError, msg=bad):
                migrate.check_request(NS(**{**ok, **bad}), VOCAB)
        del os.environ[migrate.ENV]  # off: an engine must not start the request over
        with self.assertRaisesRegex(ValueError, "SGLANG_PD_REQUEST_MIGRATION=1"):
            migrate.check_request(NS(**ok), VOCAB)

    def test_cached_tokens_are_the_prompts(self):
        req = request("r", cached_tokens=14)
        migrate.clamp_cached_tokens(req)
        self.assertEqual(req.cached_tokens, 14)  # not a migrated request: as reported
        req.pd_migrate_resumed_len = 4  # as resume_in leaves it
        migrate.clamp_cached_tokens(req)
        self.assertEqual(req.cached_tokens, len(PROMPT))

    def test_a_handed_over_request_names_the_prefill_dp_rank_nobody_registered(self):
        # The engine's own resolution, for a prefill engine with four DP ranks that are not routed by room: it
        # registers a room's rank with its bootstrap server when a request arrives there under that room.
        queue = PreallocQueue(
            NS(
                prefill_info_table={
                    "p1:9000": NS(dp_size=4, follow_bootstrap_room=False)
                }
            )
        )
        # a gateway's request: the prefill engine has it too, and its bootstrap server is asked
        self.assertIsNone(queue._resolve_prefill_dp_rank(request("r")))
        # A handed-over request's room is the hand-over's own, and the prefill engine hears of it only from the
        # recompute this engine sends once it has the rank: the wait for the server's answer would not end. So
        # the rank is named here, and the recompute is routed to it.
        b = Engine(30001, SCRIPT)
        req = request("m1-r", bootstrap_room=78, pd_migrate_resume_ids=SCRIPT[:3])
        self.assertTrue(migrate.resume_in(b.s, req))
        self.assertEqual(queue._resolve_prefill_dp_rank(req), 78 % 4)
        asked = req.build_rebootstrap_payload()
        self.assertEqual(
            (asked["routed_dp_rank"], asked["disagg_prefill_dp_rank"]), (2, 2)
        )
        # the rank the other engine named stands
        req = request(
            "m1-r",
            bootstrap_room=78,
            disagg_prefill_dp_rank=1,
            pd_migrate_resume_ids=SCRIPT[:3],
        )
        self.assertTrue(migrate.resume_in(b.s, req))
        self.assertEqual(queue._resolve_prefill_dp_rank(req), 1)


if __name__ == "__main__":
    unittest.main()
