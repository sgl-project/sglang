"""Cross-engine migration of in-flight decode requests: the client's stream stays, the GPU work moves.

On with SGLANG_PD_REQUEST_MIGRATION=1; without it nothing in this file runs.

A decode engine that changes role has to be idle first, and its streams take a minute or more to end. Instead of
waiting for them, engine A hands their GPU work to other decode engines and keeps only the client connections:

    engine A, ``migrate_out`` (POST /migrate_requests, on every scheduler of the engine)
        Each eligible running request leaves the running batch and its KV is given back the way an ended request's
        is (``RequestRetirer.release``, without a checkpoint). Its ``Req`` stays, as the output-side state of the
        client's stream, with a
        *relay*: a streaming ``/generate`` call to engine B that carries the prompt and the tokens generated so far.
        What B generates is appended to that ``Req`` and goes out through the scheduler's own output streamer, so the
        detokenizer, the tokenizer manager and the client get what A's scheduler would have sent them. Tokens A had
        generated but not yet reported (stream interval, a possible stop string) wait in the ``Req`` as before.
    engine B, ``resume_in`` (where a request is queued)
        A request with ``pd_migrate_resume_ids`` is put in the retraction path's "rebootstrap in progress" state
        (``Scheduler.pause_generation(mode="retract")``): the prefill engine recomputes the KV of prompt + generated
        tokens, the last generated token is replayed, and B reports only what comes after. B knows nothing of A.

A relay reads B's stream in its own thread and only posts to a queue. ``pump`` delivers on the scheduler's loop thread
once per loop iteration, in either role (zmq sockets are not thread-safe), so a stream moves no faster than that loop
turns. Relayed requests are in a request list of their own (``ListKind.RELAYED``, ``Relays``): an abort reaches them
through it, ``is_fully_idle`` does not count them, and it is not one of the PD queues a role switch's teardown wants
empty, so they outlive a role switch.

With SGLANG_PD_REQUEST_MIGRATION_PENDING=1 as well, the requests of engine A that still wait for their KV go too
(``_waiting_out``): behind a prefill engine with a backlog of minutes they would keep A from being idle for minutes.
Where the prefill engine can keep a request whose receiver gives its room up (``CommonKVReceiver.can_release_claim``)
and has A's rows for it, B takes the room as it is and the request keeps its place at the prefill engine, computed
or not (``_adopt``).
Otherwise the request stays on A, and the reply says why: to hand it over A would have to abort it at the prefill
engine, and the router fails a request that is aborted there.
A request A is itself resuming (handed to it, or retracted here) is the exception: what the prefill engine computes
for it is A's own call, which no router waits for. A ends that call, and B asks anew with the tokens the request
has, as for a running request.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import logging
import queue
import re
import secrets
import socket
import threading
import time
from array import array
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import (
        AbortReq,
        GenerateReqInput,
        MigrateRequestsReqInput,
        MigrateRequestsReqOutput,
    )
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)

ENV = "SGLANG_PD_REQUEST_MIGRATION"
# The engines this one may hand requests to, and the prefill engines a command may name for them, given at launch: a
# command that names any other address is refused. A handed-over request carries its prompt, so without this whoever
# may send the command could have the prompts of the running requests sent to an address of their choosing. Entries,
# separated by commas: a host (every port of it), host:port, or a network (10.1.0.0/16).
TARGETS_ENV = "SGLANG_PD_REQUEST_MIGRATION_TARGETS"
# For a test with one decode engine: it may hand requests to itself. The request leaves the batch, its KV is freed,
# and it comes back in through /generate as it would on another engine.
SELF_ENV = "SGLANG_PD_REQUEST_MIGRATION_ALLOW_SELF"
# =1: a hand-over also takes the requests that wait for their KV (_waiting_out). On the engine that gives such a
# request away and on the one that takes it: one without it refuses a request that comes with no token.
PENDING_ENV = "SGLANG_PD_REQUEST_MIGRATION_PENDING"
# A waiting request leaves engine A only once B's front end has answered for it: within this long for all of a
# command's together (a target answers at once; the requests of one that has not stay), then a moment more, because
# a front end that refuses a request says so in the stream, right after its HTTP status. A's loop does not wait for
# the answers: it turns as before, looks for them once a turn (_settle) and answers the command when they are in,
# so a command that offers a waiting request is answered after the slowest target's answer and at most
# ANSWER_TIMEOUT_S + REFUSAL_GRACE_S; one that offers none is answered at once.
# TODO: an answer that is not yet B's scheduler's (what that one refuses has left A, and goes to the next target).
ANSWER_TIMEOUT_S, REFUSAL_GRACE_S = 5, 0.05
# A request B takes with its room (_adopt) leaves A once the prefill engine has acknowledged that A's rows are written
# no more, which also tells A whether that engine was done with the room first (_waiting_leave); it answers within
# a write's time. Past this the request leaves all the same, and its rows wait for the deferred release's timeout.
RELEASE_TIMEOUT_S = 2
CONNECT_TIMEOUT_S = 10
# B is silent while the request waits for its KV or for a batch slot, and between two stream intervals.
# TODO: one fixed bound, a request queued on B for longer fails; read B's queue timeout when one is configured.
IDLE_TIMEOUT_S = 600
_RELAYED = re.compile(r"m(\d+)-(.*)", re.S)


def enabled() -> bool:
    return envs.SGLANG_PD_REQUEST_MIGRATION.get()


def pending_enabled() -> bool:
    return envs.SGLANG_PD_REQUEST_MIGRATION_PENDING.get()


def unsupported(req: Req) -> Optional[str]:
    """Why a request of this kind cannot continue on another engine, or None. Both sides ask: the engine giving a
    request away keeps it instead (it finishes there as before), the engine taking one in refuses it."""
    sp = req.sampling_params
    kinds = (
        (req.return_logprob, "logprobs: the two engines' lists would not line up"),
        (
            sp.n > 1 or req.beam_group is not None or req.is_dllm(),
            "n > 1, beam search or diffusion decoding",
        ),
        # the engine's own answer to "can its KV be recomputed from token ids alone", which is how B rebuilds it
        (
            not req.resumable_by_rebootstrap,
            "multimodal or embedding input, or a block-bidirectional prefix: only token ids are handed over",
        ),
        # TODO: the grammar's state is not rebuilt on the target, so with --enable-strict-thinking (a grammar on
        # every request) nothing migrates; replay the tokens through the grammar once that path can be tested.
        (
            req.grammar is not None,
            "constrained decoding or strict thinking: the grammar state is not handed over",
        ),
        (req.session is not None, "session request"),
        (req.lora_id is not None, "LoRA adapter"),
        (req.custom_logit_processor is not None, "custom logit processor"),
        (
            bool(
                req.return_hidden_states
                or req.return_routed_experts
                or req.return_indexer_topk
                or req.return_sampling_mask
            ),
            "per-token outputs other than the token ids",
        ),
        (sp.watermark is not None, "watermark"),
        # TODO: where such a stop matched reaches the detokenizer in the finish reason's private keys (_trim_str,
        # _trim_suffix_len), which engine B's reply does not have: hand them back to migrate these as well.
        (
            bool(sp.stop_regex_strs or (sp.ignore_stop_in_reasoning and sp.stop_strs)),
            "a stop regex, or stop strings ignored inside the reasoning: where the stop matched is not handed back",
        ),
    )
    return next((why for hit, why in kinds if hit), None)


def relay_rid(rid: str) -> str:
    """The rid on the target: m1-<rid>, and m2-<rid> when a relayed request is handed on again. The generation is a
    prefix because schedulers abort by rid prefix (``Scheduler.abort_request``): an engine that holds <rid>'s stream
    and later runs its GPU work again must reach that work through the relays, not by the prefix."""
    again = _RELAYED.fullmatch(rid)
    return f"m{int(again.group(1)) + 1}-{again.group(2)}" if again else f"m1-{rid}"


# --- engine A: giving requests away ---------------------------------------------------------------------------------


class _Finish:
    """Engine B's finish reason, passed on as it came (the JSON of a ``BaseFinishReason``)."""

    def __init__(self, reason: Dict[str, Any]):
        self.reason = reason

    def to_json(self) -> Dict[str, Any]:
        return self.reason


class Relays:
    """A scheduler's relays, in the list that holds their requests (``ListKind.RELAYED``, one of
    ``Scheduler.request_lists()``), and the queue their threads post to: (relay, new token ids, finish, B's
    meta_info), finish being None, B's finish reason, or the text of a failure. Like ``DeferredResponses``, only
    the rank that sends output has them. A relayed request's KV went back when it was handed over
    (``migrate_out``); it leaves the list with its final output (``_deliver``)."""

    def __init__(self, scheduler: Scheduler):
        from sglang.srt.managers.scheduler_components.request_list import (
            IndexedReqList,
            ListKind,
        )

        self.scheduler = scheduler
        self.held = IndexedReqList(
            ListKind.RELAYED, abort=self.abort, req_of=lambda relay: relay.req
        )
        self.events: queue.SimpleQueue = queue.SimpleQueue()
        # Commands whose waiting requests are offered and not answered for yet (migrate_out, _settle).
        self.commands: List[tuple] = []
        self.started = (
            0  # the round-robin over the targets goes on from one command to the next
        )

    def request_lists(self) -> Dict[Any, Any]:
        return {self.held.kind: self.held}

    def abort(self, recv_req: AbortReq) -> None:
        """What ``Scheduler.abort_request`` asks of every request list: the client is gone, so is the reason to
        generate on B."""
        from sglang.srt.managers.req_types import FINISH_ABORT

        for relay in list(self.held.items()):
            if recv_req.matches(relay.req.rid):
                relay.cancel()
                # the finish a running request gets ("Abort method 3")
                reason = (
                    FINISH_ABORT(recv_req.abort_message, HTTPStatus.SERVICE_UNAVAILABLE)
                    if recv_req.abort_message
                    else FINISH_ABORT()
                )
                _deliver(self.scheduler, relay, (), reason)


class Relay:
    """A handed-over request: its ``Req`` (now only the output side of the client's stream) and the reader of
    engine B's stream for it. ``targets``: the engines to ask, each only if the ones before gave no token back."""

    def __init__(
        self,
        req: Req,
        targets: Sequence[str],
        payload: Dict[str, Any],
        events,
        keys=({}, {}),
        offer: bool = False,
    ):
        self.req, self.payload, self.events = req, payload, events
        self.target, *self.others = targets
        self.keys = (
            keys  # the headers B wants: for /generate, for /abort_request (_keys)
        )
        self.remote_rid = payload["rid"]
        self.resumed = len(
            req.output_ids
        )  # B's counts include these; the ids it reports never do
        self.have = (
            self.resumed
        )  # output tokens of the stream so far (the reader's own count)
        self.cancelled = False
        # For a request that leaves A only if B takes it (_waiting_out, ``offer``): ``answered`` is set when B has
        # answered the call or the relay has ended (``answered_at``), and then ``failure`` says why it ended, if it
        # did. Until the request has left (``taken``) nothing the relay received is delivered; while the offer is
        # open (``offered``, until _settle) it is kept. ``idle``: its own idle bound.
        self.answered, self.answered_at, self.failure = threading.Event(), None, None
        self.taken, self.offered, self.idle = not offer, offer, IDLE_TIMEOUT_S
        # B takes the request's room at the prefill engine as it is (_adopt); ``releasing``: A has given the room
        # up and waits for the prefill engine's acknowledgement (_waiting_leave). ``receiver``: A's receiver of
        # that room, for as long as the request may have to be ended there through it (end_room).
        self.adopt, self.releasing = bool(payload.get("pd_migrate_adopt")), False
        self.receiver = None
        self.thread = threading.Thread(
            target=self.run, name=f"pd-migrate-{req.rid}", daemon=True
        )

    def run(self) -> None:
        failures = []
        while True:
            try:
                failure = None if self.cancelled else self._read()
            except Exception as e:
                failure = f"{type(e).__name__}: {e}"
            self.failure = failure
            self._answer()
            if failure is None or self.cancelled:
                return
            failures.append(f"{self.target} failed: {failure}")
            # TODO: a target that fails after its first token ends the request with an error; the body for the
            # next one would have to be built again, with the tokens so far, on the scheduler's thread.
            if self.payload is None or not self.taken or not self.others:
                break
            self._drop_remote()  # it may have queued the request before it failed
            self.target = self.others.pop(0)
            # a room and a rid of its own again: the prefill engine may still run what the target that failed asked
            self.payload["bootstrap_room"] = _room()
            self.payload["rid"] = self.remote_rid = relay_rid(self.remote_rid)
            if self.payload.pop("pd_migrate_adopt", None):
                # and with it the request as that engine has it, which ends there: this target asks for the KV anew
                self.payload["pd_migrate_resume_ids"] = []
                self.end_room()
        self.events.put((self, (), f"migration relay to {'; '.join(failures)}", None))

    def _read(self) -> Optional[str]:
        """Posts what B streams; -> why the stream ended without a finish reason (None: it had one)."""
        with _stream(
            f"{self.target}/generate", self.payload, self.keys[0], self.idle
        ) as lines:
            self._answer()
            for line in lines:
                if self.cancelled:
                    return None  # leaving closes the connection: B aborts a request whose client is gone
                if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                    continue
                chunk = json.loads(line[5:])
                if "error" in chunk:
                    return f"it answered {chunk['error']}"
                meta = chunk["meta_info"]
                ids = chunk.get("output_ids") or []
                # completion_tokens is the absolute position of the chunk's end, whether B streams deltas or the
                # whole output so far (--incremental-streaming-output), so the new ids are the tail of the chunk.
                done = meta.get("completion_tokens", self.have)
                new = done - self.have
                if len(ids) > done - self.resumed or not 0 <= new <= len(ids):
                    return (
                        f"it reported {len(ids)} token ids at {done} output tokens, {self.resumed} of them "
                        f"handed over and {self.have} seen: it did not continue the request (is it a decode "
                        f"engine with {ENV}=1?)"
                    )
                self.have = done
                finish = meta.get("finish_reason")
                if new or finish:
                    if not new and self.payload and finish.get("type") == "abort":
                        # B gave it up before a token of its own (its queue's timeout, its refusal): as if not taken
                        return f"it aborted before a token: {finish.get('message')}"
                    # B has gone on with it: no other target is asked, the prompt is not kept, the room is done
                    self.payload = self.receiver = None
                    self.events.put((self, ids[len(ids) - new :], finish, meta))
                if finish:
                    return None
        return "its stream ended without a finish reason"

    def _answer(self) -> None:
        if not self.answered.is_set():
            self.answered_at = time.monotonic()
            self.answered.set()

    def cancel(self) -> None:
        """The client is gone: stop reading, and stop the generation on B."""
        self.cancelled = True
        self._drop_remote()
        self.end_room()

    def end_room(self) -> None:
        """Called where this relay gives up the target that took the request's room (``adopt``), or the request:
        the room is no engine's to come for, and the prefill engine ends the request it keeps for it. B's own
        abort does not say so (``keep_on_abort``), and the request would hold its KV there until the bootstrap
        timeout. Only once the room has left this engine (``taken``): until then it is this engine's to receive.
        Whichever of B's abort and this reaches the prefill engine first, the request ends there."""
        # once: the next target asks under a room of its own
        receiver, self.receiver = self.receiver, None
        if receiver is not None and self.taken:
            receiver.end_room()

    def _drop_remote(self) -> None:
        """Stop the generation on the target, off the caller's thread."""
        threading.Thread(
            target=_abort_remote,
            args=(self.target, self.remote_rid, self.keys[1]),
            daemon=True,
        ).start()


def _keys() -> Tuple[Dict[str, str], Dict[str, str]]:
    """The headers a call from this engine to another decode engine carries, for /generate and for /abort_request:
    this engine's own keys, chosen as the engine's own client chooses them for its server
    (``HttpServerEngineAdapter._make_request``): /generate takes the API key, an admin endpoint the admin key when
    there is one, else the API key. No key configured, no header. Read on the scheduler's thread, at the hand-over.
    The targets are the ones the launch named (``check_command``), so a key goes nowhere a prompt does not.
    The target's own call to the prefill engine for the KV carries no key (``CommonKVManager``'s prefill
    recompute), so a prefill engine launched with an API key refuses it.
    TODO: engines that hand requests to each other are launched with the same keys; let the command carry a
    target's keys when a fleet's engines differ."""
    from sglang.srt.runtime_context import get_serving
    from sglang.srt.utils.auth import admin_auth_headers, bearer_auth_headers

    serving = get_serving()
    api = bearer_auth_headers(serving.api_key)
    return api, admin_auth_headers(serving.admin_api_key) or api


def _session():
    """A ``requests`` session for a call to another engine. The call goes to the address the launch allowed and
    nowhere else: no proxy from the environment here, and no redirect followed by the callers."""
    import requests

    session = requests.Session()
    session.trust_env = False
    return session


@contextlib.contextmanager
def _stream(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    idle: float = IDLE_TIMEOUT_S,
) -> Iterator[Iterator[bytes]]:
    """A streaming POST -> its lines, with plain ``requests``. ``idle``: how long the target may be silent."""
    with (
        _session() as session,
        session.post(
            url,
            json=payload,
            headers=headers,
            stream=True,
            allow_redirects=False,
            timeout=(CONNECT_TIMEOUT_S, idle),
        ) as response,
    ):
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
        # In pieces of 64 KiB: iter_lines joins and splits again all it holds of a line with every piece, and at its
        # default of 512 bytes a line with a long output so far costs its length squared (406 KiB: 44 ms, here 0.6).
        # The pieces of a chunked reply are given as they come, whatever the size asked for.
        yield response.iter_lines(chunk_size=65536)


def _abort_remote(target: str, rid: str, headers: Dict[str, str]) -> None:
    try:
        with _session() as session:
            session.post(
                f"{target}/abort_request",
                json={"rid": rid},
                headers=headers,
                allow_redirects=False,
                timeout=CONNECT_TIMEOUT_S,
            )
    except Exception as e:
        # B also aborts the request when the relay's connection closes, at its next chunk.
        logger.warning("Could not abort migrated request %s on %s: %s", rid, target, e)


def _is_self(url: str, server_args) -> bool:
    """Whether a target url names this engine: it must not hand a request to itself.
    TODO: by name, so this engine under an address it does not know of (another interface's IP) is not
    recognised; the caller leaves it out of the targets, compare an instance id when that is not enough."""
    target = urlsplit(url)
    own = {
        server_args.host,
        socket.gethostname(),
        "localhost",
        "127.0.0.1",
        "::1",
        "0.0.0.0",
    }
    return target.port == server_args.port and target.hostname in own


def _allowed(host: str, port: int) -> bool:
    """Whether the launch named this address as an engine requests may be handed to. Host names compare without
    case, and an IPv6 address may be named in brackets ([::1]:30000)."""
    host = host.lower().strip("[]")
    literal = f"[{host}]" if ":" in host else host
    for entry in filter(
        None,
        (
            e.strip().lower()
            for e in envs.SGLANG_PD_REQUEST_MIGRATION_TARGETS.get().split(",")
        ),
    ):
        if entry in (host, literal, f"{literal}:{port}"):
            return True
        try:
            if "/" in entry and ipaddress.ip_address(host) in ipaddress.ip_network(
                entry, strict=False
            ):
                return True
        except ValueError:
            pass  # the entry is no network, or the host is a name
    return False


def check_command(obj: MigrateRequestsReqInput, server_args) -> None:
    """The front end's check of a /migrate_requests body (ValueError: HTTP 400), and the place where this engine
    is taken out of the targets. The schedulers then act on the command rank by rank: none of them may refuse it
    for a reason the others do not see."""
    for url in obj.targets:
        target = urlsplit(url)
        if (
            target.scheme not in ("http", "https")
            or not target.hostname
            or not target.port
            # nothing else: a path, a query or a user would change where the /generate appended to it leads
            or target.path not in ("", "/")
            or any(c in url for c in "?#@")
        ):
            raise ValueError(f"target {url!r} is not an http://host:port url")
        if not _allowed(target.hostname, target.port):
            raise ValueError(
                f"target {url!r} is not among the engines {TARGETS_ENV} names (set at launch)"
            )
    for peer in obj.prefill or ():
        if not isinstance(peer.get("host"), str) or type(peer.get("port")) is not int:
            raise ValueError(f"prefill {peer!r} is not {{'host': str, 'port': int}}")
        if not _allowed(peer["host"], peer["port"]):
            raise ValueError(
                f"prefill {peer!r} is not among the engines {TARGETS_ENV} names (set at launch)"
            )
    itself = envs.SGLANG_PD_REQUEST_MIGRATION_ALLOW_SELF.get()
    obj.targets = [
        url.rstrip("/")
        for url in obj.targets
        if itself or not _is_self(url, server_args)
    ]
    if not obj.targets:
        raise ValueError("no target engine other than this one")


def _prefill_peer(
    scheduler: Scheduler, req: Req, fallback: Optional[Sequence[Dict[str, Any]]], n: int
) -> Tuple[str, int, Optional[int]]:
    """The prefill engine B rebuilds the KV from -> (bootstrap host, bootstrap port, prefill DP rank). The
    request's own, which has its prompt cached, as long as this engine still has it as a prefill engine (a heartbeat
    drops one that died or changed role); otherwise one of the command's fallback addresses, if it gave any."""
    from sglang.srt.disaggregation.decode import _bootstrap_addr

    prealloc_queue = scheduler.disagg_decode_prealloc_queue
    if (
        not fallback
        or _bootstrap_addr(req) in prealloc_queue.kv_manager.prefill_info_table
    ):
        # The DP rank the room led to, where it can be told without asking: the recompute lands on the rank that
        # has the prompt's KV, though the room is a new one.
        # TODO: None where only the prefill engine's bootstrap server knows the rank (several DP ranks not
        # routed by room, no hint in the request); B then names a rank by the new room
        # (DecodePreallocQueue._resolve_prefill_dp_rank), most often not the one that has the prompt's KV, and
        # the prompt is computed again. Ask that server for the old room's rank here when that cost shows.
        return (
            req.bootstrap_host,
            req.bootstrap_port,
            prealloc_queue._resolve_prefill_dp_rank(req),
        )
    peer = fallback[n % len(fallback)]
    return peer["host"], peer["port"], None


def _room() -> int:
    """A bootstrap room of the hand-over's own; 0 reads as "metadata not ready" at the transfer commit. Not from the
    random module: the engine seeds it alike in every rank's process, so two ranks handing over at once drew the
    same room, and the prefill engine, which tells transfers apart by room, raised on the second ("Unexpected poll
    state 3 ... in pop_bootstrapped")."""
    return secrets.randbelow((1 << 63) - 1) + 1


def _in_turn(scheduler: Scheduler, targets: Sequence[str], n: int) -> List[str]:
    """The engines a request is handed to (``Relay``): the targets from the n-th on, round, and last this engine,
    which takes a request no target took back in through its own /generate rather than fail it."""
    n %= len(targets)
    own = scheduler.server_args.url()
    return [*targets[n:], *targets[:n], *([] if own in targets else [own])]


def _payload(
    scheduler: Scheduler, req: Req, fallback: Optional[Sequence[Dict[str, Any]]], n: int
) -> Dict[str, Any]:
    """The ``/generate`` body with which engine B continues the request."""
    from sglang.srt.disaggregation.kv_events import _unescape_causal_extra_key

    host, port, prefill_dp_rank = _prefill_peer(scheduler, req, fallback, n)
    sp = req.sampling_params
    sampling = {
        # B counts the resumed tokens too (it replays them into its penalty state), so the totals are passed on.
        "max_new_tokens": sp.max_new_tokens,
        "min_new_tokens": sp.min_new_tokens,
        "frequency_penalty": sp.frequency_penalty,
        "presence_penalty": sp.presence_penalty,
        "repetition_penalty": sp.repetition_penalty,
        "stop": sp.stop_strs or None,
        "stop_token_ids": sorted(sp.stop_token_ids) if sp.stop_token_ids else None,
        "temperature": sp.temperature,
        "top_p": sp.top_p,
        "top_k": sp.top_k,
        "min_p": sp.min_p,
        "ignore_eos": sp.ignore_eos,
        "skip_special_tokens": sp.skip_special_tokens,
        "spaces_between_special_tokens": sp.spaces_between_special_tokens,
        "no_stop_trim": sp.no_stop_trim,
        "stream_interval": sp.stream_interval,
        "logit_bias": sp.logit_bias,
        "sampling_seed": sp.sampling_seed,  # hashed with the token's position, which B continues
        "custom_params": sp.custom_params,
    }
    return {
        "rid": relay_rid(req.rid),
        "input_ids": [int(t) for t in req.origin_input_ids],
        "pd_migrate_resume_ids": [int(t) for t in req.output_ids],
        "sampling_params": {k: v for k, v in sampling.items() if v is not None},
        "stream": True,
        "bootstrap_host": host,
        "bootstrap_port": port,
        "bootstrap_room": _room(),
        "disagg_prefill_dp_rank": prefill_dp_rank,
        "priority": req.priority,
        # as the client gave it: B escapes it again
        "extra_key": _unescape_causal_extra_key(req.extra_key),
        "cache_salt": req.cache_salt,
        "routing_key": req.routing_key,
        "require_reasoning": req.require_reasoning,
        "initial_reasoning_state": req.initial_reasoning_state,
    }


def _adopt(
    scheduler: Scheduler,
    decode_req,
    published: bool,
    target: str,
    payload: Dict[str, Any],
) -> Optional[str]:
    """A waiting request's body (``_payload``) becomes one with which engine B takes the request's room at the
    prefill engine as it is, where that engine keeps a request whose receiver gives the room up: B is then a new
    receiver of the request the prefill engine has, in its queue or computed, and gets its KV and first token as
    it would a new request's. -> why the request cannot go so, or None. Not when B is this engine (two receivers
    of one room here) or the prefill engine is no longer this engine's (the body names a fallback, which has no
    such room). A request this engine is itself resuming goes without its room, the body left as it is.

    Only a request whose rows the prefill engine has (``published``): the room is then A's, B's rows wait behind
    A's, and are dropped if A stays. A room with no row of A's would be B's from its first row, before A has
    left: if A then stayed (no answer in time, B's stream broken), that engine could send the KV to B and be done
    with the room, and the rows A publishes later would wait for it until A's waiting timeout."""
    from sglang.srt.disaggregation.decode import _bootstrap_addr

    req, receiver = decode_req.req, decode_req.kv_receiver
    if not published:
        return "the prefill engine has no row of it yet"  # the next command finds it once it has
    if _is_self(target, scheduler.server_args):
        return "its target is this engine"
    if decode_req.is_rebootstrap:
        # Resumed here: the room is of this engine's own call to the prefill engine, which ends when this engine
        # aborts it (_waiting_leave), and B would take the token that engine samples for a first one. The body
        # stays a running request's: the tokens it has, and a room of B's own.
        return None
    if _bootstrap_addr(req) not in receiver.kv_mgr.prefill_info_table:
        return "its prefill engine is no longer this engine's"
    if not receiver.can_release_claim:
        # the transport, an older engine on either side, more than one prefill rank a request, no deferred release here
        return "its room at the prefill engine cannot be handed on"
    del payload["pd_migrate_resume_ids"]
    payload.update(
        pd_migrate_adopt=True,
        bootstrap_room=req.bootstrap_room,
        # the rank the request is on: the prefill engine's bootstrap server forgets a room's rank after a while
        disagg_prefill_dp_rank=receiver.prefill_dp_rank,
    )
    return None


def _stays(req: Req) -> Optional[str]:
    """Why a running request is not handed over, or None."""
    from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST

    if req.to_finish is not None:
        return "it is being aborted"
    if not req.output_ids:
        return "no output token yet"
    if req.bootstrap_host in (None, FAKE_BOOTSTRAP_HOST) or req.bootstrap_room is None:
        return "no prefill engine to rebuild its KV from"
    return unsupported(req)


def _waiting_stays(decode_req, published: bool) -> Optional[str]:
    """Why a request that waits for its KV is not handed over, or None. ``published``: it is in the transfer queue,
    with rows allocated here as the place the prefill engine writes that KV to."""
    from sglang.srt.disaggregation.base import KVPoll
    from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST

    req, receiver = decode_req.req, decode_req.kv_receiver
    if req.bootstrap_host in (None, FAKE_BOOTSTRAP_HOST) or req.bootstrap_room is None:
        return "no prefill engine to rebuild its KV from"
    status = (
        None
        if receiver is None
        else receiver.kv_mgr.request_status.get(req.bootstrap_room)
    )
    if req.to_finish is not None or req.finished() or status in (None, KVPoll.Failed):
        return "it is being aborted"
    if status == KVPoll.Success:
        # The next turn of the loop puts it in a batch, and the next command hands it over as a running request.
        # A transfer that has begun and not ended cannot be told from one that has not begun: the prefill engine
        # reports only the end. Such a request goes like the others, and what was written is dropped.
        return "its KV has arrived"
    if not req.stream:
        # TODO: a rule from when a waiting request was aborted at the prefill engine, which a router that takes
        # the decode engine's reply only once the prefill engine's is in fails it for. With its room (_adopt) it
        # is not aborted there: hand these over too once that is tested.
        return "not a streaming request: only streams are handed over so far"
    if published and decode_req.host_staged:
        return "its KV is received into host memory"
    if published and (
        decode_req.awaiting_publish
        or decode_req.pending_metadata is not None
        or getattr(receiver, "_sent_metadata", True) is None
    ):
        # Its rows are allocated and no prefill rank has their ids yet (a deferred publish, a send held for the
        # forward in flight, one the metadata sender's thread has not begun, with
        # SGLANG_ENABLE_DISAGG_DECODE_ASYNC_SEND_METADATA): a turn of the loop later it is published, and the next
        # command finds it.
        return "its rows are not given to the prefill engine yet"
    if not published and not decode_req.waiting_for_input:
        return "its handshake with the prefill engine is not done"
    if not published and req.kv.holds_mamba:
        return "it holds Mamba state here"
    return unsupported(req)


def _output_side(req: Req) -> Req:
    """The output side of a request whose rows stay behind: the request itself keeps them (the KV storage, the
    prefix tree and the transfer's registries know the rows by that object) until the prefill engine writes them
    no more, and this twin of it, which holds nothing here, is what the client's stream goes on as. Only for a
    request that waits for its KV: this engine has sent nothing of it since (it has no token, or the tokens it is
    resumed from), so the twin starts where the request would have."""
    from sglang.srt.managers.req import ReqKvInfo
    from sglang.srt.managers.scheduler_components.request_list import unlisted_copy

    twin = unlisted_copy(req)
    twin.kv, twin.lock = ReqKvInfo(), None
    # a copy: what B generates is appended to the twin alone
    twin.output_ids = array("q", req.output_ids)
    return twin


def _waiting_out(
    scheduler: Scheduler, recv_req: MigrateRequestsReqInput, wanted, relays, skipped
) -> List[str]:
    """Engine A: the requests that still wait for their KV are offered to the targets too -> the offers, as
    (relay, queue entry); _waiting_leave has them leave. They have no token yet, so B gets the prompt alone;
    one that A is itself resuming goes with the tokens it has.

    A waiting request goes only with its room at the prefill engine (``_adopt``): B becomes the receiver of the
    request that engine has. Where that cannot be (``_adopt`` says why) the request stays. Handing it over
    otherwise means aborting it at the prefill engine, for B to ask again under a room of its own, and that
    engine then answers the router's call for the request with an error: a router that has sent the client
    nothing yet fails the request (HTTP 502 from sgl-router, also for a stream). A request A is itself resuming
    has no such call at the prefill engine, only A's own, so it is handed over that way.

    A request leaves only once its target's front end has answered for it (ANSWER_TIMEOUT_S); otherwise it stays
    as it is, place and all. One that a target takes and then fails before its first token (its scheduler refuses
    it, the engine dies) has left: it goes to the next target, as a running request does (``Relay.run``)."""
    from sglang.srt.runtime_context import get_parallel

    prealloc, transfer = (
        scheduler.disagg_decode_prealloc_queue,
        scheduler.disagg_decode_transfer_queue,
    )
    kv_manager = prealloc.kv_manager
    nobody = (
        # TODO: which targets answered is known to the rank that asked them, and ranks that share a batch must
        # come to the same queues; agree on the answers across the ranks when such an engine has to drain.
        "attention TP or CP ranks share this engine's requests"
        if relays is None
        or get_parallel().attn_tp_size * get_parallel().attn_cp_size > 1
        # TODO: with that policy the prefill engine holds this engine as the room's receiver before any row
        # exists and refuses a second one.
        else "prefill_complete allocation"
        if kv_manager.defer_decode_allocation
        else None
    )
    # B is silent until the prefill engine has computed the request, behind its backlog.
    # TODO: this engine's waiting timeout stands for B's, which ends the request itself after that long.
    patience = max(IDLE_TIMEOUT_S, kv_manager.waiting_timeout + 60)
    keys, offered = None, []
    open_offers = (
        ()
        if relays is None
        else {
            id(entry) for _, _, _, offers, *_ in relays.commands for _, entry in offers
        }
    )
    for waiting, published in ((transfer.queue, True), (prealloc.queue, False)):
        for decode_req in list(waiting.items()):
            req = decode_req.req
            if wanted is not None and req.rid not in wanted:
                continue
            why = nobody or _waiting_stays(decode_req, published)
            if why is None and id(decode_req) in open_offers:
                why = "an earlier command's offer of it is not answered yet"
            if why is not None:
                skipped[req.rid] = why
                continue
            # also for one that stays: with this engine among the targets, the next is asked of another
            n, relays.started = relays.started, relays.started + 1
            targets = _in_turn(scheduler, recv_req.targets, n)
            payload = _payload(scheduler, req, recv_req.prefill, n)
            why = _adopt(scheduler, decode_req, published, targets[0], payload)
            if why is not None:
                skipped[req.rid] = why
                continue
            keys = keys or _keys()
            relay = Relay(req, targets, payload, relays.events, keys, offer=True)
            relay.idle = patience
            if relay.adopt:
                relay.receiver = decode_req.kv_receiver
            relay.thread.start()
            offered.append((relay, decode_req))
    return offered


def _waiting_leave(
    scheduler: Scheduler, relays, offered, targets, skipped
) -> Tuple[List[str], list]:
    """Engine A: the offered requests (_waiting_out) whose target answered for them leave -> their rids, and the
    offers that wait for the prefill engine (below). The loop has turned since the offer, so each is looked at
    again: one whose KV has arrived meanwhile, or that has ended, stays or is gone, and B drops its copy.

    B takes each with its room (``_adopt``), so it leaves in two steps: A gives the room up
    (``release_claim``), and leaves when the prefill engine has acknowledged that. That engine
    may have finished the room for A just before; its last word for the room then came in ahead of the
    acknowledgement, and the request stays like any whose KV has arrived.

    A request A was itself resuming leaves in one: B asks under a room of its own, and A's room is aborted at
    the prefill engine like any room this engine gives up on."""
    from sglang.srt.managers.scheduler_components.exit_ledger import record_send
    from sglang.srt.managers.scheduler_components.request_list import move

    transfer = scheduler.disagg_decode_transfer_queue
    gone, releasing, rooms = [], [], 0
    for relay, decode_req in offered:
        req, receiver = relay.req, decode_req.kv_receiver
        published = transfer is not None and req in transfer.queue
        # Not asked of a request whose room is given up: it is the next target's if this one fails (Relay.run).
        if not relay.releasing and (
            relay.failure is not None or not relay.answered.is_set()
        ):
            why = relay.failure or f"no answer in {ANSWER_TIMEOUT_S} s"
            logger.warning(
                "Request %s stays: %s did not take it (%s)", req.rid, relay.target, why
            )
            why = f"{relay.target} did not take it: {why}"
        elif not published:
            # No longer in the queue it was offered from: in a batch, ended, queued again to be resumed, or the
            # engine has changed role.
            why = "it waits for its KV no more"
        else:
            why = _waiting_stays(decode_req, published)
        if why is not None:
            relay.offered = False
            skipped[req.rid] = why
            relay.cancel()  # B drops what it may have of a request that stays here
            continue
        if relay.adopt and not relay.releasing:
            receiver.release_claim()
            relay.releasing = relay.taken = True
            releasing.append((relay, decode_req))
            continue
        relay.offered, relay.taken = False, True
        rooms += relay.adopt
        # The room ends on this engine. With the room given up the prefill engine hears nothing more: it was told
        # a look earlier, keeps the request, for B, and writes these rows no more. Without (a request resumed
        # here), this is the abort that ends this engine's call for the room there.
        receiver.abort()
        with contextlib.suppress(Exception):
            receiver.failure_exception()  # the room and its failure record go, as when a queue finds a receiver aborted
        # The rows stay allocated, with the request and the queue's entry, until the prefill engine has acknowledged
        # that it is done with them (or the deferred release's timeout): a write on its way must not land in a row
        # with a new owner. That is the transfer queue's release of a failed receive, without the abort it sends
        # the client: the client's stream goes on as the request's twin, and the request owes no output any more.
        relay.req = _output_side(req)
        record_send(req, "migrate_out")
        transfer._clean_hicache_prefetch_resources(decode_req)
        if (
            transfer.enable_deferred_kv_release
            and receiver.kv_mgr.enable_deferred_decode_kv_release
        ):
            transfer._defer_release(decode_req)
        else:
            transfer._do_release(decode_req, decode_req.metadata_buffer_index)
        move([relay], relays.held)
        gone.append(req.rid)
    logger.info(
        "Migrated %d requests that waited for their KV to %s (%d of them with their room at the prefill engine), "
        "%d more wait for that engine's acknowledgement, %d of those offered stay",
        len(gone),
        targets,
        rooms,
        len(releasing),
        len(offered) - len(gone) - len(releasing),
    )
    return gone, releasing


def _answered(relay: Relay, decode_req, now: float) -> bool:
    """Whether an offer waits for nothing more: its target has answered and had REFUSAL_GRACE_S to refuse, or,
    once the request's room is given up (_waiting_leave), the prefill engine has acknowledged that."""
    if relay.releasing:
        receiver = decode_req.kv_receiver
        return receiver is None or receiver.kv_mgr.is_abort_release_safe(
            relay.req.bootstrap_room, len(receiver.bootstrap_infos)
        )
    return relay.failure is not None or (
        relay.answered.is_set() and now - relay.answered_at >= REFUSAL_GRACE_S
    )


def _settle(scheduler: Scheduler, relays: Relays) -> None:
    """Engine A, once a turn of the loop: a command that offered waiting requests (migrate_out) is answered when
    every target has answered for its request and had REFUSAL_GRACE_S to refuse it, or ANSWER_TIMEOUT_S after the
    command; then, if requests gave their rooms up, when the prefill engine has acknowledged each, or
    RELEASE_TIMEOUT_S later."""
    from sglang.srt.managers.io_struct import MigrateRequestsReqOutput

    now = time.monotonic()
    for command in list(relays.commands):
        recv_req, migrated, skipped, offered, deadline, pending = command
        if now < deadline and not all(
            _answered(relay, decode_req, now) for relay, decode_req in offered
        ):
            continue
        relays.commands.remove(command)
        gone, releasing = _waiting_leave(
            scheduler, relays, offered, recv_req.targets, skipped
        )
        pending = pending + gone
        if releasing:
            relays.commands.append(
                (
                    recv_req,
                    migrated,
                    skipped,
                    releasing,
                    now + RELEASE_TIMEOUT_S,
                    pending,
                )
            )
            continue
        scheduler.send_control_output(
            MigrateRequestsReqOutput(
                success=True,
                message="ok",
                migrated=migrated + pending,
                skipped=skipped,
                pending_migrated=pending,
            ),
            recv_req,
        )


def migrate_out(
    scheduler: Scheduler, recv_req: MigrateRequestsReqInput
) -> Optional[MigrateRequestsReqOutput]:
    """Engine A: hand the running decode requests of this scheduler to the target engines. Every rank that shares
    the batch runs this and must come to the same batch, so nothing here may depend on what only one rank knows;
    the relays are started by the rank that holds the output socket. -> the reply, or None when it is sent later
    (waiting requests were offered: _settle)."""
    from sglang.srt.managers.io_struct import MigrateRequestsReqOutput
    from sglang.srt.managers.scheduler_components.exit_ledger import record_send
    from sglang.srt.managers.scheduler_components.request_list import move
    from sglang.srt.runtime_context import get_parallel, get_schedule

    targets = recv_req.targets
    refusal = (
        f"{ENV}=1 is not set on this engine"
        if not enabled()
        else "not a decode engine"
        if scheduler.disaggregation_mode.value != "decode"
        else "pipeline parallelism is not supported"
        if get_parallel().pp_size > 1
        else "no target engine"
        if not targets
        else None
    )
    if refusal is not None:
        return MigrateRequestsReqOutput(success=False, message=refusal)

    # As pause_generation(mode="retract"): the forward in flight commits its tokens before any row is freed.
    if get_schedule().launches_before_result and scheduler.last_batch:
        step = scheduler.inflight_steps.popleft()
        scheduler.process_batch_result(step.batch, step.result)
        scheduler.last_batch = (
            None  # consumed here: the loop must not pop a result for it again
        )
    if scheduler.decode_offload_manager is not None:
        scheduler.decode_offload_manager.drain_before_retraction()

    # The running batch here; with PENDING_ENV the requests that wait for their KV follow (_waiting_out). A
    # request whose KV has arrived and that waits for a slot in the batch is left alone: it is in the batch a turn
    # of the loop later, where the next command finds it.
    batch = scheduler.running_batch
    wanted = None if recv_req.rids is None else set(recv_req.rids)
    keep, leaving, skipped = [], [], {}
    for i, req in enumerate(batch.reqs):
        if not req.finished() and (wanted is None or req.rid in wanted):
            why = _stays(req)
            if why is None:
                leaving.append(i)
                continue
            skipped[req.rid] = why
        keep.append(i)
    moved = [batch.reqs[i] for i in leaving]
    for req in moved:
        # Its GPU work ends on this engine: the KV and rows go back without a checkpoint (it is rebuilt on B, no
        # host copy), the request leaves the running list, and that is its exit as the retirer records it. The
        # Req itself stays, as the output side of the client's stream.
        scheduler.request_retirer.release(req, checkpoint=False)
    if moved:
        batch.filter_batch(keep_indices=keep)
        batch.batch_is_full = False

    relays = None
    if scheduler.ipc_channels.send_to_detokenizer.socket is not None:
        relays = scheduler._pd_migrate_relays
        if relays is None:
            relays = scheduler._pd_migrate_relays = Relays(scheduler)
    keys = _keys() if relays is not None and moved else None
    # The speculative worker's per-request state ends with the request, as when one finishes without a natural stop.
    request_left = getattr(scheduler.spec_worker, "note_request_finished", None)
    for req in moved:
        if request_left is not None:
            request_left(rid=req.rid, natural_stop=False)
        if relays is None:
            record_send(
                req, "migrate_out"
            )  # a rank that sends no output: the final output is the output rank's
            continue
        n, relays.started = relays.started, relays.started + 1
        relay = Relay(
            req,
            _in_turn(scheduler, targets, n),
            _payload(scheduler, req, recv_req.prefill, n),
            relays.events,
            keys,
        )
        move([relay], relays.held)
        relay.thread.start()
    logger.info(
        "Migrated %d running requests to %s, kept %d", len(moved), targets, len(skipped)
    )
    migrated = [req.rid for req in moved]
    if pending_enabled():
        # ``migrated`` names every request that left, as before (a tool that drains an engine counts it to know
        # whether streams stay open here); ``pending_migrated`` names those of them that had waited for their KV.
        offered = _waiting_out(scheduler, recv_req, wanted, relays, skipped)
        if offered:
            # The reply waits for the targets' answers, the loop does not: _settle sends it.
            relays.commands.append(
                (
                    recv_req,
                    migrated,
                    skipped,
                    offered,
                    time.monotonic() + ANSWER_TIMEOUT_S,
                    [],  # the rids of those that have left (_settle)
                )
            )
            return None
    return MigrateRequestsReqOutput(
        success=True, message="ok", migrated=migrated, skipped=skipped
    )


def _deliver(scheduler: Scheduler, relay: Relay, ids: Sequence[int], finish) -> None:
    """Tokens of a relayed request, and its end if ``finish`` is one, through the scheduler's own output path."""
    req = relay.req
    if ids:
        req.output_ids.extend(ids)
        # as process_batch_result_decode does for the tokens this engine samples
        scheduler.batch_result_processor._maybe_update_reasoning_tokens(req, list(ids))
    if finish is not None:
        req.finish_outside_step(
            finish
        )  # decided elsewhere: by B, by the client's abort, or by the relay's failure
        req.time_stats.set_completion_time()
        # Out of the relays' list with its final output, as a deferred response leaves its list
        # (DeferredResponses.stream_released); its exit was recorded when its KV went back.
        scheduler.request_retirer.settle_output(req)
    scheduler.output_streamer.stream_output([req], False)


def pump(scheduler: Scheduler) -> None:
    """Deliver what the relays received since the last call. On the scheduler's loop thread, every iteration."""
    relays = scheduler._pd_migrate_relays
    if relays is None:
        return
    from sglang.srt.managers.req_types import FINISH_ABORT

    _settle(scheduler, relays)
    # What a relay posted since the last call goes out as one output: a target that streams faster than this loop
    # delivers (many relays, each chunk a send on the output socket) would otherwise keep the loop here.
    kept, merged = [], {}
    while True:
        try:
            event = relays.events.get_nowait()
        except queue.Empty:
            break
        relay, ids, finish, meta = event
        if relay.offered:
            # its offer is open: delivered once the request has left, dropped if it stays (_settle)
            kept.append(event)
            continue
        got = merged.setdefault(relay, [[], None, None])
        if got[1] is None:  # nothing a relay posts after its end was ever delivered
            got[0].extend(ids)
            got[1], got[2] = finish, meta
    for relay, (ids, finish, meta) in merged.items():
        if not relay.taken or relay.req not in relays.held:
            # the request ended meanwhile (aborted, or a failure after its finish), or it was only offered and
            # stays on this engine
            continue
        if isinstance(finish, str):
            relay.end_room()  # its last target failed
            finish = FINISH_ABORT(finish, HTTPStatus.BAD_GATEWAY)
        elif finish:
            # B's share of the speculative-decoding counts, which the tokenizer manager divides by at the end.
            relay.req.spec_verify_ct += meta.get("spec_verify_ct", 0)
            relay.req.spec_num_correct_drafts += meta.get("spec_num_correct_drafts", 0)
            relay.req.spec_target_only_ct += meta.get("spec_target_only_ct", 0)
            if not relay.resumed:
                # Handed over before its KV came: the prefill engine's cache hits are in B's report alone.
                relay.req.cached_tokens = meta.get("cached_tokens", 0)
            finish = _Finish(finish)
        _deliver(scheduler, relay, ids, finish)
    for event in kept:
        relays.events.put(event)


def relaying(scheduler: Scheduler) -> bool:
    """Whether output or an answer can arrive from a relay: the loop then polls instead of sleeping on its
    sockets."""
    relays = scheduler._pd_migrate_relays
    return relays is not None and (len(relays.held) > 0 or bool(relays.commands))


def merge(results: List[MigrateRequestsReqOutput]) -> Dict[str, Any]:
    """The reply to POST /migrate_requests from the replies of the DP ranks (none: the switch is off)."""
    reply = {
        "success": bool(results) and all(r.success for r in results),
        "message": "; ".join(dict.fromkeys(r.message for r in results))
        or f"{ENV}=1 is not set on this engine",
        "migrated": [rid for r in results for rid in r.migrated],
        "skipped": {rid: why for r in results for rid, why in r.skipped.items()},
    }
    if pending_enabled():
        # of ``migrated``: the requests that had waited for their KV; the others were decoding
        reply["pending_migrated"] = [rid for r in results for rid in r.pending_migrated]
    return reply


# --- engine B: taking a request in ----------------------------------------------------------------------------------


def check_request(obj: GenerateReqInput, vocab_size: int) -> None:
    """The front end's check of a ``/generate`` with ``pd_migrate_resume_ids`` or ``pd_migrate_adopt``
    (ValueError: HTTP 400). An engine that ignored the first would generate the request again from its first token;
    one that ignored the second would end the request for the engine it came from when it aborts its own copy."""
    ids = obj.pd_migrate_resume_ids
    if not enabled():
        raise ValueError(f"pd_migrate_resume_ids needs {ENV}=1 on this engine")
    if not obj.is_single or obj.session_params:
        raise ValueError(
            "pd_migrate_resume_ids takes one request without session_params"
        )
    if obj.pd_migrate_adopt:
        # It comes with its room at the prefill engine: a request without a token, and nothing to resume from.
        if ids is not None or not pending_enabled():
            raise ValueError(
                f"pd_migrate_adopt needs {PENDING_ENV}=1 on this engine and no pd_migrate_resume_ids"
            )
        return
    # No token: a request handed over while it waited for its KV, which this engine takes with PENDING_ENV.
    if (not ids and not pending_enabled()) or any(
        type(t) is not int or not 0 <= t < vocab_size for t in ids
    ):
        raise ValueError("pd_migrate_resume_ids must be a non-empty list of token ids")


def handed_over(obj) -> bool:
    """Whether the front end's request is one another decode engine handed over (``check_request`` let it in). Its
    stream is read by that engine's relay, which takes what is new in a chunk, so it is streamed only that: with the
    whole output so far in every chunk, a long output costs both engines its length squared."""
    return (
        isinstance(getattr(obj, "pd_migrate_resume_ids", None), list)
        or getattr(obj, "pd_migrate_adopt", None) is True
    )


def resume_in(scheduler: Scheduler, req: Req) -> bool:
    """Engine B, where a request is queued: one that carries the tokens another engine generated is left as a
    retraction leaves a request it will rebootstrap. -> whether it is (``DecodePreallocQueue.add``'s
    ``is_rebootstrap``); a request that cannot continue here is refused like any other at intake."""
    ids, req.pd_migrate_resume_ids = (
        req.pd_migrate_resume_ids,
        None,
    )  # once: a retraction queues the request again
    # ``pd_migrate_adopt`` (taken once too, by the receiver it marks: DecodePreallocQueue): handed over with its
    # room at the prefill engine. Checked like the others, and then a new request here in all but that mark.
    adopt = req.pd_migrate_adopt
    if (ids is None and not adopt) or req.to_finish is not None or req.finished():
        return False
    why = (
        "not a decode engine"
        if scheduler.disaggregation_mode.value != "decode"
        else "it already has max_new_tokens output tokens"
        if len(ids or ()) >= req.sampling_params.max_new_tokens
        else unsupported(req)
    )
    if why is not None:
        req.set_finish_with_abort(f"A migrated request cannot continue here: {why}")
        return False
    if ids is None:
        return False
    # No token: handed over before its first one. Then all that follows leaves the request as it is, a rebootstrap
    # with nothing to replay: this engine asks the prefill engine for the prompt's KV, and the token that comes
    # with it is the request's first (``takes_first_token``).
    req.pd_migrate_resumed_len = len(ids)
    # What a retraction leaves of a request it rebootstraps (Scheduler._retract_batches): all its output ids, the last
    # one being the pending decode input. Queued with is_rebootstrap, the prefill engine recomputes the KV of prompt +
    # output_ids[:-1] (Req.build_rebootstrap_payload) and the transfer commit keeps the ids and drops the token the
    # prefill engine sampled (DecodeTransferQueue).
    req.output_ids = array("q", ids)
    # The other engine holds the stream up to here: this one reports what comes after. The output streamer starts
    # the detokenizer's state there too (build_detokenize_header): the resumed tokens are its context
    # (output_prefix_len is this offset at the first output), and its count of the ids received starts from them
    # (num_prior_output_ids), since completion_tokens goes on counting them.
    # TODO: the usage this engine reports (and counts in its finished-request metrics) still covers the
    # resumed tokens, as the other engine's does at the end: summed over a fleet, a migrated request counts twice.
    # Report this engine's share when such sums are read.
    req.send_token_offset = len(ids)
    # Reasoning tokens are counted as tokens are committed, and a rebootstrap's commit commits none: count the
    # resumed ones here.
    scheduler.batch_result_processor._maybe_update_reasoning_tokens(req, list(ids))
    return True


def clamp_cached_tokens(req: Req) -> None:
    """Engine B, at the transfer commit: the prefill engine counted its cache hits over prompt + resumed tokens,
    and a request's cached tokens are those of its prompt.
    TODO: the per-tier counts (device, host, storage) stay as the prefill engine gave them; cut them too when
    something reads a migrated request's breakdown."""
    if req.pd_migrate_resumed_len:
        req.cached_tokens = min(req.cached_tokens, len(req.origin_input_ids))


def takes_first_token(req: Req) -> bool:
    """Engine B: whether a rebootstrapped request is one handed over before its first token (``resume_in``) that
    still has none. It has no output id to resume from, so the transfer commit takes the token the prefill engine
    sampled, as it does for a new request; a later rebootstrap of it (a retraction) resumes like any other."""
    return req.pd_migrate_resumed_len == 0 and not req.output_ids


def first_token_params(req: Req, payload: Dict[str, Any]) -> None:
    """Engine B, as it asks the prefill engine for a request's KV (``Req.build_rebootstrap_payload``): for a request
    handed over before its first token, that token is the one the prefill engine samples now. The payload is a
    retraction's, whose token is replayed, and leaves out what shapes a first token: it is added here."""
    if takes_first_token(req):
        sp = req.sampling_params
        more = {
            # within the payload's max_new_tokens of 1, as the prefill engine caps a request's own (its handoff)
            "min_new_tokens": min(sp.min_new_tokens, 1),
            "logit_bias": sp.logit_bias,
            "sampling_seed": sp.sampling_seed,
        }
        payload["sampling_params"].update(
            {k: v for k, v in more.items() if v is not None}
        )
