from __future__ import annotations

import logging
import time
from concurrent import futures
from http import HTTPStatus
from typing import TYPE_CHECKING, List, NamedTuple, Sequence

import torch

from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarBackend,
    GrammarCompilationQueueFullError,
    InvalidGrammarObject,
    create_grammar_backend,
)
from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject
from sglang.srt.distributed.communication_tags import P2PTag
from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.runtime_context import get_parallel, get_serving
from sglang.srt.sampling.sampling_params import (
    get_request_answer_frame,
    get_request_reasoning_end_token_ids,
    get_request_reasoning_in_grammar,
    get_request_reasoning_open,
)

if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)


class _ResolvedGrammar(NamedTuple):
    grammar: object
    error_msg: str | None
    is_cacheable: bool
    status_code: int = HTTPStatus.BAD_REQUEST


class GrammarManager:
    def __init__(self, scheduler: Scheduler):
        self.scheduler = scheduler
        self.server_args = scheduler.server_args
        self.grammar_queue = IndexedReqList(ListKind.GRAMMAR, abort=self._abort)
        if not get_serving().skip_tokenizer_init:
            self.grammar_backend = create_grammar_backend(
                self.server_args,
                scheduler.tokenizer,
                scheduler.model_config.vocab_size,
                scheduler.model_config.hf_eos_token_id,
                think_end_ids=scheduler.model_config.think_end_ids,
            )
        else:
            self.grammar_backend = None

        self._enable_strict_thinking = (
            self.grammar_backend.enable_strict_thinking
            if self.grammar_backend is not None
            else False
        )

        self.grammar_sync_group = scheduler.dp_tp_cpu_group
        self.grammar_sync_size = scheduler.dp_tp_group.world_size
        self.grammar_sync_entry = scheduler.dp_tp_group.first_rank
        self.is_grammar_sync_entry = scheduler.dp_tp_group.is_first_rank
        # With attention DP, dp_tp_group excludes CP peers of the same batch.
        # Reuse their existing CPU group to keep grammar admission in lockstep.
        self.grammar_sync_cp_group = (
            scheduler.attn_cp_group
            if get_parallel().attn_dp_enabled and get_parallel().attn_cp_size > 1
            else None
        )
        self.pp_rank = get_parallel().pp_rank
        self.pp_size = get_parallel().pp_size
        self.pp_group = scheduler.pp_group
        # The PP loop runs pp_size + pp_async_batch_depth rounds deep; the
        # forwards must stay un-waited that long or they lock the ranks together.
        self.pp_sync_send_window = PPSyncSendWindow(
            self.pp_size + get_parallel().pp_async_batch_depth
        )

        self.SGLANG_GRAMMAR_POLL_INTERVAL = envs.SGLANG_GRAMMAR_POLL_INTERVAL.get()
        self.SGLANG_GRAMMAR_MAX_POLL_ITERATIONS = (
            envs.SGLANG_GRAMMAR_MAX_POLL_ITERATIONS.get()
        )
        # Cache local Future outcomes across poll rounds so each completed
        # Future is resolved at most once while waiting for slower peers.
        self._resolved_futures: dict[futures.Future, _ResolvedGrammar] = {}
        # Requests (keyed by object identity) whose rejection was agreed across
        # all TP/CP/PP ranks so the scheduler can retire them before
        # waiting_queue admission without ever colliding on reused client rids.
        self._pp_agreed_rejected_reqs: dict[int, Req] = {}

    def __len__(self):
        return len(self.grammar_queue)

    def clear(self):
        self._resolved_futures.clear()
        self._pp_agreed_rejected_reqs.clear()
        if self.grammar_backend:
            self.grammar_backend.reset()

    def should_retire_rejected(self, req: Req) -> bool:
        """Return True once for a grammar request rejected in lockstep across
        all ranks so the scheduler retires it before waiting_queue admission."""
        tracked = self._pp_agreed_rejected_reqs.get(id(req))
        if tracked is req:
            del self._pp_agreed_rejected_reqs[id(req)]
            return getattr(req, "to_finish", None) is not None or (
                callable(getattr(req, "finished", None)) and req.finished()
            )
        return False

    def _active_sync_groups(self) -> list[tuple[object, int]]:
        groups: list[tuple[object, int]] = []
        if self.grammar_sync_size > 1:
            groups.append((self.grammar_sync_group, self.grammar_sync_size))
        if (
            self.grammar_sync_cp_group is not None
            and self.grammar_sync_cp_group.world_size > 1
        ):
            groups.append(
                (
                    self.grammar_sync_cp_group.cpu_group,
                    self.grammar_sync_cp_group.world_size,
                )
            )
        return groups

    @staticmethod
    def _abort_req(req: Req, error_msg: str, status_code: int) -> None:
        if status_code == HTTPStatus.SERVICE_UNAVAILABLE:
            req.set_finish_with_abort(
                error_msg,
                status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                err_type="ServiceUnavailableError",
            )
        else:
            req.set_finish_with_abort(error_msg)

    def _resolve_future(
        self,
        req: Req,
        recovered_by_key: dict[tuple[str, str], _ResolvedGrammar] | None = None,
    ) -> _ResolvedGrammar:
        assert isinstance(req.grammar, futures.Future) and req.grammar_key
        cached = self._resolved_futures.get(req.grammar)
        if cached is not None:
            return cached
        try:
            grammar_obj = req.grammar.result()
        except GrammarCompilationQueueFullError as e:
            # On PP1+, PP0 already admitted this key; recover by compiling
            # synchronously (deduplicated per round) so PP1+ stays aligned with
            # PP0 without caching a transient queue-full error.
            if recovered_by_key is not None and req.grammar_key in recovered_by_key:
                prev = recovered_by_key[req.grammar_key]
                if (
                    prev.error_msg is not None
                    or prev.grammar is None
                    or isinstance(prev.grammar, InvalidGrammarObject)
                ):
                    outcome = prev
                else:
                    copied = prev.grammar.copy()
                    copied.maybe_init_reasoning(
                        getattr(req, "require_reasoning", False)
                    )
                    outcome = _ResolvedGrammar(copied, None, False)
            else:
                compile_sync = (
                    getattr(self.grammar_backend, "get_or_compile_sync", None)
                    if self.pp_rank > 0
                    else None
                )
                if callable(compile_sync):
                    try:
                        grammar_obj = compile_sync(
                            req.grammar_key, getattr(req, "require_reasoning", False)
                        )
                    except GrammarCompilationQueueFullError as retry_err:
                        logger.error(
                            "Grammar compilation rejected by full queue during sync "
                            "recovery: %s, key_type=%s, rid=%s",
                            retry_err,
                            req.grammar_key[0],
                            req.rid,
                        )
                        grammar_obj = InvalidGrammarObject(
                            f"Grammar compilation failed: {retry_err}"
                        )
                        outcome = _ResolvedGrammar(
                            grammar_obj,
                            grammar_obj.error_message,
                            False,
                            HTTPStatus.SERVICE_UNAVAILABLE,
                        )
                    except Exception as retry_err:
                        logger.error(
                            "Grammar compilation raised an exception during sync "
                            "recovery: %s, key_type=%s, rid=%s",
                            retry_err,
                            req.grammar_key[0],
                            req.rid,
                        )
                        grammar_obj = InvalidGrammarObject(
                            f"Grammar compilation failed: {retry_err}"
                        )
                        outcome = _ResolvedGrammar(
                            grammar_obj, grammar_obj.error_message, False
                        )
                    else:
                        if isinstance(grammar_obj, InvalidGrammarObject):
                            outcome = _ResolvedGrammar(
                                grammar_obj, grammar_obj.error_message, True
                            )
                            if recovered_by_key is not None:
                                recovered_by_key[req.grammar_key] = outcome
                        elif recovered_by_key is not None:
                            # Keep grammar_obj as the single pristine template
                            # reused for duplicate waiters and set_cache().
                            recovered_by_key[req.grammar_key] = _ResolvedGrammar(
                                grammar_obj, None, False
                            )
                            copied = grammar_obj.copy()
                            copied.maybe_init_reasoning(
                                getattr(req, "require_reasoning", False)
                            )
                            outcome = _ResolvedGrammar(copied, None, False)
                        else:
                            outcome = _ResolvedGrammar(grammar_obj, None, False)
                    if (
                        recovered_by_key is not None
                        and req.grammar_key not in recovered_by_key
                    ):
                        recovered_by_key[req.grammar_key] = outcome
                else:
                    logger.error(
                        "Grammar compilation rejected by full queue: %s, "
                        "key_type=%s, rid=%s",
                        e,
                        req.grammar_key[0],
                        req.rid,
                    )
                    grammar_obj = InvalidGrammarObject(
                        f"Grammar compilation failed: {e}"
                    )
                    outcome = _ResolvedGrammar(
                        grammar_obj,
                        grammar_obj.error_message,
                        False,
                        HTTPStatus.SERVICE_UNAVAILABLE,
                    )
        except Exception as e:
            logger.error(
                "Grammar compilation raised an exception: %s, key_type=%s, rid=%s",
                e,
                req.grammar_key[0],
                req.rid,
            )
            grammar_obj = InvalidGrammarObject(f"Grammar compilation failed: {e}")
            outcome = _ResolvedGrammar(grammar_obj, grammar_obj.error_message, False)
        else:
            if isinstance(grammar_obj, InvalidGrammarObject):
                outcome = _ResolvedGrammar(grammar_obj, grammar_obj.error_message, True)
            else:
                outcome = _ResolvedGrammar(grammar_obj, None, False)
        self._resolved_futures[req.grammar] = outcome
        return outcome

    def _sync_compile_errors(
        self,
        sync_groups: list[tuple[object, int]],
        compile_errors: dict[int, str],
        unavailable_idxs: set[int] | None = None,
    ) -> tuple[dict[int, str], set[int]]:
        synced_errors = compile_errors
        synced_unavailable = set(unavailable_idxs) if unavailable_idxs else set()
        for sync_group, sync_size in sync_groups:
            all_gather_output = [None] * sync_size
            torch.distributed.all_gather_object(
                all_gather_output,
                (synced_errors, synced_unavailable),
                group=sync_group,
            )
            merged_errors: dict[int, str] = {}
            merged_unavailable: set[int] = set()
            for x in all_gather_output:
                errs, unavail = x if isinstance(x, tuple) else (x, set())
                for idx, msg in errs.items():
                    merged_errors.setdefault(idx, msg)
                merged_unavailable |= unavail
            synced_errors = merged_errors
            synced_unavailable = merged_unavailable
        return synced_errors, synced_unavailable

    def has_waiting_grammars(self) -> bool:
        return len(self.grammar_queue) > 0

    def _pp_sync_ready_failed(
        self,
        ready_req_idxs: set[int],
        failed_req_idxs: set[int],
        uncached_ready_idxs: set[int] | None = None,
        unavailable_failed_idxs: set[int] | None = None,
        invalid_ready_idxs: set[int] | None = None,
    ) -> tuple:
        """
        Synchronize ready/failed grammar request indexes across the PP pipeline.

        PP0 provides the data. Each later PP rank receives it from the previous
        rank and asynchronously forwards it to the next rank. The forwards stay
        un-waited for the window's depth so this rank's rounds are not tied to
        the next rank's.
        """
        if invalid_ready_idxs:
            data: tuple = (
                ready_req_idxs,
                failed_req_idxs,
                uncached_ready_idxs or set(),
                unavailable_failed_idxs or set(),
                invalid_ready_idxs,
            )
        elif uncached_ready_idxs or unavailable_failed_idxs:
            data = (
                ready_req_idxs,
                failed_req_idxs,
                uncached_ready_idxs or set(),
                unavailable_failed_idxs or set(),
            )
        else:
            data = (ready_req_idxs, failed_req_idxs)

        if self.pp_size <= 1 or self.pp_group is None:
            return data

        self.pp_sync_send_window.begin_round()
        if self.pp_rank > 0:
            data = self.pp_group.recv_object(
                src=self.pp_rank - 1,
                tag=P2PTag.GRAMMAR_PP_SYNC,
            )
        if self.pp_rank + 1 < self.pp_size:
            self.pp_sync_send_window.add(
                self.pp_group.send_object(
                    data,
                    dst=self.pp_rank + 1,
                    async_send=True,
                    tag=P2PTag.GRAMMAR_PP_SYNC,
                )
            )
        return data

    def _commit_ready_requests(
        self,
        grammar_queue: List[Req],
        ready_idxs: Sequence[int],
        skip_cache_idxs: set[int],
        recovered_by_key: dict[tuple[str, str], _ResolvedGrammar] | None = None,
        invalid_ready_idxs: set[int] | None = None,
    ) -> List[Req]:
        ready_reqs: List[Req] = []
        cached_keys_this_round: set[tuple[str, str]] = set()
        agreed_invalid_idxs = invalid_ready_idxs or set()
        use_pp_cap_override = self.pp_rank > 0 and isinstance(
            self.grammar_backend, BaseGrammarBackend
        )
        for i in ready_idxs:
            req = grammar_queue[i]
            ready_reqs.append(req)
            if req.finished() or req.grammar is None:  # It is aborted by AbortReq
                if isinstance(req.grammar, futures.Future):
                    self._resolved_futures.pop(req.grammar, None)
                continue

            assert isinstance(req.grammar, futures.Future) and req.grammar_key
            resolved = self._resolved_futures.pop(req.grammar, None)
            if resolved is None:
                resolved = self._resolve_future(req, recovered_by_key=recovered_by_key)
                self._resolved_futures.pop(req.grammar, None)
            req.grammar = resolved.grammar
            if (
                self.pp_rank > 0
                and i in agreed_invalid_idxs
                and not isinstance(req.grammar, InvalidGrammarObject)
            ):
                req.grammar = InvalidGrammarObject("PP0 grammar compilation failed")
            pp_agreed_invalid = self.pp_size <= 1 or i in agreed_invalid_idxs
            if isinstance(req.grammar, InvalidGrammarObject) and not pp_agreed_invalid:
                # PP1+-only local failure while PP0 compiled a valid grammar:
                # tag the cached entry so retries keep entering the queue in
                # lockstep with PP0 instead of retiring early on PP1+ alone.
                req.grammar = InvalidGrammarObject(
                    req.grammar.error_message, pp_local_error=True
                )
            if i in skip_cache_idxs:
                should_cache = False
            elif resolved.error_msg is not None and not resolved.is_cacheable:
                # On PP0, non-cacheable exceptions (including transient queue
                # saturation) are never cached. On PP1+, PP0 already admitted
                # and cached this key, so an unrecovered failure still caches
                # the agreed InvalidGrammarObject to keep retries aligned and
                # prevent a recv_object hang.
                should_cache = self.pp_rank > 0
            else:
                should_cache = True
            if should_cache and req.grammar_key not in cached_keys_this_round:
                recovered = (
                    recovered_by_key.get(req.grammar_key)
                    if recovered_by_key is not None
                    else None
                )
                if (
                    recovered is not None
                    and recovered.error_msg is None
                    and recovered.grammar is not None
                    and not isinstance(req.grammar, InvalidGrammarObject)
                ):
                    cache_value = recovered.grammar
                else:
                    cache_value = req.grammar.copy()
                if use_pp_cap_override:
                    self.grammar_backend.set_cache(
                        req.grammar_key, cache_value, enforce_entry_cap=False
                    )
                else:
                    self.grammar_backend.set_cache(req.grammar_key, cache_value)
                cached_keys_this_round.add(req.grammar_key)
            self._apply_request_reasoning_config(req)
            if isinstance(req.grammar, InvalidGrammarObject):
                error_msg = (
                    f"Failed to compile {req.grammar_key[0]} grammar: "
                    f"{req.grammar.error_message}"
                )
                self._abort_req(req, error_msg, resolved.status_code)
                if pp_agreed_invalid:
                    self._pp_agreed_rejected_reqs[id(req)] = req
        return ready_reqs

    def _abort(self, recv_req: AbortReq) -> None:
        # An aborted request still runs one prefill pass, which
        # `set_finish_with_abort` cuts to one token.
        for req in self.grammar_queue:
            if recv_req.matches(req.rid):
                logger.debug(f"Abort grammar queue request. {req.rid=}")
                if isinstance(req.grammar, futures.Future) and req.grammar:
                    self._resolved_futures.pop(req.grammar, None)
                    req.grammar.cancel()
                req.set_finish_with_abort("Aborted by AbortReq.")

    def _get_request_thinking_budget(self, req: Req) -> int | None:
        custom_params = req.sampling_params.custom_params
        if not isinstance(custom_params, dict):
            return None
        thinking_budget = custom_params.get("thinking_budget")
        return thinking_budget if isinstance(thinking_budget, int) else None

    def _apply_request_reasoning_config(self, req: Req) -> None:
        if not isinstance(req.grammar, ReasonerGrammarObject):
            return
        think_end_ids = get_request_reasoning_end_token_ids(
            req.sampling_params.custom_params,
            allowed_sequences=getattr(
                self.scheduler.model_config,
                "request_selectable_think_end_id_sequences",
                None,
            ),
        )
        if think_end_ids is not None:
            req.grammar.set_request_think_end_ids(think_end_ids)
        if get_request_reasoning_in_grammar(req.sampling_params.custom_params):
            req.grammar.set_reasoning_in_grammar()
        if get_request_reasoning_open(req.sampling_params.custom_params):
            req.grammar.continue_open_reasoning()
        thinking_budget = self._get_request_thinking_budget(req)
        if thinking_budget is not None:
            req.grammar.max_think_tokens = thinking_budget

    def process_req_with_grammar(self, req: Req) -> bool:
        # Init grammar cache for this request
        add_to_grammar_queue = False
        if (
            req.sampling_params.json_schema is not None
            or req.sampling_params.regex is not None
            or req.sampling_params.ebnf is not None
            or req.sampling_params.structural_tag is not None
        ):
            if self.grammar_backend is None:
                error_msg = "Grammar-based generation (json_schema, regex, ebnf, structural_tag) is not supported when the server is launched with --grammar-backend none"
                req.set_finish_with_abort(error_msg)
                self._pp_agreed_rejected_reqs[id(req)] = req
            else:
                if req.sampling_params.json_schema is not None:
                    key = ("json", req.sampling_params.json_schema)
                elif req.sampling_params.regex is not None:
                    key = ("regex", req.sampling_params.regex)
                elif req.sampling_params.ebnf is not None:
                    key_type = (
                        "full_assistant_ebnf"
                        if req.sampling_params.ebnf_full_assistant
                        else "ebnf"
                    )
                    key = (key_type, req.sampling_params.ebnf)
                elif req.sampling_params.structural_tag is not None:
                    key = ("structural_tag", req.sampling_params.structural_tag)
                key = self.grammar_backend.get_request_grammar_key(
                    key,
                    input_ids=req.origin_input_ids,
                    thinking_budget=self._get_request_thinking_budget(req),
                    answer_frame=get_request_answer_frame(
                        req.sampling_params.custom_params
                    ),
                )

                value, cache_hit = self.grammar_backend.get_cached_or_future_value(
                    key, req.require_reasoning
                )
                req.grammar = value

                if not cache_hit:
                    req.grammar_key = key
                    add_to_grammar_queue = True
                else:
                    if isinstance(
                        value, InvalidGrammarObject
                    ):  # We hit a cached invalid grammar.
                        error_msg = (
                            f"Failed to compile {key[0]} grammar: {value.error_message}"
                        )
                        req.set_finish_with_abort(error_msg)
                        if not getattr(value, "pp_local_error", False):
                            self._pp_agreed_rejected_reqs[id(req)] = req
                    else:
                        self._apply_request_reasoning_config(req)
        elif self._enable_strict_thinking:
            grammar_obj = self.grammar_backend.init_strict_reasoning_grammar(
                req.require_reasoning
            )
            if grammar_obj is not None:
                req.grammar = grammar_obj
                self._apply_request_reasoning_config(req)

        if add_to_grammar_queue:
            move([req], self.grammar_queue)

        return add_to_grammar_queue

    def get_ready_grammar_requests(self) -> List[Req]:
        """
        Return the requests whose grammar is ready, then those that timed out.
        They stay in grammar_queue for the caller to move into their queue.

        For PP0, DP/TP group rank i returns two sets ready_reqs_i,
        failed_reqs_i. ready_reqs_all = all_gather(ready_reqs_i) within
        PP0's DP/TP group. failed_reqs_all = all_gather(failed_reqs_i)
        within PP0's DP/TP group.

        ready_reqs = intersect(ready_reqs_all)
        failed_reqs = union(failed_reqs_all)

        PP0 then propagates the synced result to later PP ranks. Later PP
        ranks receive and apply the propagated ready/failed decision.
        """
        assert self.grammar_backend
        self._pp_agreed_rejected_reqs.clear()
        # Indices into this snapshot are synced across ranks.
        grammar_queue = list(self.grammar_queue)
        ready_req_idxs: set[int] = set()
        failed_req_idxs: set[int] = set()
        sync_groups = self._active_sync_groups()
        pp_sync_enabled = self.pp_size > 1 and self.pp_group is not None
        need_pre_resolve = bool(sync_groups) or pp_sync_enabled
        compile_error_msgs: dict[int, str] = {}
        cacheable_invalid_idxs: set[int] = set()
        unavailable_idxs: set[int] = set()

        if self.pp_rank == 0:
            # Poll for ready requests
            start_time = time.perf_counter()
            while time.perf_counter() - start_time < self.SGLANG_GRAMMAR_POLL_INTERVAL:
                for i, req in enumerate(grammar_queue):
                    if i in ready_req_idxs:
                        continue

                    if (
                        req.finished() or req.grammar is None
                    ):  # It is aborted by AbortReq
                        ready_req_idxs.add(i)
                        continue

                    assert isinstance(req.grammar, futures.Future), f"{req=}"
                    if req.grammar.done():
                        ready_req_idxs.add(i)
                        if need_pre_resolve:
                            resolved = self._resolve_future(req)
                            if resolved.error_msg is not None:
                                compile_error_msgs[i] = resolved.error_msg
                                if (
                                    resolved.status_code
                                    == HTTPStatus.SERVICE_UNAVAILABLE
                                ):
                                    unavailable_idxs.add(i)
                                if resolved.is_cacheable:
                                    cacheable_invalid_idxs.add(i)
                                else:
                                    failed_req_idxs.add(i)

                if len(ready_req_idxs) == len(grammar_queue):
                    break

                # Sleep a bit to avoid busy waiting
                time.sleep(self.SGLANG_GRAMMAR_POLL_INTERVAL / 10)

            # Check failed requests
            for i, req in enumerate(grammar_queue):
                if i not in ready_req_idxs:
                    # grammar_wait_ct is only updated on PP0; later PP ranks
                    # receive PP0's ready/failed decision through PP sync.
                    grammar_queue[i].grammar_wait_ct += 1
                    if (
                        grammar_queue[i].grammar_wait_ct
                        >= self.SGLANG_GRAMMAR_MAX_POLL_ITERATIONS
                    ):
                        # Timeout after max poll iterations
                        # The actual waiting time is SGLANG_GRAMMAR_MAX_POLL_ITERATIONS * max(SGLANG_GRAMMAR_POLL_INTERVAL, GPU_forward_batch_latency)
                        failed_req_idxs.add(i)

            # Sync along TP, then CP: their Cartesian product is one DP batch.
            synced_ready_req_idxs = ready_req_idxs
            synced_failed_req_idxs = failed_req_idxs
            synced_compile_errors = compile_error_msgs
            synced_cacheable_invalid = cacheable_invalid_idxs
            synced_unavailable_idxs = unavailable_idxs
            for sync_group, sync_size in sync_groups:
                all_gather_output = [None] * sync_size
                torch.distributed.all_gather_object(
                    all_gather_output,
                    (
                        synced_ready_req_idxs,
                        synced_failed_req_idxs,
                        synced_compile_errors,
                        synced_cacheable_invalid,
                        synced_unavailable_idxs,
                    ),
                    group=sync_group,
                )
                synced_ready_req_idxs = set.intersection(
                    *[x[0] for x in all_gather_output]
                )
                synced_failed_req_idxs = set.union(*[x[1] for x in all_gather_output])
                merged_compile_errors: dict[int, str] = {}
                for x in all_gather_output:
                    if len(x) > 2:
                        for idx, msg in x[2].items():
                            merged_compile_errors.setdefault(idx, msg)
                synced_compile_errors = merged_compile_errors
                if all(len(x) > 3 for x in all_gather_output):
                    synced_cacheable_invalid = set.intersection(
                        *[x[3] for x in all_gather_output]
                    )
                else:
                    synced_cacheable_invalid = set()
                if all(len(x) > 4 for x in all_gather_output):
                    synced_unavailable_idxs = set.union(
                        *[x[4] for x in all_gather_output]
                    )
                else:
                    synced_unavailable_idxs = set()
                synced_ready_req_idxs -= synced_failed_req_idxs

            if synced_failed_req_idxs:
                synced_ready_req_idxs -= synced_failed_req_idxs

            # Route rank-divergent invalid outcomes through the failed path so
            # every rank (including PP peers) aborts in lockstep without
            # polluting the grammar cache, while staggered cacheable invalid
            # grammars wait for slower peers to finish.
            if sync_groups and synced_compile_errors:
                divergent_errors = (
                    set(synced_compile_errors) & synced_ready_req_idxs
                ) - synced_cacheable_invalid
                synced_failed_req_idxs |= divergent_errors
                synced_ready_req_idxs -= synced_failed_req_idxs

            # Compute PP0 cache admission decisions via lock-free can_cache()
            # before PP sync so PP1+ does not wait on PP0 matcher copies or
            # cache mutations.
            ordered_ready_idxs = sorted(synced_ready_req_idxs)
            pp0_uncached_ready_idxs: set[int] = set()
            pp0_invalid_ready_idxs: set[int] = set()
            if pp_sync_enabled:
                can_cache = getattr(self.grammar_backend, "can_cache", None)
                for i in ordered_ready_idxs:
                    req = grammar_queue[i]
                    if req.finished() or req.grammar is None:
                        continue
                    resolved = self._resolve_future(req)
                    if isinstance(resolved.grammar, InvalidGrammarObject):
                        pp0_invalid_ready_idxs.add(i)
                    if resolved.error_msg is not None and not resolved.is_cacheable:
                        pp0_uncached_ready_idxs.add(i)
                    elif callable(can_cache) and not can_cache(
                        req.grammar_key, resolved.grammar
                    ):
                        pp0_uncached_ready_idxs.add(i)
            pp0_unavailable_failed_idxs = (
                synced_unavailable_idxs & synced_failed_req_idxs
            )
        else:
            synced_ready_req_idxs = ready_req_idxs
            synced_failed_req_idxs = failed_req_idxs
            synced_compile_errors = {}
            ordered_ready_idxs = []
            pp0_uncached_ready_idxs = set()
            pp0_invalid_ready_idxs = set()
            pp0_unavailable_failed_idxs = set()

        # Propagate PP0's grammar queue decision to later PP ranks.
        pp_data = self._pp_sync_ready_failed(
            synced_ready_req_idxs,
            synced_failed_req_idxs,
            pp0_uncached_ready_idxs,
            pp0_unavailable_failed_idxs,
            pp0_invalid_ready_idxs,
        )
        if len(pp_data) == 5:
            (
                synced_ready_req_idxs,
                synced_failed_req_idxs,
                synced_uncached_ready_idxs,
                synced_unavailable_failed_idxs,
                synced_invalid_ready_idxs,
            ) = pp_data
        elif len(pp_data) == 4:
            (
                synced_ready_req_idxs,
                synced_failed_req_idxs,
                synced_uncached_ready_idxs,
                synced_unavailable_failed_idxs,
            ) = pp_data
            synced_invalid_ready_idxs = set()
        else:
            synced_ready_req_idxs, synced_failed_req_idxs = pp_data
            synced_uncached_ready_idxs = set()
            synced_unavailable_failed_idxs = set()
            synced_invalid_ready_idxs = set()

        if self.pp_rank == 0:
            return_reqs = self._commit_ready_requests(
                grammar_queue,
                ordered_ready_idxs,
                synced_uncached_ready_idxs,
                invalid_ready_idxs=synced_invalid_ready_idxs,
            )
        else:
            # On later PP stages, peers resolve their own futures after PP0
            # admits the request. Agree on compilation errors across TP/CP
            # before caching or starting prefill, keeping synced_ready_req_idxs
            # intact so queue ordering matches PP0. Mirror PP0's cache admission
            # decision (synced_uncached_ready_idxs) so retries stay aligned on
            # every stage.
            ordered_ready_idxs = sorted(synced_ready_req_idxs)
            recovered_by_key: dict[tuple[str, str], _ResolvedGrammar] = {}
            if sync_groups and ordered_ready_idxs:
                pp_compile_errors: dict[int, str] = {}
                pp_unavailable_idxs: set[int] = set()
                for i in ordered_ready_idxs:
                    req = grammar_queue[i]
                    if req.finished() or req.grammar is None:
                        continue
                    resolved = self._resolve_future(
                        req, recovered_by_key=recovered_by_key
                    )
                    if resolved.error_msg is not None:
                        pp_compile_errors[i] = resolved.error_msg
                        if resolved.status_code == HTTPStatus.SERVICE_UNAVAILABLE:
                            pp_unavailable_idxs.add(i)
                synced_pp_errors, synced_pp_unavailable = self._sync_compile_errors(
                    sync_groups, pp_compile_errors, pp_unavailable_idxs
                )
                for i, err_msg in synced_pp_errors.items():
                    req = grammar_queue[i]
                    if req.finished() or req.grammar is None:
                        continue
                    resolved = self._resolved_futures.get(req.grammar)
                    local_obj = resolved.grammar if resolved is not None else None
                    err_status = (
                        HTTPStatus.SERVICE_UNAVAILABLE
                        if i in synced_pp_unavailable
                        else HTTPStatus.BAD_REQUEST
                    )
                    if not isinstance(local_obj, InvalidGrammarObject):
                        self._resolved_futures[req.grammar] = _ResolvedGrammar(
                            InvalidGrammarObject(err_msg),
                            err_msg,
                            False,
                            err_status,
                        )
                    elif resolved is not None and resolved.status_code != err_status:
                        self._resolved_futures[req.grammar] = _ResolvedGrammar(
                            local_obj,
                            resolved.error_msg,
                            resolved.is_cacheable,
                            err_status,
                        )
            return_reqs = self._commit_ready_requests(
                grammar_queue,
                ordered_ready_idxs,
                synced_uncached_ready_idxs,
                recovered_by_key=recovered_by_key,
                invalid_ready_idxs=synced_invalid_ready_idxs,
            )

        # Return failed requests
        for i in sorted(synced_failed_req_idxs):
            req = grammar_queue[i]
            return_reqs.append(req)
            if req.finished() or req.grammar is None:  # It is aborted by AbortReq
                if isinstance(req.grammar, futures.Future):
                    self._resolved_futures.pop(req.grammar, None)
                continue

            assert isinstance(req.grammar, futures.Future) and req.grammar_key
            resolved = self._resolved_futures.pop(req.grammar, None)
            req.grammar.cancel()
            status_code = (
                HTTPStatus.SERVICE_UNAVAILABLE
                if (
                    i in synced_unavailable_failed_idxs
                    or (
                        resolved is not None
                        and resolved.status_code == HTTPStatus.SERVICE_UNAVAILABLE
                    )
                )
                else HTTPStatus.BAD_REQUEST
            )
            # Not cached: timeouts and rank-local exceptions do not prove the
            # grammar is deterministically invalid across peers.
            if i in synced_compile_errors:
                local_obj = resolved.grammar if resolved is not None else None
                req.grammar = (
                    local_obj
                    if isinstance(local_obj, InvalidGrammarObject)
                    else InvalidGrammarObject(synced_compile_errors[i])
                )
                error_msg = (
                    f"Failed to compile {req.grammar_key[0]} grammar: "
                    f"{req.grammar.error_message}"
                )
            elif status_code == HTTPStatus.SERVICE_UNAVAILABLE:
                error_msg = (
                    f"Failed to compile {req.grammar_key[0]} grammar: "
                    "Grammar compilation queue is full"
                )
            else:
                error_msg = f"Grammar preprocessing timed out: {req.grammar_key=}"
            self._abort_req(req, error_msg, status_code)
            self._pp_agreed_rejected_reqs[id(req)] = req

        return return_reqs
