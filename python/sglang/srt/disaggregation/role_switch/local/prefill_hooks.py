"""Local bootstrap, completion and send eligibility, without result-handler copies."""

import logging

from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.managers.scheduler_components.request_list import move

logger = logging.getLogger(__name__)


def real(req):
    return req.bootstrap_host != FAKE_BOOTSTRAP_HOST


def sender(original, queue, req, num_kv_heads):
    if not real(req):
        return original(queue, req, num_kv_heads)
    req.disagg_kv_sender = None
    req.pending_bootstrap = False


def abort(original, queue, recv_req):
    for req in list(queue.queue):
        if real(req) and recv_req.matches(req.rid):
            queue.scheduler.request_retirer.abort(
                req, finished_reason=recv_req.finished_reason
            )
    return original(queue, recv_req)


def abort_candidates(original, queue):
    return [req for req in original(queue) if not real(req)]


def bootstrap(original, queue, dst, polls=None):
    carried = []
    if polls is None:
        queue.admit_room_waiters()
    for req in list(queue.queue):
        if not real(req):
            continue
        req.start_send_idx = req.disagg_decode_prefix_len = 0
        req.pending_bootstrap = False
        req.prefill_attempt_count += 1
        if req.time_stats.wait_queue_entry_time <= 0:
            req.time_stats.set_wait_queue_entry_time()
        req.arrival_processed_tokens = queue.scheduler.processed_tokens_counter
        carried.append(req)
    move(carried, dst)
    if not queue.queue:
        return carried
    return carried + original(queue, dst, polls)


def resolve_waiting(original, scheduler):
    return [req for req in original(scheduler) if not real(req)]


def needs_result_metadata(original, scheduler, req):
    return real(req) or original(scheduler, req)


def complete(original, scheduler, req):
    result = original(scheduler, req)
    # checkpoint_disagg_prefill is also called for the in-flight chunked_req
    # (process_prefill_chunk) and while resolving a parked bootstrap
    # (handle_pending_bootstrap). Only the final-chunk completion path in
    # process_batch_result_disagg_prefill consumes the request; parking there
    # must not disturb a chunked_req that is still being computed.
    if not real(req) or req is scheduler.chunked_req or req.pending_bootstrap:
        return result
    from sglang.srt.disaggregation.role_switch.local.role_switch_eagle import (
        own_prefill_metadata,
    )

    try:
        own_prefill_metadata(scheduler, req)
    except Exception as exc:
        # Ownership/copy/validation may fail with more than the currently known
        # sidecar errors. Keep this boundary narrow; process BaseExceptions and
        # unrelated native completion failures must not become request aborts.
        # This is the final-result path: native retirement can now release KV.
        # One bad rank must also stop the all-rank role transaction; local abort
        # alone would let peers enter D with a different carry/owner set.
        scheduler._pd_role_switch_unhealthy = True
        logger.exception(
            "Local EAGLE completion failed for %s; switching disabled", req.rid
        )
        try:
            from http import HTTPStatus

            from sglang.srt.disaggregation.utils import prepare_abort

            prepare_abort(
                req,
                f"Local EAGLE carry metadata invalid: {exc}",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            if not scheduler._retire_aborted_prefill_result(req):
                # A malformed result may already lack KV/metadata, but its
                # launched owner still has to leave through the native retirer.
                scheduler.request_retirer.release(req, checkpoint=False)
            req.time_stats.set_completion_time()
            scheduler.output_streamer.stream_output([req], req.return_logprob)
        except Exception:
            # Retain the unhealthy fence if cleanup/output itself fails. Never
            # claim reusable resources, force-drop owners or unwind this batch.
            logger.exception("Local EAGLE failure retirement failed for %s", req.rid)
        return True  # consumed failure: never fall through to KV sending/parking
    scheduler.release_prefill_sender(req, abort_sender=True)
    move([req], scheduler.disagg_carry_queue)
    req.time_stats.set_prefill_transfer_queue_entry_time()
    logger.info("Local role switch: parked prefilled request %s", req.rid)
    return True


def eligible(original, scheduler, req):
    return not real(req) and original(scheduler, req)


def send(original, scheduler, req, *args, **kwargs):
    if not real(req):
        return original(scheduler, req, *args, **kwargs)


def retry(original, scheduler, req):
    result = original(scheduler, req)
    if real(req):
        req.pending_bootstrap = False
        bootstrap = scheduler.disagg_prefill_bootstrap_queue.queue
        # Core retry may already choose bootstrap after exhausting attempts.
        # move() deliberately rejects moving into the current owner list.
        if req.owner_list is not bootstrap:
            move([req], bootstrap)
    return result


def answered(original, req, **kwargs):
    # Local requests have an in-instance decode owner, even with no host.
    # Preserve the upstream fake/health path and its keyword-only facts.
    return not real(req) and original(req, **kwargs)
