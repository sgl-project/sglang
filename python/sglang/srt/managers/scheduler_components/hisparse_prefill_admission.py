"""Prefill admission with a shared HiCache hot-buffer reservation."""

from contextlib import ExitStack, nullcontext

from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)


class HiSparseHiCachePrefillAdder(PrefillAdder):
    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        self._backend = self.tree_cache.hisparse_hicache_backend
        self._idle = not (
            has_chunked_req
            or self.can_run_list
            or (self.running_batch is not None and self.running_batch.reqs)
            or self.kv_awaiting_transfer
            or self._backend.pending
        )
        self._kv_capacity_failure = (
            AddReqResult.UNSCHEDULABLE if self._idle else AddReqResult.NO_TOKEN
        )
        self._force_resident = False
        with ExitStack() as self._rollback:
            return super().add_one_req(req, has_chunked_req, truncation_align_size)

    def _select_prefill_admission(self, req, *, total_tokens, **kwargs):
        max_new = self._swa_new_tokens(req)
        # After load-back, an existing reservation already counts in the allocator.
        temp = self._backend.temp_tokens_required(req, max_new_tokens=max_new)
        select = super()._select_prefill_admission
        admission = select(req, total_tokens=total_tokens + temp, **kwargs)
        if (
            admission in (AddReqResult.NO_TOKEN, AddReqResult.UNSCHEDULABLE)
            and self._idle
            and temp
            and self._backend.fits_gpu_resident(req, max_new_tokens=max_new)
        ):
            self._force_resident = True
            return select(req, total_tokens=total_tokens, **kwargs)
        return admission

    def _prepare_prefill_resources(self, req, state_slots):
        failure = super()._prepare_prefill_resources(req, state_slots)
        if failure is not None:
            return failure

        already_reserved = req.rid in self._backend.pending
        # Reserving hot slots can evict host leaves. Pin the match before H2D.
        with (
            self._lock_node(req.best_match_node, lock_host=True)
            if req.needs_host_load_back()
            else nullcontext()
        ):
            reserved = self._backend.reserve_prefill(
                req,
                max_new_tokens=self._swa_new_tokens(req),
                allow_resident=self._idle,
                force_resident=self._force_resident,
            )
        if not reserved:
            return self._kv_capacity_failure
        if not already_reserved:
            self._rollback.callback(self._backend.release_prefill, req.rid)
        return None

    def _commit_prefill_admission(self, req, admission, state_slots):
        super()._commit_prefill_admission(req, admission, state_slots)
        self._rollback.pop_all()
