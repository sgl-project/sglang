"""Process checkpoint state of one scheduler.

An external orchestrator captures the whole process once it is prepared,
then restores it, in a process started from the capture or in place. The
scheduler goes running -> preparing -> prepared -> running any number of
times, or ends in failed. Repeated calls are no-ops.

The tokenizer pauses generation as /pause_generation does before preparing,
and continues it after restoring, so clients see a paused server in between.
Prepare waits for the paused scheduler to go idle, then releases the KV cache.
Weights stay on the GPU. Restore brings the KV cache back. NIXL workers
can be captured only at startup, before restore starts the transport.

With pipeline parallelism, only the first stage runs the lifecycle and answers.
It sends each release or resume down the request relay as a probe, and every
stage takes that step together at the end of the iteration, so the first
stage's state is the whole pipeline's.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Set

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.disaggregation.utils import TransferBackend
from sglang.srt.managers.io_struct import (
    CheckpointReqInput,
    CheckpointReqOutput,
    CheckpointReqType,
    CheckpointState,
    ReleaseMemoryOccupationReqInput,
    ReleaseMemoryOccupationReqOutput,
    ResumeMemoryOccupationReqInput,
)

if TYPE_CHECKING:
    from sglang.srt.disaggregation.decode import DecodePreallocQueue
    from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue

logger = logging.getLogger(__name__)


class SchedulerCheckpointManager:
    def __init__(
        self,
        *,
        enable_memory_saver: bool,
        offload_tags: Set[str],
        is_engine_paused: Callable[[], bool],
        is_fully_idle: Callable[..., bool],
        release_memory_occupation: Callable[
            [ReleaseMemoryOccupationReqInput], ReleaseMemoryOccupationReqOutput
        ],
        resume_memory_occupation: Callable[[ResumeMemoryOccupationReqInput], None],
        all_gather_object: Callable[[Any], List[Any]],
        send_output: Callable[[CheckpointReqOutput, CheckpointReqInput], None],
        pp_rank: Optional[int] = None,
        nixl_queue: PrefillBootstrapQueue | DecodePreallocQueue | None = None,
    ) -> None:
        self._enable_memory_saver = enable_memory_saver
        # Live view of the memory regions released through the admin API.
        self._offload_tags = offload_tags
        self._is_engine_paused = is_engine_paused
        self._is_fully_idle = is_fully_idle
        self._release_memory_occupation = release_memory_occupation
        self._resume_memory_occupation = resume_memory_occupation
        # Over the ranks that run a control request in the same step.
        self._all_gather_object = all_gather_object
        # Answers the restores deferred to a pipeline step.
        self._send_output = send_output
        self._pp_rank = pp_rank
        self._nixl_queue = nixl_queue
        self.nixl_pending = (
            nixl_queue is not None
            and nixl_queue.transfer_backend == TransferBackend.FAKE
        )
        # Orchestrators redeliver restore, so several can wait for one step.
        self._pp_restore_reqs: List[CheckpointReqInput] = []
        self.state = CheckpointState.RUNNING
        self._error = ""

    def handle(self, recv_req: CheckpointReqInput) -> Optional[CheckpointReqOutput]:
        # Probes run at the end of the iteration, in run_pp_step. Later stages
        # take only the steps the first stage sends.
        if recv_req.pp_probe or self._pp_rank not in (None, 0):
            return None
        # STATE reports whether PREPARE would be refused. Repeats are no-ops.
        success, message = True, ""
        if self.state == CheckpointState.FAILED:
            success = False
        elif recv_req.req_type == CheckpointReqType.RESTORE:
            if self.state == CheckpointState.PREPARING:
                success, message = False, "Cannot restore while preparing"
            elif self.state == CheckpointState.PREPARED:
                if self._pp_rank is not None:
                    # Answered once every stage has resumed.
                    self._pp_restore_reqs.append(recv_req)
                    return None
                self._finish(CheckpointReqType.RESTORE, self._resume())
        elif self.state == CheckpointState.RUNNING:
            if not self._enable_memory_saver:
                success = False
                message = "Preparing for a checkpoint requires --enable-memory-saver"
            elif self._offload_tags:
                success = False
                message = f"Memory is already released: {sorted(self._offload_tags)}"
            elif self._nixl_queue is not None and not self.nixl_pending:
                success = False
                message = (
                    "Cannot checkpoint a running NIXL transport. Use "
                    "--checkpoint-prepare-on-startup and capture before the first restore"
                )
            elif self._is_engine_paused() and not self._is_drained():
                # A paused scheduler no longer advances its grammar, KV transfer
                # or HiCache queues, so a retract pause not idle now never is.
                success = False
                message = (
                    "Cannot drain a retract pause while requests wait on grammar, "
                    "KV transfer or HiCache work. Use mode=abort"
                )
            elif recv_req.req_type == CheckpointReqType.PREPARE:
                logger.info("Preparing for a process checkpoint")
                self.state = CheckpointState.PREPARING
                self.check_pending()
        out = CheckpointReqOutput(
            success=success, message=message or self._error, state=self.state
        )
        # Only the first TP rank replies to the tokenizer, so it reports them all.
        # Every TP rank handles this request in the same scheduler iteration.
        return CheckpointReqOutput.merge(self._all_gather_object(out))

    def check_pending(self) -> None:
        """Finish preparing once the drain is complete."""
        if self._pp_rank is not None or self.state != CheckpointState.PREPARING:
            return
        # The release runs collectives, so every rank enters it or none does.
        if all(self._all_gather_object(self._is_drained())):
            # A failed release must keep every NIXL rank out of the restore
            # collectives, even if the orchestrator sends restore anyway.
            error = self._sync_error(self._release(), all_stages=None)
            self._finish(CheckpointReqType.PREPARE, error)

    def pp_step(self, all_ranks: Callable[[bool], bool]) -> Optional[CheckpointReqType]:
        """On the first stage, the step to send down the pipeline this iteration.
        `all_ranks` is True only if it is True on every rank of this stage."""
        if self._pp_restore_reqs:
            return CheckpointReqType.RESTORE
        # The step waits on every stage, so send it only from an idle first stage.
        if self.state == CheckpointState.PREPARING and all_ranks(self._is_drained()):
            return CheckpointReqType.PREPARE
        return None

    def run_pp_step(
        self, step: CheckpointReqType, all_stages: Callable[[bool], bool]
    ) -> None:
        """On every stage, at the end of the iteration the first stage sent
        `step`. `all_stages` is True only if it is True on every stage."""
        if step == CheckpointReqType.PREPARE:
            # A stage may still be busy; the first stage sends the step again.
            if not all_stages(self._is_drained()):
                return
            error = self._sync_error(self._release(), all_stages)
        else:
            error = self._resume(all_stages)
        if self._pp_rank != 0:
            return
        self._finish(step, error)
        if step == CheckpointReqType.RESTORE:
            out = CheckpointReqOutput(
                success=True, message=self._error, state=self.state
            )
            for req in self._pp_restore_reqs:
                self._send_output(out, req)
            self._pp_restore_reqs = []

    def _release(self) -> Optional[str]:
        try:
            out = self._release_memory_occupation(
                ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
            )
            if not out.success:
                raise RuntimeError(out.message)
        except Exception as e:
            logger.exception("Failed to release the KV cache")
            return str(e)
        return None

    def _sync_error(
        self, error: Optional[str], all_stages: Optional[Callable[[bool], bool]]
    ) -> Optional[str]:
        if all_stages is not None:
            if not all_stages(error is None) and error is None:
                return "Failed on another scheduler rank"
            return error
        if self._nixl_queue is None:
            return error
        errors = self._all_gather_object(error)
        return next((e for e in errors if e is not None), None)

    def _resume(
        self, all_stages: Optional[Callable[[bool], bool]] = None
    ) -> Optional[str]:
        logger.info("Restoring from a process checkpoint")
        error = None
        try:
            self._resume_memory_occupation(
                ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
            )
        except Exception as e:
            logger.exception("Failed to resume the KV cache")
            error = str(e)

        # Start NIXL only once every rank has resumed the buffers it will register.
        error = self._sync_error(error, all_stages)
        if error is not None or self._nixl_queue is None:
            return error

        try:
            self._nixl_queue.start_kv_transport(TransferBackend.NIXL)
        except Exception as e:
            logger.exception("Failed to start the NIXL transport")
            error = str(e)
        error = self._sync_error(error, all_stages)
        self.nixl_pending = error is not None
        return error

    def _finish(self, step: CheckpointReqType, error: Optional[str]) -> None:
        if error is not None:
            self.state = CheckpointState.FAILED
            action = (
                "prepare for" if step == CheckpointReqType.PREPARE else "restore from"
            )
            self._error = f"Failed to {action} the checkpoint: {error}"
        elif step == CheckpointReqType.PREPARE:
            self.state = CheckpointState.PREPARED
            logger.info("Prepared for a process checkpoint")
        else:
            self.state = CheckpointState.RUNNING

    def _is_drained(self) -> bool:
        # Same idle condition as release_memory_occupation checks.
        return self._is_fully_idle(ignore_waiting=self._is_engine_paused())
