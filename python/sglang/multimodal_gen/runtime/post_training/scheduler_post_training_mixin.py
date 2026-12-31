from __future__ import annotations

from typing import Any, Callable, List

import torch.distributed as dist

from sglang.multimodal_gen.runtime.distributed import (
    get_replica_group,
    get_world_group,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


class SchedulerPostTrainingMixin:
    def _run_on_all_ranks(
        self, worker_op: Callable[[Any], tuple[bool, str]], req: Any
    ) -> OutputBatch:
        """Every rank joins the all-gather, even one whose op raised, and the
        request succeeds only if every rank succeeded."""
        try:
            own_result = worker_op(req)
        except Exception as e:
            own_result = False, f"{type(e).__name__}: {e}"

        world = get_world_group()
        all_results = [None] * world.world_size
        dist.all_gather_object(all_results, own_result, group=world.cpu_group)

        failures = [
            f"Rank {rank}: {message}"
            for rank, (success, message) in enumerate(all_results)
            if not success
        ]
        if failures:
            return OutputBatch(
                output={"success": False, "message": failures[0]}, error=failures[0]
            )
        _, message = own_result
        return OutputBatch(output={"success": True, "message": message})

    def _answer_for_replica(
        self, handler: Callable[[List[Any]], OutputBatch]
    ) -> Callable[[List[Any]], OutputBatch]:
        """``handler``, failing on every rank of the replica when it fails on any: only the
        first rank answers the client. The ranks of other replicas may not have the request
        yet, as it goes to one replica after another."""

        def handle(reqs: List[Any]) -> OutputBatch:
            try:
                own = handler(reqs)
            except Exception as e:
                logger.error("%s failed: %s", type(reqs[0]).__name__, e, exc_info=True)
                own = OutputBatch(error=f"{type(e).__name__}: {e}")
            own_error = own.error
            if own_error is None and not own.output["success"]:
                own_error = own.output["message"]

            replica = get_replica_group()
            errors = [None] * replica.world_size
            dist.all_gather_object(errors, own_error, group=replica.cpu_group)
            for rank, error in zip(replica.ranks, errors):
                if error is not None:
                    message = f"Rank {rank}: {error}"
                    return OutputBatch(
                        output={"success": False, "message": message}, error=message
                    )
            return own

        return handle

    def _handle_init_weights_update_group(self, reqs: List[Any]) -> OutputBatch:
        return self._run_on_all_ranks(self.worker.init_weights_update_group, reqs[0])

    def _handle_update_weights_from_distributed(self, reqs: List[Any]) -> OutputBatch:
        return self._run_on_all_ranks(
            self.worker.update_weights_from_distributed, reqs[0]
        )

    def _handle_destroy_weights_update_group(self, reqs: List[Any]) -> OutputBatch:
        return self._run_on_all_ranks(self.worker.destroy_weights_update_group, reqs[0])

    def _handle_update_weights_from_disk(self, reqs: List[Any]) -> OutputBatch:
        req = reqs[0]
        success, message = self.worker.update_weights_from_disk(
            model_path=req.model_path,
            flush_cache=req.flush_cache,
            target_modules=req.target_modules,
        )
        return OutputBatch(
            output={"success": success, "message": message},
            error=None if success else message,
        )

    def _handle_update_weights_from_tensor(self, reqs: List[Any]) -> OutputBatch:
        req = reqs[0]
        success, message = self.worker.update_weights_from_tensor(req)
        return OutputBatch(
            output={"success": success, "message": message},
            error=None if success else message,
        )

    def _handle_update_weights_from_tensor_checker(
        self, reqs: List[Any]
    ) -> OutputBatch:
        req = reqs[0]
        success, message = self.worker.update_weights_from_tensor_checker(req)
        return OutputBatch(
            output={"success": success, "message": message},
            error=None if success else message,
        )

    def _handle_get_weights_checksum(self, reqs: List[Any]) -> OutputBatch:
        req = reqs[0]
        checksums = self.worker.get_weights_checksum(module_names=req.module_names)
        return OutputBatch(output=checksums)
