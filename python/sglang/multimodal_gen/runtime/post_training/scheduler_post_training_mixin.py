from __future__ import annotations

from typing import Any, List

import torch

from sglang.multimodal_gen.runtime.distributed import get_replica_group
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch


class SchedulerPostTrainingMixin:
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
        # Only reply after every consumer in this replica has finished reading
        # the producer's weights, including sequence-parallel workers in
        # separate TP groups. Using the replica group avoids deadlocking when
        # dp_size > 1 because SchedulerClient fans out control requests
        # sequentially across DP replicas.
        replica = get_replica_group()
        if replica.world_size > 1:
            failed = torch.tensor([int(not success)], dtype=torch.int32, device="cpu")
            torch.distributed.all_reduce(failed, group=replica.cpu_group)
            if success and failed.item():
                success = False
                message = "Another worker failed to update its weights"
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
