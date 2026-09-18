from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.multimodal_gen.runtime.distributed import (
    get_tp_rank,
    get_tp_world_size,
    get_world_group,
)
from sglang.multimodal_gen.runtime.loader.weight_utils import compute_weights_checksum
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.writeback import (
    iter_materialized_weights,
)
from sglang.multimodal_gen.runtime.platforms import (
    current_platform as diffusion_platform,
)
from sglang.multimodal_gen.runtime.post_training.tensor_update_checker import (
    TensorUpdateChecker,
)
from sglang.multimodal_gen.runtime.post_training.weights_updater import (
    WeightsUpdater,
    get_updatable_modules,
)
from sglang.srt.platforms import current_platform
from sglang.srt.utils import MultiprocessingSerializer
from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions
from sglang.srt.utils.xpu_tensor_shm import release_unread, shared_reader_segments

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.entrypoints.post_training.io_struct import (
        UpdateWeightFromTensorCheckerReqInput,
        UpdateWeightFromTensorReqInput,
    )


def _normalize_gpu_uuid(uuid: str) -> str:
    # NVML prefixes uuids with "GPU-"/"MIG-"; torch device properties do not.
    return uuid.removeprefix("MIG-").removeprefix("GPU-").lower()


def _on_xpu() -> bool:
    """Whether this server runs on XPU. The selected platform's device type, not
    hardware availability: a CPU backend on an XPU host stages nothing."""
    return diffusion_platform.is_device_type("xpu")


def _shared_segments_error(payloads: list) -> str | None:
    """Refuse payloads that share a segment their reader unlinks: the first
    worker to read it unlinks it, and the next finds it gone after the first
    may already have replied success. A repeated payload, ``[payload] * n``,
    does this outside a producer-owned block."""
    if shared := shared_reader_segments(payloads):
        return (
            f"serialized_named_tensors share staged XPU tensor segments {shared}, "
            f"which only one worker can read: serialize each worker's payload "
            f"separately"
        )
    return None


class GPUWorkerPostTrainingMixin:
    def update_weights_from_disk(
        self,
        model_path: str,
        flush_cache: bool = True,
        target_modules: list[str] | None = None,
    ) -> tuple[bool, str]:
        if not self.pipeline:
            return False, "Pipeline is not initialized"

        self._restore_server_lora()
        updater = WeightsUpdater(self.pipeline)
        success, message = updater.update_weights_from_disk(
            model_path,
            flush_cache=flush_cache,
            target_modules=target_modules,
        )
        if success:
            self.server_args.model_path = model_path
            self.pipeline.model_path = model_path
        return success, message

    def update_weights_from_tensor(
        self,
        req: UpdateWeightFromTensorReqInput,
    ) -> tuple[bool, str]:
        if not self.pipeline:
            return False, "Pipeline is not initialized"

        payload, error = self._select_own_gpu_payload(
            payloads=req.serialized_named_tensors,
            payload_gpu_uuids=req.payload_gpu_uuids,
        )
        if error is not None:
            self._release_refused_payloads(req)
            return False, error

        monkey_patch_torch_reductions()
        try:
            named_tensors = MultiprocessingSerializer.deserialize(payload)
        except Exception as e:
            # A read stopping partway leaves the rest of this worker's XPU
            # staging with no reader; release it (what was read is gone already).
            release_unread(payload)
            return False, f"Failed to deserialize serialized_named_tensors: {e}"

        self._restore_server_lora()
        updater = WeightsUpdater(self.pipeline)
        return updater.update_weights_from_tensor(
            named_tensors=named_tensors,
            load_format=req.load_format,
            target_modules=req.target_modules,
            weight_update_mode=req.weight_update_mode,
            lora_alpha=req.lora_alpha,
            lora_rank=req.lora_rank,
        )

    def update_weights_from_tensor_checker(
        self,
        req: UpdateWeightFromTensorCheckerReqInput,
    ) -> tuple[bool, str]:
        if not self.pipeline:
            return False, "Pipeline is not initialized"

        checker = TensorUpdateChecker(self.pipeline)
        result = checker.verify_across_tp(
            target_module=req.target_module,
            expected_named_tensors_sha256=req.expected_named_tensors_sha256,
            tp_rank=get_tp_rank(),
            tp_world_size=get_tp_world_size(),
            tp_cpu_group=self.tp_cpu_group,
            tp_root_rank=self.tp_group.first_rank,
        )
        if self.sp_group.world_size == 1:
            return result

        import torch

        is_sp_root = self.sp_group.rank_in_group == 0
        gathered_results = [None] * self.sp_group.world_size if is_sp_root else None
        torch.distributed.gather_object(
            result,
            gathered_results,
            dst=self.sp_group.first_rank,
            group=self.sp_cpu_group,
        )

        final_result = None
        if is_sp_root:
            failures = [
                (rank, message)
                for rank, (success, message) in enumerate(gathered_results)
                if not success
            ]
            if failures:
                rank, message = failures[0]
                if len(failures) == 1:
                    final_result = (False, f"SP rank {rank}: {message}")
                else:
                    final_result = (
                        False,
                        f"{len(failures)} SP ranks failed update_weight_from_tensor_checker; "
                        f"first failure on rank {rank}: {message}",
                    )
            else:
                final_result = result

        final_result_holder = [final_result]
        torch.distributed.broadcast_object_list(
            final_result_holder,
            src=self.sp_group.first_rank,
            group=self.sp_cpu_group,
        )
        return final_result_holder[0]

    def get_weights_checksum(
        self, module_names: list[str] | None = None
    ) -> dict[str, str]:
        if not self.pipeline:
            return {"error": "Pipeline is not initialized"}

        all_modules = get_updatable_modules(self.pipeline)
        names = module_names if module_names is not None else list(all_modules.keys())

        checksums: dict[str, str] = {}
        for name in names:
            module = all_modules.get(name)
            if module is None:
                checksums[name] = "not_found"
                continue
            checksums[name] = compute_weights_checksum(
                iter_materialized_weights(module)
            )
        return checksums

    def _release_refused_payloads(self, req: UpdateWeightFromTensorReqInput) -> None:
        """Unlink the XPU staging of a request the workers turned down.

        On XPU every worker turns a request down alike -- the selection checks
        only what all of them see the same way -- so none reads a payload, and
        the first worker releases them all.
        """
        if not _on_xpu() or get_world_group().rank_in_group != 0:
            return
        payloads = req.serialized_named_tensors
        if isinstance(payloads, (str, bytes, bytearray, memoryview)):
            payloads = [payloads]  # sent bare, not in a list
        elif not isinstance(payloads, list):
            return
        for payload in payloads:
            release_unread(payload)

    def gather_worker_gpu_uuids(self) -> None:
        """Record every worker's GPU, in world-rank order, for the XPU payload
        checks.

        Call it at init, which every rank of every replica runs in lockstep. A
        request handler cannot gather over the world: DP replicas receive a
        control request one after another, so the first would wait for ranks
        that have not received it yet.
        """
        if not _on_xpu():
            return
        own_gpu_uuid = self._own_gpu_uuid()
        world_group = get_world_group()
        gathered = [own_gpu_uuid]
        if world_group.world_size > 1:
            import torch

            gathered = [None] * world_group.world_size
            torch.distributed.all_gather_object(
                gathered, own_gpu_uuid, group=world_group.cpu_group
            )
        self._worker_gpu_uuids = gathered

    def _own_gpu_uuid(self) -> str:
        # The XPU checks follow the selected diffusion platform, so the GPU they
        # compare must come from it too: on a host with another accelerator,
        # the srt platform can name a device this worker does not run on. The
        # other diffusion platforms do not all implement get_device_uuid, so
        # they keep the srt lookup.
        platform = diffusion_platform if _on_xpu() else current_platform
        return _normalize_gpu_uuid(platform.get_device_uuid(self.local_rank))

    def _select_own_gpu_payload(
        self,
        payloads: list,
        payload_gpu_uuids: list[str] | None,
    ) -> tuple[object | None, str | None]:
        if not isinstance(payloads, list):
            return None, "serialized_named_tensors must be a list"
        if not payloads:
            return None, "serialized_named_tensors is required"

        on_xpu = _on_xpu()
        if payload_gpu_uuids is None:
            # Unlabeled fallback: world rank equals tp rank for tp-only runs.
            if len(payloads) == 1:
                if on_xpu and (world_size := get_world_group().world_size) > 1:
                    # An XPU payload is staged through shared memory its one
                    # reader unlinks, so the first worker to read a shared one
                    # would leave the others nothing -- and only one replies.
                    return None, (
                        f"serialized_named_tensors needs one payload per worker "
                        f"(world_size {world_size}) on XPU, got 1"
                    )
                return payloads[0], None
            world_group = get_world_group()
            if len(payloads) != world_group.world_size:
                return None, (
                    f"serialized_named_tensors size must be 1 or world_size "
                    f"({world_group.world_size}), got {len(payloads)}"
                )
            if on_xpu and (error := _shared_segments_error(payloads)):
                return None, error
            return payloads[world_group.rank_in_group], None

        # Checked first: the checks below would raise on a label of another
        # type, which skipped the release of a refused request's payloads.
        if not isinstance(payload_gpu_uuids, (list, tuple)) or not all(
            isinstance(uuid, str) for uuid in payload_gpu_uuids
        ):
            return None, (
                f"payload_gpu_uuids must be a list of GPU UUID strings, "
                f"got {payload_gpu_uuids!r}"
            )
        if len(payload_gpu_uuids) != len(payloads):
            return None, (
                f"payload_gpu_uuids needs one entry per payload, "
                f"got {len(payload_gpu_uuids)} for {len(payloads)} payloads"
            )

        own_gpu_uuid = self._own_gpu_uuid()
        normalized_uuids = [_normalize_gpu_uuid(uuid) for uuid in payload_gpu_uuids]
        if on_xpu:
            # An XPU payload is read once, by the worker whose GPU it names, so
            # each worker needs exactly one: an unclaimed payload would never be
            # unlinked, and a worker without one would keep its old weights
            # behind the first worker's success reply. Every worker checks the
            # same labels against the same GPUs, so all turn a request down alike.
            worker_uuids = getattr(self, "_worker_gpu_uuids", None)
            if worker_uuids is None:
                return None, (
                    "payload_gpu_uuids cannot be checked on XPU: the workers' "
                    "GPUs were not gathered at init (gather_worker_gpu_uuids)"
                )
            if len(set(worker_uuids)) != len(worker_uuids) or sorted(
                normalized_uuids
            ) != sorted(worker_uuids):
                return None, (
                    f"payload_gpu_uuids must name each worker's GPU exactly once "
                    f"on XPU (workers' GPUs {worker_uuids}), got {payload_gpu_uuids}"
                )
            if error := _shared_segments_error(payloads):
                return None, error
        if own_gpu_uuid not in normalized_uuids:
            return None, (
                f"no payload was exported from this worker's GPU {own_gpu_uuid}, "
                f"got {payload_gpu_uuids}"
            )
        return payloads[normalized_uuids.index(own_gpu_uuid)], None
