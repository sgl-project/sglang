from __future__ import annotations

import contextlib
import functools
import gc
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Tuple, Union

import torch

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.model_loader.loader import (
    DefaultModelLoader,
    _modules_with_quant_method,
    device_loading_context,
    get_model_loader,
    post_load_weights,
    refresh_gemma_weights,
)
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    get_pp_stage_load_group,
    partial_weight_update,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_exec, get_model, get_parallel
from sglang.srt.utils import (
    MultiprocessingSerializer,
    dynamic_import,
    get_available_gpu_memory,
    init_custom_process_group,
)
from sglang.srt.utils.network import NetworkAddress
from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions
from sglang.srt.weight_sync.tensor_bucket import (
    FlattenedTensorBucket,
    FlattenedTensorMetadata,
)

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


def _unsupported_derived_weight_cache_error(
    model: Optional[torch.nn.Module] = None,
) -> Optional[str]:
    """Reject online weight updates that derived-weight caches cannot survive.

    Compensated mHC projections and HPC-Ops bf16xfp32 GEMM retain derived
    weight splits that in-place loader writes do not refresh. Model-owned
    caches can also declare this constraint via ``_derived_weight_cache_error``.
    Reject before writing weights to avoid serving stale cached values,
    including references retained by captured CUDA graphs. These constraints
    must be startup-determined and rank-uniform so all workers reject together.
    """
    if model is not None and any(
        getattr(module, "_hc_attn_tf32_parts", None) is not None
        or getattr(module, "_hc_ffn_tf32_parts", None) is not None
        or getattr(module, "_hc_attn_bf16_parts", None) is not None
        or getattr(module, "_hc_ffn_bf16_parts", None) is not None
        for module in model.modules()
    ):
        return (
            "Online weight updates are not supported while compensated mHC "
            "weight splits are active: captured CUDA graphs retain these derived "
            "weights. Restart with SGLANG_OPT_DEEPGEMM_HC_PRENORM=0 to use "
            "online weight updates."
        )

    if model is not None:
        # Model-owned caches can publish the same rank-uniform constraint
        # without importing individual model implementations in the updater.
        for module in model.modules():
            reason = getattr(module, "_derived_weight_cache_error", None)
            if reason is not None:
                return reason
    from sglang.kernels.ops.gemm.bf16_fp32 import hpc_bf16xfp32_gemm_enabled

    if hpc_bf16xfp32_gemm_enabled():
        return (
            "Online weight updates are not supported while the HPC-Ops "
            "bf16xfp32 GEMM optimization is enabled: the cached weight "
            "split would keep serving the old weights."
        )
    return None


def _direct_weight_update_error(model: torch.nn.Module) -> Optional[str]:
    """Direct updates skip the model's ``load_weights`` and ``post_load_weights``,
    so buffers those hooks rebuild in place would keep serving the old weights."""
    for module in model.modules():
        reason = getattr(module, "_direct_weight_update_error", None)
        if reason is not None:
            return reason
    return None


@dataclass(frozen=True, slots=True, kw_only=True)
class WeightUpdater:
    tp_rank: int
    device: str
    gpu_id: int
    model_config: ModelConfig
    custom_weight_loaders: dict
    get_model: Callable[[], Any]
    update_model_fields: Callable[..., None]
    recapture_cuda_graph: Callable[[], None]
    get_model_runner: Callable[[], ModelRunner]
    _model_update_group: dict = field(default_factory=dict)
    _m2n_receivers: dict = field(default_factory=dict)

    def init_weights_update_group(
        self,
        master_address,
        master_port,
        rank_offset,
        world_size,
        group_name,
        backend="nccl",
        m2n_manifest=None,
    ):
        """Initialize the Torch process group for model parameter updates.

        `_model_update_group` is used in the RLHF workflow, where rank
        0 is the actor model in the training engine, and the other ranks are
        the inference engine, which is used for rollout.

        In the RLHF workflow, the training engine updates the model
        weights/parameters online, and broadcasts them to the inference
        engine through the `_model_update_group` process group.
        """
        assert torch.distributed.is_initialized(), (
            "Default torch process group must be initialized"
        )
        assert group_name != "", "Group name cannot be empty"

        rank = rank_offset + self.tp_rank

        logger.info(
            f"init custom process group: master_address={master_address}, master_port={master_port}, "
            f"rank_offset={rank_offset}, rank={rank}, world_size={world_size}, group_name={group_name}, backend={backend}"
        )

        try:
            na = NetworkAddress(master_address, master_port)
            pg_options = None
            if m2n_manifest is not None:
                pg_options = torch.distributed.ProcessGroupNCCL.Options()
                pg_options.config.blocking = 1
            pg = init_custom_process_group(
                backend=backend,
                init_method=na.to_tcp(),
                world_size=world_size,
                rank=rank,
                group_name=group_name,
                pg_options=pg_options,
            )
            self._model_update_group[group_name] = pg
            if m2n_manifest is not None:
                from sglang.srt.weight_sync.nccl_m2n import NcclM2NReceiver

                ps = get_parallel()
                moe = get_exec().moe
                self._m2n_receivers[group_name] = NcclM2NReceiver(
                    pg=pg,
                    manifest=m2n_manifest,
                    model=self.get_model(),
                    device=torch.device(self.device),
                    topology={
                        "tp_rank": self.tp_rank,
                        "tp_size": ps.tp_size,
                        "moe_ep_rank": ps.moe_ep_rank,
                        "moe_ep_size": ps.moe_ep_size,
                        "moe_tp_rank": ps.moe_tp_rank,
                        "moe_tp_size": ps.moe_tp_size,
                        "dp_rank": ps.dp_rank or 0,
                        "dp_size": ps.dp_size,
                        "pp_rank": ps.pp_rank,
                        "pp_size": ps.pp_size,
                    },
                    static_expert_placement=(
                        not moe.enable_eplb
                        and moe.elastic_ep_backend is None
                        and moe.init_expert_location == "trivial"
                        and moe.ep_num_redundant_experts == 0
                    ),
                )
                # Let every peer complete the communicator warm-up before
                # returning a model-specific rejection to the trainer.
                rejection = self.load_rejection("init_weights_update_group")
                if rejection:
                    return False, rejection
                return True, "Succeeded to initialize NCCL M2N process group."
            return True, "Succeeded to initialize custom process group."
        except Exception as e:
            message = f"Failed to initialize custom process group: {e}."
            logger.error(message)
            return False, message

    def destroy_weights_update_group(self, group_name):
        try:
            if group_name not in self._model_update_group:
                return False, "The group to be destroyed does not exist."
            if group_name in self._m2n_receivers:
                # The native cache spans all PP communicators. Drain every
                # stream and release that cache while all groups are alive.
                # Each destroy RPC still owns just its named process group.
                for receiver in self._m2n_receivers.values():
                    if receiver.stream is not None:
                        receiver.stream.synchronize()
                for receiver in self._m2n_receivers.values():
                    receiver.destroy()
                self._m2n_receivers.clear()
            torch.distributed.destroy_process_group(
                self._model_update_group[group_name]
            )
            self._model_update_group.pop(group_name)
            return True, "Succeeded to destroy custom process group."
        except Exception as e:
            message = f"Failed to destroy custom process group: {e}."
            logger.error(message)
            return False, message

    def _assert_weight_cache_inactive(self: WeightUpdater, op: str) -> None:
        """Reject weight mutations while the CUDA IPC weight cache is active:
        param.data is the daemon's master copy shared with every co-attached
        engine, so an in-place update would silently corrupt them all.
        """
        mode = get_model().weight_cache_mode
        if mode != "off":
            raise RuntimeError(
                f"[weight_cache] {op} is not supported while the weight cache is "
                f"active (--weight-cache-mode {mode}): model weights are shared "
                f"with the daemon via CUDA IPC, so mutating them in place would "
                f"corrupt the daemon's master copy and every co-attached engine. "
                f"Restart with --weight-cache-mode off to use this operation."
            )

    def load_rejection(self: WeightUpdater, op: str) -> Optional[str]:
        """Why ``op`` may not write this runner's weights, or None.

        Startup-determined and rank-uniform: the CUDA IPC weight cache, and
        derived-weight caches that in-place writes would leave stale.
        """
        try:
            self._assert_weight_cache_inactive(op)
        except RuntimeError as e:
            return str(e)
        return _unsupported_derived_weight_cache_error(self.get_model())

    def update_weights_from_disk(
        self: WeightUpdater,
        model_path: str,
        load_format: str,
        weight_name_filter: Optional[Callable[[str], bool]] = None,
        recapture_cuda_graph: bool = False,
    ) -> tuple[bool, str]:
        """Update engine weights in-place from the disk."""
        self._assert_weight_cache_inactive("update_weights_from_disk")
        error = _unsupported_derived_weight_cache_error(self.get_model())
        if error is not None:
            return False, error

        logger.info(
            f"Update engine weights online from disk begin. "
            f"avail mem={get_available_gpu_memory(self.device, self.gpu_id, empty_cache=False):.2f} GB"
        )

        target_device = torch.device(self.device)
        self.model_config.model_path = model_path
        # PP stages handle disk updates sequentially, unlike cold startup.
        load_config = LoadConfig(
            load_format=load_format, load_group=get_pp_stage_load_group()
        )

        # Only support DefaultModelLoader for now
        loader = get_model_loader(load_config, self.model_config)
        if not isinstance(loader, DefaultModelLoader):
            message = f"Failed to get model loader: {loader}."
            return False, message

        def get_weight_iter(config):
            iter = loader._get_weights_iterator(
                DefaultModelLoader.Source.init_new(config, self.get_model())
            )
            if weight_name_filter is not None:
                iter = (
                    (name, weight) for name, weight in iter if weight_name_filter(name)
                )

            return iter

        def model_load_weights(model, iter):
            # Expert loaders may copy in parallel; restore before any thread writes.
            DefaultModelLoader.restore_weights_before_loading(model, target_device)
            scope = (
                partial_weight_update()
                if weight_name_filter is not None
                else contextlib.nullcontext()
            )
            with scope:
                loader.load_weights_and_postprocess(model, iter, target_device)
            if weight_name_filter is None:
                model._weights_invalid_error = None
            return model

        with set_default_torch_dtype(self.model_config.dtype):
            try:
                iter = get_weight_iter(self.model_config)
            except Exception as e:
                message = f"Failed to get weights iterator: {e}."
                return False, message
            try:
                model = model_load_weights(self.get_model(), iter)
            except Exception as e:
                message = (
                    f"Failed to update weights: {e}.\nRolling back to original weights."
                )
                del iter
                gc.collect()
                iter = get_weight_iter(self.model_config)
                model_load_weights(self.get_model(), iter)
                return False, message

        self.update_model_fields(
            model,
            model_path=model_path,
            load_format=load_format,
            load_config=load_config,
        )

        if recapture_cuda_graph and (
            self.device == "cuda"
            or self.device == "musa"
            or (
                current_platform.is_out_of_tree()
                and current_platform.capabilities.graph_capture
            )
        ):
            self.recapture_cuda_graph()

        logger.info("Update weights end.")
        return True, "Succeeded to update model weights."

    def receive_weights_from_distributed(
        self: WeightUpdater,
        *,
        names,
        dtypes,
        shapes,
        group_name,
        load_format: Optional[str] = None,
    ):
        """Receive one broadcast without loading it; only the target runner joined the group."""
        assert group_name in self._model_update_group, (
            f"Group {group_name} not in {list(self._model_update_group.keys())}. "
            "Please call `init_weights_update_group` first."
        )

        if not len(names) == len(dtypes) == len(shapes):
            raise ValueError(
                "Weight update metadata must have equal lengths: "
                f"names={len(names)}, dtypes={len(dtypes)}, shapes={len(shapes)}"
            )

        if load_format == "flattened_bucket":
            return self._receive_bucketed_weights_from_distributed(
                names=names, dtypes=dtypes, shapes=shapes, group_name=group_name
            )

        weights = []
        # Prepare every buffer before posting any receives. An invalid later
        # dtype/shape or an allocation failure must not strand an earlier
        # asynchronous broadcast, and zip must not silently truncate a round.
        for name, dtype, shape in zip(names, dtypes, shapes):
            target_dtype = (
                dtype if isinstance(dtype, torch.dtype) else getattr(torch, dtype)
            )
            weight = torch.empty(shape, dtype=target_dtype, device=self.device)
            weights.append((name, weight))
        handles = [
            torch.distributed.broadcast(
                weight,
                src=0,
                group=self._model_update_group[group_name],
                async_op=True,
            )
            for _, weight in weights
        ]
        for handle in handles:
            handle.wait()
        return weights

    def _receive_bucketed_weights_from_distributed(
        self: WeightUpdater, *, names, dtypes, shapes, group_name
    ):
        bucket = FlattenedTensorBucket.empty(names, dtypes, shapes, self.device)
        flattened_tensor = bucket.get_flattened_tensor()
        torch.distributed.broadcast(
            flattened_tensor,
            src=0,
            group=self._model_update_group[group_name],
        )
        return bucket.reconstruct_tensors()

    def begin_weight_update(self: WeightUpdater) -> None:
        DefaultModelLoader.restore_weights_before_loading(
            self.get_model(), torch.device(self.device)
        )
        self._assert_published_storage_unmoved()

    def end_weight_update(self: WeightUpdater, *, run_post_load: bool) -> None:
        if run_post_load:
            post_load_weights(self.get_model())
        else:
            refresh_gemma_weights(self.get_model())
        DefaultModelLoader.postprocess_weights(
            self.get_model(), torch.device(self.device)
        )
        self._assert_published_storage_unmoved()
        self.get_model()._weights_invalid_error = None

    def _assert_published_storage_unmoved(self: WeightUpdater) -> None:
        """Peers write weight updates straight into the addresses this rank published at startup (p2p), so a
        weight-update session must leave every published parameter's storage where it was."""
        published_weight_info = (
            self.get_model_runner().remote_instance_weight_transporter.weight_info
        )
        # nothing published: nobody writes by address
        if published_weight_info is None:
            return
        params = dict(self.get_model().named_parameters())
        moved = []
        for name, (address, numel, element_size) in published_weight_info.items():
            param = params.get(name)
            now = (
                None
                if param is None
                else (param.data_ptr(), param.numel() * param.element_size())
            )
            if now != (address, numel * element_size):
                moved.append(
                    f"{name} published at {(address, numel * element_size)}, now {now}"
                )
        assert not moved, (
            "a weight-update session moved published parameters, so peer writes would land in freed memory: "
            f"{', '.join(moved[:5])} ({len(moved)} in all)"
        )

    def load_weights_from_distributed(
        self: WeightUpdater, named_tensors: List[Tuple[str, torch.Tensor]]
    ) -> Tuple[bool, str]:
        self._assert_weight_cache_inactive("update_weights_from_distributed")
        error = _unsupported_derived_weight_cache_error(self.get_model())
        if error is not None:
            return False, error
        try:
            with partial_weight_update():
                self.get_model().load_weights(named_tensors)
        except Exception as e:
            error_msg = (
                f"Failed to update parameter online: {e}. "
                f"The full weights of the ModelRunner are partially updated. "
                f"Please discard the whole weights."
            )
            logger.error(error_msg)
            return False, error_msg
        return True, "Succeeded to update parameter online."

    def update_weights_from_tensor(
        self: WeightUpdater,
        named_tensors: List[Tuple[str, Union[torch.Tensor, LocalSerializedTensor]]],
        load_format: Optional[str] = None,
    ):
        error = _unsupported_derived_weight_cache_error(self.get_model())
        if error is None and load_format == "direct":
            error = _direct_weight_update_error(self.get_model())
        if error is not None:
            return False, error

        monkey_patch_torch_reductions()
        self._assert_weight_cache_inactive("update_weights_from_tensor")
        # We need to get device after patch otherwise the device would be wrong
        device_module = torch.get_device_module(self.device)
        infered_device = device_module.current_device()

        # Two input shapes reach this point. The per-tensor formats hand over a
        # list of (name, tensor) pairs, where a tensor may still be a
        # LocalSerializedTensor carrying one CUDA IPC handle per TP rank: open
        # this rank's handle and move the result to this device before loading.
        # A flattened bucket is instead a dict holding one big device tensor and
        # the metadata that says how to slice it; its loader below does that.
        if load_format != "flattened_bucket":
            # The payload lists one entry per deployment TP rank. An
            # attention-owning draft records its narrowed rank at init, so read the
            # deployment rank here, on the scheduler thread outside any draft scope.
            tp_rank = get_parallel().tp_rank
            named_tensors = [
                (name, _unwrap_tensor(tensor, tp_rank=tp_rank, device=infered_device))
                for name, tensor in named_tensors
            ]

        if load_format == "flattened_bucket":
            self._update_weights_from_flattened_bucket(
                flattened_tensor_bucket_dict=named_tensors
            )
        elif load_format == "direct":
            _model_load_weights_direct(self.get_model(), named_tensors)
        elif load_format in self.custom_weight_loaders:
            custom_loader = dynamic_import(load_format)
            with partial_weight_update():
                custom_loader(self.get_model(), named_tensors)
        elif load_format is None:
            with partial_weight_update():
                self.get_model().load_weights(named_tensors)
        else:
            raise NotImplementedError(f"Unknown load_format={load_format}")
        # Tensors deserialized from CUDA IPC handles alias storage owned by the
        # sender, who may free or reuse it as soon as this call returns. The
        # loads above only enqueue device-to-device copies, so wait for them
        # before handing control back.
        device_module.synchronize()
        return True, "Success"

    def _update_weights_from_flattened_bucket(
        self: WeightUpdater,
        flattened_tensor_bucket_dict,
    ) -> None:
        """Load a flattened bucket, raising if reconstruction or loading fails."""
        flattened_tensor = flattened_tensor_bucket_dict["flattened_tensor"]
        metadata = flattened_tensor_bucket_dict["metadata"]

        # Convert metadata dict to our format
        converted_metadata = []
        for meta in metadata:
            converted_meta = FlattenedTensorMetadata(
                name=meta.name,
                shape=meta.shape,
                dtype=meta.dtype,
                start_idx=meta.start_idx,
                end_idx=meta.end_idx,
                numel=meta.numel,
            )
            converted_metadata.append(converted_meta)

        # Create bucket and reconstruct tensors
        bucket = FlattenedTensorBucket(
            flattened_tensor=flattened_tensor, metadata=converted_metadata
        )
        reconstructed_tensors = bucket.reconstruct_tensors()

        # Load the reconstructed tensors using the standard method
        with partial_weight_update():
            self.get_model().load_weights(reconstructed_tensors)

    def update_weights_from_ipc(self: WeightUpdater, recv_req):
        """Update weights from IPC for checkpoint-engine integration."""
        self._assert_weight_cache_inactive("update_weights_from_ipc")
        error = _unsupported_derived_weight_cache_error(self.get_model())
        if error is not None:
            return False, error

        try:
            from sglang.srt.checkpoint_engine.checkpoint_engine_worker import (
                SGLangCheckpointEngineWorkerExtensionImpl,
            )

            model = self.get_model()
            # Create a worker extension that integrates with SGLang's model
            worker = SGLangCheckpointEngineWorkerExtensionImpl(self.get_model_runner())
            with partial_weight_update():
                if stageable := [
                    (m, qm)
                    for m, qm in _modules_with_quant_method(model)
                    if getattr(qm, "_stages_deepgemm_scales", lambda: False)()
                ]:
                    loaded = self._update_ipc_with_staged_scales(
                        worker, recv_req, model, stageable
                    )
                else:
                    worker.update_weights_from_ipc(recv_req.zmq_handles)
                    loaded = True
            if loaded:
                model._weights_invalid_error = None
            return True, "IPC weight update completed successfully"
        except ImportError as e:
            return False, f"IPC weight update failed: ImportError {e}"
        except Exception as e:
            logger.error(f"IPC weight update failed (tp_rank={self.tp_rank}): {e}")
            return False, str(e)

    def _update_ipc_with_staged_scales(self, worker, recv_req, model, stageable):
        dev = torch.device(self.device)
        staged, loaded, post_ran, post_err = [], False, False, None

        def _fail(exc):
            from sglang.srt.layers.quantization import fp8_utils

            for m, _ in reversed(staged):
                fp8_utils.revert_deepgemm_ue8m0_scales(m)
            staged.clear()
            if loaded:
                # Live weight bytes may already be overwritten; fail closed until reload.
                model._weights_invalid_error = (
                    f"Model weights are inconsistent after failed IPC update "
                    f"(tp_rank={self.tp_rank}): {exc}. Reload weights before serving."
                )

        def _restore():
            if staged:
                return
            for m, qm in stageable:
                staged.append((m, qm))
                with device_loading_context(m, dev):
                    qm.restore_weights_before_loading(m)

        def _postprocess():
            nonlocal post_ran, post_err
            post_ran = True
            try:
                DefaultModelLoader.postprocess_weights(model, dev)
                post_load_weights(model)
                staged.clear()
            except Exception as exc:
                post_err = exc
                _fail(exc)
                raise

        def _run_load(fn, *args, **kwargs):
            nonlocal loaded, post_ran
            _restore()
            loaded, post_ran = True, False
            return fn(*args, **kwargs)

        if (orig_loader := getattr(worker, "get_model_loader", None)) is not None:
            worker.get_model_loader = lambda: functools.partial(
                _run_load, orig_loader()
            )
        if getattr(worker, "get_post_hook", None) is not None:
            worker.get_post_hook = lambda: _postprocess
        try:
            if orig_loader is None:
                _restore()
                loaded = True
            worker.update_weights_from_ipc(recv_req.zmq_handles)
        except Exception as exc:
            _fail(exc)
            raise
        if post_err is not None:
            raise post_err
        if loaded and not post_ran:
            _postprocess()
        return loaded


def _model_load_weights_direct(model, named_tensors: List[Tuple[str, torch.Tensor]]):
    params_dict = dict(model.named_parameters())
    for name, tensor in named_tensors:
        default_weight_loader(params_dict[name], tensor)


def _unwrap_tensor(tensor, tp_rank, device):
    if isinstance(tensor, LocalSerializedTensor):
        tensor = tensor.get(tp_rank)
    return tensor.to(device)


@dataclass
class LocalSerializedTensor:
    """torch.Tensor that gets serialized by MultiprocessingSerializer (which only serializes a pointer and not the data).
    The i-th element in the list corresponds to i-th rank's GPU."""

    values: List[bytes]

    def get(self, rank: int):
        return MultiprocessingSerializer.deserialize(self.values[rank])
