from __future__ import annotations

import contextlib
import contextvars
import functools
import gc
import logging
from dataclasses import dataclass, field, replace
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ContextManager,
    List,
    Optional,
    Protocol,
    Tuple,
    Union,
    runtime_checkable,
)

import msgspec
import torch

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.live_update.lifecycle import Stage, mark_stage
from sglang.srt.model_loader.loader import (
    DefaultModelLoader,
    ShardedStateLoader,
    _modules_with_quant_method,
    device_loading_context,
    get_model_loader,
    post_load_weights,
)
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    get_pp_stage_load_group,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_context, get_model, get_parallel
from sglang.srt.utils import (
    MultiprocessingSerializer,
    dynamic_import,
    get_available_gpu_memory,
    init_custom_process_group,
)
from sglang.srt.utils.network import NetworkAddress
from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions
from sglang.srt.weight_cache.utils import assert_weight_cache_inactive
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


def derived_weight_copy_names(model: torch.nn.Module) -> frozenset:
    """Parameters a draft derives from the target; a direct update rewrites them
    from the target instead of writing them."""
    return frozenset(
        name
        for name, param in model.named_parameters()
        if getattr(param, "derived_weight_copy", False)
    )


def _direct_weight_update_error(model: torch.nn.Module) -> Optional[str]:
    """Direct updates skip the model's ``load_weights`` and ``post_load_weights``,
    so buffers those hooks rebuild in place would keep serving the old weights."""
    for module in model.modules():
        reason = getattr(module, "_direct_weight_update_error", None)
        if reason is not None:
            return reason
    return None


def _in_weight_scope(method):
    """Run a weight-changing operation in the updater's ``weight_scope``."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self.weight_scope():
            return method(self, *args, **kwargs)

    return wrapper


def _combine_tp_results(success: bool, message: str) -> tuple[bool, str]:
    """All-gather each TP rank's result; succeed only if every rank did."""
    results = [(success, message)]
    if torch.distributed.is_initialized():
        group = get_parallel().tp_group.cpu_group
        results = [None] * torch.distributed.get_world_size(group=group)
        torch.distributed.all_gather_object(results, (success, message), group=group)
    return all(ok for ok, _ in results), " | ".join(msg for _, msg in results if msg)


class _ModelExpressClient(msgspec.Struct):
    generator: Any = None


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
    # Entered around every operation that loads or post-processes weights: the
    # owning runner's model scope (its MoE choices included); none without one.
    weight_scope: Callable[[], ContextManager[None]] = contextlib.nullcontext
    _model_update_group: dict = field(default_factory=dict)
    _modelexpress: _ModelExpressClient = field(default_factory=_ModelExpressClient)

    @_in_weight_scope
    def update_weights_from_modelexpress(self, weight_version: str) -> tuple[bool, str]:
        """Stage one version on every TP rank, then install it only if all staged it."""
        generator = staged = None
        try:
            assert_weight_cache_inactive("update_weights_from_modelexpress")
            error = _unsupported_derived_weight_cache_error(self.get_model())
            if error is not None:
                raise RuntimeError(error)

            from modelexpress_rl import WeightVersionRef
            from modelexpress_rl.inference.engines.sglang import (
                get_modelexpress_generator,
            )

            if self._modelexpress.generator is None:
                self._modelexpress.generator = get_modelexpress_generator(
                    self.get_model_runner()
                )
            generator = self._modelexpress.generator
            staged = generator.stage_weight(version=WeightVersionRef(weight_version))
            success, message = True, ""
        except Exception as exc:
            success, message = False, str(exc)

        success, message = _combine_tp_results(success, message)
        if not success:
            if staged is not None:
                try:
                    staged.release()
                except Exception:
                    logger.exception(
                        "Failed to release staged ModelExpress weight version %s",
                        weight_version,
                    )
            return False, message

        # An already-installed version is not written again, so it repairs nothing.
        reloads = not staged.applied
        try:
            if reloads:
                DefaultModelLoader.restore_weights_before_loading(
                    self.get_model(), torch.device(self.device)
                )
            install_metrics = generator.apply_weight(staged)
            logger.info(
                "ModelExpress refit metrics version=%s: %s",
                weight_version,
                {**staged.metrics, **(install_metrics or {})},
            )
            success, message = True, ""
        except Exception as exc:
            message = f"Failed to install ModelExpress version {weight_version}: {exc}."
            if reloads:
                # ModelExpress does not report whether its installer started
                # writing, so treat every failed reload as a partial write:
                # forward raises until a later load replaces every weight.
                message += " The weights may be partially updated."
                self.get_model()._weights_invalid_error = message
            success = False
        finally:
            try:
                staged.release()
            except Exception:
                # The install is already committed; a lease cleanup error must
                # not hide it from the scheduler, or the cache is never flushed.
                logger.exception(
                    "Failed to release ModelExpress weight version %s after install",
                    weight_version,
                )
        if success and not reloads:
            invalid = getattr(self.get_model(), "_weights_invalid_error", None)
            if isinstance(invalid, str):
                # Nothing was written, so the earlier failed load is still in place.
                success, message = (
                    False,
                    (
                        f"ModelExpress already serves version {weight_version}, so it "
                        "reloaded nothing, and an earlier failed load left the weights "
                        "invalid. Refit another version to reload them. "
                        f"Earlier error: {invalid}"
                    ),
                )
        success, message = _combine_tp_results(success, message)
        if success and reloads:
            # Every rank reloaded all weights, which repairs an earlier failed load.
            self.get_model()._weights_invalid_error = None
        return success, message

    def close_modelexpress(self) -> None:
        """Close the ModelExpress client if a refit created one."""
        if self._modelexpress.generator is not None:
            self._modelexpress.generator.close()
            self._modelexpress.generator = None

    def init_weights_update_group(
        self,
        master_address,
        master_port,
        rank_offset,
        world_size,
        group_name,
        backend="nccl",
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
            self._model_update_group[group_name] = init_custom_process_group(
                backend=backend,
                init_method=na.to_tcp(),
                world_size=world_size,
                rank=rank,
                group_name=group_name,
            )
            return True, "Succeeded to initialize custom process group."
        except Exception as e:
            message = f"Failed to initialize custom process group: {e}."
            logger.error(message)
            return False, message

    def destroy_weights_update_group(self, group_name):
        try:
            if group_name in self._model_update_group:
                pg = self._model_update_group.pop(group_name)
                torch.distributed.destroy_process_group(pg)
                return True, "Succeeded to destroy custom process group."
            else:
                return False, "The group to be destroyed does not exist."
        except Exception as e:
            message = f"Failed to destroy custom process group: {e}."
            logger.error(message)
            return False, message

    def load_rejection(self: WeightUpdater, op: str) -> Optional[str]:
        """Why ``op`` may not write this runner's weights, or None.

        Startup-determined and rank-uniform: the CUDA IPC weight cache, and
        derived-weight caches that in-place writes would leave stale.
        """
        try:
            assert_weight_cache_inactive(op)
        except RuntimeError as e:
            return str(e)
        return _unsupported_derived_weight_cache_error(self.get_model())

    @_in_weight_scope
    @mark_stage(Stage.WEIGHTS)
    def update_weights_from_disk(
        self: WeightUpdater,
        model_path: str,
        load_format: str,
        weight_name_filter: Optional[Callable[[str], bool]] = None,
        recapture_cuda_graph: bool = False,
    ) -> tuple[bool, str]:
        """Update engine weights in-place from the disk."""
        assert_weight_cache_inactive("update_weights_from_disk")
        error = _unsupported_derived_weight_cache_error(self.get_model())
        if error is not None:
            return False, error

        recapture = recapture_cuda_graph and (
            self.device in ("cuda", "musa", "mlu")
            or (
                current_platform.is_out_of_tree()
                and current_platform.capabilities.graph_capture
            )
        )
        if recapture:
            from sglang.srt.kv_canary.gate import decode_graph_recapture_refusal

            refusal = decode_graph_recapture_refusal(self.get_model_runner())
            if refusal is not None:
                return False, refusal

        logger.info(
            f"Update engine weights online from disk begin. "
            f"avail mem={get_available_gpu_memory(self.device, self.gpu_id, empty_cache=False):.2f} GB"
        )

        original_model_path = self.model_config.model_path
        model = self.get_model()
        if isinstance(model, _DiskWeightUpdateSourceValidator):
            error = model._validate_disk_weight_update_source(
                model_path, self.model_config.revision
            )
            if error is not None:
                return False, error
        target_device = torch.device(self.device)
        # PP stages handle disk updates sequentially, unlike cold startup.
        load_config = LoadConfig(
            load_format=load_format, load_group=get_pp_stage_load_group()
        )
        self.model_config.model_path = model_path
        try:
            # Only support DefaultModelLoader for now
            loader = get_model_loader(load_config, self.model_config)
        except Exception:
            self.model_config.model_path = original_model_path
            raise
        if not isinstance(loader, DefaultModelLoader):
            self.model_config.model_path = original_model_path
            message = f"Failed to get model loader: {loader}."
            return False, message

        def get_weight_iter(active_loader):
            weights = active_loader._get_weights_iterator(
                DefaultModelLoader.Source.init_new(self.model_config, self.get_model())
            )
            if weight_name_filter is None:
                return weights
            return ((name, w) for name, w in weights if weight_name_filter(name))

        def model_load_weights(model, iter, active_loader):
            # A half held by an earlier load (a failed one, say) must not pair
            # with this load's other half.
            _discard_pending_weight_halves(model)
            # Expert loaders may copy in parallel; restore before any thread writes.
            DefaultModelLoader.restore_weights_before_loading(model, target_device)
            with _model_source_scope(self.model_config, original_model_path):
                if (
                    weight_name_filter is not None
                    and type(active_loader) is DefaultModelLoader
                ):
                    with _partial_weight_update_scope():
                        DefaultModelLoader.load_weights_only(
                            model, iter, target_device, validate_complete=False
                        )
                    DefaultModelLoader.postprocess_weights(model, target_device)
                else:
                    active_loader.load_weights_and_postprocess(
                        model, iter, target_device
                    )
            if weight_name_filter is None:
                model._weights_invalid_error = None
            return model

        with set_default_torch_dtype(self.model_config.dtype):
            try:
                iter = get_weight_iter(loader)
            except Exception as e:
                self.model_config.model_path = original_model_path
                message = f"Failed to get weights iterator: {e}."
                return False, message
            try:
                model = model_load_weights(model, iter, loader)
            except Exception as e:
                del iter
                gc.collect()
                self.model_config.model_path = original_model_path
                model = self.get_model()
                previous_error = model.__dict__.get("_weights_invalid_error")
                model._weights_invalid_error = str(e)
                message = f"Failed to update weights: {e}."

                # only reconstruct the original loader on failure; it can use a
                # different format from the attempted update
                try:
                    original = self.get_model_runner().load_config
                    rollback_loader = get_model_loader(
                        replace(original, load_group=load_config.load_group),
                        self.model_config,
                    )
                    if isinstance(rollback_loader, ShardedStateLoader):
                        _discard_pending_weight_halves(model)
                        rollback_loader.reload_weights(model, self.model_config)
                        model._weights_invalid_error = None
                    elif isinstance(rollback_loader, DefaultModelLoader):
                        model_load_weights(
                            model,
                            get_weight_iter(rollback_loader),
                            rollback_loader,
                        )
                        if weight_name_filter is not None:
                            # a partial restore cannot repair an earlier invalid load
                            model._weights_invalid_error = previous_error
                    else:
                        return (
                            False,
                            f"{message} Original loader has no disk rollback image.",
                        )
                except Exception as rollback_error:
                    message = f"{message} Rollback failed: {rollback_error}."
                    model._weights_invalid_error = message
                    logger.exception(message)
                    return False, message
                return False, f"{message} Rolled back to original weights."

        self.update_model_fields(
            model,
            model_path=model_path,
            load_format=load_format,
            load_config=load_config,
        )

        if recapture:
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

    @_in_weight_scope
    @mark_stage(Stage.WEIGHTS)
    def begin_weight_update(self: WeightUpdater) -> None:
        model = self.get_model()
        DefaultModelLoader.restore_weights_before_loading(
            model, torch.device(self.device)
        )
        # A load outside a session (startup, update from disk) may have left a
        # half that would otherwise pair with this session's other half.
        _discard_pending_weight_halves(model)

    @_in_weight_scope
    @mark_stage(Stage.WEIGHTS)
    def end_weight_update(self: WeightUpdater, *, run_post_load: bool) -> Optional[str]:
        """Finish the session; return why the update is incomplete, or None."""
        model = self.get_model()
        if run_post_load:
            post_load_weights(model)
        DefaultModelLoader.postprocess_weights(model, torch.device(self.device))
        err = _unpaired_weight_halves_error(model)
        if err is None:
            model._weights_invalid_error = None
        return err

    @_in_weight_scope
    @mark_stage(Stage.WEIGHTS)
    def load_weights_from_distributed(
        self: WeightUpdater, named_tensors: List[Tuple[str, torch.Tensor]]
    ) -> Tuple[bool, str]:
        assert_weight_cache_inactive("update_weights_from_distributed")
        error = _unsupported_derived_weight_cache_error(self.get_model())
        if error is not None:
            return False, error
        try:
            with _partial_weight_update_scope():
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

    @_in_weight_scope
    @mark_stage(Stage.WEIGHTS)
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
        assert_weight_cache_inactive("update_weights_from_tensor")
        if load_format == "flattened_bucket":
            # Handle flattened bucket format
            return self._update_weights_from_flattened_bucket(
                flattened_tensor_bucket_dict=named_tensors
            )

        # We need to get device after patch otherwise the device would be wrong
        device_module = torch.get_device_module(self.device)
        infered_device = device_module.current_device()

        # The payload lists one entry per engine rank. An attention-owning
        # draft records its narrowed rank at init, so read the deployment rank
        # here, on the scheduler thread outside any draft scope.
        parallel = get_parallel()
        copies = parallel.tp_size * parallel.pp_size
        for name, tensor in named_tensors:
            if (
                isinstance(tensor, LocalSerializedTensor)
                and len(tensor.values) != copies
            ):
                return False, (
                    f"{name}: expected one serialized copy per engine rank "
                    f"({copies}), got {len(tensor.values)}"
                )
        rank = _engine_rank()
        named_tensors = [
            (name, _unwrap_tensor(tensor, rank=rank, device=infered_device))
            for name, tensor in named_tensors
        ]
        if load_format == "direct":
            _model_load_weights_direct(self.get_model(), named_tensors)
        elif load_format in self.custom_weight_loaders:
            custom_loader = dynamic_import(load_format)
            with _partial_weight_update_scope():
                custom_loader(self.get_model(), named_tensors)
        elif load_format is None:
            with _partial_weight_update_scope():
                self.get_model().load_weights(named_tensors)
        else:
            raise NotImplementedError(f"Unknown load_format={load_format}")
        return True, "Success"

    def _update_weights_from_flattened_bucket(
        self: WeightUpdater,
        flattened_tensor_bucket_dict,
    ):
        """Handle flattened bucket format for weight updates"""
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
        with _partial_weight_update_scope():
            self.get_model().load_weights(reconstructed_tensors)

        return True, "Success"

    @_in_weight_scope
    @mark_stage(Stage.WEIGHTS)
    def update_weights_from_ipc(self: WeightUpdater, recv_req):
        """Update weights from IPC for checkpoint-engine integration."""
        assert_weight_cache_inactive("update_weights_from_ipc")
        error = _unsupported_derived_weight_cache_error(self.get_model())
        if error is not None:
            return False, error

        try:
            from sglang.srt.checkpoint_engine.checkpoint_engine_worker import (
                SGLangCheckpointEngineWorkerExtensionImpl,
            )

            # An IPC update loads its buckets in several load_weights calls with
            # no session around them: drop halves held from before, and log any
            # left after.
            model = self.get_model()
            _discard_pending_weight_halves(model)
            # Create a worker extension that integrates with SGLang's model
            worker = SGLangCheckpointEngineWorkerExtensionImpl(self.get_model_runner())
            if stageable := [
                (m, qm)
                for m, qm in _modules_with_quant_method(model)
                if getattr(qm, "_stages_deepgemm_scales", lambda: False)()
            ]:
                with _partial_weight_update_scope():
                    loaded = self._update_ipc_with_staged_scales(
                        worker, recv_req, model, stageable
                    )
            else:
                with _partial_weight_update_scope():
                    worker.update_weights_from_ipc(recv_req.zmq_handles)
                loaded = True
            error = _unpaired_weight_halves_error(model)
            if error is not None:
                logger.error(error)
            elif loaded:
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


def _discard_pending_weight_halves(model: torch.nn.Module) -> List[str]:
    """Loaders that fuse several checkpoint tensors into one param hold a half
    until its pair arrives, possibly in a later load_weights call. A wrapper
    model (a VLM, say) holds such a loader as a submodule."""
    return [
        name
        for module in model.modules()
        if hasattr(module, "discard_pending_weight_halves")
        for name in module.discard_pending_weight_halves()
    ]


def _unpaired_weight_halves_error(model: torch.nn.Module) -> Optional[str]:
    """Drop the halves still waiting for their pair; say which, if any."""
    pending = _discard_pending_weight_halves(model)
    if not pending:
        return None
    shown = ", ".join(pending[:8]) + (", ..." if len(pending) > 8 else "")
    return (
        f"The update sent only one half of {len(pending)} fused weights, "
        f"so their params keep the old values: {shown}"
    )


_PARTIAL_WEIGHT_UPDATE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "sglang_partial_weight_update", default=False
)


def is_partial_weight_update() -> bool:
    return _PARTIAL_WEIGHT_UPDATE.get()


@contextlib.contextmanager
def _partial_weight_update_scope():
    token = _PARTIAL_WEIGHT_UPDATE.set(True)
    try:
        yield
    finally:
        _PARTIAL_WEIGHT_UPDATE.reset(token)


def _model_source_scope(
    model_config: ModelConfig, weights_path: str
) -> ContextManager[Any]:
    if not get_context().is_config_namespace_published("model"):
        return contextlib.nullcontext()
    if get_model().model_path != weights_path:
        return contextlib.nullcontext()
    return get_model().override(
        model_path=model_config.model_path,
        revision=model_config.revision,
    )


@runtime_checkable
class _DiskWeightUpdateSourceValidator(Protocol):
    def _validate_disk_weight_update_source(
        self, model_path: str, revision: Optional[str]
    ) -> Optional[str]: ...


@runtime_checkable
class _DirectWeightUpdateRefreshable(Protocol):
    def _refresh_after_direct_weight_update(self) -> None: ...


def _model_load_weights_direct(model, named_tensors: List[Tuple[str, torch.Tensor]]):
    params_dict = dict(model.named_parameters())
    resolved: List[Tuple[torch.nn.Parameter, torch.Tensor]] = []
    for name, tensor in named_tensors:
        param = params_dict[name]
        # A draft's copy of a target weight (packed differently) is re-derived from
        # the target after the update, not written here. Writing the draft alone
        # would be lost to that refresh, so the caller screens it out first.
        if getattr(param, "derived_weight_copy", False):
            continue
        if not (param.numel() == 1 and tensor.numel() == 1):
            assert param.size() == tensor.size(), (
                f"Attempted to load weight ({tensor.size()}) "
                f"into parameter ({param.size()})"
            )
        resolved.append((param, tensor))
    mutated = False
    try:
        for param, tensor in resolved:
            default_weight_loader(param, tensor)
            mutated = True
    finally:
        if mutated:
            for module in model.modules():
                if isinstance(module, _DirectWeightUpdateRefreshable):
                    module._refresh_after_direct_weight_update()


def _engine_rank():
    parallel = get_parallel()
    return parallel.tp_size * parallel.pp_rank + parallel.tp_rank


def _unwrap_tensor(tensor, rank, device):
    if isinstance(tensor, LocalSerializedTensor):
        tensor = tensor.get(rank)
    return tensor.to(device)


def unwrap_local_serialized_tensors(named_tensors, device: str):
    if not any(isinstance(t, LocalSerializedTensor) for _, t in named_tensors):
        return named_tensors
    monkey_patch_torch_reductions()
    rank = _engine_rank()
    current_device = torch.get_device_module(device).current_device()
    return [
        (name, _unwrap_tensor(tensor, rank=rank, device=current_device))
        for name, tensor in named_tensors
    ]


@dataclass
class LocalSerializedTensor:
    """torch.Tensor that gets serialized by MultiprocessingSerializer (which only serializes a pointer and not the data).
    The i-th element in the list is the copy for engine rank i
    (tp_size * pp_rank + tp_rank)."""

    values: List[bytes]

    def get(self, rank: int):
        return MultiprocessingSerializer.deserialize(self.values[rank])
