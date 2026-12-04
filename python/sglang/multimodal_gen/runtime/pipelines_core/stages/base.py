# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
"""
Base classes for pipeline stages.

This module defines the abstract base classes for pipeline stages that can be
composed to create complete diffusion pipelines.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from enum import Enum, auto

import torch
from tqdm.auto import tqdm

from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_world_rank,
    world_group_is_initialized,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.managers.progress_reporter import (
    ReportingTqdm,
    get_progress_reporter,
)
from sglang.multimodal_gen.runtime.managers.request_cancel import (
    is_request_cancel_enabled,
    raise_if_cancelled,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.dedup import StageDedupMixin
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    VerificationResult,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs, get_global_server_args
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.perf_logger import StageProfiler
from sglang.srt.multimodal.media_budget import MAX_REQUEST_BYTES, media_budget

logger = init_logger(__name__)


class StageParallelismType(Enum):
    # execute on all gpus
    REPLICATED = auto()
    # executed on main rank only
    MAIN_RANK_ONLY = auto()
    # this stage requires a cfg-parallel
    CFG_PARALLEL = auto()
    # executed on main rank only and send result to other ranks
    MAIN_RANK_ONLY_AND_SEND_TO_OTHERS = auto()
    # a stage without CFG runs on every CFG rank, sequence-sharded over them
    # as one Ulysses group; its inputs must already match across CFG ranks
    SEQUENCE_PARALLEL_OVER_CFG_RANKS = auto()


class StageVerificationError(Exception):
    """Exception raised when stage verification fails."""

    pass


def record_default_workload_iterations(stage, batch) -> None:
    """Record how often a stage's repeated unit ran, once per warmup request.

    A stage whose loop length is a formula of the request's step count
    declares it in ``default_workload_iterations``; the same formula at the
    default workload's step count is the target. A stage that recorded
    explicitly inside its loop (a count only known there) is left alone.
    """
    metrics = batch.metrics
    if metrics is None or metrics.active_stage_name is None:
        return
    if metrics.active_stage_name in metrics.stage_iterations:
        return
    measured = stage.default_workload_iterations(batch, int(batch.num_inference_steps))
    if measured is None:
        return
    target_steps = int(
        batch.extra.get("warmup_target_num_inference_steps", batch.num_inference_steps)
    )
    target = stage.default_workload_iterations(batch, target_steps)
    metrics.record_stage_iterations(
        max(1, int(measured)), max(1, int(measured if target is None else target))
    )


class PipelineStage(StageDedupMixin, ABC):
    """
    Abstract base class for all pipeline stages.

    A pipeline stage represents a discrete step in the diffusion process that can be
    composed with other stages to create a complete pipeline. Each stage is responsible
    for a specific part of the process, such as prompt encoding, latent preparation, etc.
    """

    # Class-level default so subclasses that override __init__ without
    # calling super().__init__() still see a consistent explicit-range gate.
    _current_use_nvtx: bool = False
    _current_batch_is_warmup: bool = False
    _component_residency_manager = None
    _registered_stage_name: str | None = None
    _profile_stage_name: str | None = None
    _progress_range: tuple[float, float] = (0.0, 1.0)
    # MAIN_RANK_ONLY_AND_SEND_TO_OTHERS: move the received batch's device tensors,
    # unpickled on the sender's device index, to the receiving rank's device.
    relocate_broadcast_batch: bool = False

    def __init__(self):
        self.server_args = get_global_server_args()
        self._component_residency_manager = None
        self._registered_stage_name: str | None = None
        self._profile_stage_name: str | None = None

    def log_info(self, msg, *args):
        """Logs an informational message with the stage name as a prefix."""
        if self.server_args.comfyui_mode or self._current_batch_is_warmup:
            return
        logger.info(f"[{self.__class__.__name__}] {msg}", *args)

    def log_warning(self, msg, *args):
        """Logs a warning message with the stage name as a prefix."""
        logger.warning(f"[{self.__class__.__name__}] {msg}", *args)

    def log_debug(self, msg, *args):
        """Logs a debug message with the stage name as a prefix."""
        logger.debug(f"[{self.__class__.__name__}] {msg}", *args)

    def progress_bar(
        self,
        iterable: Iterable | None = None,
        total: int | None = None,
        *,
        disable: bool = False,
        batch: Req | None = None,
        **kwargs,
    ) -> tqdm:
        is_main_rank = not world_group_is_initialized() or get_world_rank() == 0
        disable = disable or (batch is not None and batch.is_warmup)
        disable = disable or not is_main_rank
        # report even when the bar is hidden: the first rank of replica N>0 is
        # not world rank 0
        reporter = get_progress_reporter()
        request_ids = []
        if (
            reporter is not None
            and batch is not None
            and batch.report_progress
            and not batch.is_warmup
        ):
            request_ids = batch.client_request_ids()
        if request_ids:
            return ReportingTqdm(
                iterable=iterable,
                total=total,
                disable=disable,
                reporter=reporter,
                request_ids=request_ids,
                progress_range=self._progress_range,
                **kwargs,
            )
        return tqdm(iterable=iterable, total=total, disable=disable, **kwargs)

    def check_cancelled(self, batch: Req | list[Req]) -> None:
        """Check between sampling steps, independently of progress reporting.

        Every participating rank must reach this point in the same order.
        Rank-only stages rely on the executor's stage boundaries instead.
        """
        if not is_request_cancel_enabled():
            return
        if self.parallelism_type_for(batch) not in (
            StageParallelismType.MAIN_RANK_ONLY,
            StageParallelismType.MAIN_RANK_ONLY_AND_SEND_TO_OTHERS,
        ):
            raise_if_cancelled(batch if isinstance(batch, list) else [batch])

    def verify_input(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        """
        Verify the input for the stage.

        Example:
            from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import V, VerificationResult

            def verify_input(self, batch, server_args):
                result = VerificationResult()
                result.add_check("height", batch.height, V.positive_int_divisible(8))
                result.add_check("width", batch.width, V.positive_int_divisible(8))
                result.add_check("image_latent", batch.image_latent, V.is_tensor)
                return result

        """
        # Default implementation - no verification
        return VerificationResult()

    def load_model(self):
        """
        Load the model for the stage.
        """
        pass

    def drop_breakable_cuda_graphs(self, reason: str) -> None:
        """Disable captured graphs whose weights changed; stages without graphs do nothing."""

    def iter_sequential_requests(
        self, batch: Req, server_args: ServerArgs
    ) -> Iterator[Req]:
        """Expand one post-stage request into sequential downstream requests."""
        del server_args
        return iter((batch,))

    def set_component_residency_manager(self, manager) -> None:
        self._component_residency_manager = manager

    def set_registered_stage_name(self, stage_name: str) -> None:
        self._registered_stage_name = stage_name

    def set_profile_stage_name(self, stage_name: str) -> None:
        self._profile_stage_name = stage_name

    def default_workload_iterations(
        self, batch: Req, num_inference_steps: int
    ) -> int | None:
        """How many times this stage's repeated unit runs for a request with
        ``num_inference_steps`` steps; ``None`` means the stage is not repeated
        (or records its count itself with ``batch.record_stage_iterations``)."""
        return None

    def _component_stage_name(self, stage_name: str | None = None) -> str:
        return stage_name or self._registered_stage_name or self.__class__.__name__

    def _active_component_stage_name(self) -> str:
        """Stage name reported by the residency manager.

        During execution this comes from the manager; otherwise the registered
        stage name provides the static identity.
        """
        manager = self._component_residency_manager
        if manager is not None and manager.state.stage_name is not None:
            return manager.state.stage_name
        return self._component_stage_name()

    def _active_profile_stage_name(self) -> str:
        return self._profile_stage_name or self.__class__.__name__

    def _finish_active_component_use(self) -> None:
        if self._component_residency_manager is not None:
            self._component_residency_manager.finish_active_use()

    @contextmanager
    def _use_component(
        self,
        use: ComponentUse,
        module=None,
    ) -> Iterator[object | None]:
        if self._component_residency_manager is None:
            yield module
            return
        with self._component_residency_manager.use_component(use, module) as component:
            yield component

    def _declared_component_use(
        self,
        *,
        component_name: str,
        phase: str | None = None,
        target_dtype: torch.dtype | None = None,
    ) -> ComponentUse:
        manager = self._component_residency_manager
        stage_name = self._active_component_stage_name()
        server_args = manager.server_args if manager is not None else self.server_args
        for use in self.component_uses(server_args, stage_name):
            if use.component_name != component_name:
                continue
            if phase is not None and use.phase != phase:
                continue
            if target_dtype is not None:
                return replace(use, target_dtype=target_dtype)
            return use
        raise ValueError(
            f"{self.__class__.__name__} did not declare component use: {component_name}"
        )

    @contextmanager
    def use_declared_component(
        self,
        *,
        component_name: str,
        module=None,
        phase: str | None = None,
        target_dtype: torch.dtype | None = None,
    ) -> Iterator[object | None]:
        """reference a component already declared in `component_uses`"""
        use = self._declared_component_use(
            component_name=component_name,
            phase=phase,
            target_dtype=target_dtype,
        )
        with self._use_component(use, module) as component:
            yield component

    def begin_declared_component_use(
        self,
        *,
        component_name: str,
        module=None,
        phase: str | None = None,
        target_dtype: torch.dtype | None = None,
    ) -> None:
        """Keep a declared component active until the next use interval begins."""
        if self._component_residency_manager is None:
            return
        use = self._declared_component_use(
            component_name=component_name,
            phase=phase,
            target_dtype=target_dtype,
        )
        self._component_residency_manager.begin_use(use, module=module)

    def finish_unused_declared_component(self, *, component_name: str, module=None):
        if self._component_residency_manager is None:
            return
        use = self._declared_component_use(component_name=component_name)
        self._component_residency_manager.finish_unused_component(use, module=module)

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        """Declares component uses of current stage for unified residency scheduling."""
        return []

    def _apply_nvtx_gate(self, is_warmup: bool) -> bool:
        """Resolve the per-request NVTX gate for explicit stage ranges.

        Layerwise module hooks are registered at component use-sites by
        ``ComponentResidencyManager``. Stages use this value only for
        explicit ``maybe_nvtx_range`` blocks.
        """
        use_nvtx = self.server_args.enable_layerwise_nvtx_marker and not is_warmup
        self._current_use_nvtx = use_nvtx
        return use_nvtx

    @property
    def current_use_nvtx(self) -> bool:
        """Last resolved ``use_nvtx`` value from :meth:`_apply_nvtx_gate`.

        ``forward`` implementations can read this to gate explicit
        ``maybe_nvtx_range`` blocks without re-evaluating the flag.
        """
        return self._current_use_nvtx

    # Default role affinity: ENCODER. Override in subclasses for DENOISING/DECODER.
    @property
    def role_affinity(self) -> RoleType:
        return RoleType.ENCODER

    # execute on all ranks by default
    @property
    def parallelism_type(self) -> StageParallelismType:
        # if get_global_server_args().enable_cfg_parallel:
        #     return StageParallelismType.MAIN_RANK_ONLY
        return StageParallelismType.REPLICATED

    def parallelism_type_for(self, batch: Req | list[Req]) -> StageParallelismType:
        """The parallelism the executor runs ``batch`` with; every rank must
        resolve the same type."""
        return self.parallelism_type

    def cfg_parallel_local_batch_fields(
        self, batch: Req, server_args: ServerArgs
    ) -> tuple[str, ...]:
        """the name of fields which already have a local version on each GPU in CFG-Parallel, no need to broadcast"""
        return ()

    def verify_output(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        """
        Verify the output for the stage.



        Returns:
            A VerificationResult containing the verification status.
        """
        # Default implementation - no verification
        return VerificationResult()

    def _run_verification(
        self,
        verification_result: VerificationResult,
        stage_name: str,
        verification_type: str,
    ) -> None:
        """
        Run verification and raise errors if any checks fail.

        Args:
            verification_result: Results from verify_input or verify_output
            stage_name: Name of the current stage
            verification_type: "input" or "output"
        """
        if not verification_result.is_valid():
            failed_fields = verification_result.get_failed_fields()
            if failed_fields:
                # Get detailed failure information
                detailed_summary = verification_result.get_failure_summary()

                failed_fields_str = ", ".join(failed_fields)
                error_msg = (
                    f"{verification_type.capitalize()} verification failed for {stage_name}: "
                    f"Failed fields: {failed_fields_str}\n"
                    f"Details: {detailed_summary}"
                )
                raise StageVerificationError(error_msg)

    @property
    def device(self) -> torch.device:
        """Get the device for this stage."""
        return torch.device(
            current_platform.device_type,
        )

    def __call__(
        self,
        batch: Req,
        server_args: ServerArgs,
    ) -> Req:
        """
        Execute the stage's processing on the batch with optional verification and logging.
        Should not be overridden by subclasses.

        Returns:
            The updated batch information after this stage's processing.
        """
        stage_name = self._active_profile_stage_name()

        # Pre-execution input verification
        try:
            input_result = self.verify_input(batch, server_args)
            self._run_verification(input_result, stage_name, "input")
        except Exception as e:
            logger.error("Input verification failed for %s: %s", stage_name, str(e))
            raise

        # Resolve the NVTX gate once per call. Component-level hooks are
        # attached by the residency manager at the actual component use-site.
        self._apply_nvtx_gate(batch.is_warmup)

        # Execute the actual stage logic with unified profiling.
        previous_batch_is_warmup = self._current_batch_is_warmup
        metrics = batch.metrics
        if metrics is not None and self.role_affinity == RoleType.DENOISER:
            metrics.denoising_stages.add(stage_name)
        warmup_metrics = metrics if batch.is_warmup else None
        previous_active_stage = (
            warmup_metrics.active_stage_name if warmup_metrics is not None else None
        )
        self._current_batch_is_warmup = batch.is_warmup
        if warmup_metrics is not None:
            warmup_metrics.active_stage_name = self._component_stage_name()
        try:
            with StageProfiler(
                stage_name,
                logger=logger,
                metrics=batch.metrics,
                log_stage_start_end=not batch.is_warmup
                and not (self.server_args and self.server_args.comfyui_mode),
                perf_dump_path_provided=batch.perf_dump_path is not None,
            ):
                with media_budget(
                    min(
                        getattr(batch, "media_bytes_remaining", MAX_REQUEST_BYTES),
                        MAX_REQUEST_BYTES,
                    )
                ) as budget:
                    result = self.forward(batch, server_args)
                    batch.media_bytes_remaining = budget.remaining
                if warmup_metrics is not None:
                    record_default_workload_iterations(self, batch)
        finally:
            if warmup_metrics is not None:
                warmup_metrics.active_stage_name = previous_active_stage
            self._current_batch_is_warmup = previous_batch_is_warmup
            self._current_use_nvtx = False

        # Post-execution output verification
        try:
            output_result = self.verify_output(result, server_args)
            self._run_verification(output_result, stage_name, "output")
        except Exception as e:
            logger.error("Output verification failed for %s: %s", stage_name, str(e))
            raise

        return result

    @abstractmethod
    def forward(
        self,
        batch: Req,
        server_args: ServerArgs,
    ) -> Req:
        """
        Forward pass of the stage's processing.

        This method should be implemented by subclasses to provide the forward
        processing logic for the stage.



        Returns:
            The updated batch information after this stage's processing.
        """
        raise NotImplementedError

    def backward(
        self,
        batch: Req,
        server_args: ServerArgs,
    ) -> Req:
        raise NotImplementedError
