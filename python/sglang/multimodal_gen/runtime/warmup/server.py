# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
import asyncio
import os
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from typing import Any, Awaitable, Callable

from tqdm.auto import tqdm

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.pipeline_configs.nomas import NomasPipelineConfig
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.registry import (
    has_realtime_model_adapter,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import (
    OutputBatch,
    Req,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.server_args.auto_tune import (
    auto_residency_args_skip_reason,
)
from sglang.multimodal_gen.runtime.utils.image_io import save_base64_image_to_path
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.warmup.request_builder import (
    build_warmup_reqs,
    cleanup_warmup_temp_dirs,
    lighten_warmup_req,
    should_include_warmup_audio,
    should_include_warmup_image,
    supports_synthetic_warmup,
)

logger = init_logger(__name__)

# a 64x64 image because some pipelines reject smaller inputs (e.g. FLUX.2's
# diffusers image processor requires both dimensions >= 64px)
MINIMUM_PICTURE_BASE64_FOR_WARMUP = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAS0lEQVR42u3PMQ0AAAwDoEqv9ErYvQQckD4XAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAYHLAB8+AWnmfUycAAAAAElFTkSuQmCC"
WARMUP_AUDIO_SAMPLE_RATE = 16000


def _is_ci_log_env() -> bool:
    return (
        os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
        or os.environ.get("CI", "").lower() == "true"
    )


def get_first_generation_req(req_or_group: Any) -> Req | None:
    """Extract the first req"""
    if isinstance(req_or_group, Req):
        return req_or_group
    if isinstance(req_or_group, list) and req_or_group:
        first_req = req_or_group[0]
        if isinstance(first_req, Req):
            return first_req
    return None


def is_warmup_req(req_or_group: Any) -> bool:
    """either server-based or req-based"""
    req = get_first_generation_req(req_or_group)
    return req.is_warmup if req is not None else False


def is_server_based_warmup(req_or_group: Any) -> bool:
    req = get_first_generation_req(req_or_group)
    return (
        req is not None and req.is_warmup and bool(req.extra.get("server_based_warmup"))
    )


def should_return_warmup_result(req_or_group: Any) -> bool:
    # server-based warmup needs to return to the http server to finish the startup
    req = get_first_generation_req(req_or_group)
    return (
        req is not None
        and req.is_warmup
        and bool(req.extra.get("return_warmup_result"))
    )


def should_run_server_warmup(server_args: ServerArgs) -> bool:
    return server_args.warmup_mode == "server"


def is_realtime_serving(server_args: ServerArgs) -> bool:
    """Synthetic warmup has no realtime session state."""
    return has_realtime_model_adapter(server_args)


def should_run_synthetic_server_warmup(server_args: ServerArgs) -> bool:
    if not (
        should_run_server_warmup(server_args) and supports_synthetic_warmup(server_args)
    ):
        return False
    if not is_realtime_serving(server_args):
        return True
    # The same Nomas server accepts independent offline event requests.
    return bool(
        isinstance(server_args.pipeline_config, NomasPipelineConfig)
        and server_args.enable_breakable_cuda_graph
        and server_args.warmup_resolutions
        and server_args.warmup_num_frames
        and server_args.warmup_sampling_params
    )


def should_run_explicit_client_warmup(server_args: ServerArgs) -> bool:
    return (
        server_args.warmup_mode != "off"
        and server_args.warmup_resolutions is not None
        and supports_synthetic_warmup(server_args)
    )


def auto_residency_skip_reason(server_args: ServerArgs) -> str | None:
    """Final gate for warmup-calibrated residency placement.

    Only rules out paths the planner was not designed for; the workers
    re-check per component (explicit placement, FSDP modules, custom
    strategies, missing sizes) and per measurement.
    """
    args_reason = auto_residency_args_skip_reason(server_args)
    if args_reason is not None:
        return args_reason
    if not should_run_synthetic_server_warmup(server_args):
        return "no synthetic server warmup to calibrate from"
    if not allows_explicit_warmup_residency_calibration(server_args):
        return "explicit warmup resolutions"
    return None


def _auto_residency_status(response: OutputBatch) -> str | None:
    if isinstance(response.output, dict):
        return response.output.get("status")
    return None


def allows_explicit_warmup_residency_calibration(server_args: ServerArgs) -> bool:
    """Whether startup may run residency calibration with explicit resolutions."""
    if server_args.warmup_resolutions is None:
        return True
    config = server_args.pipeline_config
    return (
        isinstance(config, PipelineConfig)
        and config.calibrate_auto_residency_with_explicit_warmup_resolutions
    )


async def _rollback_auto_residency_and_rewarm(
    server_args: ServerArgs,
    forward: Callable[[Any], Awaitable[OutputBatch]],
    error: Exception,
    *,
    context: str = "Post-adjustment calibration failed",
) -> None:
    from sglang.multimodal_gen.runtime.entrypoints.control_requests import (
        AutoResidencyReq,
    )
    from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
        PLACEMENT_STATUS_ROLLED_BACK,
    )

    logger.warning("%s (%s); rolling back auto residency", context, error)
    rollback = await forward(AutoResidencyReq(action="rollback"))
    if (
        rollback.error is not None
        or _auto_residency_status(rollback) != PLACEMENT_STATUS_ROLLED_BACK
    ):
        raise RuntimeError(
            f"auto residency rollback failed: {rollback.error}"
        ) from error
    # Restore warm caches for the original placement before turning ready.
    await run_async_client_warmup(server_args, forward, rewarm=True)


async def maybe_apply_auto_residency(
    server_args: ServerArgs,
    forward: Callable[[Any], Awaitable[OutputBatch]],
) -> None:
    """Adjust implicit component residency after warmup, then re-warm.

    Runs between the synthetic warmup and the ready signal, so the residency
    is frozen before ``/health`` turns 200. If an adjustment or its calibration
    fails, the workers roll back and retain the original placement; only a
    failed rollback or fatal device error raises and aborts startup.
    """
    from sglang.multimodal_gen.runtime.entrypoints.control_requests import (
        AutoResidencyReq,
    )
    from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
        PLACEMENT_STATUS_ADJUSTED,
        PLACEMENT_STATUS_ROLLBACK_FAILED,
        PLACEMENT_STATUS_ROLLED_BACK,
        PLACEMENT_STATUS_VALIDATED,
    )

    skip_reason = auto_residency_skip_reason(server_args)
    if skip_reason is not None:
        log = logger.info if server_args.performance_mode == "auto" else logger.debug
        log("Auto residency: skipped (%s)", skip_reason)
        return

    logger.info(
        "Server warmup complete; adjusting component residency for the "
        "default workload (--performance-mode auto)."
    )
    fail_open = allows_explicit_warmup_residency_calibration(server_args)

    try:
        response = await forward(AutoResidencyReq(action="apply"))
    except Exception as error:
        if not fail_open:
            raise
        # Fan-out applies sequentially across DP replicas, so an RPC failure
        # on a later replica may leave earlier replicas adjusted. Roll back
        # every replica and rewarm before continuing on the original strategy.
        await _rollback_auto_residency_and_rewarm(
            server_args,
            forward,
            error,
            context="Auto residency apply request failed",
        )
        return

    status = _auto_residency_status(response)
    recovering_from_oom = bool(
        isinstance(response.output, dict) and response.output.get("recovering_from_oom")
    )
    if status == PLACEMENT_STATUS_ROLLBACK_FAILED:
        raise RuntimeError(f"auto residency rollback failed: {response.error}")
    if response.fatal_error is not None:
        raise RuntimeError(response.error or response.fatal_error)
    if response.error is not None:
        if status == PLACEMENT_STATUS_ROLLED_BACK:
            await run_async_client_warmup(server_args, forward, rewarm=True)
        logger.warning(
            "Auto residency adjustment not applied; continuing on the original "
            "strategy: %s",
            response.error,
        )
        return
    if status != PLACEMENT_STATUS_ADJUSTED:
        if recovering_from_oom:
            raise RuntimeError(
                "default workload exceeds the VRAM budget and auto residency "
                "found no feasible placement"
            )
        return

    short_validation = bool(
        isinstance(response.output, dict) and response.output.get("short_validation")
    )
    # Resident-only changes need one minimum-step full-shape pass for memory
    # safety (clamped to each sampling class's minimum inside
    # build_client_warmup_reqs); other changes keep the longer timing sample.
    try:
        validation_options = {"step_limit": 1} if short_validation else {}
        await run_async_client_warmup(
            server_args,
            forward,
            rewarm=True,
            **validation_options,
        )
        validation = await forward(AutoResidencyReq(action="validate"))
    except Exception as error:
        await _rollback_auto_residency_and_rewarm(server_args, forward, error)
        return

    validation_status = _auto_residency_status(validation)
    if validation_status == PLACEMENT_STATUS_ROLLBACK_FAILED:
        raise RuntimeError(f"auto residency rollback failed: {validation.error}")
    if validation_status == PLACEMENT_STATUS_ROLLED_BACK:
        await run_async_client_warmup(server_args, forward, rewarm=True)
        return
    if validation.error is not None or validation_status != PLACEMENT_STATUS_VALIDATED:
        await _rollback_auto_residency_and_rewarm(
            server_args,
            forward,
            RuntimeError(
                validation.error
                or "post-adjustment calibration returned no validation result"
            ),
        )


# Enough to clear a probe that overshot the card, few enough that a failure
# which is not about probe size gives up quickly instead of walking the
# workload down to nothing.
MAX_WARMUP_DEGRADE_ATTEMPTS = 3


_OUT_OF_MEMORY_MARKERS = (
    "out of memory",
    "outofmemory",
    "cudaerrormemoryallocation",
    "cublas_status_alloc_failed",
    "cannot allocate memory",
    "unable to allocate",
)


def _is_out_of_memory(error: Any) -> bool:
    text = str(error).lower()
    return any(marker in text for marker in _OUT_OF_MEMORY_MARKERS)


def _degrade_after_oom(server_args: ServerArgs, req: Req) -> Req | None:
    """Next warmup probe to try after `req` ran the card out of memory.

    Only memory failures are worth retrying smaller; anything else fails the
    same way at every size and should surface instead of being shrunk away.
    """
    lighter = lighten_warmup_req(server_args, req)
    if lighter is None:
        return None
    logger.warning(
        "%s ran out of memory; retrying warmup at %s",
        format_warmup_req(req),
        format_warmup_req(lighter),
    )
    return lighter


def format_warmup_req(req_or_group: Any) -> str:
    req = get_first_generation_req(req_or_group)
    if req is not None and req.extra.get("auto_residency_full_shape_probe"):
        prefix = "auto residency probe"
    else:
        prefix = (
            "server warmup req"
            if is_server_based_warmup(req_or_group)
            else "warmup req"
        )
    if req is None:
        return prefix

    width = getattr(req, "width", None)
    height = getattr(req, "height", None)
    shape = "action" if width is None or height is None else f"{width}x{height}"
    num_frames = getattr(req, "num_frames", None)
    if num_frames is not None and num_frames > 1:
        shape += f"x{num_frames}f"

    default_steps = req.extra.get("cache_dit_num_inference_steps")
    if default_steps is not None and default_steps != req.num_inference_steps:
        steps = f"{req.num_inference_steps}/{default_steps} steps"
    else:
        steps = f"{req.num_inference_steps} step"
        if req.num_inference_steps != 1:
            steps += "s"

    return f"{prefix} ({shape}, {steps})"


def build_client_warmup_reqs(
    server_args: ServerArgs,
    *,
    warmup_input_path: str | None = None,
    warmup_audio_path: str | None = None,
    rewarm: bool = False,
    step_limit: int | None = None,
) -> list[Req]:
    def build_case(config: ServerArgs) -> list[Req]:
        return build_warmup_reqs(
            config,
            warmup_resolutions=config.warmup_resolutions,
            warmup_input_path=warmup_input_path,
            warmup_audio_path=warmup_audio_path,
            return_warmup_result=True,
            server_based_warmup=True,
            include_secondary_probe=not rewarm,
        )

    warmup_reqs = build_case(server_args)
    for overrides in (
        getattr(server_args, "bcg_extra_warmup_sampling_params", None) or ()
    ):
        case = copy(server_args)
        case.warmup_sampling_params = overrides
        warmup_reqs.extend(build_case(case))
    if warmup_reqs:
        # include real-path compile prewarms, whose is_warmup is deliberately false
        warmup_reqs[-1].extra["warmup_last"] = True
    warmup_total = sum(1 for req in warmup_reqs if req.is_warmup)
    for req in warmup_reqs:
        if req.is_warmup:
            req.extra["warmup_total"] = warmup_total
            if step_limit is not None:
                floor = (
                    int(type(req.sampling_params).min_num_inference_steps)
                    if isinstance(req, Req)
                    and isinstance(req.sampling_params, SamplingParams)
                    else 1
                )
                req.num_inference_steps = min(
                    req.num_inference_steps, max(step_limit, floor)
                )
        if rewarm:
            # a repeat pass after an auto-residency change: keep it out of
            # the scheduler's warmup progress accounting (already at N/N)
            req.extra["server_warmup_rewarm"] = True
    return warmup_reqs


class AutoResidencyProbeOOM(RuntimeError):
    """An eligible GPU worker ran out of memory during its warmup probe."""


async def _warm_replica(
    server_args: ServerArgs,
    forward: Callable[..., Awaitable[OutputBatch]],
    replica: int,
    warmup_reqs: list[Req],
) -> None:
    for req in warmup_reqs:
        response = await forward(req, replica=replica)
        for _ in range(MAX_WARMUP_DEGRADE_ATTEMPTS):
            if response.error is None or not _is_out_of_memory(response.error):
                break
            # preserve the planner's failed target-shape measurement per replica
            if auto_residency_skip_reason(server_args) is None:
                raise AutoResidencyProbeOOM(response.error)
            lighter = _degrade_after_oom(server_args, req)
            if lighter is None:
                break
            req = lighter
            response = await forward(req, replica=replica)
        if response.error is not None:
            raise RuntimeError(response.error)


def _should_check_calibration_cache(
    server_args: ServerArgs,
    warmup_reqs: list[Req],
    *,
    rewarm: bool,
) -> bool:
    if rewarm or len(warmup_reqs) <= 1 or not envs.SGLANG_AUTO_RESIDENCY_CACHE:
        return False
    first_req = warmup_reqs[0]
    if (
        not isinstance(first_req, Req)
        or first_req.metrics is None
        or not first_req.metrics.auto_residency_calibration
    ):
        return False
    return auto_residency_skip_reason(server_args) is None


async def _calibration_cache_hit(
    forward: Callable[..., Awaitable[OutputBatch]],
) -> bool:
    from sglang.multimodal_gen.runtime.entrypoints.control_requests import (
        AutoResidencyReq,
    )
    from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
        PLACEMENT_STATUS_CACHE_HIT,
    )

    try:
        response = await forward(AutoResidencyReq(action="check_cache"))
    except Exception as error:
        logger.warning(
            "Auto residency calibration cache check failed (%s); "
            "falling back to full calibration probes.",
            error,
        )
        return False
    if response.fatal_error is not None:
        raise RuntimeError(response.error or response.fatal_error)
    if response.error is not None:
        logger.warning(
            "Auto residency calibration cache check returned an error (%s); "
            "falling back to full calibration probes.",
            response.error,
        )
        return False
    return _auto_residency_status(response) == PLACEMENT_STATUS_CACHE_HIT


async def _warm_all_replicas(
    server_args: ServerArgs,
    forward: Callable[..., Awaitable[OutputBatch]],
    warmup_reqs: list[Req],
) -> None:
    # let every replica finish before judging, so a failed one does not
    # leave its siblings warming in the background of live traffic
    results = await asyncio.gather(
        *(
            _warm_replica(server_args, forward, replica, warmup_reqs)
            for replica in range(len(server_args.scheduler_endpoints))
        ),
        return_exceptions=True,
    )
    # Only a worker's probe OOM is recoverable. Never hide a different
    # replica's fatal error behind the first replica's OOM.
    for result in results:
        if isinstance(result, BaseException) and not isinstance(
            result, AutoResidencyProbeOOM
        ):
            raise result
    for result in results:
        if isinstance(result, AutoResidencyProbeOOM):
            raise result


async def run_async_client_warmup(
    server_args: ServerArgs,
    forward: Callable[..., Awaitable[OutputBatch]],
    *,
    rewarm: bool = False,
    step_limit: int | None = None,
    check_backend: Callable[[], None] | None = None,
) -> None:
    """Warm every replica with the full request list.

    `forward(req, replica=i)` must deliver to replica i: each replica compiles
    and allocates on its own GPUs, and each counts the same `warmup_total`.
    `check_backend` must raise if serving is no longer possible.
    """
    warmup_reqs: list[Req] = []
    try:
        warmup_input_path = None
        if should_include_warmup_image(server_args, server_based_warmup=True):
            warmup_input_path = prepare_warmup_image_path(server_args)
        warmup_audio_path = None
        if should_include_warmup_audio(server_args):
            warmup_audio_path = prepare_warmup_audio_path(server_args)

        warmup_reqs = build_client_warmup_reqs(
            server_args,
            warmup_input_path=warmup_input_path,
            warmup_audio_path=warmup_audio_path,
            rewarm=rewarm,
            step_limit=step_limit,
        )
        if _should_check_calibration_cache(server_args, warmup_reqs, rewarm=rewarm):
            await _warm_all_replicas(server_args, forward, warmup_reqs[:1])
            if check_backend is not None:
                check_backend()
            if not await _calibration_cache_hit(forward):
                await _warm_all_replicas(server_args, forward, warmup_reqs[1:])
        else:
            await _warm_all_replicas(server_args, forward, warmup_reqs)
    except Exception:
        if check_backend is not None:
            check_backend()
        raise
    finally:
        cleanup_warmup_temp_dirs(warmup_reqs)


def _warm_replica_sync(
    server_args: ServerArgs,
    forward: Callable[..., OutputBatch],
    replica: int,
    warmup_reqs: list[Req],
) -> None:
    for req in warmup_reqs:
        response = forward(req, replica=replica)
        for _ in range(MAX_WARMUP_DEGRADE_ATTEMPTS):
            if response.error is None or not _is_out_of_memory(response.error):
                break
            # preserve the planner's failed target-shape measurement per replica
            if auto_residency_skip_reason(server_args) is None:
                break
            lighter = _degrade_after_oom(server_args, req)
            if lighter is None:
                break
            req = lighter
            response = forward(req, replica=replica)
        if response.error is not None:
            raise RuntimeError(response.error)


def run_sync_client_warmup(
    server_args: ServerArgs,
    forward: Callable[..., OutputBatch],
) -> None:
    """Warm every replica with the full request list; see the async variant."""
    warmup_reqs: list[Req] = []
    try:
        warmup_input_path = None
        if should_include_warmup_image(server_args, server_based_warmup=True):
            warmup_input_path = prepare_warmup_image_path(server_args)
        warmup_audio_path = None
        if should_include_warmup_audio(server_args):
            warmup_audio_path = prepare_warmup_audio_path(server_args)

        warmup_reqs = build_client_warmup_reqs(
            server_args,
            warmup_input_path=warmup_input_path,
            warmup_audio_path=warmup_audio_path,
        )
        replicas = range(len(server_args.scheduler_endpoints))
        # leaving the pool waits for every replica, so a failed one does not leave
        # its siblings warming in the background
        with ThreadPoolExecutor(max_workers=max(len(replicas), 1)) as pool:
            futures = [
                pool.submit(
                    _warm_replica_sync, server_args, forward, replica, warmup_reqs
                )
                for replica in replicas
            ]
        for future in futures:
            future.result()
    finally:
        cleanup_warmup_temp_dirs(warmup_reqs)


def _warmup_uploads_dir(server_args: ServerArgs) -> str:
    if server_args.input_save_path is not None:
        uploads_dir = server_args.input_save_path
        os.makedirs(uploads_dir, exist_ok=True)
    else:
        uploads_dir = tempfile.mkdtemp(prefix="sglang_input_")
    return uploads_dir


def prepare_warmup_image_path(server_args: ServerArgs) -> str:
    warmup_image_base = os.path.join(_warmup_uploads_dir(server_args), "warmup_image")
    return save_base64_image_to_path(
        MINIMUM_PICTURE_BASE64_FOR_WARMUP, warmup_image_base
    )


def prepare_warmup_audio_path(server_args: ServerArgs) -> str:
    warmup_audio_path = os.path.join(
        _warmup_uploads_dir(server_args), "warmup_audio.wav"
    )
    # One second of 16-bit mono silence; audio shorter than a clip is zero-padded by the encoder.
    with wave.open(warmup_audio_path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(WARMUP_AUDIO_SAMPLE_RATE)
        f.writeframes(bytes(2 * WARMUP_AUDIO_SAMPLE_RATE))
    return warmup_audio_path


class SchedulerWarmupMixin:
    # A failed request-based warmup leaves the next request cold.
    _req_based_warmup_failed: bool = False

    @staticmethod
    def _format_warmup_req(req_or_group: Any) -> str:
        return format_warmup_req(req_or_group)

    def _warmup_progress_total(self, req_or_group: Any | None = None) -> int:
        req = get_first_generation_req(req_or_group)
        if req is not None:
            warmup_total = req.extra.get("warmup_total")
            if warmup_total is not None:
                return warmup_total

        return max(self._warmup_total, 1)

    def _ensure_warmup_progress_bar(self, req_or_group: Any) -> None:
        if not self._show_warmup_progress:
            return

        ci_log_env = _is_ci_log_env()
        if self._warmup_progress_bar is None:
            self._warmup_progress_bar = tqdm(
                total=self._warmup_progress_total(req_or_group),
                desc="Warmup requests",
                unit="req",
                disable=ci_log_env,
            )
            if ci_log_env:
                logger.info(
                    "Warmup requests: 0/%s %s",
                    self._warmup_progress_bar.total,
                    self._format_warmup_req(req_or_group),
                )
        self._warmup_progress_bar.set_postfix_str(
            self._format_warmup_req(req_or_group), refresh=False
        )

    def _advance_warmup_progress_bar(
        self, req_or_group: Any, output_batch: OutputBatch
    ) -> None:
        if not self._show_warmup_progress:
            return

        if self._warmup_progress_bar is None:
            self._ensure_warmup_progress_bar(req_or_group)

        if output_batch.metrics is not None:
            last_duration_s = output_batch.metrics.total_duration_s
            self._warmup_progress_bar.set_postfix_str(
                f"{self._format_warmup_req(req_or_group)}, last={last_duration_s:.2f}s",
                refresh=False,
            )
        self._warmup_progress_bar.update(1)
        progress_n = self._warmup_processed
        if _is_ci_log_env():
            logger.info(
                "Warmup requests: %s/%s %s",
                progress_n,
                self._warmup_progress_bar.total,
                self._format_warmup_req(req_or_group),
            )

        if progress_n >= self._warmup_progress_bar.total:
            self._finish_warmup_progress_bar()

    def _finish_warmup_progress_bar(self) -> None:
        if self._warmup_progress_bar is not None:
            self._warmup_progress_bar.close()
            self._warmup_progress_bar = None

    def _warn_if_bcg_captured_nothing(self) -> None:
        """BCG takes effect only where a denoising stage captures; warmup is
        where it captures, so after the first warmup an empty count is final."""
        if (
            self._checked_bcg_capture
            or not self.server_args.enable_breakable_cuda_graph
        ):
            return
        self._checked_bcg_capture = True
        from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
            BaseBreakableCudaGraphRunner,
        )

        if BaseBreakableCudaGraphRunner.num_captures == 0:
            logger.warning(
                "[Diffusion BCG] warmup captured no breakable CUDA graphs for %s, "
                "so it runs eager: its denoising stage does not capture them, or "
                "capture was rejected above.",
                self.server_args.model_path,
            )

    def _log_warmup_result(
        self,
        output_batch: OutputBatch,
        req_or_group: Any,
        is_warmup: bool,
    ) -> None:
        if not is_warmup:
            return

        req = get_first_generation_req(req_or_group)
        if req is not None and req.extra.get("server_warmup_rewarm"):
            # auto-residency re-warm passes repeat already-counted requests;
            # advancing the bar again would log N+1/N in CI
            if output_batch.error is not None:
                logger.warning(
                    "%s processing failed: %s",
                    self._format_warmup_req(req_or_group),
                    output_batch.error,
                )
            return

        server_based_warmup = is_server_based_warmup(req_or_group)
        self._warmup_processed += 1
        self._advance_warmup_progress_bar(req_or_group, output_batch)

        if output_batch.error is None:
            self._warn_if_bcg_captured_nothing()
            if (
                not server_based_warmup
                and not self._logged_server_ready_after_warmup
                and (
                    self._warmup_total <= 0
                    or self._warmup_processed >= self._warmup_total
                )
            ):
                logger.info("The server is fired up and ready to roll!")
                self._logged_server_ready_after_warmup = True
        else:
            warmup_desc = self._format_warmup_req(req_or_group)
            logger.warning("%s processing failed: %s", warmup_desc, output_batch.error)
            if not server_based_warmup:
                self._req_based_warmup_failed = True

    def process_received_reqs_with_req_based_warmup(
        self, recv_reqs: list[tuple[bytes, Any]]
    ) -> list[tuple[bytes, Any]]:
        if (
            self.req_based_warmup_scheduled
            or self.server_args.warmup_mode != "request"
            or not recv_reqs
            or self.server_args.warmup_resolutions is not None
        ):
            return recv_reqs

        identity, req_or_group = recv_reqs[0]
        req = get_first_generation_req(req_or_group)
        if req is not None:
            warmup_req = req.copy_as_warmup(self.server_args.warmup_steps)
            warmup_req.extra["warmup_last"] = True
            recv_reqs.insert(0, (identity, warmup_req))
            self._warmup_total = 1
            self._warmup_processed = 0
            self.req_based_warmup_scheduled = True
        return recv_reqs
