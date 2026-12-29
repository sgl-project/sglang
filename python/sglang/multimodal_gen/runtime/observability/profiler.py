import contextlib
import gzip
import os
from collections.abc import Iterator
from pathlib import Path

import torch

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_replica_group,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import CYAN, RESET, init_logger
from sglang.srt.environ import envs as srt_envs
from sglang.srt.hardware_backend.npu import get_torch_npu
from sglang.srt.observability.profile_analysis_npu import NPUTraceHandler

if current_platform.is_npu():
    NPUTraceHandler.apply_patches("diffusion")

logger = init_logger(__name__)


@contextlib.contextmanager
def maybe_record_function(name: str, enabled: bool = True) -> Iterator[None]:
    """Named ``torch.profiler`` span, near-free when no profiler is active.
    ``enabled`` mirrors :func:`maybe_nvtx_range` for per-request gates such
    as warmup exclusion.
    """
    # Gate on the process-wide module flag; the thread-local _profiler_enabled()
    # is False under profile_all_threads=True and on non-initiating threads.
    if not enabled or not torch.autograd.profiler._is_profiler_enabled:
        yield
        return
    with torch.profiler.record_function(name):
        yield


def _resolve_profiler_log_dir(log_dir: str | None) -> str:
    if log_dir is not None:
        return log_dir

    diffusion_profiler_dir = envs.SGLANG_DIFFUSION_TORCH_PROFILER_DIR
    if diffusion_profiler_dir:
        return diffusion_profiler_dir

    # Unlike the LLM server (/tmp), diffusion traces default to ./logs.
    if srt_envs.SGLANG_TORCH_PROFILER_DIR.is_set():
        return srt_envs.SGLANG_TORCH_PROFILER_DIR.get()
    return "./logs"


class SGLDiffusionProfiler:
    """
    A wrapper around torch.profiler to simplify usage in pipelines.
    Supports both full profiling and scheduled profiling.

    1. if profile_all_stages is on: profile all stages, including all denoising steps
    2. otherwise, if num_profiled_timesteps is specified: profile {num_profiled_timesteps} denoising steps. profile all steps if num_profiled_timesteps==-1
    """

    _instance = None
    # The registered torch ExecutionTraceObserver, if any; None until
    # __init__ registers one, so releasing it is always safe.
    _et_observer: "torch.profiler.ExecutionTraceObserver | None" = None

    def __init__(
        self,
        request_id: str | None = None,
        rank: int = 0,
        full_profile: bool = False,
        activities: list[str] | None = None,
        num_steps: int | None = None,
        num_inference_steps: int | None = None,
        log_dir: str | None = None,
        with_stack: bool | None = None,
        record_shapes: bool | None = None,
        is_host: bool = False,
        record_execution_trace: bool = False,
    ):
        self.request_id = request_id or "profile_trace"
        self.rank = rank
        self.full_profile = full_profile
        self.is_host = is_host

        self.log_dir = _resolve_profiler_log_dir(log_dir)

        env_with_stack = srt_envs.SGLANG_PROFILE_WITH_STACK.get()
        env_record_shapes = srt_envs.SGLANG_PROFILE_RECORD_SHAPES.get()

        self.with_stack = with_stack if with_stack is not None else env_with_stack
        self.record_shapes = (
            record_shapes if record_shapes is not None else env_record_shapes
        )

        try:
            os.makedirs(self.log_dir, exist_ok=True)
        except OSError:
            pass

        if activities:
            activities = self._resolve_activities(activities)
        else:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if current_platform.is_cuda_alike():
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            if current_platform.is_npu():
                activities.append(get_torch_npu().profiler.ProfilerActivity.NPU)

            if hasattr(torch, "xpu") and torch.xpu.is_available():
                activities.append(torch.profiler.ProfilerActivity.XPU)

        common_torch_profiler_args = dict(
            activities=activities,
            record_shapes=self.record_shapes,
            with_stack=self.with_stack,
            on_trace_ready=(
                NPUTraceHandler.get_on_trace_ready(self.log_dir)
                if current_platform.is_npu()
                else None
            ),
        )
        self._et_observer = self._register_execution_trace_observer(
            record_execution_trace
        )
        if self._et_observer is not None:
            # Shared by the full-stage and the scheduled profiler below.
            common_torch_profiler_args["execution_trace_observer"] = self._et_observer

        logger.info(
            f"Profiler config: output_dir={self.log_dir}, "
            f"with_stack={self.with_stack}, record_shapes={self.record_shapes}, "
            f"activities={[a.name for a in activities]}"
        )
        if self.full_profile:
            # profile all stages
            self.profiler = torch.profiler.profile(**common_torch_profiler_args)
            self.profile_mode_id = "full stages"
        else:
            # profile denoising stage only
            warmup = 0 if num_steps == -1 else 1
            num_actual_steps = num_inference_steps if num_steps == -1 else num_steps
            self.num_active_steps = num_actual_steps + warmup
            self.profiler = torch.profiler.profile(
                **common_torch_profiler_args,
                schedule=torch.profiler.schedule(
                    skip_first=0,
                    wait=0,
                    warmup=warmup,
                    active=num_actual_steps,
                    repeat=1,
                ),
            )
            self.profile_mode_id = f"{num_actual_steps} steps"

        logger.info(f"Profiling request: {request_id} for {self.profile_mode_id}...")

        self.has_stopped = False

        SGLDiffusionProfiler._instance = self
        self.start()

    @staticmethod
    def _resolve_activities(
        activities: list[str] | None,
    ) -> list[torch.profiler.ProfilerActivity]:
        """
        Resolve user-provided activity strings to torch profiler activities.
        """

        def _default() -> list[torch.profiler.ProfilerActivity]:
            ret = [torch.profiler.ProfilerActivity.CPU]
            if current_platform.is_cuda_alike():
                ret.append(torch.profiler.ProfilerActivity.CUDA)
            return ret

        if not activities:
            return _default()

        use_cpu = False
        use_cuda = False
        for a in activities:
            if a is None:
                continue
            s = str(a).strip().lower()
            if s == "cpu":
                use_cpu = True
            elif s in ("gpu", "cuda"):
                if current_platform.is_cuda_alike():
                    use_cuda = True
                else:
                    logger.warning(
                        "Profiler activities requested GPU/CUDA but CUDA is not available; ignoring."
                    )
            else:
                logger.warning(f"Unknown profiler activity: {a!r}; ignoring.")

        ret: list[torch.profiler.ProfilerActivity] = []
        if use_cpu:
            ret.append(torch.profiler.ProfilerActivity.CPU)
        if use_cuda:
            ret.append(torch.profiler.ProfilerActivity.CUDA)

        return ret or _default()

    def _trace_stem(self) -> str:
        """``{profile_id}-host`` for the host process, ``{profile_id}-rank-{rank}``
        for a GPU worker; shared by the chrome trace and the execution trace."""
        if self.is_host:
            return f"{self.request_id}-host"
        return f"{self.request_id}-rank-{self.rank}"

    def _register_execution_trace_observer(
        self, record_execution_trace: bool
    ) -> "torch.profiler.ExecutionTraceObserver | None":
        """Register a torch ExecutionTraceObserver writing ``*.et.json`` next
        to the chrome trace, or return None when ET capture is off or unsupported.

        torch keeps a single process-global observer: a second registration is
        ignored and its file is never written, so ``stop()`` and a failed
        ``start()`` release it through ``_release_execution_trace_observer``.
        """
        if not record_execution_trace:
            return None
        # Neither torch_npu's patched profiler nor the Metal profiler takes the
        # execution_trace_observer kwarg.
        if current_platform.is_npu() or current_platform.is_mps():
            logger.warning(
                "Execution trace capture is unsupported on NPU and MPS; skipping it."
            )
            return None
        if not hasattr(torch.profiler, "ExecutionTraceObserver"):
            logger.warning(
                "This torch build has no ExecutionTraceObserver; "
                "skipping execution trace capture."
            )
            return None
        et_path = str(Path(self.log_dir, f"{self._trace_stem()}.et.json").resolve())
        observer = torch.profiler.ExecutionTraceObserver()
        observer.register_callback(et_path)
        logger.info(f"Will save execution trace to: {CYAN}{et_path}{RESET}")
        return observer

    def _release_execution_trace_observer(self) -> None:
        if self._et_observer is None:
            return
        self._et_observer.unregister_callback()
        self._et_observer = None

    def start(self):
        logger.info("Starting Profiler...")
        try:
            self.profiler.start()
        except Exception:
            # A profiler that never started never releases the observer, which
            # would make torch silently drop the next profile's execution trace.
            self._release_execution_trace_observer()
            raise

    def _step(self):
        self.profiler.step()

    def step_stage(self):
        if self.full_profile:
            self._step()

    def step_denoising_step(self):
        if not self.full_profile:
            if self.num_active_steps >= 0:
                self._step()
                self.num_active_steps -= 1
            else:
                # early exit when enough steps are captured, to reduce the trace file size
                self.stop(dump_rank=0)

    @classmethod
    def get_instance(cls) -> "SGLDiffusionProfiler":
        return cls._instance

    def stop(self, export_trace: bool = True, dump_rank: int | None = None):
        if self.has_stopped:
            return
        self.has_stopped = True
        logger.info("Stopping Profiler...")
        try:
            if current_platform.is_npu():
                group = get_replica_group() if model_parallel_is_initialized() else None
                NPUTraceHandler.stop_capture(
                    self.profiler,
                    export_trace=export_trace,
                    synchronize=True,
                    rank=self.rank,
                    cpu_group=group.cpu_group if group is not None else None,
                )
            else:
                if current_platform.is_cuda_alike():
                    torch.cuda.synchronize()
                self.profiler.stop()
                if export_trace and (dump_rank is None or dump_rank == self.rank):
                    self._export_trace()
        finally:
            # profiler.stop() finalized the *.et.json; releasing the
            # process-global observer lets the next profile register its own.
            self._release_execution_trace_observer()
            SGLDiffusionProfiler._instance = None

    def stop_on_error(self, dump_rank: int | None = None):
        """Clean up locally without masking an inference error or cancellation."""
        try:
            self.stop(export_trace=not current_platform.is_npu(), dump_rank=dump_rank)
        except Exception:
            logger.exception("Failed to stop profiler while handling a request error")

    def _export_trace(self):
        try:
            os.makedirs(self.log_dir, exist_ok=True)

            # Filename format:
            # - Host process: {profile_id}-host.trace.json.gz
            # - GPU Worker:   {profile_id}-rank-{rank}.trace.json.gz
            filename = f"{self._trace_stem()}.trace.json.gz"

            trace_path = str(Path(self.log_dir, filename).resolve())
            self.profiler.export_chrome_trace(trace_path)

            if self._check_trace_integrity(trace_path):
                logger.info(f"Saved profiler traces to: {CYAN}{trace_path}{RESET}")
            else:
                logger.warning(f"Trace file may be corrupted: {trace_path}")
        except Exception as e:
            logger.error(f"Failed to save trace: {e}")

    def _check_trace_integrity(self, trace_path: str) -> bool:
        try:
            if not os.path.exists(trace_path) or os.path.getsize(trace_path) == 0:
                return False

            with gzip.open(trace_path, "rb") as f:
                content = f.read()
                if content.count(b"\x1f\x8b") > 1:
                    logger.warning("Multiple gzip headers detected")
                    return False

            return True
        except Exception as e:
            logger.warning(f"Trace file integrity check failed: {e}")
            return False
