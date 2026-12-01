"""Per-step uniform verify width for the static DSpark verify.

Every request of a step verifies the same number of tokens ``w``: the anchor plus the
first ``w - 1`` drafts of the unchanged proposal. Each extra width owns a target
attention backend, decode graphs and a verify epilogue built for ``w`` tokens per
request; the worker swaps the backend and graphs onto the target model runner around
the verify forward only. An eligible step verifies at SGLANG_DSPARK_FORCE_VERIFY_WIDTH;
every other step keeps the full width.
"""

from __future__ import annotations

import contextlib
import logging
import time
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import msgspec

from sglang.srt.model_executor.cuda_graph_config import Phase, with_phase
from sglang.srt.runtime_context import get_exec, get_spec
from sglang.srt.utils.device import get_available_gpu_memory
from sglang.srt.utils.log_utils import log_info_on_rank0

if TYPE_CHECKING:
    from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
    from sglang.srt.speculative.dspark_components.dspark_planner import VerifyWindow

logger = logging.getLogger(__name__)


class VerifyWidthRuntime(msgspec.Struct, frozen=True):
    width: int
    attn_backend: object
    # None without decode graphs: the width's steps run eagerly.
    graph_runner: Optional[object]
    # None without a full-width epilogue to mirror.
    epilogue: Optional[object]
    # The batch sizes ``graph_runner`` captured, ascending; empty without graphs.
    capture_bs: tuple[int, ...] = ()


@contextlib.contextmanager
def use_verify_width_runtime(model_runner, runtime: Optional[VerifyWidthRuntime]):
    """Serve the verify forward from ``runtime``'s backend and graphs. ``None`` keeps
    the full-width ones the runner was initialized with."""
    if runtime is None:
        yield
        return
    saved = (model_runner.attn_backend, model_runner.decode_cuda_graph_runner)
    model_runner.attn_backend = runtime.attn_backend
    model_runner.decode_cuda_graph_runner = runtime.graph_runner
    try:
        yield
    finally:
        model_runner.attn_backend, model_runner.decode_cuda_graph_runner = saved


class VerifyWidthController:
    """The extra-width runtimes and the width of each step. The choice depends only on
    the step's batch size and flags, which every TP rank shares, so the ranks verify at
    the same width."""

    def __init__(
        self,
        *,
        widths: Sequence[int],
        full_width: int,
        forced_width: Optional[int],
        max_bs: int,
    ) -> None:
        self.widths = sorted(set(widths))
        self.full_width = full_width
        if forced_width is None:
            raise ValueError(
                "SGLANG_DSPARK_VERIFY_WIDTHS needs SGLANG_DSPARK_FORCE_VERIFY_WIDTH: "
                "no width policy chooses the width per step yet."
            )
        if forced_width not in (*self.widths, full_width):
            raise ValueError(
                f"SGLANG_DSPARK_FORCE_VERIFY_WIDTH={forced_width} is not one of the "
                f"verify widths {[*self.widths, full_width]}."
            )
        self.forced_width = forced_width
        self.max_bs = max_bs
        self.runtimes: dict[int, VerifyWidthRuntime] = {}
        self.num_narrow_steps = 0

    def build_runtimes(
        self,
        *,
        model_runner,
        capture_graphs: bool,
        full_epilogue,
        make_epilogue: Callable[[int, int], object],
    ) -> None:
        """Build a target attention backend, decode graphs when allowed, and an
        epilogue for every extra width. The backend and the graph runner read
        speculative_num_draft_tokens and the decode capture sizes at construction."""
        capture_bs = narrow_capture_bs(
            get_exec().graph.cuda_graph_config.decode.bs, max_bs=self.max_bs
        )
        for width in self.widths:
            tic = time.perf_counter()
            before = get_available_gpu_memory(model_runner.device, model_runner.gpu_id)
            epilogue = (
                None
                if full_epilogue is None
                else make_epilogue(width, max(capture_bs, default=1))
            )
            with (
                _epilogue_hook_swapped(model_runner, old=full_epilogue, new=epilogue),
                get_spec().override(speculative_num_draft_tokens=width),
                _decode_capture_bs(capture_bs),
            ):
                attn_backend = _new_attention_backend(model_runner)
                graph_runner = (
                    model_runner._decode_cuda_graph_runner_cls()(
                        model_runner,
                        attn_backend=attn_backend,
                        speculative_num_draft_tokens=width,
                    )
                    if capture_graphs and capture_bs
                    else None
                )
            runtime = VerifyWidthRuntime(
                width=width,
                attn_backend=attn_backend,
                graph_runner=graph_runner,
                epilogue=epilogue,
                capture_bs=tuple(sorted(getattr(graph_runner, "capture_bs", ()) or ())),
            )
            self.runtimes[width] = runtime
            after = get_available_gpu_memory(model_runner.device, model_runner.gpu_id)
            log_info_on_rank0(
                logger,
                f"DSpark verify width {width}: attention backend, "
                f"{len(runtime.capture_bs)} decode graphs (bs {list(runtime.capture_bs)})"
                f"{', epilogue' if epilogue is not None else ''} built in "
                f"{time.perf_counter() - tic:.1f} s, {before - after:.2f} GB; steps "
                f"verify at width {self.forced_width} up to bs {self.max_bs}.",
            )

    def select(
        self, *, bs: int, eligible: bool
    ) -> tuple[int, Optional[VerifyWidthRuntime]]:
        """The step's verify width and its runtime (None: the full-width one)."""
        runtime = self.runtimes.get(self.forced_width)
        if (
            not eligible
            or runtime is None
            or bs > self.max_bs
            or (runtime.capture_bs and bs > runtime.capture_bs[-1])
        ):
            return self.full_width, None
        self.num_narrow_steps += 1
        if self.num_narrow_steps == 1:
            log_info_on_rank0(
                logger, f"DSpark verify at width {runtime.width} (first step, bs {bs})."
            )
        return runtime.width, runtime


def verify_width_unsupported_reason(
    *,
    mode_value: str,
    attn_dp_enabled: bool,
    pp_size: int,
    target_is_mambaish: bool,
    simulate_acc_len: float,
    defers_draft_kv: bool,
    debug_observers: bool,
    megakernel_runtime: bool,
) -> Optional[str]:
    """Why per-step verify widths cannot run here, or None. The debug observers read
    full-width verify tensors, so they pin the full width."""
    if mode_value != "static":
        return f"needs SGLANG_RAGGED_VERIFY_MODE=static, got {mode_value!r}"
    if attn_dp_enabled:
        return "not supported with attention DP"
    if pp_size != 1:
        return "not supported with pipeline parallelism"
    if target_is_mambaish:
        return "not supported for mamba / linear-attention targets"
    if simulate_acc_len > 0:
        return "not supported with SGLANG_SIMULATE_ACC_LEN"
    if defers_draft_kv:
        return "not supported with SGLANG_DSPARK_DEFER_CONTEXT_KV"
    if debug_observers:
        return "not supported with the DSpark debug observers"
    if megakernel_runtime:
        return "not supported with a megakernel DSpark runtime"
    return None


def parse_verify_widths(raw: Sequence[str], *, full_width: int) -> list[int]:
    widths = sorted({int(w) for w in raw if str(w).strip()})
    for w in widths:
        if not 2 <= w < full_width:
            raise ValueError(
                f"SGLANG_DSPARK_VERIFY_WIDTHS entries must be in [2, {full_width - 1}] "
                f"(the full width {full_width} is always captured), got {w}."
            )
    return widths


def narrow_capture_bs(capture_bs: Sequence[int], *, max_bs: int) -> list[int]:
    """The decode capture sizes an extra width captures: those up to ``max_bs``."""
    return sorted({bs for bs in capture_bs if bs <= max_bs})


def narrow_verify_window(window: VerifyWindow, width: int) -> VerifyWindow:
    """The first ``width`` positions of each request's verify window, and the plan
    columns they write."""
    cache_loc_2d = window.verify_cache_loc_2d[:, :width].contiguous()
    return msgspec.structs.replace(
        window,
        positions_2d=window.positions_2d[:, :width].contiguous(),
        verify_cache_loc=cache_loc_2d.view(-1),
        verify_cache_loc_2d=cache_loc_2d,
        iteration_cols=slice(0, width),
    )


def narrow_draft_block(block: DraftBlockResult, gamma: int) -> DraftBlockResult:
    """The first ``gamma`` drafts of a proposal; the accept reads only those."""
    logits = block.corrected_logits
    return msgspec.structs.replace(
        block,
        draft_tokens=block.draft_tokens[:, :gamma].contiguous(),
        corrected_logits=None if logits is None else logits[:, :gamma].contiguous(),
    )


@contextlib.contextmanager
def _epilogue_hook_swapped(model_runner, *, old, new):
    """Capture the width's graphs with ``new``'s epilogue hook in place of ``old``'s."""
    if old is None or new is None:
        yield
        return
    hooks = model_runner.capture_tail_hooks
    saved = list(hooks)
    hooks[:] = [new.capture_hook if h == old.capture_hook else h for h in hooks]
    try:
        yield
    finally:
        hooks[:] = saved


@contextlib.contextmanager
def _decode_capture_bs(capture_bs: list[int]):
    graph = get_exec().graph
    if not capture_bs:
        yield
        return
    config = with_phase(
        graph.cuda_graph_config, Phase.DECODE, bs=capture_bs, max_bs=capture_bs[-1]
    )
    with graph.override(cuda_graph_config=config):
        yield


def _new_attention_backend(model_runner):
    saved_workspace = model_runner.init_new_workspace
    try:
        return model_runner._get_attention_backend(init_new_workspace=True)
    finally:
        model_runner.init_new_workspace = saved_workspace
