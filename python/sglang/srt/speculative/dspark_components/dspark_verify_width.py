"""Per-step uniform verify width for the static DSpark verify.

Every request of a step verifies the same number of tokens ``w``: the anchor plus the
first ``w - 1`` drafts of the unchanged proposal. Each extra width owns a target
attention backend, decode graphs and a verify epilogue built for ``w`` tokens per
request; the worker swaps the backend and graphs onto the target model runner around
the verify forward only. The policy picks the width with the most predicted
committed tokens per second: the expected accept length from the measured
per-position acceptance, times the SPS tables' steps per second at the step's batch
size. SGLANG_DSPARK_FORCE_VERIFY_WIDTH replaces the policy's choice.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import time
from typing import TYPE_CHECKING, Callable, Optional, Sequence, Union

import msgspec
import torch

from sglang.srt.model_executor.cuda_graph_config import Phase, with_phase
from sglang.srt.runtime_context import get_exec, get_spec
from sglang.srt.speculative.dspark_components.dspark_sps import (
    SpsCostTable,
    VerifyWidthSpsTables,
)
from sglang.srt.utils.device import get_available_gpu_memory
from sglang.srt.utils.log_utils import log_info_on_rank0

if TYPE_CHECKING:
    from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
    from sglang.srt.speculative.dspark_components.dspark_planner import VerifyWindow

logger = logging.getLogger(__name__)

POLICY_LOG_INTERVAL_S = 10.0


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


class CorrectDraftHistogram:
    """Device counts of ``correct_len`` per width, read on the host one update
    interval late, so the read never waits on the GPU and every TP rank updates its
    policy from the same steps."""

    def __init__(self, *, widths: Sequence[int], full_width: int, device) -> None:
        self._row = {w: i for i, w in enumerate(widths)}
        self.counts = torch.zeros(
            (len(widths), full_width), dtype=torch.int64, device=device
        )
        self._on_device = self.counts.device.type != "cpu"
        self._host = torch.zeros(
            self.counts.shape, dtype=torch.int64, pin_memory=self._on_device
        )
        self._event: Optional[torch.cuda.Event] = None
        self._has_snapshot = False
        self._last = torch.zeros(self.counts.shape, dtype=torch.int64)

    def record(self, *, width: int, correct_len: torch.Tensor) -> None:
        index = correct_len.to(torch.int64).clamp(0, self.counts.shape[1] - 1)
        self.counts[self._row[width]].index_add_(0, index, torch.ones_like(index))

    def snapshot(self) -> None:
        self._host.copy_(self.counts, non_blocking=self._on_device)
        if self._on_device:
            self._event = torch.cuda.Event()
            self._event.record()
        self._has_snapshot = True

    def take_delta(self) -> Optional[torch.Tensor]:
        """Counts between the previous snapshot taken and the last one."""
        if not self._has_snapshot:
            return None
        if self._event is not None:
            self._event.synchronize()
        current = self._host.clone()
        delta = current - self._last
        self._last = current
        return delta


class VerifyWidthPolicy:
    """Choose the verify width per step from the batch size, the SPS tables and the
    running per-position acceptance. Deterministic given the same inputs, so every
    TP rank picks the same width."""

    def __init__(
        self,
        *,
        widths: Sequence[int],
        full_width: int,
        sps_table: Union[SpsCostTable, VerifyWidthSpsTables, None],
        forced_width: Optional[int] = None,
        margin: float = 0.02,
        decay: float = 0.9,
        explore_every: int = 64,
    ) -> None:
        self.widths = sorted(set(widths) | {full_width})
        self.full_width = full_width
        if forced_width is not None and forced_width not in self.widths:
            raise ValueError(
                f"SGLANG_DSPARK_FORCE_VERIFY_WIDTH={forced_width} is not a captured "
                f"width {self.widths}."
            )
        if sps_table is None and forced_width is None:
            raise ValueError(
                "SGLANG_DSPARK_VERIFY_WIDTHS needs --speculative-dspark-sps-table-path "
                "(per-width or diagonal SPS tables) or SGLANG_DSPARK_FORCE_VERIFY_WIDTH."
            )
        if isinstance(sps_table, VerifyWidthSpsTables):
            missing = [w for w in self.widths if w not in sps_table.per_width]
            if missing:
                raise ValueError(
                    f"The per-width SPS tables have no table for widths {missing}."
                )
        self.sps_table = sps_table
        self.forced_width = forced_width
        self.margin = margin
        self.decay = decay
        self.explore_every = explore_every
        num_drafts = full_width - 1
        # Decayed counts of steps that reached draft j, and of those where it was correct.
        self._reached = [0.0] * num_drafts
        self._correct = [0.0] * num_drafts
        # The width last chosen at each batch size; the margin holds it.
        self._current: dict[int, int] = {}
        self._decisions = 0

    def hazards(self) -> Optional[list[float]]:
        """Conditional acceptance of draft j given drafts 0..j-1 were accepted;
        None until every draft position has been observed."""
        if min(self._reached) <= 0:
            return None
        return [a / r for a, r in zip(self._correct, self._reached)]

    def expected_accept_len(self, width: int, hazards: list[float]) -> float:
        survival, total = 1.0, 1.0
        for j in range(width - 1):
            survival *= hazards[j]
            total += survival
        return total

    def steps_per_sec(self, bs: int, width: int) -> float:
        if isinstance(self.sps_table, VerifyWidthSpsTables):
            return self.sps_table.steps_per_sec(width=width, bs=bs)
        return self.sps_table.interp(bs * width)

    def predicted_tokens_per_sec(self, bs: int, width: int, hazards) -> float:
        return (
            bs
            * self.expected_accept_len(width, hazards)
            * self.steps_per_sec(bs, width)
        )

    def choose(self, bs: int) -> int:
        if self.forced_width is not None:
            return self.forced_width
        self._decisions += 1
        hazards = self.hazards()
        # Full width until every position is measured, and periodically after, so
        # the positions a narrow width never verifies keep being re-estimated.
        if hazards is None or self._decisions % self.explore_every == 0:
            return self.full_width
        pred = {w: self.predicted_tokens_per_sec(bs, w, hazards) for w in self.widths}
        best = max(pred, key=pred.get)
        current = self._current.get(bs, self.full_width)
        if best != current and pred[best] > pred[current] * (1.0 + self.margin):
            current = self._current[bs] = best
        return current

    def update(self, delta: torch.Tensor) -> None:
        """``delta[i, k]``: requests verified at width ``widths[i]`` with k correct
        drafts, since the previous update."""
        num_drafts = self.full_width - 1
        reached = [0.0] * num_drafts
        correct = [0.0] * num_drafts
        for row, width in enumerate(self.widths):
            counts = delta[row].tolist()
            for j in range(width - 1):
                reached[j] += sum(counts[j:])
                correct[j] += sum(counts[j + 1 :])
        for j in range(num_drafts):
            if reached[j] > 0:
                self._reached[j] = self._reached[j] * self.decay + reached[j]
                self._correct[j] = self._correct[j] * self.decay + correct[j]

    def state_digest(self) -> int:
        """A 63-bit digest of everything a choice reads; equal on ranks that agree."""
        state = repr(
            (
                self._reached,
                self._correct,
                sorted(self._current.items()),
                self._decisions,
            )
        )
        digest = hashlib.blake2b(state.encode(), digest_size=8).digest()
        return int.from_bytes(digest, "little") & (2**63 - 1)


class VerifyWidthController:
    """The extra-width runtimes, the width policy and its acceptance feed. A choice
    depends only on the step's batch size and flags and on lagged acceptance counts,
    which every TP rank shares; a digest of the policy state is gathered at each
    update, since ranks at different widths would hang in different graphs."""

    def __init__(
        self,
        *,
        widths: Sequence[int],
        full_width: int,
        forced_width: Optional[int],
        max_bs: int,
        sps_table: Union[SpsCostTable, VerifyWidthSpsTables, None] = None,
        device="cpu",
        gather_digests: Optional[Callable[[int], list[int]]] = None,
        update_interval: int = 32,
        table_source: Optional[str] = None,
    ) -> None:
        self.widths = sorted(set(widths))
        self.full_width = full_width
        if forced_width is not None and forced_width not in (*self.widths, full_width):
            raise ValueError(
                f"SGLANG_DSPARK_FORCE_VERIFY_WIDTH={forced_width} is not one of the "
                f"verify widths {[*self.widths, full_width]}."
            )
        self.policy = VerifyWidthPolicy(
            widths=self.widths,
            full_width=full_width,
            sps_table=sps_table,
            forced_width=forced_width,
        )
        self.histogram = CorrectDraftHistogram(
            widths=self.policy.widths, full_width=full_width, device=device
        )
        self.forced_width = forced_width
        self.max_bs = max_bs
        self.table_source = table_source
        self.update_interval = update_interval
        self.runtimes: dict[int, VerifyWidthRuntime] = {}
        self.num_narrow_steps = 0
        self.num_steps = {w: 0 for w in self.policy.widths}
        self.num_ineligible_steps = 0
        self._gather_digests = gather_digests
        self._observe_step = False
        self._num_observed = 0
        self._last_log = time.monotonic()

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
                capture_bs=(
                    ()
                    if graph_runner is None
                    else tuple(sorted(graph_runner.capture_bs))
                ),
            )
            self.runtimes[width] = runtime
            after = get_available_gpu_memory(model_runner.device, model_runner.gpu_id)
            log_info_on_rank0(
                logger,
                f"DSpark verify width {width}: attention backend, "
                f"{len(runtime.capture_bs)} decode graphs (bs {list(runtime.capture_bs)})"
                f"{', epilogue' if epilogue is not None else ''} built in "
                f"{time.perf_counter() - tic:.1f} s, {before - after:.2f} GB; "
                f"{self._choice_text()} up to bs {self.max_bs}.",
            )

    def _choice_text(self) -> str:
        if self.forced_width is not None:
            return f"steps verify at the forced width {self.forced_width}"
        kind = (
            "per-width"
            if isinstance(self.policy.sps_table, VerifyWidthSpsTables)
            else "diagonal"
        )
        return (
            f"the width policy chooses among {self.policy.widths} with the {kind} "
            f"SPS tables {self.table_source}"
        )

    def select(
        self, *, bs: int, eligible: bool
    ) -> tuple[int, Optional[VerifyWidthRuntime]]:
        """The step's verify width and its runtime (None: the full-width one)."""
        self._observe_step = eligible
        if not eligible:
            self.num_ineligible_steps += 1
            return self.full_width, None
        if bs > self.max_bs or not any(
            not r.capture_bs or bs <= r.capture_bs[-1] for r in self.runtimes.values()
        ):
            return self.full_width, None
        runtime = self.runtimes.get(self.policy.choose(bs))
        if runtime is None or (runtime.capture_bs and bs > runtime.capture_bs[-1]):
            return self.full_width, None
        self.num_narrow_steps += 1
        if self.num_narrow_steps == 1:
            log_info_on_rank0(
                logger, f"DSpark verify at width {runtime.width} (first step, bs {bs})."
            )
        return runtime.width, runtime

    def observe(self, *, width: int, correct_len: torch.Tensor) -> None:
        """Count the step ``select`` last chose and feed its acceptance to the
        policy; ineligible steps (sampled, grammar, logprob) feed nothing."""
        if self._observe_step:
            self._observe_step = False
            self.num_steps[width] += 1
            self.histogram.record(width=width, correct_len=correct_len)
            self._num_observed += 1
            if self._num_observed % self.update_interval == 0:
                delta = self.histogram.take_delta()
                if delta is not None:
                    self.policy.update(delta)
                    self._check_ranks()
                self.histogram.snapshot()
        now = time.monotonic()
        if now - self._last_log >= POLICY_LOG_INTERVAL_S:
            self._last_log = now
            log_info_on_rank0(logger, self.policy_log_line())

    def _check_ranks(self) -> None:
        if self._gather_digests is None:
            return
        digests = self._gather_digests(self.policy.state_digest())
        if len(set(digests)) > 1:
            raise RuntimeError(
                "DSpark verify width: the TP ranks' width policies disagree (state "
                f"digests {digests}); ranks at different widths would replay "
                "different graphs and hang in their collectives."
            )

    def policy_log_line(self) -> str:
        steps = " ".join(f"width{w}={n}" for w, n in self.num_steps.items())
        hazards = self.policy.hazards()
        if hazards is None:
            acceptance = "hazards not measured yet"
        else:
            expected = " ".join(
                f"width{w}={self.policy.expected_accept_len(w, hazards):.3f}"
                for w in self.policy.widths
            )
            acceptance = (
                f"hazards {' '.join(f'{h:.3f}' for h in hazards)}; "
                f"expected accept {expected}"
            )
        return (
            f"DSpark verify width policy: steps total {steps} "
            f"ineligible={self.num_ineligible_steps}; {acceptance}; "
            f"forced={self.forced_width}"
        )


def gather_tp_digests(tp_group, digest: int) -> list[int]:
    """Every TP rank's policy digest, through the group's CPU communicator."""
    mine = torch.tensor([digest], dtype=torch.int64)
    out = [torch.empty_like(mine) for _ in range(tp_group.world_size)]
    torch.distributed.all_gather(out, mine, group=tp_group.cpu_group)
    return [int(t) for t in out]


def verify_width_unsupported_reason(
    *,
    mode_value: str,
    attn_dp_enabled: bool,
    pp_size: int,
    target_is_mambaish: bool,
    simulate_acc_len: float,
    debug_observers: bool,
    megakernel_runtime: bool,
    draft_kv_ring: bool,
    forced_width: Optional[int] = None,
) -> Optional[str]:
    """Why per-step verify widths cannot run here, or None. The debug observers read
    full-width verify tensors, so they pin the full width. Simulated acceptance 1.0
    (no draft accepted, which fits every width) runs only at a forced width: the SPS
    profile of that width."""
    if mode_value != "static":
        return f"needs SGLANG_RAGGED_VERIFY_MODE=static, got {mode_value!r}"
    if attn_dp_enabled:
        return "not supported with attention DP"
    if pp_size != 1:
        return "not supported with pipeline parallelism"
    if target_is_mambaish:
        return "not supported for mamba / linear-attention targets"
    if simulate_acc_len > 0 and not (
        simulate_acc_len == 1.0 and forced_width is not None
    ):
        return (
            "not supported with SGLANG_SIMULATE_ACC_LEN, except 1.0 with "
            "SGLANG_DSPARK_FORCE_VERIFY_WIDTH"
        )
    if debug_observers:
        return "not supported with the DSpark debug observers"
    if megakernel_runtime:
        return "not supported with a megakernel DSpark runtime"
    if draft_kv_ring:
        # The ring's draft rows cover the full width; a narrowed window would keep them.
        return (
            "not supported with the DSpark draft KV ring "
            "(SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=0 turns it off)"
        )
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
