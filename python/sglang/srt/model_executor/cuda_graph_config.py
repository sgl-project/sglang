# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Phase / backend identifiers, the canonical default for
cuda_graph_config, and the --cuda-graph-config JSON CLI parser.

Module-level imports are pure stdlib — no torch / sglang.srt deps — so
ServerArgs can import everything here without pulling in backend
classes. check_cuda_graph_backend lazy-imports the config accessor
inside the function body to preserve that invariant.
"""

import argparse
import dataclasses
import json
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional

from sglang.srt.runtime_context import get_exec


class Phase:
    """The two phases of model forward."""

    DECODE = "decode"
    PREFILL = "prefill"
    ALL = (DECODE, PREFILL)


class Backend:
    """CUDA graph capture backends a phase can use."""

    # Temporary internal name while unreachable legacy branches are removed.
    TC_PIECEWISE = "tc_piecewise"
    FULL = "full"
    BREAKABLE = "breakable"
    DISABLED = "disabled"
    ALL = (FULL, BREAKABLE, DISABLED)


ALLOWED_BACKENDS_PER_PHASE = {
    Phase.DECODE: (
        Backend.FULL,
        Backend.BREAKABLE,
        Backend.DISABLED,
    ),
    # full for prefill captures one whole-forward graph per num_tokens
    # bucket with a fixed request-slot count; replay pads num_tokens up to
    # the nearest captured bucket. Opt-in: the padding waste is the
    # operator's call.
    Phase.PREFILL: (
        Backend.FULL,
        Backend.BREAKABLE,
        Backend.DISABLED,
    ),
}

# Per-phase settings schema. Keys other than backend are runner-level
# (read by any backend in that phase).
# For prefill, bs carries aggregate-token capture buckets for every backend;
# full_prefill_max_req separately controls Full's fixed request-slot count.
# full_prefill_max_req and full_prefill_prefix_chunk_tokens are prefill-only and
# only meaningful when backend == full. max_context_size is shared by the
# breakable and full prefill body-capture backends.
ALLOWED_KEYS_PER_PHASE = {
    Phase.DECODE: ("backend", "max_bs", "bs"),
    Phase.PREFILL: (
        "backend",
        "max_bs",
        "bs",
        "max_context_size",
        "full_prefill_max_req",
        "full_prefill_prefix_chunk_tokens",
        "max_seq_len",
    ),
}


@dataclass
class PhaseConfig:
    """Per-phase CUDA graph settings."""

    backend: str = Backend.DISABLED
    max_bs: Optional[int] = None
    bs: Optional[List[int]] = None
    # Internal compatibility only; rejected by both configuration parsers.
    tc_compiler: str = "eager"
    # Effective for both full and breakable backends and currently only DSV4:
    # fixed maximum context length used by context-shaped prefill graph metadata.
    # Every token bucket shares this size; larger live contexts run eagerly.
    max_context_size: Optional[int] = None
    # Only meaningful for the prefill phase with backend == full: max number of
    # request slots baked into each captured graph. Real bs <= full_prefill_max_req
    # reuses the graph (unused slots become zero-length sentinels); larger
    # batches fall back to eager. Ignored by BCG. None
    # auto-derives chunked_prefill_size // 512.
    full_prefill_max_req: Optional[int] = None
    # Only meaningful for Full prefill CUDA graphs that capture a distinct
    # cached-prefix topology: aggregate cached-prefix tokens represented by one
    # fixed-capacity chunk across all request slots. FullCG captures 1/2/4/8/16
    # chunk variants and chooses the smallest one covering a batch. None uses
    # the scheduler's aggregate chunked_prefill_size token budget.
    full_prefill_prefix_chunk_tokens: Optional[int] = None
    # Prefill only: a batch whose longest sequence exceeds this replays eagerly, and
    # backends that capture context-wide work size it. None defers to token buckets.
    max_seq_len: Optional[int] = None


def default_prefill_backend() -> str:
    """Enable BCG by default on CUDA; other platforms remain opt-in."""
    from sglang.srt.utils import is_cuda

    return Backend.BREAKABLE if is_cuda() else Backend.DISABLED


def with_phase(config: "CudaGraphConfig", phase: str, **changes) -> "CudaGraphConfig":
    """A copy of ``config`` with ``changes`` applied to one phase.

    Resolution declares values, so a handler that decides a graph setting hands
    the stash a new config instead of editing the one an earlier handler
    declared.
    """
    if phase not in Phase.ALL:
        raise KeyError(phase)
    # Not a deep copy: `dataclasses.replace` copies field references, so a
    # list-valued `bs` is shared. Rebind `bs`, never mutate it in place.
    return CudaGraphConfig(
        **{
            name: replace(getattr(config, name), **(changes if name == phase else {}))
            for name in Phase.ALL
        }
    )


@dataclass
class CudaGraphConfig:
    """Top-level CUDA graph config: one PhaseConfig per phase."""

    decode: PhaseConfig = field(
        default_factory=lambda: PhaseConfig(backend=Backend.FULL)
    )
    prefill: PhaseConfig = field(
        default_factory=lambda: PhaseConfig(backend=default_prefill_backend())
    )

    def __getitem__(self, phase: str) -> PhaseConfig:
        """Phase-string lookup; kept for migration ergonomics."""
        if phase not in Phase.ALL:
            raise KeyError(phase)
        return getattr(self, phase)

    def to_dict(self) -> Dict[str, Dict[str, Any]]:
        # Diff-only, not asdict: the parser locks every (phase, key) it sees,
        # so emitting defaults would lock fields the caller never set.
        baseline = default_cuda_graph_config()
        return {
            Phase.DECODE: _diff_phase(self.decode, baseline.decode),
            Phase.PREFILL: _diff_phase(self.prefill, baseline.prefill),
        }

    @classmethod
    def from_dict(cls, raw: Optional[Dict[str, Dict[str, Any]]]) -> "CudaGraphConfig":
        """Build from a (partial) dict of overrides, defaults fill the rest.
        Unknown phases / keys are silently dropped — the JSON-input
        validator (parse_cuda_graph_config_arg) rejects them upstream."""
        cfg = cls()
        if not raw:
            return cfg
        for phase, phase_settings in raw.items():
            if phase not in Phase.ALL or not isinstance(phase_settings, dict):
                continue
            phase_cfg = getattr(cfg, phase)
            if phase_settings.get("backend") == "tc_piecewise":
                raise ValueError(
                    "tc_piecewise was removed; select breakable, full, or disabled"
                )
            if "tc_compiler" in phase_settings:
                raise ValueError("tc_compiler was removed with tc_piecewise")
            allowed = ALLOWED_KEYS_PER_PHASE[phase]
            for key, value in phase_settings.items():
                if key in allowed:
                    setattr(phase_cfg, key, value)
        return cfg


def default_cuda_graph_config() -> CudaGraphConfig:
    """Fresh CudaGraphConfig populated with canonical defaults."""
    return CudaGraphConfig()


def _diff_phase(actual: PhaseConfig, baseline: PhaseConfig) -> Dict[str, Any]:
    """Return only fields whose value differs from the per-phase default."""
    return {
        f.name: getattr(actual, f.name)
        for f in dataclasses.fields(actual)
        if getattr(actual, f.name) != getattr(baseline, f.name)
    }


def check_cuda_graph_backend(phase: str, backend: str) -> bool:
    """True if cuda_graph_config[phase].backend == backend on the
    published config. Returns False if the config has not been published
    yet (e.g. unit tests, early startup)."""

    try:
        cfg = get_exec().graph.cuda_graph_config
    except ValueError:
        return False
    if cfg is None or phase not in Phase.ALL:
        return False
    return getattr(cfg, phase).backend == backend


def cuda_graph_fully_disabled() -> bool:
    """True iff cuda_graph_config has Backend.DISABLED on every phase.

    Use at sites that ask the legacy server_args.disable_cuda_graph
    question ("no CG anywhere globally") — e.g., preallocating buffers
    that any captured graph would otherwise reuse, or one-shot init
    that's a no-op when CG is completely off.
    """
    return check_cuda_graph_backend(
        Phase.DECODE, Backend.DISABLED
    ) and check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED)


def max_prefill_capture_requests(
    prefill_cfg: PhaseConfig,
    request_pool_size: Optional[int],
    *,
    chunked_prefill_size: Optional[int] = None,
) -> Optional[int]:
    """Request-row limit used when filtering prefill CUDA graph capture buckets."""
    if prefill_cfg.backend == Backend.FULL:
        full_max_req = prefill_cfg.full_prefill_max_req
        if full_max_req is None and chunked_prefill_size is not None:
            full_max_req = max(chunked_prefill_size // 512, 1)
        if full_max_req is None:
            return request_pool_size
        if request_pool_size is None:
            return full_max_req
        return min(full_max_req, request_pool_size)
    return request_pool_size


def filter_prefill_capture_bs(
    prefill_cfg: Optional[PhaseConfig],
    *,
    request_pool_size: Optional[int] = None,
    context_length: Optional[int] = None,
    chunked_prefill_size: Optional[int] = None,
) -> List[int]:
    """Return sorted prefill graph buckets surviving the pool x context limit."""
    if prefill_cfg is None or prefill_cfg.backend == Backend.DISABLED:
        return []
    if prefill_cfg.bs is None:
        return []
    max_requests = max_prefill_capture_requests(
        prefill_cfg,
        request_pool_size,
        chunked_prefill_size=chunked_prefill_size,
    )
    if max_requests is not None and context_length is not None and context_length > 0:
        max_capture_tokens = max(1, max_requests) * context_length
        return sorted(n for n in prefill_cfg.bs if n <= max_capture_tokens)
    return sorted(prefill_cfg.bs)


def max_capturable_prefill_graph_tokens(
    prefill_cfg: Optional[PhaseConfig],
    *,
    request_pool_size: Optional[int] = None,
    context_length: Optional[int] = None,
    chunked_prefill_size: Optional[int] = None,
) -> int:
    """Largest prefill graph token bucket surviving capture's pool x context filter."""
    if prefill_cfg is None or prefill_cfg.backend == Backend.DISABLED:
        return 0
    if prefill_cfg.bs is not None:
        return max(
            filter_prefill_capture_bs(
                prefill_cfg,
                request_pool_size=request_pool_size,
                context_length=context_length,
                chunked_prefill_size=chunked_prefill_size,
            ),
            default=0,
        )
    max_bs = prefill_cfg.max_bs or 0
    max_requests = max_prefill_capture_requests(
        prefill_cfg,
        request_pool_size,
        chunked_prefill_size=chunked_prefill_size,
    )
    if max_requests is not None and context_length is not None and context_length > 0:
        return min(max_bs, max(1, max_requests) * context_length)
    return max_bs


def parse_cuda_graph_backend_arg(raw: str) -> str:
    """Reject the retired backend before argparse checks supported choices."""
    if raw == "tc_piecewise":
        raise argparse.ArgumentTypeError(
            "tc_piecewise was removed; select breakable, full, or disabled"
        )
    return raw


def parse_cuda_graph_config_arg(raw: str) -> Dict[str, Dict[str, Any]]:
    """argparse type for --cuda-graph-config: parse JSON dict of
    phase → settings dict. Each phase's settings dict is itself validated
    against ALLOWED_KEYS_PER_PHASE. Returns a plain dict — the
    precedence pipeline in ServerArgs converts to CudaGraphConfig
    after merging."""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"--cuda-graph-config must be JSON: {e}")
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError(
            f"--cuda-graph-config must be a JSON object, got {type(parsed).__name__}"
        )

    result: Dict[str, Dict[str, Any]] = {}
    for phase, phase_settings in parsed.items():
        phase = str(phase)
        if phase not in Phase.ALL:
            raise argparse.ArgumentTypeError(
                f"--cuda-graph-config: unknown phase '{phase}', expected one of {Phase.ALL}"
            )
        if not isinstance(phase_settings, dict):
            raise argparse.ArgumentTypeError(
                f"--cuda-graph-config['{phase}'] must be a JSON object, got "
                f"{type(phase_settings).__name__}"
            )
        if "backend" in phase_settings:
            parse_cuda_graph_backend_arg(phase_settings["backend"])
        allowed = ALLOWED_KEYS_PER_PHASE[phase]
        result[phase] = {}
        for key, value in phase_settings.items():
            if key not in allowed:
                raise argparse.ArgumentTypeError(
                    f"--cuda-graph-config['{phase}']: unknown key '{key}', expected one of {allowed}"
                )
            result[phase][key] = value
    return result
