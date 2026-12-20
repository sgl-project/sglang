# SPDX-License-Identifier: Apache-2.0
"""Lazy plugin registration and model-specific monokernel contracts."""

from __future__ import annotations

import enum
import importlib
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Protocol, Sequence

import msgspec

if TYPE_CHECKING:
    import torch

# bumped on any breaking change to the contracts in this module
MONOKERNEL_API_VERSION = 1

# the backend sgl-amd-mono registers its specs under
BACKEND = "amd"
FLAG = "--enable-amd-monokernel"


def backend_of(implementation: bool | str) -> str:
    """The backend whose specs ``--enable-amd-monokernel [IMPLEMENTATION]`` runs.

    A plugin registers each model's default implementation under ``BACKEND`` and
    every other one it provides under ``"<BACKEND>-<implementation>"``:
    ``--enable-amd-monokernel gluon`` runs the ``amd-gluon`` spec.
    """
    return BACKEND if implementation is True else f"{BACKEND}-{implementation}"


class Feature(enum.Enum):
    """SGLang features refused unless a spec lists them."""

    PIPELINE_PARALLEL = "pipeline parallelism"
    MULTI_NODE_TP = "multi-node tensor parallelism"
    DP_ATTENTION = "DP attention"
    EXPERT_PARALLEL = "expert parallelism"
    EPLB = "EPLB"
    CONTEXT_PARALLEL = "context parallelism"
    SPECULATIVE_DECODING = "speculative decoding"
    RAGGED_VERIFY = "uneven tokens per request in verify (SGLANG_RAGGED_VERIFY_MODE)"
    TWO_BATCH_OVERLAP = "two-batch / single-batch overlap"
    LORA = "LoRA"
    PD_DISAGGREGATION = "PD disaggregation"
    RETURN_ROUTED_EXPERTS = "--enable-return-routed-experts"
    RETURN_INDEXER_TOPK = "--enable-return-indexer-topk"
    EAGLE3_HIDDEN_STATES = "EAGLE3 hidden states at covered layers"
    KV_OFFLOAD = "KV offload"
    MEMORY_RELEASE = "memory release"
    CPU_OFFLOAD = "CPU offload"
    TORCH_COMPILE = "torch-compiled decode"
    PARTITIONED_GPU = "partitioned GPUs"


class StepMetadata(enum.Enum):
    """Per-step attention metadata a backend can skip building."""

    LOW_RATIO_DECODE_SCHEDULE = "the aiter decode schedule of each low-ratio indexer"


class DeviceLimits(msgspec.Struct, frozen=True):
    """What a spec's kernels support on one ISA, e.g. gfx950."""

    widths: tuple[int, ...]  # step rows, ascending
    tp_sizes: tuple[int, ...]
    resident_blocks: int  # the launch grid: one workgroup a CU


class Requirements(msgspec.Struct, frozen=True):
    """Configuration a spec needs, checked alike for every spec at startup; an empty
    field accepts any value."""

    dtypes: frozenset[str] = frozenset()
    # checked against the decode-phase backend, which runs the served steps
    attention_backends: frozenset[str] = frozenset()
    # a server argument -> its accepted values, as resolved for this server
    server_args: Mapping[str, frozenset] = {}
    # an HF config field -> the value the kernels are built for
    hf_config: Mapping[str, Any] = {}
    # an SGLang environment variable in envs -> its required value
    env: Mapping[str, Any] = {}


class NumericsKind(enum.Enum):
    BITWISE = "bitwise"
    TOLERANCE = "tolerance"


class Numerics(msgspec.Struct, frozen=True):
    """Numerical bounds against the standard path on the same GPU.

    Bounds use <launch>.<output>.<metric>; metrics are max_abs, rel, or cosine.
    A max_abs bound of zero requires bitwise equality.
    """

    kind: NumericsKind
    bounds: Mapping[str, float] = {}

    def __post_init__(self):
        metrics = ("max_abs", "rel", "cosine")
        bad = [
            n
            for n in self.bounds
            if n.count(".") < 2 or n.rsplit(".", 1)[1] not in metrics
        ]
        if bad or (self.kind is NumericsKind.TOLERANCE and not self.bounds):
            raise ValueError(
                f"bounds must be <launch>.<output>.<metric>: {bad or 'none'}"
            )

    def bound(self, name: str) -> float:
        return self.bounds[name]


class ShapeKey(msgspec.Struct, frozen=True):
    """The graph key a step is routed by; every rank holds it alike."""

    forward_mode: str  # "decode" or "target_verify"
    batch_size: int  # requests, padded to the graph's batch size
    tokens_per_request: int

    @property
    def rows(self) -> int:
        return self.batch_size * self.tokens_per_request


class BuildContext(msgspec.Struct, frozen=True):
    isa: str
    widths: tuple[int, ...]  # the rows the capture plan routes
    deadline_s: float  # every wait's deadline, below --watchdog-timeout
    copies: dict  # (kind, ...) -> tensor: the load hook's copies; build adds its own


class Plan(msgspec.Struct, frozen=True):
    """A routed forward's graph key and state shared by its layers within that step."""

    key: ShapeKey
    state: dict = {}


class BuiltMonokernels(Protocol):
    """The object a spec's build returns; it runs every built width's steps."""

    def forward(self, plan: Plan, *args: Any, **kwargs: Any) -> Any:
        """Run a routed step in place of the model's forward.

        It takes that forward's arguments and returns what it returns, writes the KV
        cache and auxiliary hidden states the standard path writes for every row,
        padded rows included, and is capturable in a CUDA graph: no host sync, and
        shapes fixed by plan.key.
        """


class MonoSpec(msgspec.Struct, frozen=True):
    """A model-specific plugin contract; build returns its BuiltMonokernels."""

    name: str
    devices: Mapping[str, DeviceLimits]  # per ISA
    features: frozenset[Feature]  # the refused-by-default features it accepts
    requires: Requirements
    numerics: Numerics
    # (model, hf_config, copies): after load, with the load hook's copies
    model_disable_reasons: Callable[[torch.nn.Module, Any, dict], list[str]]
    build: Callable[[torch.nn.Module, Any, BuildContext], BuiltMonokernels]
    api_version: int  # the MONOKERNEL_API_VERSION this spec is written against
    # (cfg, hf_config), before load: the checks requires cannot state
    config_disable_reasons: Optional[Callable[[Any, Any], list[str]]] = None
    # (copies, model, name, tensor): retain weights before model-specific conversion
    load_tensor: Optional[
        Callable[[dict, torch.nn.Module, str, torch.Tensor], None]
    ] = None
    # (model) -> tokens per request when different from the target, e.g. draft blocks
    tokens_per_request: Optional[Callable[[torch.nn.Module], int]] = None
    # per-step metadata the forward never reads; backends skip it on routed steps
    unread_metadata: frozenset[StepMetadata] = frozenset()

    def widths(self, isa: str) -> tuple[int, ...]:
        return self.devices[isa].widths


# backend name -> (HF architecture, model type or None) -> the "module:attribute"
# path of its spec
_REGISTRY: dict[str, dict[tuple[str, Optional[str]], str]] = {}


def register(
    *, backend: str, architecture: str, path: str, model_type: Optional[str] = None
) -> None:
    """Register a module:attribute spec path from a general plugin entry point. A
    spec registered with a ``model_type`` serves only configs of that model type, and
    is looked up before one registered for the architecture alone: models that share
    an architecture (DeepSeek-V4 and V4.1) can each have their own."""
    specs = _REGISTRY.setdefault(backend, {})
    key = (architecture, model_type)
    if specs.get(key, path) != path:
        of = architecture if model_type is None else f"{architecture} ({model_type})"
        raise ValueError(
            f"monokernel backend {backend!r} already has a spec for {of}: {specs[key]}"
        )
    specs[key] = path


def _spec_path(
    specs: dict[tuple[str, Optional[str]], str],
    architecture: str,
    model_type: Optional[str],
) -> Optional[str]:
    return specs.get((architecture, model_type)) or specs.get((architecture, None))


def spec_registered(
    *,
    backend: str,
    architectures: Optional[Sequence[str]],
    model_type: Optional[str] = None,
) -> bool:
    """Whether the backend registers a spec for any architecture, usable or not."""
    specs = _REGISTRY.get(backend, {})
    return any(
        _spec_path(specs, arch, model_type) is not None for arch in architectures or ()
    )


def amd_selections(
    *, architectures: Optional[Sequence[str]], model_type: Optional[str] = None
) -> list[str]:
    """The ``--enable-amd-monokernel`` spellings with a spec registered for these
    architectures, the default implementation's first."""
    prefix = f"{BACKEND}-"
    return [
        FLAG if backend == BACKEND else f"{FLAG} {backend[len(prefix) :]}"
        for backend in sorted(_REGISTRY, key=lambda b: (b != BACKEND, b))
        if (backend == BACKEND or backend.startswith(prefix))
        and spec_registered(
            backend=backend, architectures=architectures, model_type=model_type
        )
    ]


def find_spec(
    *,
    backend: str,
    architectures: Optional[Sequence[str]],
    isa: Optional[str],
    model_type: Optional[str] = None,
) -> tuple[Optional[MonoSpec], str]:
    """The compatible spec and an empty reason, or None and a rejection reason."""
    if backend not in _REGISTRY:
        return None, (
            f"no monokernel backend {backend!r} is registered (registered: "
            f"{sorted(_REGISTRY)}); install the plugin that provides it"
        )
    why = []
    for arch in architectures or ():
        path = _spec_path(_REGISTRY[backend], arch, model_type)
        if path is None:
            continue
        module, _, attr = path.partition(":")
        # a broken plugin is a refusal every rank reports, not a crash on one
        try:
            spec = getattr(importlib.import_module(module), attr)
        except Exception as e:
            why.append(f"{path} does not import: {type(e).__name__}: {e}")
            continue
        if not isinstance(spec, MonoSpec):
            why.append(f"{path} is not a MonoSpec")
        elif spec.api_version != MONOKERNEL_API_VERSION:
            why.append(
                f"{path} uses monokernel API version {spec.api_version}; this "
                f"SGLang requires version {MONOKERNEL_API_VERSION}"
            )
        elif isa in spec.devices:
            return spec, ""
    archs = list(architectures or ())
    return None, "; ".join(why) or (
        f"monokernel backend {backend!r} has no spec for {archs} on {isa}"
    )
