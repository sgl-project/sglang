# SPDX-License-Identifier: Apache-2.0
"""SGLang's binding to the monokernel plugins: the AMD ones behind
--enable-amd-monokernel, the Intel XPU ones behind --enable-xpu-monokernel and
the MSA one, which --enable-megakernel routes here. Startup validation and
graph-size alignment, then weight observation and the full-forward dispatch
installed on the model."""

from __future__ import annotations

import functools
import logging
import time
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional, Sequence

import torch
import torch.distributed as dist

from sglang.kernels.plugin_kernels.amd.spec import (
    BACKEND,
    FLAG,
    BuildContext,
    BuiltMonokernels,
    Feature,
    MonoSpec,
    NumericsKind,
    Plan,
    ShapeKey,
    StepMetadata,
    find_spec,
    spec_registered,
)
from sglang.kernels.plugin_kernels.xpu.spec import BACKEND as XPU_BACKEND
from sglang.kernels.plugin_kernels.xpu.spec import FLAG as XPU_FLAG
from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    model_config_of,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.settings import FLAG as NVIDIA_FLAG
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    attention_backends,
    get_context,
    get_device,
    get_exec,
    get_parallel,
    get_spec,
)

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

# The MSA plugin serves NVIDIA Blackwell through the monokernel contract, so
# --enable-megakernel routes the architectures it registers here.
MSA_BACKEND = "msa"


def msa_serves(architectures: Optional[Sequence[str]]) -> bool:
    """Whether the MSA plugin, not sgl-nvidia-mega, serves these architectures."""
    return spec_registered(backend=MSA_BACKEND, architectures=architectures)


def selected_monokernel(cfg: Any) -> Optional[tuple[str, str]]:
    """The (backend, flag) a monokernel may serve under this configuration."""
    if cfg.enable_amd_monokernel:
        return BACKEND, FLAG
    if getattr(cfg, "enable_xpu_monokernel", False):
        return XPU_BACKEND, XPU_FLAG
    if cfg.enable_megakernel and current_platform.is_cuda():
        return MSA_BACKEND, NVIDIA_FLAG
    return None


# Leave time for peers to abort before the process watchdog fires.
MAX_DEADLINE_S, MIN_DEADLINE_S = 60.0, 5.0


def deadline_s(watchdog_timeout: Optional[float]) -> float:
    """Return half the watchdog timeout, capped at MAX_DEADLINE_S."""
    if not watchdog_timeout or watchdog_timeout <= 0:
        return MAX_DEADLINE_S
    return min(MAX_DEADLINE_S, 0.5 * float(watchdog_timeout))


def _device_module(backend: Optional[str]):
    """torch.xpu for the XPU monokernels, else torch.cuda (CUDA and ROCm)."""
    return torch.xpu if backend == XPU_BACKEND else torch.cuda


def _compute_units(props: Any, backend: Optional[str]) -> int:
    """SMs / CUs of a CUDA or ROCm GPU; Xe cores for the XPU monokernels."""
    if backend == XPU_BACKEND:
        return props.gpu_subslice_count
    return props.multi_processor_count


def device_isa(backend: Optional[str] = None) -> Optional[str]:
    """Return the GPU ISA without feature suffixes, or None without a GPU.

    Only the XPU backend looks at an Intel GPU; every other backend reads torch.cuda,
    as before."""
    if backend == XPU_BACKEND:
        if torch.cuda.is_available() or not (
            hasattr(torch, "xpu") and torch.xpu.is_available()
        ):
            return None
        # SYCL architecture: IP version major in bits 30.., e.g. 20 (Xe2)
        arch = torch.xpu.get_device_properties(torch.xpu.current_device()).architecture
        return f"xe{(arch >> 30) // 10}"
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if torch.version.hip:
        return props.gcnArchName.split(":")[0]
    return f"sm_{props.major}{props.minor}"


def _ragged_verify(cfg: Any) -> bool:
    mode = envs.SGLANG_RAGGED_VERIFY_MODE.get().lower()
    return cfg.speculative_algorithm is not None and mode != "static"


# PARTITIONED_GPU needs the device, so install checks it
_PROBES = {
    Feature.PIPELINE_PARALLEL: lambda c: c.pp_size > 1,
    Feature.MULTI_NODE_TP: lambda c: c.nnodes > 1,
    Feature.DP_ATTENTION: lambda c: (c.attn_dp_size or 1) > 1,
    Feature.EXPERT_PARALLEL: lambda c: (c.ep_size or 1) > 1,
    Feature.EPLB: lambda c: bool(c.enable_eplb),
    Feature.CONTEXT_PARALLEL: lambda c: (
        (c.attn_cp_size or 1) > 1 or (c.dcp_size or 1) > 1 or bool(c.enable_prefill_cp)
    ),
    Feature.SPECULATIVE_DECODING: lambda c: c.speculative_algorithm is not None,
    Feature.RAGGED_VERIFY: _ragged_verify,
    Feature.TWO_BATCH_OVERLAP: lambda c: bool(
        c.enable_two_batch_overlap or c.enable_single_batch_overlap
    ),
    Feature.LORA: lambda c: bool(c.enable_lora or c.lora_paths),
    Feature.PD_DISAGGREGATION: lambda c: (c.disaggregation_mode or "null") != "null",
    Feature.RETURN_ROUTED_EXPERTS: lambda c: bool(c.enable_return_routed_experts),
    Feature.RETURN_INDEXER_TOPK: lambda c: bool(c.enable_return_indexer_topk),
    Feature.EAGLE3_HIDDEN_STATES: lambda c: (
        (c.speculative_algorithm or "").upper() == "EAGLE3"
    ),
    Feature.KV_OFFLOAD: lambda c: bool(
        c.enable_hierarchical_cache
        or c.disaggregation_decode_enable_offload_kvcache
        or c.enable_lmcache
        or c.enable_flexkv
    ),
    Feature.MEMORY_RELEASE: lambda c: bool(
        c.enable_memory_saver or c.enable_weights_cpu_backup
    ),
    Feature.CPU_OFFLOAD: lambda c: (
        (c.cpu_offload_gb or 0) > 0 or (c.offload_group_size or 0) > 0
    ),
    Feature.TORCH_COMPILE: lambda c: bool(c.enable_torch_compile),
}


def features_in_use(cfg: Any) -> set[Feature]:
    return {feature for feature, probe in _PROBES.items() if probe(cfg)}


def monokernel_disable_reasons(
    *, cfg: Any, backend: str, model_config: ModelConfig, isa: Optional[str]
) -> tuple[Optional[MonoSpec], list[str]]:
    """Return the matching spec and all configuration rejection reasons."""
    if isa is None:
        return None, ["no GPU is visible"]
    hf_config = model_config.hf_config
    spec, why = find_spec(
        backend=backend,
        architectures=hf_config.architectures,
        isa=isa,
        model_type=getattr(hf_config, "model_type", None),
    )
    if spec is None:
        return None, [why]
    reasons = [
        f"{f.value} is in use and the spec does not accept it"
        for f in sorted(features_in_use(cfg) - spec.features, key=lambda f: f.name)
    ]
    req = spec.requires
    dtype = str(model_config.dtype).replace("torch.", "")  # resolved, e.g. bfloat16
    _, decode_backend = attention_backends_of(cfg)
    one_of = [
        ("tp_size", cfg.tp_size, spec.devices[isa].tp_sizes),
        ("dtype", dtype, req.dtypes),
        # Served steps run on the decode-phase backend.
        ("decode attention backend", decode_backend, req.attention_backends),
    ] + [(arg, getattr(cfg, arg), ok) for arg, ok in req.server_args.items()]
    exactly = [
        # another model's config may not have the field at all
        (f"config.{key}", getattr(hf_config, key, None), want)
        for key, want in req.hf_config.items()
    ] + [(name, getattr(envs, name).get(), want) for name, want in req.env.items()]
    reasons += [
        f"{what} {value!r} is not one of {sorted(map(str, allowed))}"
        for what, value, allowed in one_of
        if allowed and value not in allowed
    ]
    reasons += [
        f"{what} {value!r} is not {want!r}"
        for what, value, want in exactly
        if value != want
    ]
    watchdog = cfg.watchdog_timeout
    if watchdog and deadline_s(watchdog) < MIN_DEADLINE_S:
        reasons.append(
            f"--watchdog-timeout {watchdog:g} s leaves the waits a deadline under "
            f"{MIN_DEADLINE_S:g} s"
        )
    if spec.numerics.kind is not NumericsKind.BITWISE:
        for flag, value in (
            ("--enable-deterministic-inference", cfg.enable_deterministic_inference),
            ("--rl-on-policy-target", cfg.rl_on_policy_target),
        ):
            if value:
                reasons.append(f"{flag} needs a BITWISE spec, and this one is not")
    if spec.config_disable_reasons is not None:
        reasons += spec.config_disable_reasons(cfg, hf_config)
    return spec, reasons


def covered_capture_sizes(
    *, widths: tuple[int, ...], tokens_per_request: int, sizes: list[int]
) -> list[int]:
    """Align supported buckets without raising the configured capture ceiling."""
    max_bs = max(sizes, default=0)
    covered = sorted(
        {
            w // tokens_per_request
            for w in widths
            if w % tokens_per_request == 0 and w // tokens_per_request <= max_bs
        }
    )
    if not covered:
        return list(sizes)
    return covered + sorted(b for b in set(sizes) if b > covered[-1])


def handle_monokernel(server_args: ServerArgs) -> None:
    """Validate the selected monokernel flag and resolve its decode capture sizes."""
    cfg = resolving_view(server_args)
    selected = selected_monokernel(cfg)
    if selected is None:
        return
    backend, flag = selected
    if cfg.enable_amd_monokernel and getattr(cfg, "enable_xpu_monokernel", False):
        # both replace the model's forward
        raise ValueError(
            f"{XPU_FLAG}: --enable-amd-monokernel is also set; use one of the two"
        )
    model_config = model_config_of(server_args)
    if backend == MSA_BACKEND and not msa_serves(model_config.hf_config.architectures):
        return  # sgl-nvidia-mega serves this model
    isa = device_isa(backend)
    spec, reasons = monokernel_disable_reasons(
        cfg=cfg, backend=backend, model_config=model_config, isa=isa
    )
    if reasons:
        raise ValueError(
            f"{flag} cannot run this setup:\n  - " + "\n  - ".join(reasons)
        )
    tokens = (
        int(cfg.speculative_num_draft_tokens or 1) if cfg.speculative_algorithm else 1
    )
    graph = cfg.cuda_graph_config
    explicit_bs = (Phase.DECODE, "bs") in getattr(
        server_args, "_cuda_graph_config_locked", set()
    )
    if graph.decode.backend != Backend.DISABLED and not explicit_bs:
        sizes = list(graph.decode.bs or [])
        new = covered_capture_sizes(
            widths=spec.widths(isa), tokens_per_request=tokens, sizes=sizes
        )
        if sizes and new != sorted(set(sizes)):
            declare_resolution(
                server_args,
                "handle_monokernel",
                cuda_graph_config=with_phase(
                    graph, Phase.DECODE, bs=new, max_bs=max(new)
                ),
            )
    logger.warning(
        "%s is experimental. Its kernels, coverage and plugin API may change.", flag
    )
    logger.info(
        "%s: %s on %s, widths %s (%d tokens a request)",
        flag,
        spec.name,
        isa,
        list(spec.widths(isa)),
        tokens,
    )


def _selection() -> Optional[tuple[str, str]]:
    """Return the selected (backend, flag), or None without published server configuration."""
    # the model loader also runs without a server's config (tools, unit tests)
    if not get_context().is_config_namespace_published("exec"):
        return None
    return selected_monokernel(get_exec().kernel)


def _backend() -> Optional[str]:
    selection = _selection()
    return None if selection is None else selection[0]


def _flag() -> str:
    selection = _selection()
    return FLAG if selection is None else selection[1]


def _gather_tp(obj: Any) -> list[Any]:
    """Gather a value from every TP rank through the CPU group."""
    group = get_parallel().tp_group
    if group.world_size == 1:
        return [obj]
    out: list[Any] = [None] * group.world_size
    dist.all_gather_object(out, obj, group=group.cpu_group)
    return out


def monokernel_weights_iterator(
    *, model: torch.nn.Module, weights: Iterable[tuple[str, torch.Tensor]]
) -> Iterable[tuple[str, torch.Tensor]]:
    """Let the spec observe checkpoint tensors before model-specific conversion."""
    backend = _backend()
    if backend is None:
        return weights
    spec, _ = find_spec(
        backend=backend,
        architectures=model.config.architectures,
        isa=device_isa(backend),
        model_type=getattr(model.config, "model_type", None),
    )
    if spec is None or spec.load_tensor is None:
        return weights
    # the copies ride on the model from the loader to install_monokernel_forward
    copies = model.__dict__.setdefault("_mono_copies", {})

    def watched():
        for name, tensor in weights:
            spec.load_tensor(copies, model, name, tensor)
            yield name, tensor

    return watched()


# Backends whose drafter plugins also run the draft extend step (a verify-shaped
# step of the draft model: its rows are the target's verified positions).
_DRAFT_EXTEND_BACKENDS = frozenset({"xpu"})
# Set by install_monokernel_forward: whether this server's backend serves draft extend
# steps. False for every other backend, so shape_key gives them no draft extend key.
_serves_draft_extend = False


def shape_key(forward_batch: ForwardBatch) -> Optional[ShapeKey]:
    """The graph key of a DECODE, TARGET_VERIFY or DRAFT_EXTEND_V2 step, else None.

    Only a backend in ``_DRAFT_EXTEND_BACKENDS`` serves the draft extend keys.
    """
    mode = forward_batch.forward_mode
    if mode.is_decode():
        name = "decode"
    elif mode.is_target_verify():
        name = "target_verify"
    elif _serves_draft_extend and mode.is_draft_extend_v2():
        name = "draft_extend"
    else:
        return None
    bs, rows = int(forward_batch.batch_size), int(forward_batch.input_ids.shape[0])
    if bs <= 0 or rows % bs:
        return None
    return ShapeKey(forward_mode=name, batch_size=bs, tokens_per_request=rows // bs)


def is_metadata_unread(
    model: torch.nn.Module, forward_batch: ForwardBatch, metadata: StepMetadata
) -> bool:
    """Whether the monokernel forward that runs this step never reads the metadata."""
    served, unread = model.__dict__.get("_monokernel_unread_metadata", ((), ()))
    return metadata in unread and shape_key(forward_batch) in served


def monokernel_can_run_graph(
    model: torch.nn.Module, forward_batch: ForwardBatch
) -> bool:
    """Whether the monokernel forward installed on the model serves this step.

    A built monokernel may answer ``can_run_step(forward_batch)``: False for a step
    its kernels do not serve (e.g. a request's context above their max context). The
    decode graph runner asks it where it chooses a graph (see ``_CaptureCheck``), and
    the installed forward asks it again for the eager steps; a refused step runs the
    model's standard forward eagerly."""
    can_run = model.__dict__.get("_monokernel_can_run_step")
    return can_run is None or bool(can_run(forward_batch))


def install_monokernel_forward(
    *,
    model: torch.nn.Module,
    hf_config: PretrainedConfig,
    capture_tail_hooks: list[Callable[..., None]],
) -> None:
    """Build the selected spec and install its forward; runs before KV cache sizing."""
    backend = _backend()
    if backend is None:
        return
    global _serves_draft_extend
    _serves_draft_extend = backend in _DRAFT_EXTEND_BACKENDS
    isa = device_isa(backend)
    archs = hf_config.architectures
    model_type = getattr(hf_config, "model_type", None)
    spec, why = find_spec(
        backend=backend, architectures=archs, isa=isa, model_type=model_type
    )
    is_load_observed = "_mono_copies" in model.__dict__
    copies = model.__dict__.pop("_mono_copies", {})
    # Ranks branch together; one skipping the collectives below would hang its peers.
    lookups = _gather_tp(
        (
            spec is not None,
            spec_registered(
                backend=backend, architectures=archs, model_type=model_type
            ),
            why,
            None if spec is None else (spec.name, spec.api_version),
        )
    )
    if not any(is_registered for _, is_registered, _, _ in lookups):
        # A draft model may have no registered spec.
        logger.info("monokernel: %s: the normal forward", why)
        return
    reasons = [
        f"rank {rank}: {reason}"
        for rank, (is_found, _, reason, _) in enumerate(lookups)
        if not is_found
    ]
    if reasons:
        raise ValueError(f"{_flag()}: " + "; ".join(reasons))
    if len({identity for *_, identity in lookups}) > 1:
        raise ValueError(
            f"{_flag()}: the ranks load different specs: "
            + "; ".join(
                f"rank {rank}: {name} (API version {api_version})"
                for rank, (*_, (name, api_version)) in enumerate(lookups)
            )
        )
    # Specs are found by architecture and model type, which another model's draft
    # can share (every DFlash2 draft is a qwen3 DFlash2DraftModel). The target's
    # hf_config requirements were checked with the server args; a draft that does
    # not meet them is not this spec's model and keeps its forward. Every rank
    # has the same config, so they all return here together.
    mismatch = [
        f"config.{key} {getattr(hf_config, key, None)!r} is not {want!r}"
        for key, want in spec.requires.hf_config.items()
        if getattr(hf_config, key, None) != want
    ]
    if mismatch:
        logger.info(
            "monokernel: %s: %s: the normal forward", spec.name, "; ".join(mismatch)
        )
        return

    reasons = list(spec.model_disable_reasons(model, hf_config, copies))
    if spec.load_tensor is not None and not is_load_observed:
        # e.g. the layered, dummy, sharded-state and remote loaders
        reasons.append(
            f"{spec.name} keeps weight copies at load, and this load path does not "
            "pass checkpoint tensors through monokernel_weights_iterator"
        )
    device = _device_module(backend)
    units = _compute_units(
        device.get_device_properties(device.current_device()), backend
    )
    if units < spec.devices[isa].resident_blocks:
        reasons.append(
            f"{Feature.PARTITIONED_GPU.value}: {units} compute "
            f"units, the launch grid needs {spec.devices[isa].resident_blocks}"
        )
    # Collect validation failures before the plugin starts collective setup.
    reasons = [
        f"rank {rank}: {reason}"
        for rank, rank_reasons in enumerate(_gather_tp(reasons))
        for reason in rank_reasons
    ]
    if reasons:
        raise ValueError(f"{_flag()}: " + "; ".join(reasons))

    mode, tokens = _server_step()
    if spec.tokens_per_request is not None:
        tokens = spec.tokens_per_request(model)
        if backend in _DRAFT_EXTEND_BACKENDS and tokens == 1 and _chain_draft():
            # an EAGLE / NEXTN draft's loop runs decode steps of one token
            mode = "decode"
    capture_keys = _capture_keys(mode=mode, tokens=tokens)
    capture_rows = {k.rows for k in capture_keys}
    # Eager execution can use every supported width.
    widths = tuple(
        w
        for w in spec.widths(isa)
        if w % tokens == 0 and (not capture_keys or w in capture_rows)
    )
    served = _served_keys(mode=mode, widths=widths, tokens=tokens)
    if (
        backend in _DRAFT_EXTEND_BACKENDS
        and mode == "decode"
        and tokens == 1
        and _chain_draft()
    ):
        served |= _draft_extend_keys(
            backend=backend,
            widths=spec.widths(isa),
            sizes={k.batch_size for k in capture_keys},
        )
    # Different routes would leave ranks waiting in incompatible collectives.
    if any(other != served for other in _gather_tp(served)):
        raise RuntimeError(f"{_flag()}: the ranks route different graph keys")
    if not served:
        raise ValueError(
            f"{_flag()}: {spec.name} has no width for this "
            f"server's steps ({tokens} tokens a request)"
        )
    build_context = BuildContext(
        isa=isa,
        widths=widths,
        deadline_s=deadline_s(get_device().watchdog_timeout),
        copies=copies,
    )
    build_start, memory_before = time.perf_counter(), device.memory_allocated()
    built = spec.build(model, hf_config, build_context)
    _install_forward(model=model, built=built, served=served, spec=spec)
    # Captured kernels retain weight copies that online updates cannot refresh.
    model._derived_weight_cache_error = (
        f"Online weight updates are not supported with {_flag()} ({spec.name})"
    )
    logger.info(
        "monokernel %s on %s: widths %s built in %.1f s, %.1f MiB; wait deadline "
        "%.0f s (%s); weight copies: %s",
        spec.name,
        isa,
        list(widths),
        time.perf_counter() - build_start,
        (device.memory_allocated() - memory_before) / 2**20,
        build_context.deadline_s,
        (
            "a failed wait makes the step's outputs NaN and the plugin stops the server"
            if backend == XPU_BACKEND
            else "a failed wait stops every rank with a GPU fault at address 0x0"
        ),
        _format_weight_copies(copies),
    )
    if capture_keys:
        capture_tail_hooks.append(
            _CaptureCheck(spec=spec, isa=isa, served=served, device=device)
        )
    else:
        # Without CUDA graphs every step runs eagerly, routed by its own key.
        logger.info(
            "monokernel %s on %s runs %s; every other step runs the standard path",
            spec.name,
            isa,
            _format_steps(served),
        )


class _CaptureCheck:
    """Check the captured decode graphs, not the configured sizes, once all are in.

    Logs the steps that run the monokernels, captured and eager, and refuses a
    runner none of whose graphs run them. It also puts the built monokernel's
    per-step answer (``monokernel_can_run_graph``) in front of the runner's graph
    choice, so a step the kernels do not serve replays no graph.
    """

    def __init__(
        self,
        *,
        spec: MonoSpec,
        isa: str,
        served: frozenset,
        device: Any = torch.cuda,
    ):
        self.spec, self.isa, self.served, self.device = spec, isa, served, device
        self.captured: dict[int, Optional[ShapeKey]] = {}
        self.is_done = False

    def __call__(
        self,
        runner: DecodeCudaGraphRunner,
        out: Any,
        forward_batch: ForwardBatch,
        num_tokens: int,
    ) -> None:
        if self.is_done or not self.device.is_current_stream_capturing():
            return  # the runner's warmup runs, and any recapture
        if getattr(runner.model_runner, "is_draft_worker", False):
            # The draft decode and draft extend runners run the capture tail hooks too.
            # A draft spec serves other steps than the target's decode or verify keys
            # checked here (a draft decode is 1 token a request, a draft extend is no
            # decode or verify step) and routes and reports its own steps.
            return
        _guard_graph_choice(runner)
        self.captured[int(forward_batch.batch_size)] = shape_key(forward_batch)
        if not set(runner.capture_bs) <= set(self.captured):
            return
        self.is_done = True
        routed = [k for k in self.captured.values() if k in self.served]
        if not routed:
            raise ValueError(
                f"{_flag()}: none of the "
                f"{len(self.captured)} captured decode graphs (batch sizes "
                f"{sorted(self.captured)}) runs {self.spec.name}'s monokernels"
            )
        eager = _eager_keys(served=self.served, captured=self.captured.values())
        logger.info(
            "monokernel %s on %s runs %s (%d of %d captured decode graphs)%s; every "
            "other step runs the standard path",
            self.spec.name,
            self.isa,
            _format_steps(routed),
            len(routed),
            len(self.captured),
            f", and eagerly {_format_steps(eager)}" if eager else "",
        )


def _guard_graph_choice(runner: DecodeCudaGraphRunner) -> None:
    """Ask the monokernel forward where the runner chooses a graph for a step.

    The runner's own ``can_run_graph`` decides graph or eager for each step; a step the
    monokernel does not serve (``monokernel_can_run_graph`` is False) must not replay a
    graph captured with the kernels in it, so it is refused here and runs eagerly."""
    if getattr(runner, "_monokernel_guarded", False):
        return
    model = runner.model_runner.model
    runner_can_run_graph = runner.can_run_graph

    def can_run_graph(forward_batch: ForwardBatch):
        return monokernel_can_run_graph(model, forward_batch) and runner_can_run_graph(
            forward_batch
        )

    runner.can_run_graph = can_run_graph
    runner._monokernel_guarded = True


def _eager_keys(
    *, served: frozenset[ShapeKey], captured: Iterable[Optional[ShapeKey]]
) -> list[ShapeKey]:
    """Return served keys larger than every captured graph of their mode."""
    # A step pads up to the smallest captured graph of its mode that holds it.
    largest: dict = {}
    for k in captured:
        if k is not None:
            mode = (k.forward_mode, k.tokens_per_request)
            largest[mode] = max(largest.get(mode, 0), k.batch_size)
    return [
        k
        for k in served
        if k.batch_size > largest.get((k.forward_mode, k.tokens_per_request), 0)
    ]


def _served_keys(
    *, mode: str, widths: tuple[int, ...], tokens: int
) -> frozenset[ShapeKey]:
    """The graph keys of the model's step at each width that holds whole requests."""
    return frozenset(
        ShapeKey(forward_mode=mode, batch_size=w // tokens, tokens_per_request=tokens)
        for w in widths
        if w % tokens == 0
    )


def _draft_extend_keys(
    *, backend: str, widths: tuple[int, ...], sizes: set[int]
) -> frozenset[ShapeKey]:
    """The graph keys of a chain draft's draft extend steps: every request holds the
    verify width's tokens. ``sizes`` are the captured batch sizes (empty without graphs)."""
    tokens = int(get_spec().speculative_num_draft_tokens or 0)
    if backend not in _DRAFT_EXTEND_BACKENDS or tokens < 2:
        return frozenset()
    return frozenset(
        ShapeKey(
            forward_mode="draft_extend",
            batch_size=w // tokens,
            tokens_per_request=tokens,
        )
        for w in widths
        if w % tokens == 0 and (not sizes or w // tokens in sizes)
    )


def _install_forward(
    *,
    model: torch.nn.Module,
    built: BuiltMonokernels,
    served: frozenset[ShapeKey],
    spec: MonoSpec,
) -> None:
    """Install shape-based dispatch while preserving the original forward signature."""
    original = model.forward
    allowed = spec.requires.attention_backends
    is_backend_checked = not allowed
    # a built monokernel may refuse single steps its kernels do not serve
    can_run_step = getattr(built, "can_run_step", None)

    # Graph runners inspect the original parameters to select forward arguments.
    @functools.wraps(original)
    def forward(*args, **kwargs):
        nonlocal is_backend_checked
        # model forwards take (input_ids, positions, forward_batch, ...)
        batch = kwargs["forward_batch"] if "forward_batch" in kwargs else args[2]
        key = shape_key(batch)
        if key not in served or (can_run_step is not None and not can_run_step(batch)):
            return original(*args, **kwargs)
        if not is_backend_checked:
            # a draft runner may override the backend the launcher checked: read the
            # one this step runs on, as model dispatch does, before the first forward
            _, configured = attention_backends()
            attention = get_attn_backend().decode_attention_backend_str or configured
            if attention not in allowed:
                raise ValueError(
                    f"{_flag()}: {spec.name} needs a decode "
                    f"attention backend in {sorted(allowed)}, this runner's is "
                    f"{attention!r}"
                )
            is_backend_checked = True
        return built.forward(Plan(key=key), *args, **kwargs)

    model.forward = forward
    # attention backends ask is_metadata_unread before building per-step metadata
    model._monokernel_unread_metadata = (served, spec.unread_metadata)
    # the graph runner asks monokernel_can_run_graph where it chooses a graph
    model._monokernel_can_run_step = can_run_step


def _format_steps(keys: Iterable[ShapeKey]) -> str:
    """Format supported batch sizes grouped by step mode and tokens per request."""
    sizes: dict = {}
    for k in keys:
        sizes.setdefault((k.forward_mode, k.tokens_per_request), []).append(
            k.batch_size
        )
    return ", ".join(
        f"{mode} steps of batch size {sorted(bs)}" + (f" x {t} tokens" if t > 1 else "")
        for (mode, t), bs in sorted(sizes.items())
    )


def _format_weight_copies(copies: dict[tuple, torch.Tensor]) -> str:
    totals: dict = {}  # kind -> (tensors, bytes)
    for (kind, *_), tensor in copies.items():
        count, nbytes = totals.get(kind, (0, 0))
        totals[kind] = (count + 1, nbytes + tensor.numel() * tensor.element_size())
    return ", ".join(
        f"{kind} ({count} tensor{'' if count == 1 else 's'}, {nbytes / 2**20:.1f} MiB)"
        for kind, (count, nbytes) in sorted(totals.items())
    )


def _chain_draft() -> bool:
    """Whether the server's drafter steps through its draft loop in decode steps
    (EAGLE / NEXTN chains); other drafters (e.g. DSPARK) run verify steps."""
    algorithm = (get_spec().speculative_algorithm or "").upper()
    return algorithm in ("EAGLE", "EAGLE3", "NEXTN")


def _server_step() -> tuple[str, int]:
    """The mode and tokens per request of this server's decode-phase steps."""
    spec_config = get_spec()
    if spec_config.speculative_algorithm is None:
        return "decode", 1
    # the target's and its draft's steps are verify steps at any token count
    return "target_verify", int(spec_config.speculative_num_draft_tokens or 1)


def _capture_keys(*, mode: str, tokens: int) -> list[ShapeKey]:
    """Return configured decode or verify graph keys, or [] when graphs are disabled."""
    graph = get_exec().graph.cuda_graph_config
    if graph is None or graph.decode.backend == Backend.DISABLED:
        return []
    sizes = sorted(set(graph.decode.bs or []))
    return [
        ShapeKey(forward_mode=mode, batch_size=bs, tokens_per_request=tokens)
        for bs in sizes
    ]
