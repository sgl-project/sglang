"""Which linear-attention kernels a model runs, decided from facts alone.

``select_linear_attn_backends`` reads only the launch configuration, model
facts and platform facts passed to it, so it needs no runner or pool.
"""

from __future__ import annotations

import enum
from typing import Callable, Optional

import msgspec
import torch

from sglang.srt.layers.attention.linear.utils import (
    LinearAttnBackends,
    LinearAttnKernelBackend,
)
from sglang.srt.utils.log_utils import rank0_log

# Named, not imported: the backend module loads the GDN kernels.
GDN_ATTN_BACKEND_CLASS = "sglang.srt.layers.attention.linear.gdn_backend.GDNAttnBackend"


class GdnPrefillGraphCapture(msgspec.Struct, frozen=True, kw_only=True):
    """The breakable prefill CUDA graph a launch captures the GDN extend in."""

    # Token buckets, after the runner's TP/CP alignment.
    buckets: tuple[int, ...]
    # The most tokens the runner puts in one captured request; None means the
    # model's whole context.
    max_context_size: Optional[int]
    # Sequences a captured bucket accepts: SGLANG_GDN_PREFILL_GRAPH_MAX_SEQS.
    max_seqs: int


class LinearAttnLaunch(msgspec.Struct, frozen=True, kw_only=True):
    """The launch configuration the kernel choice reads."""

    backend: str
    decode_backend: Optional[str]
    prefill_backend: Optional[str]
    verify_backend: Optional[str]
    deterministic_inference: bool
    chunked_prefill_size: Optional[int]
    dynamic_chunking: bool
    two_batch_overlap: bool
    full_prefill_cuda_graph: bool
    # Set when the launch captures the GDN extend inside a breakable prefill
    # CUDA graph; the SM90 prefill default reads it. See
    # ``_gdn_prefill_graph_capture``.
    gdn_prefill_graph_capture: Optional[GdnPrefillGraphCapture] = None

    @classmethod
    def from_published(cls) -> LinearAttnLaunch:
        from sglang.srt.model_executor.cuda_graph_config import (
            Backend as CudaGraphBackend,
        )
        from sglang.srt.runtime_context import get_exec, get_schedule

        execution = get_exec()
        mamba = execution.mamba
        # Unset in configs published without CUDA graph resolution.
        graph_config = execution.graph.cuda_graph_config
        return cls(
            backend=mamba.linear_attn_backend,
            decode_backend=mamba.linear_attn_decode_backend,
            prefill_backend=mamba.linear_attn_prefill_backend,
            verify_backend=mamba.linear_attn_verify_backend,
            deterministic_inference=execution.deterministic.enable_deterministic_inference,
            chunked_prefill_size=get_schedule().chunked_prefill_size,
            dynamic_chunking=get_schedule().enable_dynamic_chunking,
            two_batch_overlap=execution.overlap.enable_two_batch_overlap,
            full_prefill_cuda_graph=(
                graph_config is not None
                and graph_config.prefill.backend == CudaGraphBackend.FULL
            ),
            gdn_prefill_graph_capture=_gdn_prefill_graph_capture(
                execution=execution, graph_config=graph_config
            ),
        )


class LinearAttnFamily(enum.Enum):
    GDN = "gdn"
    KDA = "kda"
    # Other linear-attention mixers (Mamba2, Lightning, ...) have no
    # auto-default; they follow the flags.
    OTHER = "other"


class LinearAttnModelFacts(msgspec.Struct, frozen=True, kw_only=True):
    """What the kernel choice needs to know about one model."""

    family: LinearAttnFamily
    # A registered model of another family whose attention backend builds the
    # GDN kernel dispatcher (see ``backend_builds_gdn_dispatcher``).
    registered_gdn_backend: bool = False
    # A GDN model whose attention backend the platform replaced with one that
    # builds its own kernel dispatcher.
    gdn_dispatcher_replaced: bool = False
    # GDN only.
    linear_key_head_dim: Optional[int] = None
    linear_value_head_dim: Optional[int] = None
    state_dtype: Optional[torch.dtype] = None
    # GDN only, read by the SM90 prefill default below: the config's chunk size
    # and the model's context length.
    mamba_chunk_size: Optional[int] = None
    context_len: Optional[int] = None
    # KDA only: the safe-gate lower bound, None when the gate is unbounded.
    kda_gate_lower_bound: Optional[float] = None

    @property
    def runs_gdn_kernels(self) -> bool:
        """Whether the effective backend builds the in-tree GDN dispatcher."""
        if self.family is LinearAttnFamily.GDN:
            return not self.gdn_dispatcher_replaced
        return self.registered_gdn_backend


class LinearAttnPlatformFacts(msgspec.Struct, frozen=True, kw_only=True):
    """What the kernel choice needs to know about the process's device."""

    is_cuda: bool
    is_npu: bool
    device_capability: Optional[tuple[int, int]]
    cuda_version: Optional[str]
    # Probed last: it imports FlashInfer modules and sets a process
    # environment default.
    flashinfer_gdn_prefill_available: Callable[[], bool]
    kda_prefill_backend: Optional[str] = None
    is_gfx1250: bool = False

    @classmethod
    def probe(cls) -> LinearAttnPlatformFacts:
        from sglang.srt.platforms import current_platform
        from sglang.srt.utils import is_cuda, is_gfx1250_supported, is_npu, is_sail

        def flashinfer_gdn_prefill_available() -> bool:
            from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                is_flashinfer_gdn_prefill_available,
            )

            return is_flashinfer_gdn_prefill_available()

        cuda = is_cuda() and not is_sail()
        return cls(
            is_cuda=cuda,
            is_npu=is_npu(),
            device_capability=(
                tuple(torch.cuda.get_device_capability()) if cuda else None
            ),
            cuda_version=torch.version.cuda,
            flashinfer_gdn_prefill_available=flashinfer_gdn_prefill_available,
            kda_prefill_backend=current_platform.get_default_kda_prefill_backend(),
            is_gfx1250=is_gfx1250_supported(),
        )


def select_linear_attn_backends(
    *,
    launch: LinearAttnLaunch,
    model: LinearAttnModelFacts,
    platform: LinearAttnPlatformFacts,
) -> LinearAttnBackends:
    """The decode, prefill and verify kernels for one model.

    An explicit per-phase flag wins, then the model's auto-default (prefill
    only), then the base ``--linear-attn-backend``. A model that runs the GDN
    kernels then gets Triton for a phase the chosen kernel cannot run on this
    device, so the result names the kernels that run.
    """
    prefill_default = _prefill_default(launch=launch, model=model, platform=platform)
    decode = LinearAttnKernelBackend(launch.decode_backend or launch.backend)
    prefill = LinearAttnKernelBackend(
        launch.prefill_backend or prefill_default or launch.backend
    )
    chosen_verify = verify = _verify_backend(launch)
    if model.runs_gdn_kernels:
        prefill = _gdn_prefill_backend(prefill, platform=platform)
        verify = _gdn_verify_backend(
            verify, decode=decode, prefill=prefill, platform=platform
        )
    return LinearAttnBackends(
        decode=decode,
        prefill=prefill,
        verify=verify,
        verify_substituted=verify is not chosen_verify,
    )


def cutedsl_gdn_prefill_supported(capability: Optional[tuple[int, int]]) -> bool:
    """The CuTe DSL GDN prefill kernel uses tcgen05, which only SM10x has."""
    return capability is not None and capability[0] == 10


def flashinfer_gdn_verify_supported(capability: Optional[tuple[int, int]]) -> bool:
    """FlashInfer has a GDN target-verify kernel on SM90 and SM100 only."""
    return capability is not None and capability[0] in (9, 10)


def _cuda_capability(
    platform: LinearAttnPlatformFacts,
) -> Optional[tuple[int, int]]:
    return platform.device_capability if platform.is_cuda else None


def _gdn_prefill_backend(
    prefill: LinearAttnKernelBackend, *, platform: LinearAttnPlatformFacts
) -> LinearAttnKernelBackend:
    # `cutedsl` is accepted on every CUDA GPU so it can be picked uniformly;
    # its decode kernel runs on SM90+, its prefill kernel only on SM10x.
    if (
        prefill.is_cutedsl()
        and platform.is_cuda
        and not cutedsl_gdn_prefill_supported(_cuda_capability(platform))
    ):
        rank0_log(
            "CuTe DSL GDN prefill is not supported on this GPU (requires "
            "SM10x). Using Triton for prefill."
        )
        return LinearAttnKernelBackend.TRITON
    return prefill


def _gdn_verify_backend(
    verify: LinearAttnKernelBackend,
    *,
    decode: LinearAttnKernelBackend,
    prefill: LinearAttnKernelBackend,
    platform: LinearAttnPlatformFacts,
) -> LinearAttnKernelBackend:
    """Resolve verify to a FlashInfer kernel that can run, else Triton."""
    if verify.is_aiter() and platform.is_gfx1250:
        rank0_log(
            "aiter builds its GDN target-verify kernels for gfx942 and gfx950 only. "
            "Using Triton for verify."
        )
        return LinearAttnKernelBackend.TRITON
    # An explicit choice holds even with FlashInfer decode.
    if (
        verify.is_triton()
        or verify.is_intel_xpu()
        or verify.is_intel_amx()
        or verify.is_aiter()
    ):
        return verify
    if (decode.is_flashinfer() or prefill.is_flashinfer()) and (
        flashinfer_gdn_verify_supported(_cuda_capability(platform))
    ):
        return LinearAttnKernelBackend.FLASHINFER
    rank0_log(
        f"No {verify.value} GDN target-verify kernel runs with this decode and "
        "prefill choice on this device. Using Triton for verify."
    )
    return LinearAttnKernelBackend.TRITON


def _verify_backend(launch: LinearAttnLaunch) -> LinearAttnKernelBackend:
    """Unset follows decode for backends with their own verify kernel
    (flashinfer, Intel XPU, Intel AMX), else triton."""
    verify = launch.verify_backend
    if verify is None:
        decode = LinearAttnKernelBackend(launch.decode_backend or launch.backend)
        verify = (
            decode.value
            if decode.is_flashinfer() or decode.is_intel_xpu() or decode.is_intel_amx()
            else "triton"
        )
    return LinearAttnKernelBackend(verify)


def _prefill_default(
    *,
    launch: LinearAttnLaunch,
    model: LinearAttnModelFacts,
    platform: LinearAttnPlatformFacts,
) -> Optional[str]:
    if platform.is_npu:
        return None
    if model.family is LinearAttnFamily.GDN:
        return _gdn_prefill_default(launch=launch, model=model, platform=platform)
    if model.family is LinearAttnFamily.KDA:
        return _kda_prefill_default(launch=launch, model=model, platform=platform)
    return None


def _gdn_prefill_default(
    *,
    launch: LinearAttnLaunch,
    model: LinearAttnModelFacts,
    platform: LinearAttnPlatformFacts,
) -> Optional[str]:
    """FlashInfer for the narrow SM90/SM100 GDN prefill domains we validated."""
    sm_major = platform.device_capability[0] if platform.is_cuda else 0
    if (
        launch.prefill_backend is not None
        or launch.backend != "triton"
        or launch.deterministic_inference
        or sm_major not in (9, 10)
    ):
        return None

    # SM100 runs the CUDA>=13 CuTe-DSL chunk kernel on a bf16 state pool;
    # SM90 runs the fused Hopper kernel on an fp32 state pool and tolerates
    # larger chunks. Everything outside these validated domains keeps Triton.
    if sm_major == 10:
        cuda_version = platform.cuda_version
        if cuda_version is None or int(cuda_version.split(".", 1)[0]) < 13:
            return None
        max_chunk = 8192
        expected_state_dtype = torch.bfloat16
    else:
        max_chunk = 32768
        expected_state_dtype = torch.float32

    chunk_size = launch.chunked_prefill_size
    if (
        launch.dynamic_chunking
        or chunk_size is None
        or not 1 <= chunk_size <= max_chunk
        or model.linear_key_head_dim != 128
        or model.linear_value_head_dim != 128
        or model.state_dtype != expected_state_dtype
    ):
        return None

    if not platform.flashinfer_gdn_prefill_available():
        return None

    if sm_major == 9 and _captures_gdn_extend(launch=launch, model=model):
        # The capture was benchmarked on SM90 only.
        rank0_log("Using Triton GDN prefill for breakable CUDA graph capture.")
        return None
    rank0_log(f"Defaulting SM{sm_major}0 GDN prefill backend to FlashInfer.")
    return "flashinfer"


def _gdn_prefill_graph_capture(
    execution, graph_config
) -> Optional[GdnPrefillGraphCapture]:
    """Whether the launch captures the GDN extend inside a breakable prefill
    CUDA graph, read from the published configuration alone.

    These are the conditions ``capture_prefill_graph`` and
    ``GDNAttnBackend.supports_prefill_graph_extend`` test against the launch
    configuration. The request-pool size is known only once the pools are
    built, so it is left to ``_gdn_prefill_default``.
    """
    from sglang.srt.environ import envs

    if not envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.get():
        return None
    from sglang.srt.model_executor.cuda_graph_config import Backend as CudaGraphBackend
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
        get_prefill_num_tokens_to_capture,
    )
    from sglang.srt.runtime_context import (
        get_lora,
        get_memory,
        get_parallel,
        get_spec,
    )

    # What GDNAttnBackend.supports_prefill_graph_extend() reads from the launch.
    # MIS keeps the GDN layers breaking out of the graph, and it requires a
    # Triton prefill: selecting Triton for a capture that never happens would
    # hide validate_gdn_mis_backend's error and start the server on an eager
    # Triton extend instead.
    if execution.features.enable_mis:
        return None
    # A draft runs its GDN extend eagerly, and a Triton target beside a
    # FlashInfer draft is not a covered combination.
    if get_spec().speculative_algorithm is not None:
        return None
    # The page-major pool hands the backend strided state views.
    if get_memory().enable_page_major_kv_layout:
        return None

    # What capture_prefill_graph() reads: a breakable prefill CUDA graph
    # with buckets to capture. The graph settings are unset in configs
    # published without CUDA graph resolution.
    if graph_config is None:
        return None
    prefill = graph_config.prefill
    if prefill.backend != CudaGraphBackend.BREAKABLE or not prefill.bs:
        return None
    # a LoRA configuration it can capture,
    if get_lora().enable_lora:
        from sglang.srt.lora.backend.lora_registry import get_backend_from_name

        lora_backend = get_backend_from_name(get_lora().lora_backend)
        if get_parallel().attn_dp_enabled or not (
            lora_backend.supports_prefill_cuda_graph
        ):
            return None
    # and no pipeline parallelism with prefill CP, which it keeps on the graph
    # only for the configurations that support it.
    parallel = get_parallel()
    if parallel.enable_prefill_cp and parallel.pp_size > 1:
        return None
    return GdnPrefillGraphCapture(
        buckets=tuple(get_prefill_num_tokens_to_capture(prefill.bs)),
        max_context_size=prefill.max_context_size,
        max_seqs=max(1, envs.SGLANG_GDN_PREFILL_GRAPH_MAX_SEQS.get()),
    )


def _captures_gdn_extend(
    *, launch: LinearAttnLaunch, model: LinearAttnModelFacts
) -> bool:
    """Whether every prefill CUDA graph bucket of this launch captures this
    model's GDN extend, whatever the request-pool size turns out to be.

    FlashInfer's extend runs eagerly in the breaks of a breakable prefill CUDA
    graph; Triton's is captured and replays without host work. Uncaptured,
    Triton's extend is the slower of the two, so it is the default only where
    the capture is certain.
    """
    capture = launch.gdn_prefill_graph_capture
    if capture is None:
        return False
    # The capture's state-track rows assume the delta-rule chunk size. The
    # constant is absent where the CPU engine does not import the kernel.
    if model.mamba_chunk_size != _fla_chunk_size():
        return False
    context_len = model.context_len
    if not context_len:
        return False
    # The runner captures a bucket as ceil(bucket / context) synthetic requests,
    # and keeps a bucket only when the request pool has that many rows. The GDN
    # tables of a bucket hold min(bucket, request-pool size, max_seqs) rows. A
    # bucket that needs no more than max_seqs requests is therefore safe in
    # every pool: a pool without the rows drops it before capture, and a pool
    # with them has what its capture needs.
    context = min(capture.max_context_size or context_len, context_len)
    if any(-(-bucket // context) > capture.max_seqs for bucket in capture.buckets):
        return False
    from sglang.srt.layers.attention.linear.gdn_prefill_graph import (
        buckets_keep_chunk_o_block_size,
    )

    # The graph replays a bucket for every smaller token count, so a bucket
    # must not change the chunk_fwd_o block size the eager break would pick.
    return buckets_keep_chunk_o_block_size(list(capture.buckets))


def _fla_chunk_size() -> Optional[int]:
    # Imported lazily: the backend module loads the GDN kernels.
    from sglang.srt.layers.attention.linear import gdn_backend

    return getattr(gdn_backend, "FLA_CHUNK_SIZE", None)


def _kda_prefill_default(
    *,
    launch: LinearAttnLaunch,
    model: LinearAttnModelFacts,
    platform: LinearAttnPlatformFacts,
) -> Optional[str]:
    """Platform prefill capability, else FlashInfer on validated CUDA devices."""
    if launch.backend != "triton" or model.kda_gate_lower_bound is None:
        return None
    if platform.kda_prefill_backend is not None:
        return platform.kda_prefill_backend
    if (
        not launch.deterministic_inference
        and not launch.two_batch_overlap
        and not launch.full_prefill_cuda_graph
        and platform.is_cuda
        and platform.device_capability in ((10, 0), (10, 3), (10, 7))
    ):
        return "flashinfer"
    return None


def linear_attn_model_facts(
    model_config, *, state_dtype_of: Callable[[], torch.dtype]
) -> Optional[LinearAttnModelFacts]:
    """The model facts needed to select linear-attention kernels, else None.
    ``state_dtype_of`` is called only for a GDN model."""
    from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
    from sglang.srt.configs.dots3 import Dots3Config
    from sglang.srt.configs.hybrid_arch import (
        hybrid_gdn_config,
        hybrid_kda_config,
        linear_attn_model_spec,
        mambaish_config,
    )
    from sglang.srt.configs.inkling import InklingMMConfig, InklingModelConfig
    from sglang.srt.configs.model_config import is_minimax_sparse

    # These build their own attention backends, which take no kernel choice.
    if (
        isinstance(model_config.hf_text_config, Dots3Config)
        or is_minimax_sparse(model_config.hf_config)
        or isinstance(model_config.hf_config, (InklingModelConfig, InklingMMConfig))
        or not mambaish_config(model_config)
    ):
        return None

    if (gdn := hybrid_gdn_config(model_config)) is not None:
        return LinearAttnModelFacts(
            family=LinearAttnFamily.GDN,
            gdn_dispatcher_replaced=not backend_builds_gdn_dispatcher(
                GDN_ATTN_BACKEND_CLASS
            ),
            linear_key_head_dim=getattr(gdn, "linear_key_head_dim", None),
            linear_value_head_dim=getattr(gdn, "linear_value_head_dim", None),
            state_dtype=state_dtype_of(),
            # Read as GDNAttnBackend reads them.
            mamba_chunk_size=getattr(
                model_config.hf_text_config, "mamba_chunk_size", 64
            ),
            context_len=getattr(model_config, "context_len", None),
        )
    if (kda := hybrid_kda_config(model_config)) is not None:
        return LinearAttnModelFacts(
            family=LinearAttnFamily.KDA,
            kda_gate_lower_bound=(
                kda.kda_lower_bound
                if isinstance(kda, BailingHybridConfig)
                else kda.linear_attn_config.get("gate_lower_bound")
            ),
        )
    spec = linear_attn_model_spec(model_config)
    return LinearAttnModelFacts(
        family=LinearAttnFamily.OTHER,
        registered_gdn_backend=(
            spec is not None and backend_builds_gdn_dispatcher(spec.backend_class_name)
        ),
    )


def backend_builds_gdn_dispatcher(backend_class_name: str) -> bool:
    """Whether the effective backend inherits the in-tree GDN dispatcher.
    Platform replacements and subclasses overriding ``_create_kernel_dispatcher``
    own their kernel policy and receive the launch's choices unchanged."""
    from sglang.srt.layers.attention.attention_registry import (
        oot_linear_attention_backend_factory,
    )

    backend_class = oot_linear_attention_backend_factory(backend_class_name)
    if backend_class is None:
        if backend_class_name == GDN_ATTN_BACKEND_CLASS:
            return True
        from sglang.srt.configs.linear_attn_model_registry import import_backend_class

        backend_class = import_backend_class(backend_class_name)
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

    return (
        isinstance(backend_class, type)
        and issubclass(backend_class, GDNAttnBackend)
        and backend_class._create_kernel_dispatcher
        is GDNAttnBackend._create_kernel_dispatcher
    )


def log_linear_attn_backends(backends: LinearAttnBackends) -> None:
    rank0_log(
        f"Linear attention kernel backend: decode={backends.decode.value}, "
        f"prefill={backends.prefill.value}, verify={backends.verify.value}"
    )
