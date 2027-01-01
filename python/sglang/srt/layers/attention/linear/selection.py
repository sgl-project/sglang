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
    # Log the reason: the default only fires on this path, so a silent None
    # here is a silent kernel switch in the server log.
    if sm_major == 10:
        cuda_version = platform.cuda_version
        if cuda_version is None or int(cuda_version.split(".", 1)[0]) < 13:
            _log_gdn_prefill_skip(
                sm_major,
                f"CUDA {cuda_version} is below 13, which the SM100 CuTe-DSL "
                "chunk kernel requires",
            )
            return None
        max_chunk = 8192
        expected_state_dtype = torch.bfloat16
    else:
        max_chunk = 32768
        expected_state_dtype = torch.float32

    chunk_size = launch.chunked_prefill_size
    if launch.dynamic_chunking:
        reason = "dynamic chunking is enabled"
    elif chunk_size is None:
        reason = "chunked prefill is disabled"
    elif not 1 <= chunk_size <= max_chunk:
        reason = (
            f"chunked_prefill_size={chunk_size} is outside the validated "
            f"1..{max_chunk} range"
        )
    elif model.linear_key_head_dim != 128 or model.linear_value_head_dim != 128:
        reason = (
            "linear head dims are "
            f"({model.linear_key_head_dim}, {model.linear_value_head_dim}), "
            "expected (128, 128)"
        )
    elif model.state_dtype != expected_state_dtype:
        reason = (
            f"state dtype is {model.state_dtype}, expected {expected_state_dtype} "
            "(use the default --mamba-ssm-dtype float32, or pass "
            "--linear-attn-prefill-backend flashinfer to select FlashInfer "
            "prefill explicitly)"
        )
    elif not platform.flashinfer_gdn_prefill_available():
        reason = "the FlashInfer GDN prefill kernel is unavailable"
    else:
        reason = None

    if reason is not None:
        _log_gdn_prefill_skip(sm_major, reason)
        return None

    rank0_log(f"Defaulting SM{sm_major}0 GDN prefill backend to FlashInfer.")
    return "flashinfer"


def _log_gdn_prefill_skip(sm_major: int, reason: str) -> None:
    """Say why the GDN prefill default keeps Triton, next to the success log."""
    rank0_log(
        f"Not defaulting SM{sm_major}0 GDN prefill backend to FlashInfer: {reason}; "
        "using Triton prefill."
    )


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
