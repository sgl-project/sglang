from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import TYPE_CHECKING, NamedTuple, Optional

import msgspec
import torch

from sglang.srt.configs.shared_experts import (
    SharedExpertsConfig,
    default_shared_experts_config,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import (
    is_dp_attention_enabled,
)
from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_flags,
    get_forward,
    get_lora,
    get_model,
    get_parallel,
    get_platform,
    get_server_args,
    get_spec,
    model_execution_configs_installed,
)
from sglang.srt.utils import is_cuda, is_npu

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

_is_npu = is_npu()

from sglang.srt.utils.log_utils import log_info_on_rank0

logger = logging.getLogger(__name__)


class MoeA2ABackend(Enum):
    NONE = "none"
    DEEPEP = "deepep"
    MOONCAKE = "mooncake"
    NIXL = "nixl"
    MORI = "mori"
    ASCEND_FUSEEP = "ascend_fuseep"
    ASCEND_OPS = "ascend_ops"
    MLU = "mlu"
    FLASHINFER = "flashinfer_nvlink_one_sided"
    MEGAMOE = "megamoe"
    DEEPEP_V2 = "deepep_v2"
    PPLX = "pplx"
    FLASHINFER_MEGAMOE = "flashinfer_megamoe"
    CUSTOMIZED = "customized"
    MSCCLPP = "mscclpp"

    @classmethod
    def _missing_(cls, value):
        if value is None:
            return cls.NONE
        for member in cls:
            if value == member.value:
                return member
        raise ValueError(f"No {cls.__name__} member for value {value}")

    def is_none(self):
        return self == MoeA2ABackend.NONE

    def is_deepep(self):
        return self == MoeA2ABackend.DEEPEP

    def is_mooncake(self):
        return self == MoeA2ABackend.MOONCAKE

    def is_nixl(self):
        return self == MoeA2ABackend.NIXL

    def is_flashinfer(self):
        return self == MoeA2ABackend.FLASHINFER

    def is_ascend_fuseep(self):
        return self == MoeA2ABackend.ASCEND_FUSEEP

    def is_ascend_ops(self):
        return self == MoeA2ABackend.ASCEND_OPS

    def is_mlu(self):
        return self == MoeA2ABackend.MLU

    def is_mori(self):
        return self == MoeA2ABackend.MORI

    def is_mori_epv2(self):
        return self.is_mori() and envs.SGLANG_MORI_EP_V2.get()

    def is_megamoe(self):
        return self == MoeA2ABackend.MEGAMOE

    def is_deepep_v2(self):
        return self == MoeA2ABackend.DEEPEP_V2

    def is_pplx(self):
        return self == MoeA2ABackend.PPLX

    def is_flashinfer_megamoe(self):
        return self == MoeA2ABackend.FLASHINFER_MEGAMOE

    def runs_persistent_kernel(self) -> bool:
        # The MoE kernel keeps its whole grid resident and syncs across ranks in
        # kernel, so it must not overlap a collective issued on another stream.
        return self.is_megamoe() or self.is_flashinfer_megamoe()

    def is_customized(self):
        return self == MoeA2ABackend.CUSTOMIZED

    def is_mscclpp(self):
        return self == MoeA2ABackend.MSCCLPP

    def is_deepep_class(self) -> bool:
        """Whether A2A combine occurs inside a DeepEP-family dispatcher."""
        return (
            self.is_deepep()
            or self.is_deepep_v2()
            or self.is_mooncake()
            or self.is_mori()
            or self.is_pplx()
        )

    def is_ep_a2a(self) -> bool:
        return self in (
            MoeA2ABackend.MEGAMOE,
            MoeA2ABackend.FLASHINFER_MEGAMOE,
            MoeA2ABackend.DEEPEP,
            MoeA2ABackend.ASCEND_OPS,
            MoeA2ABackend.MOONCAKE,
            MoeA2ABackend.ASCEND_FUSEEP,
            MoeA2ABackend.MORI,
        )

    def supports_aiter(self) -> bool:
        return self in (
            MoeA2ABackend.NONE,
            MoeA2ABackend.DEEPEP,
            MoeA2ABackend.MOONCAKE,
            MoeA2ABackend.NIXL,
            MoeA2ABackend.MORI,
        )


@dataclass
class AscendOpsConfig:
    """Configuration for the ``ascend_ops`` MoE A2A backend.

    Selects the prefill and decode execution paths:
    - ``prefill``: ``allgather`` (TP AllGather -> local compute -> TP ReduceScatter)
      or ``alltoallv`` (TP AllToAllv -> compute -> TP AllToAllv).
    - ``decode``: ``low_latency`` (EP MC2 dispatch_v2 -> gmm -> activation ->
      gmm -> combine_v2).
    - Either phase can select ``fused_op`` (MegaMoE dispatch, FFN and combine).
    - ``ll_dispatch_alg`` / ``ll_combine_alg``: the ``comm_alg`` handed to the
      MC2 dispatch/combine ops of the ``low_latency`` path. The defaults are the
      ones recommended by the operator owners (full-mesh dispatch, default
      combine).
    """

    PREFILL_CHOICES = ("allgather", "alltoallv", "fused_op")
    DECODE_CHOICES = ("low_latency", "fused_op")

    prefill: str = "alltoallv"
    decode: str = "low_latency"
    ll_dispatch_alg: str = "fullmesh_v1"
    ll_combine_alg: str = ""

    def __post_init__(self) -> None:
        if self.prefill not in self.PREFILL_CHOICES:
            raise ValueError(
                f"invalid moe-ascend-ops-config prefill mode {self.prefill!r}; "
                f"expected one of {self.PREFILL_CHOICES}"
            )
        if self.decode not in self.DECODE_CHOICES:
            raise ValueError(
                f"invalid moe-ascend-ops-config decode mode {self.decode!r}; "
                f"expected one of {self.DECODE_CHOICES}"
            )

    @property
    def uses_fused_op(self) -> bool:
        return "fused_op" in (self.prefill, self.decode)

    @classmethod
    def from_json_str(cls, s: Optional[str]) -> AscendOpsConfig:
        """Parse ``--moe-ascend-ops-config`` JSON into a validated config.

        ``None`` or an empty string returns the defaults. Unknown keys or an
        invalid mode raise ``ValueError``.
        """
        if s is None or not s.strip():
            return cls()
        try:
            data = json.loads(s)
        except json.JSONDecodeError as exc:
            raise ValueError(f"moe-ascend-ops-config is not valid JSON: {s!r}") from exc
        if not isinstance(data, dict):
            raise ValueError(
                f"moe-ascend-ops-config must be a JSON object, got {type(data).__name__}"
            )
        unknown = set(data) - {
            "prefill",
            "decode",
            "ll_dispatch_alg",
            "ll_combine_alg",
        }
        if unknown:
            raise ValueError(
                f"moe-ascend-ops-config has unknown keys {sorted(unknown)}; "
                "only 'prefill', 'decode', 'll_dispatch_alg' and "
                "'ll_combine_alg' are supported"
            )
        return cls(
            prefill=data.get("prefill", cls.prefill),
            decode=data.get("decode", cls.decode),
            ll_dispatch_alg=data.get("ll_dispatch_alg", cls.ll_dispatch_alg),
            ll_combine_alg=data.get("ll_combine_alg", cls.ll_combine_alg),
        )


class _MoeRunnerBackendPredicates:
    value: str

    def is_auto(self):
        return self.value == MoeRunnerBackend.AUTO.value

    def is_hpc_ops(self):
        return self.value == MoeRunnerBackend.HPC_OPS.value

    def is_deep_gemm(self):
        return self.value == MoeRunnerBackend.DEEP_GEMM.value

    def is_triton(self):
        return self.value == MoeRunnerBackend.TRITON.value

    def is_ascend(self):
        return self.value == MoeRunnerBackend.ASCEND.value

    def is_mlu(self):
        return self.value == MoeRunnerBackend.MLU.value

    def is_flashinfer_trtllm(self):
        # experimental_sgl_trtllm shares the TRT-LLM FP8 kernels + layout, so it inherits
        # trtllm weight-prep here; divergent sites check is_experimental_sgl_trtllm() first.
        return self.value in (
            MoeRunnerBackend.FLASHINFER_TRTLLM.value,
            MoeRunnerBackend.EXPERIMENTAL_SGL_TRTLLM.value,
        )

    def is_experimental_sgl_trtllm(self):
        return self.value == MoeRunnerBackend.EXPERIMENTAL_SGL_TRTLLM.value

    def is_flashinfer_trtllm_routed(self):
        return self.value == MoeRunnerBackend.FLASHINFER_TRTLLM_ROUTED.value

    def is_flashinfer_cutlass(self):
        return self.value == MoeRunnerBackend.FLASHINFER_CUTLASS.value

    def is_flashinfer_cutedsl(self):
        return self.value == MoeRunnerBackend.FLASHINFER_CUTEDSL.value

    def is_flashinfer_batch_invariant(self):
        return self.value == MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT.value

    def is_flashinfer_megamoe(self):
        return self.value == MoeRunnerBackend.FLASHINFER_MEGAMOE.value

    def is_flashinfer_prims_ts(self):
        return self.value == MoeRunnerBackend.FLASHINFER_PRIMS_TS.value

    def is_flashinfer_mxfp4(self):
        return self.value == MoeRunnerBackend.FLASHINFER_MXFP4.value

    def is_cutlass(self):
        return self.value == MoeRunnerBackend.CUTLASS.value

    def is_marlin(self):
        # experimental_sgl_marlin shares the marlin weight repack, quant-method
        # selection, and base fused path; divergent sites (the LoRA MoE dispatch)
        # check is_experimental_sgl_marlin() first.
        return self.value in (
            MoeRunnerBackend.MARLIN.value,
            MoeRunnerBackend.EXPERIMENTAL_SGL_MARLIN.value,
        )

    def is_experimental_sgl_marlin(self):
        return self.value == MoeRunnerBackend.EXPERIMENTAL_SGL_MARLIN.value

    def is_lora(self):
        return self.value in (
            MoeRunnerBackend.LORA_CUTEDSL.value,
            MoeRunnerBackend.LORA_TRITON.value,
            MoeRunnerBackend.LORA_MARLIN.value,
        )

    def is_lora_marlin(self):
        return self.value == MoeRunnerBackend.LORA_MARLIN.value

    def is_humming(self):
        return self.value == MoeRunnerBackend.HUMMING.value

    def is_aiter(self):
        return self.value == MoeRunnerBackend.AITER.value

    def is_intel_xpu(self):
        return self.value == MoeRunnerBackend.INTEL_XPU.value

    def is_gluon(self):
        return self.value == MoeRunnerBackend.GLUON.value


class MoeRunnerBackend(_MoeRunnerBackendPredicates, Enum):
    AUTO = "auto"
    DEEP_GEMM = "deep_gemm"
    TRITON = "triton"
    ASCEND = "ascend"
    MLU = "mlu"
    FLASHINFER_TRTLLM = "flashinfer_trtllm"
    EXPERIMENTAL_SGL_TRTLLM = "experimental_sgl_trtllm"
    FLASHINFER_TRTLLM_ROUTED = "flashinfer_trtllm_routed"
    FLASHINFER_CUTLASS = "flashinfer_cutlass"
    FLASHINFER_MXFP4 = "flashinfer_mxfp4"
    FLASHINFER_CUTEDSL = "flashinfer_cutedsl"
    FLASHINFER_BATCH_INVARIANT = "flashinfer_batch_invariant"
    FLASHINFER_MEGAMOE = "flashinfer_megamoe"
    FLASHINFER_PRIMS_TS = "flashinfer_prims_ts"
    CUTLASS = "cutlass"
    MARLIN = "marlin"
    HUMMING = "humming"
    EXPERIMENTAL_SGL_MARLIN = "experimental_sgl_marlin"
    LORA_CUTEDSL = "lora_cutedsl"
    LORA_TRITON = "lora_triton"
    LORA_MARLIN = "lora_marlin"
    AITER = "aiter"
    HPC_OPS = "hpc_ops"
    INTEL_XPU = "intel_xpu"
    GLUON = "gluon"


@dataclass(frozen=True)
class RegisteredMoeRunnerBackend(_MoeRunnerBackendPredicates):
    """Identifier for an MoE runner backend supplied by an extension."""

    value: str


MoeRunnerBackendLike = MoeRunnerBackend | RegisteredMoeRunnerBackend
_REGISTERED_MOE_RUNNER_BACKEND_NAMES: set[str] = set()


def register_moe_runner_backend_name(name: str) -> None:
    """Register a backend name supplied by an out-of-tree extension."""

    if not name:
        raise ValueError("MoE runner backend name must not be empty")
    try:
        MoeRunnerBackend(name)
    except ValueError:
        _REGISTERED_MOE_RUNNER_BACKEND_NAMES.add(name)
    else:
        raise ValueError(f"MoE runner backend {name!r} is already built in")


def resolve_moe_runner_backend(
    backend: str | MoeRunnerBackendLike,
) -> MoeRunnerBackendLike:
    """Resolve a built-in or registered backend identifier."""

    if isinstance(backend, (MoeRunnerBackend, RegisteredMoeRunnerBackend)):
        return backend
    try:
        return MoeRunnerBackend(backend)
    except ValueError:
        if backend in _REGISTERED_MOE_RUNNER_BACKEND_NAMES:
            return RegisteredMoeRunnerBackend(backend)
        raise ValueError(
            f"MoE runner backend {backend!r} is neither built in nor registered"
        ) from None


class DeepEPv2Fp8ScaleFormat(NamedTuple):
    """DeepGEMM FP8 activation-scale layout expected from DeepEP v2."""

    tma_aligned: bool
    ue8m0: bool


class DeepEPMode(Enum):
    NORMAL = "normal"
    LOW_LATENCY = "low_latency"
    AUTO = "auto"

    def enable_normal(self) -> bool:
        return self in [DeepEPMode.NORMAL, DeepEPMode.AUTO]

    def enable_low_latency(self) -> bool:
        return self in [DeepEPMode.LOW_LATENCY, DeepEPMode.AUTO]

    def resolve(self, is_extend_in_batch: bool) -> DeepEPMode:
        if self != DeepEPMode.AUTO:
            return self

        if is_extend_in_batch:
            return DeepEPMode.NORMAL
        else:
            return DeepEPMode.LOW_LATENCY

    def is_normal(self) -> bool:
        return self == DeepEPMode.NORMAL

    def is_low_latency(self) -> bool:
        return self == DeepEPMode.LOW_LATENCY

    def is_auto(self) -> bool:
        return self == DeepEPMode.AUTO


class MSCCLPPMode(Enum):
    """MSCCL++ EP transport mode."""

    LATENCY = "latency"
    THROUGHPUT = "throughput"

    def is_latency(self) -> bool:
        return self == MSCCLPPMode.LATENCY

    def is_throughput(self) -> bool:
        return self == MSCCLPPMode.THROUGHPUT


class MSCCLPPEPLayout(str, Enum):
    """MSCCL++ EP dispatch layout."""

    RANK_MAJOR = "rank_major"
    EXPERT_MAJOR = "expert_major"
    TOKEN_MAJOR = "token_major"


class DispatcherOutputDtype(Enum):
    """
    Describes the dispatch output data type for DeepEP.

    - BF16: dispatch hidden states in bf16
    - FP8: dispatch hidden states in fp8
    - INT8: dispatch hidden states in int8
    - UINT8: dispatch hidden states in uint8 (mxfp4, SAIL only)
    - NVFP4: dispatch hidden states in nvfp4
    - MXFP4: dispatch hidden states in mxfp4 (fp4_e2m1 + e8m0 block scale)
    - MXFP8: dispatch hidden states in mxfp8 (fp8_e4m3 + e8m0 block scale)
    """

    BF16 = "bf16"
    FP8 = "fp8"
    INT8 = "int8"
    UINT8 = "uint8"
    NVFP4 = "nvfp4"
    MXFP4 = "mxfp4"
    MXFP8 = "mxfp8"


class FlashinferA2ADispatchType(Enum):
    BF16 = "bf16"
    NVFP4 = "nvfp4"
    MXFP8 = "mxfp8"


def get_flashinfer_a2a_dispatch_type() -> FlashinferA2ADispatchType:
    dispatch_type = get_exec().moe.flashinfer_a2a_dispatch_type

    if dispatch_type is None:
        if envs.SGLANG_MOE_NVFP4_DISPATCH.is_set():
            return (
                FlashinferA2ADispatchType.NVFP4
                if envs.SGLANG_MOE_NVFP4_DISPATCH.get()
                else FlashinferA2ADispatchType.BF16
            )
        return FlashinferA2ADispatchType.BF16

    if dispatch_type != "auto":
        return FlashinferA2ADispatchType(dispatch_type)

    raise RuntimeError(
        "flashinfer_a2a_dispatch_type='auto' reached the published runtime "
        "configuration; ServerArgs must resolve it before publication"
    )


def get_deepep_output_dtype(self) -> DispatcherOutputDtype:
    """
    Automatically choose the dispatch output dtype for DeepEP.

    The decision follows several checks in priority order:
    0. Parse server argument.
    1. Parse deprecated environment variables.
    2. If quant_config contains input_global_scale → NVFP4 path.
    3. Parse a mode-specific dtype from quant_config.
    4. Parse a generic dtype from quant_config.
    5. If flashinfer_cutedsl or is_cutlass backend is active → BF16 (it quantizes hidden_states internally).
    6. Otherwise default for NPU → BF16 (the default for NPU).
    7. Otherwise → FP8 (the default for most models like DeepSeek-V3).
    """

    # 0. Parse server argument.
    server_args = get_server_args()
    if server_args and get_exec().moe.deepep_dispatcher_output_dtype != "auto":
        return DispatcherOutputDtype(get_exec().moe.deepep_dispatcher_output_dtype)

    # 1. Parse deprecated environment variables.
    if envs.SGLANG_DEEPEP_BF16_DISPATCH.get():
        logger.warning_once(
            "Warning: The env variable SGLANG_DEEPEP_BF16_DISPATCH deprecated "
            "and will be removed in future releases. Please use a new "
            "`--deepep-dispatcher-output-dtype bf16` argument instead."
        )
        return DispatcherOutputDtype.BF16

    # 2. NVFP4 is detected inside dispatch_a / _dispatch_core via quant_config; no need to infer here.
    if self.quant_config is not None:
        input_global_scale = self.quant_config.get("input_global_scale", None)
        if input_global_scale is not None:
            return DispatcherOutputDtype.NVFP4

        # 3. Some MoE kernels require different wire formats for prefill and
        # decode. Prefer a mode-specific override when the dispatcher exposes
        # its concrete mode (normal or low_latency).
        dispatch_mode = getattr(self, "dispatch_mode", None)
        if dispatch_mode is not None:
            mode_dispatcher_output_dtype = self.quant_config.get(
                f"{dispatch_mode.value}_dispatcher_output_dtype", None
            )
            if mode_dispatcher_output_dtype is not None:
                return DispatcherOutputDtype(mode_dispatcher_output_dtype)

        # 4. Parse quant config to determine the output dtype of dispatcher
        dispatcher_output_dtype = self.quant_config.get("dispatcher_output_dtype", None)
        if dispatcher_output_dtype is not None:
            return DispatcherOutputDtype(dispatcher_output_dtype)

    backend = self.runner_backend
    if backend is not None and (
        backend.is_flashinfer_cutedsl() or backend.is_cutlass() or backend.is_humming()
    ):
        return DispatcherOutputDtype.BF16

    # 6. Default on NPU → BF16
    if _is_npu:
        return DispatcherOutputDtype.BF16

    # 7. Default → FP8
    return DispatcherOutputDtype.FP8


def get_deepep_v2_dispatcher_output_dtype(
    experts_are_fp8: bool,
) -> DispatcherOutputDtype:
    """Match the dispatch dtype to the expert weights consumed by DeepGEMM."""
    required = (
        DispatcherOutputDtype.FP8 if experts_are_fp8 else DispatcherOutputDtype.BF16
    )
    requested = get_exec().moe.deepep_dispatcher_output_dtype
    if requested != "auto" and DispatcherOutputDtype(requested) is not required:
        raise ValueError(
            f"--deepep-dispatcher-output-dtype {requested} contradicts this "
            f"checkpoint: --moe-a2a-backend deepep_v2 dispatches "
            f"{required.value} for "
            f"{'FP8 blockwise' if experts_are_fp8 else 'BF16'} experts. Drop "
            "the flag to let it follow the checkpoint."
        )
    return required


def get_deepep_v2_fp8_scale_format() -> DeepEPv2Fp8ScaleFormat:
    """Resolve the FP8 scale layout DeepEP v2 must pre-quantize into."""
    from sglang.srt.layers import deep_gemm_wrapper

    return DeepEPv2Fp8ScaleFormat(
        tma_aligned=(
            deep_gemm_wrapper.DEEPGEMM_NEED_TMA_ALIGNED_SCALES
            or deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
        ),
        ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
    )


# Only flashinfer_megamoe is special-cased: its global-expert-id dispatch
# assumes quantized layers, which draft (MTP/NextN) layers typically are not.
# DeepGEMM megamoe (a2a "megamoe") falls back per-layer when its weights
# are not prepared, so drafts can inherit it. A quantized draft that wants
# flashinfer_megamoe must set the --speculative-moe-* flags explicitly.
def _default_speculative_a2a_backend(
    target_a2a_backend: MoeA2ABackend,
) -> MoeA2ABackend:
    if target_a2a_backend.is_flashinfer_megamoe():
        return MoeA2ABackend.NONE
    return target_a2a_backend


def _default_speculative_moe_runner_backend(
    target_runner_backend: MoeRunnerBackendLike,
) -> MoeRunnerBackendLike:
    if target_runner_backend.is_flashinfer_megamoe():
        return MoeRunnerBackend.FLASHINFER_TRTLLM
    return target_runner_backend


def _validate_mscclpp_ep_spanning(a2a_backend: MoeA2ABackend) -> None:
    if not a2a_backend.is_mscclpp():
        return

    parallel = get_parallel()
    if parallel.moe_ep_size != parallel.tp_size:
        raise ValueError(
            "MSCCL++ currently requires --ep-size to equal --tp-size because "
            "the SGLang dispatcher uses the tensor-parallel process group for "
            f"A2A communication. Got --ep-size {parallel.moe_ep_size} and "
            f"--tp-size {parallel.tp_size}."
        )


def initialize_moe_config():
    """Seed the MoE runtime flags from the published configuration.

    Reads the bags: `moe_a2a_backend` and its siblings are resolution's
    answers, and the record carries the operator's input. Called once per
    process after publish
    (scheduler init, the benchmark work functions).
    """
    exec_moe = get_exec().moe
    overlap = get_exec().overlap
    moe = get_flags().moe
    moe.a2a_backend = MoeA2ABackend(exec_moe.moe_a2a_backend)
    moe.runner_backend = resolve_moe_runner_backend(exec_moe.moe_runner_backend)
    moe.runner_backend_explicit = bool(exec_moe._moe_runner_backend_explicitly_set)
    moe.deepep_mode = DeepEPMode(exec_moe.deepep_mode)
    moe.mscclpp_mode = MSCCLPPMode(exec_moe.mscclpp_mode)
    moe.mscclpp_ep_layout = MSCCLPPEPLayout(exec_moe.mscclpp_ep_layout)
    _validate_mscclpp_ep_spanning(moe.a2a_backend)
    if moe.a2a_backend.is_mscclpp():
        if overlap.enable_two_batch_overlap or overlap.enable_single_batch_overlap:
            raise ValueError(
                "MSCCL++ MoE does not support TBO/SBO overlap. Disable "
                "--enable-two-batch-overlap and --enable-single-batch-overlap "
                "when using --moe-a2a-backend mscclpp."
            )
        mscclpp_supported_configs = (
            (
                MSCCLPPMode.LATENCY,
                MSCCLPPEPLayout.RANK_MAJOR,
                MoeRunnerBackend.FLASHINFER_CUTLASS,
            ),
            (
                MSCCLPPMode.LATENCY,
                MSCCLPPEPLayout.EXPERT_MAJOR,
                MoeRunnerBackend.TRITON,
            ),
        )
        if (
            moe.mscclpp_mode,
            moe.mscclpp_ep_layout,
            moe.runner_backend,
        ) not in mscclpp_supported_configs:
            raise ValueError(
                "MSCCL++ requires --mscclpp-mode latency with either "
                f"--mscclpp-ep-layout rank_major --moe-runner-backend flashinfer_cutlass "
                f"or --mscclpp-ep-layout expert_major --moe-runner-backend triton. "
                f"Got --mscclpp-mode {moe.mscclpp_mode.value}, "
                f"--mscclpp-ep-layout {moe.mscclpp_ep_layout.value}, "
                f"--moe-runner-backend {moe.runner_backend.value}."
            )
    moe.deepep_config = exec_moe.deepep_config or ""
    moe.moe_ascend_ops_config = AscendOpsConfig.from_json_str(
        exec_moe.moe_ascend_ops_config
    )
    moe.tbo_enabled = overlap.enable_two_batch_overlap
    moe.sbo_enabled = overlap.enable_single_batch_overlap
    if moe.sbo_enabled and is_cuda():
        if torch.cuda.get_device_capability()[0] == 9:
            raise ValueError(
                "SBO (single batch overlap) is not supported on SM90 GPUs with latest sgl-deep-gemm wheel. Please try removing --enable-single-batch-overlap argument."
            )
    moe.tbo_token_distribution_threshold = overlap.tbo_token_distribution_threshold
    moe.disable_fp4_allgather = exec_moe.disable_flashinfer_cutlass_moe_fp4_allgather


class MoeBackends(msgspec.Struct, frozen=True, kw_only=True):
    """The MoE choices of one model: what its layers are built and run with.

    The scheduler resolves one per model role (``ModelExecutionConfig``); the
    ``get_model().moe_backends`` leaf carries the current one, and the
    accessors below read it.
    """

    runner_backend: MoeRunnerBackendLike
    # Whether the user passed this runner for this model.
    runner_backend_explicit: bool = False
    a2a_backend: MoeA2ABackend
    disable_fp4_allgather: bool = False
    # Construction-time choices: layers built under this value keep them.
    # Whether the model is a speculative draft.
    is_draft: bool = False
    # Draft MoE layers use a one-sided all-to-all workspace of their own.
    speculative_context: bool = False
    boundary_reduction: Optional[str] = None
    enable_w4a4_mxfp4_megamoe: bool = False
    has_nvfp4_routed_experts: bool = False


def moe_backends_from_flags() -> MoeBackends:
    """The process's MoE choices as ``initialize_moe_config`` seeded them: the
    served model's, and the defaults when MoE was never configured."""
    moe = get_flags().moe
    if moe.runner_backend is None:
        moe.runner_backend = MoeRunnerBackend.AUTO
    if moe.a2a_backend is None:
        moe.a2a_backend = MoeA2ABackend.NONE
    exec_published = get_context().is_config_namespace_published("exec")
    return MoeBackends(
        runner_backend=moe.runner_backend,
        runner_backend_explicit=moe.runner_backend_explicit,
        a2a_backend=moe.a2a_backend,
        disable_fp4_allgather=bool(moe.disable_fp4_allgather),
        boundary_reduction=(
            get_exec().comm.boundary_reduction if exec_published else None
        ),
        enable_w4a4_mxfp4_megamoe=bool(
            exec_published and get_exec().moe.enable_w4a4_mxfp4_megamoe
        ),
    )


def draft_moe_backends(
    base: MoeBackends, *, own_runner: bool, own_a2a: bool
) -> MoeBackends:
    """``base`` with the draft's own runner and/or all-to-all backend in place.

    The draft's own choices are ``--speculative-moe-runner-backend`` /
    ``--speculative-moe-a2a-backend`` (or the target's, by default). Its
    all-to-all comes with FP4 allgather off: draft MoE layers are unquantized.
    """
    view = base
    if own_runner:
        runner, explicit = draft_own_moe_runner_backend(base.runner_backend)
        view = msgspec.structs.replace(
            view, runner_backend=runner, runner_backend_explicit=explicit
        )
    if own_a2a:
        view = msgspec.structs.replace(
            view,
            a2a_backend=draft_own_moe_a2a_backend(base.a2a_backend),
            disable_fp4_allgather=True,
            speculative_context=True,
        )
    return view


def draft_own_moe_runner_backend(
    target_runner_backend: MoeRunnerBackendLike,
) -> tuple[MoeRunnerBackendLike, bool]:
    """The draft's own MoE runner, and whether the user passed it:
    ``--speculative-moe-runner-backend``, else the target's (a
    flashinfer_megamoe target's draft defaults to flashinfer_trtllm)."""
    spec = get_spec()
    runner = (
        resolve_moe_runner_backend(spec.speculative_moe_runner_backend)
        if spec.speculative_moe_runner_backend is not None
        else _default_speculative_moe_runner_backend(target_runner_backend)
    )
    return runner, bool(spec._speculative_moe_runner_backend_explicitly_set)


def draft_own_moe_a2a_backend(target_a2a_backend: MoeA2ABackend) -> MoeA2ABackend:
    """The draft's own all-to-all backend: ``--speculative-moe-a2a-backend``,
    else the target's (none for a flashinfer_megamoe target)."""
    spec = get_spec()
    if spec.speculative_moe_a2a_backend is not None:
        return MoeA2ABackend(spec.speculative_moe_a2a_backend)
    return _default_speculative_a2a_backend(target_a2a_backend)


def draft_build_moe_backends(base: MoeBackends) -> MoeBackends:
    """``base`` with a draft's construction-time choices: it is a draft, its
    boundaries reduce by ``--speculative-boundary-reduction``, and its MegaMoE
    MMA type is ``--speculative-enable-w4a4-mxfp4-megamoe`` when set."""
    spec = get_spec()
    draft_w4a4 = spec.speculative_enable_w4a4_mxfp4_megamoe
    return msgspec.structs.replace(
        base,
        is_draft=True,
        boundary_reduction=spec.speculative_boundary_reduction,
        enable_w4a4_mxfp4_megamoe=(
            base.enable_w4a4_mxfp4_megamoe if draft_w4a4 is None else draft_w4a4
        ),
    )


def _unscoped_model_value(name: str) -> RuntimeError:
    return RuntimeError(
        f"{name} is read outside any model scope. This process installed its "
        "models' execution configs, so code that works on a model runs in "
        "ModelRunner.model_context(), model_role_scope() or draft_model_scope()."
    )


def bound_moe_backends() -> Optional[MoeBackends]:
    """The current model's MoE choices; None in a process that resolved no
    execution configs (tests and tools), where the process-wide values apply."""
    if not get_context().is_config_namespace_published("model"):
        return None
    bound = get_model().moe_backends
    if bound is None and model_execution_configs_installed():
        raise _unscoped_model_value("The MoE runner and all-to-all choice")
    return bound


def current_moe_backends() -> MoeBackends:
    """The MoE choices of the model being built or executed."""
    bound = bound_moe_backends()
    return bound if bound is not None else moe_backends_from_flags()


# The accessors read single fields and build nothing, so compiled code can
# call them.
def get_moe_a2a_backend() -> MoeA2ABackend:
    bound = bound_moe_backends()
    if bound is not None:
        return bound.a2a_backend
    moe = get_flags().moe
    if moe.a2a_backend is None:
        moe.a2a_backend = MoeA2ABackend.NONE
    return moe.a2a_backend


def is_draft_moe_model() -> bool:
    """Whether the model being built is a speculative draft."""
    bound = bound_moe_backends()
    return False if bound is None else bound.is_draft


def uses_speculative_a2a_workspace() -> bool:
    """Whether the model being built uses the draft's own all-to-all workspace."""
    bound = bound_moe_backends()
    return False if bound is None else bound.speculative_context


def is_w4a4_mxfp4_megamoe_enabled() -> bool:
    """Whether the model being built runs MegaMoE with the W4A4 MXFP4 MMA."""
    bound = bound_moe_backends()
    if bound is None:
        return get_exec().moe.enable_w4a4_mxfp4_megamoe
    return bound.enable_w4a4_mxfp4_megamoe


def get_moe_runner_backend() -> MoeRunnerBackendLike:
    bound = bound_moe_backends()
    if bound is not None:
        return bound.runner_backend
    moe = get_flags().moe
    if moe.runner_backend is None:
        moe.runner_backend = MoeRunnerBackend.AUTO
    return moe.runner_backend


def is_moe_runner_backend_explicit(backend: MoeRunnerBackendLike) -> bool:
    """Whether the user passed ``backend`` for the model whose layers are being
    built. A draft's layers count only if the draft's own runner (passed, or the
    target's it inherits) is ``backend``: a DFlash draft is built with the
    target's runner, which the user may not have picked for the draft."""
    if is_draft_moe_model():
        runner, explicit = draft_own_moe_runner_backend(
            moe_backends_from_flags().runner_backend
        )
        return explicit and runner == backend
    bound = bound_moe_backends()
    return (
        get_flags().moe.runner_backend_explicit
        if bound is None
        else bound.runner_backend_explicit
    )


def current_shared_experts() -> SharedExpertsConfig:
    """The shared-expert layout of the model being built or executed. A process
    that resolved no execution configs (tests and tools) sees only the startup
    intent."""
    bound = get_model().shared_experts
    if bound is not None:
        return bound
    if model_execution_configs_installed():
        raise _unscoped_model_value("The shared-expert layout")
    return default_shared_experts_config(get_exec().moe)


def is_shared_experts_fusion_disabled() -> bool:
    return current_shared_experts().fusion_disabled


def get_num_fused_shared_experts() -> int:
    return current_shared_experts().num_fused_shared_experts


def shared_experts_fusion_reads_quant_config(model_class) -> bool:
    """Whether resolving ``model_class``'s layout asks its fusion gate, the only
    reader of the quant config; a class without the gate needs none built."""
    return (
        not get_exec().moe.disable_shared_experts_fusion
        and getattr(model_class, "shared_experts_fusion_disable_reason", None)
        is not None
    )


def resolve_shared_experts_config(
    model_class, hf_config, quant_config
) -> SharedExpertsConfig:
    """Resolve the model's shared-expert layout before construction.
    Class hooks decide fusion, layer-appended columns and per-layer exceptions;
    ``quant_config`` is read only by a fusion gate that needs it."""
    disabled = get_exec().moe.disable_shared_experts_fusion
    if get_platform().is_sail and not disabled:
        from sglang.srt.hardware_backend.sail.moe.mega_moe_sm80 import (
            requires_separate_shared_experts,
        )

        disabled = requires_separate_shared_experts(quant_config)
    gate = getattr(model_class, "shared_experts_fusion_disable_reason", None)
    if not disabled:
        reason = gate(hf_config, quant_config) if gate is not None else None
        if reason:
            log_info_on_rank0(
                logger, f"{reason} Shared experts fusion optimization is disabled."
            )
            disabled = True
    count_fusable = getattr(model_class, "num_fusable_shared_experts", None)
    if disabled or gate is None or count_fusable is None:
        num_fused = 0
    else:
        num_fused = count_fusable(hf_config)
    appended_by_layer = bool(
        getattr(model_class, "shared_experts_appended_by_layer", False)
    )
    unfused_layers_of = getattr(model_class, "shared_experts_unfused_layers", None)
    unfused_layers = (
        frozenset(unfused_layers_of(hf_config))
        if num_fused > 0 and unfused_layers_of is not None
        else frozenset()
    )
    striped_of = getattr(model_class, "shared_experts_striped_ep_slots", None)
    striped = bool(
        num_fused > 0
        and get_parallel().moe_ep_size > 1
        and striped_of is not None
        and striped_of(hf_config)
    )
    return SharedExpertsConfig(
        fusion_disabled=disabled,
        num_fused_shared_experts=num_fused,
        striped_ep_slots=striped,
        use_waterfill=(
            num_fused > 0 and not appended_by_layer and get_exec().moe.enable_waterfill
        ),
        appended_by_layer=appended_by_layer,
        unfused_layers=unfused_layers,
    )


def get_deepep_mode() -> DeepEPMode:
    moe = get_flags().moe
    if moe.deepep_mode is None:
        logger.warning("DEEPEP_MODE is not initialized, using auto mode")
        moe.deepep_mode = DeepEPMode.AUTO
    return moe.deepep_mode


def get_mscclpp_mode() -> MSCCLPPMode:
    moe = get_flags().moe
    if moe.mscclpp_mode is None:
        logger.warning("MSCCLPP_MODE is not initialized, using latency mode")
        moe.mscclpp_mode = MSCCLPPMode.LATENCY
    return moe.mscclpp_mode


def get_mscclpp_ep_layout() -> MSCCLPPEPLayout:
    moe = get_flags().moe
    if moe.mscclpp_ep_layout is None:
        logger.warning(
            "MSCCLPP_EP_LAYOUT is not initialized, using expert-major layout"
        )
        moe.mscclpp_ep_layout = MSCCLPPEPLayout.EXPERT_MAJOR
    return moe.mscclpp_ep_layout


def get_mscclpp_format_name() -> str:
    """Return the registered permutation format for the active mode and layout."""
    return f"mscclpp_{get_mscclpp_mode().value}_{get_mscclpp_ep_layout().value}"


def get_deepep_config() -> str:
    moe = get_flags().moe
    if moe.deepep_config is None:
        logger.warning("DEEPEP_CONFIG is not initialized, using default config")
        moe.deepep_config = ""
    return moe.deepep_config


def get_moe_ascend_ops_config() -> AscendOpsConfig:
    """Return the validated ``ascend_ops`` configuration for the active scope."""
    moe = get_flags().moe
    if moe.moe_ascend_ops_config is None:
        moe.moe_ascend_ops_config = AscendOpsConfig()
    return moe.moe_ascend_ops_config


def is_tbo_enabled() -> bool:
    moe = get_flags().moe
    if moe.tbo_enabled is None:
        moe.tbo_enabled = False
    return moe.tbo_enabled


def is_sbo_enabled() -> bool:
    moe = get_flags().moe
    if moe.sbo_enabled is None:
        moe.sbo_enabled = False
    return moe.sbo_enabled


def is_deepep_class_backend() -> bool:
    """Whether the current model's A2A backend is DeepEP-family; a module that
    kept its backend at construction asks it directly (``is_deepep_class()``)."""
    return get_moe_a2a_backend().is_deepep_class()


def uses_per_rank_fused_shared_slots() -> bool:
    """Check whether fused shared experts use per-rank physical slots.

    ascend_fuseep is deliberately absent: its fused dispatch (forward_fuseep ->
    aclnnFusedDeepMoe) has no per-rank shared-slot layout, so it must not be
    sized like DeepEP-family expert blocks.
    """
    b = get_moe_a2a_backend()
    return is_deepep_class_backend() or b.is_megamoe() or b.is_ascend_ops()


def uses_striped_fused_shared_slots(num_shared: int) -> bool:
    """Whether the fused shared experts are striped over the EP ranks (see
    SharedExpertsConfig.striped_ep_slots): ids num_routed + ep_rank, one replica per rank."""
    return (
        num_shared > 0
        and current_shared_experts().striped_ep_slots
        and get_parallel().moe_ep_size > 1
    )


def has_per_rank_fused_shared_slots(num_shared: int) -> bool:
    """Whether the backend gives each rank its own fused shared-expert slots."""
    return num_shared > 0 and uses_per_rank_fused_shared_slots()


def get_tbo_token_distribution_threshold() -> float:
    moe = get_flags().moe
    if moe.tbo_token_distribution_threshold is None:
        logger.warning(
            "TBO_TOKEN_DISTRIBUTION_THRESHOLD is not initialized, using 0.48"
        )
        moe.tbo_token_distribution_threshold = 0.48
    return moe.tbo_token_distribution_threshold


def filter_moe_weight_param_global_expert(name, x, num_local_experts):
    """
    Filter out for MoE expert parameters that requires global expert.
    """
    return (
        not getattr(x, "_sglang_require_global_experts", False)
        and x.data.ndim > 0
        and x.data.shape[0] == num_local_experts
    )


def get_local_expert_weights(block) -> list[torch.Tensor]:
    """Expert-parallel weights in parameter order, excluding routing bias and global scales."""
    return [
        x.data
        for name, x in block.experts.named_parameters()
        if name != "correction_bias"
        and filter_moe_weight_param_global_expert(
            name, x, block.experts.num_local_experts
        )
    ]


def _fp4_allgather_disabled() -> bool:
    bound = bound_moe_backends()
    if bound is not None:
        return bound.disable_fp4_allgather
    return bool(get_flags().moe.disable_fp4_allgather)


def model_config_has_nvfp4_routed_experts(
    model_config, quantization: Optional[str] = None
) -> bool:
    quant = model_config.quantization if quantization is None else quantization
    if (
        quant == "modelopt_fp4"
        or getattr(model_config, "nvfp4_moe_meta", None) is not None
    ):
        return True
    if quant == "modelopt_mixed":
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptMixedPrecisionConfig,
        )

        quant_cfg = getattr(model_config.hf_config, "quantization_config", None)
        if isinstance(quant_cfg, dict):
            return ModelOptMixedPrecisionConfig.has_nvfp4_routed_experts(
                quant_cfg, quant
            )
    return False


def _model_supports_nvfp4_fp4_allgather() -> bool:
    if get_model().quantization == "modelopt_fp4":
        return True
    bound = bound_moe_backends()
    return bound is not None and bound.has_nvfp4_routed_experts


def should_use_flashinfer_cutlass_moe_fp4_allgather():
    """
    Perform FP4 quantize before all-gather for flashinfer cutlass moe to reduce communication cost for high-throughput serving.
    """
    return (
        not _fp4_allgather_disabled()
        and get_moe_a2a_backend().is_none()
        and get_moe_runner_backend().is_flashinfer_cutlass()
        and is_dp_attention_enabled()
        # The current model's own method: a draft may be quantized differently.
        and _model_supports_nvfp4_fp4_allgather()
        and get_parallel().moe_ep_size == get_parallel().attn_dp_size
    )


def is_moe_input_scattered_across_dp_ranks() -> bool:
    """Whether sparse MoE routing runs on a DP-local token shard."""
    return (
        not get_moe_a2a_backend().is_none()
        or should_use_flashinfer_cutlass_moe_fp4_allgather()
        or get_parallel().dwdp_size > 1
    )


def should_use_dp_reduce_scatterv():
    """
    Whether the parallel configuration allows reduce_scatterv for returning an
    FFN output over attention DP (DP attention with EP), replacing the default
    all-reduce + dp_scatter path; a stage boundary also needs boundary_reduction
    rsv or rs+rsv. Only that post-expert return changes; dispatch is unchanged.

    The reduce_scatterv group is the global TP group, while its variable split
    sizes are one entry per attention-DP rank. Therefore this optimization is
    valid only when each attention-DP shard has a single rank (attention TP=1).
    Configurations with partial attention TP fall back to all-reduce + dp_scatter.
    """
    return (
        not should_use_flashinfer_cutlass_moe_fp4_allgather()
        and get_moe_a2a_backend().is_none()
        and is_dp_attention_enabled()
        and get_parallel().attn_dp_size > 1
        and get_parallel().tp_size == get_parallel().attn_dp_size
        and get_parallel().moe_ep_size == get_parallel().attn_dp_size
    )


def should_skip_mlp_all_reduce() -> bool:
    """Whether dense MLP / row-parallel projections should skip their all-reduce.

    True when the decoder published ``mlp_reduce_scatter`` (postprocess will
    reduce-scatter) on ``get_forward()``.
    """
    return get_forward().mlp_reduce_scatter


def post_experts_output_is_complete(*, is_tp_path: bool) -> bool:
    """Whether the experts' output owes no sum over the MoE-TP group
    (``is_tp_path=True``) or the EP group: the combine already summed it, or each
    rank computed its own tokens in full.

    This is a property of the MoE configuration. Whether the MoE block or a later
    step runs a sum that is still owed is decided separately.
    """
    if get_parallel().dwdp_size > 1:
        return True
    if should_use_flashinfer_cutlass_moe_fp4_allgather():
        # The standard dispatcher all-gathers tokens and reduce-scatters the
        # expert outputs over _TP, which spans the whole EP group
        # (moe_ep_size == attn_dp_size), so both post-experts sums are already
        # done. An extra EP all-reduce would reduce DP-local outputs of
        # different tokens, and mismatched token counts across ranks crash or
        # hang the collective.
        return True
    a2a = get_moe_a2a_backend()
    # The flashinfer, pplx and MSCCL++ combines, and the megamoe kernel's
    # internal combine, sum each token's expert outputs back to its source rank.
    # MLU All-to-All also completes the weighted sum on the source rank.
    return (
        a2a.is_flashinfer()
        or a2a.is_pplx()
        or a2a.is_flashinfer_megamoe()
        or a2a.is_mscclpp()
        or a2a is MoeA2ABackend.MLU
    )


def should_skip_post_experts_all_reduce(*, is_tp_path: bool) -> bool:
    """Whether the MoE block should leave out its post-experts all-reduce: a later
    step runs it (fused into the next norm, or as the reduce-scatter back to the
    local tokens), or there is nothing to sum.

    Pass ``is_tp_path=True`` for the TP all-reduce, ``False`` for the EP one.
    """
    return should_skip_mlp_all_reduce() or post_experts_output_is_complete(
        is_tp_path=is_tp_path
    )


def reduce_moe_output(hidden_states: torch.Tensor) -> torch.Tensor:
    """All-reduce a MoE block's output (routed plus shared experts) over TP,
    unless a later step does it or there is nothing to sum."""
    from sglang.srt.distributed.communication_op import (
        tensor_model_parallel_all_reduce,
    )

    if get_parallel().tp_size > 1 and not should_skip_post_experts_all_reduce(
        is_tp_path=True
    ):
        return tensor_model_parallel_all_reduce(hidden_states)
    return hidden_states


def should_add_replicated_moe_output() -> bool:
    """Whether this rank adds an output every TP rank holds in full, such as a
    shared expert replicated with tp_size=1, to its MoE output.

    Call it after the MoE block's own reduction. When a later step still sums
    the output over TP, only TP rank 0 adds it, so the sum counts it once.
    """
    parallel = get_parallel()
    summed_later = should_skip_post_experts_all_reduce(
        is_tp_path=True
    ) and not post_experts_output_is_complete(is_tp_path=True)
    return not (parallel.tp_size > 1 and summed_later and parallel.tp_rank != 0)


def adds_replicated_output_to_partial() -> bool:
    """For a MoE block whose stage boundary completes its sum: whether this rank
    adds an output every TP rank holds in full, such as a shared expert
    replicated with tp_size=1, to its MoE output. While the output still owes a
    TP sum, only TP rank 0 adds it, so the sum counts it once."""
    parallel = get_parallel()
    owes_sum = parallel.tp_size > 1 and not post_experts_output_is_complete(
        is_tp_path=True
    )
    return not owes_sum or parallel.tp_rank == 0


def can_merge_post_experts_all_reduce() -> bool:
    """Whether the EP and MoE-TP reductions can collapse into one _TP all-reduce.

    True when moe_dp_size == 1: the two groups are an orthogonal decomposition
    of _TP, so reducing over each in turn equals one _TP reduction.
    """
    parallel = get_parallel()
    return (
        parallel.moe_ep_size > 1
        and parallel.moe_tp_size > 1
        and parallel.moe_dp_size == 1
    )


def post_experts_all_reduce(hidden_states: torch.Tensor) -> torch.Tensor:
    """Reduce the post-experts MoE output across the EP and MoE-TP groups.

    When both are live and mergeable, issues one _TP all-reduce instead of two
    sequential ones, which also restores the invariant the fused residual+LN path
    depends on.
    """
    parallel = get_parallel()
    return _post_experts_sum(
        hidden_states,
        reduce_ep=parallel.moe_ep_size > 1
        and not should_skip_post_experts_all_reduce(is_tp_path=False),
        reduce_tp=parallel.moe_tp_size > 1
        and not should_skip_post_experts_all_reduce(is_tp_path=True),
    )


def sum_post_experts_output(hidden_states: torch.Tensor) -> torch.Tensor:
    """Complete the sum a MoE output owes over the EP and MoE-TP groups, for the
    boundary that owns it; a path the combine already summed is left alone."""
    parallel = get_parallel()
    return _post_experts_sum(
        hidden_states,
        reduce_ep=parallel.moe_ep_size > 1
        and not post_experts_output_is_complete(is_tp_path=False),
        reduce_tp=parallel.moe_tp_size > 1
        and not post_experts_output_is_complete(is_tp_path=True),
    )


def _post_experts_sum(
    hidden_states: torch.Tensor, *, reduce_ep: bool, reduce_tp: bool
) -> torch.Tensor:
    from sglang.srt.distributed.communication_op import (
        moe_expert_parallel_all_reduce,
        moe_tensor_model_parallel_all_reduce,
        tensor_model_parallel_all_reduce,
    )

    if reduce_ep and reduce_tp and can_merge_post_experts_all_reduce():
        return tensor_model_parallel_all_reduce(hidden_states)

    if reduce_ep:
        hidden_states = moe_expert_parallel_all_reduce(hidden_states)
    if reduce_tp:
        hidden_states = moe_tensor_model_parallel_all_reduce(hidden_states)
    return hidden_states


def post_experts_reduction_group():
    """The group one all-reduce of an MoE output runs over: TP when the EP and
    MoE-TP reductions merge, otherwise EP, otherwise MoE-TP. The same group
    ``resolve_fusion_group`` builds the fused workspace on."""
    parallel = get_parallel()
    if can_merge_post_experts_all_reduce():
        return parallel.tp_group
    if parallel.moe_ep_size > 1:
        return parallel.moe_ep_group
    return parallel.moe_tp_group


def post_experts_sum_is_one_all_reduce() -> bool:
    """Whether the sum an FFN leaves out when it skips its post-experts (or
    down-projection) all-reduce is one full-precision all-reduce over the TP
    group itself, on a plain partial sum: the all-reduce a later step can run
    instead. Not when the combine already summed the output, the reduction is
    quantized, a replicated shared expert is added after it, LoRA-B runs on
    the unreduced activations, or the EP and MoE-TP sums run in two steps or
    over another group."""
    parallel = get_parallel()
    return (
        get_moe_a2a_backend().is_none()
        and not post_experts_output_is_complete(is_tp_path=True)
        and not get_exec().comm.enable_quant_communications
        and not envs.SGLANG_SHARED_EXPERT_TP1.get()
        and not get_lora().enable_lora
        # Some MoE blocks reduce EP and MoE-TP in two steps instead of merging.
        and not (parallel.moe_ep_size > 1 and parallel.moe_tp_size > 1)
        and post_experts_reduction_group() is parallel.tp_group
    )


def deferred_post_experts_all_reduce(hidden_states: torch.Tensor) -> torch.Tensor:
    """Run the post-experts reduction that was deferred to allreduce fusion.

    Called when the fused residual+LN kernel cannot service the shape.
    """
    return post_experts_reduction_group().all_reduce(hidden_states)


# The type of method in top-K routing, for use in torch custom op
# Please keep this in sync with the counterpart defined in https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/trtllm/fused_moe/runner.h
class RoutingMethodType(IntEnum):
    # Default: Softmax -> TopK
    Default = (0,)
    # Renormalize: TopK -> Softmax
    Renormalize = (1,)
    # DeepSeekV3: Sigmoid -> RoutingBiasAdd -> Top2 in group -> Top4 groups -> Top8 experts from the Top4 groups
    DeepSeekV3 = (2,)
    # Llama4: Top1 -> Sigmoid
    Llama4 = (3,)
    # Qwen3: Softmax -> TopK -> Renormalize
    RenormalizeNaive = (4,)
    # TopK only (no softmax)
    TopK = (5,)
    # SigmoidRenorm: Sigmoid -> TopK -> Renormalize
    SigmoidRenorm = (6,)
    # MiniMax2
    MiniMax2 = (7,)
    # Sigmoid: Sigmoid -> TopK (no renormalize)
    Sigmoid = (8,)
    # Unspecified
    Unspecified = 9


AITER_PADDING_SIZE = 128
TRITON_PADDING_SIZE = 128

# Row-stride padding, in bytes, applied to XPU MoE expert weights whose K dim
# lands on an L3 aliasing stride (see xpu_moe_ld_padding_elems). 64B matches
# the 32 bf16 elements used by the sgl-kernel-xpu MoE benchmark. Expressed in
# bytes because the aliasing is a property of the row's byte size, so this
# stays correct if the path ever carries a non-bf16 weight dtype.
#
# Measured on BMG: halving this to 32B still clears the aliasing but runs ~6%
# slower than not padding at all on hidden=7168 shapes (0.94x), presumably by
# misaligning the grouped GEMM's row loads. Doubling it to 128B gains nothing
# over 64B. Re-measure before changing.
XPU_MOE_LD_PADDING_BYTES = 64


def xpu_moe_ld_padding_elems(k_dim: int, itemsize: int) -> int:
    """Extra elements to add to an XPU MoE weight's row stride (leading dim).

    The Xe20 grouped GEMM walks B row-by-row over the K dim, so the row stride
    in bytes decides which L3 set each row lands in. The L3 set index is
    derived by XOR-folding address bits; when the row byte size is a multiple
    of 2048 with an odd cofactor >= 3 (K = 3072, 7168, ... in bf16) successive
    rows collapse onto a small number of sets and thrash. Padding the stride
    (without changing the logical shape) breaks the aliasing.

    Returns 0 when the shape is already well distributed, so callers can use
    this to decide whether to allocate a padded buffer at all.
    """
    row_bytes = k_dim * itemsize
    if row_bytes <= 0 or XPU_MOE_LD_PADDING_BYTES % itemsize != 0:
        return 0
    trailing_zeros = (row_bytes & -row_bytes).bit_length() - 1
    odd_cofactor = row_bytes >> trailing_zeros
    if trailing_zeros >= 11 and odd_cofactor >= 3:
        return XPU_MOE_LD_PADDING_BYTES // itemsize
    return 0


# Unit of padding - context dependent
def get_moe_padding_size(is_aiter_moe):
    if is_aiter_moe:
        return AITER_PADDING_SIZE
    else:
        return TRITON_PADDING_SIZE if envs.SGLANG_MOE_PADDING.get() else 0


def get_moe_weight_sizes(inter_dim, is_concat, is_packed, is_aiter_moe):
    """
    Calculate dimensions for MoE weight tensors.

    Args:
        inter_dim: Base intermediate dimension.
        is_concat: If True, fusions W1 (gate) and W3 (up) projections.
        is_packed: If True, uses 4-bit quantization (two FP4 elements per byte).
        is_aiter_moe: If True, applies Aiter-specific kernel padding alignment.
    """
    # w2_down_dim is the packing rank, but w13_up_dim not (of matrix to matmul)
    w13_up_dim = 2 * inter_dim if is_concat else inter_dim
    w2_down_dim = inter_dim // 2 if is_packed else inter_dim

    if is_aiter_moe:
        padding_size = get_moe_padding_size(True)
        align_aiter = lambda n: ((n + padding_size - 1) // padding_size) * padding_size
        is_padded = (w2_down_dim % padding_size) > 0
        if is_padded:
            # w2_down_dim, padding & aligned, unit: parameter dtype
            w2_down_dim = align_aiter(w2_down_dim)
        # up proj + gate fusion : 2x
        if is_concat:
            w13_up_dim = w2_down_dim * 2
        # packed
        if hasattr(torch, "float4_e2m1fn_x2") and is_packed:
            # w13_up_dim (row rank of matmul matrix) is not packing dim, *2 to recover
            w13_up_dim *= 2

    return (w13_up_dim, w2_down_dim, False if not is_aiter_moe else is_padded)


def _needs_dropped_expert_remap(
    moe_runner_config: Optional[MoeRunnerConfig],
) -> bool:
    if (
        moe_runner_config is None
        or moe_runner_config.layer is None
        or moe_runner_config.moe_ep_size > 1
    ):
        return True
    if has_forward_context():
        get_bound = get_forward_context().moe_num_token_non_padded
        if get_bound is not None and get_bound() is not None:
            return True
    return False


def route_dropped_experts_to_local(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    moe_runner_config: Optional[MoeRunnerConfig] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map -1 ids (EP-dropped, padded) to expert 0 at weight 0 for sgl-kernel-xpu."""
    if not _needs_dropped_expert_remap(moe_runner_config):
        return topk_weights, topk_ids
    dropped = topk_ids < 0
    return topk_weights.masked_fill(dropped, 0), topk_ids.masked_fill(dropped, 0)
