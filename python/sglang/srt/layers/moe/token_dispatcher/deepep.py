from __future__ import annotations

import inspect
import logging
import os
import socket
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, List, NamedTuple, Optional, Tuple, Union
from uuid import UUID

from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.dp_attention import (
    get_dp_global_num_tokens,
    get_is_extend_in_batch,
    is_dp_max_padding,
)
from sglang.srt.layers.moe.token_dispatcher.base import (
    BaseDispatcher,
    BaseDispatcherConfig,
    CombineInput,
    CombineInputFormat,
    DispatcherBaseHooks,
    DispatchOutput,
    DispatchOutputFormat,
)
from sglang.srt.layers.moe.topk import TopKOutput
from sglang.srt.layers.moe.utils import (
    DeepEPMode,
    DispatcherOutputDtype,
    get_deepep_config,
    get_deepep_output_dtype,
    is_tbo_enabled,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import (
    get_cuda_version,
    is_blackwell,
    is_flashinfer_available,
    is_hip,
    is_npu,
    is_sail,
    load_json_config,
)
from sglang.srt.utils.aiter import use_aiter

_is_npu = is_npu()
_use_zbal = _is_npu and envs.SGLANG_ZBAL_LOCAL_MEM_SIZE.get() > 0

if TYPE_CHECKING:
    from sglang.srt.batch_overlap.single_batch_overlap import CombineOverlapArgs

_deepep_import_error: Optional[BaseException] = None
try:
    if _use_zbal:
        from zbal.zbal.deepep_adaptor import Config
        from zbal.zbal_buffer import Buffer
    else:
        from deep_ep import Buffer, Config

    if not _is_npu:
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_group_quant_fp8,
        )

    use_deepep = True
except Exception as exc:
    # deep_ep's import-time host checks raise more than ImportError; defer any
    # failure to the first DeepEP use so other models still start.
    use_deepep = False
    _deepep_import_error = exc

from enum import Enum, IntEnum, auto

import torch
import torch.distributed as dist

from sglang.srt.runtime_context import get_resources

_use_aiter = use_aiter()

logger = logging.getLogger(__name__)

_NVSHMEM_QP_DEPTH_DEFAULT = 1024


def _set_nvshmem_qp_depth(num_max_dispatch_tokens_per_rank: int) -> None:
    min_qp_depth = 2 * (num_max_dispatch_tokens_per_rank + 1)
    current_qp_depth = int(
        os.environ.get("NVSHMEM_QP_DEPTH", _NVSHMEM_QP_DEPTH_DEFAULT)
    )
    os.environ["NVSHMEM_QP_DEPTH"] = str(
        max(current_qp_depth, _NVSHMEM_QP_DEPTH_DEFAULT, min_qp_depth)
    )


def _is_mnnvl_fabric_supported() -> bool:
    if not is_flashinfer_available():
        return False

    from flashinfer.comm.mnnvl import is_mnnvl_fabric_supported

    return is_mnnvl_fabric_supported(torch.cuda.current_device())


def _deepep_precompile_tp_barrier() -> None:
    # DeepEP's all-to-all operation has a much shorter timeout compared to torch.distributed,
    # so if different ranks compile at different speeds, it may quickly trigger a timeout.
    # To avoid this, we use torch.distributed's barrier during the compile stage.
    # We apply this barrier only in the compile stage to prevent extra all-reduce overhead at runtime.
    if envs.SGLANG_IN_DEEPGEMM_PRECOMPILE_STAGE.get():
        get_parallel().tp_group.barrier()


def _quantize_per_token_nvfp4(
    hidden_states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize to NVFP4 with linear E4M3 block scales and FP32 per-token scales."""
    tokens, hidden = hidden_states.shape
    device = hidden_states.device
    if tokens == 0:
        return (
            torch.empty((0, hidden // 2), dtype=torch.uint8, device=device),
            torch.empty((0, hidden // 16), dtype=torch.uint8, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
        )
    from flashinfer import SfLayout, nvfp4_quantize
    from flashinfer.quantization.nvfp4_quantization_utils import (
        nvfp4_per_token_scale_inv,
    )

    # torch.full keeps the scale on device, so CUDA graph capture stays legal.
    scale_inv = torch.full(
        (1,), nvfp4_per_token_scale_inv(None), dtype=torch.float32, device=device
    )
    x, x_scales, x_per_token_scale = nvfp4_quantize(
        hidden_states,
        scale_inv,
        sfLayout=SfLayout.layout_linear,
        per_token_activation=True,
        backend="cute-dsl",
    )
    return (
        x.view(torch.uint8).reshape(tokens, hidden // 2),
        x_scales.view(torch.uint8).reshape(tokens, hidden // 16),
        x_per_token_scale.reshape(tokens),
    )


class DeepEPPDispatchHooks(DispatcherBaseHooks):
    def __call__(self, dispatcher: BaseDispatcher):
        for hook_fun in self.hook_dict.values():
            hook_fun(dispatcher)


class DeepEPNormalDispatchOutput(NamedTuple):
    """DeepEP normal dispatch output."""

    hidden_states: torch.Tensor
    hidden_states_scale: Optional[torch.Tensor]
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    num_recv_tokens_per_expert: List[int]

    @property
    def format(self) -> DispatchOutputFormat:
        return DispatchOutputFormat.DEEPEP_NORMAL


class DeepEPLLDispatchOutput(NamedTuple):
    """DeepEP low latency dispatch output."""

    hidden_states: torch.Tensor
    hidden_states_scale: Optional[torch.Tensor]
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    masked_m: torch.Tensor
    expected_m: int
    # Per-token FP32 activation scales, [num_local_experts, capacity], for
    # per-token NVFP4 dispatch.
    per_token_scale: Optional[torch.Tensor] = None

    @property
    def format(self) -> DispatchOutputFormat:
        return DispatchOutputFormat.DEEPEP_LL


assert isinstance(DeepEPNormalDispatchOutput, DispatchOutput)
assert isinstance(DeepEPLLDispatchOutput, DispatchOutput)


class DeepEPNormalCombineInput(NamedTuple):
    """DeepEP normal combine input."""

    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor

    @property
    def format(self) -> CombineInputFormat:
        return CombineInputFormat.DEEPEP_NORMAL


class DeepEPLLCombineInput(NamedTuple):
    """DeepEP low latency combine input."""

    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor

    @property
    def format(self) -> CombineInputFormat:
        return CombineInputFormat.DEEPEP_LL


assert isinstance(DeepEPNormalCombineInput, CombineInput)
assert isinstance(DeepEPLLCombineInput, CombineInput)


class DeepEPDispatchMode(IntEnum):
    NORMAL = auto()
    LOW_LATENCY = auto()


class DeepEPBuffer:
    """Managing facade for the process-wide DeepEP comm buffer; the state
    itself lives on ``ctx.resources`` (one entry per process)."""

    @classmethod
    def _state(cls):
        from types import SimpleNamespace

        buffers = get_resources().buffers
        state = buffers.get("deepep_ep_state")
        if state is None:
            state = SimpleNamespace(
                buffer=None,
                dispatch_mode=None,
                hidden_size=None,
                num_max_dispatch_tokens_per_rank=None,
                num_experts=None,
            )
            buffers["deepep_ep_state"] = state
        return state

    @classmethod
    def mnnvl_fabric_supported(cls) -> bool:
        """Whether this platform can put the comm buffer on MNNVL fabric."""
        return _is_mnnvl_fabric_supported()

    @classmethod
    def buffer_accepts_use_fabric(cls) -> bool:
        """Whether the DeepEP build takes the ``use_fabric`` constructor kwarg."""
        # The DeepEP build we ship is keyed on the CUDA major version:
        #   cu13x -> hybrid-ep, which gates fabric behind a use_fabric kwarg, so we
        #            pass it when the device advertises fabric support.
        #   cu12x -> fzyzcjy/DeepEP, which has no use_fabric kwarg but already
        #            auto-enables fabric in C++ when supported, so we skip it:
        #            https://github.com/fzyzcjy/DeepEP/blob/814e508537c6ffc775d59f6f1b9ba43f3a65968c/csrc/deep_ep.cpp#L52
        return get_cuda_version()[0] != 12

    @classmethod
    def _configure_buffer(cls, buffer) -> None:
        """Platform hook, run once on the freshly created buffer."""

    @classmethod
    def get_deepep_buffer(
        cls,
        group: dist.ProcessGroup,
        hidden_size: int,
        param_bytes: int,
        deepep_mode: DeepEPMode,
        num_max_dispatch_tokens_per_rank: int = -1,
        num_experts: int = -1,
    ):
        state = cls._state()
        if state.buffer is not None:
            return state.buffer

        state.hidden_size = hidden_size
        state.num_max_dispatch_tokens_per_rank = num_max_dispatch_tokens_per_rank
        state.num_experts = num_experts

        # Collective: every rank reaches this together, unlike the config constructor.
        deepep_config = DeepEPConfig.get_instance()
        deepep_config.resolve_topology(
            group, hidden_size=hidden_size, enable_normal=deepep_mode.enable_normal()
        )

        num_nvl_bytes, num_rdma_bytes = 0, 0
        if deepep_mode.enable_normal():
            hidden_bytes = hidden_size * param_bytes
            normal_configs = (
                deepep_config.normal_dispatch_config
                or Buffer.get_dispatch_config(group.size()),
                deepep_config.normal_combine_config
                or Buffer.get_combine_config(group.size()),
            )
            for config in normal_configs + (deepep_config.hopper_prefill_configs or ()):
                num_nvl_bytes = max(
                    config.get_nvl_buffer_size_hint(hidden_bytes, group.size()),
                    num_nvl_bytes,
                )
                num_rdma_bytes = max(
                    config.get_rdma_buffer_size_hint(hidden_bytes, group.size()),
                    num_rdma_bytes,
                )
        if deepep_mode.enable_low_latency():
            assert num_max_dispatch_tokens_per_rank != -1
            assert num_experts != -1 and num_experts % group.size() == 0
            if not _is_npu:
                _set_nvshmem_qp_depth(num_max_dispatch_tokens_per_rank)
            num_rdma_bytes = max(
                Buffer.get_low_latency_rdma_size_hint(
                    num_max_dispatch_tokens_per_rank,
                    hidden_size,
                    group.size(),
                    num_experts,
                ),
                num_rdma_bytes,
            )

        # We should calculate num_qps_per_rank consistently with DeepEP's test script logic:
        if deepep_mode == DeepEPMode.NORMAL:
            # refer: https://github.com/deepseek-ai/DeepEP/blob/main/tests/test_internode.py#L235
            num_qps_per_rank = DeepEPConfig.get_instance().num_sms
        elif deepep_mode == DeepEPMode.LOW_LATENCY:
            # refer: https://github.com/deepseek-ai/DeepEP/blob/main/tests/test_low_latency.py#L176
            num_qps_per_rank = num_experts // group.size()
        elif deepep_mode == DeepEPMode.AUTO:
            # low-latency and normal mode all need run
            # refer: https://github.com/deepseek-ai/DeepEP/blob/main/tests/test_internode.py#L235
            num_qps_per_rank = max(
                DeepEPConfig.get_instance().num_sms, num_experts // group.size()
            )
        else:
            raise NotImplementedError

        if not _is_npu:
            total_num_sms = torch.cuda.get_device_properties(
                device="cuda"
            ).multi_processor_count
            if (
                (deepep_mode != DeepEPMode.LOW_LATENCY)
                and not is_tbo_enabled()
                and deepep_config.hopper_prefill_configs is None
                and deepep_config.num_sms < total_num_sms // 2
            ):
                logger.warning(
                    f"Only use {DeepEPConfig.get_instance().num_sms} SMs for DeepEP communication. "
                    f"This may result in highly suboptimal performance. "
                    f"Consider using --deepep-config to change the behavior."
                )

        use_mnnvl_fabric = cls.mnnvl_fabric_supported()
        buffer_kwargs = dict(
            low_latency_mode=deepep_mode.enable_low_latency(),
            num_qps_per_rank=num_qps_per_rank,
            allow_mnnvl=use_mnnvl_fabric,
        )
        # Use CU_MEM_HANDLE_TYPE_FABRIC on hardware that advertises MNNVL fabric
        # support, so cross-pod GB200/GB300 EP groups use
        # cuMemImportFromShareableHandle instead of the intra-node-only
        # cudaIpcOpenMemHandle.
        if use_mnnvl_fabric and cls.buffer_accepts_use_fabric():
            buffer_kwargs["use_fabric"] = True

        state.buffer = Buffer(group, num_nvl_bytes, num_rdma_bytes, **buffer_kwargs)
        cls._configure_buffer(state.buffer)
        return state.buffer

    @classmethod
    def clean_buffer(cls):
        state = cls._state()
        if not state.buffer.low_latency_mode:
            return
        state.buffer.clean_low_latency_buffer(
            state.num_max_dispatch_tokens_per_rank,
            state.hidden_size,
            state.num_experts,
        )

    @classmethod
    def set_dispatch_mode_as_normal(cls):
        cls._state().dispatch_mode = DeepEPDispatchMode.NORMAL

    @classmethod
    def set_dispatch_mode_as_low_latency(cls):
        state = cls._state()
        if state.dispatch_mode == DeepEPDispatchMode.NORMAL:
            cls.clean_buffer()
        state.dispatch_mode = DeepEPDispatchMode.LOW_LATENCY

    @classmethod
    def set_dispatch_mode(cls, mode: DeepEPMode):
        if mode.is_low_latency():
            cls.set_dispatch_mode_as_low_latency()
        elif mode.is_normal():
            cls.set_dispatch_mode_as_normal()
        else:
            raise Exception("unsupported mode")


# Measured on 8x B200 (4096-token prefill, hidden 6144, top-8 of 256 experts): DeepEP's
# 20-SM default leaves NVLink dispatch + combine SM-bound at ~2.5 ms per MoE layer;
# 64 SMs keep the same NVL buffer (32 channels * 80 == 10 * 256 slots) and take ~0.85 ms.
_INTRANODE_NORMAL_NUM_SMS = 64
# The H4096 64-SM configuration reliably outperforms the default at 128+
# tokens per rank. Decode and smaller prefills use the default pair.
_HOPPER_NORMAL_MIN_PREFILL_ROWS = 128

# Per TP group: the common CUDA capability on a single host, if any.
_SINGLE_HOST_TP_ARCHS: dict = {}


def _host_identity() -> Tuple[str, str]:
    """Identity of this rank's host. The boot id separates hosts that share a name."""
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        boot = ""
    return socket.gethostname(), boot


def _group_intranode_normal_eligible(
    num_ranks: int, *, enable_normal: bool = True
) -> bool:
    """Group-wide guards safe to check before entering dist.all_gather_object."""
    if _is_npu or is_hip() or not enable_normal or num_ranks != 8:
        return False
    # TBO subtracts DeepEPConfig.num_sms from the prefill DeepGEMM budget; 20 -> 64
    # would cut it on a configuration we have not measured.
    return not is_tbo_enabled()


def _local_intranode_normal_arch() -> Optional[Tuple[int, int]]:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = (props.major, props.minor)
    if arch in ((9, 0), (10, 0)) and props.multi_processor_count >= (
        2 * _INTRANODE_NORMAL_NUM_SMS
    ):
        return arch
    return None


def _single_host_tp_arch(group: dist.ProcessGroup) -> Optional[Tuple[int, int]]:
    """Return the shared capability of a single-host Hopper or SM100 group.

    Eight ranks do not imply one node and `nnodes` does not settle it: with a Ray
    custom placement group the bundle-to-rank mapping never consults it, so TP8 can
    straddle two four-GPU hosts (even heterogeneous B200 + B300) with nnodes at 1.
    Gather per-rank CUDA eligibility alongside host identity so every rank enters the
    collective together before short-circuiting per-device mismatches.
    """
    key = id(group)
    if key in _SINGLE_HOST_TP_ARCHS:
        return _SINGLE_HOST_TP_ARCHS[key]
    try:
        local_entry = (_host_identity(), _local_intranode_normal_arch())
    except Exception:
        logger.debug("Could not identify the DeepEP device", exc_info=True)
        local_entry = (("", ""), None)
    gathered: List[object] = [None] * group.size()
    dist.all_gather_object(gathered, local_entry, group=group)
    # An unreadable boot id is not evidence of anything, and two containers on different
    # hosts can share a hostname, so require a boot id as well.
    arch = local_entry[1]
    if not local_entry[0][1] or any(entry != local_entry for entry in gathered):
        arch = None
    _SINGLE_HOST_TP_ARCHS[key] = arch
    return arch


def _hopper_tp_has_full_nvlink(group: dist.ProcessGroup, device: torch.device) -> bool:
    """Collectively check the NVLink connectivity of an already local TP group."""
    # CUDA reports the selected device UUID through either ordinal or UUID masks.
    try:
        cuda_uuid = str(torch.cuda.get_device_properties(device).uuid)
        device_uuid = f"GPU-{UUID(cuda_uuid.removeprefix('GPU-'))}"
    except Exception:
        logger.debug("Could not resolve the CUDA UUID for DeepEP", exc_info=True)
        device_uuid = ""

    device_uuids = [""] * group.size()
    dist.all_gather_object(device_uuids, device_uuid, group=group)
    if "" in device_uuids or len(set(device_uuids)) != len(device_uuids):
        return False

    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            local_handle = pynvml.nvmlDeviceGetHandleByUUID(device_uuid)
            full_nvlink = all(
                pynvml.nvmlDeviceGetP2PStatus(
                    local_handle,
                    pynvml.nvmlDeviceGetHandleByUUID(peer_uuid),
                    pynvml.NVML_P2P_CAPS_INDEX_NVLINK,
                )
                == pynvml.NVML_P2P_STATUS_OK
                for peer_uuid in device_uuids
                if peer_uuid != device_uuid
            )
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        logger.debug("Could not verify DeepEP NVLink connectivity", exc_info=True)
        full_nvlink = False

    # Per-rank NVML access may differ, so every rank must choose the same config.
    gathered = [False] * group.size()
    dist.all_gather_object(gathered, full_nvlink, group=group)
    return all(gathered)


class DeepEPConfig(BaseDispatcherConfig):
    _instance = None

    def __init__(self):
        self.hopper_prefill_configs = None
        config_str = get_deepep_config()
        if config_str:
            config_parsed = load_json_config(config_str)
            if torch.distributed.get_rank() == 0:
                logger.info(f"Use DeepEP Config: {config_parsed}")
            config_dispatch = config_parsed["normal_dispatch"]
            config_combine = config_parsed["normal_combine"]

            self.normal_dispatch_config = Config(**config_dispatch)
            self.normal_combine_config = Config(**config_combine)

            assert config_dispatch["num_sms"] == config_combine["num_sms"]
            self.num_sms = config_dispatch["num_sms"]
        else:
            # DeepEP's defaults until resolve_topology() runs. Tuning needs a
            # collective to establish that every TP rank shares one host, so it
            # cannot be decided here: this constructor is lazy and is also reached from
            # TBO planning, where ranks do not arrive together.
            self.explicit = False
            self.normal_dispatch_config = None
            self.normal_combine_config = None
            self.num_sms = Buffer.num_sms
            return
        self.explicit = True

    def resolve_topology(
        self, group: dist.ProcessGroup, *, hidden_size: int, enable_normal: bool = True
    ) -> None:
        """Pick intranode configs once the group's topology is known.

        Called from buffer construction, which is collective, so the all-gather in
        _single_host_tp_arch() is safe here. Short-circuits on uniform group,
        mode, and launch-flag guards before calling the collective, while local CUDA
        device capability is gathered with host identity so heterogeneous groups agree.
        Stays a no-op when --deepep-config was given or once resolved for normal mode.
        """
        if self.explicit or getattr(self, "_resolved", False) or not enable_normal:
            return
        self._resolved = True
        if not _group_intranode_normal_eligible(
            group.size(), enable_normal=enable_normal
        ):
            return
        arch = _single_host_tp_arch(group)
        if arch == (9, 0) and hidden_size == 4096:
            parallel = get_parallel()
            tp_group = parallel.tp_group
            if (
                group is not tp_group.device_group
                or parallel.attn_dp_size != group.size()
                or not _hopper_tp_has_full_nvlink(tp_group.cpu_group, tp_group.device)
            ):
                return
            # 32 channels × 80 receive slots matches the default NVLink capacity.
            self.hopper_prefill_configs = (
                Config(_INTRANODE_NORMAL_NUM_SMS, 6, 80, 6, 128),
                Config(_INTRANODE_NORMAL_NUM_SMS, 4, 80, 6, 128),
            )
            if dist.get_rank() == 0:
                logger.info(
                    "DeepEP SM90 TP8: enable %d SMs for prefills with >= %d rows per rank.",
                    _INTRANODE_NORMAL_NUM_SMS,
                    _HOPPER_NORMAL_MIN_PREFILL_ROWS,
                )
            return
        if arch != (10, 0):
            return
        self.num_sms = _INTRANODE_NORMAL_NUM_SMS
        self.normal_dispatch_config = Config(self.num_sms, 12, 80, 6, 128)
        self.normal_combine_config = Config(self.num_sms, 6, 80, 6, 128)
        if dist.get_rank() == 0:
            logger.info(
                "Single-host SM%d%d TP%d: DeepEP normal dispatch/combine at %d SMs.",
                *arch,
                group.size(),
                self.num_sms,
            )

    def normal_configs_for_batch(self) -> Tuple[Optional[Config], Optional[Config]]:
        if (
            self.hopper_prefill_configs is not None
            and get_is_extend_in_batch()
            and not is_dp_max_padding()
        ):
            # This CPU list comes from the scheduler's DP sync. Local tensor
            # shapes can differ and cannot decide the channel count.
            rows_per_rank = get_dp_global_num_tokens()
            if (
                rows_per_rank is not None
                and len(rows_per_rank) == 8
                and min(rows_per_rank) >= _HOPPER_NORMAL_MIN_PREFILL_ROWS
            ):
                logger.info_once("Using the 64-SM DeepEP normal prefill configs.")
                return self.hopper_prefill_configs
        return self.normal_dispatch_config, self.normal_combine_config

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = DeepEPConfig()
        return cls._instance


class _DeepEPDispatcherImplBase:
    # Buffer facade that ``_get_buffer`` talks to; a platform that needs a
    # differently built buffer points this at a ``DeepEPBuffer`` subclass.
    _buffer_cls = DeepEPBuffer

    # DispatcherOutputDtype -> transport flags. A platform that dispatches more
    # dtypes than upstream extends this mapping in its own impl subclass.
    dispatch_dtype_flags = {
        DispatcherOutputDtype.BF16: {
            "use_fp8": False,
            "use_mxfp4": False,
            "use_mxfp8": False,
            "use_nvfp4": False,
        },
        DispatcherOutputDtype.FP8: {
            "use_fp8": True,
            "use_mxfp4": False,
            "use_mxfp8": False,
            "use_nvfp4": False,
        },
        # Needed for Ascend A2/A3 NPU case,
        # despite the use_fp8 flag,
        # quantization will be performed in int8
        DispatcherOutputDtype.INT8: {
            "use_fp8": True,
            "use_mxfp4": False,
            "use_mxfp8": False,
            "use_nvfp4": False,
        },
        DispatcherOutputDtype.NVFP4: {
            "use_fp8": False,
            "use_mxfp4": False,
            "use_mxfp8": False,
            "use_nvfp4": True,
        },
        DispatcherOutputDtype.MXFP4: {
            "use_fp8": False,
            "use_mxfp4": True,
            "use_mxfp8": False,
            "use_nvfp4": False,
        },
        DispatcherOutputDtype.MXFP8: {
            "use_fp8": False,
            "use_mxfp4": False,
            "use_mxfp8": True,
            "use_nvfp4": False,
        },
    }

    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        router_topk: int,
        permute_fusion: bool,
        num_experts: int,
        num_local_experts: int,
        hidden_size: int,
        params_dtype: torch.dtype,
        deepep_mode: DeepEPMode,
        runner_backend=None,
    ):
        if not use_deepep:
            raise ImportError(
                "DeepEP is not available. Please install DeepEP package from "
                "https://github.com/deepseek-ai/deepep."
                + (
                    f" Original import error: {_deepep_import_error}"
                    if _deepep_import_error is not None
                    else ""
                )
            ) from _deepep_import_error

        self.runner_backend = runner_backend
        self.group = group
        self.router_topk = router_topk
        self.permute_fusion = permute_fusion
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.hidden_size = hidden_size
        self.params_dtype = params_dtype
        self.deepep_mode = deepep_mode

        self.params_bytes = 2
        # A large value will lead to large memory occupation, thus users should change it accordingly
        self.num_max_dispatch_tokens_per_rank = (
            envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get()
        )
        # DeepEP internode_ll dispatch uses FINISHED_SUM_TAG=1024
        # and the logic requires num-tokens-sent-from-one-rank-to-another-rank less than it
        assert self.num_max_dispatch_tokens_per_rank <= 1024

        self.handle = None

        self.quant_config: Optional[dict] = None

        self.overlap_args: Optional[CombineOverlapArgs] = None
        self.meta_overlap_args: Optional[dict] = None

        self.set_deepep_dispatcher_dtype()

    def dispatch_a(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ):
        raise NotImplementedError

    def dispatch_b(self, *args, **kwargs):
        raise NotImplementedError

    def combine_a(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        raise NotImplementedError

    def combine_b(self, *args, **kwargs):
        raise NotImplementedError

    def _get_buffer(self):
        raise NotImplementedError

    def prebuild_buffer(self) -> None:
        # Leaves the dispatch mode unset; the first dispatch selects it.
        DeepEPBuffer.get_deepep_buffer(
            group=self.group,
            hidden_size=self.hidden_size,
            param_bytes=self.params_bytes,
            deepep_mode=self.deepep_mode,
            num_max_dispatch_tokens_per_rank=self.num_max_dispatch_tokens_per_rank,
            num_experts=self.num_experts,
        )

    def set_quant_config(self, quant_config: dict) -> None:
        self.quant_config = quant_config
        self.set_deepep_dispatcher_dtype()

    def set_deepep_dispatcher_dtype(self) -> None:
        # DispatcherOutputDtype is inferred solely from the quant_config dict (and
        # server args / env vars handled inside get_deepep_output_dtype).
        self.deepep_output_dtype = get_deepep_output_dtype(self)

        # Validate and apply hardware-specific adjustments
        self._validate_and_adjust_dtype()

        # Apply configuration
        config = self.dispatch_dtype_flags[self.deepep_output_dtype]
        self.use_fp8 = config["use_fp8"]
        self.use_mxfp4 = config["use_mxfp4"]
        # A platform table may omit the flags it never sets.
        self.use_mxfp8 = config.get("use_mxfp8", False)
        self.use_int8 = config.get("use_int8", False)
        self.use_nvfp4 = config["use_nvfp4"]
        self.use_per_token_nvfp4 = self.use_nvfp4 and bool(
            self.quant_config
            and self.quant_config.get("nvfp4_per_token_activation", False)
        )
        if self.use_per_token_nvfp4 and not hasattr(Buffer, "low_latency_dispatch_fp4"):
            raise RuntimeError(
                "Per-token NVFP4 DeepEP dispatch requires a DeepEP build that "
                "provides Buffer.low_latency_dispatch_fp4."
            )

        # Handle environment variables
        if _is_npu:
            self._update_int8_quant_env()

        logger.info_once(
            f"set_deepep_dispatcher_dtype {self.deepep_output_dtype=} "
            f"{self.use_fp8=} {self.use_int8=} "
            f"{self.use_nvfp4=} {self.use_mxfp4=}"
        )

    def _validate_and_adjust_dtype(self) -> None:
        """Validate dtype against hardware and adjust if necessary."""
        if _is_npu and self.deepep_output_dtype == DispatcherOutputDtype.FP8:
            from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

            if not is_npu_arch35():
                logger.warning_once(
                    "Ascend A2/A3 NPU does not support fp8 "
                    "deepep_dispatcher_output_dtype; DeepEP will use int8."
                )

        if _is_npu:
            if self.deepep_output_dtype == DispatcherOutputDtype.NVFP4:
                raise RuntimeError(
                    "Ascend A2/A3 NPU does not support nvfp4 deepep_dispatcher_output_dtype."
                )
        else:
            if self.deepep_output_dtype == DispatcherOutputDtype.INT8:
                logger.warning_once(
                    "GPU does not support int8 "
                    "deepep_dispatcher_output_dtype, switching to fp8..."
                )
                self.deepep_output_dtype = DispatcherOutputDtype.FP8
            # NVFP4 is supported on GPU, no adjustment needed

    def _update_int8_quant_env(self) -> None:
        """TODO adapt different quantization schemes for base model and draft model on NPU"""
        pass

    def set_overlap_args(
        self, combine_overlap_args: CombineOverlapArgs, meta_overlap_args: dict
    ) -> None:
        self.overlap_args = combine_overlap_args
        self.meta_overlap_args = meta_overlap_args

    def clear_overlap_args(self) -> None:
        self.overlap_args = None
        self.meta_overlap_args = None


class _DeepEPDispatcherImplNormal(_DeepEPDispatcherImplBase):
    dispatch_mode = DeepEPMode.NORMAL

    def __init__(self, async_finish: bool, **kwargs):
        super().__init__(**kwargs)

        self.async_finish = async_finish
        self.src2dst = None
        self.quant_config = {}
        self._combine_config = None

    def dispatch_a(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ):
        topk_weights, topk_ids = topk_output.topk_weights, topk_output.topk_ids
        topk_ids = topk_ids.to(torch.int64)
        hidden_states = self._quantize_dispatch_input(hidden_states)
        previous_event = Buffer.capture() if self.async_finish else None
        return hidden_states, topk_ids, topk_weights, previous_event

    def _quantize_dispatch_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Quantize to the wire format the dispatch carries; a platform that
        dispatches extra formats (int8/mxfp4/channel-wise fp8) overrides this."""
        if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM and self.use_fp8:
            # TODO hard code 128 block quant,use fp8 communication
            hidden_states = sglang_per_token_group_quant_fp8(
                hidden_states,
                128,
                column_major_scales=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
                scale_tma_aligned=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
                scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
            )
        return hidden_states

    def _get_quantization_kwargs(self, buffer: Buffer) -> dict:
        if not _is_npu:
            return {}

        dispatch_params = inspect.signature(buffer.dispatch).parameters
        flag_kwargs = {
            "use_fp8": self.use_fp8,
            "use_mxfp4": self.use_mxfp4,
            "use_mxfp8": self.use_mxfp8,
        }
        if all(name in dispatch_params for name in flag_kwargs):
            return flag_kwargs

        if "quant_mode" in dispatch_params:
            if self.use_mxfp4:
                quant_mode = "mx_fp4_e2m1"
            elif self.use_mxfp8:
                quant_mode = "mx_fp8_e4m3"
            elif self.use_fp8:
                quant_mode = "int8"
            else:
                quant_mode = "bf16"
            return {"quant_mode": quant_mode}

        if not self.use_mxfp4 and not self.use_mxfp8:
            # A3's legacy pybind Buffer does not expose its dispatch signature.
            # It selects BF16/INT8 dispatch through the DeepEP runtime instead.
            return {}

        raise RuntimeError(
            "Installed DeepEP normal dispatch does not support either "
            "use_fp8/use_mxfp4/use_mxfp8 or quant_mode."
        )

    def dispatch_b(self, hidden_states, topk_ids, topk_weights, previous_event):
        (
            hidden_states,
            topk_ids,
            topk_weights,
            num_recv_tokens_per_expert,
            event,
        ) = self._dispatch_core(hidden_states, topk_ids, topk_weights, previous_event)
        event.current_stream_wait() if self.async_finish else ()

        if isinstance(hidden_states, tuple):
            hidden_states, hidden_states_scale = hidden_states
        else:
            hidden_states_scale = None

        return DeepEPNormalDispatchOutput(
            hidden_states,
            hidden_states_scale,
            topk_ids,
            topk_weights,
            num_recv_tokens_per_expert,
        )

    def _expert_alignment(self) -> int:
        """Alignment the dispatch pads the received token count to."""
        return 128 if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM else 1

    def _dispatch_core(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        previous_event,
    ):
        buffer = self._get_buffer()
        (
            num_tokens_per_rank,
            num_tokens_per_rdma_rank,
            num_tokens_per_expert,
            is_token_in_rank,
            previous_event,
        ) = buffer.get_dispatch_layout(
            topk_ids,
            self.num_experts,
            previous_event=previous_event,
            async_finish=self.async_finish,
            allocate_on_comm_stream=previous_event is not None,
        )
        # FIXME: `handle` should be transmitted with tokens from dispatch to combine.
        # However, doing this would incur an unknown synchronization error, but keeping
        # `handle` as a member variable works.

        _deepep_precompile_tp_barrier()
        npu_quantization_opts = self._get_quantization_kwargs(buffer)
        dispatch_config, self._combine_config = (
            DeepEPConfig.get_instance().normal_configs_for_batch()
        )
        (
            recv_x,
            recv_topk_ids,
            recv_topk_weights,
            num_recv_tokens_per_expert,
            self.handle,
            event,
        ) = buffer.dispatch(
            x,
            topk_idx=topk_ids,
            topk_weights=topk_weights,
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            is_token_in_rank=is_token_in_rank,
            num_tokens_per_expert=num_tokens_per_expert,
            previous_event=previous_event,
            async_finish=self.async_finish,
            allocate_on_comm_stream=(previous_event is not None) and self.async_finish,
            expert_alignment=self._expert_alignment(),
            config=dispatch_config,
            **npu_quantization_opts,
        )
        get_global_expert_distribution_recorder().on_deepep_dispatch_normal(
            num_recv_tokens_per_expert,
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            num_tokens_per_expert=num_tokens_per_expert,
        )

        return (
            recv_x,
            recv_topk_ids,
            recv_topk_weights,
            num_recv_tokens_per_expert,
            event,
        )

    def combine_a(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ):

        if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM or _use_aiter or _is_npu:
            output = hidden_states
        else:
            raise NotImplementedError()  # triton runner was supported but it's temporarily disabled

        previous_event = Buffer.capture() if self.async_finish else None
        return output, previous_event

    def combine_b(self, output, previous_event):
        hidden_states, event = self._combine_core(output, previous_event)
        event.current_stream_wait() if self.async_finish else ()
        self.handle = None
        self.src2dst = None
        self._combine_config = None
        return hidden_states

    def _combine_core(self, x: torch.Tensor, previous_event):
        buffer = self._get_buffer()
        _deepep_precompile_tp_barrier()
        combined_x, _, event = buffer.combine(
            x,
            self.handle,
            async_finish=self.async_finish,
            previous_event=previous_event,
            allocate_on_comm_stream=previous_event is not None,
            config=self._combine_config,
        )
        return combined_x, event

    def _get_buffer(self):
        self._buffer_cls.set_dispatch_mode_as_normal()

        return self._buffer_cls.get_deepep_buffer(
            self.group,
            self.hidden_size,
            self.params_bytes,
            self.deepep_mode,
            self.num_max_dispatch_tokens_per_rank,
            self.num_experts,
        )


class _DeepEPDispatcherImplLowLatency(_DeepEPDispatcherImplBase):
    dispatch_mode = DeepEPMode.LOW_LATENCY

    def __init__(self, return_recv_hook: bool, **kwargs):
        super().__init__(**kwargs)

        """
        num_max_dispatch_tokens_per_rank: the actual batch size in the decoding engine should be less than 256
        https://github.com/deepseek-ai/DeepEP?tab=readme-ov-file#example-use-in-inference-decoding
        """
        self.return_recv_hook = return_recv_hook
        self.device_module = torch.get_device_module()
        self.quant_config = {}

    def dispatch_a(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ):
        buffer = self._get_buffer()
        topk_weights, topk_ids = topk_output.topk_weights, topk_output.topk_ids
        if not (_is_npu and not _use_zbal):
            # GPU DeepEP requires int64 expert ids. The NPU LL dispatch /
            # combine kernels validate DT_INT32 natively, and their strategy
            # layer already calls .int() — npu_moe_gating_top_k emits int32
            # ids, so keep them as-is and skip the int32→int64→int32
            # round-trip casts (3 aclnnInplaceCopy_Cast kernels per layer).
            topk_ids = topk_ids.to(torch.int64)
        expected_m = (
            hidden_states.shape[0] * buffer.group_size * topk_ids.shape[1]
            + self.num_experts
        ) // self.num_experts
        hidden_states, masked_m, event, hook = self._dispatch_core(
            hidden_states,
            topk_ids,
            topk_weights,
        )
        return (
            hidden_states,
            topk_ids,
            topk_weights,
            masked_m,
            expected_m,
            event,
            hook,
        )

    def dispatch_b(
        self,
        hidden_states,
        topk_ids,
        topk_weights,
        masked_m,
        expected_m,
        event,
        hook,
    ):
        hook() if self.return_recv_hook else event.current_stream_wait()

        get_global_expert_distribution_recorder().on_deepep_dispatch_low_latency(
            masked_m
        )

        per_token_scale = None
        if self.use_per_token_nvfp4:
            hidden_states, hidden_states_scale, per_token_scale = hidden_states
        elif isinstance(hidden_states, tuple):
            hidden_states, hidden_states_scale = hidden_states
        else:
            hidden_states_scale = None

        deepep_output = DeepEPLLDispatchOutput(
            hidden_states,
            hidden_states_scale,
            topk_ids,
            topk_weights,
            masked_m,
            expected_m,
            per_token_scale,
        )
        return deepep_output

    def _dispatch_core(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        if self.use_per_token_nvfp4:
            x, x_scales, x_per_token_scale = _quantize_per_token_nvfp4(hidden_states)
            buffer = self._get_buffer()
            _deepep_precompile_tp_barrier()
            # Swizzled block scales feed the masked grouped GEMM without a relayout.
            packed_recv, self.packed_recv_count, self.handle, event, hook = (
                buffer.low_latency_dispatch_fp4(
                    x,
                    x_scales,
                    topk_ids,
                    self.num_max_dispatch_tokens_per_rank,
                    self.num_experts,
                    per_token_scale=x_per_token_scale,
                    async_finish=not self.return_recv_hook,
                    return_recv_hook=self.return_recv_hook,
                    swizzle_scales=True,
                )
            )
            return packed_recv, self.packed_recv_count, event, hook

        input_global_scale = self.quant_config.get("input_global_scale", None)

        # round_scale / use_ue8m0 are FP8-DeepGEMM specific. Dropping use_ue8m0
        # makes DeepEP return fp32 column-major scales the e8m0 cast cannot view.
        fp8_deepgemm_scale_opts = (
            dict(
                round_scale=deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
                and deep_gemm_wrapper.DEEPGEMM_BLACKWELL,
                use_ue8m0=deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
                and deep_gemm_wrapper.DEEPGEMM_BLACKWELL,
            )
            if self.use_fp8
            else dict()
        )

        buffer = self._get_buffer()
        _deepep_precompile_tp_barrier()
        npu_mxfp_quantization_opts = self._get_npu_mxfp_quantization_kwargs(buffer)
        packed_recv_hidden, self.packed_recv_count, self.handle, event, hook = (
            buffer.low_latency_dispatch(
                hidden_states,
                topk_ids,
                self.num_max_dispatch_tokens_per_rank,
                self.num_experts,
                use_fp8=self.use_fp8,
                **npu_mxfp_quantization_opts,
                **(
                    dict(topk_weights=topk_weights)
                    if _is_npu and not _use_zbal
                    else dict()
                ),
                **(dict(use_nvfp4=True) if self.use_nvfp4 else dict()),
                **(
                    dict(x_global_scale=input_global_scale)
                    if input_global_scale is not None
                    else dict()
                ),
                async_finish=not self.return_recv_hook,
                return_recv_hook=self.return_recv_hook,
                **fp8_deepgemm_scale_opts,
                **self._dispatch_quant_kwargs(hidden_states),
            )
        )
        return packed_recv_hidden, self.packed_recv_count, event, hook

    def _dispatch_quant_kwargs(self, hidden_states: torch.Tensor) -> dict:
        """Extra ``low_latency_dispatch`` kwargs; a platform that dispatches
        extra wire formats (int8/uint8/mxfp4) overrides this."""
        return {}

    def _get_npu_mxfp_quantization_kwargs(self, buffer: Buffer) -> dict:
        if not _is_npu:
            return {}

        parameters = inspect.signature(buffer.low_latency_dispatch).parameters
        if any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        ):
            return {
                "use_mxfp4": self.use_mxfp4,
                "use_mxfp8": self.use_mxfp8,
            }
        return {
            name: value
            for name, value in {
                "use_mxfp4": self.use_mxfp4,
                "use_mxfp8": self.use_mxfp8,
            }.items()
            if name in parameters
        }

    def combine_a(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        hidden_states, event, hook = self._combine_core(
            hidden_states,
            topk_ids,
            topk_weights,
        )
        return hidden_states, event, hook

    def combine_b(self, hidden_states, event, hook):
        overlap_args = self.overlap_args
        if overlap_args is not None:
            overlap_args.stream.wait_stream(self.device_module.current_stream())

        hook() if self.return_recv_hook else event.current_stream_wait()

        if overlap_args is not None:
            self.device_module.current_stream().wait_stream(overlap_args.stream)

        return hidden_states

    def _combine_core(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        buffer = self._get_buffer()
        overlap_args = self.overlap_args
        meta_overlap_args = self.meta_overlap_args

        ctx = nullcontext()
        if overlap_args is not None:
            overlap_args.stream.wait_event(overlap_args.wait_event)
            ctx = torch.cuda.stream(overlap_args.stream)

            if is_blackwell():
                overlap_args_dict = dict(
                    overlap=overlap_args.overlap,
                    src_signals=overlap_args.signal,
                    src_signal_expect_value=overlap_args.threshold,
                )
            else:
                overlap_args_dict = dict(
                    overlap=overlap_args.overlap,
                    packed_recv_count=self.packed_recv_count,
                    comp_signal=overlap_args.signal,
                    block_m=meta_overlap_args["block_m"],
                    threshold=meta_overlap_args["threshold"],
                    num_sms=overlap_args.num_sms,
                )
        else:
            overlap_args_dict = {}

        with ctx:
            _deepep_precompile_tp_barrier()
            combined_hidden_states, event, hook = buffer.low_latency_combine(
                x=hidden_states,
                topk_idx=topk_ids,
                topk_weights=topk_weights,
                handle=self.handle,
                async_finish=not self.return_recv_hook,
                return_recv_hook=self.return_recv_hook,
                **overlap_args_dict,
            )

        self.packed_recv_count = self.handle = None
        return combined_hidden_states, event, hook

    def _get_buffer(self):
        self._buffer_cls.set_dispatch_mode_as_low_latency()
        return self._buffer_cls.get_deepep_buffer(
            self.group,
            self.hidden_size,
            self.params_bytes,
            self.deepep_mode,
            self.num_max_dispatch_tokens_per_rank,
            self.num_experts,
        )


@dataclass
class _Stage(Enum):
    INITIAL = auto()
    AFTER_DISPATCH_A = auto()
    AFTER_DISPATCH_B = auto()
    AFTER_COMBINE_A = auto()


class DeepEPDispatcher(BaseDispatcher):
    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        router_topk: int,
        permute_fusion: bool = False,
        num_experts: int = None,
        num_local_experts: int = None,
        hidden_size: int = None,
        params_dtype: torch.dtype = None,
        deepep_mode: DeepEPMode = DeepEPMode.AUTO,
        async_finish: bool = False,
        return_recv_hook: bool = False,
        runner_backend=None,
    ):
        super().__init__()

        self.deepep_mode = deepep_mode

        common_kwargs = dict(
            runner_backend=runner_backend,
            group=group,
            router_topk=router_topk,
            permute_fusion=permute_fusion,
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            params_dtype=params_dtype,
            deepep_mode=deepep_mode,
        )

        if is_sail():
            # SAIL's dispatch dtypes and buffer knobs live in subclasses so that
            # the shared dispatcher stays free of them.
            from sglang.srt.hardware_backend.sail.moe.deepep import (
                SailDeepEPDispatcherImplLowLatency,
                SailDeepEPDispatcherImplNormal,
            )

            low_latency_impl_cls = SailDeepEPDispatcherImplLowLatency
            normal_impl_cls = SailDeepEPDispatcherImplNormal
        else:
            low_latency_impl_cls = _DeepEPDispatcherImplLowLatency
            normal_impl_cls = _DeepEPDispatcherImplNormal

        if self.deepep_mode.enable_low_latency():
            self._low_latency_dispatcher = low_latency_impl_cls(
                return_recv_hook=return_recv_hook,
                **common_kwargs,
            )
        if self.deepep_mode.enable_normal():
            self._normal_dispatcher = normal_impl_cls(
                async_finish=async_finish,
                **common_kwargs,
            )

        self._stage = _Stage.INITIAL
        self._deepep_dispatch_hooks = DeepEPPDispatchHooks()

        # DeepEP/Mooncake/Nixl mark invalid topk slots with -1; the AITER
        # pre_permute reroutes them to a sink slot at index num_local_experts,
        # which is masked off here.
        self.expert_mask_gpu = None
        if _use_aiter and num_local_experts is not None:
            expert_mask = torch.zeros(
                num_local_experts + 1,
                device=torch.cuda.current_device(),
                dtype=torch.int,
            )
            expert_mask[:-1] = 1
            self.expert_mask_gpu = expert_mask

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ) -> DispatchOutput:
        self.dispatch_a(hidden_states, topk_output)
        if self._deepep_dispatch_hooks is not None:
            self._deepep_dispatch_hooks(self)
        ret = self.dispatch_b()
        return ret

    def dispatch_a(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ):
        self._update_stage(_Stage.INITIAL, _Stage.AFTER_DISPATCH_A)
        inner_state = self._get_impl().dispatch_a(
            hidden_states=hidden_states,
            topk_output=topk_output,
        )
        self._dispatch_intermediate_state = inner_state

    def dispatch_b(self):
        self._update_stage(_Stage.AFTER_DISPATCH_A, _Stage.AFTER_DISPATCH_B)
        inner_state = self._dispatch_intermediate_state
        del self._dispatch_intermediate_state
        return self._get_impl().dispatch_b(*inner_state)

    def combine(
        self,
        combine_input: CombineInput,
    ) -> torch.Tensor:
        self.combine_a(combine_input)
        ret = self.combine_b()
        return ret

    def combine_a(
        self,
        combine_input: CombineInput,
    ):
        hidden_states, topk_ids, topk_weights = combine_input
        self._update_stage(_Stage.AFTER_DISPATCH_B, _Stage.AFTER_COMBINE_A)
        inner_state = self._get_impl().combine_a(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )
        self._combine_intermediate_state = inner_state

    def combine_b(self):
        self._update_stage(_Stage.AFTER_COMBINE_A, _Stage.INITIAL)
        inner_state = self._combine_intermediate_state
        del self._combine_intermediate_state
        return self._get_impl().combine_b(*inner_state)

    @property
    def prebuild_pending(self) -> bool:
        return DeepEPBuffer._state().buffer is None

    def prebuild(self) -> None:
        # Both impls size the process-wide buffer from the same deepep_mode.
        if self.deepep_mode.enable_low_latency():
            self._low_latency_dispatcher.prebuild_buffer()
        else:
            self._normal_dispatcher.prebuild_buffer()

    def _get_impl(self) -> _DeepEPDispatcherImplBase:
        is_extend_in_batch = get_is_extend_in_batch()
        resolved_deepep_mode = self.deepep_mode.resolve(is_extend_in_batch)
        if resolved_deepep_mode == DeepEPMode.NORMAL:
            return self._normal_dispatcher
        elif resolved_deepep_mode == DeepEPMode.LOW_LATENCY:
            return self._low_latency_dispatcher
        else:
            raise ValueError(f"Invalid deepep_mode: {self.deepep_mode}")

    def _update_stage(self, old_stage, new_stage):
        assert self._stage == old_stage
        self._stage = new_stage

    def set_quant_config(self, quant_config: dict):
        super().set_quant_config(quant_config)
        if self.deepep_mode.enable_low_latency():
            self._low_latency_dispatcher.set_quant_config(quant_config)
        if self.deepep_mode.enable_normal():
            self._normal_dispatcher.set_quant_config(quant_config)

    def set_overlap_args(
        self, combine_overlap_args: CombineOverlapArgs, meta_overlap_args: dict
    ):
        super().set_overlap_args(combine_overlap_args, meta_overlap_args)
        if self.deepep_mode.enable_low_latency():
            self._low_latency_dispatcher.set_overlap_args(
                combine_overlap_args, meta_overlap_args
            )
        if self.deepep_mode.enable_normal():
            self._normal_dispatcher.set_overlap_args(
                combine_overlap_args, meta_overlap_args
            )

    def clear_overlap_args(self):
        super().clear_overlap_args()
        if self.deepep_mode.enable_low_latency():
            self._low_latency_dispatcher.clear_overlap_args()
        if self.deepep_mode.enable_normal():
            self._normal_dispatcher.clear_overlap_args()

    def register_deepep_dispatch_hook(self, hook):
        return self._deepep_dispatch_hooks.register_hook(hook)
