from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Optional, Union

from sglang_simulator.compat import resolved_server_arg
from sglang_simulator.spec import AcceleratorInfo, DataType

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs


def _parallel_field(name, default=None):
    def getter(config):
        args = config.server_info
        if args is None:  # Standalone predictor, without a running SGLang engine.
            return default
        parallel = getattr(args, "_simulator_parallel", None)
        if parallel is not None:
            return getattr(parallel, name)

        return resolved_server_arg(args, name, default)

    return property(getter)


@dataclass(frozen=True)
class TargetExecutionConfig:
    """Native SGLang execution flags preserved before CPU/simulator overrides."""

    attention_backend: Optional[str] = None
    prefill_attention_backend: Optional[str] = None
    decode_attention_backend: Optional[str] = None
    sampling_backend: Optional[str] = None
    moe_a2a_backend: Optional[str] = None
    moe_runner_backend: Optional[str] = None
    deepep_mode: Optional[str] = None
    enable_waterfill: bool = False
    quantization: Optional[str] = None
    kv_cache_dtype: Optional[str] = None
    enable_eplb: bool = False
    ep_num_redundant_experts: int = 0
    ep_dispatch_algorithm: Optional[str] = None
    dcp_comm_backend: Optional[str] = None
    dcp_replicate_q_proj: Optional[bool] = None
    disable_cuda_graph: bool = False
    disable_prefill_cuda_graph: bool = False
    disable_decode_cuda_graph: bool = False
    cuda_graph_backend_prefill: Optional[str] = None
    cuda_graph_backend_decode: Optional[str] = None
    cuda_graph_config_prefill_backend: Optional[str] = None
    cuda_graph_config_decode_backend: Optional[str] = None


def _phase_cuda_graph_enabled(
    execution: Optional[TargetExecutionConfig], phase: str, *, pp_size: int = 1
) -> bool:
    """Resolve target CUDA graph capture state for ``phase`` ('prefill'/'decode').

    Aligns with SGLang's CUDA defaults (decode=full, prefill=breakable unless
    PP > 1), DeepEP normal-mode disable, and precedence: --cuda-graph-config >
    --cuda-graph-backend-* > --disable-*-cuda-graph > --disable-cuda-graph.
    """
    if execution is None:
        return not (phase == "prefill" and pp_size > 1)
    if execution.moe_a2a_backend == "deepep" and execution.deepep_mode == "normal":
        return False
    cfg_backend = getattr(execution, f"cuda_graph_config_{phase}_backend")
    if cfg_backend is not None:
        return str(cfg_backend).lower() != "disabled"
    flag_backend = getattr(execution, f"cuda_graph_backend_{phase}")
    if flag_backend is not None:
        return str(flag_backend).lower() != "disabled"
    if execution.disable_cuda_graph or getattr(
        execution, f"disable_{phase}_cuda_graph"
    ):
        return False
    if phase == "prefill" and pp_size > 1:
        return False
    return True


def _execution_field(name: str, default=None):
    def getter(config):
        args = config.server_info
        if args is None:
            return default
        execution = getattr(args, "_simulator_execution", None)
        if execution is not None:
            return getattr(execution, name, default)
        return resolved_server_arg(args, name, default)

    return property(getter)


@dataclass
class SchedulerConfig:
    """Predictor overrides and a read-only view of deployment parallelism."""

    server_info: Optional["ServerArgs"] = field(default=None, kw_only=True, repr=False)
    data_type: Optional[DataType] = (
        None  # Data type for model weights and activations. If none is set, it will be automatically detected.
    )
    kv_cache_data_type: Optional[DataType] = None
    # AISimulate adapter overrides — bypass MAP_DTYPE_TO_* lookup when set.
    # Pass an AISimulate (aisimulate.sdk) MoEQuantMode/FMHAQuantMode/
    # CommQuantMode enum name as string
    # (e.g. 'w4a8_mxfp4_mxfp8' for DSv4-Pro on Blackwell).
    moe_quant_mode_override: Optional[str] = None
    fmha_quant_mode_override: Optional[str] = None
    comm_quant_mode_override: Optional[str] = None

    tp_size = _parallel_field("tp_size", 1)
    ep_size = _parallel_field("ep_size", 1)
    dp_size = _parallel_field("dp_size", 1)
    pp_size = _parallel_field("pp_size", 1)
    attention_dp_width = _parallel_field("attn_dp_size")
    cp_size = _parallel_field("attn_cp_size", 1)
    dcp_size = _parallel_field("dcp_size", 1)

    native_attention_backend = _execution_field("attention_backend")
    native_prefill_attention_backend = _execution_field("prefill_attention_backend")
    native_decode_attention_backend = _execution_field("decode_attention_backend")
    native_sampling_backend = _execution_field("sampling_backend")
    native_moe_a2a_backend = _execution_field("moe_a2a_backend")
    native_moe_runner_backend = _execution_field("moe_runner_backend")
    native_enable_waterfill = _execution_field("enable_waterfill", False)
    native_enable_eplb = _execution_field("enable_eplb", False)
    native_ep_num_redundant_experts = _execution_field("ep_num_redundant_experts", 0)
    native_ep_dispatch_algorithm = _execution_field("ep_dispatch_algorithm")
    native_dcp_comm_backend = _execution_field("dcp_comm_backend")
    native_dcp_replicate_q_proj = _execution_field("dcp_replicate_q_proj")

    # framework backend
    backend_name: str = "sglang"
    backend_version: Optional[str] = None

    @property
    def native_quantization(self) -> Optional[str]:
        args = self.server_info
        if args is not None:
            execution = getattr(args, "_simulator_execution", None)
            if execution is not None and execution.quantization is not None:
                return execution.quantization
            val = resolved_server_arg(args, "quantization", None)
            if val is not None:
                return val
        return None

    @property
    def target_execution(self) -> Optional[TargetExecutionConfig]:
        if self.server_info is None:
            return None
        return getattr(self.server_info, "_simulator_execution", None)

    @property
    def prefill_cuda_graph_enabled(self) -> bool:
        return _phase_cuda_graph_enabled(
            self.target_execution, "prefill", pp_size=self.pp_size
        )

    @property
    def decode_cuda_graph_enabled(self) -> bool:
        return _phase_cuda_graph_enabled(
            self.target_execution, "decode", pp_size=self.pp_size
        )

    @property
    def num_proposed_drafts(self) -> int:
        return getattr(self.server_info, "_simulator_verify_width", 1) - 1

    @property
    def attn_tp_size(self) -> int:
        divisor = self.attn_dp_size * self.cp_size
        if self.tp_size % divisor != 0:
            raise ValueError(
                "tp_size must be divisible by attn_dp_size * cp_size: "
                f"{self.tp_size} % ({self.attn_dp_size} * {self.cp_size}) != 0"
            )
        return self.tp_size // divisor

    @property
    def attn_dp_size(self) -> int:
        return (
            self.dp_size if self.attention_dp_width is None else self.attention_dp_width
        )

    @property
    def moe_tp_size(self) -> int:
        if self.tp_size % self.ep_size != 0:
            raise ValueError(
                "tp_size must be divisible by ep_size: "
                f"{self.tp_size} % {self.ep_size} != 0"
            )
        return self.tp_size // self.ep_size


class SimulationMode(Enum):
    BLOCKING = "BLOCKING"
    OFFLINE = "OFFLINE"


@dataclass(slots=True)
class RequestStats:
    rid: str = ""
    last_event_time: float = 0.0
    input_length: int = 1
    output_length: int = 1

    # Prefix cache stats
    recv_device_hit_len: int = 0
    # Device hit length before `get_new_batch_prefill`.
    # It may decrease if queued requests trigger KV eviction.
    before_adder_device_hit_len: int = 0
    final_device_hit_len: int = 0
    recv_host_hit_len: int = 0  # Host hit length before prefetch
    final_host_hit_len: int = 0  # Host hit length after prefetch
    recv_storage_hit_len: int = 0  # Storage hit length at prefetch enqueue
    final_storage_hit_len: int = 0  # Storage hit length at prefetch end

    queue_start: float = -1
    queue_end: float = -1
    created_time: float = -1
    gen_token_latencies: list[float] = field(default_factory=list)

    # Prefill EXTEND completions and the PD runner's transfer model output.
    kv_prefill_chunks: list = field(default_factory=list)
    kv_xfer_visible_s: Optional[float] = None
    kv_xfer_n_waves: int = 0
    kv_xfer_service_s: float = 0.0
    kv_xfer_excursion_s: float = 0.0
    kv_xfer_send_s: float = 0.0
    kv_xfer_wave_tokens: list = field(default_factory=list)
    decode_first_token_wait: float = 0.0
    prefill_instance: int = 0
    decode_instance: int = 0

    def record_tokens(
        self, count: int, timestamp: float, *, verified: bool = False
    ) -> None:
        """Account for newly committed tokens once, including overlap replays."""
        new_tokens = count - len(self.gen_token_latencies)
        if new_tokens > 0:
            elapsed = timestamp - self.last_event_time
            if verified:
                # All tokens accepted by one verification step arrive together.
                self.gen_token_latencies.append(elapsed)
                self.gen_token_latencies.extend([0.0] * (new_tokens - 1))
            else:
                self.gen_token_latencies.extend([elapsed / new_tokens] * new_tokens)
            self.last_event_time = timestamp

    def is_complete(self) -> bool:
        return True


def _bandwidth_property(gb_attr: str):
    def getter(self):
        gb_value = getattr(self, gb_attr)
        return gb_value * 1e9 if gb_value else None

    return property(getter)


@dataclass
class PlatformConfig:
    device: Union[AcceleratorInfo, str]
    # Storage configuration for hierarchical cache management.
    disk_capacity_gb: Optional[float] = None
    disk_read_bandwidth_gb: Optional[float] = None
    disk_write_bandwidth_gb: Optional[float] = None
    memory_capacity_gb: Optional[float] = None
    memory_read_bandwidth_gb: Optional[float] = None
    memory_write_bandwidth_gb: Optional[float] = None
    num_device_per_node: int = 8

    # Bandwidth properties (in bytes, converted from GB)
    disk_read_bandwidth = _bandwidth_property("disk_read_bandwidth_gb")
    disk_write_bandwidth = _bandwidth_property("disk_write_bandwidth_gb")
    memory_read_bandwidth = _bandwidth_property("memory_read_bandwidth_gb")
    memory_write_bandwidth = _bandwidth_property("memory_write_bandwidth_gb")
