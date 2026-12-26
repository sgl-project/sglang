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

    # framework backend
    backend_name: str = "sglang"
    backend_version: Optional[str] = None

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
