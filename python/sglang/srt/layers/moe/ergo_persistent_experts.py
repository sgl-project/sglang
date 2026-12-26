from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.moe.ergo_mega_moe import use_ergo_mega_moe
from sglang.srt.layers.moe.host_backed_experts import HostBackedExpertPlan
from sglang.srt.layers.moe.topk import (
    TopKConfig,
    routing_simulation_enabled,
    select_experts_hooks_enabled,
)
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_model,
    get_parallel,
    get_resources,
    get_schedule,
    get_spec,
)
from sglang.srt.speculative.ragged_verify import ragged_verify_compact_enabled
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
from sglang.srt.utils.common import parse_connector_type

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)

DEFAULT_WINDOWS = 2
_RUNTIME_BUFFER_KEY = "ergo_persistent_experts"
_HIDDEN = 8192
_INTER = 4096
_EXPERTS = 256
_RANKS = 8
_BLOCK = _EXPERTS // _RANKS
_MAX_ROWS = 8
_UNIT_BYTES = 17408
_UNITS_PER_EXPERT_DOMAIN = 1024
_AR_NUM_WORDS = 3 * 2 * _RANKS * _MAX_ROWS * (_HIDDEN // 2)
_SLAB_LOAD_FORMATS = frozenset(
    {
        "auto",
        "safetensors",
        "fastsafetensors",
        "instanttensor",
        "pt",
        "npcache",
        "mistral",
        "layered",
        "runai_streamer",
    }
)


def ergo_persistent_experts_supported(
    *,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    ep_size: int,
) -> bool:
    if (
        torch.version.hip
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (10, 7)
    ):
        return False
    return (hidden_size, intermediate_size, num_experts, top_k, ep_size) == (
        _HIDDEN,
        _INTER,
        _EXPERTS,
        8,
        _RANKS,
    )


def persistent_experts_layer_bytes(windows: int = DEFAULT_WINDOWS) -> int:
    num_window = windows * _BLOCK
    images_bytes = 2 * num_window * _UNITS_PER_EXPERT_DOMAIN * _UNIT_BYTES
    gain_bytes = num_window * _HIDDEN * 4
    return images_bytes + gain_bytes


def persistent_experts_runtime_bytes() -> int:
    part = 2 * 128 * 4 * 128 * 8 * 4
    part_flag = 2 * 128 * 4 * 8
    h = 64 * 32 * 1024
    hsf = 64 * 2048
    h_flag = 64 * 32 * 8
    y = 64 * 8 * _HIDDEN * 2
    ssq = 64 * 8 * 64 * 4
    y_flag = 64 * 64 * 8
    epoch = 4 * 8
    ar = _AR_NUM_WORDS * 4
    return part + part_flag + h + hsf + h_flag + y + ssq + y_flag + epoch + ar


def persistent_experts_total_bytes(
    num_routed_layers: int, windows: int = DEFAULT_WINDOWS
) -> int:
    if num_routed_layers <= 0:
        return 0
    return (
        num_routed_layers * persistent_experts_layer_bytes(windows)
        + persistent_experts_runtime_bytes()
    )


def persistent_experts_remaining_budget_bytes(plan: HostBackedExpertPlan) -> int:
    return (
        plan.min_free_gpu_bytes
        - plan.reserved_gpu_bytes
        - plan.fixed_gpu_bytes
        - plan.gpu_expert_layers * plan.per_layer_weight_bytes
    )


def persistent_experts_fits_budget(
    plan: HostBackedExpertPlan, *, windows: int = DEFAULT_WINDOWS
) -> bool:
    if (
        plan.num_routed_layers <= 0
        or plan.host_expert_layers > 0
        or plan.min_free_gpu_bytes <= 0
    ):
        return False
    required = persistent_experts_total_bytes(plan.gpu_expert_layers, windows)
    return required <= persistent_experts_remaining_budget_bytes(plan)


def is_deterministic_inference_enabled() -> bool:
    return get_context().is_config_namespace_published("exec") and bool(
        get_exec().deterministic.enable_deterministic_inference
    )


def _is_return_routed_experts_enabled() -> bool:
    return get_context().is_config_namespace_published("exec") and bool(
        get_exec().features.enable_return_routed_experts
    )


def _select_experts_hooks_active(topk_config: TopKConfig) -> bool:
    if get_context().is_config_namespace_published("exec"):
        return select_experts_hooks_enabled(topk_config)
    return (
        topk_config.allow_routed_experts_capture
        and get_global_experts_capturer() is not None
    ) or routing_simulation_enabled()


def _is_remote_fs_model_path(model_path: Any) -> bool:
    if not isinstance(model_path, str):
        return False
    scheme = parse_connector_type(model_path)
    return scheme in ("s3", "az") or (
        scheme == "https" and ".blob.core.windows.net" in model_path
    )


def _is_slab_load_format() -> bool:
    if not get_context().is_config_namespace_published("model"):
        return True
    model_cfg = get_model()
    raw = model_cfg.load_format
    fmt = str(getattr(raw, "value", raw)).lower()
    if fmt in _SLAB_LOAD_FORMATS:
        return True
    if fmt == "remote":
        return _is_remote_fs_model_path(getattr(model_cfg, "model_path", None))
    return False


def _decode_cuda_graph_min_bs() -> Optional[int]:
    if not get_context().is_config_namespace_published("exec"):
        return 1
    graph_cfg = get_exec().graph
    cuda_graph_cfg = getattr(graph_cfg, "cuda_graph_config", None)
    if cuda_graph_cfg is not None:
        if cuda_graph_cfg.decode.backend == Backend.DISABLED:
            return None
        bs = cuda_graph_cfg.decode.bs
    else:
        if getattr(graph_cfg, "disable_cuda_graph", False) or getattr(
            graph_cfg, "disable_decode_cuda_graph", False
        ):
            return None
        bs = getattr(graph_cfg, "cuda_graph_bs_decode", None)
    return min(bs) if bs else 1


class _AdmissionCheck(msgspec.Struct, frozen=True):
    disable_reason: Optional[str]
    max_running_requests: Optional[int] = None
    verify_width: Optional[int] = None
    compact_sps_eager: bool = False


def _bounded_max_running_requests() -> Optional[int]:
    if not get_context().is_config_namespace_published("schedule"):
        return None
    schedule = get_schedule()
    if schedule._max_running_requests_explicitly_set is False:
        return None
    max_reqs = schedule.max_running_requests
    if max_reqs is None or int(max_reqs) <= 0:
        return None
    return int(max_reqs)


def _resolve_decode_verify_width() -> tuple[Optional[int], bool]:
    if not get_context().is_config_namespace_published("spec"):
        return 1, False
    spec = get_spec()
    raw_algo = spec.speculative_algorithm
    if not raw_algo:
        return 1, False
    algo = (
        raw_algo
        if isinstance(raw_algo, SpeculativeAlgorithm)
        else SpeculativeAlgorithm.from_string(raw_algo)
    )
    if algo.is_none():
        return 1, False

    bounds = [
        int(v)
        for v in (
            spec.speculative_num_draft_tokens,
            getattr(spec, "max_speculative_num_draft_tokens", None),
        )
        if v is not None
    ]
    verify_width: Optional[int] = max(bounds) if bounds else None
    if verify_width is None:
        if algo.is_dspark() and spec.speculative_dspark_block_size is not None:
            verify_width = int(spec.speculative_dspark_block_size) + 1
        elif algo.is_dflash() and spec.speculative_dflash_block_size is not None:
            verify_width = int(spec.speculative_dflash_block_size)
        elif algo.is_dfly() and spec.speculative_dfly_block_size is not None:
            verify_width = int(spec.speculative_dfly_block_size)
        elif spec.speculative_num_steps is not None:
            verify_width = int(spec.speculative_num_steps) + 1
    if verify_width is None or verify_width <= 0:
        return None, False

    min_graph_bs = _decode_cuda_graph_min_bs()
    compact_sps_eager = (
        algo.is_dflash_family()
        and ragged_verify_compact_enabled()
        and min_graph_bs is None
        and bool(getattr(spec, "speculative_dspark_sps_table_path", None))
    )
    return verify_width, compact_sps_eager


def _check_admission_policy() -> _AdmissionCheck:
    if is_deterministic_inference_enabled():
        return _AdmissionCheck(disable_reason="deterministic inference is enabled")
    if _is_return_routed_experts_enabled():
        return _AdmissionCheck(disable_reason="return_routed_experts is enabled")

    verify_width, compact_sps_eager = _resolve_decode_verify_width()
    if verify_width is None:
        return _AdmissionCheck(disable_reason="speculative verify width is unresolved")

    max_reqs = _bounded_max_running_requests()
    if max_reqs is None:
        max_allowed = _MAX_ROWS if compact_sps_eager else _MAX_ROWS // verify_width
        if max_allowed >= 1:
            hint = (
                f"set --max-running-requests <= {max_allowed} "
                f"for verify_width={verify_width} to enable"
            )
        else:
            hint = f"verify_width={verify_width} exceeds {_MAX_ROWS}-row path"
        return _AdmissionCheck(
            disable_reason=(
                "--max-running-requests is not explicitly bounded "
                f"({hint}; preserving full KV pool)"
            ),
            verify_width=verify_width,
            compact_sps_eager=compact_sps_eager,
        )

    min_graph_bs = _decode_cuda_graph_min_bs()
    if min_graph_bs is not None and min_graph_bs * verify_width > _MAX_ROWS:
        return _AdmissionCheck(
            disable_reason=(
                f"min decode CUDA graph batch ({min_graph_bs}) * "
                f"verify_width ({verify_width}) = {min_graph_bs * verify_width} "
                f"exceeds {_MAX_ROWS}-row path (preserving full KV pool)"
            ),
            max_running_requests=max_reqs,
            verify_width=verify_width,
            compact_sps_eager=compact_sps_eager,
        )

    if compact_sps_eager:
        if max_reqs > _MAX_ROWS:
            return _AdmissionCheck(
                disable_reason=(
                    f"max_running_requests ({max_reqs}) exceeds {_MAX_ROWS}-row "
                    "path under compact SPS (preserving full KV pool)"
                ),
                max_running_requests=max_reqs,
                verify_width=verify_width,
                compact_sps_eager=True,
            )
        return _AdmissionCheck(
            disable_reason=None,
            max_running_requests=max_reqs,
            verify_width=verify_width,
            compact_sps_eager=True,
        )

    max_rows = max_reqs * verify_width
    if max_rows > _MAX_ROWS:
        return _AdmissionCheck(
            disable_reason=(
                f"max_running_requests ({max_reqs}) * verify_width ({verify_width}) "
                f"= {max_rows} exceeds {_MAX_ROWS}-row path (preserving full KV pool)"
            ),
            max_running_requests=max_reqs,
            verify_width=verify_width,
            compact_sps_eager=False,
        )
    return _AdmissionCheck(
        disable_reason=None,
        max_running_requests=max_reqs,
        verify_width=verify_width,
        compact_sps_eager=False,
    )


def resolve_ergo_persistent_experts_enabled(
    *,
    config: Any,
    quant_config: Any,
    compute_dtype: torch.dtype,
    plan: HostBackedExpertPlan,
    windows: int = DEFAULT_WINDOWS,
) -> bool:
    if (
        not getattr(config, "num_experts", 0)
        or torch.get_default_device().type != "cuda"
        or compute_dtype != torch.bfloat16
        or not isinstance(quant_config, Mxfp4Config)
        or not quant_config.is_checkpoint_mxfp4_serialized
        or is_dp_attention_enabled()
        or use_ergo_mega_moe()
    ):
        return False
    parallel = get_parallel()
    if (
        parallel.moe_tp_size != 1
        or parallel.moe_ep_size <= 1
        or not get_moe_a2a_backend().is_none()
        or parallel.attn_tp_size != parallel.moe_ep_size
    ):
        return False
    if not ergo_persistent_experts_supported(
        hidden_size=config.hidden_size,
        intermediate_size=config.moe_intermediate_size,
        num_experts=config.num_experts,
        top_k=config.num_experts_per_tok,
        ep_size=parallel.moe_ep_size,
    ):
        return False
    slab_loader = _is_slab_load_format()
    admission = _check_admission_policy()
    policy_ok = slab_loader and admission.disable_reason is None
    fits_budget = persistent_experts_fits_budget(plan, windows=windows)
    remaining_bytes = persistent_experts_remaining_budget_bytes(plan)
    group = parallel.attn_tp_group
    if (
        group is not None
        and dist.is_initialized()
        and getattr(group, "world_size", None) == _RANKS
        and getattr(group, "rank_in_group", None) == parallel.moe_ep_rank
    ):
        slab_i, policy_i, fits_i, remaining_bytes = _group_all_reduce_min(
            group,
            [
                int(slab_loader),
                int(policy_ok),
                int(fits_budget),
                int(remaining_bytes),
            ],
        )
        slab_loader = bool(slab_i)
        policy_ok = bool(policy_i)
        fits_budget = bool(fits_i)
    required_gib = persistent_experts_total_bytes(plan.num_routed_layers, windows) / (
        1 << 30
    )
    if not slab_loader:
        if parallel.tp_rank == 0:
            raw_fmt = (
                get_model().load_format
                if get_context().is_config_namespace_published("model")
                else None
            )
            logger.info(
                "Skipping Ergo persistent experts (rank=%d, mirror %.2f GiB/rank): "
                "load_format=%r does not supply checkpoint slabs.",
                parallel.tp_rank,
                required_gib,
                getattr(raw_fmt, "value", raw_fmt),
            )
        return False
    if not policy_ok:
        if parallel.tp_rank == 0:
            reason = (
                admission.disable_reason
                or "rejected by another rank during collective admission"
            )
            logger.info(
                "Skipping Ergo persistent experts (rank=%d, mirror %.2f GiB/rank): %s.",
                parallel.tp_rank,
                required_gib,
                reason,
            )
        return False
    if not fits_budget:
        if parallel.tp_rank == 0:
            remaining_gib = remaining_bytes / (1 << 30)
            logger.info(
                "Skipping Ergo persistent experts (rank=%d): mirror requires %.2f GiB/rank, "
                "remaining GPU budget is %.2f GiB (min_free=%.2f GiB, reserved=%.2f GiB).",
                parallel.tp_rank,
                required_gib,
                remaining_gib,
                plan.min_free_gpu_bytes / (1 << 30),
                plan.reserved_gpu_bytes / (1 << 30),
            )
        return False
    rt = init_ergo_persistent_experts_runtime(
        group=group,
        ep_rank=parallel.moe_ep_rank,
    )
    if rt is None:
        return False
    if parallel.tp_rank == 0:
        remaining_after_gib = (
            remaining_bytes
            - persistent_experts_total_bytes(plan.gpu_expert_layers, windows)
        ) / (1 << 30)
        compact_suffix = ", compact_sps=True" if admission.compact_sps_eager else ""
        logger.info(
            "Enabling Ergo persistent experts (rank=%d): mirror %.2f GiB/rank, "
            "remaining GPU budget after mirror %.2f GiB "
            "(max_running_requests=%s, verify_width=%s%s).",
            parallel.tp_rank,
            required_gib,
            remaining_after_gib,
            admission.max_running_requests,
            admission.verify_width,
            compact_suffix,
        )
    return True


def _alloc_domains(nbytes: int) -> torch.Tensor:
    try:
        import deep_gemm

        ld = deep_gemm.locality_domain
        if ld.is_localization_available():
            return ld.empty_per_domain([nbytes], torch.uint8)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            f"Persistent experts: no die-local weight allocation ({exc!r}); using plain memory"
        )
    return torch.empty(2, nbytes, dtype=torch.uint8, device="cuda")


def _weight_boxes(w: torch.Tensor) -> torch.Tensor:
    rows, row_bytes = w.shape
    tiles, units = rows // 128, row_bytes // 128
    r = torch.arange(128, device=w.device)
    swizzle = (
        torch.arange(4, device=w.device)[None, :] ^ ((r[:, None] >> 1) & 3)
    ).view(1, 1, 1, 128, 4, 1)
    boxes = w.view(tiles, 128, units, 2, 4, 16).permute(0, 2, 3, 1, 4, 5)
    return torch.gather(boxes, 4, swizzle.expand(tiles, units, 2, 128, 4, 16)).reshape(
        tiles, units, 16384
    )


def _scale_chunks(s: torch.Tensor) -> torch.Tensor:
    rows, groups = s.shape
    t = s.view(rows // 128, 4, 32, groups // 4, 4).permute(0, 3, 2, 1, 4).contiguous()
    return t.view(rows // 128, groups // 8, 1024)


class ErgoPersistentExpertsWeights:
    _LEAVES = ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale")

    def __init__(self, *, rank: int, windows: int = DEFAULT_WINDOWS) -> None:
        if not 1 <= windows <= 3:
            raise ValueError(
                f"Persistent experts rank={rank}: windows must be in [1, 3], got {windows}."
            )
        self.rank = rank
        self.windows = windows
        self.window_experts = [
            ((rank - d) % _RANKS) * _BLOCK + i
            for d in range(windows)
            for i in range(_BLOCK)
        ]
        self._window_of = {e: w for w, e in enumerate(self.window_experts)}
        num_window = windows * _BLOCK
        self.images = _alloc_domains(
            num_window * _UNITS_PER_EXPERT_DOMAIN * _UNIT_BYTES
        )
        self.wimg_ptrs = torch.tensor(
            [self.images[0].data_ptr(), self.images[1].data_ptr()],
            dtype=torch.int64,
            device="cpu",
        )
        self.gain: Optional[torch.Tensor] = None
        self._loaded = {leaf: set() for leaf in self._LEAVES}

    @property
    def is_ready(self) -> bool:
        return self.gain is not None

    def has_loaded_slabs(self) -> bool:
        return any(self._loaded.values())

    def _units(self) -> torch.Tensor:
        return self.images.view(
            2, self.windows * _BLOCK, _UNITS_PER_EXPERT_DOMAIN, _UNIT_BYTES
        )

    def load_slab(
        self, *, leaf_name: str, experts: torch.Tensor, first_expert_id: int
    ) -> None:
        if leaf_name not in self._LEAVES:
            return
        units = self._units()
        for k in range(experts.shape[0]):
            win = self._window_of.get(first_expert_id + k)
            if win is None:
                continue
            piece = (
                experts[k].to("cuda", non_blocking=True).view(torch.uint8).contiguous()
            )
            if leaf_name == "up_proj":
                part, half, cols = _weight_boxes(piece), 0, slice(0, 16384)
            elif leaf_name == "up_proj_scale":
                part, half, cols = _scale_chunks(piece), 0, slice(16384, _UNIT_BYTES)
            elif leaf_name == "down_proj":
                part, half, cols = _weight_boxes(piece), 1, slice(0, 16384)
            else:
                part, half, cols = _scale_chunks(piece), 1, slice(16384, _UNIT_BYTES)
            tiles = part.shape[0] // 2
            rows = slice(512 * half, 512 * half + 512)
            for d in range(2):
                units[d, win, rows, cols] = part[tiles * d : tiles * (d + 1)].reshape(
                    512, -1
                )
            self._loaded[leaf_name].add(first_expert_id + k)

    def finalize(self, *, output_norm_scale: torch.Tensor) -> None:
        missing = {
            leaf: len(ids)
            for leaf, ids in self._loaded.items()
            if len(ids) != len(self.window_experts)
        }
        if missing:
            raise ValueError(
                f"Persistent experts window of rank {self.rank}: loaded {missing} of {len(self.window_experts)}"
            )
        index = torch.tensor(self.window_experts, device=output_norm_scale.device)
        gain = output_norm_scale.float().index_select(0, index).contiguous()
        if self.gain is None:
            self.gain = gain
        else:
            self.gain.copy_(gain)
            if self.gain.is_cuda:
                torch.cuda.current_stream(self.gain.device).synchronize()


def _group_all_reduce_min(
    group: Any, values: list[int], dev: Optional[torch.device] = None
) -> list[int]:
    cpu_group = getattr(group, "cpu_group", None)
    if cpu_group is not None:
        tensor = torch.tensor(values, dtype=torch.int64, device="cpu")
        dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=cpu_group)
        return [int(v) for v in tensor.tolist()]
    if dev is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    tensor = torch.tensor(values, dtype=torch.int64, device=dev)
    dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=group.device_group)
    return [int(v) for v in tensor.tolist()]


def _group_all_ok(group: Any, local_ok: bool, dev: torch.device) -> bool:
    return bool(_group_all_reduce_min(group, [int(local_ok)], dev)[0])


class ErgoPersistentExpertsRuntime:
    def __init__(
        self,
        *,
        ep_rank: int,
        dev: torch.device,
        ar: torch.Tensor,
        ar_handle: Any,
        peer_ptrs: list[int],
    ) -> None:
        self.rank = ep_rank
        self.sm_dom, self.num_sms_per_domain = self._sm_domains(dev)
        i64 = dict(dtype=torch.int64, device=dev)
        self.workspace = {
            "part": torch.empty(2 * 128 * 4 * 128 * 8, dtype=torch.float32, device=dev),
            "part_flag": torch.zeros(2 * 128 * 4, **i64),
            "h": torch.empty(64 * 32 * 1024, dtype=torch.uint8, device=dev),
            "hsf": torch.zeros(64 * 2048, dtype=torch.uint8, device=dev),
            "h_flag": torch.zeros(64 * 32, **i64),
            "y": torch.empty(64 * 8 * _HIDDEN, dtype=torch.bfloat16, device=dev),
            "ssq": torch.empty(64 * 8 * 64, dtype=torch.float32, device=dev),
            "y_flag": torch.zeros(64 * 64, **i64),
            "epoch": torch.zeros(4, **i64),
        }
        self._ar = ar
        self._ar_handle = ar_handle
        self.ar_peers = torch.tensor(peer_ptrs, dtype=torch.int64, device="cpu")

    @staticmethod
    def _sm_domains(dev: torch.device) -> tuple[torch.Tensor, tuple[int, int]]:
        num_sms = torch.cuda.get_device_properties(dev).multi_processor_count
        dmap = None
        try:
            import deep_gemm

            dmap = (
                deep_gemm.locality_domain.get_balanced_sm_locality_domains()
                .cpu()
                .long()
                .tolist()
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"Persistent experts: no SM die map from DeepGEMM ({exc!r}); splitting TPCs evenly"
            )
        if dmap is None or len(dmap) != num_sms:
            dmap = [(i // 2) % 2 for i in range(num_sms)]
        counts = [0, 0]
        table = []
        for d in dmap:
            table.append((d << 8) | counts[d])
            counts[d] += 1
        return torch.tensor(table, dtype=torch.int16, device=dev), (
            counts[0],
            counts[1],
        )


def init_ergo_persistent_experts_runtime(
    *, group: Any, ep_rank: int
) -> Optional[ErgoPersistentExpertsRuntime]:
    buffers = get_resources().buffers
    if _RUNTIME_BUFFER_KEY in buffers:
        return buffers[_RUNTIME_BUFFER_KEY]
    if (
        group is None
        or not dist.is_initialized()
        or group.world_size != _RANKS
        or group.rank_in_group != ep_rank
    ):
        logger.warning(
            "Persistent experts rank=%d: incompatible attention-TP/EP group "
            "(world=%s, rank_in_group=%s); falling back to standard all-reduce EP.",
            ep_rank,
            getattr(group, "world_size", None),
            getattr(group, "rank_in_group", None),
        )
        buffers[_RUNTIME_BUFFER_KEY] = None
        return None

    dev = torch.device("cuda", torch.cuda.current_device())
    symm_mem = None
    ar = None
    try:
        # lazy: private PyTorch symmetric-memory API may be absent on some builds
        import torch.distributed._symmetric_memory as symm_mem

        ar = symm_mem.empty((_AR_NUM_WORDS,), dtype=torch.int32, device=dev)
        ar.fill_(-1)
    except Exception as exc:  # noqa: BLE001
        ar = None
        logger.warning(
            "Persistent experts rank=%d: symmetric memory allocation unavailable (%r); "
            "falling back to standard all-reduce EP.",
            ep_rank,
            exc,
        )
    # rendezvous is collective: enter it only if every rank allocated.
    if not _group_all_ok(group, ar is not None, dev):
        buffers[_RUNTIME_BUFFER_KEY] = None
        return None

    ar_handle = None
    peer_ptrs: list[int] = []
    try:
        ar_handle = symm_mem.rendezvous(ar, group=group.device_group)
        peer_ptrs = [
            ar_handle.get_buffer(r, [_AR_NUM_WORDS], torch.int32).data_ptr()
            for r in range(_RANKS)
        ]
        rdv_ok = len(peer_ptrs) == _RANKS and all(ptr != 0 for ptr in peer_ptrs)
    except Exception as exc:  # noqa: BLE001
        rdv_ok = False
        logger.warning(
            "Persistent experts rank=%d: symmetric peer rendezvous unavailable (%r); "
            "falling back to standard all-reduce EP.",
            ep_rank,
            exc,
        )
    if not _group_all_ok(group, rdv_ok, dev):
        del ar_handle, ar
        buffers[_RUNTIME_BUFFER_KEY] = None
        return None

    rt = ErgoPersistentExpertsRuntime(
        ep_rank=ep_rank,
        dev=dev,
        ar=ar,
        ar_handle=ar_handle,
        peer_ptrs=peer_ptrs,
    )
    torch.cuda.synchronize()
    barrier_group = getattr(group, "cpu_group", None) or group.device_group
    dist.barrier(group=barrier_group)
    buffers[_RUNTIME_BUFFER_KEY] = rt
    if ep_rank == 0:
        logger.info(
            "Persistent experts runtime: %d SMs over dies %s, all-reduce area %.1f MiB",
            sum(rt.num_sms_per_domain),
            rt.num_sms_per_domain,
            _AR_NUM_WORDS * 4 / (1 << 20),
        )
    return rt


def resolve_ergo_persistent_experts_runtime(
    *,
    weights: Optional[ErgoPersistentExpertsWeights],
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
    topk_config: TopKConfig,
) -> Optional[ErgoPersistentExpertsRuntime]:
    if (
        weights is None
        or not weights.is_ready
        or hidden_states.dtype != torch.bfloat16
        or not 1 <= hidden_states.shape[0] <= _MAX_ROWS
    ):
        return None
    mode = forward_batch.forward_mode
    if not (mode.is_decode() or mode.is_target_verify()):
        return None
    rt = get_resources().buffers.get(_RUNTIME_BUFFER_KEY)
    if rt is None:
        return None
    if is_deterministic_inference_enabled():
        return None
    if _select_experts_hooks_active(topk_config):
        return None
    return rt


def can_use_ergo_persistent_experts(
    *,
    weights: Optional[ErgoPersistentExpertsWeights],
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
    topk_config: TopKConfig,
) -> bool:
    return (
        resolve_ergo_persistent_experts_runtime(
            weights=weights,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
            topk_config=topk_config,
        )
        is not None
    )


def forward_ergo_persistent_experts(
    *,
    weights: ErgoPersistentExpertsWeights,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    router_bias: torch.Tensor,
    shared_partial: Optional[torch.Tensor],
    routed_scaling_factor: float,
    eps: float,
    runtime: Optional[ErgoPersistentExpertsRuntime] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    # lazy: avoids loading JIT kernel registry during model construction
    from sglang.kernels.ops.communication.ergo_persistent_experts import (
        ergo_persistent_experts,
    )

    rt = (
        runtime
        if runtime is not None
        else get_resources().buffers.get(_RUNTIME_BUFFER_KEY)
    )
    if rt is None:
        raise RuntimeError(
            f"Persistent experts (rank={weights.rank}) must be initialized before forward."
        )
    x = hidden_states.contiguous()
    out = torch.empty_like(x)
    shared = shared_partial.contiguous() if shared_partial is not None else None
    shared_out = torch.empty_like(shared) if shared is not None else None
    ergo_persistent_experts(
        wimg_ptrs=weights.wimg_ptrs,
        sm_dom=rt.sm_dom,
        num_sms_per_domain=rt.num_sms_per_domain,
        logits=router_logits.contiguous(),
        bias=router_bias,
        x=x,
        gain=weights.gain,
        workspace=rt.workspace,
        out=out,
        ar_peers=rt.ar_peers,
        shared=shared,
        shared_out=shared_out,
        rank=rt.rank,
        windows=weights.windows,
        routed_scaling_factor=routed_scaling_factor,
        eps=eps,
    )
    return out, shared_out
