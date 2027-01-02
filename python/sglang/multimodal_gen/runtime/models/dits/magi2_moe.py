# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import hashlib
import os
import socket
import time
import weakref
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.distributed import get_replica_group
from sglang.multimodal_gen.runtime.loader.weight_readers.parallel_safetensors import (
    DIRECT_IO_ALIGN,
    open_for_read,
    page_cache_is_hot,
    pread_into,
    round_up,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context,
    request_allows,
)
from sglang.multimodal_gen.runtime.models.dits import magi2_npu
from sglang.multimodal_gen.runtime.utils.device_errors import FatalDistributedForward
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Rows any EP rank may receive per MoE exchange. Bounds the HCCL All-to-All
# amplification at 250 frames (V15 review: 72 -> 504 exchanges per step).
_NPU_MAX_OWNED_ROWS = 32768

# gate * sigmoid(alpha * gate) * (up + 1), gate clamped above and up both ways;
# swiglu_no_interleaved_with_alpha_and_limit in the Triton runner.
SWIGLU7_ALPHA = 1.702
SWIGLU7_LIMIT = 7.0

# The reference router L1-normalizes with this epsilon. sglang's single-head
# router uses 1e-20, which is a visible difference at bf16 score magnitudes.
ROUTE_NORM_EPS = 1e-12

# moe_align_block_size runs 1024 threads and writes prefix[num_experts], so more
# than this takes an illegal memory access. Experts run in head chunks that fit.
MAX_KERNEL_EXPERTS = 1023


# Stable within one host and different across hosts, so peers can tell whether
# they share NVML's view of the devices.
_HOST_TAG = int.from_bytes(
    hashlib.blake2b(socket.gethostname().encode(), digest_size=8).digest(),
    "big",
    signed=True,
)

# Per-(device, stream) reusable scratch dicts for CUDA/HIP MoE grouped GEMMs and
# ROCm SDMA send staging. Strictly bounded to 1 live copy per stream (single-head
# intermediate + single x-sized staging buffer), never shared across streams or
# during stream capture / BCG, eliminating tens of GB/step of allocator churn.
_MOE_WORKSPACES: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
_HIP_SDMA_SEND_SCRATCH: dict[tuple[int, int], torch.Tensor] = {}
_HIP_SDMA_SEND_IN_USE: set[tuple[int, int]] = set()
_HIP_SDMA_MOE_ACTIVE: set[tuple[int, int]] = set()


def _stream_key(device: torch.device) -> tuple[int, int]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return idx, int(torch.cuda.current_stream(idx).cuda_stream)


def _is_graph_mode() -> bool:
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        is_in_breakable_cuda_graph,
    )

    return is_in_breakable_cuda_graph() or torch.cuda.is_current_stream_capturing()


def _active_graph_owner() -> object | None:
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        get_breakable_capture_recorder,
    )

    recorder = get_breakable_capture_recorder()
    return recorder.cuda_graph if recorder is not None else None


def _get_moe_workspace(device: torch.device) -> dict[str, torch.Tensor]:
    if _is_graph_mode():
        return {}
    return _MOE_WORKSPACES.setdefault(_stream_key(device), {})


@contextmanager
def _lease_hip_sdma_send_scratch(device: torch.device, numel: int, dtype: torch.dtype):
    """Lease the per-(device, stream) SDMA send buffer; allocates fresh on reentrancy.

    Callers may pass ``retire_on_exit`` via the yielded ``(tensor, retire_fn)`` or
    by detaching on unconfirmed DMA unwind so timed-out sends never share storage
    with subsequent exchanges.
    """
    nbytes = numel * dtype.itemsize
    if _is_graph_mode():
        yield torch.empty((numel,), dtype=dtype, device=device)
        return
    key = _stream_key(device)
    if key in _HIP_SDMA_SEND_IN_USE:
        yield torch.empty((numel,), dtype=dtype, device=device)
        return
    buf = _HIP_SDMA_SEND_SCRATCH.get(key)
    if buf is None or buf.numel() < nbytes or buf.device != device:
        buf = torch.empty((nbytes,), dtype=torch.uint8, device=device)
        _HIP_SDMA_SEND_SCRATCH[key] = buf
    _HIP_SDMA_SEND_IN_USE.add(key)
    try:
        yield buf.narrow(0, 0, nbytes).view(dtype)
    finally:
        _HIP_SDMA_SEND_IN_USE.discard(key)


def _retire_hip_sdma_send_scratch(device: torch.device) -> None:
    """Drop the cached send-scratch entry so an unconfirmed SDMA buffer is never reused."""
    _HIP_SDMA_SEND_SCRATCH.pop(_stream_key(device), None)


def clear_moe_workspace() -> None:
    """Release reusable CUDA/HIP MoE workspaces and SDMA send staging buffers."""
    _MOE_WORKSPACES.clear()
    _HIP_SDMA_SEND_SCRATCH.clear()
    _HIP_SDMA_SEND_IN_USE.clear()
    _HIP_SDMA_MOE_ACTIVE.clear()


def _peer_devices(peers: list[torch.Tensor]) -> list[int]:
    """The peers' physical device ids, or an empty list when the group is not one
    host's worth of distinct devices.

    NVML only answers about this host, and a device id names different GPUs on
    different hosts, so a group that spans hosts cannot be queried at all.
    """
    hosts = {int(peer[1].item()) for peer in peers}
    devices = [int(peer[0].item()) for peer in peers]
    # A repeated id within one host means two ranks share a GPU, which no
    # exchange can represent either.
    if -1 in devices or len(hosts) != 1 or len(set(devices)) != len(devices):
        return []
    return devices


@functools.lru_cache(maxsize=None)
def _exchange_group_is_nvlink(group: dist.ProcessGroup) -> bool:
    """Whether every pair in ``group`` is NVLink-connected; identical on every rank.

    Peers, not the node: NVML only answers about this host's devices, so a group
    whose ranks sit on different hosts is never fully NVLink-connected and its
    device ids are not comparable across ranks.
    """
    from sglang.multimodal_gen.runtime.platforms import current_platform

    if not current_platform.is_cuda():
        return False
    from sglang.multimodal_gen.runtime.platforms.cuda import with_nvml_context
    from sglang.multimodal_gen.third_party import pynvml

    @with_nvml_context
    def physical_id():
        # CUDA ordinals can differ across ranks with distinct visibility masks.
        uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        handle = pynvml.nvmlDeviceGetHandleByUUID("GPU-" + uuid.removeprefix("GPU-"))
        return pynvml.nvmlDeviceGetIndex(handle)

    try:
        device_id = physical_id()
    except (pynvml.NVMLError, RuntimeError, ValueError) as exc:
        logger.warning("MAGI-2 could not identify the local GPU: %s", exc)
        device_id = -1

    own = torch.tensor([device_id, _HOST_TAG], dtype=torch.int64, device="cuda")
    peers = [torch.zeros_like(own) for _ in range(dist.get_world_size(group=group))]
    dist.all_gather(peers, own, group=group)
    try:
        linked = _peers_are_nvlink(peers, current_platform.is_full_nvlink)
    except pynvml.NVMLError as exc:
        logger.warning("MAGI-2 NVLink probe failed: %s", exc)
        linked = False
    # Preview also uses this result to choose its collective schedule.
    vote = own[0].fill_(int(linked))
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=group)
    return bool(vote.item())


@functools.lru_cache(maxsize=None)
def _direct_ep_supported(group: dist.ProcessGroup, device: torch.device) -> bool:
    from sglang.kernels.ops.diffusion.common.platform import cuda_device_capability

    if torch.version.hip is not None or dist.get_backend(group) != dist.Backend.NCCL:
        return False
    # Probe topology and SM capability on every peer before voting so mixed or
    # asymmetric NVML groups agree on the same collective schedule.
    linked = _exchange_group_is_nvlink(group)
    supported = cuda_device_capability(device) in ((9, 0), (10, 0), (10, 3))
    ready = torch.tensor(int(linked and supported), device=device, dtype=torch.int32)
    dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=group)
    return bool(ready.item())


def _peers_are_nvlink(peers: list[torch.Tensor], is_full_nvlink) -> bool:
    """The group-wide decision, from the all-gathered (device, host) pairs."""
    devices = _peer_devices(peers)
    # An empty handle list would read as "no pair to check", i.e. fully connected.
    return bool(devices) and is_full_nvlink(sorted(devices))


def resolve_pipeline_groups(
    *, local_heads: int, preferred: int, group: dist.ProcessGroup | None
) -> int:
    """Head groups an exchange over ``local_heads`` is split into; 1 keeps it sequential.

    0 or 1 is off, N >= 2 is forced, and -1 picks ``preferred`` unless the
    exchange's own peers are fully NVLink-connected.
    """
    requested = envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS
    # The exchanges are not traceable, so a compiling block keeps the
    # sequential path, as every other consumer of this knob does.
    if torch.compiler.is_compiling():
        return 1
    if requested in (0, 1) or local_heads < 2:
        return 1
    if requested < 0:
        # Measured on magi-2-preview: pipelining wins on a PCIe exchange and loses
        # on an NVLink one, where the exchange is too cheap to hide.
        if group is None or _exchange_group_is_nvlink(group):
            return 1
        groups = preferred
    else:
        groups = min(requested, local_heads)
    while groups > 1 and local_heads % groups:
        groups -= 1
    return groups


class DerivedWeight:
    """Reuse derived weights while their source storage and versions match."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self._key = None
        self._value = None

    def get(self, build, *sources):
        # Inference tensors allow in-place writes without a version bump.
        if any(t.is_inference() for t in sources):
            return build()
        key = tuple((t.data_ptr(), t._version, t.shape) for t in sources)
        if key != self._key:
            self._value = build()
            self._key = key
        return self._value


class Magi2MultiHeadRouter(nn.Module):
    """``gate`` is ``[num_heads * num_experts, head_dim]``; returned ids are flattened global ids."""

    def __init__(
        self,
        *,
        num_heads: int,
        num_experts: int,
        head_dim: int,
        top_k: int,
        route_scale: float,
        score_func: str = "sigmoid",
        route_norm: bool = True,
        sorted_topk: bool = False,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_experts = num_experts
        self.head_dim = head_dim
        self.top_k = top_k
        self.route_scale = route_scale
        self.score_func = score_func
        self.route_norm = route_norm
        self.sorted_topk = sorted_topk
        self.use_bf16x3 = envs.SGLANG_MAGI2_SM103_BF16X3_ROUTER

        self.gate = nn.Parameter(
            torch.empty(num_heads * num_experts, head_dim, dtype=torch.float32)
        )
        # Aux-loss-free balancing: steers selection only, never the returned weights.
        self.register_buffer(
            "expert_bias",
            torch.zeros(num_heads * num_experts, dtype=torch.float32),
            persistent=True,
        )
        # bf16x3 split of the fp32 gate for the fused CUDA/HIP router, plus
        # contiguous per-head slices for bidirectional H-head SDMA overlap.
        self._gate_bf16x3 = DerivedWeight()
        self._gate_bf16x3_per_head = DerivedWeight()

    def _head_gate3_and_bias(self, head: int) -> tuple[torch.Tensor, torch.Tensor]:
        from sglang.kernels.ops.diffusion import magi2_split_bf16x3

        e = self.num_experts
        h_total = self.num_heads

        def _build():
            gate3 = self._gate_bf16x3.get(
                lambda: magi2_split_bf16x3(self.gate), self.gate
            )
            return tuple(
                gate3[:, h * e : (h + 1) * e, :].contiguous() for h in range(h_total)
            )

        per_head = self._gate_bf16x3_per_head.get(_build, self.gate)
        return per_head[head], self.expert_bias[head * e : (head + 1) * e]

    def route_head_ranked(
        self,
        tokens_h: torch.Tensor,
        head: int,
    ):
        """Fused single-head routing on contiguous ``[T, D]`` tokens (local IDs 0..E-1)."""
        if not (
            tokens_h.is_cuda
            and tokens_h.dtype == torch.bfloat16
            and self.score_func == "sigmoid"
        ):
            return None
        from sglang.kernels.ops.diffusion import magi2_route_tokens

        gate3_h, bias_h = self._head_gate3_and_bias(head)
        t_c = tokens_h if tokens_h.is_contiguous() else tokens_h.contiguous()
        return magi2_route_tokens(
            t_c.unsqueeze(1),
            gate3_h,
            bias_h,
            self.top_k,
            self.route_scale,
            self.route_norm,
            ROUTE_NORM_EPS,
            torch.int32,
            with_ranks=True,
        )

    def _can_route_base(self, tokens):
        return (
            tokens.is_cuda
            and (torch.version.cuda is not None or torch.version.hip is not None)
            and self.score_func == "sigmoid"
            and self.top_k == 8
        )

    def _try_route_base_hip(self, tokens, bias, head, fast_fp8_tier, workspace):
        """Share HIP dispatch between per-head SDMA and multi-head routing."""
        e = self.num_experts
        if not (
            torch.version.hip is not None
            and tokens.dtype == torch.bfloat16
            and not torch.is_grad_enabled()
            and self.head_dim % 64 == 0
            and 16 <= e <= 256
            and (e & (e - 1)) == 0
        ):
            return None
        from sglang.kernels.ops.diffusion.routing.magi2_route_triton import (
            magi2_route_base_hip,
            magi2_split_bf16x3,
        )

        if head is None:
            gate3 = self._gate_bf16x3.get(
                lambda: magi2_split_bf16x3(self.gate), self.gate
            )
        else:
            gate3, _ = self._head_gate3_and_bias(head)
        args = (
            gate3,
            bias,
            self.top_k,
            self.route_scale,
            self.route_norm,
            ROUTE_NORM_EPS,
        )
        if not fast_fp8_tier:
            return magi2_route_base_hip(tokens, *args)
        from sglang.kernels.ops.diffusion.routing.magi2_route_gfx950_jit import (
            can_use_magi2_route_gfx950,
        )

        contiguous = tokens.contiguous()
        if can_use_magi2_route_gfx950(contiguous, gate3, bias, self.top_k):
            routed = magi2_route_base_hip(contiguous, *args)
            if routed is not None:
                return routed
        from sglang.kernels.ops.diffusion.gemm.magi2_moe_triton import (
            magi2_route_base_fast_hip,
        )

        return magi2_route_base_fast_hip(
            tokens, *args, terms=3, fast_sig=False, workspace=workspace
        )

    def route_head_base_ranked(
        self,
        tokens_h: torch.Tensor,
        head: int,
        *,
        fast_fp8_tier: bool = False,
        workspace: dict | None = None,
    ):
        """Single-head Base routing on [T,D] tokens with local expert IDs."""
        if not self._can_route_base(tokens_h):
            return None
        tokens = tokens_h.contiguous()
        rows = slice(head * self.num_experts, (head + 1) * self.num_experts)
        bias = self.expert_bias[rows]
        routed = self._try_route_base_hip(
            tokens.unsqueeze(1), bias, head, fast_fp8_tier, workspace
        )
        if routed is None:
            from sglang.kernels.ops.diffusion import magi2_route_post_exact

            with torch.amp.autocast(tokens.device.type, enabled=False):
                logits = torch.mm(
                    tokens.float(), self.gate[rows].float().transpose(0, 1)
                )
            routed = magi2_route_post_exact(
                logits.unsqueeze(0),
                bias,
                self.top_k,
                self.route_scale,
                self.route_norm,
                ROUTE_NORM_EPS,
            )
        return None if routed is None else tuple(t[0] for t in routed)

    def route_head_torch(
        self, tokens_h: torch.Tensor, head: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact single-head PyTorch fallback returning local expert IDs ``0..E-1``."""
        e = self.num_experts
        rows = slice(head * e, (head + 1) * e)
        with torch.amp.autocast(tokens_h.device.type, enabled=False):
            logits = torch.mm(tokens_h.float(), self.gate[rows].float().transpose(0, 1))
        scores = (
            F.softmax(logits, dim=-1)
            if self.score_func == "softmax"
            else logits.sigmoid()
        )
        biased = scores + self.expert_bias[rows]
        topk_ids = torch.topk(biased, k=self.top_k, dim=-1, sorted=self.sorted_topk)[1]
        topk_weights = scores.gather(-1, topk_ids)
        if self.route_norm and self.top_k > 1:
            topk_weights = F.normalize(topk_weights, p=1, dim=-1, eps=ROUTE_NORM_EPS)
        topk_weights = topk_weights * self.route_scale
        return topk_ids.to(torch.int32), topk_weights

    def route_ranked(self, tokens: torch.Tensor, *, with_ranks: bool = True):
        """Fused routing returns local IDs, weights, ranks and expert counts."""
        if not (
            tokens.is_cuda
            and tokens.dtype == torch.bfloat16
            and self.score_func == "sigmoid"
        ):
            return None
        from sglang.kernels.ops.diffusion import magi2_route_tokens, magi2_split_bf16x3

        gate3 = self._gate_bf16x3.get(lambda: magi2_split_bf16x3(self.gate), self.gate)
        return magi2_route_tokens(
            tokens,
            gate3,
            self.expert_bias,
            self.top_k,
            self.route_scale,
            self.route_norm,
            ROUTE_NORM_EPS,
            torch.int32,
            with_ranks=with_ranks,
        )

    def route_base_ranked(
        self,
        tokens: torch.Tensor,
        *,
        fast_fp8_tier: bool = False,
        workspace: dict | None = None,
    ):
        """Base logits, ascending ID sort and per-head atomic histogram."""
        if not self._can_route_base(tokens):
            return None
        routed = self._try_route_base_hip(
            tokens, self.expert_bias, None, fast_fp8_tier, workspace
        )
        if routed is not None:
            return routed
        from sglang.kernels.ops.diffusion import magi2_route_post_exact

        return magi2_route_post_exact(
            self._base_logits(tokens),
            self.expert_bias,
            self.top_k,
            self.route_scale,
            self.route_norm,
            ROUTE_NORM_EPS,
        )

    def _base_logits(self, tokens: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.diffusion.common.platform import is_cuda_sm

        heads, experts = self.num_heads, self.num_experts
        if (
            self.use_bf16x3
            and request_allows("high")
            and (heads, experts, self.head_dim) == (4, 256, 512)
            and tokens.dtype == torch.bfloat16
            and tokens.is_contiguous()
            and 0 < tokens.numel() < 2**31
            and (is_cuda_sm(9, tokens.device) or is_cuda_sm(10, tokens.device))
        ):
            from sglang.kernels.ops.diffusion import (
                magi2_sm103_router_logits,
                magi2_split_bf16x3,
            )

            gate3 = self._gate_bf16x3.get(
                lambda: magi2_split_bf16x3(self.gate), self.gate
            )
            return magi2_sm103_router_logits(tokens, gate3)

        with torch.amp.autocast(tokens.device.type, enabled=False):
            gate = self.gate.view(heads, experts, self.head_dim).transpose(1, 2)
            return torch.bmm(tokens.float().transpose(0, 1), gate.float())

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Rows are token-major so a later view collapses the head axis back into the hidden axis."""
        num_tokens = tokens.shape[0]
        heads, experts = self.num_heads, self.num_experts

        routed = None
        if (
            magi2_npu.is_npu_tensor(tokens)
            and (self.head_dim, experts, self.top_k) == (512, 256, 8)
            and self.score_func == "sigmoid"
            and request_allows("high")
        ):
            routed = magi2_npu.try_mhmoe_route(self, tokens)
        if routed is not None:
            topk_ids, topk_weights = routed
        else:
            with torch.amp.autocast(tokens.device.type, enabled=False):
                per_head = tokens.float().transpose(0, 1)
                gate = self.gate.view(heads, experts, self.head_dim).transpose(1, 2)
                logits = torch.bmm(per_head, gate.float())

            scores = (
                F.softmax(logits, dim=-1)
                if self.score_func == "softmax"
                else logits.sigmoid()
            )

            biased = scores + self.expert_bias.view(heads, 1, experts)
            topk_ids = torch.topk(
                biased, k=self.top_k, dim=-1, sorted=self.sorted_topk
            )[1]
            topk_weights = scores.gather(-1, topk_ids)
            if self.route_norm and self.top_k > 1:
                topk_weights = F.normalize(
                    topk_weights, p=1, dim=-1, eps=ROUTE_NORM_EPS
                )
            topk_weights = topk_weights * self.route_scale

        head_offset = (
            torch.arange(heads, device=tokens.device, dtype=topk_ids.dtype) * experts
        )
        topk_ids = topk_ids + head_offset.view(heads, 1, 1)

        topk_ids = topk_ids.transpose(0, 1).reshape(num_tokens * heads, self.top_k)
        topk_weights = topk_weights.transpose(0, 1).reshape(
            num_tokens * heads, self.top_k
        )
        return topk_ids, topk_weights


# Keep host weights immutable even for simultaneous or interrupted forwards.
_prefetch_state = ContextVar("magi2_prefetched_experts", default=None)
_prefetch_metrics_acc = {"acquire_wait_s": 0.0}
_PREFETCH_CHUNK = 32 << 20


def acquire_experts(experts):
    state = _prefetch_state.get()
    if state is None:
        return None, None, None
    pending, submit, take_head = state[0], state[1], state[2]
    resident_slots = state[3] if len(state) > 3 else None
    resident_events = state[4] if len(state) > 4 else None
    res_keys = state[5] if len(state) > 5 else set()
    # Resident path (layer mode only): if this unit is resident, return resident slot directly.
    if take_head is None and resident_slots is not None and (id(experts), 0) in res_keys:
        slot = resident_slots.get((id(experts), 0))
        if slot is not None:
            ev = (resident_events or {}).get((id(experts), 0))
            if ev is not None:
                torch.cuda.current_stream().wait_event(ev)
            return slot, None, None
    if (experts, 0) not in pending:
        return None, None, None
    if take_head is not None:
        return None, None, functools.partial(take_head, experts)
    _t0 = time.perf_counter()
    upload = pending.pop((experts, 0))
    try:
        ready, packed = upload.result()
    except Exception as exc:
        # Peers have gathered their tokens and may already be waiting in scatter.
        if dist.is_initialized() and get_replica_group().world_size > 1:
            raise FatalDistributedForward("MAGI-2 expert upload failed") from exc
        raise
    torch.cuda.current_stream().wait_event(ready)
    _wait = time.perf_counter() - _t0
    try:
        _prefetch_metrics_acc["acquire_wait_s"] += _wait
    except Exception:
        pass
    return packed, submit, None


class ExpertPrefetch:
    """Overlap uploads of CPU-backed INT4 or NVFP4 experts with MoE compute."""

    def __init__(self, experts, *, expert_files=None, heads=1, resident_budget_bytes=0):
        self.experts = experts
        self.heads = heads
        self._direct = set()
        self._chunk = (8 << 20) if heads > 1 else _PREFETCH_CHUNK
        # The single upload worker can share a cursor per shard. Keep the same
        # file open across steps even if the checkpoint path is replaced.
        files = {}
        self._expert_files = {}
        for tensor, (path, offset) in (expert_files or {}).items():
            if path not in files:
                if heads > 1:
                    fd, direct = open_for_read(path, not page_cache_is_hot(path))
                    files[path] = os.fdopen(fd, "rb", buffering=0)
                    if direct:
                        self._direct.add(files[path])
                else:
                    files[path] = open(path, "rb")
                weakref.finalize(self, files[path].close)
            self._expert_files[tensor] = files[path], offset
        self._lock = Lock()
        self._staging = None
        self._inflight = [None, None]
        self._slot = 0
        self._resident_budget_bytes = int(resident_budget_bytes or 0)
        self._metrics_enabled = bool(envs.SGLANG_MAGI2_PREFETCH_METRICS)
        self._metrics = {
            "steps": 0,
            "units_considered": 0,
            "units_uploaded": 0,
            "units_resident_skip": 0,
            "bytes_uploaded": 0,
            "upload_wall_s": 0.0,
            "acquire_wait_s": 0.0,
        }
        self._resident_keys = None
        self._resident_slots = None
        self._resident_events = {}
        self._resident_uploaded = False
        # PR C: per-unit metrics for V_i ranking.
        self._unit_metrics = {}  # (id(expert), head) -> {bytes, upload_s, count}

    def _weights(self, expert):
        if self.heads == 1:
            return expert.host
        # Keep NVFP4 global scales live for all heads in the SM120 wrapper.
        return tuple(t for t in expert.host if t.ndim > 1)

    def _compute_resident_keys(self):
        """Return set of (id(expert), head) for resident units under budget.

        PR C: if per-unit metrics are available, rank by V_i =
        upload_time / bytes (descending). Otherwise fall back to fixed
        expert-major, head-minor order.
        """
        if self._resident_budget_bytes <= 0:
            return set()
        sample = self.experts[0]
        unit_size = sum(
            (t.nbytes // self.heads if self.heads > 1 else t.nbytes)
            for t in self._weights(sample)
        )
        if unit_size <= 0:
            return set()
        max_units = self._resident_budget_bytes // unit_size
        total_units = len(self.experts) * self.heads
        max_units = min(max_units, total_units)
        if max_units <= 0:
            return set()

        candidates = []
        for expert in self.experts:
            for h in range(self.heads):
                _key = (id(expert), h)
                _um = self._unit_metrics.get(_key)
                if _um and _um.get("count", 0) > 0:
                    _v = _um["upload_s"] / max(_um["bytes"], 1)
                else:
                    _v = 0.0
                candidates.append((_key, _v))

        has_metrics = any(
            self._unit_metrics.get(k, {}).get("count", 0) > 0 for k, _ in candidates
        )
        if has_metrics:
            candidates.sort(key=lambda x: x[1], reverse=True)

        keys = set()
        for _key, _ in candidates[:max_units]:
            keys.add(_key)
        return keys

    @torch.no_grad()
    def _upload(self, stream, free, src, dst, head):
        _t0 = time.perf_counter() if self._metrics_enabled else None
        with torch.cuda.device(stream.device), torch.cuda.stream(stream):
            stream.wait_event(free)
            for cpu, gpu in zip(self._weights(src), dst, strict=True):
                file, start = self._expert_files.get(cpu, (None, 0))
                start += head * gpu.nbytes
                if file is not None and file not in self._direct:
                    file.seek(start)
                target = gpu.view(torch.uint8).view(-1)
                for offset in range(0, gpu.nbytes, self._chunk):
                    i = self._slot
                    self._slot ^= 1
                    if self._inflight[i] is not None:
                        self._inflight[i].synchronize()
                    else:
                        self._inflight[i] = torch.cuda.Event()
                    size = min(self._chunk, gpu.nbytes - offset)
                    buf = self._staging[i]
                    host = buf[:size]
                    if file in self._direct:
                        pos = start + offset
                        pad = pos % DIRECT_IO_ALIGN
                        shift = -buf.data_ptr() % DIRECT_IO_ALIGN
                        aligned = buf[
                            shift : shift + round_up(pad + size, DIRECT_IO_ALIGN)
                        ]
                        n = pread_into(
                            file.fileno(),
                            memoryview(aligned.numpy()),
                            pos - pad,
                            pad + size,
                            is_direct=True,
                        )
                        if n < pad + size:
                            # Use the original mapping even if the path was replaced.
                            if os.fstat(file.fileno()).st_size < pos + size:
                                raise OSError(f"Truncated expert shard at byte {pos}")
                            del self._expert_files[cpu]
                            file = None
                        else:
                            host = aligned[pad : pad + size]
                    elif file is not None and file.readinto(host.numpy()) != size:
                        raise OSError(
                            f"Short read in {file.name} at byte {start + offset}"
                        )
                    if file is None:
                        begin = head * gpu.nbytes + offset
                        part = cpu.view(torch.uint8).view(-1)[begin : begin + size]
                        np.copyto(host.numpy(), part.numpy(), casting="no")
                    target[offset : offset + size].copy_(host, non_blocking=True)
                    self._inflight[i].record(stream)
            if self._metrics_enabled:
                _bytes = sum(int(t.nbytes) for t in dst) if isinstance(dst, (tuple, list)) else int(getattr(dst, 'nbytes', 0))
                self._metrics["units_uploaded"] += 1
                self._metrics["bytes_uploaded"] += _bytes
                _elapsed = time.perf_counter() - _t0
                self._metrics["upload_wall_s"] += _elapsed
                # PR C: per-unit metrics.
                _key = (id(src), head)
                _um = self._unit_metrics.setdefault(_key, {"bytes": 0, "upload_s": 0.0, "count": 0})
                _um["bytes"] = _bytes
                _um["upload_s"] += _elapsed
                _um["count"] += 1
            return stream.record_event(), dst

    @contextmanager
    def run(self, device):
        if not self._lock.acquire(blocking=False):
            token = _prefetch_state.set(None)
            try:
                yield
            finally:
                _prefetch_state.reset(token)
            return
        try:
            template = self._weights(self.experts[0])
            if self.heads > 1:
                template = tuple(t[: len(t) // self.heads] for t in template)
            stream = torch.cuda.Stream(device=device)
            compute = torch.cuda.current_stream(device)
            slots = []
            try:
                if self._staging is None:
                    self._staging = torch.empty(
                        (2, self._chunk + (2 * DIRECT_IO_ALIGN if self._direct else 0)),
                        dtype=torch.uint8,
                        device="cpu",
                        pin_memory=True,
                    )
                # The copy worker runs outside the caller’s inference-mode context.
                with torch.inference_mode(False):
                    for _ in range(2):
                        slots.append(
                            tuple(torch.empty_like(t, device=device) for t in template)
                        )
            except torch.OutOfMemoryError:
                slots.clear()
                logger.warning(
                    "MAGI-2 expert prefetch out of memory, streaming by head"
                )
                yield
                return

            pending = {}
            if self._resident_budget_bytes > 0 and self._resident_keys is None:
                self._resident_keys = self._compute_resident_keys()
            _res_keys = self._resident_keys or set()
            if self._metrics_enabled:
                self._metrics["steps"] += 1
                self._metrics["units_considered"] += len(self.experts) * self.heads
                if self._resident_uploaded:
                    self._metrics["units_resident_skip"] += len(_res_keys)
                global _prefetch_metrics_acc
                _prefetch_metrics_acc = {"acquire_wait_s": 0.0}
            queue = (
                (src, h) for src in self.experts for h in range(self.heads)
                if (id(src), h) not in _res_keys
            )

            def submit(slot):
                key = next(queue, None)
                if key is not None:
                    src, head = key
                    pending[key] = worker.submit(
                        self._upload, stream, compute.record_event(), src, slot, head
                    )

            previous = None

            def take_head(src, head):
                nonlocal previous
                _key = (id(src), head)
                # Resident: return resident slot, no upload/submit needed.
                if _res_keys and _key in _res_keys and self._resident_slots is not None:
                    _slot = self._resident_slots.get(_key)
                    if _slot is not None:
                        _ev = (self._resident_events or {}).get(_key)
                        if _ev is not None:
                            compute.wait_event(_ev)
                        # Still submit previous transient slot if any.
                        if previous is not None and (id(previous) not in [id(s) for s in (self._resident_slots or {}).values()]):
                            submit(previous)
                        previous = _slot
                        return previous
                # The previous head's kernels have now been enqueued on compute.
                if previous is not None:
                    submit(previous)
                ready, previous = pending.pop((src, head)).result()
                compute.wait_event(ready)
                return previous

            token = _prefetch_state.set(
                (pending, submit, take_head if self.heads > 1 else None, self._resident_slots, self._resident_events, _res_keys)
            )
            try:
                with ThreadPoolExecutor(max_workers=1) as worker:
                    # Upload resident units on first run (PR B).
                    if self._resident_keys and self._resident_slots is None:
                        try:
                            with torch.inference_mode(False):
                                _template = self._weights(self.experts[0])
                                if self.heads > 1:
                                    _template = tuple(t[: len(t) // self.heads] for t in _template)
                                self._resident_slots = {}
                                self._resident_events = {}
                                _res_pending = {}
                                for _key in self._resident_keys:
                                    _eid, _h = _key
                                    _exp = None
                                    for _e in self.experts:
                                        if id(_e) == _eid:
                                            _exp = _e
                                            break
                                    if _exp is None:
                                        continue
                                    _slot = tuple(torch.empty_like(t, device=device) for t in _template)
                                    self._resident_slots[_key] = _slot
                                    self._resident_events[_key] = torch.cuda.Event()
                                    _res_pending[_key] = worker.submit(
                                        self._upload, stream, compute.record_event(), _exp, _slot, _h,
                                    )
                            # Wait for all resident uploads to complete.
                            for _key, _fut in _res_pending.items():
                                try:
                                    _ready, _dst = _fut.result()
                                    self._resident_events[_key] = _ready
                                except Exception as _exc:
                                    logger.warning("Resident upload failed: %s", _exc)
                                    # Drain remaining futures.
                                    for _k, _f in _res_pending.items():
                                        try:
                                            _f.result()
                                        except Exception:
                                            pass
                                    self._resident_budget_bytes = 0
                                    self._resident_keys = set()
                                    self._resident_slots = None
                                    self._resident_events = {}
                                    break
                            self._resident_uploaded = True
                        except torch.OutOfMemoryError:
                            logger.warning("MAGI-2 resident prefetch OOM, disabling residency")
                            # Drain pending uploads.
                            for _k, _f in list(_res_pending.items()) if '_res_pending' in dir() else []:
                                try:
                                    _f.result()
                                except Exception:
                                    pass
                            self._resident_budget_bytes = 0
                            self._resident_keys = set()
                            self._resident_slots = None
                            self._resident_events = {}
                    # Publish resident state to context var now that slots are ready.
                    if self._resident_slots is not None:
                        _prefetch_state.reset(token)
                        token = _prefetch_state.set(
                            (pending, submit, take_head if self.heads > 1 else None, self._resident_slots, self._resident_events, _res_keys)
                        )
                    # The upload futures own the slots until their last MoE use.
                    # Holding them through the trailing dense blocks wastes VRAM.
                    while slots:
                        submit(slots.pop())
                    yield
            finally:
                _prefetch_state.reset(token)
                compute.wait_stream(stream)
                pending.clear()
                if self._metrics_enabled:
                    self._metrics["acquire_wait_s"] += _prefetch_metrics_acc.get("acquire_wait_s", 0.0)
                    m = self._metrics
                    logger.info(
                        "[magi2-prefetch-metrics] steps=%d considered=%d uploaded=%d "
                        "resident_skip=%d bytes=%d upload_wall=%.3fs acquire_wait=%.3fs",
                        m["steps"], m["units_considered"], m["units_uploaded"],
                        m["units_resident_skip"], m["bytes_uploaded"],
                        m["upload_wall_s"], m["acquire_wait_s"],
                    )
        finally:
            self._lock.release()


class _PackedExperts(nn.Module):
    """One BF16 expert matrix in lossless 12-bit form, unpacked a head at a time."""

    def __init__(self, heads: Iterable[torch.Tensor], device: torch.device) -> None:
        super().__init__()
        from sglang.kernels.ops.diffusion import magi2_pack_bf16

        packed = []
        for head in heads:
            self.shape = head.shape
            packed.append([t.to(device) for t in magi2_pack_bf16(head)])
        self.num_heads = len(packed)
        self.escapes = [part[3].numel() for part in packed]
        for name, parts in zip(
            ("low", "high", "top", "index", "value"), zip(*packed), strict=True
        ):
            setattr(self, name, nn.Parameter(torch.cat(parts), requires_grad=False))

    def forward(self, head: int, out: torch.Tensor | None = None) -> torch.Tensor:
        from sglang.kernels.ops.diffusion import magi2_unpack_bf16

        return magi2_unpack_bf16(
            *(t.chunk(self.num_heads)[head] for t in (self.low, self.high, self.top)),
            *(t.split(self.escapes)[head] for t in (self.index, self.value)),
            self.shape,
            out=out,
        )


_RANKED_KERNELS = {
    "fp8": "magi2_moe_fp8_ranked",
    "bf16": "magi2_moe_bf16_ranked",
    "hip_fp8": "magi2_moe_gfx950_fp8_ranked",
    "hip_a8w4": "magi2_moe_gfx950_mxfp4_a8w4_ranked",
}
_RANKED_WEIGHTS = {
    "hip_fp8": "_fp8_hip_weights",
    "hip_a8w4": "_mxfp4_hip_weights",
}


def _ranked_kernel(backend):
    from sglang.kernels.ops import diffusion

    return getattr(diffusion, _RANKED_KERNELS[backend])


class Magi2MultiHeadExperts(nn.Module):
    """Weight layout follows sglang's grouped-expert convention, gate half first, so ``fused_experts`` runs unmodified."""

    def __init__(
        self,
        *,
        num_heads: int,
        num_experts_per_head: int,
        head_dim: int,
        intermediate_size: int,
        fp32_combine: bool = False,
    ) -> None:
        super().__init__()
        self._npu_srt_moe = None
        self.fp32_combine = fp32_combine
        self.num_heads = num_heads
        self.num_experts_per_head = num_experts_per_head
        self.num_local_experts = num_heads * num_experts_per_head
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        if num_experts_per_head > MAX_KERNEL_EXPERTS:
            raise ValueError(
                f"num_experts_per_head ({num_experts_per_head}) exceeds the "
                f"{MAX_KERNEL_EXPERTS}-expert kernel limit even for one head"
            )
        # Balanced, not greedily filled: a trailing chunk of one head returns
        # wrong values.
        max_heads = MAX_KERNEL_EXPERTS // num_experts_per_head
        num_calls = -(-num_heads // max_heads)
        self.heads_per_call = -(-num_heads // num_calls)

        self.w13_weight = nn.Parameter(
            torch.empty(self.num_local_experts, 2 * intermediate_size, head_dim)
        )
        self.w2 = nn.Parameter(
            torch.empty(self.num_local_experts, head_dim, intermediate_size)
        )
        # Both ranked backends consume the same rowwise FP8 matrices.
        self.grouped_fp8 = False
        self._blackwell_fp4 = None
        self._gptq_int4 = None
        self._fp8_cache = None
        if envs.SGLANG_MAGI2_SM103_FP8_MOE and self._supports_grouped_fp8():
            self._fp8_cache = DerivedWeight()
        for name in ("_w13_q", "_w13_s", "_w2_q", "_w2_s"):
            self.register_buffer(name, None)
        self._fp8_hip_weights: tuple[torch.Tensor, ...] | None = None
        self._mxfp4_hip_weights: tuple[torch.Tensor, ...] | None = None
        self.w13_weight_packed: _PackedExperts | None = None
        self.w2_packed: _PackedExperts | None = None

    _QUANT_WEIGHT_ATTRS = tuple(_RANKED_WEIGHTS.values())

    def _apply(self, fn, recurse=True):
        out = super()._apply(fn, recurse=recurse)
        if not any(
            getattr(self, attr) is not None for attr in self._QUANT_WEIGHT_ATTRS
        ):
            return out

        def _apply_quant_tensor(item):
            # Probe fn on a 0-element uint8 tensor on item's device so device
            # moves, meta moves, and share_memory_() work cleanly while EVERY
            # quantized weight/scale dtype (FP8, uint8, E8M0, FP32 rowwise scale)
            # remains strictly untouched during module.to(dtype=...).
            probe = fn(torch.empty(0, dtype=torch.uint8, device=item.device))
            if probe.device != item.device:
                if probe.device.type == "meta":
                    item = torch.empty_like(item, device="meta")
                else:
                    item = item.to(device=probe.device)
            if probe.is_shared() and not item.is_shared():
                item = item.share_memory_()
            return item

        for attr in self._QUANT_WEIGHT_ATTRS:
            val = getattr(self, attr)
            if val is not None:
                setattr(self, attr, tuple(_apply_quant_tensor(t) for t in val))
        return out

    def offload_derived_weights_to_pinned_cpu(self) -> None:
        """Async D2H of quantized expert tuples into pinned CPU memory for serving sleep."""
        for attr in self._QUANT_WEIGHT_ATTRS:
            val = getattr(self, attr)
            if val is None:
                continue
            moved = []
            changed = False
            for item in val:
                if item.device.type == "cuda":
                    pin = torch.empty_strided(
                        size=item.size(),
                        stride=item.stride(),
                        dtype=item.dtype,
                        layout=item.layout,
                        device="cpu",
                        pin_memory=True,
                    )
                    pin.copy_(item, non_blocking=True)
                    moved.append(pin)
                    changed = True
                else:
                    moved.append(item)
            if changed:
                setattr(self, attr, tuple(moved))

    def _has_released_bf16(self) -> bool:
        return (
            self.w2_packed is None
            and self.w13_weight.numel() == 0
            and (
                self._w13_q is not None
                or self._blackwell_fp4 is not None
                or self._gptq_int4 is not None
                or self._fp8_hip_weights is not None
                or self._mxfp4_hip_weights is not None
            )
        )

    def pack_weight(self, name: str, heads: Iterable[torch.Tensor], device) -> None:
        """Replace ``w13_weight`` or ``w2`` by its lossless 12-bit form."""
        delattr(self, name)
        setattr(self, name + "_packed", _PackedExperts(heads, device))

    def has_bf16_weights(self) -> bool:
        return (
            self.w2_packed is None
            and self.w13_weight.numel() > 0
            and self.w2.numel() > 0
        )

    def head_weights(
        self, head: int, workspace: dict | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.w2_packed is not None and self.w13_weight_packed is not None:

            def unpack(packed, key):
                if workspace is None:
                    return packed(head)
                out = workspace.get(key)
                if (
                    out is None
                    or tuple(out.shape) != tuple(packed.shape)
                    or out.device != packed.low.device
                ):
                    out = torch.empty(
                        packed.shape, dtype=torch.bfloat16, device=packed.low.device
                    )
                    workspace[key] = out
                return packed(head, out=out)

            return unpack(self.w13_weight_packed, "w13_unpacked"), unpack(
                self.w2_packed, "w2_unpacked"
            )
        first = head * self.num_experts_per_head
        rows = slice(first, first + self.num_experts_per_head)
        return self.w13_weight[rows], self.w2[rows]

    # Opaque to dynamo: autotuning these GEMMs asks more shared memory than sm90
    # has, so a compiled region containing them fails to build.
    @torch._dynamo.disable()
    def _run_heads(
        self,
        tokens: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        num_experts: int,
    ) -> torch.Tensor:
        if magi2_npu.is_npu_tensor(tokens):
            from sglang.kernels.ops.diffusion import npu_grouped_experts
            from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
                swiglu7_interleaved,
            )

            result = magi2_npu.try_mhmoe(tokens, topk_ids, topk_weights, w13, w2)
            if result is not None:
                return result
            logger.info_once("[magi2] BF16 grouped NPU experts active")
            return npu_grouped_experts(
                tokens, topk_ids, topk_weights, w13, w2, activate=swiglu7_interleaved
            )

        from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
        from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
            fused_experts,
        )
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        topk_output = StandardTopKOutput(
            topk_weights=topk_weights.float(),
            topk_ids=topk_ids.to(torch.int32),
            router_logits=torch.empty(0, device=tokens.device),
        )
        runner_config = MoeRunnerConfig(
            # Equal counts: ids are already rank-local, so the kernel's expert
            # filter has nothing to drop.
            num_experts=num_experts,
            num_local_experts=num_experts,
            hidden_size=self.head_dim,
            intermediate_size_per_partition=self.intermediate_size,
            top_k=topk_ids.shape[-1],
            activation="silu",
            is_gated=True,
            inplace=False,
            apply_router_weight_on_input=False,
            no_combine=self.fp32_combine,
            # The router already applied route_scale; setting this double-applies it.
            routed_scaling_factor=None,
            # w13_weight interleaves gate and up rows for the fused epilogue.
            gate_up_interleaved=True,
            gemm1_alpha=SWIGLU7_ALPHA,
            gemm1_clamp_limit=SWIGLU7_LIMIT,
        )
        output = fused_experts(
            tokens.contiguous().bfloat16(),
            w13.bfloat16(),
            w2.bfloat16(),
            topk_output,
            runner_config,
            fuse_swiglu_interleaved=True,
        )
        if self.fp32_combine:
            # Base rounds each down projection to BF16 *before* weighting.
            # Folding the weight into GEMM2 would round the product instead.
            output = (output.float() * topk_weights.float().unsqueeze(-1)).sum(dim=1)
        return output.type_as(tokens)

    def _run_head_range(
        self,
        tokens: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        start: int,
        stop: int,
    ) -> torch.Tensor:
        """Run heads ``[start, stop)``; ids carry the head offset, so rebase them."""
        per_head = self.num_experts_per_head
        return self._run_heads(
            tokens,
            topk_ids - start * per_head,
            topk_weights,
            self.w13_weight[start * per_head : stop * per_head],
            self.w2[start * per_head : stop * per_head],
            (stop - start) * per_head,
        )

    def _unfused(self, tokens, ids, weights):
        """Preserve the base model's rounding through each expert and the reduction."""
        n = self.num_heads
        out = torch.zeros_like(tokens, dtype=torch.float32).view(-1, n, self.head_dim)
        for head in range(n):
            offset = head * self.num_experts_per_head
            local = ids[head::n].flatten() - offset
            order = local.argsort(stable=True)
            rows = order // ids.size(1)
            inputs = tokens[head::n].index_select(0, rows)
            values = torch.empty_like(inputs)
            counts = torch.bincount(local, minlength=self.num_experts_per_head).tolist()
            w13, w2 = self.head_weights(head)
            start = 0
            for expert, count in enumerate(counts):
                if not count:
                    continue
                part = slice(start, start + count)
                w = w13[expert]
                gate = F.linear(inputs[part], w[::2]).float().clamp(max=SWIGLU7_LIMIT)
                up = (
                    F.linear(inputs[part], w[1::2])
                    .float()
                    .clamp(-SWIGLU7_LIMIT, SWIGLU7_LIMIT)
                )
                activation = gate * torch.sigmoid(SWIGLU7_ALPHA * gate) * (up + 1)
                values[part] = F.linear(activation.to(tokens.dtype), w2[expert])
                start += count
            probs = weights[head::n].flatten()[order]
            # Invert the expert-major permutation. Sorting each token's positions
            # gives expert ID order without competing CUDA index_add_ updates.
            positions = torch.empty_like(order)
            positions[order] = torch.arange(order.numel(), device=order.device)
            for choice in positions.view(-1, ids.size(1)).sort(dim=1).values.T:
                out[:, head].add_(
                    values.index_select(0, choice).float()
                    * probs.index_select(0, choice)[:, None]
                )
        return out.view_as(tokens).to(tokens.dtype)

    @torch._dynamo.disable()
    def forward(
        self,
        tokens: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        # Explicit online MX conversion has already released the BF16 tables.
        if self._npu_srt_moe is not None:
            return self._npu_srt_moe(tokens, topk_ids, topk_weights)
        on_npu = magi2_npu.is_npu_tensor(tokens)
        if self.fp32_combine and not (
            (tokens.is_cuda or on_npu) and request_allows("high")
        ):
            return self._unfused(tokens, topk_ids, topk_weights)
        heads_per_call = 1 if on_npu else self.heads_per_call
        if self.num_heads <= heads_per_call:
            return self._run_heads(
                tokens,
                topk_ids,
                topk_weights,
                self.w13_weight,
                self.w2,
                self.num_local_experts,
            )

        # Rows are token-major, so a head slice is dim 1 of the unflattened view;
        # expert rows are head-major, so the same slice is a row range.
        num_tokens = tokens.shape[0] // self.num_heads
        tokens_3d = tokens.view(num_tokens, self.num_heads, self.head_dim)
        ids_3d = topk_ids.view(num_tokens, self.num_heads, -1)
        weights_3d = topk_weights.view(num_tokens, self.num_heads, -1)
        out = torch.empty_like(tokens_3d)

        for start in range(0, self.num_heads, heads_per_call):
            stop = min(start + heads_per_call, self.num_heads)
            chunk = self._run_head_range(
                tokens_3d[:, start:stop].reshape(-1, self.head_dim),
                ids_3d[:, start:stop].reshape(-1, ids_3d.shape[-1]),
                weights_3d[:, start:stop].reshape(-1, weights_3d.shape[-1]),
                start=start,
                stop=stop,
            )
            out[:, start:stop] = chunk.view(num_tokens, stop - start, self.head_dim)
        return out.reshape(-1, self.head_dim)

    def _supports_grouped_fp8(self, *, allow_sm90: bool = False) -> bool:
        shape = (
            self.num_heads,
            self.num_experts_per_head,
            self.head_dim,
            self.intermediate_size,
        )
        return self.fp32_combine and (
            shape == (4, 256, 512, 2048)
            or (allow_sm90 and shape == (2, 256, 512, 2048))
        )

    def _quantize_fp8(self):
        from sglang.kernels.ops.diffusion import (
            magi2_quantize_w2_fp8,
            magi2_quantize_w13_fp8,
        )

        return (
            *magi2_quantize_w13_fp8(self.w13_weight),
            *magi2_quantize_w2_fp8(self.w2),
        )

    def prepare_grouped_fp8_offload(self) -> None:
        # LayerwiseOffloadManager streams parameters but keeps buffers resident.
        # Promote only finalized, CPU-staged grouped weights and their scales.
        if not self.grouped_fp8 or self.has_bf16_weights():
            raise ValueError("Offload requires finalized grouped FP8 experts")
        for name in ("_w13_q", "_w13_s", "_w2_q", "_w2_s"):
            setattr(self, name, nn.Parameter(getattr(self, name), requires_grad=False))

    def _grouped_fp8_weights(self, tokens, topk_ids, head_major):
        if not self.grouped_fp8 and self._fp8_cache is None:
            return None
        from sglang.kernels.ops.diffusion.common.platform import cuda_device_capability

        ranked = head_major and topk_ids.size(-1) == 8
        supported = (
            tokens.is_cuda and tokens.dtype == torch.bfloat16 and tokens.numel() > 0
        )
        cap = cuda_device_capability(tokens.device) if supported else None
        device_ok = (cap is not None and cap[0] == 10 and self.num_heads == 4) or (
            cap == (9, 0) and self.grouped_fp8 and self.num_heads in (2, 4)
        )
        if not (ranked and supported and request_allows("high") and device_ok):
            if self.grouped_fp8:
                raise RuntimeError(
                    "Grouped FP8 requires ranked BF16 inputs and quality='high' "
                    "on EP4/EP8 Hopper or EP4 Blackwell (SM10x)"
                )
            return None
        if self.grouped_fp8:
            if self._w13_q.device != tokens.device:
                raise RuntimeError("Grouped FP8 weights must be on the input device")
            return self._w13_q, self._w13_s, self._w2_q, self._w2_s

        if self.w2_packed is not None:
            return None
        return self._fp8_cache.get(self._quantize_fp8, self.w13_weight, self.w2)

    def forward_grouped_base(
        self, tokens, topk_ids, topk_weights, ranks=None, counts=None
    ):
        """Bound expanded BF16 activations without repeating the EP exchange."""
        from sglang.kernels.ops.diffusion import magi2_moe_bf16_ranked
        from sglang.kernels.ops.diffusion.common.platform import (
            is_cuda_cap,
            is_cuda_sm,
            is_hip,
        )

        head_major = ranks is not None and counts is not None
        heads, experts = self.num_heads, self.num_experts_per_head
        out = torch.empty_like(tokens)
        fp8 = self._grouped_fp8_weights(tokens, topk_ids, head_major)
        if fp8 is not None:
            from sglang.kernels.ops.diffusion import magi2_moe_sm103_fp8_ranked

            kernel_args = {}
            if is_cuda_cap(9, 0, tokens.device):
                # Hopper keeps the original sigmoid for the first three
                # denoising steps. Expert weights and activations stay FP8.
                kernel_args = dict(
                    sm90=True, tanh=get_forward_context().current_timestep >= 3
                )
            workspace = _get_moe_workspace(tokens.device)
            for head in range(heads):
                rows = slice(head * experts, (head + 1) * experts)
                magi2_moe_sm103_fp8_ranked(
                    tokens[head::heads],
                    topk_ids[head],
                    ranks[head],
                    counts[head],
                    topk_weights[head],
                    *(t[rows] for t in fp8),
                    out=out[head::heads],
                    workspace=workspace,
                    **kernel_args,
                )
            return out

        is_sm10 = is_cuda_sm(10, tokens.device)
        is_rocm = is_hip()
        # Each local head finishes its combine on this stream before the next
        # head scatters. Reuse a per-(device, stream) workspace across layers
        # in eager/Cache-DiT modes (returns {} inside CUDA/HIP graph capture).
        workspace = (
            _get_moe_workspace(tokens.device)
            if (is_rocm or is_cuda_sm(9, tokens.device) or is_sm10)
            else None
        )
        # Blackwell needs counts for the small-expert cuBLAS fallback only in
        # strict lossless mode; quality="high" and CUDA graph capture stay
        # host-sync-free.
        exact_small = (
            not request_allows("high") and not torch.cuda.is_current_stream_capturing()
        )
        host_counts = (
            counts.tolist() if is_sm10 and head_major and exact_small else None
        )
        packed = release = take_head = None
        if self._gptq_int4 is not None:
            packed, release, take_head = acquire_experts(self._gptq_int4)
        for head in range(heads):
            first = head * experts
            if take_head is not None:
                packed = take_head(head)
            out_head = out[head::heads]
            head_out = magi2_moe_bf16_ranked(
                tokens[head::heads],
                (
                    topk_ids[head]
                    if head_major
                    else (
                        topk_ids[head::heads]
                        if is_rocm
                        else (topk_ids[head::heads] - first)
                    )
                ),
                ranks[head] if head_major else None,
                counts[head] if head_major else None,
                topk_weights[head] if head_major else topk_weights[head::heads],
                *(
                    self._gptq_int4(
                        0 if take_head is not None else head,
                        tokens.device,
                        packed=packed,
                    )
                    if self._gptq_int4 is not None
                    else self.head_weights(head, workspace=workspace)
                ),
                SWIGLU7_ALPHA,
                SWIGLU7_LIMIT,
                round_gu_bf16=True,
                out=out_head,
                base_mode=True,
                workspace=workspace,
                host_counts=host_counts[head] if host_counts is not None else None,
                exact_small=exact_small,
                id_offset=0 if (head_major or not is_rocm) else first,
                gptq_heads=heads if self._gptq_int4 is not None else 0,
                prefetched=packed is not None,
            )
            if (
                head_out.data_ptr() != out_head.data_ptr()
                or head_out.stride() != out_head.stride()
            ):
                out_head.copy_(head_out)
        if release is not None:
            release(packed)
        return out

    def _ranked_backend(self) -> str:
        if self._fp8_hip_weights is not None:
            return "hip_fp8"
        if self._mxfp4_hip_weights is not None:
            return "hip_a8w4"
        return "fp8" if self._w13_q is not None else "bf16"

    def _run_ranked(
        self,
        backend,
        kernel,
        tokens,
        ids,
        weights,
        ranks,
        counts,
        *,
        workspace,
        head=None,
        tail_start=None,
        tail_ranges=None,
        use_bf16_tail=False,
        use_w4a16_tail=False,
        **output,
    ):
        """One launch contract for flattened, per-head and SDMA direct-write paths.

        Head-local routing has already removed the head offset. The caller
        supplies tail bounds in the same row units as the activation tensor.
        """
        if backend == "bf16":
            matrices = (
                (self.w13_weight.bfloat16(), self.w2.bfloat16())
                if head is None
                else self.head_weights(head)
            )
            output.setdefault("round_gu_bf16", self.fp32_combine)
        else:
            if backend == "fp8":
                matrices = self._w13_q, self._w13_s, self._w2_q, self._w2_s
            else:
                matrices = getattr(self, _RANKED_WEIGHTS[backend])
            if head is not None:
                first = head * self.num_experts_per_head
                rows = slice(first, first + self.num_experts_per_head)
                matrices = tuple(t[rows] for t in matrices)
            w13 = w2 = None
            has_tail = tail_start is not None or tail_ranges is not None
            if use_bf16_tail and (head is None or has_tail):
                w13, w2 = (
                    (self.w13_weight, self.w2)
                    if head is None
                    else self.head_weights(head)
                )
            if backend == "hip_a8w4":
                w4a16 = use_w4a16_tail and has_tail and w13 is None
                output["w4a16_nonvideo_bypass"] = w4a16
                if not w4a16 and w13 is None:
                    tail_start = tail_ranges = None
            elif backend != "fp8" and head is not None and not use_bf16_tail:
                tail_start = tail_ranges = None
            output.update(
                tail_start=tail_start,
                tail_ranges=tail_ranges,
                bf16_tail_w13=w13,
                bf16_tail_w2=w2,
                bf16_tail_round_gu=self.fp32_combine,
            )
        return kernel(
            tokens,
            ids,
            ranks,
            counts,
            weights,
            *matrices,
            SWIGLU7_ALPHA,
            SWIGLU7_LIMIT,
            workspace=workspace,
            **output,
        )

    def forward_ranked(
        self,
        tokens,
        topk_ids,
        topk_weights,
        ranks,
        counts,
        *,
        tail_start: int | None = None,
        tail_ranges: tuple[tuple[int, int], ...] | None = None,
        use_bf16_tail: bool = False,
        use_w4a16_tail: bool = False,
    ):
        """Run all heads on flattened token-major rows."""
        backend = self._ranked_backend()
        workspace = _get_moe_workspace(tokens.device) if tokens.is_cuda else None
        if tail_ranges is not None:
            tail_ranges = tuple(
                (lo * self.num_heads, hi * self.num_heads) for lo, hi in tail_ranges
            )
        return self._run_ranked(
            backend,
            _ranked_kernel(backend),
            tokens.contiguous().bfloat16(),
            topk_ids,
            topk_weights,
            ranks,
            counts,
            workspace=workspace,
            tail_start=None if tail_start is None else tail_start * self.num_heads,
            tail_ranges=tail_ranges,
            use_bf16_tail=use_bf16_tail and self.has_bf16_weights(),
            use_w4a16_tail=use_w4a16_tail,
        ).type_as(tokens)

    def clear_quant_cache(self) -> None:
        """Drop quantized expert weight caches while leaving BF16 weights intact."""
        self.grouped_fp8 = False
        self._blackwell_fp4 = None
        self._gptq_int4 = None
        self._fp8_cache = None
        self._w13_q = self._w13_s = self._w2_q = self._w2_s = None
        self._fp8_hip_weights = None
        self._mxfp4_hip_weights = None

    def _prepare_to_quantize(self) -> None:
        """Drop earlier quantized weights and restore packed BF16 matrices."""
        if self.w2_packed is None and not self.w2.numel():
            raise RuntimeError("Cannot requantize experts after releasing BF16 weights")
        self.clear_quant_cache()
        for name in ("w13_weight", "w2"):
            packed = getattr(self, name + "_packed", None)
            if packed is None:
                continue
            device = packed.low.device
            packed = packed.cuda()
            heads = [packed(head).to(device) for head in range(self.num_heads)]
            setattr(self, name + "_packed", None)
            setattr(self, name, nn.Parameter(torch.cat(heads), requires_grad=False))

    def _maybe_release_bf16_weights(self, release_bf16: bool) -> None:
        if release_bf16:
            dev = self.w13_weight.device
            self.w13_weight = nn.Parameter(
                torch.empty(0, dtype=torch.bfloat16, device=dev), requires_grad=False
            )
            self.w2 = nn.Parameter(
                torch.empty(0, dtype=torch.bfloat16, device=dev), requires_grad=False
            )

    @torch.no_grad()
    def quantize_experts_nvfp4(
        self,
        *,
        release_bf16: bool = True,
        packed: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        from sglang.kernels.ops.diffusion.gemm.magi2_moe_fp4_blackwell import (
            Magi2BlackwellFp4Experts,
            quantize_magi2_experts_nvfp4,
        )

        if packed is not None and packed[0].device.type == "cpu":
            from sglang.kernels.ops.diffusion.gemm.magi2_moe_fp4_sm120 import (
                Magi2Sm120Experts,
            )

            self._blackwell_fp4 = Magi2Sm120Experts(packed)
            self._maybe_release_bf16_weights(release_bf16)
            return
        if packed is None:
            if self.num_heads == 16:
                raise ValueError(
                    "Load SM120 weights with the NVFP4 tier set at startup"
                )
            self._prepare_to_quantize()
            packed = quantize_magi2_experts_nvfp4(self.w13_weight, self.w2)
        self._blackwell_fp4 = Magi2BlackwellFp4Experts(
            packed=packed,
            num_heads=self.num_heads,
            num_experts_per_head=self.num_experts_per_head,
            head_dim=self.head_dim,
            intermediate_size=self.intermediate_size,
            w4a16_early_steps=2,
        )
        self._maybe_release_bf16_weights(release_bf16)

    @torch.no_grad()
    def quantize_experts_fp8(
        self,
        *,
        release_bf16: bool = True,
        grouped: bool = False,
        use_hip_asm: bool = False,
    ) -> None:
        """Use identical rowwise FP8 weights for per-head and flat execution.

        When ``use_hip_asm=True`` on gfx950 with D=512, I=2048 (and not
        ``grouped``), preshuffles FP8 weights into the zero-spill HIP/ASM MFMA
        layout without retaining duplicate raw FP8 matrices (zero extra VRAM).
        """
        if grouped and not self._supports_grouped_fp8(allow_sm90=True):
            raise ValueError("Unsupported grouped FP8 expert layout")
        self._prepare_to_quantize()
        w13_q, w13_s, w2_q, w2_s = self._quantize_fp8()
        if use_hip_asm and not grouped:
            from sglang.kernels.ops.diffusion import (
                can_use_magi2_moe_gfx950,
                magi2_preshuffle_gfx950_fp8_weights,
            )

            if can_use_magi2_moe_gfx950(
                w13_q.device, self.head_dim, self.intermediate_size
            ):
                wgu_sh, w2_sh = magi2_preshuffle_gfx950_fp8_weights(w13_q, w2_q)
                self._fp8_hip_weights = (wgu_sh, w13_s, w2_sh, w2_s)
                self.grouped_fp8 = False
                self._maybe_release_bf16_weights(release_bf16)
                return
        self._w13_q, self._w13_s, self._w2_q, self._w2_s = w13_q, w13_s, w2_q, w2_s
        self.grouped_fp8 = grouped
        self._maybe_release_bf16_weights(release_bf16)

    @torch.no_grad()
    def quantize_experts_mxfp4(self, *, release_bf16: bool = True) -> None:
        """Prepare the gfx950 A8W4 layout before releasing BF16 weights."""
        from sglang.kernels.ops.diffusion import (
            can_use_magi2_moe_gfx950,
            magi2_prepare_gfx950_mxfp4_weights,
        )

        src_device = (
            self.w13_weight_packed.low.device
            if self.w13_weight_packed is not None
            else self.w13_weight.device
        )
        if not can_use_magi2_moe_gfx950(
            src_device, self.head_dim, self.intermediate_size
        ):
            raise ValueError(
                f"MXFP4 MoE requires gfx950 with head_dim=512 and intermediate_size=2048, "
                f"got ({self.head_dim}, {self.intermediate_size}) on {src_device}"
            )
        self._prepare_to_quantize()
        self._mxfp4_hip_weights = magi2_prepare_gfx950_mxfp4_weights(
            self.w13_weight, self.w2
        )
        self._maybe_release_bf16_weights(release_bf16)


def _chunk_tail_start(
    video_prefix_len: int,
    t_local: int,
    ep_size: int,
    c_lo: int,
    c_hi: int,
) -> int | None:
    """Map global ``video_prefix_len`` into the contiguous non-video tail start
    inside chunk ``[c_lo, c_hi)`` after EP all-to-all (length ``ep_size * (c_hi - c_lo)``).

    Since global row ``g(r, j) = r * t_local + c_lo + j`` is strictly increasing
    in ``r * chunk_len + j`` for every chunk ``chunk_len <= t_local``, non-video
    rows always form a single contiguous tail ``[start, ep_size * chunk_len)``.
    Returns ``None`` when no non-video rows fall in this chunk, or ``0`` when
    every row in this chunk is non-video.
    """
    if video_prefix_len <= 0 or t_local <= 0 or c_lo >= c_hi:
        return None
    chunk_len = c_hi - c_lo
    r_v = video_prefix_len // t_local
    off_v = video_prefix_len % t_local
    if r_v >= ep_size:
        return None
    if off_v <= c_lo:
        start = r_v * chunk_len
    elif off_v >= c_hi:
        start = (r_v + 1) * chunk_len
    else:
        start = r_v * chunk_len + (off_v - c_lo)
    return start if start < ep_size * chunk_len else None


def _chunk_nonvideo_ranges(
    shard_nv_spans: tuple[tuple[int, int], ...],
    ep_size: int,
    c_lo: int,
    c_hi: int,
) -> tuple[tuple[int, int], ...]:
    """Map per-rank local sorted non-video spans ``(nv_lo, nv_hi)`` into merged
    disjoint row spans inside EP-gathered chunk ``[c_lo, c_hi)``."""
    chunk_len = c_hi - c_lo
    if chunk_len <= 0 or len(shard_nv_spans) != ep_size:
        return ()
    merged: list[tuple[int, int]] = []
    for r, (nv_lo, nv_hi) in enumerate(shard_nv_spans):
        ov_lo = max(nv_lo, c_lo)
        ov_hi = min(nv_hi, c_hi)
        if ov_lo >= ov_hi:
            continue
        lo = r * chunk_len + (ov_lo - c_lo)
        hi = r * chunk_len + (ov_hi - c_lo)
        if merged and lo == merged[-1][1]:
            merged[-1] = (merged[-1][0], hi)
        else:
            merged.append((lo, hi))
    return tuple(merged)


def _nccl_exchange_beside(send: torch.Tensor, group: dist.ProcessGroup, beside):
    # NCCL waits for the pack on the caller's stream. Keep send and recv alive
    # until the same stream joins the collective, even if the branch raises.
    recv = torch.empty_like(send)
    work = dist.all_to_all_single(recv, send, group=group, async_op=True)
    try:
        return recv, beside()
    finally:
        work.wait()


class Magi2MultiHeadMoE(nn.Module):
    """A rank owns a contiguous run of whole heads, keeping top-k rank-local so no expert score crosses a rank."""

    def __init__(
        self,
        *,
        num_heads: int,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        route_scale: float,
        score_func: str = "sigmoid",
        route_norm: bool = True,
        ep_group: dist.ProcessGroup | None = None,
        fp32_combine: bool = False,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError(
                f"hidden_size {hidden_size} must be divisible by num_heads {num_heads}"
            )

        self.direct_ep = None
        self.npu_shared_overlap = False
        self.ep_group = ep_group
        self.ep_size = 1 if ep_group is None else dist.get_world_size(ep_group)
        self.ep_rank = 0 if ep_group is None else dist.get_rank(ep_group)

        if num_heads % self.ep_size:
            raise ValueError(
                f"num_heads {num_heads} must be divisible by ep_size "
                f"{self.ep_size}; a rank owns whole heads"
            )

        self.num_heads = num_heads
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads
        self.local_num_heads = num_heads // self.ep_size

        self.router = Magi2MultiHeadRouter(
            num_heads=self.local_num_heads,
            num_experts=num_experts,
            head_dim=self.head_dim,
            top_k=top_k,
            route_scale=route_scale,
            score_func=score_func,
            route_norm=route_norm,
            sorted_topk=fp32_combine,
        )
        self.experts = Magi2MultiHeadExperts(
            num_heads=self.local_num_heads,
            num_experts_per_head=num_experts,
            head_dim=self.head_dim,
            intermediate_size=intermediate_size,
            fp32_combine=fp32_combine,
        )
        # Opt-in ranked Triton MoE for fp32_combine=True (Magi2BaseDiT) in quality="high".
        self.prefer_ranked_in_high = False
        # Opt-in zero-extra-VRAM W8A16 MoE expert bypass for non-video tail tokens
        # [w8a16_tail_start, N) when FP8 experts are active on ROCm.
        self.w8a16_nonvideo_bypass = False
        # Opt-in zero-extra-weight-VRAM OCP MXFP4 W4A16 MoE expert bypass for
        # non-video (audio + text) tokens when hip_a8w4 is active.
        self.w4a16_nonvideo_bypass = False
        self.nvfp4_activation = "mixed"
        # Opt-in exact BF16 MoE expert bypass for non-video tail tokens when FP8/MX
        # experts are active on ROCm and BF16 expert weights are retained in HBM.
        # Falls back to W4A16 / W8A16 when BF16 weights were released.
        self.bf16_nonvideo_bypass = False

    def _nonvideo_bypass_mode(self) -> str | None:
        """Return ``'bf16'``, ``'w4a16'``, ``'w8a16'``, or ``None`` for non-video bypass."""
        if self.experts._blackwell_fp4 is not None:
            return "w4a16" if self.nvfp4_activation == "mixed" else None
        if self.bf16_nonvideo_bypass and self.experts.has_bf16_weights():
            return "bf16"
        if self.w4a16_nonvideo_bypass and self.experts._mxfp4_hip_weights is not None:
            return "w4a16"
        if self.w8a16_nonvideo_bypass:
            return "w8a16"
        return None

    def clear_weight_cache(self) -> None:
        # The weight updater can write through .data without bumping _version.
        self.router._gate_bf16x3.clear()
        self.router._gate_bf16x3_per_head.clear()
        if self.experts._fp8_cache is not None:
            self.experts._fp8_cache.clear()
        if self.direct_ep is not None:
            self.direct_ep.release_graph_allocations()
        clear_moe_workspace()

    def use_grouped_base(self, x: torch.Tensor) -> bool:
        """Keep exact requests on the reference per-expert path."""
        if self.experts._gptq_int4 is not None:
            if not request_allows("high"):
                raise ValueError("GPTQ INT4 experts require quality='high'")
            return True
        if self.experts.grouped_fp8:
            if not request_allows("high"):
                raise ValueError(
                    "Grouped FP8 requires quality='high'. Reload BF16 experts for other requests."
                )
            return True
        if not (
            self.experts.fp32_combine
            and self.experts._w13_q is None
            and self.experts._fp8_hip_weights is None
            and self.experts._mxfp4_hip_weights is None
            and self.head_dim == 512
            and self.experts.intermediate_size == 2048
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and request_allows("lossless")
        ):
            return False
        from sglang.kernels.ops.diffusion import magi2_moe_ranked_supported

        return magi2_moe_ranked_supported(
            x.device, self.head_dim, self.experts.intermediate_size
        )

    def _run_local_experts(
        self,
        owned: torch.Tensor,
        *,
        w8a16_tail_start: int = 0,
        _resolved_tail_start: int | None = None,
        _resolved_tail_ranges: tuple[tuple[int, int], ...] | None = None,
    ) -> torch.Tensor:
        flat = owned.reshape(-1, self.head_dim)
        out = self._ranked_moe(
            owned,
            flat,
            w8a16_tail_start=w8a16_tail_start,
            _resolved_tail_start=_resolved_tail_start,
            _resolved_tail_ranges=_resolved_tail_ranges,
        )
        if out is None:
            topk_ids, topk_weights = self.router(owned)
            out = self.experts(flat, topk_ids, topk_weights)
        return out.view(owned.shape[0], self.local_num_heads, self.head_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        w8a16_tail_start: int = 0,
        _resolved_tail_start: int | None = None,
        _resolved_tail_ranges: tuple[tuple[int, int], ...] | None = None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        owned = self._gather_owned_heads(hidden_states)
        out = self._run_local_experts(
            owned,
            w8a16_tail_start=w8a16_tail_start,
            _resolved_tail_start=_resolved_tail_start,
            _resolved_tail_ranges=_resolved_tail_ranges,
        )
        return self._scatter_owned_heads(out, num_tokens=num_tokens)

    def forward_beside(
        self,
        hidden_states: torch.Tensor,
        *,
        gather_beside=None,
        scatter_beside=None,
        chunk_size: int | None = None,
        w8a16_tail_start: int = 0,
        nonvideo_spans: tuple[tuple[int, int], ...] | None = None,
        return_fp8_routed: bool = False,
    ) -> tuple[torch.Tensor | tuple[torch.Tensor, torch.Tensor], object, object]:
        """Run each independent branch once, overlapping EP transfers when possible.

        When ``return_fp8_routed=True``, the single-chunk ROCm SDMA path fuses
        scatter unpack with per-token FP8 e4m3fn quantization and returns
        ``(routed_q, routed_s)`` in place of BF16 ``routed``; fallback paths
        return BF16 ``routed``.
        """
        from sglang.multimodal_gen.runtime.platforms import current_platform

        on_npu = magi2_npu.is_npu_tensor(hidden_states)
        if on_npu:
            # Each rank receives up to EP times this many rows.
            npu_chunk = max(1, _NPU_MAX_OWNED_ROWS // self.ep_size)
            chunk_size = npu_chunk if chunk_size is None else min(chunk_size, npu_chunk)
        parts = (
            hidden_states.split(chunk_size)
            if chunk_size is not None and len(hidden_states) > chunk_size
            else (hidden_states,)
        )
        bypass_mode = self._nonvideo_bypass_mode()
        chunk_ranges: list[tuple[tuple[int, int], ...] | None] = [None] * len(parts)
        if bypass_mode is not None and w8a16_tail_start > 0:
            t_local = len(hidden_states)
            if len(parts) == 1:
                single_tail: int | None = (
                    w8a16_tail_start
                    if w8a16_tail_start < t_local * self.ep_size
                    else None
                )
                chunk_tails: list[int | None] = [single_tail]
            else:
                chunk_tails = []
                c_lo = 0
                for part in parts:
                    c_hi = c_lo + len(part)
                    chunk_tails.append(
                        _chunk_tail_start(
                            w8a16_tail_start, t_local, self.ep_size, c_lo, c_hi
                        )
                    )
                    c_lo = c_hi
                single_tail = None
        elif bypass_mode is not None and nonvideo_spans is not None:
            single_tail = None
            chunk_tails = [None] * len(parts)
            chunk_ranges = []
            c_lo = 0
            for part in parts:
                c_hi = c_lo + len(part)
                ranges = _chunk_nonvideo_ranges(
                    nonvideo_spans, self.ep_size, c_lo, c_hi
                )
                chunk_ranges.append(ranges if ranges else None)
                c_lo = c_hi
        else:
            single_tail = None
            chunk_tails = [None] * len(parts)
        eff_tail = single_tail if single_tail is not None else 0
        if (
            self.ep_size > 1
            and hidden_states.is_cuda
            and not torch.compiler.is_compiling()
        ):
            graph_mode = _is_graph_mode()
            if current_platform.is_rocm():
                if not graph_mode:
                    result = self._forward_sdma(
                        hidden_states,
                        parts,
                        gather_beside,
                        scatter_beside,
                        w8a16_tail_start=eff_tail,
                        _chunk_tails=chunk_tails,
                        _chunk_ranges=chunk_ranges,
                        return_fp8_routed=return_fp8_routed,
                    )
                    if result is not None:
                        return result
            elif current_platform.is_cuda():
                capturing = torch.cuda.is_current_stream_capturing()
                if (
                    chunk_size is None
                    and self.direct_ep is not None
                    and self._can_direct_ep(hidden_states)
                    and (
                        self.direct_ep.is_ready_for_capture(
                            len(hidden_states), hidden_states.device
                        )
                        if capturing
                        else self.direct_ep.ensure_reserved(
                            len(hidden_states), hidden_states.device
                        )
                    )
                ):
                    graph_owner = _active_graph_owner() if capturing else None
                    gather_fn = (
                        gather_beside if gather_beside is not None else (lambda: None)
                    )
                    scatter_fn = (
                        scatter_beside if scatter_beside is not None else (lambda: None)
                    )
                    owned, shared = self.direct_ep.exchange(
                        hidden_states.contiguous(),
                        returning=False,
                        beside=gather_fn,
                        graph_owner=graph_owner,
                    )
                    out = self._run_local_experts(
                        owned,
                        w8a16_tail_start=eff_tail,
                        _resolved_tail_start=chunk_tails[0],
                        _resolved_tail_ranges=chunk_ranges[0],
                    )
                    routed, specific = self.direct_ep.exchange(
                        out.contiguous(),
                        returning=True,
                        beside=scatter_fn,
                        graph_owner=graph_owner,
                    )
                    del out
                    return routed, shared, specific
                if (
                    not graph_mode
                    and chunk_size is None
                    and gather_beside is not None
                    and scatter_beside is not None
                    and self._can_overlap_nccl(hidden_states.device)
                ):
                    return self._forward_nccl(
                        hidden_states,
                        gather_beside,
                        scatter_beside,
                        chunk_tails[0],
                        chunk_ranges[0],
                    )

        if (
            on_npu
            and self.npu_shared_overlap
            and gather_beside is not None
            and scatter_beside is not None
            and request_allows("high")
        ):
            side = getattr(self, "_npu_shared_expert_stream", None)
            if side is None:
                side = self._npu_shared_expert_stream = torch.npu.Stream()
            current = torch.npu.current_stream()
            side.wait_stream(current)
            try:
                with torch.npu.stream(side):
                    shared, specific = gather_beside(), scatter_beside()
                routed, _, _ = self._forward_sequential(
                    parts,
                    None,
                    None,
                    w8a16_tail_start=eff_tail,
                    _chunk_tails=chunk_tails,
                    _chunk_ranges=chunk_ranges,
                )
            finally:
                current.wait_stream(side)
            shared.record_stream(current)
            specific.record_stream(current)
            logger.info_once("[magi2] NPU shared expert stream executed")
            return routed, shared, specific

        return self._forward_sequential(
            parts,
            gather_beside,
            scatter_beside,
            w8a16_tail_start=eff_tail,
            _chunk_tails=chunk_tails,
            _chunk_ranges=chunk_ranges,
        )

    def _forward_sequential(
        self,
        parts,
        gather_beside,
        scatter_beside,
        *,
        w8a16_tail_start: int = 0,
        _chunk_tails: list[int | None] | None = None,
        _chunk_ranges: list[tuple[tuple[int, int], ...] | None] | None = None,
    ):
        if len(parts) == 1:
            routed = self.forward(
                parts[0],
                w8a16_tail_start=w8a16_tail_start,
                _resolved_tail_start=(
                    _chunk_tails[0] if _chunk_tails is not None else None
                ),
                _resolved_tail_ranges=(
                    _chunk_ranges[0] if _chunk_ranges is not None else None
                ),
            )
        else:
            tails = _chunk_tails if _chunk_tails is not None else [None] * len(parts)
            ranges = _chunk_ranges if _chunk_ranges is not None else [None] * len(parts)
            routed = torch.cat(
                [
                    self.forward(
                        part,
                        _resolved_tail_start=t_start,
                        _resolved_tail_ranges=t_ranges,
                    )
                    for part, t_start, t_ranges in zip(
                        parts, tails, ranges, strict=True
                    )
                ]
            )
        shared = gather_beside() if gather_beside is not None else None
        specific = scatter_beside() if scatter_beside is not None else None
        return routed, shared, specific

    def _can_direct_ep(self, x: torch.Tensor) -> bool:
        exch = self.direct_ep
        if (
            exch is None
            or torch.version.hip is not None
            or self.ep_size not in (2, 4, 8)
            or (self.ep_size, self.local_num_heads, self.head_dim)
            != (exch.ep_size, exch.local_heads, exch.head_dim)
            or not 0 < len(x) <= exch.max_rows
            or x.dtype != torch.bfloat16
            or torch.is_grad_enabled()
        ):
            return False
        if torch.cuda.is_current_stream_capturing():
            return True
        return _direct_ep_supported(self.ep_group, x.device)

    def _can_overlap_nccl(self, device: torch.device) -> bool:
        from sglang.kernels.ops.diffusion.common.platform import (
            is_cuda_cap,
            is_cuda_sm,
        )

        if self.ep_size == 4 and envs.SGLANG_MAGI2_SM103_EP_OVERLAP:
            arch_ok = is_cuda_sm(10, device)
        elif self.ep_size == 8 and envs.SGLANG_MAGI2_SM90_EP_OVERLAP:
            arch_ok = is_cuda_cap(9, 0, device)
        else:
            return False
        return (
            self.experts.fp32_combine
            and not torch.is_grad_enabled()
            and arch_ok
            and dist.get_backend(self.ep_group) == dist.Backend.NCCL
        )

    def _forward_nccl(self, x, gather_beside, scatter_beside, tail_start, tail_ranges):
        # Drop each staging allocation before starting the next large operation.
        recv, shared = _nccl_exchange_beside(
            self._pack_gather(x), self.ep_group, gather_beside
        )
        out = self._run_local_experts(
            self._unpack_gather(recv),
            _resolved_tail_start=tail_start,
            _resolved_tail_ranges=tail_ranges,
        )
        del recv
        recv, specific = _nccl_exchange_beside(
            self._pack_scatter(out), self.ep_group, scatter_beside
        )
        del out
        return self._unpack_scatter(recv, len(x)), shared, specific

    def _resolve_hip_bidi_sdma_backend(self, x: torch.Tensor):
        """Return ``(backend, route_mode, round_gu, base_mode)`` when single-part
        ROCm SDMA can run Bidirectional H-Head Compute-Communication Overlap
        (Head h+1 Gather + Head h-1 Combine flying on SDMA copy engines while CUs
        compute Head h), or ``None`` to fall back to the sequential-gather path."""
        experts = self.experts
        if (
            self.local_num_heads < 2
            or x.dtype != torch.bfloat16
            or not x.is_cuda
            or experts.grouped_fp8
        ):
            return None
        from sglang.kernels.ops.diffusion import magi2_moe_ranked_supported

        if not magi2_moe_ranked_supported(
            x.device, self.head_dim, experts.intermediate_size
        ):
            return None
        backend = experts._ranked_backend()
        if backend != "bf16":
            allow_ranked = (
                request_allows("lossless")
                if backend == "hip_a8w4" and not experts.fp32_combine
                else self.prefer_ranked_in_high and request_allows("high")
            )
            if not (experts._has_released_bf16() or allow_ranked):
                return None
            route_mode = "ranked" if backend == "hip_a8w4" else "base_fast"
            return backend, route_mode, False, False
        if experts.fp32_combine:
            if self.use_grouped_base(x) and not (
                self.prefer_ranked_in_high
                and request_allows("high")
                and experts.w2_packed is None
            ):
                return "bf16", "base", True, True
            if not (self.prefer_ranked_in_high and request_allows("high")):
                return None
        elif not request_allows("lossless"):
            return None
        return "bf16", "ranked", experts.fp32_combine, False

    def _route_single_head(
        self,
        owned_h: torch.Tensor,
        head: int,
        route_mode: str,
        workspace: dict | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Route one contiguous head ``[N, D]``, always returning local IDs ``0..E-1``."""
        if route_mode == "base_fast":
            routed = self.router.route_head_base_ranked(
                owned_h, head, fast_fp8_tier=True, workspace=workspace
            )
            if routed is not None:
                return routed
            routed = self.router.route_head_ranked(owned_h, head)
            if routed is not None:
                return routed
        elif route_mode == "base":
            routed = self.router.route_head_base_ranked(
                owned_h, head, fast_fp8_tier=False, workspace=workspace
            )
            if routed is not None:
                return routed
        elif route_mode == "ranked":
            routed = self.router.route_head_ranked(owned_h, head)
            if routed is not None:
                return routed
        ids_h, weights_h = self.router.route_head_torch(owned_h, head)
        return ids_h, weights_h, None, None

    def _forward_sdma(
        self,
        x,
        parts,
        gather_beside,
        scatter_beside,
        *,
        w8a16_tail_start: int = 0,
        _chunk_tails: list[int | None] | None = None,
        _chunk_ranges: list[tuple[tuple[int, int], ...] | None] | None = None,
        return_fp8_routed: bool = False,
    ):
        """Return None only before either callback runs, when fallback is safe."""
        from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_a2a import (
            SDMA_A2A,
            _align64,
            sdma_a2a_ready,
        )

        if len(x) == 0 or not sdma_a2a_ready(self.ep_group, opt_in=True):
            return None
        stream_key = _stream_key(x.device)
        if stream_key in _HIP_SDMA_MOE_ACTIVE:
            return None

        # Reserve before launching any transfers. Unchunked single-part calls may
        # use head-major 64B-aligned slots on gather and combine exchanges; interior
        # multi-chunk calls pack previous output + next input in one slot.
        t_local = len(parts[0])
        esz = x.element_size()
        chunk_bytes = parts[0].numel() * esz
        ep = self.ep_size
        h_loc = self.local_num_heads
        d = self.head_dim
        if len(parts) == 1:
            head_peer_bytes = t_local * d * esz
            head_slot_stride = _align64(ep * head_peer_bytes)
            combine_bytes = h_loc * head_slot_stride
            need = max(chunk_bytes, combine_bytes)
        else:
            need = 2 * _align64(chunk_bytes)
        if not SDMA_A2A._reserve(need):
            return None

        _HIP_SDMA_MOE_ACTIVE.add(stream_key)
        try:
            return self._forward_sdma_body(
                x,
                parts,
                gather_beside,
                scatter_beside,
                t_local=t_local,
                esz=esz,
                ep=ep,
                h_loc=h_loc,
                d=d,
                head_peer_bytes=head_peer_bytes if len(parts) == 1 else 0,
                head_slot_stride=head_slot_stride if len(parts) == 1 else 0,
                combine_bytes=combine_bytes if len(parts) == 1 else 0,
                w8a16_tail_start=w8a16_tail_start,
                _chunk_tails=_chunk_tails,
                _chunk_ranges=_chunk_ranges,
                return_fp8_routed=return_fp8_routed,
            )
        finally:
            _HIP_SDMA_MOE_ACTIVE.discard(stream_key)

    def _forward_sdma_body(
        self,
        x,
        parts,
        gather_beside,
        scatter_beside,
        *,
        t_local: int,
        esz: int,
        ep: int,
        h_loc: int,
        d: int,
        head_peer_bytes: int,
        head_slot_stride: int,
        combine_bytes: int,
        w8a16_tail_start: int = 0,
        _chunk_tails: list[int | None] | None = None,
        _chunk_ranges: list[tuple[tuple[int, int], ...] | None] | None = None,
        return_fp8_routed: bool = False,
    ):
        from sglang.kernels.ops.diffusion.gemm.magi2_moe_triton import (
            magi2_moe_pack_gather_head_sdma,
            magi2_moe_pack_gather_sdma,
            magi2_moe_unpack_scatter_head_major,
            magi2_moe_unpack_scatter_head_major_fp8,
        )
        from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_a2a import (
            SDMA_A2A,
        )

        gather = gather_beside if gather_beside is not None else (lambda: None)
        scatter = scatter_beside if scatter_beside is not None else (lambda: None)
        if len(parts) > 1:
            recv, shared = SDMA_A2A.exchange_beside(self._pack_gather(parts[0]), gather)
            if recv is None:
                return None
            owned = self._unpack_gather(recv)
            routed, specific = self._sdma_pipeline(
                x,
                parts,
                owned,
                scatter,
                chunk_tails=_chunk_tails,
                chunk_ranges=_chunk_ranges,
            )
            return routed, shared, specific

        rank = self.ep_rank
        bidi = self._resolve_hip_bidi_sdma_backend(x)
        if bidi is not None:
            # Bidirectional H-Head SDMA Compute-Communication Overlap:
            # Reserve two distinct head-major SDMA slots (gather + combine) out of
            # the 3-slot pool (zero extra IPC HBM). Pack and post per-head Gather
            # tokens upfront (final=True), run shared MLP behind Head 0 Gather,
            # then pipeline wait(Gather[h]) -> contiguous Route+MoE[h] -> post
            # Combine[h] so Gather[h+1..] and Combine[0..h-1] fly concurrently on
            # SDMA copy engines while CUs execute Head h.
            backend, route_mode, round_gu, base_mode = bidi
            slot_g = SDMA_A2A.begin(combine_bytes)
            if slot_g is None:
                return None
            slot_c = SDMA_A2A.begin(combine_bytes)
            if slot_c is None:
                return None
            kernel = _ranked_kernel(backend)
            ws = _get_moe_workspace(x.device)
            experts = self.experts.num_experts_per_head
            bypass_mode = self._nonvideo_bypass_mode()
            eff_tail = (
                _chunk_tails[0]
                if _chunk_tails is not None
                else (
                    w8a16_tail_start
                    if (bypass_mode is not None and w8a16_tail_start > 0)
                    else None
                )
            )
            eff_ranges = (
                _chunk_ranges[0]
                if (_chunk_ranges is not None and bypass_mode is not None)
                else None
            )
            gather_tokens: list[tuple[int, int, int]] = []
            waited_gather: list[bool] = [False] * h_loc
            combine_tokens: list[tuple[int, int, int]] = []
            with _lease_hip_sdma_send_scratch(
                x.device, x.numel(), x.dtype
            ) as send_scratch:
                send_hm = send_scratch.view(h_loc, ep, t_local, d)
                recv_g_heads = []
                try:
                    for h in range(h_loc):
                        h_off = h * head_slot_stride
                        recv_g_h = SDMA_A2A.view(
                            slot_g + h_off, ep * head_peer_bytes, x.dtype
                        ).view(ep, t_local, d)
                        recv_g_heads.append(recv_g_h)
                        magi2_moe_pack_gather_head_sdma(
                            x, send_hm[h], recv_g_h[rank], ep, rank, h, h_loc
                        )
                        s_ptr = send_hm[h].data_ptr()
                        tok_g = SDMA_A2A.post(
                            {
                                p: (
                                    s_ptr + p * head_peer_bytes,
                                    head_peer_bytes,
                                    slot_g + h_off + rank * head_peer_bytes,
                                )
                                for p in SDMA_A2A.peers
                            },
                            final=True,
                        )
                        gather_tokens.append(tok_g)

                    shared = gather()

                    for h in range(h_loc):
                        SDMA_A2A.wait(gather_tokens[h])
                        waited_gather[h] = True
                        owned_h = recv_g_heads[h].view(ep * t_local, d)
                        send_h = send_hm[h].view(ep * t_local, d)
                        h_off = h * head_slot_stride
                        recv_c_h = SDMA_A2A.view(
                            slot_c + h_off, ep * head_peer_bytes, x.dtype
                        ).view(ep, t_local, d)
                        ids_h, weights_h, ranks_h, counts_h = self._route_single_head(
                            owned_h, h, route_mode, ws
                        )
                        if backend == "fp8" and (ranks_h is None or counts_h is None):
                            from sglang.kernels.ops.diffusion.gemm.magi2_moe_triton import (
                                _hip_compute_expert_ranks,
                            )

                            ranks_h, counts_h = _hip_compute_expert_ranks(
                                ids_h, experts, workspace=ws
                            )
                        output = dict(
                            out=send_h,
                            id_offset=0,
                            own_out=recv_c_h[rank],
                            own_rank=rank,
                            t_local=t_local,
                        )
                        if backend == "bf16":
                            output.update(round_gu_bf16=round_gu, base_mode=base_mode)
                        self.experts._run_ranked(
                            backend,
                            kernel,
                            owned_h,
                            ids_h,
                            weights_h,
                            ranks_h,
                            counts_h,
                            head=h,
                            workspace=ws,
                            tail_start=eff_tail,
                            tail_ranges=eff_ranges,
                            use_bf16_tail=bypass_mode == "bf16",
                            use_w4a16_tail=bypass_mode == "w4a16",
                            **output,
                        )
                        is_last = h == h_loc - 1
                        s_ptr = send_h.data_ptr()
                        tok_c = SDMA_A2A.post(
                            {
                                p: (
                                    s_ptr + p * head_peer_bytes,
                                    head_peer_bytes,
                                    slot_c + h_off + rank * head_peer_bytes,
                                )
                                for p in SDMA_A2A.peers
                            },
                            final=is_last,
                            earlier=tuple(combine_tokens) if is_last else (),
                        )
                        combine_tokens.append(tok_c)
                    specific = scatter()
                    for idx, tok_g in enumerate(gather_tokens):
                        if not waited_gather[idx]:
                            SDMA_A2A.wait(tok_g)
                    for tok_c in combine_tokens:
                        SDMA_A2A.wait(tok_c)
                except BaseException:
                    # Wait on ALL posted local sends (wait() only enqueues GPU
                    # waits and does not confirm host completion).
                    if not SDMA_A2A._wait_local_sends(
                        gather_tokens + combine_tokens, keep=(send_scratch,)
                    ):
                        _retire_hip_sdma_send_scratch(x.device)
                    raise

            recv_all = SDMA_A2A.view(slot_c, combine_bytes, x.dtype)
            if return_fp8_routed and x.dtype == torch.bfloat16:
                routed = magi2_moe_unpack_scatter_head_major_fp8(
                    recv_all, ep, h_loc, d, head_slot_stride // esz, t_local
                )
            else:
                routed = torch.empty(x.shape, dtype=x.dtype, device=x.device)
                magi2_moe_unpack_scatter_head_major(
                    recv_all, routed, ep, h_loc, d, head_slot_stride // esz
                )
            return routed, shared, specific

        # Fused Gather SDMA fallback (H_loc == 1, MXFP8, grouped_fp8, non-BF16):
        # pack peer shards into reusable scratch while writing this rank's own
        # shard directly into the SDMA receive slot.
        gather_peer_bytes = t_local * h_loc * d * esz
        slot_g = SDMA_A2A.begin(ep * gather_peer_bytes)
        if slot_g is None:
            return None
        recv_g = SDMA_A2A.view(slot_g, ep * gather_peer_bytes, x.dtype).view(
            ep, t_local, h_loc * d
        )
        with _lease_hip_sdma_send_scratch(x.device, x.numel(), x.dtype) as send_scratch:
            send_g = send_scratch.view(ep, t_local, h_loc * d)
            magi2_moe_pack_gather_sdma(x, send_g, recv_g[rank], ep, rank)
            src_ptr = send_g.data_ptr()
            tok_g: tuple[int, int, int] | None = None
            try:
                tok_g = SDMA_A2A.post(
                    {
                        p: (
                            src_ptr + p * gather_peer_bytes,
                            gather_peer_bytes,
                            slot_g + rank * gather_peer_bytes,
                        )
                        for p in SDMA_A2A.peers
                    }
                )
                shared = gather()
                SDMA_A2A.wait(tok_g)
            except BaseException:
                if tok_g is not None and not SDMA_A2A._wait_local_sends(
                    [tok_g], keep=(send_scratch,)
                ):
                    _retire_hip_sdma_send_scratch(x.device)
                raise
            owned = recv_g.view(ep * t_local, h_loc, d)

        out = self._run_local_experts(
            owned,
            w8a16_tail_start=w8a16_tail_start,
            _resolved_tail_start=(
                _chunk_tails[0] if _chunk_tails is not None else None
            ),
            _resolved_tail_ranges=(
                _chunk_ranges[0] if _chunk_ranges is not None else None
            ),
        )
        recv, specific = SDMA_A2A.exchange_beside(self._pack_scatter(out), scatter)
        if recv is None:
            routed = self._scatter_owned_heads(out, num_tokens=len(x))
            specific = scatter()
        elif return_fp8_routed and x.dtype == torch.bfloat16:
            routed = magi2_moe_unpack_scatter_head_major_fp8(
                recv.reshape(-1), ep, 1, h_loc * d, 0, t_local
            )
        else:
            routed = torch.empty(x.shape, dtype=x.dtype, device=x.device)
            magi2_moe_unpack_scatter_head_major(
                recv.reshape(-1), routed, ep, 1, h_loc * d, 0
            )
        return routed, shared, specific

    def _sdma_pipeline(
        self, x, parts, owned, scatter, *, chunk_tails=None, chunk_ranges=None
    ):
        """Three slots keep the current gather live across the next exchange."""
        from sglang.multimodal_gen.runtime.distributed.device_communicators.sdma_a2a import (
            SDMA_A2A,
            _align64,
        )

        tails = chunk_tails if chunk_tails is not None else [None] * len(parts)
        ranges = chunk_ranges if chunk_ranges is not None else [None] * len(parts)
        rank = self.ep_rank
        routed = torch.empty_like(x)
        outputs = routed.split(len(parts[0]))

        # Gather the second input beside the first expert computation.
        recv, out = SDMA_A2A.exchange_beside(
            self._pack_gather(parts[1]),
            functools.partial(
                self._run_local_experts,
                owned,
                _resolved_tail_start=tails[0],
                _resolved_tail_ranges=ranges[0],
            ),
        )
        owned = self._unpack_gather(recv)

        for idx in range(1, len(parts) - 1):
            # Scatter the previous output and gather the next input beside Experts[idx].
            prev = self._pack_scatter(out)
            nxt = self._pack_gather(parts[idx + 1])
            offset = _align64(prev.nbytes)
            slot = SDMA_A2A.begin(offset + _align64(nxt.nbytes))
            segments = (
                (prev.data_ptr(), prev[0].nbytes, slot),
                (nxt.data_ptr(), nxt[0].nbytes, slot + offset),
            )
            token: tuple[int, int, int] | None = None
            try:
                token = SDMA_A2A.post_multi(
                    {
                        p: [
                            (ptr + p * size, size, base + rank * size)
                            for ptr, size, base in segments
                        ]
                        for p in SDMA_A2A.peers
                    }
                )
                scattered = SDMA_A2A.view(slot, prev.nbytes, x.dtype).view_as(prev)
                recv = SDMA_A2A.view(slot + offset, nxt.nbytes, x.dtype).view_as(nxt)
                scattered[rank].copy_(prev[rank])
                recv[rank].copy_(nxt[rank])
                out = self._run_local_experts(
                    owned,
                    _resolved_tail_start=tails[idx],
                    _resolved_tail_ranges=ranges[idx],
                )
                SDMA_A2A.wait(token)
            except BaseException:
                if token is not None:
                    SDMA_A2A._wait_local_sends([token], keep=(prev, nxt))
                raise
            outputs[idx - 1].copy_(self._unpack_scatter(scattered, len(parts[idx - 1])))
            owned = self._unpack_gather(recv)

        # Finish the two remaining scatters beside the last experts and modality branch.
        recv, out = SDMA_A2A.exchange_beside(
            self._pack_scatter(out),
            functools.partial(
                self._run_local_experts,
                owned,
                _resolved_tail_start=tails[-1],
                _resolved_tail_ranges=ranges[-1],
            ),
        )
        outputs[-2].copy_(self._unpack_scatter(recv, len(parts[-2])))
        recv, specific = SDMA_A2A.exchange_beside(self._pack_scatter(out), scatter)
        outputs[-1].copy_(self._unpack_scatter(recv, len(parts[-1])))
        return routed, specific

    # Opaque to dynamo, like the experts: the router histogram is an atomic side
    # output consumed by the expert sort.
    @torch._dynamo.disable()
    def _ranked_moe(
        self,
        owned: torch.Tensor,
        flat: torch.Tensor,
        *,
        w8a16_tail_start: int = 0,
        _resolved_tail_start: int | None = None,
        _resolved_tail_ranges: tuple[tuple[int, int], ...] | None = None,
    ) -> torch.Tensor | None:
        """Fused routing and grouped expert GEMMs, or None for the unfused path.
        Same math in bf16 with fp32 accumulation, but not the summation order of
        ``fused_experts``, so only requests that allow lossless run it."""
        fp4 = self.experts._blackwell_fp4
        if fp4 is not None:
            if not request_allows("high"):
                raise ValueError("NVFP4 experts require quality='high'")
            prefetch_args = {}
            release = None
            if self.ep_size in (1, 2):
                # SM120 consumes head-local IDs directly from the Base router.
                packed, release, take_head = acquire_experts(fp4)
                if packed is not None:
                    prefetch_args["packed"] = packed
                if take_head is not None:
                    prefetch_args["take_head"] = take_head
                ids, weights, _, _ = self.router.route_base_ranked(owned)
                tokens = owned
            else:
                routed = self.router.route_ranked(owned, with_ranks=False)
                ids, weights = self.router(owned) if routed is None else routed
                tokens = flat
            mixed = self.nvfp4_activation == "mixed"
            if _resolved_tail_start == 0 and _resolved_tail_ranges is None:
                _resolved_tail_ranges = ((0, owned.shape[0]),)
            early = self.nvfp4_activation == "w4a16"
            if mixed:
                step = get_forward_context().current_timestep
                early = step is not None and 0 <= step < fp4.w4a16_early_steps
            result = fp4(
                tokens,
                ids,
                weights,
                early_step=early,
                nonvideo_tail_start=(_resolved_tail_start or w8a16_tail_start)
                if mixed
                else 0,
                nonvideo_tail_ranges=_resolved_tail_ranges if mixed else None,
                **prefetch_args,
            )
            if release is not None:
                release(packed)
            return result
        if self.experts.fp32_combine:
            if self.use_grouped_base(owned):
                if not (
                    torch.version.hip is not None
                    and self.prefer_ranked_in_high
                    and request_allows("high")
                    and self.experts.w2_packed is None
                ):
                    routed = self.router.route_base_ranked(owned)
                    if routed is not None:
                        return self.experts.forward_grouped_base(flat, *routed)
                    return self.experts.forward_grouped_base(flat, *self.router(owned))
            elif not (
                owned.is_cuda
                and (
                    self.experts._has_released_bf16()
                    or (self.prefer_ranked_in_high and request_allows("high"))
                )
            ):
                return None
        elif not (
            owned.is_cuda
            and (self.experts._has_released_bf16() or request_allows("lossless"))
        ):
            return None
        from sglang.kernels.ops.diffusion import magi2_moe_ranked_supported

        if not magi2_moe_ranked_supported(
            owned.device, self.head_dim, self.experts.intermediate_size
        ):
            return None
        bypass_mode = self._nonvideo_bypass_mode()
        eff_tail = (
            _resolved_tail_start
            if _resolved_tail_start is not None
            else (
                w8a16_tail_start
                if (bypass_mode is not None and w8a16_tail_start > 0)
                else None
            )
        )
        eff_ranges = _resolved_tail_ranges if bypass_mode is not None else None
        if (
            torch.version.hip is not None
            and (
                self.experts._fp8_hip_weights is not None
                or (self.experts._w13_q is not None and not self.experts.grouped_fp8)
            )
            and self.experts.fp32_combine
        ):
            ws = _get_moe_workspace(owned.device)
            routed_base = self.router.route_base_ranked(
                owned, fast_fp8_tier=True, workspace=ws
            )
            if routed_base is not None:
                ids, weights, ranks, counts = routed_base
                h_loc = self.local_num_heads
                out = torch.empty_like(flat)
                backend = self.experts._ranked_backend()
                kernel = _ranked_kernel(backend)
                for h in range(h_loc):
                    self.experts._run_ranked(
                        backend,
                        kernel,
                        owned[:, h, :],
                        ids[h],
                        weights[h],
                        ranks[h],
                        counts[h],
                        head=h,
                        workspace=ws,
                        out=out[h::h_loc],
                        tail_start=eff_tail,
                        tail_ranges=eff_ranges,
                        use_bf16_tail=bypass_mode == "bf16",
                    )
                return out
        routed = self.router.route_ranked(owned)
        if routed is None:
            # When BF16 weights were released for a gfx950 format,
            # fused routing may decline small/non-pow2 expert counts or non-sigmoid
            # scoring; route via torch and let forward_ranked compute ranks on GPU.
            if self.experts._has_released_bf16() and (
                self.experts._fp8_hip_weights is not None
                or self.experts._mxfp4_hip_weights is not None
            ):
                ids, weights = self.router(owned)
                routed = (ids.to(torch.int32), weights, None, None)
            else:
                return None
        return self.experts.forward_ranked(
            flat,
            *routed,
            tail_start=eff_tail if bypass_mode is not None else None,
            tail_ranges=eff_ranges if bypass_mode is not None else None,
            use_bf16_tail=bypass_mode == "bf16",
            use_w4a16_tail=bypass_mode == "w4a16",
        )

    def _pack_gather(self, x: torch.Tensor) -> torch.Tensor:
        # Each destination rank owns a contiguous run of heads.
        return (
            x.view(len(x), self.ep_size, self.local_num_heads, self.head_dim)
            .transpose(0, 1)
            .contiguous()
            .view(self.ep_size, -1)
        )

    def _unpack_gather(self, recv: torch.Tensor) -> torch.Tensor:
        return recv.view(-1, self.local_num_heads, self.head_dim)

    def _pack_scatter(self, out: torch.Tensor) -> torch.Tensor:
        return out.contiguous().view(self.ep_size, -1)

    def _unpack_scatter(self, recv: torch.Tensor, num_tokens: int) -> torch.Tensor:
        # Restore the original token-major layout in ascending head order.
        return (
            recv.view(self.ep_size, num_tokens, self.local_num_heads, self.head_dim)
            .transpose(0, 1)
            .contiguous()
            .view(num_tokens, self.hidden_size)
        )

    def _gather_owned_heads(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.ep_size == 1:
            return self._unpack_gather(hidden_states)
        send = self._pack_gather(hidden_states)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.ep_group)
        return self._unpack_gather(recv)

    def _scatter_owned_heads(
        self, out: torch.Tensor, *, num_tokens: int
    ) -> torch.Tensor:
        if self.ep_size == 1:
            return out.reshape(num_tokens, self.hidden_size)
        send = self._pack_scatter(out)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=self.ep_group)
        return self._unpack_scatter(recv, num_tokens)
