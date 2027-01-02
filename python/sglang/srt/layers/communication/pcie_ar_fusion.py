# SPDX-License-Identifier: Apache-2.0
"""Topology-adaptive PCIe P2P Push Fused AllReduce + Residual Add + RMSNorm.

Allocates zero-initialized 4-phase CUDA IPC Lamport workspaces before CUDA graph
capture on intra-node PCIe P2P groups (TP=2, TP=4 PIX / 2+2, TP=8 4+4) where
NVLink multicast / FlashInfer AR fusion is unavailable, and exposes the custom
op consumed by ``StageBoundary`` and ``RMSNorm.forward_with_allreduce_fusion``.
"""

from __future__ import annotations

import ctypes
import logging
import types
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn

from sglang.kernels.ops.communication.pcie_push_ar_fusion import (
    NUM_LAMPORT_PHASES,
    SUPPORTED_WORLD_SIZES,
    get_pcie_push_ar_fusion_module,
    is_supported_pcie_push_hidden_size,
    pcie_push_all_reduce_residual_norm,
)
from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
    gather_physical_device_ids,
    gpu_p2p_access_check,
    is_full_nvlink,
    is_one_nvlink_clique,
)
from sglang.srt.distributed.parallel_state import in_the_same_node_as
from sglang.srt.environ import envs as sglang_envs
from sglang.srt.layers.communication import ar_fusion
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_platform,
    get_resources,
)
from sglang.srt.utils import is_cuda, is_hip
from sglang.srt.utils.custom_op import register_custom_op

logger = logging.getLogger(__name__)

_is_cuda = is_cuda() and not is_hip()

_BUFFERS_KEY = "pcie_push_ar_fusion_workspaces"

# Workspace allocation capacity per rank per slot slice (supports up to 1 MiB payloads).
PCIE_PUSH_WORKSPACE_MAX_PAYLOAD_BYTES = 1024 * 1024
# Below this payload on dual-switch islands (4+4 TP=8, 2+2 TP=4), 1-hop 1-shot push
# avoids the 3-hop island pipeline latency; above it, island routing cuts cross-socket
# root-complex traffic to 1 / island_size of the payload.
_ISLAND_ONESHOT_MAX_BYTES = {
    4: 32 * 1024,
    8: 4 * 1024,
}


def _all_under_pcie_switch(physical_device_ids: Sequence[int]) -> bool:
    """True when every GPU pair shares a PCIe switch without crossing a CPU hostbridge."""
    if not _is_cuda or len(physical_device_ids) <= 1:
        return False
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handles = [
                pynvml.nvmlDeviceGetHandleByIndex(i) for i in physical_device_ids
            ]
            for i, h_i in enumerate(handles):
                for j in range(i + 1, len(handles)):
                    ancestor = pynvml.nvmlDeviceGetTopologyCommonAncestor(
                        h_i, handles[j]
                    )
                    if ancestor >= pynvml.NVML_TOPOLOGY_HOSTBRIDGE:
                        return False
            return True
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return False


def detect_pcie_topology(physical_device_ids: Sequence[int]) -> Tuple[int, bool]:
    """Return ``(island_size, switch_fabric)`` for a group's ordered physical GPUs."""
    world_size = len(physical_device_ids)
    switch_fabric = _all_under_pcie_switch(physical_device_ids)
    if world_size == 2:
        return 2, switch_fabric
    if world_size == 4:
        if switch_fabric:
            return 4, True
        if _all_under_pcie_switch(physical_device_ids[:2]) and _all_under_pcie_switch(
            physical_device_ids[2:]
        ):
            return 2, False
        return 4, False
    if world_size == 8:
        if _all_under_pcie_switch(physical_device_ids[:4]) and _all_under_pcie_switch(
            physical_device_ids[4:]
        ):
            return 4, switch_fabric
        return 8, switch_fabric
    return world_size, False


def default_max_fused_bytes(
    world_size: int, island_size: int, switch_fabric: bool
) -> int:
    """Maximum bf16 payload bytes routed through PCIe P2P push AR + RMSNorm."""
    if world_size == 2:
        return 512 * 1024 if switch_fabric else 256 * 1024
    if world_size == 4:
        if switch_fabric:
            return 256 * 1024
        return 512 * 1024 if island_size == 2 else 128 * 1024
    if world_size == 8:
        if island_size == 4:
            return 1024 * 1024
        return 128 * 1024 if switch_fabric else 64 * 1024
    return 0


def _group_can_p2p(cpu_group: dist.ProcessGroup, local_device_index: int) -> bool:
    world_size = dist.get_world_size(group=cpu_group)
    dev_tensor = torch.tensor([local_device_index], dtype=torch.int32, device="cpu")
    gathered = [
        torch.tensor([0], dtype=torch.int32, device="cpu") for _ in range(world_size)
    ]
    dist.all_gather(gathered, dev_tensor, group=cpu_group)
    local_devs = [int(t.item()) for t in gathered]
    skip_p2p_check = sglang_envs.SGLANG_SKIP_P2P_CHECK.get()
    for peer_dev in local_devs:
        if peer_dev == local_device_index:
            continue
        if skip_p2p_check:
            if not torch.cuda.can_device_access_peer(local_device_index, peer_dev):
                return False
        elif not gpu_p2p_access_check(local_device_index, peer_dev):
            return False
    return True


class PciePushArWorkspace:
    """Owns one TP/MoE subgroup's 4-phase CUDA IPC Lamport buffers and EpochCounter."""

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        island_size: int,
        switch_fabric: bool,
        slab_ptrs: Sequence[int],
        own_ptr: int,
        phase_bytes: int,
        oneshot_slot_bytes: int,
        island_slot_bytes: int,
        oneshot_max_bytes: int,
        max_fused_bytes: int,
        device: torch.device,
    ) -> None:
        self.rank = rank
        self.world_size = world_size
        self.island_size = island_size
        self.switch_fabric = switch_fabric
        self._own_ptr = own_ptr
        self._peer_ptrs = [
            int(p) for i, p in enumerate(slab_ptrs) if i != rank and int(p) != 0
        ]
        self.phase_bytes = phase_bytes
        self.oneshot_slot_bytes = oneshot_slot_bytes
        self.island_slot_bytes = island_slot_bytes
        self.oneshot_max_bytes = oneshot_max_bytes
        self.max_fused_bytes = max_fused_bytes
        self.slab_ptrs_cpu = torch.tensor(slab_ptrs, dtype=torch.int64, device="cpu")
        self.counter = torch.zeros(1, dtype=torch.int64, device=device)
        self.disabled = False

    def select_mode(self, payload_bytes: int) -> Tuple[int, int]:
        """Return ``(effective_island_size, slot_bytes)`` for ``payload_bytes``."""
        if (
            self.island_size < self.world_size
            and payload_bytes > self.oneshot_max_bytes
        ):
            return self.island_size, self.island_slot_bytes
        return self.world_size, self.oneshot_slot_bytes

    def close(self) -> None:
        if self.disabled:
            return
        self.disabled = True
        peer_ptrs = self._peer_ptrs
        self._peer_ptrs = []
        ptr = self._own_ptr
        self._own_ptr = 0
        if not peer_ptrs and ptr == 0:
            return
        lib = CudaRTLibrary()
        for peer_ptr in peer_ptrs:
            lib.cudaIpcCloseMemHandle(ctypes.c_void_p(peer_ptr))
        if ptr != 0:
            lib.cudaFree(ctypes.c_void_p(ptr))


def _create_group_workspace(
    coordinator,
    device: torch.device,
    hidden_dim: int,
) -> Optional[PciePushArWorkspace]:
    world_size = coordinator.world_size
    if world_size not in SUPPORTED_WORLD_SIZES:
        return None
    cpu_group = coordinator.cpu_group
    rank = coordinator.rank_in_group
    if not all(in_the_same_node_as(cpu_group, source_rank=0)):
        return None
    if is_one_nvlink_clique(cpu_group, device):
        return None
    physical_ids = gather_physical_device_ids(cpu_group, device)
    if is_full_nvlink(physical_ids, world_size):
        return None

    local_idx = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    local_ok = _group_can_p2p(cpu_group, local_idx)
    ok_flag = torch.tensor([1 if local_ok else 0], dtype=torch.int32, device="cpu")
    dist.all_reduce(ok_flag, op=dist.ReduceOp.MIN, group=cpu_group)
    if int(ok_flag.item()) == 0:
        return None

    island_size, switch_fabric = detect_pcie_topology(physical_ids)
    max_fused = default_max_fused_bytes(world_size, island_size, switch_fabric)
    topo_min = torch.tensor(
        [island_size, int(switch_fabric), max_fused], dtype=torch.int64, device="cpu"
    )
    topo_max = topo_min.clone()
    dist.all_reduce(topo_min, op=dist.ReduceOp.MIN, group=cpu_group)
    dist.all_reduce(topo_max, op=dist.ReduceOp.MAX, group=cpu_group)
    if not torch.equal(topo_min, topo_max) or int(topo_min[2].item()) <= 0:
        return None

    max_payload = max(PCIE_PUSH_WORKSPACE_MAX_PAYLOAD_BYTES, max_fused)
    if island_size < world_size:
        oneshot_max = _ISLAND_ONESHOT_MAX_BYTES.get(world_size, 16 * 1024)
        oneshot_slot = max(oneshot_max, 64 * 1024)
        island_slot = max_payload // island_size
        phase_bytes = max(
            world_size * oneshot_slot, (2 * island_size + 1) * island_slot
        )
    else:
        oneshot_max = max_fused
        oneshot_slot = max_payload
        island_slot = max_payload
        phase_bytes = world_size * oneshot_slot

    total_bytes = NUM_LAMPORT_PHASES * phase_bytes
    lib = CudaRTLibrary()
    own_void_p = None
    handle = None
    alloc_ok = 1
    try:
        lib.cudaSetDevice(local_idx)
        own_void_p = lib.cudaMalloc(total_bytes)
        # +0.0 bf16 is 0x0000: zero-fill and synchronize before publishing IPC handles.
        lib.cudaMemset(own_void_p, 0, total_bytes)
        lib.cudaDeviceSynchronize()
        handle = lib.cudaIpcGetMemHandle(own_void_p)
    except Exception as e:
        logger.warning("PCIe push AR workspace allocation failed: %r", e)
        alloc_ok = 0

    alloc_tensor = torch.tensor([alloc_ok], dtype=torch.int32, device="cpu")
    dist.all_reduce(alloc_tensor, op=dist.ReduceOp.MIN, group=cpu_group)
    if int(alloc_tensor.item()) == 0:
        if own_void_p is not None and own_void_p.value:
            lib.cudaFree(own_void_p)
        return None

    # Use broadcast_object_list rather than all_gather_object for gloo inference_mode safety.
    all_handles: List[List[Optional[object]]] = [[None] for _ in range(world_size)]
    all_handles[rank][0] = handle
    group_ranks = sorted(dist.get_process_group_ranks(group=cpu_group))
    for i, src_global_rank in enumerate(group_ranks):
        dist.broadcast_object_list(
            all_handles[i], src=src_global_rank, group=cpu_group, device="cpu"
        )

    slab_ptrs: List[int] = []
    open_ok = 1
    try:
        for i in range(world_size):
            if i == rank:
                slab_ptrs.append(int(own_void_p.value))
            else:
                peer_ptr = lib.cudaIpcOpenMemHandle(all_handles[i][0])
                slab_ptrs.append(int(peer_ptr.value))
    except Exception as e:
        logger.warning("PCIe push AR IPC handle open failed: %r", e)
        open_ok = 0

    open_tensor = torch.tensor([open_ok], dtype=torch.int32, device="cpu")
    dist.all_reduce(open_tensor, op=dist.ReduceOp.MIN, group=cpu_group)
    if int(open_tensor.item()) == 0:
        if own_void_p is not None and own_void_p.value:
            lib.cudaFree(own_void_p)
        return None

    # Pre-compile JIT kernels before CUDA graph capture begins.
    get_pcie_push_ar_fusion_module(world_size, world_size, hidden_dim)
    if island_size < world_size:
        get_pcie_push_ar_fusion_module(world_size, island_size, hidden_dim)

    dist.barrier(group=cpu_group)
    ws = PciePushArWorkspace(
        rank=rank,
        world_size=world_size,
        island_size=island_size,
        switch_fabric=switch_fabric,
        slab_ptrs=slab_ptrs,
        own_ptr=int(own_void_p.value),
        phase_bytes=phase_bytes,
        oneshot_slot_bytes=oneshot_slot,
        island_slot_bytes=island_slot,
        oneshot_max_bytes=oneshot_max,
        max_fused_bytes=max_fused,
        device=device,
    )
    register_comm_cleanup(ws)
    if rank == 0:
        logger.info(
            "Initialized PCIe push AR+RMSNorm fusion workspace: world_size=%d, "
            "island_size=%d, switch_fabric=%s, max_fused_bytes=%d KiB",
            world_size,
            island_size,
            switch_fabric,
            max_fused // 1024,
        )
    return ws


def _workspace_store() -> Optional[Dict[str, PciePushArWorkspace]]:
    try:
        return get_resources().buffers.get(_BUFFERS_KEY)
    except ValueError:
        return None


def _quant_communications_enabled() -> bool:
    try:
        return bool(get_exec().comm.enable_quant_communications)
    except ValueError:
        return False


def get_workspace(use_attn_tp_group: bool) -> Optional[PciePushArWorkspace]:
    store = _workspace_store()
    if not store:
        return None
    key = "attn_tp" if use_attn_tp_group else "moe_tp"
    ws = store.get(key)
    if ws is None or ws.disabled:
        return None
    return ws


def pre_initialize_pcie_push_ar_workspaces(
    *, hidden_dim: int, dtype: torch.dtype, device: torch.device
) -> None:
    """Allocate PCIe P2P push AR fusion workspaces before CUDA graph capture."""
    if (
        not _is_cuda
        or dtype != torch.bfloat16
        or not is_supported_pcie_push_hidden_size(hidden_dim)
        or get_platform().device_sm < 90
        or is_dp_attention_enabled()
        or get_exec().comm.flashinfer_allreduce_fusion_backend is not None
        or _quant_communications_enabled()
        or not ar_fusion.fused_push_plane_allowed()
    ):
        return

    from sglang.srt.layers.moe.utils import post_experts_reduction_group

    parallel = get_parallel()
    attn_group = parallel.attn_tp_group
    moe_group = post_experts_reduction_group()

    by_ranks: Dict[Tuple[int, ...], Optional[PciePushArWorkspace]] = {}
    store: Dict[str, PciePushArWorkspace] = {}
    for key, coord in (("attn_tp", attn_group), ("moe_tp", moe_group)):
        if coord is None or coord.world_size not in SUPPORTED_WORLD_SIZES:
            continue
        ranks_key = tuple(coord.ranks)
        if ranks_key not in by_ranks:
            by_ranks[ranks_key] = _create_group_workspace(coord, device, hidden_dim)
        ws = by_ranks[ranks_key]
        if ws is not None:
            store[key] = ws

    if store:
        get_resources().buffers[_BUFFERS_KEY] = store


def pcie_push_ar_fusion_applies(
    input_tensor: torch.Tensor,
    forward_batch=None,
    *,
    use_attn_tp_group: Optional[bool] = None,
) -> bool:
    """Fast eligibility predicate for StageBoundary fused completion checks."""
    if not _is_cuda:
        return False
    store = _workspace_store()
    if not store:
        return False
    if (
        is_dp_attention_enabled()
        or _quant_communications_enabled()
        or not ar_fusion.fused_push_plane_allowed()
    ):
        return False
    if use_attn_tp_group is None:
        ws = store.get("attn_tp") or store.get("moe_tp")
    else:
        ws = store.get("attn_tp" if use_attn_tp_group else "moe_tp")
    if ws is None or ws.disabled:
        return False
    if input_tensor.dtype != torch.bfloat16 or input_tensor.ndim != 2:
        return False
    hidden_size = input_tensor.shape[1]
    if not is_supported_pcie_push_hidden_size(hidden_size):
        return False
    # Symbolic batch-size bounds stay last for Dynamo tracing compatibility.
    num_tokens = input_tensor.shape[0]
    max_tokens = ws.max_fused_bytes // (hidden_size * 2)
    return 0 < num_tokens <= max_tokens


def _is_standard_rmsnorm_module(norm_module: nn.Module) -> bool:
    from sglang.kernels.fused_op import get_fused_op_backend
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.layernorm import GemmaRMSNorm, RMSNorm

    if type(norm_module) not in (RMSNorm, GemmaRMSNorm):
        return False
    if (
        bool(norm_module._forward_hooks)
        or bool(norm_module._forward_pre_hooks)
        or bool(nn.modules.module._global_forward_hooks)
        or bool(nn.modules.module._global_forward_pre_hooks)
        or norm_module.is_torch_compile
        or get_fused_op_backend() is not None
        or is_batch_invariant_mode_enabled()
    ):
        return False
    method = norm_module._forward_method
    if method is not None and (
        not isinstance(method, types.MethodType)
        or method.__func__ is not type(norm_module).forward_cuda
    ):
        return False
    if type(norm_module) is RMSNorm:
        if (
            not norm_module.has_weight
            or norm_module.cast_x_before_out_mul
            or norm_module.override_orig_dtype is not None
            or norm_module.fp32_residual
            or norm_module.variance_size_override is not None
            or norm_module._quant_linear is not None
        ):
            return False
    return True


def _fake_pcie_push_allreduce_residual_rmsnorm(
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    use_attn_tp_group: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(input_tensor), torch.empty_like(residual)


@register_custom_op(
    op_name="pcie_push_allreduce_residual_rmsnorm",
    fake_impl=_fake_pcie_push_allreduce_residual_rmsnorm,
)
def pcie_push_allreduce_residual_rmsnorm(
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    use_attn_tp_group: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ws = get_workspace(use_attn_tp_group)
    assert ws is not None, "PCIe push AR workspace must be initialized before launch"
    payload_bytes = input_tensor.numel() * 2
    effective_island, slot_bytes = ws.select_mode(payload_bytes)
    return pcie_push_all_reduce_residual_norm(
        partial=input_tensor,
        residual=residual,
        norm_weight=weight,
        slab_ptrs_cpu=ws.slab_ptrs_cpu,
        counter=ws.counter,
        rank=ws.rank,
        world_size=ws.world_size,
        island_size=effective_island,
        phase_bytes=ws.phase_bytes,
        slot_bytes=slot_bytes,
        eps=eps,
    )


def try_pcie_push_allreduce_residual_rmsnorm(
    *,
    norm_module: nn.Module,
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    use_attn_tp_group: bool,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Run fused PCIe P2P push AllReduce + Residual + RMSNorm if eligible."""
    ws = get_workspace(use_attn_tp_group)
    if (
        ws is None
        or not _is_standard_rmsnorm_module(norm_module)
        or not ar_fusion.fused_push_plane_allowed()
        or _quant_communications_enabled()
        or input_tensor.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not input_tensor.is_cuda
        or residual.device != input_tensor.device
        or weight.device != input_tensor.device
        or input_tensor.ndim != 2
        or residual.shape != input_tensor.shape
        or weight.shape != (input_tensor.shape[1],)
        or not is_supported_pcie_push_hidden_size(input_tensor.shape[1])
        or not input_tensor.is_contiguous()
        or not residual.is_contiguous()
        or not weight.is_contiguous()
        or input_tensor.data_ptr() % 16 != 0
        or residual.data_ptr() % 16 != 0
        or weight.data_ptr() % 16 != 0
    ):
        return None, None

    num_tokens, hidden_size = input_tensor.shape
    max_tokens = ws.max_fused_bytes // (hidden_size * 2)
    if not (0 < num_tokens <= max_tokens):
        return None, None

    return pcie_push_allreduce_residual_rmsnorm(
        input_tensor=input_tensor,
        residual=residual,
        weight=weight,
        eps=eps,
        use_attn_tp_group=use_attn_tp_group,
    )
