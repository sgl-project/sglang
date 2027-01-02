# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resident weights include dormant slots. Dispatch sees only the active subset."""

import msgspec
import numpy as np
import torch
import torch.distributed as dist

from sglang.srt.eplb.eplb_algorithms.resident import primary_mask, solve_resident
from sglang.srt.eplb.expert_location import ExpertLocationMetadata
from sglang.srt.runtime_context import get_device, get_exec, get_parallel, get_spec


def init_resident_placement(experts: int, size: int, ranks: int) -> torch.Tensor:
    """Contiguous primaries followed by the next rank's rows, wrapping at E."""
    width, extra = divmod(experts, ranks)
    r = torch.arange(ranks, device="cpu")
    starts = r * width + r.clamp(max=extra)
    return (
        (starts[:, None] + torch.arange(size // ranks, device="cpu")) % experts
    ).flatten()


class ResidentTransfer(msgspec.Struct):
    end: int
    rows: dict[int, tuple[list[int], list[int]]] = {}
    sends: list[tuple[int, int, int, int]] = []
    recvs: list[tuple[int, int]] = []


def plan_resident_transfer(
    old_map: torch.Tensor,
    new_map: torch.Tensor,
    start: int,
    rank: int,
    num_local: int,
) -> ResidentTransfer:
    """Pack the longest layer prefix that fits on every destination rank."""
    old, new = old_map.numpy(), new_map.numpy()
    num_layers, size = old.shape
    ranks = size // num_local
    positions = np.arange(size)
    hosts = positions // num_local
    slots = [0] * ranks
    plan = ResidentTransfer(start)
    for layer in range(start, num_layers):
        dst = np.flatnonzero(old[layer] != new[layer])
        counts = np.bincount(hosts[dst], minlength=ranks)
        if (counts + slots > num_local).any():
            break
        plan.end = layer + 1
        if not dst.size:
            continue

        # Dormant copies remain valid sources. Prefer the lowest local slot,
        # then the lowest global slot across all ranks.
        local = np.full((ranks, size), size, dtype=np.int64)
        np.minimum.at(local, (hosts, old[layer]), positions)
        wanted = new[layer, dst]
        src = local[hosts[dst], wanted]
        missing = src == size
        if missing.any():
            src[missing] = local.min(axis=0)[wanted[missing]]
        rows = []
        first = slots[rank]
        for i, j in zip(src.tolist(), dst.tolist()):
            peer, row = divmod(j, num_local)
            if i // num_local == rank:
                plan.sends.append((layer, i % num_local, peer, slots[peer]))
            if peer == rank:
                rows.append(row)
                if i // num_local != rank:
                    plan.recvs.append((i // num_local, slots[rank]))
            slots[peer] += 1
        if rows:
            plan.rows[layer] = rows, list(range(first, slots[rank]))
    return plan


class ResidentState:
    def __init__(self, layers: int, experts: int, size: int, ranks: int):
        self.ranks = ranks
        self.num_logical = experts
        self.max_splits = size - experts
        self.primary = torch.from_numpy(primary_mask(experts, size, ranks))
        self.host_map = init_resident_placement(experts, size, ranks).repeat(layers, 1)
        self.active_slot_mask = self.primary.repeat(layers, 1)
        self.protect = [False] * layers
        self.plan_m = [16] * layers
        self.split_route_cfg = {}

    @classmethod
    def initialize(cls, common, rank):
        if common is None:
            raise ValueError("Resident EPLB requires a model with routed experts")
        cfg = common["model_config_for_expert_location"]
        ep = common["ep_size"]
        moe = get_exec().moe
        if not (
            2 <= ep <= 8
            and ep == get_parallel().attn_dp_size == get_parallel().tp_size
            and get_parallel().nnodes == get_parallel().pp_size == 1
            and 0 < moe.ep_num_redundant_experts <= cfg.num_logical_experts
            and moe.init_expert_location == "trivial"
            and moe.ep_dispatch_algorithm in ("static", "dynamic")
            and moe.expert_distribution_recorder_mode == "stat"
            and moe.elastic_ep_backend is None
            and get_spec().speculative_algorithm is None
            and not get_exec().overlap.enable_two_batch_overlap
        ):
            raise ValueError(
                "Resident EPLB requires single-node DP attention (DP=EP=TP, 2-8 ranks), "
                "PP=1, trivial placement, 1..E spares, stat recording and static or "
                "dynamic dispatch without speculation, elastic EP or two-batch overlap"
            )
        state = cls(
            cfg.num_layers, cfg.num_logical_experts, common["num_physical_experts"], ep
        )
        metadata = state.metadata(state.host_map, state.active_slot_mask, rank)
        metadata.resident = state
        state.host_map = metadata.physical_to_logical_map_cpu
        return metadata

    def maps(self, physical: torch.Tensor, active: torch.Tensor):
        slots = torch.arange(physical.size(-1), device=physical.device).expand_as(
            physical
        )
        shape = (*physical.shape[:-1], self.num_logical)
        first = physical.new_full(shape, physical.size(-1))
        last = physical.new_full(shape, -1)
        first.scatter_reduce_(
            -1, physical, slots.masked_fill(~active, physical.size(-1)), "amin"
        )
        last.scatter_reduce_(-1, physical, slots.masked_fill(~active, -1), "amax")
        return torch.stack((first, last.masked_fill(first == last, -1)), -1), 1 + (
            first != last
        ).long()

    def metadata(self, slots, active, rank):
        inverse, _ = self.maps(slots, active)
        device = get_device().device
        return ExpertLocationMetadata._init_raw(
            self.ranks, slots.to(device), inverse.to(device), moe_ep_rank=rank
        )

    def plan(self, history, rank):
        # One proposal keeps every peer's send/recv order identical.
        packed = torch.empty((2, *self.host_map.shape), dtype=torch.long, device="cpu")
        if rank == 0:
            layers = range(len(self.host_map))
            slots, active = solve_resident(
                history.cpu().numpy(),
                self.host_map.numpy(),
                self.active_slot_mask.numpy(),
                tuple(self.plan_m),
                tuple(self.protect),
                self.ranks,
                tuple(i in self.split_route_cfg for i in layers),
                8 * 8192 * 6,
            )
            packed[0].copy_(torch.from_numpy(slots))
            packed[1].copy_(torch.from_numpy(active))
        dist.broadcast(packed, src=0, group=get_parallel().moe_ep_group.cpu_group)
        mask = packed[1].bool()
        return self.metadata(packed[0], mask, rank), mask

    def _split_cfg(self, inverse: torch.Tensor) -> torch.Tensor:
        from sglang.srt.eplb.symm_dispatch import pack_split_route_cfg

        swap = ~self.primary[inverse[:, 0]]
        return pack_split_route_cfg(
            torch.where(swap[:, None], inverse.flip(1), inverse), self.max_splits
        )

    def publish(self, metadata, new, mask, layers):
        metadata.update(new, layers)
        for i in layers:
            self.active_slot_mask[i].copy_(mask[i])
            if i in self.split_route_cfg:
                cfg = self._split_cfg(new.logical_to_all_physical_map_cpu[i, :, :2])
                self.split_route_cfg[i].copy_(cfg, non_blocking=True)

    def keep_step(self, batch):
        if batch.is_extend_in_batch:
            return True
        counts = batch.original_global_num_tokens_cpu
        if counts is None:
            return True
        if len(counts) == self.ranks:
            return sum(counts) >= 8 * self.ranks
        # Local-only MLP batches still carry the synchronized prefill bit.
        total = torch.tensor(counts, device="cpu", dtype=torch.int32)
        dist.all_reduce(total, group=get_parallel().moe_ep_group.cpu_group)
        return total.item() >= 8 * self.ranks

    def bind_split_routes(self, model, metadata):
        import deep_gemm

        from sglang.kernels.ops.moe.eplb_symm_split_dispatch import is_supported_arch
        from sglang.srt.environ import envs
        from sglang.srt.eplb.symm_dispatch import SymmSplitDispatch
        from sglang.srt.layers.moe.mega_moe import _run_split_routed

        cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
        eligible = torch.zeros(len(self.host_map), dtype=torch.int32, device="cpu")
        sm100 = is_supported_arch()
        tail = model.model.late_layer_start
        for i in model.routed_experts_weights_of_layer.keys():
            self.protect[i] = tail is not None and i >= tail
            if self.protect[i] or not sm100:
                continue
            buf = model.model.layers[i].mlp.mega_moe_buffer()
            if buf.mma_type != "fp8xfp4":
                continue
            self.plan_m[i] = deep_gemm.get_block_m_for_mega_moe(
                self.ranks,
                buf.num_experts,
                buf.num_max_tokens_per_rank,
                cap,
                buf.num_topk,
                buf.mma_type,
            )
            eligible[i] = (
                (self.ranks, self.num_logical, self.max_splits) == (8, 384, 16)
                and (buf.num_experts, cap, buf.num_max_tokens_per_rank, self.plan_m[i])
                == (400, 8192, 9600, 240)
                and (buf.hidden, buf.intermediate_hidden, buf.num_topk)
                == (5120, 2304, 6)
                and (buf.activation, buf.num_shared_experts) == ("swiglu", 1)
            )

        device = metadata.physical_to_logical_map.device
        workspace = SymmSplitDispatch.create(device, eligible)
        for i in eligible.nonzero().flatten().tolist():
            layer = model.model.layers[i].mlp
            pairs = metadata.logical_to_all_physical_map_cpu[i, :, :2]
            layer.split_route_cfg = self.split_route_cfg[i] = self._split_cfg(pairs).to(
                device
            )
            layer.split_dispatch = workspace
            layer.physical_to_logical = metadata.physical_to_logical_map[i]
            layer.mega_routed_forward = _run_split_routed
