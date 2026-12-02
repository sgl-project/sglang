"""Run routed FP4 prefill experts with WGMMA."""

import logging
import socket
from typing import Optional

import torch
import torch.distributed as dist
from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.moe.nvfp4_wgmma_moe import (
    MARLIN_BLOCKS_PER_SM,
    MAX_LOCAL_EXPERTS,
    WGMMA_BLOCK_SIZE_M,
    build_wgmma_modules,
    jit_module,
)
from sglang.srt.environ import envs


def _routed_expert_outputs(
    experts: nn.Module,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    deferred_norm=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    hidden_states = hidden_states.contiguous()
    device, dtype = hidden_states.device, hidden_states.dtype
    num_tokens, hidden = hidden_states.shape
    topk = topk_ids.shape[1]
    gate_up_n = 2 * hidden
    num_local = experts.num_local_experts
    num_routes = num_tokens * topk

    source_topk_ids = topk_ids.to(torch.int32).contiguous()
    local_topk_ids = torch.empty_like(source_topk_ids)
    gate_up = torch.empty((num_routes, gate_up_n), device=device, dtype=dtype)
    packed_workspace = torch.empty(
        (num_routes + num_local * (WGMMA_BLOCK_SIZE_M - 1), hidden),
        device=device,
        dtype=dtype,
    )
    intermediate = packed_workspace[:num_routes]

    # A rank gets only its own share of the routes, so the load per local expert is the count over ALL experts.
    routes_per_expert = num_routes / experts.global_num_experts
    adaptive = routes_per_expert < 2 * WGMMA_BLOCK_SIZE_M
    gate_up_module = jit_module(gate_up_n, hidden, adaptive=adaptive, fusion=True)
    down_module = jit_module(hidden, hidden, adaptive=adaptive, fusion=False)

    blocks = (num_routes + 63) // 64 + num_local
    sorted_token_ids = torch.empty((blocks * 64,), device=device, dtype=torch.int32)
    expert_ids = torch.empty((blocks,), device=device, dtype=torch.int32)
    num_tokens_post_padded = torch.empty((97,), device=device, dtype=torch.int32)
    cursors = torch.empty((32,), device=device, dtype=torch.int32)
    hist = torch.empty(
        ((num_routes + 1023) // 1024, 32), device=device, dtype=torch.int32
    )
    gate_up_module.route(
        source_topk_ids,
        experts._expert_map,
        local_topk_ids,
        hist,
        cursors,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_local,
        True,
    )
    if deferred_norm is not None:
        weight = deferred_norm._get_effective_weight()
        gate_up_module.norm_gather(
            hidden_states,
            weight if weight is not None else hidden_states,
            packed_workspace,
            sorted_token_ids,
            num_tokens_post_padded,
            num_routes,
            topk,
            deferred_norm.eps,
            weight is not None,
        )
    share = getattr(experts, "_expert_share", None)
    if (
        share is not None
        and not adaptive
        and 6 * share.capacity <= num_routes == share.max_routes
    ):
        if deferred_norm is not None and share.mapped(experts):
            share.stage(
                experts, source_topk_ids, num_tokens_post_padded, packed_workspace
            )
        else:
            share.work[:, 1].add_(1)
            share = None
    else:
        share = None
    gate_up_module.gemm(
        hidden_states,
        gate_up,
        packed_workspace,
        experts.w13_weight,
        experts.w13_weight_scale,
        experts.w13_weight_scale_2,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk,
        num_tokens,
        gate_up_n,
        hidden,
        MARLIN_BLOCKS_PER_SM,
        int(deferred_norm is not None),
        0,
    )
    gate_up_module.activate(
        gate_up,
        packed_workspace,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        True,
    )
    gate_up_module.copy_fallback(
        packed_workspace, gate_up.view(-1, hidden), num_tokens_post_padded
    )
    if routes_per_expert >= 128:
        small_tiles = 0
    elif routes_per_expert < 32:
        small_tiles = -1
    else:
        small_tiles = 2 if routes_per_expert >= 48 else 1
    down_module.gemm(
        intermediate,
        intermediate,
        gate_up.view(-1, hidden),
        experts.w2_weight,
        experts.w2_weight_scale,
        experts.w2_weight_scale_2,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        1,
        num_routes,
        hidden,
        hidden,
        MARLIN_BLOCKS_PER_SM,
        1,
        small_tiles,
    )
    if share is not None:
        share.complete(experts, gate_up_module, gate_up, sorted_token_ids, intermediate)
    return intermediate.view(num_tokens, topk, hidden), local_topk_ids


def prefill_experts_forward(
    experts: nn.Module,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    post_expert_norm: nn.Module,
    pre_expert_norm: Optional[nn.Module] = None,
) -> torch.Tensor:
    from sglang.srt.layers.muse_spark.muse_spark_fp4_marlin_decode import (
        _finalize_expert_outputs,
    )
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm

    deferred_norm = None
    if pre_expert_norm is not None:
        if (
            type(pre_expert_norm) is MuseSpark1xRMSNorm
            and hidden_states.is_contiguous()
            and hidden_states.dtype == torch.bfloat16
            and (
                pre_expert_norm._get_effective_weight() is None
                or (
                    pre_expert_norm._get_effective_weight().dtype == torch.bfloat16
                    and pre_expert_norm._get_effective_weight().is_contiguous()
                )
            )
            and topk_ids.shape[1] * experts.num_local_experts
            <= 2 * experts.global_num_experts
        ):
            deferred_norm = pre_expert_norm
        else:
            hidden_states = pre_expert_norm(hidden_states)
    expert_outputs, local_topk_ids = _routed_expert_outputs(
        experts, hidden_states, topk_ids, deferred_norm
    )
    return _finalize_expert_outputs(
        experts,
        hidden_states,
        topk_scores,
        post_expert_norm,
        expert_outputs,
        local_topk_ids,
    )


def prefill_experts_enabled(experts, hidden_size: int) -> bool:
    if not (
        envs.SGLANG_ENABLE_MUSE_SPARK_MARLIN_PREFILL_KERNEL.get()
        and experts.num_local_experts <= MAX_LOCAL_EXPERTS
        and experts.expert_tp_size == 1
        and current_arch().cuda is not None
        and current_arch().cuda.is_sm(9)
    ):
        return False
    intermediate = experts.intermediate_size_per_partition
    if hidden_size == intermediate and hidden_size % 2048 == 0:
        build_wgmma_modules(hidden_size, intermediate)
    return True


def prefill_experts_supported(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    post_expert_norm,
    prepared_input,
    ar_workspace,
) -> bool:
    if experts._expert_map is None:
        return False
    hidden = hidden_states.shape[1]
    return (
        post_expert_norm is not None
        and hidden_states.is_cuda
        and hidden == experts.intermediate_size_per_partition
        and hidden % 2048 == 0
        and prepared_input is None
        and ar_workspace is None
        and hidden_states.dtype == torch.bfloat16
    )


logger = logging.getLogger(__name__)
_FIELDS = (
    "w13_weight",
    "w13_weight_scale",
    "w13_weight_scale_2",
    "w2_weight",
    "w2_weight_scale",
    "w2_weight_scale_2",
)


class ExpertShare:
    def __init__(self, layers, group, max_tokens):
        self.ready = False
        self.rank = rank = group.rank_in_group
        try:
            from cuda.bindings import driver

            from sglang.kernels.jit.utils import load_jit
            from sglang.kernels.ops.communication.all_reduce import IPCManager

            dev = torch.cuda.current_device()
            if not 0 < len(layers) < 8192 or max_tokens <= 0:
                raise ValueError("expert layout")
            first = layers[0]
            self.hidden = h = first.hidden_size
            if (
                h % 2048
                or torch.cuda.get_device_capability(dev) != (9, 0)
                or dev != rank
                or group.world_size != 8
            ):
                raise ValueError("device layout")
            atom = driver.CUdevice_P2PAttribute.CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED
            for other in range(8):
                if other != rank:
                    err, native = driver.cuDeviceGetP2PAttribute(atom, dev, other)
                    if (
                        int(err)
                        or not native
                        or not torch.cuda.can_device_access_peer(dev, other)
                    ):
                        raise ValueError("peer access")
            expected = torch.arange(256, device=dev, dtype=torch.int32) - rank * 32
            expected.masked_fill_((expected < 0) | (expected >= 32), -1)
            self.refs = [[getattr(m, k).detach() for k in _FIELDS] for m in layers]
            spec = [
                (4, (32, h // 16, 4 * h)),
                (1, (32, h // 16, 2 * h)),
                (2, (32,)),
                (4, (32, h // 16, 2 * h)),
                (1, (32, h // 16, h)),
                (2, (32,)),
            ]
            for layer, tensors in zip(layers, self.refs):
                if (
                    not layer._wgmma_prefill
                    or layer.hidden_size != h
                    or layer.intermediate_size_per_partition != h
                    or layer.num_local_experts != 32
                    or layer.global_num_experts != 256
                    or not torch.equal(layer._expert_map, expected)
                    or [(v.element_size(), tuple(v.shape)) for v in tensors] != spec
                    or not all(v.is_contiguous() for v in tensors)
                ):
                    raise ValueError("local expert layout")
            self.max_routes = max_tokens * first.top_k
            self.capacity = cap = max(
                64, min((32 << 20) // h, self.max_routes // 6) // 64 * 64
            )
            self.dense = (
                4 * torch.cuda.get_device_properties(dev).multi_processor_count
                + h // 128
                - 1
            ) // (h // 128)
            self.mod = load_jit(
                "expert_share",
                cuda_files=["muse_spark/expert_share.cuh"],
                cuda_wrappers=[
                    (n, "expert_share::" + n)
                    for n in ("plan", "pack", "acquire", "finish")
                ],
            )
            self.down = jit_module(h, h, peer_output=True)
            self.hist = expected.new_empty(((self.max_routes + 1023) // 1024 + 1, 256))
            self.work = torch.zeros((3, 32), dtype=torch.int64, device=dev)
            self.meta = expected.new_zeros(100)
            self.ids = torch.arange(3 * cap, dtype=torch.int32, device=dev)
            self.exids = self.ids[::64].contiguous() // cap
            self.weights = [v.new_empty((3, *v.shape[1:])) for v in self.refs[0]]
            self.layout = torch.tensor(
                [(v.data_ptr(), v[0].nbytes) for v in self.weights],
                device=dev,
                dtype=torch.uint64,
            )
            size = 256 + 4 * cap * h
            self.slab = expected.new_empty((3, size), dtype=torch.uint8)
            self.slab[:, :256].zero_()
            ipc = IPCManager()
            pointers = [self.slab.data_ptr()] + [
                v.data_ptr() for row in self.refs for v in row
            ]
            handles = [(list(v), int(n)) for v, n in ipc.batch_get_handles(pointers)]
            torch.cuda.synchronize()
            info = (
                socket.gethostname(),
                size,
                len(layers),
                self.max_routes,
                h,
                handles,
            )
        except Exception as exc:
            logger.info("Expert sharing unavailable: %s", exc)
            info = None
        infos = group.all_gather_object(info)
        if None in infos or len({i[:-1] for i in infos}) != 1:
            return
        try:
            mapped = torch.tensor(
                [list(ipc.batch_open_handles(i[-1])) for i in infos],
                device=dev,
                dtype=torch.uint64,
            )
            self.peers = mapped[:, 0].contiguous()
            self.sources = (
                mapped[:, 1:].reshape(8, len(layers), 6).transpose(0, 1).contiguous()
            )
            ok = True
        except Exception as exc:
            logger.info("Expert peer mapping unavailable: %s", exc)
            ok = False
        if not all(group.all_gather_object(ok)):
            ipc.destroy()
            return
        self.ipc = ipc
        for i, layer in enumerate(layers):
            layer._expert_share_id = i
            layer._expert_share = self
        self.ready = True
        logger.info("Expert sharing enabled for %d layers", len(layers))

    def activate(self):
        self.work[:, 0].fill_(1)

    def suspend(self):
        self.work[:, 0].zero_()

    def mapped(self, layer):
        return all(
            getattr(layer, k).data_ptr() == v.data_ptr()
            for k, v in zip(_FIELDS, self.refs[layer._expert_share_id])
        )

    def stage(self, layer, ids, padded, packed):
        self.mod.plan(
            ids,
            self.hist,
            padded,
            self.work,
            self.rank,
            layer._expert_share_id,
            self.capacity,
            self.dense,
            27 * self.hidden // 32,
        )
        for w, slab in zip(self.work.unbind(), self.slab.unbind()):
            self.mod.pack(w, slab, packed)

    def complete(self, layer, up, gate_up, slots, intermediate):
        h, n = self.hidden, 3 * self.capacity
        scratch = gate_up.view(-1, h)
        x, tmp, repair = scratch[:n], gate_up[n // 2 : 3 * n // 2], scratch[-n:]
        self.mod.acquire(
            self.work,
            self.peers,
            x,
            repair,
            self.meta,
            self.sources[layer._expert_share_id],
            self.layout,
        )
        up.gemm(
            x,
            tmp,
            x,
            *self.weights[:3],
            self.ids,
            self.exids,
            self.meta,
            1,
            n,
            2 * h,
            h,
            0,
            1,
            -2,
        )
        self.down.gemm(
            repair,
            repair,
            tmp.view(-1, h),
            *self.weights[3:],
            self.ids,
            self.exids,
            self.meta,
            1,
            n,
            h,
            h,
            0,
            1,
            -2,
        )
        self.mod.finish(self.work, self.slab, slots, intermediate)


def prepare_expert_share(runner):
    from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule

    # The switch is read first: with it off no rank runs the votes below.
    if (
        not envs.SGLANG_ENABLE_MUSE_SPARK_EXPERT_SHARE.get()
        or not dist.is_initialized()
    ):
        return None
    parallel = get_parallel()
    if parallel.tp_size != 8 or getattr(runner, "is_draft_worker", False):
        return None
    from .muse_spark_fp4_moe import MuseSpark1xFp4Experts

    layers = [m for m in runner.model.modules() if isinstance(m, MuseSpark1xFp4Experts)]
    for layer in layers:
        layer._expert_share = None
    group = parallel.tp_group
    enabled = (
        layers
        and torch.cuda.is_available()
        and envs.SGLANG_ENABLE_MUSE_SPARK_EXPERT_SHARE.get()
        and parallel.moe_ep_size == 8
    )
    enabled = enabled and not get_exec().overlap.enable_two_batch_overlap
    if not all(group.all_gather_object(bool(enabled))):
        return None
    schedule = get_schedule()
    state = ExpertShare(
        layers, group, schedule.chunked_prefill_size or schedule.max_prefill_tokens
    )
    return state if state.ready else None
