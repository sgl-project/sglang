"""Distribute V4.1's replicated vision towers over independent images."""

from collections.abc import Callable, Sequence
from functools import partial

import torch
import torch.distributed as dist
from sglang.srt.multimodal.deepseek_v41_image_processing import num_image_tokens


def local_vision_group(parallel, moe_backend, *, is_cuda, distribute_images):
    if parallel.pp_group.world_size != 1:
        raise ValueError("V4.1 local vision requires PP size 1")
    moe_a2a_supported = moe_backend.is_none() or (
        is_cuda and getattr(moe_backend, "is_megamoe", lambda: False)()
    )
    if parallel.attn_cp_size > 1:
        if not (
            is_cuda
            and parallel.enable_prefill_cp
            and parallel.cp_strategy == "interleave"
            and parallel.attn_dp_size == 1
            and (moe_backend.is_none() if distribute_images else moe_a2a_supported)
        ):
            raise ValueError(
                "V4.1 local vision with CP requires CUDA interleave prefill CP, "
                "attention DP size 1 and supported MoE A2A backend"
            )
    elif not moe_a2a_supported:
        raise ValueError("V4.1 local vision with MoE A2A requires CUDA MegaMoE")

    if distribute_images:
        # Each attention DP replica can receive a different set of requests.
        # With prefill CP the full TP group sees the images before token sharding.
        return (
            parallel.tp_group if parallel.attn_dp_size == 1 else parallel.attn_tp_group
        )
    return None


def select_cached_image_encoder(encode, group, miss_keys):
    """Only distribute spans when every rank has the same ordered cache misses."""
    keys = tuple(miss_keys)
    if all(peer_keys == keys for peer_keys in group.all_gather_object(keys)):
        return encode
    # Hits can have released their raw inputs. Each rank keeps its own hits
    # and encodes only the local misses without any span collectives.
    return partial(encode, local_only=True)


def encode_images_parallel(
    items: Sequence,
    encode_one: Callable,
    *,
    group,
    downsample_ratio: int,
    hidden_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> list[torch.Tensor]:
    """Return full image spans in input order, with independent cache storage.

    The caller must use a group whose ranks see the same ordered cache misses.
    Keep single-image work local: distributing it cannot shorten the critical
    path and would add an embedding broadcast to every singleton prefill.
    """
    if group is None or group.world_size == 1 or len(items) < 2:
        spans = []
        for item in items:
            item.reconstruct(device.index)
            spans.append(encode_one(item))
        return spans

    assignments = [[] for _ in range(group.world_size)]
    loads = [0] * group.world_size
    owners = [0] * len(items)
    sizes = []
    for item in items:
        h, w = int(item.n_vit_h), int(item.n_vit_w)
        out_h = (h + downsample_ratio - 1) // downsample_ratio
        out_w = (w + downsample_ratio - 1) // downsample_ratio
        sizes.append(num_image_tokens(out_h, out_w))
    # Largest first, deterministic tie breaking; images remain independent.
    for i in sorted(
        range(len(items)),
        key=lambda i: -(int(items[i].n_vit_h) * int(items[i].n_vit_w)),
    ):
        owner = min(range(group.world_size), key=lambda rank: loads[rank])
        assignments[owner].append(i)
        owners[i] = owner
        loads[owner] += int(items[i].n_vit_h) * int(items[i].n_vit_w)

    # Reconstruct inputs on every consumer (including idle ranks). A consumer
    # acknowledges only its own CUDA IPC lease; peers may still need the pixels.
    local_spans: dict[int, torch.Tensor] = {}
    local_exc: BaseException | None = None
    status = torch.zeros(1, dtype=torch.int32, device=device)
    try:
        for item in items:
            item.reconstruct(device.index)
        for i in assignments[group.rank_in_group]:
            span = encode_one(items[i])
            if span.shape != (sizes[i], hidden_size):
                raise ValueError(f"Unexpected V4.1 image span shape: {span.shape}")
            # Ensure standalone contiguous storage of the requested dtype/device.
            if (
                span.device != device
                or span.dtype != dtype
                or not span.is_contiguous()
                or span.untyped_storage().nbytes() != span.numel() * span.element_size()
            ):
                span = span.to(device=device, dtype=dtype).contiguous().clone()
            local_spans[i] = span

        # A receiver can run out of memory independently of the image owner.
        # Prepare every exact-size span before any rank starts broadcasting.
        result = [
            local_spans[i]
            if owner == group.rank_in_group
            else torch.empty((sizes[i], hidden_size), dtype=dtype, device=device)
            for i, owner in enumerate(owners)
        ]
    except BaseException as exc:
        local_exc = exc
        status.fill_(1)

    dist.all_reduce(status, op=dist.ReduceOp.MAX, group=group.device_group)
    if int(status.item()) != 0:
        if local_exc is not None:
            raise local_exc
        raise RuntimeError(
            "Peer rank failed during parallel V4.1 vision encoding; aborting collective"
        )

    for owner, span in zip(owners, result):
        if hasattr(group, "broadcast"):
            group.broadcast(span, src=owner)
        else:
            src_rank = (
                group.ranks[owner] if hasattr(group, "ranks") and group.ranks else owner
            )
            dist.broadcast(span, src=src_rank, group=group.device_group)
    return result
