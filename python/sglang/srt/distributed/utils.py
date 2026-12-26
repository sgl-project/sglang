# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/distributed/utils.py

# Copyright 2023 The vLLM team.
# Adapted from
# https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/tensor_parallel/utils.py
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
import dataclasses
import itertools
import logging
import pickle
import time
from collections import deque
from typing import Any, Deque, Dict, Optional, Sequence, Tuple

import torch
from torch.distributed import TCPStore

try:
    from torch.distributed import all_gather_single as _all_gather_single
    from torch.distributed import reduce_scatter_single as _reduce_scatter_single
except ImportError:  # older torch builds only have the *_tensor names
    from torch.distributed import all_gather_into_tensor as _all_gather_single
    from torch.distributed import reduce_scatter_tensor as _reduce_scatter_single

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_resources

all_gather_single = _all_gather_single
reduce_scatter_single = _reduce_scatter_single

logger = logging.getLogger(__name__)


def set_global_tcp_store(store: TCPStore) -> None:
    """Install the shared TCPStore created during distributed initialization;
    the handle lives on ``ctx.resources``."""

    get_resources().tcp_store = store
    logger.info("Global TCPStore has been set")


def get_global_tcp_store() -> Optional[TCPStore]:
    """Get the existing global TCPStore.

    This function provides access to the shared TCPStore instance that was
    created during distributed initialization. All components (like NIXL buffers)
    should use this same store for coordination.

    Returns:
        The global TCPStore instance, or None if not initialized yet.
    """

    store = get_resources().tcp_store
    if store is None:
        logger.warning(
            "Global TCPStore not found. Make sure init_distributed_environment "
            "was called with a tcp:// init method."
        )
    return store


def get_group_rank_size(group) -> Tuple[int, int]:
    """Read rank and size from a retained owner; None denotes an unsharded layout."""
    return (0, 1) if group is None else (group.rank_in_group, group.world_size)


def ensure_divisibility(numerator, denominator):
    """Ensure that numerator is divisible by the denominator."""
    assert numerator % denominator == 0, "{} is not divisible by {}".format(
        numerator, denominator
    )


def divide(numerator, denominator):
    """Ensure that numerator is divisible by the denominator and return
    the division value."""
    ensure_divisibility(numerator, denominator)
    return numerator // denominator


def split_tensor_along_last_dim(
    tensor: torch.Tensor,
    num_partitions: int,
    contiguous_split_chunks: bool = False,
) -> Sequence[torch.Tensor]:
    """Split a tensor along its last dimension.

    Arguments:
        tensor: input tensor.
        num_partitions: number of partitions to split the tensor
        contiguous_split_chunks: If True, make each chunk contiguous
                                 in memory.

    Returns:
        A list of Tensors
    """
    # Get the size and dimension.
    last_dim = tensor.dim() - 1
    last_dim_size = divide(tensor.size()[last_dim], num_partitions)
    # Split.
    tensor_list = torch.split(tensor, last_dim_size, dim=last_dim)
    # NOTE: torch.split does not create contiguous tensors by default.
    if contiguous_split_chunks:
        return tuple(chunk.contiguous() for chunk in tensor_list)

    return tensor_list


def _kv_sharing_spans(kv_source_layers: Sequence[int]) -> list[Tuple[int, int]]:
    """[start, end) layer ranges one stage must own: a KV provider with its consumers."""
    spans: list[Tuple[int, int]] = []
    for layer, source in enumerate(kv_source_layers):
        # The Mistral config validator makes every source precede its consumers.
        start = source
        while spans and start < spans[-1][1]:
            start = min(start, spans.pop()[0])
        spans.append((start, layer + 1))
    return spans


def _balanced_stage_sizes(span_sizes: Sequence[int], pp_size: int) -> list[int]:
    """Group consecutive spans into pp_size stages, minimizing the largest stage."""
    if pp_size > len(span_sizes):
        raise ValueError(
            f"Cannot split {len(span_sizes)} KV-sharing layer groups into "
            f"{pp_size} pipeline stages."
        )
    prefix = list(itertools.accumulate(span_sizes, initial=0))
    # best[k, j]: ((largest stage, sum of squared stages), split) for j spans on k stages.
    best = {(1, j): ((prefix[j], prefix[j] ** 2), 0) for j in range(1, len(prefix))}
    for k in range(2, pp_size + 1):
        for j in range(k, len(prefix)):
            best[k, j] = min(
                (
                    (
                        max(best[k - 1, i][0][0], prefix[j] - prefix[i]),
                        best[k - 1, i][0][1] + (prefix[j] - prefix[i]) ** 2,
                    ),
                    i,
                )
                for i in range(k - 1, j)
            )
    sizes, j = [], len(prefix) - 1
    for k in range(pp_size, 0, -1):
        i = best[k, j][1]
        sizes.append(prefix[j] - prefix[i])
        j = i
    return sizes[::-1]


def get_pp_layer_partition(pp_size: int) -> Optional[Tuple[int, ...]]:
    """The layer count of each pipeline stage set by SGLANG_PP_LAYER_PARTITION,
    or None for the even split."""
    # partition_list_str can be set to None in sglang
    partition_list_str = envs.SGLANG_PP_LAYER_PARTITION.get()
    if pp_size == 1:
        # A singleton draft PP group owns every layer and must ignore the target's
        # process-global pipeline partition list.
        partition_list_str = None
    if partition_list_str is None:
        return None
    try:
        partitions = tuple(int(layer) for layer in partition_list_str.split(","))
    except ValueError as err:
        raise ValueError(
            "Invalid partition string: {}".format(partition_list_str)
        ) from err
    if len(partitions) != pp_size:
        raise ValueError(f"{len(partitions)=} does not match {pp_size=}.")
    return partitions


def get_last_pp_stage_layers(
    num_hidden_layers: int,
    pp_size: int,
    kv_source_layers: Optional[Sequence[int]],
) -> range:
    """The layers the last PP stage holds, given the model's KV-sharing sources."""
    return range(
        *get_pp_indices(num_hidden_layers, pp_size - 1, pp_size, kv_source_layers)
    )


def get_pp_indices(
    num_hidden_layers: int,
    pp_rank: int,
    pp_size: int,
    kv_source_layers: Optional[Sequence[int]] = None,
) -> Tuple[int, int]:
    """Try to evenly distribute layers across partitions.
    If the number of layers is not divisible by the number of partitions,
    the last N partitions will have one extra layer, where N = remainder.
    With cross-layer KV sharing, a KV provider and its consumers share one stage.
    """
    spans = (
        _kv_sharing_spans(kv_source_layers)
        if pp_size > 1 and kv_source_layers is not None
        else []
    )
    shares_kv = 0 < len(spans) < num_hidden_layers
    partitions = get_pp_layer_partition(pp_size)
    if partitions is not None:
        if sum(partitions) != num_hidden_layers:
            raise ValueError(f"{sum(partitions)=} does not match {num_hidden_layers=}.")
        bounds = set(itertools.accumulate(partitions))
        for start, end in spans:
            if any(start < bound < end for bound in bounds):
                raise ValueError(
                    f"SGLANG_PP_LAYER_PARTITION={partitions} splits the "
                    f"KV-sharing layers {start}-{end - 1} across pipeline stages."
                )
    elif shares_kv:
        partitions = _balanced_stage_sizes(
            [end - start for start, end in spans], pp_size
        )
    else:
        base_layers = num_hidden_layers // pp_size
        remainder = num_hidden_layers % pp_size
        # Distribute the extra layers to the last 'remainder' partitions
        if pp_rank >= pp_size - remainder:
            partitions_without_extra_layer = pp_size - remainder
            # This partition gets one extra layer
            start_layer = pp_rank * (base_layers + 1) - partitions_without_extra_layer
            end_layer = start_layer + (base_layers + 1)
        else:
            # This partition gets only base layers
            start_layer = pp_rank * base_layers
            end_layer = start_layer + base_layers
        return (start_layer, end_layer)

    start_layer = sum(partitions[:pp_rank])
    end_layer = start_layer + partitions[pp_rank]
    return (start_layer, end_layer)


def get_even_pp_partition(num_hidden_layers: int, pp_size: int) -> Tuple[int, ...]:
    """The layer count of each stage under ``get_pp_indices``' even split:
    the last ``num_hidden_layers % pp_size`` stages get one extra layer."""
    base_layers, remainder = divmod(num_hidden_layers, pp_size)
    return tuple(
        base_layers + (1 if pp_rank >= pp_size - remainder else 0)
        for pp_rank in range(pp_size)
    )


def get_cost_balanced_pp_partition(
    costs: Sequence[int],
    pp_size: int,
    *,
    unsplittable: Sequence[Tuple[int, int]] = (),
    min_stage_layers: int = 1,
) -> Tuple[int, ...]:
    """The layer count of each of ``pp_size`` contiguous stages over layers
    with the given per-layer ``costs``, minimizing the largest stage cost.

    No stage boundary falls strictly inside a range ``[start, end)`` of
    ``unsplittable``, and every stage holds at least ``min_stage_layers``
    layers. Among the splits with the smallest largest stage cost it picks the
    one with the smallest sum of squared stage costs, then the one whose stage
    sizes are lexicographically smallest, so uniform costs give
    ``get_even_pp_partition``. Raises ValueError when no split satisfies the
    constraints.
    """
    num_layers = len(costs)
    if pp_size < 1:
        raise ValueError(f"need pp_size >= 1, got {pp_size}")
    if min_stage_layers < 1:
        raise ValueError(f"need min_stage_layers >= 1, got {min_stage_layers}")
    if any(cost <= 0 for cost in costs):
        raise ValueError(f"layer costs must be positive, got {list(costs)}")
    for start, end in unsplittable:
        if not 0 <= start < end <= num_layers:
            raise ValueError(
                f"unsplittable range [{start}, {end}) is not inside the "
                f"{num_layers} layers"
            )
    can_cut = [True] * (num_layers + 1)
    for start, end in unsplittable:
        for boundary in range(start + 1, end):
            can_cut[boundary] = False

    prefix = [0]
    for cost in costs:
        prefix.append(prefix[-1] + cost)

    def ends(first: int, stages: int):
        # The end layer of a stage starting at ``first`` when ``stages``
        # stages, this one included, cover layers [first, num_layers).
        if stages == 1:
            if num_layers - first >= min_stage_layers:
                yield num_layers
            return
        last = num_layers - (stages - 1) * min_stage_layers
        for end in range(first + min_stage_layers, last + 1):
            if can_cut[end]:
                yield end

    # Pass 1: the smallest largest stage cost over layers [first, num_layers)
    # split into ``stages`` stages.
    inf = float("inf")
    max_cost = [[inf] * (num_layers + 1) for _ in range(pp_size + 1)]
    max_cost[0][num_layers] = 0
    for stages in range(1, pp_size + 1):
        for first in range(num_layers):
            for end in ends(first, stages):
                candidate = max(prefix[end] - prefix[first], max_cost[stages - 1][end])
                max_cost[stages][first] = min(max_cost[stages][first], candidate)
    cap = max_cost[pp_size][0]
    if cap == inf:
        raise ValueError(
            f"cannot split {num_layers} layers into {pp_size} pipeline stages of "
            f"at least {min_stage_layers} layer(s) without cutting the "
            f"unsplittable layer ranges {[list(r) for r in unsplittable]}"
        )

    # Pass 2: under that cap, the smallest (sum of squared stage costs, stage
    # sizes) over layers [first, num_layers) split into ``stages`` stages.
    best: list = [[None] * (num_layers + 1) for _ in range(pp_size + 1)]
    best[0][num_layers] = (0, ())
    for stages in range(1, pp_size + 1):
        for first in range(num_layers):
            for end in ends(first, stages):
                stage_cost = prefix[end] - prefix[first]
                rest = best[stages - 1][end]
                if stage_cost > cap or rest is None:
                    continue
                candidate = (rest[0] + stage_cost**2, (end - first,) + rest[1])
                if best[stages][first] is None or candidate < best[stages][first]:
                    best[stages][first] = candidate
    return best[pp_size][0][1]


@dataclasses.dataclass
class StatelessProcessGroup:
    """A dataclass to hold a metadata store, and the rank, world_size of the
    group. Only use it to communicate metadata between processes.
    For data-plane communication, create NCCL-related objects.
    """

    rank: int
    world_size: int
    store: torch._C._distributed_c10d.Store
    data_expiration_seconds: int = 3600  # 1 hour

    # dst rank -> counter
    send_dst_counter: Dict[int, int] = dataclasses.field(default_factory=dict)
    # src rank -> counter
    recv_src_counter: Dict[int, int] = dataclasses.field(default_factory=dict)
    broadcast_send_counter: int = 0
    broadcast_recv_src_counter: Dict[int, int] = dataclasses.field(default_factory=dict)

    # A deque to store the data entries, with key and timestamp.
    entries: Deque[Tuple[str, float]] = dataclasses.field(default_factory=deque)

    def __post_init__(self):
        assert self.rank < self.world_size
        self.send_dst_counter = {i: 0 for i in range(self.world_size)}
        self.recv_src_counter = {i: 0 for i in range(self.world_size)}
        self.broadcast_recv_src_counter = {i: 0 for i in range(self.world_size)}

    def send_obj(self, obj: Any, dst: int):
        """Send an object to a destination rank."""
        self.expire_data()
        key = f"send_to/{dst}/{self.send_dst_counter[dst]}"
        self.store.set(key, pickle.dumps(obj))
        self.send_dst_counter[dst] += 1
        self.entries.append((key, time.perf_counter()))

    def expire_data(self):
        """Expire data that is older than `data_expiration_seconds` seconds."""
        while self.entries:
            # check the oldest entry
            key, timestamp = self.entries[0]
            if time.perf_counter() - timestamp > self.data_expiration_seconds:
                self.store.delete_key(key)
                self.entries.popleft()
            else:
                break

    def recv_obj(self, src: int) -> Any:
        """Receive an object from a source rank."""
        obj = pickle.loads(
            self.store.get(f"send_to/{self.rank}/{self.recv_src_counter[src]}")
        )
        self.recv_src_counter[src] += 1
        return obj

    def broadcast_obj(self, obj: Optional[Any], src: int) -> Any:
        """Broadcast an object from a source rank to all other ranks.
        It does not clean up after all ranks have received the object.
        Use it for limited times, e.g., for initialization.
        """
        if self.rank == src:
            self.expire_data()
            key = f"broadcast_from/{src}/{self.broadcast_send_counter}"
            self.store.set(key, pickle.dumps(obj))
            self.broadcast_send_counter += 1
            self.entries.append((key, time.perf_counter()))
            return obj
        else:
            key = f"broadcast_from/{src}/{self.broadcast_recv_src_counter[src]}"
            recv_obj = pickle.loads(self.store.get(key))
            self.broadcast_recv_src_counter[src] += 1
            return recv_obj

    def all_gather_obj(self, obj: Any) -> list[Any]:
        """All gather an object from all ranks."""
        gathered_objs = []
        for i in range(self.world_size):
            if i == self.rank:
                gathered_objs.append(obj)
                self.broadcast_obj(obj, src=self.rank)
            else:
                recv_obj = self.broadcast_obj(None, src=i)
                gathered_objs.append(recv_obj)
        return gathered_objs

    def barrier(self):
        """A barrier to synchronize all ranks."""
        for i in range(self.world_size):
            if i == self.rank:
                self.broadcast_obj(None, src=self.rank)
            else:
                self.broadcast_obj(None, src=i)

    @staticmethod
    def create(
        host: str,
        port: int,
        rank: int,
        world_size: int,
        data_expiration_seconds: int = 3600,
    ) -> "StatelessProcessGroup":
        """A replacement for `torch.distributed.init_process_group` that does not
        pollute the global state.

        If we have process A and process B called `torch.distributed.init_process_group`
        to form a group, and then we want to form another group with process A, B, C,
        D, it is not possible in PyTorch, because process A and process B have already
        formed a group, and process C and process D cannot join that group. This
        function is a workaround for this issue.

        `torch.distributed.init_process_group` is a global call, while this function
        is a stateless call. It will return a `StatelessProcessGroup` object that can be
        used for exchanging metadata. With this function, process A and process B
        can call `StatelessProcessGroup.create` to form a group, and then process A, B,
        C, and D can call `StatelessProcessGroup.create` to form another group.
        """  # noqa
        store = TCPStore(
            host_name=host,
            port=port,
            world_size=world_size,
            is_master=(rank == 0),
        )

        return StatelessProcessGroup(
            rank=rank,
            world_size=world_size,
            store=store,
            data_expiration_seconds=data_expiration_seconds,
        )
