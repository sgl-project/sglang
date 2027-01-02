from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import List, Optional, Tuple
from unittest.mock import MagicMock

import torch

from sglang.kernels.ops.kv_canary import consts
from sglang.kernels.ops.kv_canary.verify import CANARY_SLOT_BYTES, RealKvSource
from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
from sglang.srt.mem_cache.kv.memory.views import LabelViewSpec, MHAKVView
from sglang.srt.mem_cache.kv.router import KVLayerRouter, PlainPoolRouter
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, MLATokenToKVPool
from sglang.srt.mem_cache.unified_cache.components import (
    BASE_COMPONENT_TYPE,
    ComponentType,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
    UnifiedTreeCore,
    UnifiedTreeNode,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import get_device
from sglang.test.tree_slots import index_slots, tree_slots_of

# Resolve the active accelerator (cuda/xpu/...) instead of hardcoding cuda: a torch
# build without CUDA cannot allocate cuda tensors or call torch.cuda.*. Tests that
# need the runtime API (synchronize, streams, ...) go through DEFAULT_DEVICE_MODULE
# rather than torch.cuda.
DEFAULT_DEVICE: torch.device = torch.device(get_device())
DEFAULT_DEVICE_MODULE = torch.get_device_module(DEFAULT_DEVICE)


@dataclass
class FakeMHAPool(MHAKVView):
    kv_label_view = LabelViewSpec("separate_kv")

    layer_num: int
    k_buffer: List[torch.Tensor]
    v_buffer: List[torch.Tensor]
    # A pool holds size + page_size slots, the first page padding.
    size: int
    page_size: int = 1
    kv_cache_layout: str = "nhd"
    start_layer: int = 0

    @property
    def layer_router(self) -> KVLayerRouter:
        return PlainPoolRouter(self, IdSpaceKind.FULL)

    def get_contiguous_buf_infos(self):
        ptrs = [b.data_ptr() for b in self.k_buffer] + [
            b.data_ptr() for b in self.v_buffer
        ]
        lens = [b.nbytes for b in self.k_buffer] + [b.nbytes for b in self.v_buffer]
        item_lens = [b[0].nbytes * self.page_size for b in self.k_buffer] + [
            b[0].nbytes * self.page_size for b in self.v_buffer
        ]
        return ptrs, lens, item_lens


@dataclass
class FakeSwaSubPool(MHAKVView):
    kv_label_view = LabelViewSpec("separate_kv")

    k_buffer: List[torch.Tensor]
    v_buffer: List[torch.Tensor]
    size: int
    page_size: int = 1
    kv_cache_layout: str = "nhd"


@dataclass
class FakeSWAPool:
    kv_label_routing = "full_and_window"

    full_kv_pool: object
    swa_kv_pool: object
    full_to_swa_index_mapping: torch.Tensor
    page_size: int = 1

    @property
    def layer_router(self) -> KVLayerRouter:
        # Layer 0 attends globally, layer 1 through the window.
        return KVLayerRouter.from_layer_maps(
            self,
            [
                (IdSpaceKind.FULL, self.full_kv_pool, {0: 0}),
                (IdSpaceKind.SLIDING_WINDOW, self.swa_kv_pool, {1: 0}),
            ],
        )

    def get_contiguous_buf_infos(self):
        return _kv_buf_infos(
            k_buffer=self.full_kv_pool.k_buffer,
            v_buffer=self.full_kv_pool.v_buffer,
            page_size=self.page_size,
        )

    def get_state_buf_infos(self):
        return _kv_buf_infos(
            k_buffer=self.swa_kv_pool.k_buffer,
            v_buffer=self.swa_kv_pool.v_buffer,
            page_size=self.page_size,
        )


def _kv_buf_infos(
    *,
    k_buffer: List[torch.Tensor],
    v_buffer: List[torch.Tensor],
    page_size: int,
) -> tuple:
    ptrs = [b.data_ptr() for b in k_buffer] + [b.data_ptr() for b in v_buffer]
    lens = [b.nbytes for b in k_buffer] + [b.nbytes for b in v_buffer]
    item_lens = [b[0].nbytes * page_size for b in k_buffer] + [
        b[0].nbytes * page_size for b in v_buffer
    ]
    return ptrs, lens, item_lens


def make_real_mla_pool(device) -> MLATokenToKVPool:
    return MLATokenToKVPool(
        size=32,
        page_size=1,
        dtype=torch.bfloat16,
        kv_lora_rank=64,
        qk_rope_head_dim=32,
        layer_num=2,
        device=device,
        enable_memory_saver=False,
    )


def make_real_mha_pool(
    device,
    pool_class: type = MHATokenToKVPool,
    dtype=torch.bfloat16,
    page_size: int = 1,
    layout: Optional[str] = None,
):
    return pool_class(
        size=32,
        page_size=page_size,
        head_num=2,
        head_dim=64,
        dtype=dtype,
        layer_num=2,
        device=device,
        enable_memory_saver=False,
        kv_cache_layout=layout,
    )


def make_mha_pool(
    device: torch.device = DEFAULT_DEVICE,
    *,
    num_slots: int = 16,
    dim: int = 8,
    layer_num: int = 2,
) -> FakeMHAPool:
    k_layers = [
        torch.zeros(num_slots, dim, dtype=torch.float16, device=device)
        for _ in range(layer_num)
    ]
    v_layers = [
        torch.zeros(num_slots, dim, dtype=torch.float16, device=device)
        for _ in range(layer_num)
    ]
    return FakeMHAPool(
        layer_num=layer_num, k_buffer=k_layers, v_buffer=v_layers, size=num_slots - 1
    )


def make_swa_pool(
    device: torch.device = DEFAULT_DEVICE,
    *,
    full_slots: int = 16,
    swa_slots: int = 8,
    dim: int = 8,
    layer_num: int = 1,
) -> FakeSWAPool:
    full = FakeSwaSubPool(
        k_buffer=[
            torch.zeros(full_slots, dim, dtype=torch.float16, device=device)
            for _ in range(layer_num)
        ],
        v_buffer=[
            torch.zeros(full_slots, dim, dtype=torch.float16, device=device)
            for _ in range(layer_num)
        ],
        size=full_slots - 1,
    )
    swa = FakeSwaSubPool(
        k_buffer=[
            torch.zeros(swa_slots, dim, dtype=torch.float16, device=device)
            for _ in range(layer_num)
        ],
        v_buffer=[
            torch.zeros(swa_slots, dim, dtype=torch.float16, device=device)
            for _ in range(layer_num)
        ],
        size=swa_slots - 1,
    )
    lut = torch.full((full_slots + 1,), -1, dtype=torch.int64, device=device)
    lut[:swa_slots] = torch.arange(swa_slots, dtype=torch.int64, device=device)
    return FakeSWAPool(
        full_kv_pool=full, swa_kv_pool=swa, full_to_swa_index_mapping=lut
    )


def make_base_config() -> CanaryConfig:
    return CanaryConfig(
        mode=CanaryMode.RAISE,
        ring_capacity=1024,
        sweep_interval=0,
        real_kv_hash_mode=consts.RealKvHashMode.NONE,
        enable_write_input_assert=False,
        enable_verify_token_assert=True,
        stats_print_every_n_steps=100,
    )


def make_req_to_token_pool(
    device: torch.device = DEFAULT_DEVICE,
    *,
    max_reqs: int = 8,
    max_seq_len: int = 32,
) -> SimpleNamespace:
    req_to_token = torch.zeros(max_reqs, max_seq_len, dtype=torch.int32, device=device)
    return SimpleNamespace(
        req_to_token=req_to_token, size=max_reqs, row_width=max_seq_len
    )


def make_forward_batch(
    device: torch.device = DEFAULT_DEVICE,
    *,
    bs: int = 2,
    seq_lens_list: tuple[int, ...] = (3, 4),
    req_pool_indices: Optional[torch.Tensor] = None,
    seq_lens: Optional[torch.Tensor] = None,
    seq_lens_sum: Optional[int] = None,
    extend_prefix_lens: Optional[torch.Tensor] = None,
    extend_prefix_lens_cpu: Optional[list] = None,
    extend_seq_lens: Optional[torch.Tensor] = None,
    extend_seq_lens_cpu: Optional[list] = None,
    is_extend: bool = False,
    is_target_verify: bool = False,
    is_draft_extend_v2: bool = False,
    spec_info: Optional[object] = None,
    input_ids: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
    out_cache_loc: Optional[torch.Tensor] = None,
    global_num_token_non_padded_cpu: Optional[int] = None,
) -> SimpleNamespace:
    seq_lens_default = list(seq_lens_list[:bs])
    if req_pool_indices is None:
        req_pool_indices = torch.tensor([1, 2][:bs], dtype=torch.int64, device=device)
    if seq_lens is None:
        seq_lens = torch.tensor(seq_lens_default, dtype=torch.int32, device=device)
    if seq_lens_sum is None:
        seq_lens_sum = int(sum(seq_lens_default))
    if input_ids is None:
        input_ids = torch.zeros(bs, dtype=torch.int32, device=device)
    if positions is None:
        # Default to decode-canonical: positions = seq_lens - 1 (one-token-per-req decode write
        # at the post-bump tail). Plan input derives decode prefix_lens from positions
        # directly, so the default must keep parity.
        positions = (seq_lens.to(torch.int64) - 1).clamp(min=0).to(torch.int32)
    if out_cache_loc is None:
        out_cache_loc = torch.zeros(bs, dtype=torch.int32, device=device)

    if is_extend:
        forward_mode = ForwardMode.EXTEND
    elif is_target_verify:
        forward_mode = ForwardMode.TARGET_VERIFY
    elif is_draft_extend_v2:
        forward_mode = ForwardMode.DRAFT_EXTEND_V2
    else:
        forward_mode = ForwardMode.DECODE
    batch = SimpleNamespace(
        forward_mode=forward_mode,
        batch_size=bs,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        seq_lens_sum=seq_lens_sum,
        extend_prefix_lens=extend_prefix_lens,
        extend_prefix_lens_cpu=extend_prefix_lens_cpu,
        extend_seq_lens=extend_seq_lens,
        extend_seq_lens_cpu=extend_seq_lens_cpu,
        spec_info=spec_info,
        input_ids=input_ids,
        positions=positions,
        out_cache_loc=out_cache_loc,
        global_num_token_non_padded_cpu=global_num_token_non_padded_cpu,
        req_all_ids_flat=None,
        req_all_ids_lens=None,
    )

    bind_iteration(batch, torch.empty(0, device=device))
    return batch


def bind_iteration(batch, req_to_token):
    """Give manually constructed batches the same plan as a runner's own slots."""
    runner = SimpleNamespace(
        space=lambda kind: IdSpace(key=kind), req_to_token=req_to_token
    )
    plan = IterationIds(
        source=runner,
        req_pool_indices=batch.req_pool_indices,
        seq_lens=batch.seq_lens,
        seq_lens_cpu=None,
        write_virtual=None,
        write_slots=batch.out_cache_loc,
    )
    plan.bind(batch, runner)


def make_band(
    *,
    device: torch.device = DEFAULT_DEVICE,
    kind: PoolKind = PoolKind.FULL,
    has_real_kv: bool = False,
    real_kv_source: Optional[RealKvSource] = None,
    id_table: Optional[torch.Tensor] = None,
    num_slots: int = 4,
    kv_token_id_vs_position_offset: int = 0,
) -> CanaryBand:
    if has_real_kv:
        source = real_kv_source or RealKvSource(
            tensor=torch.zeros(num_slots, 16, dtype=torch.uint8, device=device),
            page_size=1,
            token_stride_bytes=16,
            read_bytes_per_segment=16,
        )
        real_kv_sources = (source,)
    else:
        real_kv_sources = ()

    return CanaryBand(
        kind=kind,
        labels=torch.zeros(
            num_slots, CANARY_SLOT_BYTES, dtype=torch.uint8, device=device
        ),
        real_kv_sources=real_kv_sources,
        swa_index_lut=id_table,
        kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
    )


def make_unified_radix_cache(
    tree_components: Tuple[ComponentType, ...] = (ComponentType.FULL,),
) -> UnifiedRadixCache:
    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.tree_components = tree_components
    cache.components = {ct: None for ct in tree_components}
    cache.is_swa_enabled = ComponentType.SWA in tree_components
    index_slots(cache, tree_components)
    cache.tree_core = UnifiedTreeCore(
        CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
            page_size=1,
            tree_slots=tree_slots_of(tree_components),
        ),
        {ct: MagicMock() for ct in tree_components},
    )
    return cache


def add_unified_child(
    cache: UnifiedRadixCache,
    slots: List[int],
    *,
    parent: Optional[UnifiedTreeNode] = None,
    lock_ref: int = 0,
    swa_value: Optional[List[int]] = None,
    device: torch.device = DEFAULT_DEVICE,
) -> UnifiedTreeNode:
    parent = cache.root_node if parent is None else parent
    child = UnifiedTreeNode(cache.tree_components)
    child.parent = parent
    base = child.component_data[BASE_COMPONENT_TYPE]
    base.value = torch.tensor(slots, dtype=torch.int32, device=device)
    base.lock_ref = lock_ref
    if swa_value is not None:
        child.component_data[ComponentType.SWA].value = torch.tensor(
            swa_value, dtype=torch.int32, device=device
        )
    parent.children[child.id] = child
    return child


def make_unified_radix_chain(
    chain: List[List[int]], device: torch.device = DEFAULT_DEVICE
) -> UnifiedRadixCache:
    cache = make_unified_radix_cache()
    parent = None
    for slots in chain:
        parent = add_unified_child(cache, slots, parent=parent, device=device)
    return cache
