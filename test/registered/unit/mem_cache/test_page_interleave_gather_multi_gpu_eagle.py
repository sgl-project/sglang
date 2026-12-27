# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""EAGLE draft pools sharing a sharded target allocator, for MLA and MHA.

Exact KV bytes, separate target/draft storage and scratch plans, fragmented
pages, partial tail pages, both MLA write APIs, and local/nonzero draft layer
IDs across batches. Multi-GPU tests skip when too few CUDA devices are visible.
"""

import unittest
import unittest.mock
from types import SimpleNamespace

import torch
import torch.multiprocessing as mp

from sglang.srt.mem_cache.allocator.page_interleave import PageInterleavePoolAllocator
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.page_interleave import PageShardSpec, get_kv_shard_group
from sglang.srt.mem_cache.page_interleave_pool import (
    PageInterleaveMHATokenToKVPool,
    PageInterleaveMLATokenToKVPool,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=180, stage="extra-a", runner_config="2-gpu-large")
register_cuda_ci(est_time=274, stage="extra-b", runner_config="4-gpu-b200")
from sglang.test.page_interleave_utils import (
    _GATHER_DTYPE,
    _GATHER_PAGE_SIZE,
    _GATHER_WORLD,
    _check_gather_path,
    _dist_init,
)

_GATHER_LAYER_NUM = 4
_GATHER_SIZE = _GATHER_PAGE_SIZE * 64  # physical token slots per rank
_GATHER_KV_LORA_RANK = 128
_GATHER_QK_ROPE = 32
_GATHER_HEAD_NUM = 2
_GATHER_HEAD_DIM = 32
_MTP_SIZE = 32 * _GATHER_PAGE_SIZE  # Physical token capacity per rank.
_MTP_UNWRITTEN = -256


def _mtp_make_pool(rank, group, kind, start_layer, layer_num):
    kwargs = dict(
        size=_MTP_SIZE,
        page_size=_GATHER_PAGE_SIZE,
        dtype=_GATHER_DTYPE,
        layer_num=layer_num,
        device=f"cuda:{rank}",
        enable_memory_saver=False,
        start_layer=start_layer,
        end_layer=start_layer + layer_num - 1,
        shard_spec=PageShardSpec(
            shard_rank=group.rank_in_group,
            shard_size=_GATHER_WORLD,
            page_size=_GATHER_PAGE_SIZE,
            max_prefix_tokens=16 * _GATHER_WORLD * _GATHER_PAGE_SIZE,
            chunk_tokens=4 * _GATHER_PAGE_SIZE,
        ),
        shard_group=group,
    )
    if kind == "mla":
        pool = PageInterleaveMLATokenToKVPool(
            **kwargs,
            kv_lora_rank=_GATHER_KV_LORA_RANK,
            qk_rope_head_dim=_GATHER_QK_ROPE,
        )
    else:
        pool = PageInterleaveMHATokenToKVPool(
            **kwargs,
            head_num=_GATHER_HEAD_NUM,
            head_dim=_GATHER_HEAD_DIM,
            enable_alt_stream=False,
        )
    _check_gather_path(pool)
    for local_layer in range(layer_num):
        for buffer in _mtp_buffers(pool, kind, local_layer):
            buffer.fill_(_MTP_UNWRITTEN)
    return pool


def _mtp_buffers(pool, kind, local_layer):
    if kind == "mla":
        return (pool.kv_buffer[local_layer],)
    return (pool.k_buffer[local_layer], pool.v_buffer[local_layer])


def _mtp_make_draft_pool(target, allocator, kind, start_layer):
    # Skip model loading while using the production pool dispatch and sharing
    # the target allocator. A replicated draft pool must fail this test.
    kvc = KVCacheConfigurator.__new__(KVCacheConfigurator)
    kvc.device = target.device
    kvc.is_draft_worker = True
    kvc.token_to_kv_pool = None
    kvc.page_size = _GATHER_PAGE_SIZE
    kvc.use_mla_backend = kind == "mla"
    kvc.kv_cache_dtype = _GATHER_DTYPE
    kvc.kv_cache_dtype_str = "bfloat16"
    kvc.post_capture_kv_active = False
    kvc.is_hybrid_swa = False
    kvc.sliding_window_size = None
    kvc.mambaish_config = None
    kvc.token_to_kv_pool_allocator = allocator
    kvc.spec_algorithm = SpeculativeAlgorithm.EAGLE
    kvc.model_config = SimpleNamespace(
        num_nextn_predict_layers=1,
        hf_config=SimpleNamespace(architectures=["DeepseekV3ForCausalLM"]),
        kv_lora_rank=_GATHER_KV_LORA_RANK,
        qk_rope_head_dim=_GATHER_QK_ROPE,
        head_dim=_GATHER_HEAD_DIM,
        v_head_dim=_GATHER_HEAD_DIM,
        get_num_kv_heads=lambda *_args: _GATHER_HEAD_NUM,
    )
    kvc.layer_info = SimpleNamespace(
        start_layer=start_layer, end_layer=start_layer + 1, num_effective_layers=1
    )
    with get_context().override_server_args(
        page_size=_GATHER_PAGE_SIZE,
        tp_size=_GATHER_WORLD,
        attn_cp_size=_GATHER_WORLD if kind == "mha" else 1,
        speculative_algorithm="EAGLE",
        enable_multi_layer_eagle=False,
    ):
        pool = kvc._build_token_to_kv_pool(
            sizes=SimpleNamespace(max_total_num_tokens=target.size),
            is_dsa_model=False,
            is_compressed_kv_model=False,
            req_to_token_pool=None,
        )
    assert pool.shard_spec is target.shard_spec
    assert pool.shard_group is target.shard_group
    _check_gather_path(pool)
    for buffer in _mtp_buffers(pool, kind, 0):
        buffer.fill_(_MTP_UNWRITTEN)
    return pool


def _mtp_values(locs, width, tag, local_layer, is_v=False):
    """Each location, feature, layer, and pool has distinguishable BF16 bytes.

    Small integers survive BF16 exactly; high-valued logical slot IDs plus tiny
    feature offsets would round away the differences this test must detect.
    The first two columns encode the full logical slot, avoiding hash aliases.
    """
    features = torch.arange(width, device=locs.device)
    values = (
        locs[:, None] * 37
        + features[None, :] * 17
        + tag * 73
        + local_layer * 11
        + int(is_v) * 97
    ) % 251 - 125
    values[:, 0] = locs % 128
    values[:, 1] = locs // 128
    values[:, 2] = tag
    values[:, 3] = local_layer
    values[:, 4] = int(is_v)
    return values.to(_GATHER_DTYPE)


def _mtp_canonical(kind, locs, tag, local_layer):
    if kind == "mla":
        return (
            _mtp_values(
                locs, _GATHER_KV_LORA_RANK + _GATHER_QK_ROPE, tag, local_layer
            ).unsqueeze(1),
        )
    return tuple(
        _mtp_values(
            locs, _GATHER_HEAD_NUM * _GATHER_HEAD_DIM, tag, local_layer, is_v
        ).reshape(-1, _GATHER_HEAD_NUM, _GATHER_HEAD_DIM)
        for is_v in (False, True)
    )


def _mtp_assert_bytes(got, expected, label):
    assert got.shape == expected.shape, label
    assert got.dtype == expected.dtype == _GATHER_DTYPE, label
    assert torch.equal(
        got.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    ), f"{label}: KV bytes differ"


def _mtp_logical_chain(device):
    # Owners alternate from rank 1, while local pages run out of order. Some
    # logical slots exceed the physical pool size, catching a replicated draft
    # indexing them raw.
    local_pages = torch.tensor([25, 3, 20, 6, 28, 4, 30, 8, 22], device=device)
    owners = (1 + torch.arange(local_pages.numel(), device=device)) % _GATHER_WORLD
    pages = local_pages * _GATHER_WORLD + owners
    return (
        pages[:, None] * _GATHER_PAGE_SIZE
        + torch.arange(_GATHER_PAGE_SIZE, device=device)
    ).reshape(-1)


def _mtp_write(pool, kind, locs, tag, local_layer, epoch):
    layer = SimpleNamespace(layer_id=pool.start_layer + local_layer)
    values = _mtp_canonical(kind, locs, tag, local_layer)
    if kind == "mha":
        pool.set_kv_buffer(layer, locs, *values)
    elif epoch % 2:
        # Both MLA write entry points must owner-filter and stage MTP rows.
        pool.set_mla_kv_buffer(
            layer,
            locs,
            values[0][..., :_GATHER_KV_LORA_RANK],
            values[0][..., _GATHER_KV_LORA_RANK:],
        )
    else:
        pool.set_kv_buffer(
            layer, locs, values[0], values[0][..., :_GATHER_KV_LORA_RANK]
        )


def _mtp_check_persisted(pool, kind, locs, tag, rank):
    owned_locs = locs[(locs // _GATHER_PAGE_SIZE) % _GATHER_WORLD == rank]
    local_rows = (
        owned_locs // (_GATHER_WORLD * _GATHER_PAGE_SIZE) * _GATHER_PAGE_SIZE
        + owned_locs % _GATHER_PAGE_SIZE
    )
    for local_layer in range(pool.layer_num):
        canonical = _mtp_canonical(kind, owned_locs, tag, local_layer)
        for buffer, values in zip(_mtp_buffers(pool, kind, local_layer), canonical):
            expected = torch.full_like(buffer, _MTP_UNWRITTEN)
            expected[local_rows] = values
            _mtp_assert_bytes(
                buffer, expected, f"{kind} pool {tag} owned layer {local_layer}"
            )


def _mtp_check_scratch(pool, kind, locs, prefix_len, tag, local_layer):
    layer_id = pool.start_layer + local_layer
    rows = pool.translate_loc_to_scratch(locs)
    expected = _mtp_canonical(kind, locs, tag, local_layer)
    _mtp_assert_bytes(
        pool.get_key_buffer(layer_id)[rows], expected[0], f"{kind} pool {tag} key"
    )
    _mtp_assert_bytes(
        pool.get_value_buffer(layer_id)[rows],
        expected[0][..., :_GATHER_KV_LORA_RANK] if kind == "mla" else expected[1],
        f"{kind} pool {tag} value",
    )
    if kind == "mla" and prefix_len:
        # Arbitrary prefix indices also exercise the chunked MLA consumer.
        subset = locs[3:prefix_len:7].clone()
        k_nope, k_rope = pool.get_mla_kv_buffer(
            SimpleNamespace(layer_id=layer_id), subset, _GATHER_DTYPE
        )
        reference = _mtp_canonical(kind, subset, tag, local_layer)[0]
        _mtp_assert_bytes(
            k_nope, reference[..., :_GATHER_KV_LORA_RANK], f"pool {tag} latent"
        )
        _mtp_assert_bytes(
            k_rope, reference[..., _GATHER_KV_LORA_RANK:], f"pool {tag} rope"
        )


def _run_mtp(rank, port, kind):
    """Check exact KV bytes and independent target/draft state across batches."""
    _dist_init(
        rank, _GATHER_WORLD, port, attn_cp_size=_GATHER_WORLD if kind == "mha" else 1
    )
    group = get_kv_shard_group(use_mla_backend=kind == "mla")
    assert group.world_size == _GATHER_WORLD
    target = _mtp_make_pool(
        rank, group, kind, start_layer=0, layer_num=_GATHER_LAYER_NUM
    )
    allocator = PageInterleavePoolAllocator(
        size=target.size,
        physical_page_size=_GATHER_PAGE_SIZE,
        shard_size=_GATHER_WORLD,
        dtype=_GATHER_DTYPE,
        device=target.device,
        kvcache=target,
        need_sort=False,
        shard_spec=target.shard_spec,
    )
    # DeepSeek's NextN uses local layer 0. Also cover an absolute/offset layer ID
    # so the one-layer gather terminates correctly on either scratch-slot parity.
    drafts = [
        _mtp_make_draft_pool(target, allocator, kind, start_layer=start)
        for start in (0, 61)
    ]
    if kind == "mha":
        # Exercise the fallback writer against the same byte-exact checks.
        drafts[-1]._use_store_cache = False
    pools = [target, *drafts]
    for other in drafts:
        assert other._page_pos.data_ptr() != target._page_pos.data_ptr()
        if target._multicast_gather is None:
            assert other.kv_gather_comm is not target.kv_gather_comm
        else:
            assert other._multicast_gather is not target._multicast_gather
        for slot, target_slot in zip(other._slots, target._slots):
            for name in slot.tensors:
                assert (
                    slot.tensors[name].data_ptr()
                    != target_slot.tensors[name].data_ptr()
                )

    locs = _mtp_logical_chain(target.device)
    req_to_token = locs.to(torch.int32).unsqueeze(0)
    req_indices = torch.tensor([0], dtype=torch.int64, device=locs.device)
    # Each cached prefix is page aligned. The third batch writes only five
    # tokens of its tail page; the fourth recomputes and completes that page.
    batches = [(0, 48), (48, 96), (96, 133), (128, 144)]
    for epoch, (prefix_len, seq_len) in enumerate(batches, start=1):
        active_locs = locs[:seq_len]
        chunk_locs = locs[prefix_len:seq_len]
        target_epoch = target._epoch
        for tag, pool in enumerate(pools, start=1):
            pool.begin_shard_extend(req_to_token, req_indices, [prefix_len], [seq_len])
            assert pool._epoch == epoch
            for local_layer in range(pool.layer_num):
                _mtp_write(pool, kind, chunk_locs, tag, local_layer, epoch)
                _mtp_check_scratch(
                    pool, kind, active_locs, prefix_len, tag, local_layer
                )
            _mtp_check_persisted(pool, kind, active_locs, tag, rank)
            # MTP metadata/writes/reads must leave the target's last resident
            # layer and gather plan usable, despite identical logical locations.
            assert target._epoch == target_epoch + 1
            _mtp_check_scratch(
                target, kind, active_locs, prefix_len, 1, _GATHER_LAYER_NUM - 1
            )
            if pool.layer_num == 1 and prefix_len:
                resident = pool._slots[pool.start_layer % 2]
                assert resident.resident_key == (pool.start_layer, epoch)
                assert pool._slots[(pool.start_layer + 1) % 2].resident_key is None
        if rank == 0:
            print(f"PASS: {kind.upper()} target/MTP prefix={prefix_len}, seq={seq_len}")

    # Deactivating one draft's plan must not deactivate the other pools.
    drafts[0].end_shard_extend()
    assert not drafts[0]._shard_extend_active
    assert target._shard_extend_active and drafts[1]._shard_extend_active
    _mtp_check_scratch(drafts[1], kind, locs, 128, 3, 0)
    _mtp_check_scratch(target, kind, locs, 128, 1, _GATHER_LAYER_NUM - 1)
    torch.cuda.synchronize()
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


@unittest.skipIf(
    torch.cuda.device_count() < 2, "page-interleave gather needs 2 CUDA devices"
)
class TestPageInterleaveGatherMultiGpu(CustomTestCase):
    """EAGLE draft pools sharing a sharded target allocator."""

    def test_mtp_mla_shard_over_attention_tp(self):
        mp.spawn(_run_mtp, args=(29813, "mla"), nprocs=_GATHER_WORLD, join=True)

    def test_mtp_mha_shard_over_attention_cp(self):
        mp.spawn(_run_mtp, args=(29814, "mha"), nprocs=_GATHER_WORLD, join=True)


if __name__ == "__main__":
    unittest.main()
