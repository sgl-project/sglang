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
"""Multi-GPU tests for logical-page KV cache sharding: the real layer-ahead
gather over a real 2-rank process group, through the multicast allgather on
GPUs with CUDA multicast, and through NCCL with it disabled.

``test_page_interleave_shard.py`` pins the plan arithmetic on CPU stubs. These
tests drive real pools, which is the only check that the plan the stubs
validate actually addresses the bytes the collective delivers:

1. MLA pool sharded across the attention-TP group: replicated writes are
   owner-filtered into disjoint pool stripes; a later batch's chunked-prefix
   read (get_mla_kv_buffer) assembles the full prefix from all ranks via the
   layer-ahead allgather and must return the canonical bytes.
2. MHA pool sharded across the attention-CP group: the post-allgather full
   chunk is staged into the scratch chunk region and owner-persisted; a later
   batch reads prefix+chunk through the translated page table (the scratch),
   and the assembled rows must match the canonical bytes.
3. QSA hybrid pools: sharded full-attention KV, replicated compressed keys,
   and cached-prefix reads through the scratch-translated slot table.
4. The multicast gather copies on copy engines (no NCCL kernel), and every
   rank falls back to NCCL together for a cross-node group or a rank without
   a multicast mapping.

``TestSymmetricBufferLifetime`` covers the NCCL symmetric-window allocator
(``allocate_symmetric_buffer``), which the pool no longer uses.

Registered for base-b 2-gpu-large and base-c 4-gpu-b200; multi-GPU tests skip
when too few CUDA devices are visible. Run directly with:
    CUDA_VISIBLE_DEVICES=0,1 python3 \
        test/registered/unit/mem_cache/test_page_interleave_gather_multi_gpu.py
"""

import ctypes
import functools
import gc
import math
import unittest
import unittest.mock
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import torch
import torch.multiprocessing as mp

from sglang.srt.distributed.device_communicators.gated_transfer import CopyChunk
from sglang.srt.distributed.device_communicators.multicast_all_gather import (
    _multicast_address,
    has_multicast_support,
)
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    allocate_symmetric_buffer,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.kv_shard_hooks import get_kv_shard_pool
from sglang.srt.mem_cache.page_interleave import get_kv_shard_group
from sglang.srt.mem_cache.page_interleave_pool import (
    PageInterleaveMHATokenToKVPool,
    PageInterleaveMLATokenToKVPool,
)
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=180, stage="base-b", runner_config="2-gpu-large")
register_cuda_ci(est_time=274, stage="extra-b", runner_config="4-gpu-b200")
from sglang.test.page_interleave_utils import (
    _GATHER_DTYPE,
    _GATHER_GRANULE,
    _GATHER_PAGE_SIZE,
    _GATHER_WORLD,
    _check_gather_path,
    _dist_init,
    _fake_req_to_token,
    _gather_make_spec,
    _mla_value,
)

_GATHER_LAYER_NUM = 4
_GATHER_SIZE = _GATHER_PAGE_SIZE * 64  # physical token slots per rank
_GATHER_KV_LORA_RANK = 128
_GATHER_QK_ROPE = 32
_GATHER_HEAD_NUM = 2
_GATHER_HEAD_DIM = 32
_MTP_SIZE = 32 * _GATHER_PAGE_SIZE  # Physical token capacity per rank.
_MTP_UNWRITTEN = -256


def _check(rank, name, got, expect, atol=0.0):
    ok = torch.allclose(got.float(), expect.float(), atol=atol, rtol=0)
    max_err = (got.float() - expect.float()).abs().max().item()
    print(f"[rank {rank}] {name}: max_err={max_err:.6f} {'OK' if ok else 'FAIL'}")
    assert ok, f"[rank {rank}] {name} mismatch (max_err={max_err})"


def _without_multicast():
    return unittest.mock.patch(
        "sglang.srt.mem_cache.page_interleave_pool.has_multicast_support",
        return_value=False,
    )


def _run_nccl_gather(rank, world, port, run):
    # Probe device capabilities in the spawned worker, where the pool is built.
    with _without_multicast():
        run(rank, world, port, multicast=False)


def _run_mla(rank, world, port, multicast=None, pool_patch=None):
    """``pool_patch``: a context manager entered around the pool construction
    only, so that it does not touch the rendezvous that the communicators
    make during ``initialize_model_parallel`` (the symmetric-workspace
    multicast probe, for one)."""
    _dist_init(rank, world, port, attn_cp_size=1)

    group = get_parallel().attn_tp_group
    assert group.world_size == world
    # Topology-first shard-group selection: no CP here, so MLA falls back to
    # the attn-TP axis, while GQA has no replicated axis (world_size 1).
    assert get_kv_shard_group(use_mla_backend=True) is group
    assert get_kv_shard_group(use_mla_backend=False).world_size == 1
    spec = _gather_make_spec(shard_rank=group.rank_in_group)

    with pool_patch if pool_patch is not None else nullcontext():
        pool = PageInterleaveMLATokenToKVPool(
            _GATHER_SIZE,
            page_size=_GATHER_PAGE_SIZE,
            dtype=_GATHER_DTYPE,
            kv_lora_rank=_GATHER_KV_LORA_RANK,
            qk_rope_head_dim=_GATHER_QK_ROPE,
            layer_num=_GATHER_LAYER_NUM,
            device=f"cuda:{rank}",
            enable_memory_saver=False,
            start_layer=0,
            end_layer=_GATHER_LAYER_NUM - 1,
            shard_spec=spec,
            shard_group=group,
        )
    _check_gather_path(pool, multicast)
    device = pool.kv_buffer[0].device

    # ---- chunk 1: replicated write, owner-filtered persist -----------------
    # "Allocator" hands out fragmented groups (identical on every rank).
    chunk1_groups = [5, 2, 9]
    chunk1_locs = _fake_req_to_token(chunk1_groups, 3 * _GATHER_GRANULE, device)[
        0
    ].long()
    for layer_id in range(_GATHER_LAYER_NUM):
        layer = SimpleNamespace(layer_id=layer_id)
        vals = _mla_value(
            chunk1_locs + layer_id * 1000, _GATHER_KV_LORA_RANK + _GATHER_QK_ROPE
        )
        pool.set_mla_kv_buffer(
            layer,
            chunk1_locs,
            vals[:, :_GATHER_KV_LORA_RANK].unsqueeze(1),
            vals[:, _GATHER_KV_LORA_RANK:].unsqueeze(1),
        )
    torch.cuda.synchronize()
    torch.distributed.barrier()

    # Pool holds only the owned stripe: group Q sits at local rows [Q*ps,(Q+1)*ps)
    # on every rank, holding that rank's page of the group.
    for q in chunk1_groups:
        local_rows = torch.arange(
            q * _GATHER_PAGE_SIZE, (q + 1) * _GATHER_PAGE_SIZE, device=device
        )
        owned_locs = (
            q * _GATHER_GRANULE
            + group.rank_in_group * _GATHER_PAGE_SIZE
            + torch.arange(_GATHER_PAGE_SIZE, device=device)
        )
        got = pool.kv_buffer[0][local_rows, 0, :].view(_GATHER_DTYPE)
        expect = _mla_value(owned_locs, _GATHER_KV_LORA_RANK + _GATHER_QK_ROPE)
        _check(rank, f"mla owned stripe g{q}", got, expect)

    # ---- chunk 2: prefix gather + staged chunk, both read styles -----------
    seq_groups = chunk1_groups + [12]  # one new chunk group
    prefix_len = 3 * _GATHER_GRANULE
    seq_len = prefix_len + _GATHER_GRANULE
    req_to_token = _fake_req_to_token(seq_groups, seq_len, device)
    chunk2_locs = req_to_token[0, prefix_len:seq_len].long()
    pool.begin_shard_extend(req_to_token, torch.tensor([0]), [prefix_len], [seq_len])

    for layer_id in range(_GATHER_LAYER_NUM):
        layer = SimpleNamespace(layer_id=layer_id)
        # Write the current chunk (stages it into the slot + persists the
        # owned stripe), like the extend forward does before attention.
        chunk_vals = _mla_value(
            chunk2_locs + layer_id * 1000, _GATHER_KV_LORA_RANK + _GATHER_QK_ROPE
        )
        pool.set_mla_kv_buffer(
            layer,
            chunk2_locs,
            chunk_vals[:, :_GATHER_KV_LORA_RANK].unsqueeze(1),
            chunk_vals[:, _GATHER_KV_LORA_RANK:].unsqueeze(1),
        )
        # Chunked-prefix MHA style: fetch an arbitrary sub-range of the
        # prefix through get_mla_kv_buffer.
        sub = chunk1_locs[_GATHER_PAGE_SIZE // 2 : prefix_len - 3]
        k_nope, k_rope = pool.get_mla_kv_buffer(layer, sub, _GATHER_DTYPE)
        expect = _mla_value(
            sub + layer_id * 1000, _GATHER_KV_LORA_RANK + _GATHER_QK_ROPE
        )
        _check(
            rank,
            f"mla prefix read l{layer_id}",
            k_nope[:, 0, :],
            expect[:, :_GATHER_KV_LORA_RANK],
        )
        _check(
            rank,
            f"mla prefix rope l{layer_id}",
            k_rope[:, 0, :],
            expect[:, _GATHER_KV_LORA_RANK:],
        )
        # Absorbed-MLA style (what MLA-under-CP uses): read [prefix | chunk]
        # from get_key_buffer through the translated page table.
        all_locs = req_to_token[0, :seq_len].long()
        rows = pool.translate_loc_to_scratch(all_locs)
        kv_scratch = pool.get_key_buffer(layer_id)
        _check(
            rank,
            f"mla absorbed read l{layer_id}",
            kv_scratch[rows, 0, :],
            _mla_value(
                all_locs + layer_id * 1000, _GATHER_KV_LORA_RANK + _GATHER_QK_ROPE
            ),
        )

    torch.distributed.barrier()
    if rank == 0:
        print("PASS: MLA page-interleave shard (attn-TP axis)")
    return pool, req_to_token, prefix_len, seq_len


def _run_mha(rank, world, port, multicast=None):
    _dist_init(rank, world, port, attn_cp_size=world)

    group = get_parallel().attn_cp_group
    assert group.world_size == world
    # Topology-first shard-group selection: with an active CP group, both
    # GQA and MLA shard across CP (CP replicates KV for every attention
    # type; the TP axis is only the no-CP MLA fallback).
    assert get_kv_shard_group(use_mla_backend=False) is group
    assert get_kv_shard_group(use_mla_backend=True) is group
    spec = _gather_make_spec(shard_rank=group.rank_in_group)

    pool = PageInterleaveMHATokenToKVPool(
        _GATHER_SIZE,
        page_size=_GATHER_PAGE_SIZE,
        dtype=_GATHER_DTYPE,
        head_num=_GATHER_HEAD_NUM,
        head_dim=_GATHER_HEAD_DIM,
        layer_num=_GATHER_LAYER_NUM,
        device=f"cuda:{rank}",
        enable_memory_saver=False,
        start_layer=0,
        end_layer=_GATHER_LAYER_NUM - 1,
        enable_alt_stream=False,
        shard_spec=spec,
        shard_group=group,
    )
    _check_gather_path(pool, multicast)
    device = pool.k_buffer[0].device

    def kv_value(locs, layer_id, is_v):
        base = locs.to(torch.float32) + layer_id * 1000 + (500000 if is_v else 0)
        return (
            base.view(-1, 1, 1)
            + torch.arange(_GATHER_HEAD_NUM, device=device).view(1, -1, 1) * 0.01
            + torch.arange(_GATHER_HEAD_DIM, device=device).view(1, 1, -1) * 0.0001
        ).to(_GATHER_DTYPE)

    # ---- chunk 1 (prefix-less batch): stage + owner-persist ----------------
    chunk1_groups = [7, 3]
    chunk1_locs = _fake_req_to_token(chunk1_groups, 2 * _GATHER_GRANULE, device)[
        0
    ].long()
    req_to_token = _fake_req_to_token(chunk1_groups, 2 * _GATHER_GRANULE, device)
    pool.begin_shard_extend(req_to_token, torch.tensor([0]), [0], [2 * _GATHER_GRANULE])
    for layer_id in range(_GATHER_LAYER_NUM):
        layer = SimpleNamespace(layer_id=layer_id)
        pool.set_kv_buffer(
            layer,
            chunk1_locs,
            kv_value(chunk1_locs, layer_id, False),
            kv_value(chunk1_locs, layer_id, True),
        )
        # The current chunk must be readable through the scratch right away.
        k_scratch = pool.get_key_buffer(layer_id)
        rows = pool.translate_loc_to_scratch(chunk1_locs)
        _check(
            rank,
            f"mha chunk stage l{layer_id}",
            k_scratch[rows],
            kv_value(chunk1_locs, layer_id, False),
        )
    torch.cuda.synchronize()
    torch.distributed.barrier()

    # ---- chunk 2: prefix gathered from peers via translated page table -----
    seq_groups = chunk1_groups + [11]
    prefix_len = 2 * _GATHER_GRANULE
    seq_len = prefix_len + _GATHER_GRANULE
    req_to_token = _fake_req_to_token(seq_groups, seq_len, device)
    chunk2_locs = req_to_token[0, prefix_len:seq_len].long()
    pool.begin_shard_extend(req_to_token, torch.tensor([0]), [prefix_len], [seq_len])

    for layer_id in range(_GATHER_LAYER_NUM):
        layer = SimpleNamespace(layer_id=layer_id)
        pool.set_kv_buffer(
            layer,
            chunk2_locs,
            kv_value(chunk2_locs, layer_id, False),
            kv_value(chunk2_locs, layer_id, True),
        )
        all_locs = req_to_token[0, :seq_len].long()
        rows = pool.translate_loc_to_scratch(all_locs)
        k_scratch = pool.get_key_buffer(layer_id)
        v_scratch = pool.get_value_buffer(layer_id)
        _check(
            rank,
            f"mha seq read k l{layer_id}",
            k_scratch[rows],
            kv_value(all_locs, layer_id, False),
        )
        _check(
            rank,
            f"mha seq read v l{layer_id}",
            v_scratch[rows],
            kv_value(all_locs, layer_id, True),
        )

    torch.distributed.barrier()
    if rank == 0:
        print("PASS: MHA page-interleave shard (attn-CP axis)")


def _run_qsa(rank, world, port):
    """Qwen4-Exp's QSA hybrid pool over a striped full-attention pool."""
    _dist_init(rank, world, port, attn_cp_size=world)

    group = get_parallel().attn_cp_group
    spec = _gather_make_spec(shard_rank=group.rank_in_group)
    ratio = 4
    # Global ids of the full-attention layers; the wrapper maps them to the
    # dense ids the striped pool's slots and layer-ahead gather run on.
    full_layer_ids = [3, 7]
    pool = QSATokenToKVPool(
        size=_GATHER_SIZE,
        dtype=_GATHER_DTYPE,
        page_size=_GATHER_PAGE_SIZE,
        head_num=_GATHER_HEAD_NUM,
        head_dim=_GATHER_HEAD_DIM,
        full_attention_layer_ids=full_layer_ids,
        device=f"cuda:{rank}",
        mamba_pool=None,
        qsa_index_kv_heads=1,
        qsa_index_head_dim=16,
        qsa_compress_ratio=ratio,
        qsa_token_topk=64,
        num_request_slots=4,
        full_kv_pool_class=functools.partial(
            PageInterleaveMHATokenToKVPool, shard_spec=spec, shard_group=group
        ),
    )
    shard_pool = get_kv_shard_pool(pool)
    assert shard_pool is pool.full_kv_pool
    device = shard_pool.k_buffer[0].device

    # Every rank compresses the whole chunk, so the compressed keys stay
    # replicated over the widened logical slots, up to the last logical page.
    last_slot = (world * (_GATHER_SIZE + _GATHER_PAGE_SIZE) - 1) // ratio
    assert pool.qsa_compressed_capacity == last_slot + 1
    key = torch.full((1, 1, 16), 3.0, dtype=torch.bfloat16, device=device)
    loc = torch.tensor([last_slot], device=device)
    pool.set_qsa_compressed_k_buffer(full_layer_ids[-1], loc, key)
    _check(
        rank,
        "qsa compressed last slot",
        pool.get_qsa_compressed_k_buffer(full_layer_ids[-1])[loc],
        key,
    )

    def kv_value(locs, layer_id, is_v):
        base = locs.to(torch.float32) + layer_id * 1000 + (500000 if is_v else 0)
        return (
            base.view(-1, 1, 1)
            + torch.arange(_GATHER_HEAD_NUM, device=device).view(1, -1, 1) * 0.01
            + torch.arange(_GATHER_HEAD_DIM, device=device).view(1, 1, -1) * 0.0001
        ).to(_GATHER_DTYPE)

    def extend(groups, prefix_len, seq_len):
        req_to_token = _fake_req_to_token(groups, seq_len, device)
        chunk_locs = req_to_token[0, prefix_len:seq_len].long()
        shard_pool.begin_shard_extend(
            req_to_token, torch.tensor([0]), [prefix_len], [seq_len]
        )
        for layer_id in full_layer_ids:
            layer = SimpleNamespace(layer_id=layer_id)
            pool.set_kv_buffer(
                layer,
                chunk_locs,
                kv_value(chunk_locs, layer_id, False),
                kv_value(chunk_locs, layer_id, True),
            )
            # The backend reads [prefix | chunk] by the translated slot table.
            all_locs = req_to_token[0, :seq_len].long()
            rows = shard_pool.translate_loc_to_scratch(all_locs)
            for is_v, buffer in (
                (False, pool.get_key_buffer(layer_id)),
                (True, pool.get_value_buffer(layer_id)),
            ):
                _check(
                    rank,
                    f"qsa seq read {'v' if is_v else 'k'} l{layer_id}",
                    buffer[rows],
                    kv_value(all_locs, layer_id, is_v),
                )
        torch.cuda.synchronize()
        torch.distributed.barrier()

    extend([7, 3], 0, 2 * _GATHER_GRANULE)
    # Only the owned stripe persists: group q is local page q on every rank.
    for q in (7, 3):
        owned_locs = (
            q * _GATHER_GRANULE
            + group.rank_in_group * _GATHER_PAGE_SIZE
            + torch.arange(_GATHER_PAGE_SIZE, device=device)
        )
        local_rows = torch.arange(
            q * _GATHER_PAGE_SIZE, (q + 1) * _GATHER_PAGE_SIZE, device=device
        )
        _check(
            rank,
            f"qsa owned stripe g{q}",
            shard_pool.k_buffer[1][local_rows],
            kv_value(owned_locs, full_layer_ids[1], False),
        )
    # The next chunk reads the prefix gathered from both ranks.
    extend([7, 3, 11], 2 * _GATHER_GRANULE, 3 * _GATHER_GRANULE)

    torch.distributed.barrier()
    if rank == 0:
        print("PASS: QSA hybrid pool over a page-interleave full pool")


@contextmanager
def _sync_debug_error():
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class TestPageInterleaveNoHostSync(CustomTestCase):
    def test_extend_and_write_without_host_sync(self):
        # Run rank 0 locally; keep communication out of the sync checks.
        group = SimpleNamespace(
            world_size=_GATHER_WORLD, rank_in_group=0, cpu_group=None, device="cuda"
        )
        with (
            _without_multicast(),
            envs.SGLANG_DEBUG_MEMORY_POOL.override(False),
            unittest.mock.patch(
                "sglang.srt.mem_cache.page_interleave_pool.PyNcclCommunicator"
            ),
        ):
            pool = PageInterleaveMLATokenToKVPool(
                _MTP_SIZE,
                page_size=_GATHER_PAGE_SIZE,
                dtype=_GATHER_DTYPE,
                kv_lora_rank=_GATHER_KV_LORA_RANK,
                qk_rope_head_dim=_GATHER_QK_ROPE,
                layer_num=1,
                device="cuda:0",
                enable_memory_saver=False,
                start_layer=0,
                end_layer=0,
                shard_spec=_gather_make_spec(0, chunk_groups=2),
                shard_group=group,
            )
        _check_gather_path(pool, multicast=False)
        pool.kv_buffer[0].fill_(_MTP_UNWRITTEN)

        span = _GATHER_GRANULE
        table = torch.cat(
            [_fake_req_to_token([1, q], 2 * span, pool.device) for q in (2, 3)]
        )
        indices = torch.tensor([1, 0], device=pool.device)
        # A single CUDA request index and a write spanning both owners.
        loc = table[1, :span].long()
        # Keep each feature distinguishable after BF16 conversion.
        features = torch.arange(
            _GATHER_KV_LORA_RANK + _GATHER_QK_ROPE, device=pool.device
        )
        kv = ((loc[:, None] + features) % 251).to(_GATHER_DTYPE).unsqueeze(1)
        layer = SimpleNamespace(layer_id=0)
        with _sync_debug_error():
            pool.begin_shard_extend(table, indices[:1], [0], [span])
            pool.set_kv_buffer(layer, loc, kv, None)

        # Rank 0 owns the first page of group 1, but stages the whole chunk.
        expected = torch.full_like(pool.kv_buffer[0], _MTP_UNWRITTEN)
        expected[_GATHER_PAGE_SIZE : 2 * _GATHER_PAGE_SIZE] = kv[:_GATHER_PAGE_SIZE]
        self.assertTrue(torch.equal(pool.kv_buffer[0], expected))
        rows = pool.translate_loc_to_scratch(loc)
        self.assertTrue(torch.equal(pool.get_key_buffer(0)[rows], kv))
        self.assertTrue(
            torch.equal(pool.get_value_buffer(0)[rows], kv[..., :_GATHER_KV_LORA_RANK])
        )

        # Both requests reuse group 1. A host plan removes the padding.
        seq_lens = torch.tensor([span + 1, 2 * span], device="cpu")
        with (
            unittest.mock.patch.object(pool, "_prefetch_layer"),
            _sync_debug_error(),
        ):
            pool.begin_shard_extend(table, indices, [span] * 2, seq_lens)
            padded = pool._send_pages
            pool.begin_shard_extend(
                table, indices, [span] * 2, seq_lens, prefix_block_pages=1
            )
        self.assertEqual(padded.tolist(), [1, 0])
        self.assertEqual(pool._send_pages.tolist(), [1])


@unittest.skipIf(
    torch.cuda.device_count() < 2, "page-interleave gather needs 2 CUDA devices"
)
class TestPageInterleaveGatherMultiGpu(CustomTestCase):
    """Real pools, real gathers, 2 ranks — one mp.spawn per phase.

    Separate spawns (and separate ports) because each phase builds its own
    process group with a different attention-CP width.
    """

    def test_mla_shard_over_attention_tp(self):
        mp.spawn(_run_mla, args=(_GATHER_WORLD, 29811), nprocs=_GATHER_WORLD, join=True)

    def test_mha_shard_over_attention_cp(self):
        mp.spawn(_run_mha, args=(_GATHER_WORLD, 29812), nprocs=_GATHER_WORLD, join=True)

    def test_qsa_hybrid_pool_over_attention_cp(self):
        mp.spawn(_run_qsa, args=(_GATHER_WORLD, 29815), nprocs=_GATHER_WORLD, join=True)

    def test_nccl_gather_mla_shard_over_attention_tp(self):
        mp.spawn(
            _run_nccl_gather,
            args=(_GATHER_WORLD, 29815, _run_mla),
            nprocs=_GATHER_WORLD,
            join=True,
        )

    def test_nccl_gather_mha_shard_over_attention_cp(self):
        mp.spawn(
            _run_nccl_gather,
            args=(_GATHER_WORLD, 29816, _run_mha),
            nprocs=_GATHER_WORLD,
            join=True,
        )


def _gather_gpu_activity(pool, req_to_token, prefix_len, seq_len):
    """Names of the GPU kernels and copies one sharded batch's gathers issue."""
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        pool.begin_shard_extend(
            req_to_token, torch.tensor([0]), [prefix_len], [seq_len]
        )
        for layer_id in range(_GATHER_LAYER_NUM):
            pool.get_key_buffer(layer_id)
        torch.cuda.synchronize()
    return [
        event.name
        for event in prof.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]


def _run_multicast_mla(rank, world, port):
    pool, req_to_token, prefix_len, seq_len = _run_mla(
        rank, world, port, multicast=True
    )
    gather = pool._multicast_gather
    output_start = gather._multicast_ptr
    output_end = output_start + gather.output.nbytes
    copies = []
    enqueue = CopyChunk.__call__

    def enqueue_counted(chunk, stream):
        # The barrier signals target the control buffer, outside the output.
        if output_start <= chunk.dst < output_end:
            copies.append(chunk.nbytes)
        enqueue(chunk, stream)

    # Counted as enqueued, not profiled: the profiler of torch 2.14.1+cu130
    # records none of these copies.
    with unittest.mock.patch.object(CopyChunk, "__call__", enqueue_counted):
        activity = _gather_gpu_activity(pool, req_to_token, prefix_len, seq_len)
    assert activity, "the profiler recorded no GPU activity"
    nccl_kernels = sorted({name for name in activity if "nccl" in name.lower()})
    assert not nccl_kernels, f"gather ran NCCL kernels: {nccl_kernels}"
    block_bytes = pool._send_rows.numel() * pool._slots[0].tensors["kv"][0].nbytes
    chunks = math.ceil(block_bytes / gather.chunk_bytes)
    assert chunks > 1 and len(copies) == _GATHER_LAYER_NUM * chunks, (copies, chunks)
    torch.distributed.barrier()


def _run_cross_node_mla(rank, world, port):
    with unittest.mock.patch(
        "sglang.srt.mem_cache.page_interleave_pool.in_the_same_node_as",
        lambda pg, source_rank: [r == source_rank for r in range(world)],
    ):
        pool, req_to_token, prefix_len, seq_len = _run_mla(
            rank, world, port, multicast=False
        )
    activity = _gather_gpu_activity(pool, req_to_token, prefix_len, seq_len)
    assert any("nccl" in name.lower() for name in activity), activity


class _WithoutMulticast:
    """A rendezvous handle whose multicast mapping is missing."""

    multicast_ptr = 0

    def __init__(self, handle):
        self._handle = handle

    def __getattr__(self, name):
        return getattr(self._handle, name)


def _run_unmapped_rank_mla(rank, world, port, unmapped_call):
    """Rank 1 gets no multicast mapping for the scratch (rendezvous call 0)
    or for the gather's control buffer (call 1). Rank 0 has both and must
    still pick NCCL with rank 1, without waiting for it in a barrier."""
    from torch.distributed import _symmetric_memory as symm_mem

    rendezvous, calls = symm_mem.rendezvous, []

    def rendezvous_on_rank_1_without_multicast(tensor, group):
        handle = rendezvous(tensor, group)
        calls.append(tensor)
        if rank == 1 and len(calls) - 1 == unmapped_call:
            return _WithoutMulticast(handle)
        return handle

    # Around the pool construction only: the communicators built by
    # initialize_model_parallel rendezvous too (the symmetric-workspace
    # multicast probe), and those must not be counted or unmapped.
    pool, req_to_token, prefix_len, seq_len = _run_mla(
        rank,
        world,
        port,
        multicast=False,
        pool_patch=unittest.mock.patch.object(
            symm_mem, "rendezvous", rendezvous_on_rank_1_without_multicast
        ),
    )
    assert len(calls) == 2, [tensor.nbytes for tensor in calls]
    activity = _gather_gpu_activity(pool, req_to_token, prefix_len, seq_len)
    assert any("nccl" in name.lower() for name in activity), activity


def _probe_multicast_mapping(rank, world, port, availability):
    from torch.distributed import _symmetric_memory as symm_mem

    _dist_init(rank, world, port, attn_cp_size=1)
    group = get_parallel().attn_tp_group.cpu_group
    errors, buffers, handles = [], [], []
    # Probe both mappings independently of the pool's gather selection. The
    # driver can advertise multicast while cuMulticastBindMem still fails.
    for name, nbytes in (("output", 4096), ("control", 128)):
        buf = symm_mem.empty(nbytes, dtype=torch.uint8, device=f"cuda:{rank}")
        handle = symm_mem.rendezvous(buf, group.group_name)
        buffers.append(buf)
        handles.append(handle)
        try:
            _multicast_address(buf, handle, rank, world)
        except ValueError as error:
            errors.append(f"{name}: {error}")
    # Keep both allocations and handles alive until every rank has checked.
    torch.distributed.barrier(group=group)
    availability.put((rank, errors))


@unittest.skipIf(
    torch.cuda.device_count() < 2 or not has_multicast_support(torch.device("cuda", 0)),
    "the multicast gather needs 2 CUDA devices with multicast",
)
class TestPageInterleaveMulticastGather(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        availability = mp.get_context("spawn").SimpleQueue()
        try:
            cls._spawn(_probe_multicast_mapping, 29821, availability)
            results = [availability.get() for _ in range(_GATHER_WORLD)]
        finally:
            availability.close()
        errors = [
            f"rank {rank}: {', '.join(errors)}"
            for rank, errors in sorted(results)
            if errors
        ]
        if errors:
            raise unittest.SkipTest(
                "CUDA multicast mapping unavailable: " + "; ".join(errors)
            )

    @staticmethod
    def _spawn(target, port, *args):
        mp.spawn(
            target,
            args=(_GATHER_WORLD, port, *args),
            nprocs=_GATHER_WORLD,
            join=True,
        )

    def test_gather_issues_no_nccl_kernels(self):
        self._spawn(_run_multicast_mla, 29817)

    def test_cross_node_group_keeps_nccl_gather(self):
        self._spawn(_run_cross_node_mla, 29818)

    def test_rank_without_scratch_mapping_moves_every_rank_to_nccl(self):
        self._spawn(_run_unmapped_rank_mla, 29819, 0)

    def test_rank_without_control_mapping_moves_every_rank_to_nccl(self):
        self._spawn(_run_unmapped_rank_mla, 29820, 1)


@unittest.skipIf(not torch.cuda.is_available(), "needs a CUDA device")
class TestSymmetricBufferLifetime(CustomTestCase):
    def test_zeroed_buffer_deregisters_before_free(self):
        """The allocation needs only window registration and memory ownership."""
        released = []

        def free(ptr):
            released.append(("free", ptr))
            torch.cuda.caching_allocator_delete(ptr)

        comm = SimpleNamespace(
            device=torch.device("cuda", torch.cuda.current_device()),
            nccl=SimpleNamespace(
                ncclMemAlloc=torch.cuda.caching_allocator_alloc,
                ncclMemFree=free,
            ),
            register_comm_window_raw=lambda ptr, size: ctypes.c_void_p(ptr),
            deregister_comm_window=lambda window: released.append(
                ("deregister", window.value)
            ),
        )
        buf, registered = allocate_symmetric_buffer(comm, 8192)
        self.assertTrue(registered)
        self.assertEqual(int(buf.count_nonzero()), 0)
        ptr = buf.data_ptr()
        del buf
        gc.collect()
        self.assertEqual(released, [("deregister", ptr), ("free", ptr)])


if __name__ == "__main__":
    unittest.main()
