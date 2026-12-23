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
"""Unit tests for GLM-5.4 (LoopLM) logical-page KV cache sharding."""

from __future__ import annotations

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.glm_loop import GLM_LOOP_ARCHITECTURE
from sglang.srt.layers.attention.kv_shard_hooks import get_kv_shard_pool
from sglang.srt.mem_cache.allocator.page_interleave import (
    PageInterleavePoolAllocator,
    page_interleave_shard_size,
)
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
from sglang.srt.mem_cache.page_interleave import (
    PageShardSpec,
    get_shared_kv_shard_pool,
)
from sglang.srt.mem_cache.page_interleave_pool import (
    PageInterleaveDSATokenToKVPool,
    glm_loop_full_kv_read_schedule,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import get_parallel


class _DummyEvent:
    def record(self, stream=None):
        pass


class _DummyStream:
    def wait_stream(self, other):
        pass

    def wait_event(self, event):
        pass


class _DummyDeviceModule:
    def Stream(self):
        return _DummyStream()

    def Event(self):
        return _DummyEvent()

    def current_stream(self):
        return _DummyStream()

    def stream(self, s):
        return nullcontext()


class _FakeAllGatherComm:
    """In-process multi-rank all_gather backed by a shared list of peer sends."""

    def __init__(self, rank: int, world_size: int, peer_sends: list):
        self.available = True
        self.rank = rank
        self.world_size = world_size
        self.peer_sends = peer_sends
        self.calls: list[tuple[int, int]] = []

    def change_state(self, enable: bool = True):
        return nullcontext()

    def all_gather(self, output: torch.Tensor, send: torch.Tensor):
        block = send.shape[0]
        self.calls.append((self.rank, block))
        self.peer_sends[self.rank] = send.clone()
        # In single-threaded lockstep tests, peers populate peer_sends before
        # a barrier flush; if all ranks already populated, materialize now.
        if all(p is not None for p in self.peer_sends):
            for r, chunk in enumerate(self.peer_sends):
                output[r * block : (r + 1) * block].copy_(chunk)


def _make_glm_loop_config(
    *, prelude: int = 2, loop_layers: int = 3, cycles: int = 2, coda: int = 2
):
    effective = prelude + cycles * loop_layers + coda
    text_config = SimpleNamespace(
        num_hidden_layers=effective,
        loop_prelude_layers=prelude,
        loop_layers=loop_layers,
        loop_cycles=cycles,
        loop_coda_layers=coda,
        loop_swa_window=128,
        loop_physical_num_hidden_layers=prelude + loop_layers + coda,
    )
    return SimpleNamespace(
        architectures=[GLM_LOOP_ARCHITECTURE],
        text_config=text_config,
    )


class TestGlmLoopReadSchedule(unittest.TestCase):
    def test_standard_glm54_schedule(self):
        cfg = _make_glm_loop_config(prelude=26, loop_layers=28, cycles=2, coda=24)
        sched = glm_loop_full_kv_read_schedule(cfg)
        self.assertIsNotNone(sched)
        self.assertEqual(len(sched), 106)
        # Prelude 0..25: full + index_k, no chunk re-gather
        self.assertEqual(sched[:26], tuple((i, True, False) for i in range(26)))
        # Cycle 0 26..53: full + index_k, no chunk re-gather
        self.assertEqual(sched[26:54], tuple((i, True, False) for i in range(26, 54)))
        # Cycle 1: re-reads 26..53, skips index_k, re-gathers chunk
        self.assertEqual(sched[54:82], tuple((i, False, True) for i in range(26, 54)))
        # Coda 54..77: full + index_k, no chunk re-gather
        self.assertEqual(sched[82:], tuple((i, True, False) for i in range(54, 78)))

    def test_single_cycle_returns_none(self):
        cfg = _make_glm_loop_config(prelude=2, loop_layers=3, cycles=1, coda=2)
        self.assertIsNone(glm_loop_full_kv_read_schedule(cfg))


class TestGlmLoopShardedSwaAllocator(unittest.TestCase):
    def _build_sharded_swa_pair(self, shard_rank: int = 0, shard_size: int = 2):
        # Odd loop_layers=3 verifies step%2 parity across prelude/cycle0/cycle1/coda.
        cfg = _make_glm_loop_config(prelude=2, loop_layers=3, cycles=2, coda=2)
        schedule = glm_loop_full_kv_read_schedule(cfg)
        full_layer_ids = [0, 1, 2, 3, 4, 8, 9]
        swa_layer_ids = [5, 6, 7]
        page_size = 64
        per_rank_tokens = 512  # 8 physical pages/rank -> 16 logical pages (1024 tokens)
        swa_tokens = 512
        spec = PageShardSpec(
            shard_rank=shard_rank,
            shard_size=shard_size,
            page_size=page_size,
            max_prefix_tokens=512,
            chunk_tokens=512,
        )
        group = SimpleNamespace(
            world_size=shard_size,
            rank_in_group=shard_rank,
            cpu_group=None,
            device="cpu",
        )
        peer_sends = [None] * shard_size

        def _make_comm(group, device):
            return _FakeAllGatherComm(shard_rank, shard_size, peer_sends)

        with (
            get_parallel().override(attn_dcp_size=1),
            patch("torch.get_device_module", return_value=_DummyDeviceModule()),
            patch(
                "sglang.srt.mem_cache.page_interleave_pool.PyNcclCommunicator",
                side_effect=_make_comm,
            ),
        ):
            pool = SWAKVPool(
                size=per_rank_tokens,
                size_swa=swa_tokens,
                page_size=page_size,
                dtype=torch.bfloat16,
                head_num=0,
                head_dim=0,
                swa_attention_layer_ids=swa_layer_ids,
                full_attention_layer_ids=full_layer_ids,
                device="cpu",
                full_kv_pool_class=PageInterleaveDSATokenToKVPool,
                swa_kv_pool_class=MLATokenToKVPool,
                full_kv_pool_kwargs=dict(
                    page_size=page_size,
                    device="cpu",
                    enable_memory_saver=False,
                    kv_lora_rank=8,
                    qk_rope_head_dim=4,
                    kv_cache_dim=12,
                    index_head_dim=128,
                    index_kpool=1,
                    shard_spec=spec,
                    shard_group=group,
                    read_schedule=schedule,
                ),
                swa_kv_pool_kwargs=dict(
                    page_size=page_size,
                    device="cpu",
                    enable_memory_saver=False,
                    kv_lora_rank=8,
                    qk_rope_head_dim=4,
                ),
            )
            full_alloc = PageInterleavePoolAllocator(
                per_rank_tokens,
                physical_page_size=page_size,
                shard_size=shard_size,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=pool.full_kv_pool,
                need_sort=False,
                shard_spec=spec,
            )
            allocator = SWATokenToKVPoolAllocator(
                per_rank_tokens,
                swa_tokens,
                page_size=page_size,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=pool,
                need_sort=False,
                full_attn_allocator=full_alloc,
            )
        return pool, allocator, spec

    def test_hooks_and_widened_mapping(self):
        pool, allocator, _ = self._build_sharded_swa_pair(shard_rank=0, shard_size=2)
        self.assertIs(get_kv_shard_pool(pool), pool.full_kv_pool)
        self.assertEqual(page_interleave_shard_size(allocator), 2)
        # Widened full capacity: 512 * 2 = 1024 tokens; mapping must cover all logical ids.
        self.assertEqual(allocator.size_full, 1024)
        self.assertGreaterEqual(pool.full_to_swa_index_mapping.shape[0], 1024 + 64 + 1)

        # Draft worker sharing the SWA allocator discovers the inner sharded pool.
        fake_kvc = SimpleNamespace(
            is_draft_worker=True, token_to_kv_pool_allocator=allocator
        )
        self.assertIs(get_shared_kv_shard_pool(fake_kvc), pool.full_kv_pool)

    def test_alloc_extend_and_free_segment_with_rotation_base(self):
        pool, allocator, _ = self._build_sharded_swa_pair(shard_rank=0, shard_size=2)
        init_full = allocator.full_available_size()
        init_swa = allocator.swa_available_size()

        prefix_lens = torch.tensor([0], dtype=torch.int64)
        seq_lens = torch.tensor([256], dtype=torch.int64)
        last_loc = torch.tensor([-1], dtype=torch.int64)
        rotation_bases = [1]

        out = allocator.alloc_extend(
            prefix_lens,
            prefix_lens,
            seq_lens,
            seq_lens,
            last_loc,
            extend_num_tokens=256,
            rotation_bases=rotation_bases,
        )
        self.assertIsNotNone(out)
        self.assertEqual(out.numel(), 256)
        # Verify SWA translation works across widened logical ids.
        swa_locs = pool.translate_loc_from_full_to_swa(out)
        self.assertTrue(torch.all(swa_locs > 0))

        allocator.free_segment(out, start_pos=0, rotation_base=1)
        self.assertEqual(allocator.full_available_size(), init_full)
        self.assertEqual(allocator.swa_available_size(), init_swa)

    def test_loop_cycle1_regathers_chunk_and_skips_index_k(self):
        """End-to-end 2-rank simulation of prelude -> cycle0 -> cycle1 -> coda."""
        shard_size = 2
        page_size = 64
        kv_lora_rank, qk_rope_head_dim = 8, 4
        cfg = _make_glm_loop_config(prelude=2, loop_layers=3, cycles=2, coda=2)
        schedule = glm_loop_full_kv_read_schedule(cfg)
        full_layer_ids = [0, 1, 2, 3, 4, 8, 9]
        swa_layer_ids = [5, 6, 7]

        # Build two ranks sharing an in-process synchronous all_gather barrier.
        pools = []
        comms = []
        for rank in range(shard_size):
            spec = PageShardSpec(
                shard_rank=rank,
                shard_size=shard_size,
                page_size=page_size,
                max_prefix_tokens=512,
                chunk_tokens=512,
            )
            group = SimpleNamespace(
                world_size=shard_size,
                rank_in_group=rank,
                cpu_group=None,
                device="cpu",
            )
            comm = _FakeAllGatherComm(rank, shard_size, [None] * shard_size)
            comms.append(comm)
            with (
                get_parallel().override(attn_dcp_size=1),
                patch("torch.get_device_module", return_value=_DummyDeviceModule()),
                patch(
                    "sglang.srt.mem_cache.page_interleave_pool.PyNcclCommunicator",
                    return_value=comm,
                ),
            ):
                p = SWAKVPool(
                    size=512,
                    size_swa=512,
                    page_size=page_size,
                    dtype=torch.bfloat16,
                    head_num=0,
                    head_dim=0,
                    swa_attention_layer_ids=swa_layer_ids,
                    full_attention_layer_ids=full_layer_ids,
                    device="cpu",
                    full_kv_pool_class=PageInterleaveDSATokenToKVPool,
                    swa_kv_pool_class=MLATokenToKVPool,
                    full_kv_pool_kwargs=dict(
                        page_size=page_size,
                        device="cpu",
                        enable_memory_saver=False,
                        kv_lora_rank=kv_lora_rank,
                        qk_rope_head_dim=qk_rope_head_dim,
                        kv_cache_dim=kv_lora_rank + qk_rope_head_dim,
                        index_head_dim=128,
                        index_kpool=1,
                        shard_spec=spec,
                        shard_group=group,
                        read_schedule=schedule,
                    ),
                    swa_kv_pool_kwargs=dict(
                        page_size=page_size,
                        device="cpu",
                        enable_memory_saver=False,
                        kv_lora_rank=kv_lora_rank,
                        qk_rope_head_dim=qk_rope_head_dim,
                    ),
                )
            pools.append(p)

        # Wire all_gather to read directly from both ranks' local pool_bufs on
        # demand so single-threaded execution simulates SPMD lockstep cleanly.
        for rank in range(shard_size):
            fpool = pools[rank].full_kv_pool

            def _make_allgather(my_rank, my_pool):
                def _ag(output: torch.Tensor, send: torch.Tensor):
                    # Copy rank's own send block; peer rank fills its block too.
                    block = send.shape[0]
                    output[my_rank * block : (my_rank + 1) * block].copy_(send)
                    # Determine which layer & tensor is being gathered from the
                    # peer pool's local buffer using the same send_rows.
                    other = 1 - my_rank
                    other_pool = pools[other].full_kv_pool
                    # Find matching gather step via active gather step on my_pool.
                    step_idx = my_pool._active_gather_step
                    local_layer, _, _ = schedule[step_idx]
                    if output.ndim == 2:  # index_k
                        peer_rows = other_pool._send_pages
                        peer_buf = other_pool.index_k_with_scale_buffer[local_layer]
                    elif block == (
                        other_pool._chunk_send_rows.numel()
                        if other_pool._chunk_send_rows is not None
                        else -1
                    ) and (
                        other_pool._send_rows is None
                        or output.data_ptr()
                        == my_pool._chunk_gather_buf[: shard_size * block].data_ptr()
                    ):
                        peer_rows = other_pool._chunk_send_rows
                        peer_buf = other_pool.kv_buffer[local_layer]
                    else:
                        peer_rows = other_pool._send_rows
                        peer_buf = other_pool.kv_buffer[local_layer]
                    torch.index_select(
                        peer_buf,
                        0,
                        peer_rows,
                        out=output[other * block : (other + 1) * block],
                    )

                return _ag

            comms[rank].all_gather = _make_allgather(rank, fpool)
            orig_prefetch = fpool._prefetch_step

            def _wrap_prefetch(step, _orig=orig_prefetch, _fp=fpool):
                _fp._active_gather_step = step
                return _orig(step)

            fpool._prefetch_step = _wrap_prefetch

        # Allocate 128 logical tokens (2 pages: page 2 owned by rank 0, page 3 by rank 1).
        req_to_token = torch.zeros((1, 256), dtype=torch.int32)
        chunk_locs = torch.arange(128, 256, dtype=torch.int64)  # logical pages 2, 3
        req_to_token[0, :128] = chunk_locs.to(torch.int32)
        req_pool_indices = torch.tensor([0], dtype=torch.int32)

        with get_parallel().override(attn_dcp_size=1, attn_dcp_rank=0):
            for p in pools:
                p.full_kv_pool.begin_shard_extend(
                    req_to_token,
                    req_pool_indices,
                    prefix_lens_cpu=[0],
                    seq_lens_cpu=[128],
                )

            # Write distinct known KV tensors for prelude (0, 1) and cycle 0 (2, 3, 4).
            expected_cycle0 = {}
            for global_layer in [0, 1, 2, 3, 4]:
                k_nope = torch.full(
                    (128, kv_lora_rank),
                    float(global_layer + 1),
                    dtype=torch.bfloat16,
                ) + torch.arange(128, dtype=torch.bfloat16)[:, None] * 0.01
                k_rope = torch.full(
                    (128, qk_rope_head_dim),
                    float(global_layer + 10),
                    dtype=torch.bfloat16,
                )
                if global_layer in (2, 3, 4):
                    expected_cycle0[global_layer] = torch.cat([k_nope, k_rope], dim=-1)
                layer_stub = SimpleNamespace(layer_id=global_layer)
                for p in pools:
                    p.set_mla_kv_buffer(layer_stub, chunk_locs, k_nope, k_rope)
                    buf = p.get_key_buffer(global_layer)
                    rows = p.full_kv_pool.translate_loc_to_scratch(chunk_locs)
                    self.assertTrue(
                        torch.equal(
                            buf[rows, 0], torch.cat([k_nope, k_rope], dim=-1)
                        )
                    )

            # Cycle 1: re-read cycle 0 layers 2, 3, 4 (odd loop_layers=3).
            # Even though prefix_len=0, cycle 1 must re-gather chunk_locs from local
            # shards across both ranks and match expected_cycle0 bit-for-bit.
            for prefix_layer in [2, 3, 4]:
                for p in pools:
                    buf = p.get_key_buffer(prefix_layer)
                    rows = p.full_kv_pool.translate_loc_to_scratch(chunk_locs)
                    self.assertTrue(
                        torch.equal(buf[rows, 0], expected_cycle0[prefix_layer]),
                        f"Cycle 1 mismatch on prefix layer {prefix_layer}",
                    )

            # Coda: global layers 8, 9 -> full local layers 5, 6.
            for global_layer in [8, 9]:
                k_nope = torch.full(
                    (128, kv_lora_rank), float(global_layer), dtype=torch.bfloat16
                )
                k_rope = torch.full(
                    (128, qk_rope_head_dim),
                    float(global_layer + 20),
                    dtype=torch.bfloat16,
                )
                layer_stub = SimpleNamespace(layer_id=global_layer)
                for p in pools:
                    p.set_mla_kv_buffer(layer_stub, chunk_locs, k_nope, k_rope)
                    buf = p.get_key_buffer(global_layer)
                    rows = p.full_kv_pool.translate_loc_to_scratch(chunk_locs)
                    self.assertTrue(
                        torch.equal(
                            buf[rows, 0], torch.cat([k_nope, k_rope], dim=-1)
                        )
                    )


if __name__ == "__main__":
    unittest.main()
