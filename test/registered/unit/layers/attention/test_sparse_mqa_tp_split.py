# Copyright 2026 SGLang Team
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
"""CPU unit tests for Mistral Large 5 Flash prefill DSA indexer TP-split."""

from __future__ import annotations

import multiprocessing
import os
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.srt.configs.mistral_large_5 import MistralLarge5TextConfig
from sglang.srt.layers.attention import sparse_mqa_backend as smqa
from sglang.srt.layers.attention.dsa.utils import kv_balanced_row_bounds
from sglang.srt.layers.attention.sparse_mqa_backend import (
    INDEX_PAGE,
    SparseMqaAttnBackend,
    SparseMqaDecodeMetadata,
    SparseMqaRows,
    _agree_tp_split_communicator,
    _is_mistral_large_5_flash_config,
)
from sglang.srt.mem_cache.sparse_mqa_kv_pool import (
    SPARSE_MQA_HEAD_DIM,
    SparseMqaTokenToKVPool,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    enable_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _StubSparseMqaPool(SparseMqaTokenToKVPool):
    """Minimal CPU stand-in for SparseMqaTokenToKVPool without KV allocation."""

    def __init__(self, *, fp8: bool = False):
        self.is_fp8 = fp8

    def get_index_k_with_scale_buffer(self, layer_id: int) -> torch.Tensor:
        return torch.empty((0,), dtype=torch.uint8)


class _FakeTpGroup:
    """In-memory communicator recording sizes and simulating all_gatherv."""

    def __init__(
        self,
        *,
        world_size: int = 4,
        rank: int = 0,
        pynccl_available: bool = True,
        cpu_group=object(),
        gathered_store: dict[int, torch.Tensor] | None = None,
    ):
        self.world_size = world_size
        self.rank_in_group = rank
        self.cpu_group = cpu_group
        self._pynccl_comm = object() if pynccl_available else None
        self.gathered_store = gathered_store if gathered_store is not None else {}
        self.calls: list[tuple[list[int] | None, tuple[int, ...], torch.dtype]] = []

    def get_available_pynccl_comm(self):
        return self._pynccl_comm

    def all_gatherv(self, input_: torch.Tensor, sizes=None, output=None):
        assert sizes is not None
        assert len(sizes) == self.world_size
        assert input_.is_contiguous()
        assert input_.shape[0] == sizes[self.rank_in_group]
        assert output is not None
        assert output.shape[0] == sum(sizes)
        assert output.shape[1:] == input_.shape[1:]
        assert output.dtype == input_.dtype
        self.calls.append((list(sizes), tuple(input_.shape), input_.dtype))
        self.gathered_store[self.rank_in_group] = input_.clone()
        if len(self.gathered_store) == self.world_size:
            torch.cat(
                [self.gathered_store[r] for r in range(self.world_size)],
                dim=0,
                out=output,
            )
        return [output]


def _make_text_config(
    *,
    model_type: str = "mistral_large_5_text",
    moe_router_bias_space: str = "logit",
    mtp_shortcut_moe: bool = False,
    index_topk: int = 2048,
):
    if model_type == "mistral_large_5_text":
        return MistralLarge5TextConfig(
            moe_router_bias_space=moe_router_bias_space,
            mtp_shortcut_moe=mtp_shortcut_moe,
            index_topk=index_topk,
        )
    return SimpleNamespace(
        model_type=model_type,
        moe_router_bias_space=moe_router_bias_space,
        mtp_shortcut_moe=mtp_shortcut_moe,
        index_topk=index_topk,
    )


def _make_parallel(
    *,
    attn_tp_size: int = 4,
    attn_tp_rank: int = 0,
    dcp_enabled: bool = False,
    attn_cp_size: int = 1,
    tp_group=None,
):
    return SimpleNamespace(
        attn_tp_size=attn_tp_size,
        attn_tp_rank=attn_tp_rank,
        dcp_enabled=dcp_enabled,
        attn_cp_size=attn_cp_size,
        attn_tp_group=tp_group,
    )


def _build_backend(
    *,
    text_config=None,
    parallel=None,
    deterministic: bool = False,
    enable_hicache: bool = False,
    max_seq_len: int = 8192,
    agree_comm: bool = True,
) -> SparseMqaAttnBackend:
    if text_config is None:
        text_config = _make_text_config()
    if parallel is None:
        parallel = _make_parallel(tp_group=_FakeTpGroup(world_size=4, rank=0))
    req_to_token = torch.arange(2 * max_seq_len, dtype=torch.int32).view(2, max_seq_len)
    model_runner = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=text_config, head_dim=SPARSE_MQA_HEAD_DIM
        ),
        token_to_kv_pool=_StubSparseMqaPool(fp8=False),
        kv_cache_dtype=torch.bfloat16,
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
    )
    exec_ctx = SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=deterministic)
    )
    mem_ctx = SimpleNamespace(enable_hierarchical_cache=enable_hicache)
    with (
        patch.object(smqa, "get_exec", return_value=exec_ctx),
        patch.object(smqa, "get_memory", return_value=mem_ctx),
        patch.object(smqa, "get_parallel", return_value=parallel),
        patch.object(smqa, "_select_kernels", return_value="triton"),
        patch.object(smqa, "_attention_kernel", return_value=lambda *a, **kw: None),
        patch.object(smqa, "_agree_tp_split_communicator", return_value=agree_comm),
        patch(
            "sglang.srt.layers.attention.dsa.utils.resolve_num_sms", return_value=132
        ),
    ):
        return SparseMqaAttnBackend(model_runner)


def _fake_topk_modules():
    """Return fake deep_gemm/dsv4.topk/flashinfer modules that compute deterministic CPU slot ids."""

    def _score_rows(
        index_q,
        index_weights,
        index_keys,
        *,
        block_table,
        context_lens,
        score_width,
        schedule,
    ):
        # Encode each query's unique index_q[:, 0] value into its score row.
        row_ids = index_q[:, 0].to(torch.int64)
        return row_ids[:, None].expand(row_ids.shape[0], score_width)

    def _topk_packed(
        scores,
        context_lens,
        page_table,
        out_indices,
        page_size,
        row_starts,
        row_to_batch,
    ):
        # Write unique deterministic slot IDs encoding (row_id, col_id).
        cols = torch.arange(out_indices.shape[1], dtype=torch.int32)
        out_indices.copy_(scores[:, :1].to(torch.int32) * 10000 + cols[None, :])

    def _topk_ragged(
        scores, context_lens, out_offsets, out_indices, row_starts, deterministic=False
    ):
        cols = torch.arange(out_indices.shape[1], dtype=torch.int32)
        out_indices.copy_(scores[:, :1].to(torch.int32) * 10000 + cols[None, :])

    def _topk_page_table_transform(
        scores, req_to_token, context_lens, topk, row_to_batch, dsa_graph_safe=True
    ):
        cols = torch.arange(topk, dtype=torch.int32)
        return scores[:, :1].to(torch.int32) * 10000 + cols[None, :]

    topk_mod = types.ModuleType("sglang.kernels.ops.attention.dsv4.topk")
    topk_mod.topk_transform_packed_v2 = _topk_packed
    topk_mod.topk_transform_paged_v2 = lambda *a, **kw: None
    topk_mod.topk_transform_ragged_v2 = _topk_ragged

    indexer_mod = types.ModuleType(
        "sglang.kernels.ops.attention.dsa.sparse_mqa_indexer"
    )
    indexer_mod.ordered_sparse_mqa_slots = lambda slots, *a, **kw: slots

    fi_mod = types.ModuleType("flashinfer")
    fi_mod.top_k_page_table_transform = _topk_page_table_transform

    return (
        _score_rows,
        {
            "sglang.kernels.ops.attention.dsv4.topk": topk_mod,
            "sglang.kernels.ops.attention.dsa.sparse_mqa_indexer": indexer_mod,
            "flashinfer": fi_mod,
        },
    )


def _agree_worker(rank: int, store_path: str, rank_ok: list[bool], out_queue) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        world_size=len(rank_ok),
        rank=rank,
    )
    try:
        group = _FakeTpGroup(
            world_size=len(rank_ok),
            rank=rank,
            pynccl_available=rank_ok[rank],
            cpu_group=dist.group.WORLD,
        )
        out_queue.put((rank, _agree_tp_split_communicator(group)))
    finally:
        dist.destroy_process_group()


class TestSparseMqaTpSplit(CustomTestCase):
    def test_flash_vs_nano_config_gating(self):
        self.assertTrue(_is_mistral_large_5_flash_config(_make_text_config()))
        self.assertFalse(
            _is_mistral_large_5_flash_config(
                _make_text_config(moe_router_bias_space="score", mtp_shortcut_moe=True)
            )
        )
        self.assertFalse(
            _is_mistral_large_5_flash_config(
                _make_text_config(moe_router_bias_space="score", mtp_shortcut_moe=False)
            )
        )
        self.assertFalse(
            _is_mistral_large_5_flash_config(
                _make_text_config(moe_router_bias_space="logit", mtp_shortcut_moe=True)
            )
        )
        self.assertFalse(
            _is_mistral_large_5_flash_config(
                _make_text_config(model_type="deepseek_v3")
            )
        )

    def test_backend_init_tp_split_gating(self):
        self.assertTrue(_build_backend()._enable_flash_tp_split)
        self.assertFalse(
            _build_backend(
                text_config=_make_text_config(
                    moe_router_bias_space="score", mtp_shortcut_moe=True
                )
            )._enable_flash_tp_split
        )
        self.assertFalse(
            _build_backend(
                parallel=_make_parallel(attn_tp_size=1, tp_group=None)
            )._enable_flash_tp_split
        )
        self.assertFalse(
            _build_backend(
                parallel=_make_parallel(
                    dcp_enabled=True, tp_group=_FakeTpGroup(world_size=4)
                )
            )._enable_flash_tp_split
        )
        self.assertFalse(
            _build_backend(
                parallel=_make_parallel(
                    attn_cp_size=2, tp_group=_FakeTpGroup(world_size=4)
                )
            )._enable_flash_tp_split
        )
        self.assertFalse(_build_backend(agree_comm=False)._enable_flash_tp_split)
        # HiCache (#60503) forces ordered=True.
        self.assertTrue(_build_backend(enable_hicache=True).ordered)

    def test_agree_tp_split_communicator_fail_closed_single_proc(self):
        self.assertFalse(_agree_tp_split_communicator(None))
        self.assertFalse(
            _agree_tp_split_communicator(_FakeTpGroup(world_size=1, rank=0))
        )
        self.assertFalse(
            _agree_tp_split_communicator(
                _FakeTpGroup(world_size=2, rank=0, cpu_group=None)
            )
        )
        with patch.object(dist, "is_initialized", return_value=False):
            self.assertFalse(
                _agree_tp_split_communicator(_FakeTpGroup(world_size=2, rank=0))
            )

    def test_agree_tp_split_communicator_gloo_agreement(self):
        ctx = multiprocessing.get_context("fork")
        for rank_ok, expected in (([True, True], True), ([True, False], False)):
            with self.subTest(rank_ok=rank_ok), tempfile.TemporaryDirectory() as tmpdir:
                store_path = os.path.join(tmpdir, "dist_store")
                queue = ctx.Queue()
                procs = [
                    ctx.Process(
                        target=_agree_worker, args=(r, store_path, rank_ok, queue)
                    )
                    for r in range(2)
                ]
                for p in procs:
                    p.start()
                for p in procs:
                    p.join(timeout=30)
                    self.assertEqual(p.exitcode, 0)
                results = dict(queue.get() for _ in range(2))
                self.assertEqual(results, {0: expected, 1: expected})

    def _run_topk_slots(
        self,
        backend: SparseMqaAttnBackend,
        *,
        num_rows: int = 256,
        seq_lens_cpu: torch.Tensor | None = None,
        extend_seq_lens_cpu: list[int] | None = None,
        forward_mode: ForwardMode = ForwardMode.EXTEND,
        decode: SparseMqaDecodeMetadata | None = None,
        tp_group=None,
        tp_size: int = 4,
        tp_rank: int = 0,
        stream_capturing: bool = False,
        chunk_size: int | None = None,
        fmha: bool = False,
    ) -> torch.Tensor:
        if seq_lens_cpu is None and extend_seq_lens_cpu is None:
            seq_lens_cpu = torch.tensor([64, 4096], dtype=torch.int32)
            extend_seq_lens_cpu = [64, 192]
        if tp_group is None:
            tp_group = _FakeTpGroup(world_size=tp_size, rank=tp_rank)
        req_ids = torch.tensor([0, 1], dtype=torch.int32)
        requests = torch.zeros(num_rows, dtype=torch.int32)
        if extend_seq_lens_cpu and len(extend_seq_lens_cpu) == 2:
            requests[extend_seq_lens_cpu[0] :] = 1
        rows = SparseMqaRows(
            requests=requests,
            context_lens=torch.arange(1, num_rows + 1, dtype=torch.int32),
        )
        batch = SimpleNamespace(
            req_pool_indices=req_ids,
            seq_lens_cpu=seq_lens_cpu,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
            forward_mode=forward_mode,
        )
        layer = SimpleNamespace(layer_id=0)
        index_q = torch.arange(num_rows, dtype=torch.float32).unsqueeze(1)
        index_weights = torch.ones((num_rows, 1), dtype=torch.float32)
        parallel = _make_parallel(
            attn_tp_size=tp_size, attn_tp_rank=tp_rank, tp_group=tp_group
        )
        score_fn, fake_mods = _fake_topk_modules()
        chunk_patch = (
            patch.object(smqa, "_score_chunk_size", return_value=chunk_size)
            if chunk_size is not None
            else patch.object(smqa, "_score_chunk_size", return_value=num_rows)
        )
        with (
            patch.dict(sys.modules, fake_mods),
            patch.object(smqa, "get_parallel", return_value=parallel),
            patch.object(smqa, "fp8_mqa_scores", side_effect=score_fn),
            patch.object(smqa, "_mqa_schedule", return_value=None),
            patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=stream_capturing
            ),
            chunk_patch,
        ):
            return backend._topk_slots(
                layer,
                batch,
                rows,
                max_len=None,
                index_q=index_q,
                index_weights=index_weights,
                fmha=fmha,
                decode=decode,
            )

    def test_uneven_kv_balanced_bounds_and_all_gatherv_parity(self):
        seq_lens_cpu = torch.tensor([64, 4096], dtype=torch.int32)
        extend_seq_lens_cpu = [64, 192]
        num_rows = sum(extend_seq_lens_cpu)
        tp_size = 4
        bounds = kv_balanced_row_bounds(
            seq_lens_cpu, extend_seq_lens_cpu, num_rows, tp_size
        )
        expected_sizes = [hi - lo for lo, hi in zip(bounds, bounds[1:])]
        # Heavily skewed KV lengths must produce uneven row shards.
        self.assertGreater(len(set(expected_sizes)), 1)
        self.assertEqual(sum(expected_sizes), num_rows)
        self.assertTrue(all(s > 0 for s in expected_sizes))

        for index_topk, chunk_size in ((2048, 17), (1024, 17)):
            with self.subTest(index_topk=index_topk, chunk_size=chunk_size):
                text_config = _make_text_config(index_topk=index_topk)
                ref_backend = _build_backend(
                    text_config=text_config,
                    parallel=_make_parallel(attn_tp_size=1, tp_group=None),
                )
                ref_slots = self._run_topk_slots(
                    ref_backend,
                    num_rows=num_rows,
                    seq_lens_cpu=seq_lens_cpu,
                    extend_seq_lens_cpu=extend_seq_lens_cpu,
                    chunk_size=chunk_size,
                )
                gathered_store: dict[int, torch.Tensor] = {}
                groups = [
                    _FakeTpGroup(
                        world_size=tp_size, rank=r, gathered_store=gathered_store
                    )
                    for r in range(tp_size)
                ]
                outputs = []
                for rank in range(tp_size):
                    backend = _build_backend(
                        text_config=text_config,
                        parallel=_make_parallel(
                            attn_tp_size=tp_size,
                            attn_tp_rank=rank,
                            tp_group=groups[rank],
                        ),
                    )
                    out = self._run_topk_slots(
                        backend,
                        num_rows=num_rows,
                        seq_lens_cpu=seq_lens_cpu,
                        extend_seq_lens_cpu=extend_seq_lens_cpu,
                        tp_group=groups[rank],
                        tp_size=tp_size,
                        tp_rank=rank,
                        chunk_size=chunk_size,
                    )
                    outputs.append(out)
                    self.assertEqual(len(groups[rank].calls), 1)
                    sizes, shape, dtype = groups[rank].calls[0]
                    self.assertEqual(sizes, expected_sizes)
                    self.assertEqual(shape, (expected_sizes[rank], index_topk))
                    self.assertEqual(dtype, torch.int32)
                # Final rank populates the shared gathered output tensor.
                self.assertTrue(torch.equal(outputs[-1], ref_slots))

    def test_fallback_guards_skip_tp_split(self):
        seq_lens_cpu = torch.tensor([64, 4096], dtype=torch.int32)
        extend_seq_lens_cpu = [64, 192]
        ref_backend = _build_backend(
            parallel=_make_parallel(attn_tp_size=1, tp_group=None)
        )
        ref_slots = self._run_topk_slots(
            ref_backend,
            num_rows=256,
            seq_lens_cpu=seq_lens_cpu,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
        )

        decode_meta = SparseMqaDecodeMetadata(
            rows=SparseMqaRows(
                requests=torch.zeros(256, dtype=torch.int32),
                context_lens=torch.ones(256, dtype=torch.int32),
            ),
            pages=torch.zeros((2, 8192 // INDEX_PAGE), dtype=torch.int32),
            starts=torch.zeros(256, dtype=torch.int32),
            topk_lens=torch.ones(256, dtype=torch.int32),
            schedules=(None,),
            topk_plans=(),
        )

        cases = [
            (
                "ordered_hicache",
                _build_backend(enable_hicache=True),
                dict(
                    num_rows=256,
                    seq_lens_cpu=seq_lens_cpu,
                    extend_seq_lens_cpu=extend_seq_lens_cpu,
                ),
            ),
            (
                "decode_metadata",
                _build_backend(),
                dict(
                    num_rows=256,
                    seq_lens_cpu=seq_lens_cpu,
                    extend_seq_lens_cpu=extend_seq_lens_cpu,
                    decode=decode_meta,
                ),
            ),
            (
                "mode_decode",
                _build_backend(),
                dict(
                    num_rows=256,
                    seq_lens_cpu=seq_lens_cpu,
                    extend_seq_lens_cpu=extend_seq_lens_cpu,
                    forward_mode=ForwardMode.DECODE,
                ),
            ),
            (
                "mode_idle",
                _build_backend(),
                dict(
                    num_rows=256,
                    seq_lens_cpu=seq_lens_cpu,
                    extend_seq_lens_cpu=extend_seq_lens_cpu,
                    forward_mode=ForwardMode.IDLE,
                ),
            ),
            (
                "mode_target_verify",
                _build_backend(),
                dict(
                    num_rows=256,
                    seq_lens_cpu=seq_lens_cpu,
                    extend_seq_lens_cpu=extend_seq_lens_cpu,
                    forward_mode=ForwardMode.TARGET_VERIFY,
                ),
            ),
            (
                "mode_draft_extend_v2",
                _build_backend(),
                dict(
                    num_rows=256,
                    seq_lens_cpu=seq_lens_cpu,
                    extend_seq_lens_cpu=extend_seq_lens_cpu,
                    forward_mode=ForwardMode.DRAFT_EXTEND_V2,
                ),
            ),
            (
                "stream_capturing",
                _build_backend(),
                dict(
                    num_rows=256,
                    seq_lens_cpu=seq_lens_cpu,
                    extend_seq_lens_cpu=extend_seq_lens_cpu,
                    stream_capturing=True,
                ),
            ),
            (
                "below_min_rows",
                _build_backend(),
                dict(
                    num_rows=127,
                    seq_lens_cpu=seq_lens_cpu,
                    extend_seq_lens_cpu=[64, 63],
                ),
            ),
            (
                "below_tp_size",
                _build_backend(),
                dict(
                    num_rows=128,
                    tp_size=129,
                    seq_lens_cpu=seq_lens_cpu,
                    extend_seq_lens_cpu=[64, 64],
                ),
            ),
            (
                "extend_seq_lens_cpu_none",
                _build_backend(),
                dict(num_rows=256, seq_lens_cpu=seq_lens_cpu, extend_seq_lens_cpu=None),
            ),
            (
                "seq_lens_cpu_none",
                _build_backend(),
                dict(
                    num_rows=256,
                    seq_lens_cpu=None,
                    extend_seq_lens_cpu=extend_seq_lens_cpu,
                ),
            ),
        ]

        for name, backend, kwargs in cases:
            with self.subTest(case=name):
                tp_group = _FakeTpGroup(world_size=kwargs.get("tp_size", 4), rank=0)
                out = self._run_topk_slots(backend, tp_group=tp_group, **kwargs)
                self.assertEqual(tp_group.calls, [])
                self.assertEqual(out.shape, (kwargs["num_rows"], 2048))
                if kwargs["num_rows"] == 256:
                    self.assertTrue(torch.equal(out, ref_slots))

        # Full CUDA graph capture stays unsplit; eager BCG replay breaks still split.
        with self.subTest(case="model_capture_mode"):
            tp_group = _FakeTpGroup(world_size=4, rank=0)
            with model_capture_mode():
                out = self._run_topk_slots(
                    _build_backend(),
                    tp_group=tp_group,
                    num_rows=256,
                    seq_lens_cpu=seq_lens_cpu,
                    extend_seq_lens_cpu=extend_seq_lens_cpu,
                )
            self.assertEqual(tp_group.calls, [])
            self.assertTrue(torch.equal(out, ref_slots))

        with self.subTest(case="breakable_cuda_graph_eager_break"):
            tp_group = _FakeTpGroup(world_size=4, rank=0)
            with enable_breakable_cuda_graph():
                out = self._run_topk_slots(
                    _build_backend(),
                    tp_group=tp_group,
                    num_rows=256,
                    seq_lens_cpu=seq_lens_cpu,
                    extend_seq_lens_cpu=extend_seq_lens_cpu,
                )
            self.assertEqual(len(tp_group.calls), 1)
            self.assertEqual(out.shape, (256, 2048))

        with self.subTest(case="breakable_cuda_graph_stream_capturing"):
            tp_group = _FakeTpGroup(world_size=4, rank=0)
            with enable_breakable_cuda_graph():
                out = self._run_topk_slots(
                    _build_backend(),
                    tp_group=tp_group,
                    num_rows=256,
                    seq_lens_cpu=seq_lens_cpu,
                    extend_seq_lens_cpu=extend_seq_lens_cpu,
                    stream_capturing=True,
                )
            self.assertEqual(tp_group.calls, [])
            self.assertTrue(torch.equal(out, ref_slots))


if __name__ == "__main__":
    unittest.main()
