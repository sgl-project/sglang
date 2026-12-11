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

"""CUDA-graph replay regressions for chunked-SGMV LoRA."""

import math
from unittest.mock import patch

import pytest
import torch

import sglang.kernels.ops.lora.dense.chunked_sgmv_shrink as shrink_module
from sglang.kernels.ops.lora.dense.chunked_sgmv_expand import (
    _chunked_lora_expand_kernel,
    chunked_sgmv_lora_expand_forward,
)
from sglang.kernels.ops.lora.dense.chunked_sgmv_shrink import (
    _chunked_lora_shrink_kernel,
    chunked_sgmv_lora_shrink_forward,
)
from sglang.kernels.ops.lora.dense.kv_b_lora_absorbed import (
    step_a_q_fwd,
    step_a_v_fwd,
    step_b_q_fwd,
    step_b_v_fwd,
)
from sglang.srt.environ import envs
from sglang.srt.lora.backend.chunked_backend import ChunkedSgmvLoRABackend
from sglang.srt.lora.utils import LoRABatchInfo, csgmv_segment_grid_size
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=37, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

ATOL = 1e-3
RTOL = 1e-3
BS = 8
NUM_LORAS = 5
MAX_RANK = 8


def _make_batch_info():
    return LoRABatchInfo(
        use_cuda_graph=True,
        bs=BS,
        num_segments=None,
        max_len=16,
        seg_lens=None,
        seg_indptr=torch.zeros(BS + 1, dtype=torch.int32, device="cuda"),
        weight_indices=torch.zeros(BS, dtype=torch.int32, device="cuda"),
        lora_ranks=torch.zeros(NUM_LORAS, dtype=torch.int32, device="cuda"),
        scalings=torch.ones(NUM_LORAS, dtype=torch.float, device="cuda"),
        permutation=torch.arange(BS, dtype=torch.int32, device="cuda"),
    )


def _set_segment_state(batch_info, *, active):
    if active:
        lora_ranks = [MAX_RANK] * NUM_LORAS
        weight_indices = [1, 2, 3, 4]
        seg_indptr = [0, 2, 4, 6, BS]
    else:
        lora_ranks = [0] * NUM_LORAS
        weight_indices = [0]
        seg_indptr = [0, BS]

    num_segments = len(weight_indices)
    batch_info.lora_ranks.copy_(
        torch.tensor(lora_ranks, dtype=torch.int32, device="cuda")
    )
    batch_info.weight_indices.zero_()
    batch_info.weight_indices[:num_segments].copy_(
        torch.tensor(weight_indices, dtype=torch.int32, device="cuda")
    )
    batch_info.seg_indptr.fill_(seg_indptr[-1])
    batch_info.seg_indptr[: num_segments + 1].copy_(
        torch.tensor(seg_indptr, dtype=torch.int32, device="cuda")
    )
    batch_info.num_segments = num_segments


def _capture(call):
    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(warmup_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    return graph, output


def test_shrink_replay_uses_all_current_segments():
    """A one-segment graph must match eager shrink after replaying four adapters."""
    _chunked_lora_shrink_kernel._clear_cache()
    batch_info = _make_batch_info()
    inputs = torch.randn(BS, 64, dtype=torch.float16, device="cuda")
    weights = torch.randn(NUM_LORAS, MAX_RANK, 64, dtype=torch.float16, device="cuda")

    _set_segment_state(batch_info, active=True)
    expected = chunked_sgmv_lora_shrink_forward(
        inputs, weights, batch_info, num_slices=1
    ).clone()

    _set_segment_state(batch_info, active=False)
    graph, captured_output = _capture(
        lambda: chunked_sgmv_lora_shrink_forward(
            inputs, weights, batch_info, num_slices=1
        )
    )

    _set_segment_state(batch_info, active=True)
    captured_output.zero_()
    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(
        captured_output[:, :MAX_RANK],
        expected[:, :MAX_RANK],
        rtol=RTOL,
        atol=ATOL,
    )


def test_expand_replay_uses_all_current_segments():
    """A one-segment graph must match eager expand after replaying four adapters."""
    _chunked_lora_expand_kernel._clear_cache()
    batch_info = _make_batch_info()
    output_dim = 32
    inputs = torch.randn(BS, MAX_RANK, dtype=torch.float16, device="cuda")
    weights = torch.randn(
        NUM_LORAS, output_dim, MAX_RANK, dtype=torch.float16, device="cuda"
    )
    slice_offsets = torch.tensor([0, output_dim], dtype=torch.int32, device="cuda")
    base_output = torch.randn(BS, output_dim, dtype=torch.float16, device="cuda")
    graph_base_output = base_output.clone()

    _set_segment_state(batch_info, active=True)
    expected = chunked_sgmv_lora_expand_forward(
        inputs,
        weights,
        batch_info,
        slice_offsets,
        output_dim,
        base_output=base_output.clone(),
    ).clone()

    def run_graph():
        graph_base_output.copy_(base_output)
        return chunked_sgmv_lora_expand_forward(
            inputs,
            weights,
            batch_info,
            slice_offsets,
            output_dim,
            base_output=graph_base_output,
        )

    _set_segment_state(batch_info, active=False)
    graph, captured_output = _capture(run_graph)

    _set_segment_state(batch_info, active=True)
    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(captured_output, expected, rtol=RTOL, atol=ATOL)


def test_prepare_batch_neutralizes_static_tail_segments():
    """A smaller replay batch must not expose stale adapter metadata."""

    class MockForwardBatch:
        def __init__(self, batch_size):
            self.batch_size = batch_size
            self.forward_mode = ForwardMode.DECODE

    with get_context().override_server_args(max_lora_chunk_size=16) as server_args:
        backend = ChunkedSgmvLoRABackend(
            max_loras_per_batch=NUM_LORAS,
            device=torch.device("cuda"),
            server_args=server_args,
        )
        backend.init_decode_cuda_graph_batch_info(
            max_bs_in_cuda_graph=BS, num_tokens_per_req=1
        )
        lora_ranks = [MAX_RANK] * NUM_LORAS
        scalings = [1.0] * NUM_LORAS

        backend.prepare_lora_batch(
            forward_batch=MockForwardBatch(BS),
            weight_indices=[0, 1, 2, 3, 4, 0, 1, 2],
            lora_ranks=lora_ranks,
            scalings=scalings,
            use_cuda_graph=True,
        )
        backend.prepare_lora_batch(
            forward_batch=MockForwardBatch(2),
            weight_indices=[0, 0],
            lora_ranks=lora_ranks,
            scalings=scalings,
            use_cuda_graph=True,
        )
        torch.cuda.synchronize()

        assert backend.batch_info.num_segments == 1
        torch.testing.assert_close(
            backend.batch_info.weight_indices.cpu(),
            torch.tensor([0] * BS, dtype=torch.int32),
        )
        torch.testing.assert_close(
            backend.batch_info.seg_indptr.cpu(),
            torch.tensor([0, 2, 2, 2, 2, 2, 2, 2, 2], dtype=torch.int32),
        )


def test_segment_grid_size_covers_replays_with_smaller_chunks():
    """A 64-request graph launches 9 segment programs, enough for its worst replay."""

    class MockForwardBatch:
        forward_mode = ForwardMode.DECODE

        def __init__(self, batch_size):
            self.batch_size = batch_size

    with get_context().override_server_args(max_lora_chunk_size=32) as server_args:
        backend = ChunkedSgmvLoRABackend(
            max_loras_per_batch=NUM_LORAS,
            device=torch.device("cuda"),
            server_args=server_args,
        )
        backend.init_decode_cuda_graph_batch_info(
            max_bs_in_cuda_graph=64, num_tokens_per_req=1
        )

        def prepare(weight_indices):
            backend.prepare_lora_batch(
                forward_batch=MockForwardBatch(len(weight_indices)),
                weight_indices=weight_indices,
                lora_ranks=[MAX_RANK] * NUM_LORAS,
                scalings=[1.0] * NUM_LORAS,
                use_cuda_graph=True,
            )

        # Capture a 64-request graph: it uses 32-token chunks.
        prepare([0] * 64)
        grid = csgmv_segment_grid_size(backend.batch_info, num_tokens=64)

        # Replay 63 requests: they drop to 16-token chunks, and their adapter
        # groups of 17, 17, 17, 11 and 1 tokens need 2 + 2 + 2 + 1 + 1 segments.
        prepare([1, 2, 3] * 17 + [4] * 11 + [0])
        assert backend.batch_info.num_segments == 8
        assert grid == 9  # 64 // 16 + 5
        assert csgmv_segment_grid_size(backend.batch_info, num_tokens=4096) == 64


def test_absorbed_kv_b_replay_uses_all_current_segments():
    """A one-segment graph must match eager MLA Q/V updates for four adapters."""
    batch_info = _make_batch_info()
    num_heads = 2
    qk_nope_head_dim = 16
    v_head_dim = 16
    kv_lora_rank = 32
    full_k_per_head = qk_nope_head_dim + v_head_dim

    q_nope = torch.randn(
        BS, num_heads, qk_nope_head_dim, dtype=torch.float16, device="cuda"
    )
    attn_output = torch.randn(
        BS, num_heads, kv_lora_rank, dtype=torch.float16, device="cuda"
    )
    a_buf = torch.randn(
        NUM_LORAS, MAX_RANK, kv_lora_rank, dtype=torch.float16, device="cuda"
    )
    b_buf = torch.randn(
        NUM_LORAS,
        num_heads * full_k_per_head,
        MAX_RANK,
        dtype=torch.float16,
        device="cuda",
    )
    base_q = torch.randn(
        BS, num_heads, kv_lora_rank, dtype=torch.float16, device="cuda"
    )
    base_v = torch.randn(BS, num_heads, v_head_dim, dtype=torch.float16, device="cuda")
    graph_base_q = base_q.clone()
    graph_base_v = base_v.clone()

    def run_kv_b(base_q_output, base_v_output):
        q_lora_a = step_a_q_fwd(q_nope, b_buf, batch_info, full_k_per_head)
        q_output = step_b_q_fwd(q_lora_a, a_buf, batch_info, base_q_output)
        v_lora_a = step_a_v_fwd(attn_output, a_buf, batch_info)
        v_output = step_b_v_fwd(
            v_lora_a,
            b_buf,
            batch_info,
            base_v_output,
            qk_nope_head_dim,
            v_head_dim,
        )
        return q_output, v_output

    _set_segment_state(batch_info, active=True)
    expected_q, expected_v = run_kv_b(base_q.clone(), base_v.clone())
    expected_q = expected_q.clone()
    expected_v = expected_v.clone()

    def run_graph():
        graph_base_q.copy_(base_q)
        graph_base_v.copy_(base_v)
        return run_kv_b(graph_base_q, graph_base_v)

    _set_segment_state(batch_info, active=False)
    graph, (captured_q, captured_v) = _capture(run_graph)

    _set_segment_state(batch_info, active=True)
    graph.replay()
    torch.cuda.synchronize()

    torch.testing.assert_close(captured_q, expected_q, rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(captured_v, expected_v, rtol=RTOL, atol=ATOL)


def _set_mixed_segment_state(batch_info, *, active):
    _set_segment_state(batch_info, active=active)
    if active:
        batch_info.lora_ranks.copy_(
            torch.tensor([0, 8, 16, 32, 0], dtype=torch.int32, device="cuda")
        )
    batch_info.permutation.copy_(
        torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], dtype=torch.int32, device="cuda")
    )
    batch_info.scalings.copy_(torch.tensor([1.0, -0.7, 1.0, 1.5, 0.3], device="cuda"))


def test_split_k_compact_replay_uses_current_metadata():
    """Captured split-K and compact expand must follow inactive and active adapter updates."""
    torch.manual_seed(7)
    batch_info = _make_batch_info()
    _set_mixed_segment_state(batch_info, active=False)
    inputs = torch.randn(BS, 4096, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(NUM_LORAS, 96, 4096, device="cuda", dtype=torch.bfloat16) / 64
    b = torch.randn(
        NUM_LORAS, 194, 32, device="cuda", dtype=torch.bfloat16
    ) / math.sqrt(32)
    offsets_cpu = torch.tensor([0, 65, 65, 194], dtype=torch.int32)
    offsets_gpu = offsets_cpu.cuda()
    base = torch.randn(BS, 211, device="cuda", dtype=torch.bfloat16)

    def run():
        h = chunked_sgmv_lora_shrink_forward(inputs, a, batch_info, 3, split_k=8)
        output = base.clone()
        chunked_sgmv_lora_expand_forward(
            h, b, batch_info, offsets_gpu, 129, output[:, :194], offsets_cpu
        )
        return output

    split_kernel = shrink_module._chunked_lora_shrink_split_k_kernel
    with (
        envs.SGLANG_ENABLE_LORA_CSGMV_SPLIT_K.override(False),
        envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(False),
        patch.object(split_kernel, "run", wraps=split_kernel.run) as launches,
    ):
        graph, captured = _capture(run)
        assert launches.call_count == 4
        for active in (True, False, True):
            _set_mixed_segment_state(batch_info, active=active)
            expected = run()
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured, expected, rtol=0, atol=0)


# (rows - 1) * width = 2,147,516,416 > 2^31: the last physical row's offset wraps
# in int32 arithmetic. fp16 input or output of this shape is about 4.3 GB.
LARGE_ROWS, LARGE_WIDTH, LARGE_RANK = 65538, 32768, 16


def _large_single_token_batch_info():
    """One segment whose only logical token maps to the last physical row."""
    permutation = torch.zeros(LARGE_ROWS, dtype=torch.int32, device="cuda")
    permutation[0] = LARGE_ROWS - 1
    return LoRABatchInfo(
        use_cuda_graph=False,
        bs=1,
        num_segments=1,
        max_len=16,
        seg_indptr=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
        seg_lens=torch.tensor([1], dtype=torch.int32, device="cuda"),
        permutation=permutation,
        weight_indices=torch.tensor([0], dtype=torch.int32, device="cuda"),
        lora_ranks=torch.tensor([LARGE_RANK], dtype=torch.int32, device="cuda"),
        scalings=torch.ones(1, dtype=torch.float, device="cuda"),
    )


def _skip_without_free_gpu_memory():
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 10 * 2**30:
        pytest.skip("needs about 10 GB of free GPU memory")


@pytest.mark.parametrize("split_k", [None, 2])
def test_shrink_row_offset_past_int32(split_k):
    """The shrink kernels (plain and split-K) index x with the int32 permutation;
    a row past 2^31 elements must still be read at its real offset."""
    _skip_without_free_gpu_memory()
    x = torch.zeros(LARGE_ROWS, LARGE_WIDTH, dtype=torch.float16, device="cuda")
    x[-1] = 1
    weights = torch.full(
        (1, LARGE_RANK, LARGE_WIDTH), 1 / 1024, dtype=torch.float16, device="cuda"
    )
    out = chunked_sgmv_lora_shrink_forward(
        x, weights, _large_single_token_batch_info(), 1, split_k=split_k
    )
    torch.cuda.synchronize()
    assert (out[-1] == 32).all()


def test_expand_row_offset_past_int32():
    """The expand kernel writes into a base output past 2^31 elements."""
    _skip_without_free_gpu_memory()
    x = torch.zeros(LARGE_ROWS, LARGE_RANK, dtype=torch.float16, device="cuda")
    x[-1] = 1
    weights = torch.full(
        (1, LARGE_WIDTH, LARGE_RANK), 1 / LARGE_RANK, dtype=torch.float16, device="cuda"
    )
    slice_offsets = torch.tensor([0, LARGE_WIDTH], dtype=torch.int32, device="cuda")
    out = chunked_sgmv_lora_expand_forward(
        x, weights, _large_single_token_batch_info(), slice_offsets, LARGE_WIDTH, None
    )
    torch.cuda.synchronize()
    assert (out[-1] == 1).all()


def test_prepare_lora_batch_zero_sync_and_exact_metadata():
    """Decode-graph and eager-extend batch prep must issue no CUDA stream syncs
    and produce exact int32 permutation and segment metadata."""

    class MockForwardBatch:
        def __init__(self, batch_size, mode, extend_lens=None):
            self.batch_size = batch_size
            self.forward_mode = mode
            self.return_logprob = False
            if extend_lens is not None:
                self.extend_num_tokens = sum(extend_lens)
                self.extend_seq_lens_cpu = extend_lens
                self.extend_seq_lens = torch.tensor(extend_lens, dtype=torch.int32)

    lora_ranks = [8, 4, 8, 0, 8]
    scalings = [1.0, 0.5, 0.25, 0.0, 2.0]

    with get_context().override_server_args(max_lora_chunk_size=16) as server_args:
        dec_backend = ChunkedSgmvLoRABackend(
            max_loras_per_batch=NUM_LORAS,
            device=torch.device("cuda"),
            server_args=server_args,
        )
        dec_backend.init_decode_cuda_graph_batch_info(
            max_bs_in_cuda_graph=BS, num_tokens_per_req=1
        )
        dec_backend.validate_lora_targets(None, {"qkv_proj", "o_proj"})

        ext_backend = ChunkedSgmvLoRABackend(
            max_loras_per_batch=NUM_LORAS,
            device=torch.device("cuda"),
            server_args=server_args,
        )
        ext_backend.validate_lora_targets(None, {"qkv_proj", "o_proj"})

        dec_wi = [2, 0, 1, 2, 0, 1]
        ext_wi = [1, 0, 1]
        ext_lens = [3, 2, 4]

        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            dec_backend.prepare_lora_batch(
                forward_batch=MockForwardBatch(len(dec_wi), ForwardMode.DECODE),
                weight_indices=dec_wi,
                lora_ranks=lora_ranks,
                scalings=scalings,
                use_cuda_graph=True,
            )
            ext_backend.prepare_lora_batch(
                forward_batch=MockForwardBatch(
                    len(ext_wi), ForwardMode.EXTEND, ext_lens
                ),
                weight_indices=ext_wi,
                lora_ranks=lora_ranks,
                scalings=scalings,
                use_cuda_graph=False,
            )
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()

        dec_info = dec_backend.batch_info
        assert dec_info.permutation.dtype == torch.int32
        assert dec_info.lora_ranks[:NUM_LORAS].cpu().tolist() == lora_ranks
        torch.testing.assert_close(
            dec_info.scalings[:NUM_LORAS].cpu(),
            torch.tensor(scalings, dtype=torch.float),
        )
        assert dec_info.permutation[: len(dec_wi)].cpu().tolist() == [1, 4, 2, 5, 0, 3]
        assert dec_info.weight_indices[:3].cpu().tolist() == [0, 1, 2]
        assert dec_info.seg_indptr[:4].cpu().tolist() == [0, 2, 4, 6]
        assert dec_info.req_seg_indptr[: len(dec_wi) + 1].cpu().tolist() == list(
            range(len(dec_wi) + 1)
        )
        assert dec_info.req_weight_indices[: len(dec_wi)].cpu().tolist() == dec_wi

        ext_info = ext_backend.batch_info
        assert ext_info.permutation.dtype == torch.int32
        assert ext_info.permutation.cpu().tolist() == [3, 4, 0, 1, 2, 5, 6, 7, 8]
        assert ext_info.weight_indices.cpu().tolist() == [0, 1]
        assert ext_info.seg_indptr.cpu().tolist() == [0, 2, 9]
        assert ext_info.req_seg_indptr.cpu().tolist() == [0, 3, 5, 9]
        assert ext_info.req_weight_indices.cpu().tolist() == ext_wi


def test_validate_lora_targets_gates_lm_head_batch_info():
    """Skip lm_head batch metadata when no adapter targets lm_head."""
    with get_context().override_server_args(max_lora_chunk_size=16) as server_args:
        backend = ChunkedSgmvLoRABackend(
            max_loras_per_batch=NUM_LORAS,
            device=torch.device("cuda"),
            server_args=server_args,
        )
        assert backend.has_lm_head_lora is True
        backend.validate_lora_targets(None, {"qkv_proj"})
        assert backend.has_lm_head_lora is False

        class MockForwardBatch:
            batch_size = 2
            forward_mode = ForwardMode.DECODE
            return_logprob = True

        with patch.object(backend, "_prepare_lm_head_batch_info") as mock_lm:
            backend.prepare_lora_batch(
                forward_batch=MockForwardBatch(),
                weight_indices=[0, 1],
                lora_ranks=[8] * NUM_LORAS,
                scalings=[1.0] * NUM_LORAS,
                use_cuda_graph=False,
            )
            mock_lm.assert_not_called()
        assert backend.lm_head_batch_info is None
        assert backend.lm_head_pass_batch_infos is None

        backend.validate_lora_targets(None, {"qkv_proj", "lm_head"})
        assert backend.has_lm_head_lora is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
