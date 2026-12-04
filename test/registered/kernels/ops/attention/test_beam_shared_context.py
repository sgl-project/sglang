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
# ==============================================================================

"""Shared-prefix beam attention kernels against an FP32 reference."""

import itertools
import math
import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention.beam_shared_context import shared_context_attention
from sglang.kernels.ops.attention.beam_shared_context_split_kv import (
    partial_buffers,
    shared_context_attention_split_kv,
)
from sglang.kernels.ops.attention.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule_packed_decode,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

KERNELS = {
    "default": shared_context_attention,
    "split_kv": shared_context_attention_split_kv,
}
# Rows no kernel call may write: each bucket owns only its row_indices.
SENTINEL = 7.0


def _bucket(context_lens, decode_lens, *, beam_width, rows, slots, decode_capacity):
    """One width bucket at scattered K/V slots; decode capacity exceeds the decode lengths."""
    device = rows.device
    num_context = sum(context_lens)
    context_slots = slots[:num_context]
    decode_slots = slots[
        num_context : num_context + len(context_lens) * decode_capacity * beam_width
    ].view(len(context_lens), decode_capacity * beam_width)
    return SimpleNamespace(
        row_indices=rows.to(torch.int32),
        context_slots=context_slots,
        context_cu_seqlens=torch.tensor(
            [0, *itertools.accumulate(context_lens)], dtype=torch.int32, device=device
        ),
        decode_slots=decode_slots,
        decode_lens=torch.tensor(decode_lens, dtype=torch.int32, device=device),
        beam_width=beam_width,
    )


def _reference(q, k_buffer, v_buffer, bucket, softmax_scale, output):
    q_per_kv = q.shape[1] // k_buffer.shape[1]
    bounds = itertools.pairwise(bucket.context_cu_seqlens.tolist())
    for group, (start, end) in enumerate(bounds):
        rows = bucket.row_indices[group].long()
        decode_len = int(bucket.decode_lens[group])
        context = bucket.context_slots[start:end].long()
        decode = (
            bucket.decode_slots[group].view(-1, bucket.beam_width)[:decode_len].T.long()
        )
        query = q[rows].float()
        k_context = k_buffer[context].repeat_interleave(q_per_kv, dim=1).float()
        v_context = v_buffer[context].repeat_interleave(q_per_kv, dim=1).float()
        k_decode = k_buffer[decode].repeat_interleave(q_per_kv, dim=2).float()
        v_decode = v_buffer[decode].repeat_interleave(q_per_kv, dim=2).float()
        scores = torch.cat(
            (
                torch.einsum("bhd,lhd->bhl", query, k_context),
                torch.einsum("bhd,bthd->bht", query, k_decode),
            ),
            dim=-1,
        )
        probabilities = (scores * softmax_scale).softmax(dim=-1)
        num_context = context.numel()
        output[rows] = torch.einsum(
            "bhl,lhd->bhd", probabilities[..., :num_context], v_context
        ) + torch.einsum("bht,bthd->bhd", probabilities[..., num_context:], v_decode)


def _case(
    groups_per_width,
    *,
    q_heads=4,
    kv_heads=2,
    head_dim=64,
    decode_capacity=3,
    num_slots=1 << 14,
    unowned_rows=0,
):
    """Width buckets at shuffled rows of one Q, and their reference.

    `unowned_rows` rows of Q belong to no bucket and keep SENTINEL.
    """
    torch.manual_seed(0)
    device = torch.device("cuda")
    owned_rows = sum(w * len(c) for w, (c, _) in groups_per_width.items())
    num_rows = owned_rows + unowned_rows
    rows = torch.randperm(num_rows, device=device)[:owned_rows]
    slots = torch.randperm(num_slots, device=device).to(torch.int32)
    q = torch.randn(num_rows, q_heads, head_dim, dtype=torch.bfloat16, device=device)
    k_buffer = torch.randn(
        num_slots, kv_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    v_buffer = torch.randn_like(k_buffer)
    softmax_scale = 1.0 / math.sqrt(head_dim)
    buckets = []
    reference = torch.full(q.shape, SENTINEL, dtype=torch.float32, device=device)
    for beam_width, (context_lens, decode_lens) in groups_per_width.items():
        bucket_rows = beam_width * len(context_lens)
        width_rows, rows = rows.split((bucket_rows, rows.numel() - bucket_rows))
        bucket_slots = (
            sum(context_lens) + len(context_lens) * decode_capacity * beam_width
        )
        bucket_slot_ids, slots = slots.split(
            (bucket_slots, slots.numel() - bucket_slots)
        )
        bucket = _bucket(
            context_lens,
            decode_lens,
            beam_width=beam_width,
            rows=width_rows.view(len(context_lens), beam_width),
            slots=bucket_slot_ids,
            decode_capacity=decode_capacity,
        )
        _reference(q, k_buffer, v_buffer, bucket, softmax_scale, reference)
        buckets.append(bucket)
    return SimpleNamespace(
        q=q,
        k_buffer=k_buffer,
        v_buffer=v_buffer,
        buckets=buckets,
        softmax_scale=softmax_scale,
        reference=reference,
    )


def _run(kernel, case, *, poison_partials=False, **kwargs):
    output = torch.full_like(case.q, SENTINEL)
    for bucket in case.buckets:
        if poison_partials:
            for buffer in partial_buffers(case.q.device, 1, 1):
                buffer.fill_(float("nan"))
        kernel(
            case.q,
            case.k_buffer,
            case.v_buffer,
            bucket.row_indices,
            bucket.context_slots,
            bucket.context_cu_seqlens,
            bucket.decode_slots,
            bucket.decode_lens,
            output=output,
            softmax_scale=case.softmax_scale,
            **kwargs,
        )
    return output


class TestBeamSharedContextAttention(CustomTestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_qsa_full_context_head_layouts_match_reference(self):
        for q_heads in (16, 24):
            with self.subTest(q_heads=q_heads):
                case = _case(
                    {64: ([1024, 2048], [2, 3])},
                    q_heads=q_heads,
                    kv_heads=2,
                    head_dim=256,
                )
                actual = _run(shared_context_attention, case)
                torch.testing.assert_close(
                    actual.float(), case.reference, atol=3e-3, rtol=2e-2
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_ragged_mla_suffix_matches_independent_attention(self):
        torch.manual_seed(0)
        device = "cuda"
        width = 73
        q = torch.randn(2 * width, 4, 576, dtype=torch.bfloat16, device=device)
        k = torch.randn(503, 2, 576, dtype=q.dtype, device=device)
        v = k[:, :, :512]
        rows = torch.randperm(2 * width, device=device).reshape(2, width)
        slots = torch.randperm(k.shape[0], device=device, dtype=torch.int32)
        prompts = (slots[:65], slots[65:211])
        suffix = slots[211:].reshape(2, 2, width)
        out = shared_context_attention(
            q,
            k,
            v,
            rows,
            slots[:211],
            torch.tensor([0, 65, 211], dtype=torch.int32, device=device),
            suffix.reshape(2, -1),
            torch.tensor([1, 2], dtype=torch.int32, device=device),
            softmax_scale=q.shape[-1] ** -0.5,
        )

        expected = q.new_empty((2 * width, q.shape[1], v.shape[-1]))
        for group, (prompt, decode_len) in enumerate(zip(prompts, (1, 2), strict=True)):
            beam_slots = torch.cat(
                [prompt.expand(width, -1), suffix[group, :decode_len].T], dim=1
            ).long()
            query = q[rows[group]].unsqueeze(2).float()
            keys, values = (
                buf[beam_slots].transpose(1, 2).repeat_interleave(2, dim=1).float()
                for buf in (k, v)
            )
            expected[rows[group]] = (
                torch.nn.functional.scaled_dot_product_attention(query, keys, values)
                .squeeze(2)
                .to(q.dtype)
            )
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=5e-3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_wide_gdn_batch_matches_split_launch(self):
        torch.manual_seed(0)
        width, hv, k, v = 5120, 16, 16, 48
        state = torch.randn(width, hv, v, k, device="cuda")
        qkv = torch.randn(width, 8 * k + hv * v, device="cuda", dtype=torch.bfloat16)
        a, b = torch.randn(2, width, hv, device="cuda", dtype=qkv.dtype)
        a_log, dt_bias = torch.randn(2, hv, device="cuda")
        slots = torch.randperm(width, device="cuda")

        def decode(chunk_size):
            cache = state.clone()
            out = qkv.new_empty((width, 1, hv, v))
            for start in range(0, width, chunk_size):
                s = slice(start, start + chunk_size)
                fused_recurrent_gated_delta_rule_packed_decode(
                    qkv[s], a[s], b[s], a_log, dt_bias, k**-0.5, cache, out[s], slots[s]
                )
            return out, cache

        torch.testing.assert_close(decode(width), decode(width // 2), rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_relative_bias_preserves_paged_softmax_tiles(self):
        if torch.version.hip is not None or torch.cuda.get_device_capability() != (
            9,
            0,
        ):
            self.skipTest("Matches the Hopper paged relative-bias reduction order")
        from sglang.kernels.ops.attention.inkling2_decode_attention_sm90 import (
            decode_partials,
        )

        # Neither the window start nor the prompt/suffix boundary aligns to a tile.
        case = _case({64: ([259], [2])}, q_heads=8, kv_heads=8, head_dim=128)
        (bucket,) = case.buckets
        rows = bucket.row_indices.flatten().long()
        bias = case.q.new_empty((*case.q.shape[:2], 192)).normal_()
        output = torch.empty_like(case.q, dtype=torch.float32)
        maximum = output.new_empty(output.shape[:2])
        total = torch.empty_like(maximum)
        shared_context_attention(
            case.q,
            case.k_buffer,
            case.v_buffer,
            bucket.row_indices,
            bucket.context_slots,
            bucket.context_cu_seqlens,
            bucket.decode_slots,
            bucket.decode_lens,
            output=output,
            softmax_scale=case.softmax_scale,
            rel_bias=bias,
            window_left=198,
            softmax_partials=(maximum, total),
        )
        page_table = torch.cat(
            (
                bucket.context_slots.expand(64, -1),
                bucket.decode_slots.view(-1, 64)[:2].T,
            ),
            dim=1,
        )
        seq_lens = page_table.new_full((64,), page_table.shape[1])
        paged_out, paged_max, paged_sum = decode_partials(
            case.q[rows],
            case.k_buffer[:, None],
            case.v_buffer[:, None],
            page_table,
            seq_lens,
            bias[rows],
            case.softmax_scale,
            window_size_left=198,
        )
        for shared, paged in (
            (output, paged_out),
            (maximum, paged_max),
            (total, paged_sum),
        ):
            torch.testing.assert_close(shared[rows], paged[0, :, 0], atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_kernels_match_fp32_reference(self):
        """Each kernel writes only its buckets' rows. Split-KV also with empty
        splits, and with its kept partials poisoned: a launch must write every
        partial it reads."""
        case = _case(
            {
                256: ([700, 2048], [3, 1]),
                8: ([65, 1, 129], [1, 2, 3]),
                3: ([40], [2]),
            },
            q_heads=16,
            kv_heads=8,
            head_dim=128,
            unowned_rows=5,
        )
        variants = [("default", shared_context_attention, {})] + [
            (f"split_kv/{n}", shared_context_attention_split_kv, {"num_splits": n})
            for n in (None, 1, 8)
        ]
        for name, kernel, kwargs in variants:
            with self.subTest(kernel=name):
                # The first run sizes the kept partials that the second poisons.
                _run(kernel, case, **kwargs)
                output = _run(kernel, case, poison_partials=True, **kwargs)
                torch.testing.assert_close(
                    output.float(), case.reference, rtol=1e-2, atol=1e-2
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_kv_cache_past_2_31_elements(self):
        """KV offsets past 2^31 elements must not wrap (illegal memory access)."""
        if torch.cuda.mem_get_info()[0] < 6 << 30:
            self.skipTest("needs 6 GB of free GPU memory")
        device = torch.device("cuda")
        heads, kv_heads, head_dim, width, capacity = 4, 2, 64, 16, 3
        context_lens, decode_lens = [70, 300], [2, 1]
        first_slot = (1 << 31) // (kv_heads * head_dim) + 16
        num_used = sum(context_lens) + len(context_lens) * capacity * width
        torch.manual_seed(0)
        # One tensor serves as both K and V.
        kv = torch.empty(
            first_slot + num_used,
            kv_heads,
            head_dim,
            dtype=torch.bfloat16,
            device=device,
        )
        kv[first_slot:] = torch.randn(
            num_used, kv_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        rows = torch.randperm(len(context_lens) * width, device=device)
        bucket = _bucket(
            context_lens,
            decode_lens,
            beam_width=width,
            rows=rows.view(len(context_lens), width),
            slots=torch.arange(
                first_slot, first_slot + num_used, dtype=torch.int32, device=device
            ),
            decode_capacity=capacity,
        )
        q = torch.randn(
            rows.numel(), heads, head_dim, dtype=torch.bfloat16, device=device
        )
        scale = 1.0 / math.sqrt(head_dim)
        reference = torch.empty(q.shape, dtype=torch.float32, device=device)
        _reference(q, kv, kv, bucket, scale, reference)
        for name, kernel in KERNELS.items():
            with self.subTest(kernel=name):
                output = kernel(
                    q,
                    kv,
                    kv,
                    bucket.row_indices,
                    bucket.context_slots,
                    bucket.context_cu_seqlens,
                    bucket.decode_slots,
                    bucket.decode_lens,
                    softmax_scale=scale,
                )
                torch.testing.assert_close(
                    output.float(), reference, rtol=1e-2, atol=1e-2
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_graph_replay_refreshes_mixed_depths_and_row_mapping(self):
        torch.manual_seed(17)
        width, max_context, max_decode = 8, 80, 3
        with torch.device("cuda"):
            q = torch.randn((16, 4, 64), dtype=torch.bfloat16)
            k = torch.randn((256, 2, 64), dtype=torch.bfloat16)
            v = torch.randn_like(k)
            rows = torch.arange(16, dtype=torch.int32).view(2, width)
            slots = torch.arange(160, 208, dtype=torch.int32).view(2, 24)
            a = (
                rows,
                torch.arange(150, dtype=torch.int32),
                torch.tensor([0, 5, 150], dtype=torch.int32),
                slots[:, :16],
                torch.tensor([1, 2], dtype=torch.int32),
            )
            b = (
                rows.flip((0, 1)),
                torch.tensor([5, 4, 3], dtype=torch.int32),
                torch.tensor([0, 2, 3], dtype=torch.int32),
                slots.flip((1,)),
                torch.tensor([3, 1], dtype=torch.int32),
            )
            staged = (
                torch.empty_like(rows),
                torch.empty(2 * max_context, dtype=torch.int32),
                torch.empty(3, dtype=torch.int32),
                torch.empty((2, width * max_decode), dtype=torch.int32),
                torch.empty(2, dtype=torch.int32),
            )

        def stage(source):
            row_indices, context_slots, cu_seqlens, decode_slots, decode_lens = source
            staged[1].fill_(255)
            staged[3].fill_(255)
            staged[0].copy_(row_indices)
            staged[1][: context_slots.numel()].copy_(context_slots)
            staged[2].copy_(cu_seqlens)
            staged[3][:, : decode_slots.shape[1]].copy_(decode_slots)
            staged[4].copy_(decode_lens)

        for name, kernel in KERNELS.items():
            with self.subTest(kernel=name):
                stage(a)
                kernel(q, k, v, *staged, softmax_scale=0.125)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = kernel(q, k, v, *staged, softmax_scale=0.125)
                for source in (a, b, a):
                    stage(source)
                    graph.replay()
                    expected = shared_context_attention(
                        q, k, v, *source, softmax_scale=0.125
                    )
                    torch.cuda.synchronize()
                    torch.testing.assert_close(
                        output.float(), expected.float(), rtol=1e-2, atol=1e-2
                    )


if __name__ == "__main__":
    unittest.main()
