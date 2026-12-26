"""CPU unit test for the decode-context-parallel (DCP) per-rank KV-length math.

Pins ``get_dcp_lens`` (the single, superset implementation in
``layers/dcp/layout.py``) to a brute-force owner-count reference, and proves
it is bit-identical to the legacy in-place formula that
``update_local_kv_lens_for_dcp`` used before it was collapsed into a wrapper:

    floor((len - rank - 1) / N) + 1   ==   len // N + (rank < len % N)   (len >= 0)

Also pins the request-ordered prefix/extend rows that
``all_gather_kv_cache_for_mha_extend`` returns after a simulated DCP all-gather.

Usage:
    python -m pytest test_dcp_layout_unit.py -v
    python test_dcp_layout_unit.py
"""

import itertools
import math
import unittest
from types import SimpleNamespace

import torch

from sglang.srt import runtime_context as rc
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.layers.dcp import all_gather_kv_cache_for_mha_extend
from sglang.srt.layers.dcp.comm import cp_lse_ag_out_rs_mha
from sglang.srt.layers.dcp.layout import (
    filter_dcp_local_chunk_kv_indices,
    get_dcp_lens,
)
from sglang.srt.layers.linear import QKVParallelLinear, ReplicatedParallelGroup
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

DCP_SIZES = [1, 2, 3, 4, 8]
LENS = list(range(0, 41))
STARTS = [0, 1, 2, 5, 7, 13, 31]


def _owner_count(length: int, n: int, rank: int, start: int) -> int:
    """Ground truth: # of absolute positions p in [start, start+length) with p % n == rank."""
    return sum(1 for p in range(start, start + length) if p % n == rank)


class TestFilterDcpLocalChunkKvIndices(CustomTestCase):
    PAGE = 64

    def _build_chunk(self, starts, lens, dcp_size, seed=0):
        g = torch.Generator().manual_seed(seed)
        widened = self.PAGE * dcp_size
        runs = []
        for start, length in zip(starts, lens):
            if length == 0:
                runs.append(torch.empty(0, dtype=torch.int64))
                continue
            pos = torch.arange(start, start + length)
            page_of = pos // widened
            bases = (
                torch.randint(0, 64, (int(page_of.max()) + 1,), generator=g) * widened
            )
            runs.append(bases[page_of] + pos % widened)
        return torch.cat(runs) if runs else torch.empty(0, dtype=torch.int64)

    def _owner_rule(self, kv, dcp_size, dcp_rank):
        # Selection only: the filters leave ids WIDENED and the collapse now
        # happens once, in RunnerIds.translate_dcp_read_ids.
        return kv[kv % dcp_size == dcp_rank]

    def _run(self, starts, lens, dcp_size, dcp_rank, seed=0):
        kv = self._build_chunk(starts, lens, dcp_size, seed)
        with rc.get_parallel().override(
            dcp_enabled=dcp_size > 1, dcp_size=dcp_size, dcp_rank=dcp_rank
        ):
            got = filter_dcp_local_chunk_kv_indices(
                kv, torch.tensor(starts), torch.tensor(lens)
            )
        return kv, got

    def test_matches_owner_rule_on_unaligned_runs(self):
        cases = [
            ([0], [1]),
            ([0, 0], [2048, 2048]),
            ([8192], [3]),
            ([5, 13, 31], [7, 0, 19]),
            ([1365, 1365, 1365], [1365, 1365, 1365]),
            ([43690, 43690], [43690, 17]),
            ([7, 7, 7, 7, 7], [11, 13, 0, 1, 40]),
        ]
        for dcp_size in [2, 3, 4, 8]:
            for dcp_rank in range(dcp_size):
                for i, (starts, lens) in enumerate(cases):
                    kv, got = self._run(starts, lens, dcp_size, dcp_rank, seed=i)
                    torch.testing.assert_close(
                        got,
                        self._owner_rule(kv, dcp_size, dcp_rank),
                        msg=f"size={dcp_size} rank={dcp_rank} "
                        f"starts={starts} lens={lens}",
                    )

    def test_row_count_matches_get_dcp_lens(self):
        starts, lens = [1365, 2730, 0], [1365, 900, 37]
        for dcp_size in [2, 3, 4, 8]:
            for dcp_rank in range(dcp_size):
                _, got = self._run(starts, lens, dcp_size, dcp_rank)
                expected = get_dcp_lens(
                    torch.tensor(lens), dcp_size, dcp_rank, start=torch.tensor(starts)
                )
                self.assertEqual(
                    got.numel(),
                    int(expected.sum()),
                    f"size={dcp_size} rank={dcp_rank}",
                )

    def test_second_chunk_at_batch_three(self):
        starts, lens = [2730, 2730, 2730], [1365, 1365, 1365]
        for dcp_rank in range(8):
            kv, got = self._run(starts, lens, 8, dcp_rank)
            torch.testing.assert_close(got, self._owner_rule(kv, 8, dcp_rank))
            naive = kv[dcp_rank::8] // 8
            self.assertNotEqual(
                got.numel(),
                naive.numel(),
                f"rank={dcp_rank}: phase-free stride happens to match here, "
                f"so this case no longer guards the phase term",
            )


def _expected_interleave(prefix_rows, extend_rows, prefix_lens, extend_lens):
    """Request i's prefix rows, then its extend rows; padded extend rows dropped."""
    out, p, e = [], 0, 0
    for prefix_len, extend_len in zip(prefix_lens, extend_lens):
        out += [prefix_rows[p : p + prefix_len], extend_rows[e : e + extend_len]]
        p, e = p + prefix_len, e + extend_len
    return torch.cat(out)


class _GatherOnLastRankGroup:
    """DCP group for ranks run in order 0..N-1; only the last rank's gather is complete."""

    def __init__(self, world_size):
        self.world_size = world_size
        self.sent = []

    def all_gather_into_tensor(self, out, inp):
        self.sent.append(inp.clone())
        if len(self.sent) == self.world_size:
            out.copy_(torch.cat(self.sent))


def _dcp_local_rows(prefix_lens, dcp_size, rank):
    """Global prefix rows that `rank` stores: request positions p with p % dcp_size == rank."""
    starts = itertools.accumulate(prefix_lens, initial=0)
    rows = [
        s + p for s, n in zip(starts, prefix_lens) for p in range(rank, n, dcp_size)
    ]
    return torch.tensor(rows, dtype=torch.int64)


class TestAllGatherKvCacheForMhaExtend(CustomTestCase):
    KV_LORA, ROPE = 4, 2

    def test_rows_are_request_ordered_prefix_then_extend(self):
        """After the DCP prefix all-gather, rows are request-ordered [prefix_i, extend_i];
        trailing padded extend rows are dropped."""
        cases = [
            ([4, 0, 9], [2, 5, 1], 3),
            ([0, 6, 0, 3], [1, 1, 4, 2], 0),
        ]
        for (prefix_lens, extend_lens, pad), dcp_size in itertools.product(
            cases, (2, 4)
        ):
            num_prefix, num_extend = sum(prefix_lens), sum(extend_lens) + pad
            # Distinct row values so any misplaced row shows up as a mismatch.
            kv_buf = torch.arange(num_prefix * self.KV_LORA, dtype=torch.float32)
            kv_buf = kv_buf.view(num_prefix, 1, self.KV_LORA)
            pe_buf = -torch.arange(num_prefix * self.ROPE, dtype=torch.float32)
            pe_buf = pe_buf.view(num_prefix, 1, self.ROPE) - 1
            kv_a = 1000 + torch.arange(num_extend * self.KV_LORA, dtype=torch.float32)
            kv_a = kv_a.view(num_extend, self.KV_LORA)
            k_pe = -1000 - torch.arange(num_extend * self.ROPE, dtype=torch.float32)
            k_pe = k_pe.view(num_extend, 1, self.ROPE)
            layer_kv = SimpleNamespace(
                read_mla=lambda _layer, loc, dst_dtype: (kv_buf[loc], pe_buf[loc])
            )
            pool = SimpleNamespace(
                layer_router=SimpleNamespace(read=lambda _layer_id: layer_kv)
            )
            group = _GatherOnLastRankGroup(dcp_size)
            for rank in range(dcp_size):
                with rc.get_parallel().override(
                    dcp_enabled=True,
                    dcp_size=dcp_size,
                    dcp_rank=rank,
                    dcp_group=group,
                ):
                    got_kv_a, got_k_pe = all_gather_kv_cache_for_mha_extend(
                        token_to_kv_pool=pool,
                        attn_mqa=SimpleNamespace(layer_id=0),
                        dcp_local_prefix_kv_indices=_dcp_local_rows(
                            prefix_lens=prefix_lens, dcp_size=dcp_size, rank=rank
                        ),
                        extend_prefix_lens_cpu=prefix_lens,
                        extend_seq_lens_cpu=extend_lens,
                        kv_a=kv_a,
                        k_pe=k_pe,
                    )
            # got_* now holds the last rank's output, the one built from the full gather.
            want_kv_a = _expected_interleave(
                prefix_rows=kv_buf.squeeze(1),
                extend_rows=kv_a,
                prefix_lens=prefix_lens,
                extend_lens=extend_lens,
            )
            want_k_pe = _expected_interleave(
                prefix_rows=pe_buf,
                extend_rows=k_pe,
                prefix_lens=prefix_lens,
                extend_lens=extend_lens,
            )
            msg = f"{prefix_lens=} {extend_lens=} {pad=} {dcp_size=}"
            self.assertTrue(torch.equal(got_kv_a, want_kv_a), msg)
            self.assertTrue(torch.equal(got_k_pe, want_k_pe), msg)


class TestGetDcpLens(CustomTestCase):
    def test_mha_merge_supports_base2_lse(self):
        rank_lses = [
            torch.tensor([[1.0, 3.0]], dtype=torch.float32),
            torch.tensor([[2.0, 1.0]], dtype=torch.float32),
        ]
        rank_outs = [
            torch.tensor([[[2.0], [5.0]]], dtype=torch.float32),
            torch.tensor([[[8.0], [1.0]]], dtype=torch.float32),
        ]
        global_lse = torch.logsumexp(
            torch.stack(rank_lses) * math.log(2.0), dim=0
        ) * math.log2(math.e)
        weights = [torch.exp2(lse - global_lse) for lse in rank_lses]

        class FakeGroup:
            world_size = 2
            rank_in_group = 0

            def all_gather(self, tensor, dim):
                self.assert_tensor = tensor
                return torch.cat(rank_lses, dim=dim)

            def all_reduce(self, tensor):
                return tensor + rank_outs[1] * weights[1].unsqueeze(-1)

        merged_out, merged_lse = cp_lse_ag_out_rs_mha(
            rank_outs[0].clone(),
            rank_lses[0],
            FakeGroup(),
            return_lse=True,
            is_lse_base_on_e=False,
        )
        expected_out = sum(
            out * weight.unsqueeze(-1) for out, weight in zip(rank_outs, weights)
        )
        torch.testing.assert_close(merged_out, expected_out[:, :1])
        torch.testing.assert_close(merged_lse, global_lse[:, :1])

    def test_start_none_matches_owner_count(self):
        for n in DCP_SIZES:
            for rank in range(n):
                lens = torch.tensor(LENS, dtype=torch.int32)
                got = get_dcp_lens(lens, n, rank)
                expected = torch.tensor(
                    [_owner_count(L, n, rank, 0) for L in LENS], dtype=torch.int32
                )
                self.assertTrue(
                    torch.equal(got.to(torch.int32), expected),
                    f"start=None mismatch at n={n}, rank={rank}: {got.tolist()} != {expected.tolist()}",
                )

    def test_start_tensor_matches_owner_count(self):
        for n in DCP_SIZES:
            for rank in range(n):
                for start in STARTS:
                    lens = torch.tensor(LENS, dtype=torch.int64)
                    start_t = torch.full_like(lens, start)
                    got = get_dcp_lens(lens, n, rank, start=start_t)
                    expected = torch.tensor(
                        [_owner_count(L, n, rank, start) for L in LENS],
                        dtype=torch.int64,
                    )
                    self.assertTrue(
                        torch.equal(got.to(torch.int64), expected),
                        f"start={start} mismatch at n={n}, rank={rank}: "
                        f"{got.tolist()} != {expected.tolist()}",
                    )

    def test_gqa_current_chunk_selects_kv_for_the_global_dcp_head_layout(self):
        """A local Q shard must not restart GQA mapping at KV head zero."""

        class FakeDcpGroup:
            world_size = 4
            rank_in_group = 1

            def __init__(self):
                self.all_gather_calls = 0

            def all_gather(self, tensor, dim):
                self.all_gather_calls += 1
                return torch.cat([tensor] * self.world_size, dim=dim)

            def all_reduce(self, tensor):
                return tensor * self.world_size

        group = FakeDcpGroup()
        backend = TritonAttnBackend.__new__(TritonAttnBackend)
        backend.forward_metadata = SimpleNamespace(
            custom_mask=None,
            kv_indptr=torch.zeros(2, dtype=torch.int32),
            kv_indices=torch.empty(0, dtype=torch.int64),
            max_extend_len=1,
            qo_indptr=torch.tensor([0, 1], dtype=torch.int64),
        )
        layer_kv = SimpleNamespace(
            key=lambda: torch.empty(0), value=lambda: torch.empty(0)
        )
        backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(read=lambda _layer_id: layer_kv)
        )

        kernel_q_shapes = []
        kernel_k = []
        prefix = []

        def fake_extend_attention(q, k, v, out, *_args, lse_extend, **kwargs):
            if kwargs.get("skip_extend"):
                prefix.append((q.shape, k.shape, v.shape))
            kernel_q_shapes.append(q.shape)
            kernel_k.append(k.clone())
            out.copy_(q.float())
            lse_extend.zero_()

        backend.extend_attention_fwd = fake_extend_attention
        layer = SimpleNamespace(
            sliding_window_size=-1,
            tp_q_head_num=2,
            tp_k_head_num=2,
            qk_head_dim=2,
            v_head_dim=2,
            k_scale=None,
            v_scale=None,
            layer_id=0,
            scaling=1.0,
            xai_temperature_len=-1,
        )
        q = torch.arange(4, dtype=torch.bfloat16).view(1, 4)
        k = torch.tensor([[[0.0, 1.0], [10.0, 11.0]]])

        def forward():
            return backend._forward_extend_dcp(
                q=q,
                k=k,
                v=k.clone(),
                layer=layer,
                forward_batch=SimpleNamespace(),
                causal=True,
                logits_soft_cap=0.0,
                sinks=None,
            )

        with rc.get_parallel().override(dcp_group=group):
            out = forward()

        self.assertEqual(group.all_gather_calls, 0)
        self.assertEqual(kernel_q_shapes, [torch.Size([1, 2, 2])])
        # In TP4/DCP4 with two KV heads, ranks 0 and 1 both belong to KV head 0.
        self.assertTrue(torch.equal(kernel_k[0], k[:, 0:1]))
        self.assertTrue(torch.equal(out, q))

        # Prefix attention needs both KV heads for the gathered queries.
        backend.forward_metadata.kv_indptr = torch.tensor([0, 1], dtype=torch.int32)
        backend.forward_metadata.kv_indices = torch.tensor([0], dtype=torch.int64)
        with rc.get_parallel().override(dcp_group=group):
            forward()
        self.assertEqual(prefix, [((1, 8, 2), (0, 2, 2), (0, 2, 2))])

    def test_dense_q_indptr_matches_the_arange_it_replaces(self):
        from sglang.srt.layers.attention.trtllm_mla_backend import TRTLLMMLABackend

        max_bs = 16
        for num_draft_tokens in (1, 2, 8):
            backend = object.__new__(TRTLLMMLABackend)
            backend.q_indptr_decode = torch.arange(0, max_bs + 1, dtype=torch.int32)
            backend.num_draft_tokens = num_draft_tokens
            backend.dense_q_indptr_verify = backend.q_indptr_decode * num_draft_tokens
            # Equal hits the precomputed buffer, +1 hits the fallback.
            for draft_token_num in (num_draft_tokens, num_draft_tokens + 1):
                for bs in (1, 3, max_bs):
                    with self.subTest(
                        num_draft_tokens=num_draft_tokens,
                        draft_token_num=draft_token_num,
                        bs=bs,
                    ):
                        got = backend._dense_q_indptr(bs, draft_token_num)
                        expected = torch.arange(
                            0,
                            (bs + 1) * draft_token_num,
                            draft_token_num,
                            dtype=torch.int32,
                        )
                        self.assertEqual(got.dtype, torch.int32)
                        self.assertTrue(
                            torch.equal(got, expected),
                            f"{got.tolist()} != {expected.tolist()}",
                        )

    @staticmethod
    def _kv_head_config(*, is_draft_model: bool):
        model_config = ModelConfig.__new__(ModelConfig)
        model_config.hf_config = SimpleNamespace(model_type="qwen3_5_text")
        model_config.hf_text_config = SimpleNamespace(num_key_value_heads=8)
        model_config.is_draft_model = is_draft_model
        return model_config

    def test_a_draft_keeps_kv_heads_tp_sharded_under_dcp(self):
        """The draft pool must match what a TP-sharded draft builds; sizing it
        with the target's dcp_size over-allocates by that factor."""
        model_config = self._kv_head_config(is_draft_model=True)

        self.assertEqual(model_config.get_num_kv_heads(16, dcp_size=4), 1)
        self.assertEqual(model_config.get_num_kv_heads(16), 1)

    def test_gqa_qkv_loader_replicates_kv_within_dcp_group(self):
        hidden_size = 4
        head_size = 2
        q_weight = torch.arange(64, dtype=torch.float32).view(16, hidden_size)
        k_weight = torch.arange(16, dtype=torch.float32).view(4, hidden_size) + 100
        v_weight = torch.arange(16, dtype=torch.float32).view(4, hidden_size) + 200

        for tp_rank in range(4):
            group = SimpleNamespace(rank_in_group=tp_rank, world_size=4)
            with rc.get_parallel().override(
                tp_group=group,
                attn_tp_group=group,
                tp_size=4,
                tp_rank=tp_rank,
                attn_tp_rank=tp_rank,
                moe_tp_rank=tp_rank,
                attn_dp_rank=0,
                attn_cp_rank=0,
                moe_dp_rank=0,
                moe_ep_rank=0,
                dcp_rank=tp_rank % 2,
                **rc.derive_parallel_widths(
                    tp_size=4,
                    attn_cp_size=1,
                    attn_dp_size=1,
                    moe_ep_size=1,
                    moe_dp_size=1,
                    dcp_size=2,
                    dcp_enabled=True,
                ),
            ):
                layer = QKVParallelLinear(
                    hidden_size=hidden_size,
                    head_size=head_size,
                    total_num_heads=8,
                    total_num_kv_heads=2,
                    bias=False,
                    params_dtype=torch.float32,
                    parallel_group="attn_tp",
                    kv_parallel_group=ReplicatedParallelGroup("attn_tp", 2),
                )
            layer.weight_loader(layer.weight, q_weight, "q")
            layer.weight_loader(layer.weight, k_weight, "k")
            layer.weight_loader(layer.weight, v_weight, "v")

            q, k, v = layer.weight.split([4, 2, 2], dim=0)
            kv_start = (tp_rank // 2) * 2
            self.assertTrue(torch.equal(q, q_weight[tp_rank * 4 : (tp_rank + 1) * 4]))
            self.assertTrue(torch.equal(k, k_weight[kv_start : kv_start + 2]))
            self.assertTrue(torch.equal(v, v_weight[kv_start : kv_start + 2]))

    def test_live_cell_and_page_ownership_formulas(self):
        dcp_size = 4
        physical_page_size = 64
        ragged_lengths = (0, 1, 2, 3, 4, 63, 64, 65, 255, 256, 257, 515)

        per_rank_counts = []
        for rank in range(dcp_size):
            expected_counts = [
                length // dcp_size + int(rank < length % dcp_size)
                for length in ragged_lengths
            ]
            actual_counts = [
                _owner_count(length, dcp_size, rank, 0) for length in ragged_lengths
            ]
            self.assertEqual(actual_counts, expected_counts)
            per_rank_counts.append(sum(actual_counts))

            allocated_pages = [
                math.ceil(length / (physical_page_size * dcp_size))
                for length in ragged_lengths
            ]
            active_pages = [
                math.ceil(count / physical_page_size) for count in actual_counts
            ]
            self.assertTrue(
                all(
                    active <= allocated
                    for active, allocated in zip(active_pages, allocated_pages)
                )
            )
            self.assertTrue(
                all(
                    allocated - active <= 1
                    for active, allocated in zip(active_pages, allocated_pages)
                )
            )

        self.assertEqual(sum(per_rank_counts), sum(ragged_lengths))

        aligned_lengths = (256, 512, 768, 1024)
        full_replica_cells = sum(aligned_lengths)
        full_replica_pages = sum(
            length // physical_page_size for length in aligned_lengths
        )
        for rank in range(dcp_size):
            local_cells = sum(
                _owner_count(length, dcp_size, rank, 0) for length in aligned_lengths
            )
            local_pages = sum(
                math.ceil(_owner_count(length, dcp_size, rank, 0) / physical_page_size)
                for length in aligned_lengths
            )
            self.assertEqual(local_cells * dcp_size, full_replica_cells)
            self.assertEqual(local_pages * dcp_size, full_replica_pages)


if __name__ == "__main__":
    unittest.main()
