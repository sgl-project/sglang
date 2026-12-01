"""CPU unit test for the DSA token shard plan.

Pins ``plan_dsa_token_shard`` (``layers/attention/dsa/dsa_token_shard_layout.py``),
which cuts an extend batch's tokens across the attention-TP group. The cut is by
position, not by request, so a request can straddle a slice boundary and each
rank's per-request query and key lengths have to be recomputed against its slice.

That recomputation is clamp arithmetic, and getting it wrong is silent: the
operator is handed a span that is merely different rather than invalid. So the
test does not check the clamps. It rebuilds the answer the slow way -- walk every
token, assign it to a rank, read the counts off -- and requires the two to agree
on every small batch.

The collective pair ``dsa_token_shard_redistribute_heads`` /
``dsa_token_shard_restore_tokens`` cannot run a real process group on CPU CI,
so the exchange is scripted: the test precomputes every rank's send buffer,
the fake group asserts the call under test built exactly that send, and the
recv is the deterministic all-to-all of the expected sends. That still guards
the reshape/permute math, the head order, the pad handling and the NaN
zeroing -- the places a silent-wrong-rows bug would live.

Usage:
    python -m pytest test_dsa_token_shard_plan.py -v
    python test_dsa_token_shard_plan.py
"""

import importlib
import importlib.machinery
import itertools
import sys
import types
import unittest
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dcp_extend_gather import (
    NPUDecodeContextParallelMetadata,
)
from sglang.srt.layers.attention.dsa.dsa_token_shard import (
    _build_dsa_token_shard_plan,
    _validate_dsa_cp_token_sharded,
    dsa_cp_gather_token_rows,
    dsa_token_shard_cumulative_query_lens,
    dsa_token_shard_key_lens,
    dsa_token_shard_redistribute_heads,
    dsa_token_shard_restore_tokens,
    dsa_token_shard_slice,
    select_dsa_cp_token_sharded,
)
from sglang.srt.layers.attention.dsa.dsa_token_shard_layout import (
    cumulative,
    plan_dsa_token_shard,
)
from sglang.srt.layers.layer_boundary.ops import slice_dcp_token_residual
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import SpawnRanks, get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _brute(extend_seq_lens, seq_lens, tp_size, tp_rank):
    """Per-request (query_len, key_len) for one rank, walked token by token."""
    num_tokens = sum(extend_seq_lens)
    rows = -(-num_tokens // tp_size)
    lo, hi = tp_rank * rows, tp_rank * rows + rows

    query_lens, key_lens = [], []
    start = 0
    for n, seq_len in zip(extend_seq_lens, seq_lens):
        end = start + n
        # Tokens of this request inside [lo, hi), padding included -- padding
        # always falls past the last request, so it never lands here.
        q = max(0, min(end, hi) - max(start, lo))
        query_lens.append(q)
        if q == 0:
            key_lens.append(0)
        else:
            # The slice's last token of this request is at global position
            # min(end, hi) - 1, i.e. min(end, hi) - start tokens into the
            # request. It sees the prefix plus those.
            prefix = seq_len - n
            key_lens.append(max(0, prefix + (min(end, hi) - start)))
        start = end
    return query_lens, key_lens


class TestDsaTokenShardPlan(CustomTestCase):
    def _check(self, extend_seq_lens, seq_lens, tp_size, label=""):
        num_tokens = sum(extend_seq_lens)
        rows = -(-num_tokens // tp_size)
        covered = [0] * num_tokens

        for rank in range(tp_size):
            plan = plan_dsa_token_shard(extend_seq_lens, seq_lens, tp_size, rank)
            want_q, want_k = _brute(extend_seq_lens, seq_lens, tp_size, rank)

            self.assertEqual(plan.query_lens, want_q, f"{label} rank={rank} query")
            self.assertEqual(plan.key_lens, want_k, f"{label} rank={rank} key")
            self.assertEqual(plan.rows, rows, f"{label} rank={rank} rows")
            self.assertEqual(plan.num_tokens_pad, rows * tp_size, label)
            # A rank is handed `rows` query rows; describing more than that
            # would run the operator off the end of the tensor.
            self.assertLessEqual(sum(plan.query_lens), plan.rows, label)

            for pos in range(
                plan.local_start, min(plan.local_end_with_pad, num_tokens)
            ):
                covered[pos] += 1

        # Every real token computed exactly once across the group. A token
        # covered twice is wasted work; a token covered zero times is missing
        # output that nothing downstream will notice.
        self.assertTrue(all(c == 1 for c in covered), f"{label} partition")

    def test_every_small_batch_exhaustively(self):
        # 1-3 requests, 0-6 tokens each, tp 1-5. Off-by-ones live here.
        for nreq in (1, 2, 3):
            for lens in itertools.product(range(7), repeat=nreq):
                if sum(lens) == 0:
                    continue
                seqs = [n + 10 * (i + 1) for i, n in enumerate(lens)]
                for tp in (1, 2, 3, 4, 5):
                    self._check(list(lens), seqs, tp, f"{lens} tp{tp}")

    def test_mismatched_metadata_raises_rather_than_guesses(self):
        with self.assertRaises(AssertionError):
            plan_dsa_token_shard([5, 9], [105], 4, 0)
        with self.assertRaises(AssertionError):
            plan_dsa_token_shard([5], [105], 4, 4)

    def test_key_lens_are_absolute_not_a_prefix_sum(self):
        # rank 0 of tp=2, requests [5, 9] against seq [105, 214].
        # The frontier is [105, 207]. A prefix sum would be [105, 312].
        plan = plan_dsa_token_shard([5, 9], [105, 214], 2, 0)
        self.assertEqual(plan.key_lens, [105, 207])
        forward_batch = types.SimpleNamespace()
        self.assertEqual(
            dsa_token_shard_key_lens(forward_batch, plan, torch.device("cpu")).tolist(),
            [105, 207],
        )


class TestTokenShardUnderDcp(CustomTestCase):
    """A DCP extend that gathers the query expects every token's head-sharded
    row, so a token slice would be merged wrong; one that gathers the KV (the
    NPU metadata carries a gather plan) leaves the query free to shard. The
    gathered KV's lengths are cumulative, so several requests shard only
    crop-free, when every prefix reaches index_topk."""

    def _plan(self, dcp_enabled, metadata=None, num_requests=1):
        batch = types.SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=[16384] * num_requests,
            extend_prefix_lens_cpu=[0] * num_requests,
            input_ids=torch.zeros(16384 * num_requests, dtype=torch.int64),
            attn_cp_metadata=None,
            attn_dcp_metadata=metadata,
        )
        with get_parallel().override(
            attn_tp_size=16, attn_tp_rank=3, dcp_enabled=dcp_enabled
        ):
            return _build_dsa_token_shard_plan(batch)

    def test_planned_without_dcp(self):
        self.assertIsNotNone(self._plan(dcp_enabled=False))

    def test_refused_when_dcp_gathers_the_query(self):
        self.assertIsNone(self._plan(dcp_enabled=True))

    def test_refused_when_the_extend_gathers_nothing(self):
        # Target verify carries the metadata without a gather plan; the plan
        # field, not the metadata's presence, is what admits the shard.
        self.assertIsNone(
            self._plan(dcp_enabled=True, metadata=NPUDecodeContextParallelMetadata())
        )

    def test_planned_when_dcp_gathers_the_kv(self):
        # A single request keeps the causal crop and shortens its key length
        # to this rank's last attended token.
        metadata = NPUDecodeContextParallelMetadata(extend_gather_plan=object())
        self.assertIsNotNone(self._plan(dcp_enabled=True, metadata=metadata))

    def test_multi_request_needs_the_extend_crop_free(self):
        # Without the crop, shortened cumulative lengths would move the next
        # request's start; with it, full lengths stay causal.
        crop_free = NPUDecodeContextParallelMetadata(
            extend_gather_plan=object(), extend_crop_free=True
        )
        self.assertIsNotNone(
            self._plan(dcp_enabled=True, metadata=crop_free, num_requests=2)
        )
        cropped = NPUDecodeContextParallelMetadata(extend_gather_plan=object())
        self.assertIsNone(
            self._plan(dcp_enabled=True, metadata=cropped, num_requests=2)
        )

    def test_opt_in_selects_rebuild_for_gathered_dcp_extend(self):
        # Plan admission alone is not enough: this selector stamps the metadata
        # flag that switches the residual stream to reduce-scatter.
        metadata = NPUDecodeContextParallelMetadata(extend_gather_plan=object())
        batch = types.SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=[16384],
            extend_prefix_lens_cpu=[0],
            input_ids=torch.zeros(16384, dtype=torch.int64),
            attn_cp_metadata=None,
            attn_dcp_metadata=metadata,
        )
        with (
            envs.SGLANG_NPU_ENABLE_DSA_CP_TOKEN_SHARDED.override(True),
            get_parallel().override(attn_tp_size=16, attn_tp_rank=3, dcp_enabled=True),
            mock.patch(
                "sglang.srt.layers.logits_processor.extend_reads_input_logprobs",
                return_value=False,
            ),
            mock.patch(
                "sglang.srt.model_executor.runner.get_is_capture_mode",
                return_value=False,
            ),
        ):
            self.assertTrue(select_dsa_cp_token_sharded(batch))


class TestDcpTokenShardValidation(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", device="cpu", tp_size=2),
            role="test",
            ranks=SpawnRanks(world_rank=0),
        )

    def test_expert_parallel_is_refused(self):
        # The rebuilt MoE exit reduce-scatters over attention TP; it does not
        # perform the separate EP sum done by the ordinary output path.
        with (
            mock.patch(
                "sglang.srt.layers.attention.dsa.dsa_token_shard."
                "dsa_token_shard_enabled",
                return_value=True,
            ),
            get_parallel().override(
                dcp_enabled=True,
                dcp_replicate_q_proj=False,
                moe_ep_size=2,
                moe_tp_size=1,
            ),
        ):
            with self.assertRaisesRegex(ValueError, "expert parallel"):
                _validate_dsa_cp_token_sharded(object(), None)

    def test_hybrid_linear_attention_is_refused(self):
        # Kimi K3.1 subclasses DeepseekV2AttentionMLA for its DSA layers. Its
        # linear mixers do not rebuild full local outputs, so they cannot share
        # the forward-wide residual flag.
        for marker, value in (
            ("is_linear_attn", True),
            ("linear_attn_config", {"head_dim": 128}),
        ):
            with self.subTest(marker=marker):
                model = types.SimpleNamespace(
                    config=types.SimpleNamespace(**{marker: value})
                )
                with (
                    mock.patch(
                        "sglang.srt.layers.attention.dsa.dsa_token_shard."
                        "dsa_token_shard_enabled",
                        return_value=True,
                    ),
                    get_parallel().override(dcp_enabled=True),
                ):
                    with self.assertRaisesRegex(ValueError, "hybrid linear attention"):
                        _validate_dsa_cp_token_sharded(model, None)


class TestTokenShardRefusesPrefillCp(CustomTestCase):
    """Prefill CP hands attention its own prev/next query layout; the plan's
    cumulative query lengths would replace it and the core would slice a
    second time."""

    def _plan(self, prefill_cp):
        batch = types.SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=[16384],
            extend_prefix_lens_cpu=[0],
            input_ids=torch.zeros(16384, dtype=torch.int64),
            attn_cp_metadata=object() if prefill_cp else None,
        )
        with (
            mock.patch(
                "sglang.srt.layers.attention.dsa.dsa_token_shard.is_dsa_enable_prefill_cp",
                return_value=prefill_cp,
            ),
            get_parallel().override(attn_tp_size=16, attn_tp_rank=3, dcp_enabled=False),
        ):
            return _build_dsa_token_shard_plan(batch)

    def test_planned_without_prefill_cp(self):
        self.assertIsNotNone(self._plan(prefill_cp=False))

    def test_refused_under_prefill_cp(self):
        self.assertIsNone(self._plan(prefill_cp=True))


class TestTokenShardRefusesScatteredInput(CustomTestCase):
    """The attention input is already sliced across the TP group; slicing it
    again would cut every rank's share twice."""

    def _plan(self, input_scattered):
        batch = types.SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=[16384],
            extend_prefix_lens_cpu=[0],
            input_ids=torch.zeros(16384, dtype=torch.int64),
            attn_cp_metadata=None,
        )
        ctx = types.SimpleNamespace(input_scattered=input_scattered)
        with (
            mock.patch(
                "sglang.srt.layers.attention.dsa.dsa_token_shard.get_attn_tp_context",
                return_value=ctx,
            ),
            get_parallel().override(attn_tp_size=16, attn_tp_rank=3, dcp_enabled=False),
        ):
            return _build_dsa_token_shard_plan(batch)

    def test_planned_with_a_full_width_input(self):
        self.assertIsNotNone(self._plan(input_scattered=False))

    def test_refused_with_a_scattered_input(self):
        self.assertIsNone(self._plan(input_scattered=True))


class TestTokenShardRefusesDpMaxLenPadding(CustomTestCase):
    """Attention-DP MAX_LEN pads a rank to the widest DP rank. The plan is cut
    from real extend lengths, so a wider batch would trip the redistribute's
    width assert after the indexer had already kept only its local top-k."""

    def _plan(self, num_rows):
        batch = types.SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=[1000],
            extend_prefix_lens_cpu=[0],
            input_ids=torch.zeros(num_rows, dtype=torch.int64),
            attn_cp_metadata=None,
        )
        with get_parallel().override(
            attn_tp_size=16, attn_tp_rank=3, dcp_enabled=False
        ):
            return _build_dsa_token_shard_plan(batch)

    def test_attn_tp_alignment_is_planned(self):
        # SUM_LEN pads only to a multiple of attn_tp_size: 1000 -> 1008.
        self.assertIsNotNone(self._plan(num_rows=1008))

    def test_max_len_padding_is_refused(self):
        self.assertIsNone(self._plan(num_rows=2000))


class _ScriptedAllToAllGroup:
    """Stands in for the attention-TP process group on CPU CI.

    all_to_all_single is deterministic: the recv chunk from rank s is rank s's
    send chunk for this rank. The test precomputes every rank's send, so the
    fake can assert the call under test built exactly that send and return the
    matching recv -- no second process needed.
    """

    def __init__(self, expected_sends, state):
        self._expected_sends = expected_sends
        self._state = state

    def all_to_all_single(self, recv, send):
        me = self._state["rank"]
        torch.testing.assert_close(
            send, self._expected_sends[me], rtol=0, atol=0, equal_nan=True
        )
        expected_recv = torch.stack(
            [
                self._expected_sends[sender][me]
                for sender in range(len(self._expected_sends))
            ]
        )
        assert recv.shape == expected_recv.shape, (recv.shape, expected_recv.shape)
        recv.copy_(expected_recv)


def _expected_redistribute_send(x, plan, tp, head, dim):
    """The send buffer redistribute builds: zero-pad to the planned width,
    then one chunk per rank."""
    missing = plan.num_tokens_pad - x.shape[0]
    if missing > 0:
        x = torch.cat([x, x.new_zeros((missing, *x.shape[1:]))], dim=0)
    return x.reshape(tp, plan.rows, head, dim).contiguous()


class TestTokenShardAllToAll(CustomTestCase):
    """Round-trip of the collective pair, with the exchange scripted.

    A reshape or permute slip in either function yields tensors of the right
    shapes with the wrong rows, so the tests pin the cross-rank head order
    and the exact inverse, not just "it runs".
    """

    def _run(
        self, extend_lens, seq_lens, tp, head=3, dim=8, nan_tail=False, narrow=False
    ):
        plans = [plan_dsa_token_shard(extend_lens, seq_lens, tp, r) for r in range(tp)]
        rows, pad = plans[0].rows, plans[0].num_tokens_pad
        num_tokens = plans[0].num_tokens
        full = [
            (torch.arange(pad * head * dim, dtype=torch.float32) + r * 100000)
            .reshape(pad, head, dim)
            .contiguous()
            for r in range(tp)
        ]
        if nan_tail:
            for r in range(tp):
                full[r][num_tokens:] = float("nan")
        # narrow: the batch arrives unpadded and redistribute pads it.
        inputs = [x[:num_tokens].clone() for x in full] if narrow else full
        state = {"rank": 0}
        parallel = types.SimpleNamespace(
            attn_tp_size=tp, attn_tp_rank=0, attn_tp_group=None
        )
        patch = mock.patch(
            "sglang.srt.layers.attention.dsa.dsa_token_shard.get_parallel",
            return_value=parallel,
        )
        with patch:
            expected_sends = [
                _expected_redistribute_send(inputs[r], plans[r], tp, head, dim)
                for r in range(tp)
            ]
            parallel.attn_tp_group = _ScriptedAllToAllGroup(expected_sends, state)
            ys = []
            for r in range(tp):
                state["rank"] = r
                parallel.attn_tp_rank = r
                ys.append(dsa_token_shard_redistribute_heads(inputs[r], plans[r]))
            for r in range(tp):
                for s in range(tp):
                    # Padded rows are zero in the send only when redistribute
                    # padded them (narrow); full-width inputs keep their values.
                    real = max(0, min(rows, num_tokens - r * rows))
                    got = ys[r][:real, s * head : (s + 1) * head]
                    want = full[s][r * rows : r * rows + real]
                    self.assertTrue(torch.equal(got, want))

            expected_sends = [
                ys[r].reshape(rows, tp, head, dim).permute(1, 0, 2, 3).contiguous()
                for r in range(tp)
            ]
            parallel.attn_tp_group = _ScriptedAllToAllGroup(expected_sends, state)
            for r in range(tp):
                state["rank"] = r
                parallel.attn_tp_rank = r
                num_rows = inputs[r].shape[0]
                out = dsa_token_shard_restore_tokens(ys[r], plans[r], num_rows)
                want = full[r][:num_rows].clone()
                if num_rows > num_tokens:
                    want[num_tokens:] = 0
                self.assertTrue(torch.equal(out, want))

    def test_round_trip_multi_request_tp2(self):
        self._run([5, 9], [105, 214], tp=2)

    def test_round_trip_uneven_last_slice_tp4(self):
        # 17 tokens on 4 ranks: the last slice holds 2 real tokens, the rest
        # padding -- the case the equal-slices intuition gets wrong.
        self._run([17], [117], tp=4)

    def test_round_trip_unpadded_input(self):
        # The batch can arrive at the real token count; redistribute pads it.
        # tp=4 so 14 tokens really do pad (16), unlike the tp=2 cases above.
        self._run([5, 9], [105, 214], tp=4, narrow=True)

    def test_round_trip_keeps_padded_width(self):
        # num_rows leaves padded: what the next layer's KV write indexes
        # against. Tail must come back zeroed even if the operator left NaN.
        self._run([5, 9], [105, 214], tp=2, nan_tail=True)

    def test_redistribute_rejects_overwide_input(self):
        plan = plan_dsa_token_shard([5, 9], [105, 214], 2, 0)
        x = torch.zeros(plan.num_tokens_pad + 1, 3, 8)
        state = {"rank": 0}
        parallel = types.SimpleNamespace(
            attn_tp_size=2, attn_tp_rank=0, attn_tp_group=None
        )
        with mock.patch(
            "sglang.srt.layers.attention.dsa.dsa_token_shard.get_parallel",
            return_value=parallel,
        ):
            with self.assertRaises(AssertionError):
                dsa_token_shard_redistribute_heads(x, plan)

    def test_restore_rejects_rows_outside_the_plan(self):
        plan = plan_dsa_token_shard([5, 9], [105, 214], 2, 0)
        y = torch.zeros(plan.rows, 2 * 3, 8)
        state = {"rank": 0}
        parallel = types.SimpleNamespace(
            attn_tp_size=2, attn_tp_rank=0, attn_tp_group=None
        )
        with mock.patch(
            "sglang.srt.layers.attention.dsa.dsa_token_shard.get_parallel",
            return_value=parallel,
        ):
            with self.assertRaises(AssertionError):
                dsa_token_shard_restore_tokens(y, plan, plan.num_tokens - 1)
            with self.assertRaises(AssertionError):
                dsa_token_shard_restore_tokens(y, plan, plan.num_tokens_pad + 1)


class TestTokenShardPlumbing(CustomTestCase):
    """The non-collective helpers: top-k slicing and the cached query lens."""

    def test_slice_takes_this_ranks_rows(self):
        plan = plan_dsa_token_shard([17], [117], 4, 2)
        x = torch.arange(20 * 3).reshape(20, 3)
        out = dsa_token_shard_slice(x, plan)
        self.assertEqual(out.shape[0], 5)
        torch.testing.assert_close(out, x[10:15])

    def test_slice_zero_pads_a_short_tail(self):
        # Rank 3's slice is [15, 20) but only 17 tokens are real.
        plan = plan_dsa_token_shard([17], [117], 4, 3)
        x = torch.arange(20 * 3).reshape(20, 3)
        out = dsa_token_shard_slice(x, plan)
        self.assertEqual(out.shape[0], 5)
        torch.testing.assert_close(out[:2], x[15:17])
        torch.testing.assert_close(out[2:], x.new_zeros((3, 3)))

    def test_cumulative_query_lens_cached_on_the_batch(self):
        plan = plan_dsa_token_shard([5, 9], [105, 214], 2, 0)
        batch = types.SimpleNamespace()
        out = dsa_token_shard_cumulative_query_lens(batch, plan, torch.device("cpu"))
        self.assertEqual(out.tolist(), cumulative(plan.query_lens))
        self.assertIs(batch.npu_dsa_token_shard_cu_query_lens, out)
        again = dsa_token_shard_cumulative_query_lens(batch, plan, torch.device("cpu"))
        self.assertIs(again, out)

    def test_dcp_token_gather_restores_order_and_trims_padding(self):
        full = torch.arange(17 * 3).reshape(17, 3)
        plans = [plan_dsa_token_shard([17], [117], 4, rank) for rank in range(4)]
        sends = [dsa_token_shard_slice(full, plan) for plan in plans]
        gather = mock.Mock(side_effect=lambda out, local: out.copy_(torch.cat(sends)))
        parallel = types.SimpleNamespace(
            attn_tp_group=types.SimpleNamespace(all_gather_into_tensor=gather)
        )
        for rank, plan in enumerate(plans):
            with (
                mock.patch(
                    "sglang.srt.layers.attention.dsa.dsa_token_shard.get_dsa_token_shard_plan",
                    return_value=plan,
                ),
                mock.patch(
                    "sglang.srt.layers.attention.dsa.dsa_token_shard.get_parallel",
                    return_value=parallel,
                ),
            ):
                got = dsa_cp_gather_token_rows(sends[rank], types.SimpleNamespace())
            torch.testing.assert_close(got, full)
            self.assertIs(gather.call_args.args[1], sends[rank])

    def test_dcp_residual_slice_uses_equal_padded_rows(self):
        for num_rows in (17, 20):
            full = torch.arange(num_rows * 3).reshape(num_rows, 3)
            for rank in range(4):
                with self.subTest(num_rows=num_rows, rank=rank):
                    plan = plan_dsa_token_shard([17], [117], 4, rank)
                    stream = types.SimpleNamespace(residual=full)
                    with get_parallel().override(attn_tp_size=4, attn_tp_rank=rank):
                        slice_dcp_token_residual(stream, torch.zeros(5, 3))
                    expected = (
                        dsa_token_shard_slice(full, plan)
                        if num_rows == 17
                        else full[rank * 5 : (rank + 1) * 5]
                    )
                    torch.testing.assert_close(stream.residual, expected)


def _npu_mla_module():
    """Import the NPU MLA module on CPU CI.

    Its top-level ``torch_npu`` / ``sgl_kernel_npu`` imports are shimmed for
    the import only and removed afterwards: the imported module keeps its
    references to the fakes, and no other test sees them in ``sys.modules``.
    """
    module_name = (
        "sglang.srt.hardware_backend.npu.modules.deepseek_v2_attention_mla_npu"
    )
    module = sys.modules.get(module_name)
    if module is not None:
        return module

    fakes = {}

    def fake(name, **attrs):
        m = types.ModuleType(name)
        m.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
        for key, val in attrs.items():
            setattr(m, key, val)
        fakes[name] = m

    fake("torch_npu")
    fake("sgl_kernel_npu")
    fake("sgl_kernel_npu.operators")
    fake("sgl_kernel_npu.operators.matmul", batch_matmul_transpose=None)
    fake("sgl_kernel_npu.operators.mem_cache", kv_rmsnorm_rope_cache=None)
    fake("sgl_kernel_npu.operators.norm", fused_split_qk_norm=None)
    fake("sgl_kernel_npu.operators.rope", interleave_rope=None)
    try:
        sys.modules.update(fakes)
        module = importlib.import_module(module_name)
    finally:
        for name in fakes:
            sys.modules.pop(name, None)
    return module


class TestStreamedOProjReassembly(CustomTestCase):
    def test_rank_major_gather_matches_full_input_dimension(self):
        mod = _npu_mla_module()
        tp, out_features, local_in = 3, 4, 2
        shards = [
            torch.arange(out_features * local_in).reshape(out_features, local_in)
            + rank * 100
            for rank in range(tp)
        ]
        rank = 1
        gather = mock.Mock(
            side_effect=lambda out, local: out.copy_(torch.stack(shards))
        )
        parallel = types.SimpleNamespace(
            attn_tp_size=tp,
            attn_tp_group=types.SimpleNamespace(all_gather_into_tensor=gather),
        )
        module = types.SimpleNamespace(o_proj_stream_shard=shards[rank], layer_id=0)
        with (
            mock.patch.object(
                mod.runtime_context, "get_parallel", return_value=parallel
            ),
            mock.patch.object(mod, "_o_proj_slots", [None, None]),
            mock.patch.object(mod, "_o_proj_gather_slots", [None, None]),
        ):
            got = mod._dcp_o_proj_weight(module)
        torch.testing.assert_close(got, torch.cat(shards, dim=1))
        self.assertIs(gather.call_args.args[1], shards[rank])


class TestReusedTopkAcrossPpStage(CustomTestCase):
    """A PP stage that starts on a skip-top-k layer reuses the previous stage's
    top-k on a fresh batch, so the indexer's local-layout flag is unset there.

    Without the width classification, the unset flag read as "full width" and
    core sliced a local top-k a second time: the slice of a plan.rows-wide
    tensor is empty rows plus zero padding, so every rank past the boundary
    attended on zeroed indices and no shape error fired.
    """

    HEADS = 2
    DIM = 4
    KV = 8  # kv_lora_rank; the mock attention returns 4 * KV per row
    TOKENS = 17  # tp=4: rows=5, num_tokens_pad=20, slices [10,15) and [15,20)

    def _core(self, tp_rank, topk, preset_local=None):
        mod = _npu_mla_module()
        plan = plan_dsa_token_shard([self.TOKENS], [117], 4, tp_rank)
        batch = types.SimpleNamespace(attn_dcp_metadata=None)
        if preset_local is not None:
            batch.npu_indexer_topk_is_local = preset_local
        m = types.SimpleNamespace(
            attn_mqa_for_dsa_token_shard=mock.Mock(
                return_value=torch.zeros(plan.rows, 4, self.KV)
            ),
            num_local_heads=self.HEADS,
            kv_lora_rank=self.KV,
            v_head_dim=self.DIM,
            w_vc=torch.zeros(self.KV, self.DIM),
            o_proj=mock.Mock(return_value=(torch.zeros(self.TOKENS, 32), None)),
            next_skip_topk=False,
        )
        q = torch.zeros(self.TOKENS, self.HEADS, self.DIM)
        backend = types.SimpleNamespace(
            uses_dcp_partial_attention=lambda forward_batch: False
        )
        with (
            mock.patch.object(
                mod,
                "batch_matmul_transpose",
                side_effect=lambda attn, weight, **kwargs: torch.zeros(
                    attn.shape[0], self.HEADS, self.DIM
                ),
            ),
            mock.patch.object(mod, "get_mla_dcp_backend", return_value=backend),
            mock.patch.object(mod, "get_dsa_token_shard_plan", return_value=plan),
            mock.patch.object(
                mod, "dsa_token_shard_redistribute_heads", side_effect=lambda x, p: x
            ),
            mock.patch.object(
                mod,
                "dsa_token_shard_restore_tokens",
                side_effect=lambda x, p, num_rows: x,
            ),
            mock.patch.object(
                mod.forward_context, "get_attn_backend", return_value=object()
            ),
        ):
            mod.forward_dsa_core_npu(m, q, q, q, q, topk, batch, None, None, False)
        return (
            plan,
            batch,
            m.attn_mqa_for_dsa_token_shard.call_args.kwargs["topk_indices"],
        )

    def test_local_topk_is_not_sliced_again(self):
        plan = plan_dsa_token_shard([self.TOKENS], [117], 4, 0)
        local = torch.arange(plan.rows * 4, dtype=torch.int32).reshape(plan.rows, 4)
        for tp_rank in (2, 3):
            with self.subTest(tp_rank=tp_rank):
                _, batch, got = self._core(tp_rank, local)
                self.assertIs(got, local)
                self.assertTrue(batch.npu_indexer_topk_is_local)

    def test_full_width_topk_is_sliced_once(self):
        plan = plan_dsa_token_shard([self.TOKENS], [117], 4, 2)
        full = torch.arange(self.TOKENS * 4, dtype=torch.int32).reshape(self.TOKENS, 4)
        _, batch, got = self._core(2, full)
        self.assertFalse(batch.npu_indexer_topk_is_local)
        torch.testing.assert_close(got, full[plan.local_start : plan.local_end])

    def test_flag_set_by_the_indexer_still_wins(self):
        # Same-stage reuse: the indexer set the flag, so no classification.
        local = torch.zeros(5, 4, dtype=torch.int32)
        _, batch, got = self._core(2, local, preset_local=True)
        self.assertIs(got, local)
        self.assertTrue(batch.npu_indexer_topk_is_local)

    def test_unexpected_width_refuses_to_guess(self):
        with self.assertRaises(RuntimeError):
            self._core(2, torch.zeros(7, 4, dtype=torch.int32))


if __name__ == "__main__":
    unittest.main()
