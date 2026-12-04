"""Unit tests for token-parallel decode sampling — no server, no model loading."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

import dataclasses
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import _token_parallel_sampling_validation
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.logprob_processor import LogprobResult
from sglang.srt.layers.pooler import EmbeddingPoolerOutput
from sglang.srt.layers.sampler import Sampler
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel, reset_context
from sglang.srt.sampling.custom_logit_processor import (
    UNCOMMITTED_OUTPUT_IDS_KEY,
    CustomLogitProcessor,
)
from sglang.srt.sampling.logit_bias import LogitBiasRows
from sglang.srt.sampling.penalties import PenaltyRows
from sglang.srt.sampling.sampling_batch_info import (
    ProcessorRows,
    SamplingBatchInfo,
    SamplingFacts,
)
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
from sglang.srt.sampling.token_parallel import (
    TokenParallelRows,
    all_to_all_logits,
    is_token_parallel_step,
)
from sglang.srt.server_args import ServerArgs

WORLD = 4
VOCAB = 30  # padded to 32 by the lm_head, 8 columns per rank
WIDTH = 8


class _FakeGroup:
    """In-process TP group simulation over WORLD ranks."""

    def __init__(self, rank: int, inputs):
        self.rank_in_group = rank
        self.world_size = WORLD
        self._inputs = inputs

    def all_to_all_single(self, out: torch.Tensor, inp: torch.Tensor) -> None:
        chunk = inp.numel() // WORLD
        flat = [x.reshape(-1) for x in self._inputs]
        r = self.rank_in_group
        out.copy_(
            torch.cat([flat[j][r * chunk : (r + 1) * chunk] for j in range(WORLD)])
        )

    def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        return torch.cat(self._inputs, dim=dim)


def _group(rank: int = 1):
    return SimpleNamespace(rank_in_group=rank, world_size=WORLD, cpu_group=None)


def _rows(total: int, rank: int, group=None) -> TokenParallelRows:
    return TokenParallelRows.for_rank(total, group=group or _group(rank))


def _make_validation_view(**overrides):
    base = dict(
        model_path="dummy",
        enable_token_parallel_sampling=True,
        tp_size=8,
        dp_size=1,
        attn_dp_size=1,
        enable_dp_lm_head=False,
        enable_tp_lm_head_all_to_all=False,
        speculative_algorithm=None,
        enable_watermark=False,
        enable_custom_logit_processor=False,
    )
    base.update(overrides)
    return resolving_view(ServerArgs(**base))


class TestTokenParallelRows(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def test_rows_split_covers_batch_with_equal_chunks(self):
        for total, expected_per_rank in [(8, 2), (6, 2), (3, 1), (0, 0)]:
            with self.subTest(total=total):
                rows = [_rows(total, r) for r in range(WORLD)]
                self.assertEqual({r.per_rank for r in rows}, {expected_per_rank})
                self.assertEqual(
                    [(r.start, r.stop) for r in rows],
                    [
                        (
                            min(total, i * expected_per_rank),
                            min(total, (i + 1) * expected_per_rank),
                        )
                        for i in range(WORLD)
                    ],
                )

    def test_all_to_all_gives_each_rank_its_rows_with_full_vocab(self):
        for total in (8, 6):
            with self.subTest(total=total):
                full = torch.arange(total * WORLD * WIDTH, dtype=torch.float32).view(
                    total, -1
                )
                shards = [full[:, r * WIDTH : (r + 1) * WIDTH] for r in range(WORLD)]
                per_rank = _rows(total, 0).per_rank
                pad = per_rank * WORLD - total
                padded = torch.cat([full] + [full[-1:]] * pad) if pad else full
                inputs = [torch.cat([s] + [s[-1:]] * pad) if pad else s for s in shards]
                for rank in range(WORLD):
                    got = _rows(total, rank, group=_FakeGroup(rank, inputs)).all_to_all(
                        shards[rank], VOCAB
                    )
                    want = padded[rank * per_rank : (rank + 1) * per_rank, :VOCAB]
                    self.assertTrue(torch.equal(got, want))

    def test_all_to_all_logits_skips_non_decode_and_embedding_output(self):
        with get_context().override_server_args(
            tp_size=WORLD, enable_token_parallel_sampling=True
        ):
            embeddings = torch.empty(2, 16)
            emb_out = EmbeddingPoolerOutput(embeddings=embeddings)
            all_to_all_logits(
                emb_out, SimpleNamespace(forward_mode=ForwardMode.DECODE), VOCAB
            )
            self.assertIs(emb_out.embeddings, embeddings)

            logits = torch.randn(2, WIDTH)
            prefill_out = LogitsProcessorOutput(next_token_logits=logits)
            all_to_all_logits(
                prefill_out, SimpleNamespace(forward_mode=ForwardMode.EXTEND), VOCAB
            )
            self.assertIs(prefill_out.next_token_logits, logits)

    def test_local_sampling_info_slices_per_row_fields_and_clears_empty_grammars(self):
        pool = object()
        penalties = PenaltyRows(
            pool=pool,
            batch_size=6,
            rows=torch.tensor([1, 4, 5], dtype=torch.int64),
            penalty_indices=torch.tensor([10, 40, 50], dtype=torch.int64),
            kinds=3,
        )
        bias = LogitBiasRows(
            rows=torch.tensor([0, 4, 5], dtype=torch.int64),
            token_ids=torch.tensor([2, 3, 4], dtype=torch.int64),
            values=torch.tensor([1.0, 2.0, -1.5], dtype=torch.float32),
        )
        processor = object()
        info = SamplingBatchInfo(
            vocab_size=VOCAB,
            device="cpu",
            temperatures=torch.arange(6.0).view(6, 1),
            top_ps=torch.arange(6.0),
            top_ks=torch.arange(6, dtype=torch.int32),
            min_ps=None,
            sampling_seeds=torch.arange(6, dtype=torch.int64),
            penalties=penalties,
            logit_bias=bias,
            grammars=[None, None, None, None, None, "g5"],
            custom_params=[{"id": i} if i in (1, 5) else None for i in range(6)],
            custom_logit_processors=[
                ProcessorRows(
                    processor=processor,
                    rows_host=[1, 5],
                    rows=torch.tensor([1, 5], dtype=torch.long),
                )
            ],
            facts=SamplingFacts(
                grammar=True,
                penalties=True,
                logit_bias=True,
                custom_logit_processor=True,
            ),
        )

        local = _rows(6, 2)._local_sampling_info(info)  # rows 4, 5
        self.assertTrue(local.is_token_parallel)
        self.assertTrue(torch.equal(local.temperatures, torch.tensor([[4.0], [5.0]])))
        self.assertTrue(torch.equal(local.sampling_seeds, torch.tensor([4, 5])))
        self.assertEqual(local.grammars, [None, "g5"])
        self.assertTrue(local.facts.grammar)
        self.assertEqual(local.penalties.batch_size, 2)
        self.assertEqual(local.penalties.rows.tolist(), [0, 1])
        self.assertEqual(local.penalties.penalty_indices.tolist(), [40, 50])
        self.assertTrue(local.facts.penalties)
        self.assertEqual(local.logit_bias.rows.tolist(), [0, 1])
        self.assertEqual(local.logit_bias.token_ids.tolist(), [3, 4])
        self.assertTrue(local.facts.logit_bias)
        self.assertEqual(local.custom_params, [None, {"id": 5}])
        self.assertEqual(len(local.custom_logit_processors), 1)
        self.assertIs(local.custom_logit_processors[0].processor, processor)
        self.assertEqual(local.custom_logit_processors[0].rows_host, [1])
        self.assertEqual(local.custom_logit_processors[0].rows.tolist(), [1])
        self.assertTrue(local.facts.custom_logit_processor)

        # Tail rank has no real rows: grammars, penalties, logit_bias, and processors clear to None.
        tail = _rows(6, 3)._local_sampling_info(info)
        self.assertTrue(tail.is_token_parallel)
        self.assertTrue(
            torch.equal(tail.top_ks, torch.tensor([5, 5], dtype=torch.int32))
        )
        self.assertIsNone(tail.grammars)
        self.assertFalse(tail.facts.grammar)
        self.assertIsNone(tail.penalties)
        self.assertFalse(tail.facts.penalties)
        self.assertIsNone(tail.logit_bias)
        self.assertFalse(tail.facts.logit_bias)
        self.assertIsNone(tail.custom_logit_processors)
        self.assertIsNone(tail.custom_params)
        self.assertFalse(tail.facts.custom_logit_processor)

        # Original SamplingBatchInfo stays intact.
        self.assertFalse(info.is_token_parallel)
        self.assertEqual(info.temperatures.shape, (6, 1))
        self.assertEqual(info.grammars, [None, None, None, None, None, "g5"])

    def test_gather_drops_padding(self):
        ids = [torch.tensor([2 * r, 2 * r + 1]) for r in range(WORLD)]
        got = _rows(6, 0, group=_FakeGroup(0, ids)).gather(ids[0])
        self.assertTrue(torch.equal(got, torch.arange(6)))

    def test_gather_logprobs_reassembles_ragged_results(self):
        def _pad_stack(parts, width, dtype):
            out = torch.zeros(len(parts), width, dtype=dtype)
            for i, part in enumerate(parts):
                if len(part):
                    out[i, : len(part)] = part
            return out

        def _make_rank_output(rows, ks, ids):
            lo = SimpleNamespace()
            r = torch.arange(rows.start, rows.start + rows.per_rank).clamp(max=5)
            lo.next_token_logprobs = -r.float()
            lo.next_token_top_logprobs_val = [
                -(10 * i + torch.arange(ks[i])).float() for i in r
            ]
            lo.next_token_top_logprobs_idx = [100 * i + torch.arange(ks[i]) for i in r]
            lo.next_token_token_ids_logprobs_val = [
                -(1000 * i + torch.arange(len(ids[i] or []))).float() for i in r
            ]
            return lo

        ks = [3, 0, 1, 2, 3, 1]
        ids = [[7, 8], None, [9], [], [1, 2, 3], None]
        rows = [_rows(6, r) for r in range(WORLD)]
        outs = [_make_rank_output(rows[r], ks, ids) for r in range(WORLD)]
        queue = [
            [o.next_token_logprobs for o in outs],
            [_pad_stack(o.next_token_top_logprobs_val, 3, torch.float32) for o in outs],
            [_pad_stack(o.next_token_top_logprobs_idx, 3, torch.int64) for o in outs],
            [
                _pad_stack(o.next_token_token_ids_logprobs_val, 3, torch.float32)
                for o in outs
            ],
        ]

        class _QueueGroup(_FakeGroup):
            def all_gather(self, tensor, dim=0):
                return torch.cat(queue.pop(0), dim=dim)

        lo = outs[1]
        TokenParallelRows.for_rank(6, group=_QueueGroup(1, [])).gather_logprobs(
            lo, ks, ids
        )
        self.assertEqual(queue, [])
        self.assertTrue(torch.equal(lo.next_token_logprobs, -torch.arange(6).float()))
        self.assertEqual(
            [v.tolist() for v in lo.next_token_top_logprobs_val],
            [[-(10 * i + j) for j in range(ks[i])] for i in range(6)],
        )
        self.assertEqual(
            [v.tolist() for v in lo.next_token_top_logprobs_idx],
            [[100 * i + j for j in range(ks[i])] for i in range(6)],
        )
        self.assertEqual(
            [
                v.tolist() if torch.is_tensor(v) else v
                for v in lo.next_token_token_ids_logprobs_val
            ],
            [[-(1000 * i + j) for j in range(len(ids[i] or []))] for i in range(6)],
        )
        self.assertEqual(lo.next_token_token_ids_logprobs_idx, [t or [] for t in ids])

    def test_gather_logprobs_joins_collectives_when_local_rows_requested_none(self):
        ks = [0, 0, 2, 1, 0, 0]
        ids = [None, None, [5], None, None, None]
        lo = SimpleNamespace(
            next_token_logprobs=torch.tensor([-0.5, -1.5]),
            next_token_top_logprobs_val=None,
            next_token_top_logprobs_idx=None,
            next_token_token_ids_logprobs_val=None,
            next_token_token_ids_logprobs_idx=None,
        )
        calls = []

        class _RecordingGroup(_FakeGroup):
            def all_gather(self, tensor, dim=0):
                calls.append(tuple(tensor.shape))
                return torch.cat([tensor] * WORLD, dim=0)

        TokenParallelRows.for_rank(6, group=_RecordingGroup(0, [])).gather_logprobs(
            lo, ks, ids
        )
        self.assertEqual(calls, [(2,), (2, 2), (2, 2), (2, 1)])
        self.assertEqual(len(lo.next_token_top_logprobs_val), 6)
        self.assertEqual(
            lo.next_token_token_ids_logprobs_idx, [[], [], [5], [], [], []]
        )

    def test_is_token_parallel_step_only_enables_decode(self):
        with get_context().override_server_args(
            tp_size=WORLD, enable_token_parallel_sampling=True
        ):
            self.assertTrue(
                is_token_parallel_step(SimpleNamespace(forward_mode=ForwardMode.DECODE))
            )
            self.assertFalse(
                is_token_parallel_step(SimpleNamespace(forward_mode=ForwardMode.EXTEND))
            )
            self.assertFalse(
                is_token_parallel_step(
                    SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
                )
            )
        with get_context().override_server_args(
            tp_size=WORLD, enable_token_parallel_sampling=False
        ):
            self.assertFalse(
                is_token_parallel_step(SimpleNamespace(forward_mode=ForwardMode.DECODE))
            )

    def test_sampler_skips_tp_sync_only_for_token_parallel_info(self):
        sampler = object.__new__(Sampler)
        sampler.tp_sync_group = object()
        tokens = torch.tensor([1, 2], dtype=torch.int32)
        tp_info = SamplingBatchInfo(
            vocab_size=VOCAB,
            device="cpu",
            grammars=["g0", "g1"],
            is_token_parallel=True,
        )
        plain_info = SamplingBatchInfo(
            vocab_size=VOCAB,
            device="cpu",
            grammars=["g0", "g1"],
            is_token_parallel=False,
        )
        with (
            patch("torch.distributed.get_world_size", return_value=WORLD),
            patch("torch.distributed.all_reduce") as all_reduce,
        ):
            sampler._sync_token_ids_across_tp(tokens, tp_info)
            all_reduce.assert_not_called()
            sampler._sync_token_ids_across_tp(tokens, plain_info)
            all_reduce.assert_called_once()

    def test_sampling_pipeline_gathers_tokens_and_commits_full_batch_penalties(self):
        penalties = MagicMock()
        penalties.rows = torch.tensor([0, 2], dtype=torch.int64)
        penalties.penalty_indices = torch.tensor([1, 2], dtype=torch.int64)
        penalties.pool = MagicMock()
        penalties.pool.live_tables.return_value = None
        penalties.kinds = 1
        info = SamplingBatchInfo(
            vocab_size=VOCAB,
            device="cpu",
            temperatures=torch.ones(4, 1),
            top_ps=torch.ones(4),
            top_ks=torch.ones(4, dtype=torch.int32),
            penalties=penalties,
            facts=SamplingFacts(all_greedy=True, penalties=True),
        )
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=4,
            sampling_info=info,
            positions=torch.arange(4),
            seq_lens=torch.arange(1, 5),
            return_logprob=False,
            top_logprobs_nums=None,
            token_ids_logprobs=None,
        )
        logits_output = LogitsProcessorOutput(
            next_token_logits=torch.zeros(1, VOCAB, dtype=torch.float32)
        )
        gathered_parts = [
            torch.tensor([10 + r], dtype=torch.int32) for r in range(WORLD)
        ]
        fake_group = _FakeGroup(rank=1, inputs=gathered_parts)
        sampler = MagicMock(return_value=torch.tensor([11], dtype=torch.int32))
        pipeline = SamplingPipeline(
            sampler=sampler, watermark=None, enable_token_parallel=True
        )

        with (
            get_context().override_server_args(
                tp_size=WORLD, enable_token_parallel_sampling=True
            ),
            get_parallel().override(tp_group=fake_group),
        ):
            out = pipeline.sample(
                logits_output,
                forward_batch,
                observer=None,
                graph_token_ids=None,
            )

        self.assertTrue(
            torch.equal(out, torch.tensor([10, 11, 12, 13], dtype=torch.int32))
        )
        called_info = sampler.call_args.args[1]
        self.assertTrue(called_info.is_token_parallel)
        self.assertEqual(called_info.temperatures.shape, (1, 1))
        penalties.commit.assert_called_once()
        self.assertTrue(torch.equal(penalties.commit.call_args.args[0], out))

    def test_sampling_pipeline_slices_custom_logit_processor_and_uncommitted_ids(self):
        class _RecordingProcessor(CustomLogitProcessor):
            supports_uncommitted_output_ids = True

            def __init__(self):
                self.calls = []

            def __call__(self, logits, custom_param_list=None):
                self.calls.append((tuple(logits.shape), list(custom_param_list)))
                logits[:, 0] = -float("inf")
                return logits

        processor = _RecordingProcessor()
        info = SamplingBatchInfo(
            vocab_size=VOCAB,
            device="cpu",
            temperatures=torch.ones(2, 1),
            top_ps=torch.ones(2),
            top_ks=torch.ones(2, dtype=torch.int32),
            custom_params=[{"tag": "req0"}, None],
            custom_logit_processors=[
                ProcessorRows(
                    processor=processor,
                    rows_host=[0],
                    rows=torch.tensor([0], dtype=torch.long),
                )
            ],
            facts=SamplingFacts(all_greedy=True, custom_logit_processor=True),
        )
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=2,
            sampling_info=info,
            positions=torch.arange(2),
            seq_lens=torch.arange(1, 3),
            return_logprob=False,
            top_logprobs_nums=None,
            token_ids_logprobs=None,
        )

        class _TwoRankGroup:
            def __init__(self, rank, gathered):
                self.rank_in_group = rank
                self.world_size = 2
                self._gathered = gathered

            def all_gather(self, tensor, dim=0):
                return torch.cat(self._gathered, dim=dim)

        gathered = [
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
        ]
        uncommitted = [[42], [99]]

        for rank, expected_calls, expected_token0_masked in (
            (
                0,
                [((1, VOCAB), [{"tag": "req0", UNCOMMITTED_OUTPUT_IDS_KEY: [42]}])],
                True,
            ),
            (1, [], False),
        ):
            with self.subTest(rank=rank):
                processor.calls.clear()
                logits = torch.zeros(1, VOCAB, dtype=torch.float32)
                logits_output = LogitsProcessorOutput(next_token_logits=logits)
                sampler = MagicMock(
                    side_effect=lambda lo, *args, **kw: lo.next_token_logits.argmax(
                        dim=-1
                    ).to(torch.int32)
                )
                pipeline = SamplingPipeline(
                    sampler=sampler, watermark=None, enable_token_parallel=True
                )
                with (
                    get_context().override_server_args(
                        tp_size=2, enable_token_parallel_sampling=True
                    ),
                    get_parallel().override(tp_group=_TwoRankGroup(rank, gathered)),
                ):
                    out = pipeline.sample(
                        logits_output,
                        forward_batch,
                        observer=None,
                        graph_token_ids=None,
                        uncommitted_output_ids=uncommitted,
                    )
                self.assertEqual(processor.calls, expected_calls)
                self.assertEqual(
                    bool(torch.isneginf(logits_output.next_token_logits[0, 0])),
                    expected_token0_masked,
                )
                called_info = sampler.call_args.args[1]
                self.assertEqual(
                    called_info.facts.custom_logit_processor, expected_token0_masked
                )
                self.assertTrue(
                    torch.equal(out, torch.tensor([1, 0], dtype=torch.int32))
                )

    def test_logits_processor_skips_tp_gather_only_on_decode(self):
        with (
            get_context().override_server_args(
                tp_size=WORLD, enable_token_parallel_sampling=True
            ),
            get_parallel().override(tp_group=_group(0)),
        ):
            config = SimpleNamespace(vocab_size=VOCAB)
            proc = LogitsProcessor(config)
            self.assertTrue(proc.use_token_parallel_sampling)
            self.assertTrue(proc.do_tensor_parallel_all_gather)
            proc._logits_gatherer = MagicMock(side_effect=lambda x: x.repeat(1, WORLD))
            lm_head = SimpleNamespace(weight=torch.ones(WIDTH, 4, dtype=torch.bfloat16))
            hidden = torch.ones(2, 4, dtype=torch.bfloat16)

            decode_meta = SimpleNamespace(
                forward_mode=ForwardMode.DECODE,
                next_token_logits_buffer=None,
            )
            decode_logits = proc._get_logits(hidden, lm_head, decode_meta)
            self.assertEqual(tuple(decode_logits.shape), (2, WIDTH))
            self.assertEqual(decode_logits.dtype, torch.bfloat16)
            proc._logits_gatherer.assert_not_called()

            extend_meta = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                next_token_logits_buffer=None,
            )
            extend_logits = proc._get_logits(hidden, lm_head, extend_meta)
            self.assertEqual(tuple(extend_logits.shape), (2, VOCAB))
            self.assertEqual(extend_logits.dtype, torch.float32)
            proc._logits_gatherer.assert_called_once()

    def test_all_to_all_casts_bf16_shards_to_fp32_after_exchange(self):
        full = torch.arange(8 * WORLD * WIDTH, dtype=torch.bfloat16).view(8, -1)
        shards = [full[:, r * WIDTH : (r + 1) * WIDTH] for r in range(WORLD)]
        got = _rows(8, 1, group=_FakeGroup(1, shards)).all_to_all(shards[1], VOCAB)
        self.assertEqual(got.dtype, torch.float32)
        self.assertTrue(torch.equal(got, full[2:4, :VOCAB].float()))

    def test_validation_rejects_unsupported_modes(self):
        cases = [
            dict(tp_size=1),
            dict(attn_dp_size=2),
            dict(attn_dp_size=8, enable_dp_lm_head=True),
            dict(enable_tp_lm_head_all_to_all=True),
            dict(speculative_algorithm="EAGLE3"),
            dict(enable_watermark=True),
            dict(enable_custom_logit_processor=True),
        ]
        for kw in cases:
            with self.subTest(kw=kw):
                with self.assertRaisesRegex(
                    ValueError, "enable-token-parallel-sampling"
                ):
                    _token_parallel_sampling_validation(_make_validation_view(**kw))

    def test_validation_accepts_supported_modes(self):
        cases = [
            dict(),
            dict(attn_dp_size=2, enable_dp_lm_head=True),
            dict(enable_token_parallel_sampling=False, tp_size=1),
            dict(
                enable_token_parallel_sampling=False,
                speculative_algorithm="EAGLE3",
            ),
        ]
        for kw in cases:
            with self.subTest(kw=kw):
                self.assertEqual(
                    _token_parallel_sampling_validation(_make_validation_view(**kw)),
                    {},
                )

    def test_gather_logprobs_covers_every_logprob_result_field(self):
        written = set()

        class _Out:
            def __setattr__(self, name, value):
                written.add(name)

        result = LogprobResult(
            **{f.name: object() for f in dataclasses.fields(LogprobResult)}
        )
        result.write_output_to(_Out())
        self.assertEqual(
            written,
            {
                "next_token_logprobs",
                "next_token_top_logprobs_val",
                "next_token_top_logprobs_idx",
                "next_token_token_ids_logprobs_val",
                "next_token_token_ids_logprobs_idx",
            },
        )


if __name__ == "__main__":
    unittest.main()
