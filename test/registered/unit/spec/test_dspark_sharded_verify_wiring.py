"""DSpark sharded verify (SGLANG_INKLING2_DSPARK_SHARDED_VERIFY): a sampled verify accepts on the rank's vocab shard of
the target logits; every batch that needs the whole vocab gathers it once after the forward, into the graph's logits
buffer and a chunk-sized staging; the knob stays off at startup where every step would gather."""

import contextlib
import math
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.plugin_kernels.megakernel.spec import VocabShardView
from sglang.srt.environ import envs
from sglang.srt.layers import logits_processor
from sglang.srt.layers.logits_layout import LogitsLayout
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.model_executor.graph_shared_output import GraphSharedOutput
from sglang.srt.models.dspark import VocabShard
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative.dspark_components import dspark_verify, dspark_worker_v2
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_verify import (
    ShardVerify,
    TargetVerifyExecutor,
    _shard_row_align,
)
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")

ROWS, WIDTH, TP, VALID_LAST = 8, 24, 4, 20
VOCAB = WIDTH * TP


class _Processor:
    vocab_size = VOCAB

    def __init__(self):
        self.gathers = 0
        self.outs = []

    def materialize_deferred_logits(self, logits_output, out=None):
        self.gathers += 1
        self.outs.append(out)
        full = torch.zeros(ROWS, VOCAB) if out is None else out.zero_()
        logits_output.replace_next_token_logits(full)


def _executor(processor, *, simulated=None, block_verification=False, shared=None):
    target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type=None)
            ),
            graph_shared_output=shared,
        ),
        random_seed=0,
    )
    return TargetVerifyExecutor(
        target_worker=target_worker,
        gamma=3,
        verify_num_draft_tokens=4,
        model_runner=None,
        tp_sync=None,
        simulated_num_correct_drafts=simulated,
        block_verification=block_verification,
        shard_verify=ShardVerify(processor=processor, row_align=8),
    )


def _batch(*, facts=SamplingFacts(), mask=None, logprob=False):
    return SimpleNamespace(
        sampling_info=SimpleNamespace(facts=facts, sampling_mask_batch_indices=mask),
        return_logprob=logprob,
    )


def _draft_block(start):
    return SimpleNamespace(
        vocab_shard=VocabShard(start=start, width=WIDTH, gather=None),
        greedy_draft=False,
    )


def _shard_output(start, valid, dtype=torch.float32):
    return LogitsProcessorOutput(
        next_token_logits=torch.ones(ROWS, WIDTH, dtype=dtype),
        next_token_logits_layout=LogitsLayout(
            kind="vocab",
            vocab=VocabShardView(start=start, valid=valid, vocab_size=VOCAB),
        ),
    )


class TestShardRowAlign(CustomTestCase):
    def test_inkling2_layout_alternates(self):
        # 8 TP ranks of 25128 columns in a 201024-column row: even ranks start at a multiple of 16
        got = [
            _shard_row_align(start=r * 25128, width=25128, vocab=201024)
            for r in range(8)
        ]
        self.assertEqual(got, [8, 1, 8, 1, 8, 1, 8, 1])

    def test_aligned_stride_needs_no_hint(self):
        self.assertEqual(_shard_row_align(start=512, width=512, vocab=2048), 1)

    def test_no_matching_hint(self):
        # a 16-aligned shard stride cannot match a gathered row that is not 16-aligned
        self.assertIsNone(_shard_row_align(start=16, width=32, vocab=2050))
        # a 16-aligned gathered column and a stride with no 4-multiple
        self.assertIsNone(_shard_row_align(start=0, width=502, vocab=2016))


class TestTargetLogitsOnShard(CustomTestCase):
    def test_sampled_batch_keeps_the_shard_and_masks_padding(self):
        # Block verification accepts on the shard too (its block rule in the sharded accept).
        for block_verification in (False, True):
            with self.subTest(block_verification=block_verification):
                processor = _Processor()
                out = _shard_output(start=3 * WIDTH, valid=VALID_LAST)
                executor = _executor(processor, block_verification=block_verification)
                on_shard = executor.target_logits_on_shard(
                    batch=_batch(),
                    draft_block=_draft_block(3 * WIDTH),
                    logits_output=out,
                )
                self.assertTrue(on_shard)
                self.assertEqual(processor.gathers, 0)
                self.assertTrue(
                    torch.isinf(out.next_token_logits[:, VALID_LAST:]).all()
                )
                self.assertTrue((out.next_token_logits[:, :VALID_LAST] == 1).all())

    def test_full_shard_is_not_masked(self):
        out = _shard_output(start=0, valid=WIDTH)
        _executor(_Processor()).target_logits_on_shard(
            batch=_batch(), draft_block=_draft_block(0), logits_output=out
        )
        self.assertTrue(torch.isfinite(out.next_token_logits).all())

    def test_batches_that_need_the_whole_vocab_gather_once(self):
        cases = {
            "greedy row": dict(batch=_batch(facts=SamplingFacts(any_greedy=True))),
            "all greedy": dict(
                batch=_batch(facts=SamplingFacts(all_greedy=True, any_greedy=True))
            ),
            "penalties": dict(batch=_batch(facts=SamplingFacts(penalties=True))),
            "grammar": dict(batch=_batch(facts=SamplingFacts(grammar=True))),
            "top-p": dict(batch=_batch(facts=SamplingFacts(need_top_p=True))),
            "logprobs": dict(batch=_batch(logprob=True)),
            "sampling mask": dict(batch=_batch(mask=torch.zeros(1))),
            "simulated acceptance": dict(simulated=torch.zeros(1)),
            "block verification, greedy row": dict(
                batch=_batch(facts=SamplingFacts(any_greedy=True)),
                block_verification=True,
            ),
            "block verification, top-p": dict(
                batch=_batch(facts=SamplingFacts(need_top_p=True)),
                block_verification=True,
            ),
        }
        for name, case in cases.items():
            with self.subTest(name):
                processor = _Processor()
                out = _shard_output(start=0, valid=WIDTH)
                executor = _executor(
                    processor,
                    simulated=case.get("simulated"),
                    block_verification=case.get("block_verification", False),
                )
                on_shard = executor.target_logits_on_shard(
                    batch=case.get("batch", _batch()),
                    draft_block=_draft_block(0),
                    logits_output=out,
                )
                self.assertFalse(on_shard)
                self.assertEqual(processor.gathers, 1)
                self.assertIsNone(out.next_token_logits_layout)
                self.assertEqual(out.next_token_logits.shape, (ROWS, VOCAB))

    def test_a_shard_that_is_not_the_drafts_or_not_fp32_gathers(self):
        for start, dtype in ((WIDTH, torch.float32), (0, torch.bfloat16)):
            with self.subTest(start=start, dtype=dtype):
                processor = _Processor()
                out = _shard_output(start=0, valid=WIDTH, dtype=dtype)
                on_shard = _executor(processor).target_logits_on_shard(
                    batch=_batch(), draft_block=_draft_block(start), logits_output=out
                )
                self.assertFalse(on_shard)
                self.assertEqual(processor.gathers, 1)

    def test_gathered_logits_and_no_knob_are_untouched(self):
        processor = _Processor()
        out = LogitsProcessorOutput(next_token_logits=torch.ones(ROWS, VOCAB))
        self.assertFalse(
            _executor(processor).target_logits_on_shard(
                batch=_batch(), draft_block=_draft_block(0), logits_output=out
            )
        )
        off = _executor(processor)
        off.shard_verify = None
        out = _shard_output(start=0, valid=WIDTH)
        self.assertFalse(
            off.target_logits_on_shard(
                batch=_batch(), draft_block=_draft_block(0), logits_output=out
            )
        )
        # Knob off, neither reads the layout: an output without one (like the NPU tests' stubs) passes.
        bare = SimpleNamespace(next_token_logits=torch.ones(ROWS, VOCAB))
        off.gather_deferred_shard(bare)
        self.assertFalse(
            off.target_logits_on_shard(
                batch=_batch(), draft_block=_draft_block(0), logits_output=bare
            )
        )
        self.assertEqual(processor.gathers, 0)
        self.assertEqual(out.next_token_logits.shape, (ROWS, WIDTH))

    def _gather_with(self, shared):
        processor = _Processor()
        _executor(processor, shared=shared).target_logits_on_shard(
            batch=_batch(facts=SamplingFacts(any_greedy=True)),
            draft_block=_draft_block(0),
            logits_output=_shard_output(start=0, valid=WIDTH),
        )
        self.assertEqual(len(processor.outs), 1)
        return processor.outs[0]

    def test_the_fallback_gathers_into_the_graphs_logits_buffer(self):
        shared = GraphSharedOutput(device=torch.device("cpu"), max_rows=ROWS)
        buffer = shared.get_logits_buffer(VOCAB, rows=ROWS)
        got = self._gather_with(shared)
        self.assertEqual(tuple(got.shape), (ROWS, VOCAB))
        self.assertEqual(got.data_ptr(), buffer.data_ptr())

    def test_a_missing_or_short_buffer_leaves_a_fresh_gather(self):
        # no shared output; no buffer for this vocab (it must not be allocated); fewer rows than the verify has
        self.assertIsNone(self._gather_with(None))
        other = GraphSharedOutput(device=torch.device("cpu"), max_rows=ROWS)
        other.get_logits_buffer(VOCAB + 8, rows=ROWS)
        self.assertIsNone(self._gather_with(other))
        self.assertIsNone(other.logits_buffer_if_present(VOCAB, rows=ROWS))
        short = GraphSharedOutput(device=torch.device("cpu"), max_rows=ROWS - 1)
        short.get_logits_buffer(VOCAB, rows=ROWS - 1)
        self.assertIsNone(self._gather_with(short))


class TestAcceptOnShard(CustomTestCase):
    def _block(self):
        return DraftBlockResult(
            draft_tokens=torch.zeros(2, 3, dtype=torch.int64),
            corrected_logits=torch.zeros(2, 3, WIDTH),
            greedy_mask=torch.zeros(2, dtype=torch.bool),
            temperatures=torch.ones(2),
            greedy_draft=False,
            vocab_shard=VocabShard(start=WIDTH, width=WIDTH, gather=mock.Mock()),
            noise=SimpleNamespace(key=1, offset=torch.zeros(1, dtype=torch.int64)),
        )

    def _accept(self, facts, **kwargs):
        return dspark_verify.accept_draft_tokens(
            candidates=torch.zeros(2, 4, dtype=torch.int64),
            target_logits=torch.zeros(8, WIDTH),
            draft_block=self._block(),
            sampling_info=SimpleNamespace(facts=facts, temperatures=torch.ones(2, 1)),
            draft_input=None,
            gamma=3,
            verify_num_draft_tokens=4,
            **kwargs,
        )

    def test_shard_is_read_at_column_zero_with_the_alignment_hint(self):
        zeros = torch.zeros(2, dtype=torch.int64)
        with mock.patch.object(
            dspark_verify, "accept_sampling_sharded", return_value=(zeros,) * 3
        ) as accept:
            self._accept(SamplingFacts(), target_shard_align=8)
            self._accept(SamplingFacts())
        shard_call, whole_call = accept.call_args_list
        self.assertEqual(shard_call.kwargs["target_col_offset"], 0)
        self.assertEqual(shard_call.kwargs["target_row_align"], 8)
        self.assertIsNone(whole_call.kwargs["target_col_offset"])
        self.assertEqual(whole_call.kwargs["target_row_align"], 1)

    def test_a_shard_needs_the_sharded_sampling_accept(self):
        with self.assertRaises(AssertionError):
            self._accept(SamplingFacts(any_greedy=True), target_shard_align=8)
        with self.assertRaises(AssertionError):
            self._accept(SamplingFacts(need_top_p=True), target_shard_align=8)


# Inkling-2's layout: 8 TP ranks of 25128 columns in a 201024-column row (rank 2 starts on a multiple of 16).
GATE_TP, GATE_RANK, GATE_WIDTH, GATE_VOCAB = 8, 2, 25128, 201024
GATE_WARNING = "SGLANG_INKLING2_DSPARK_SHARDED_VERIFY is set but off: "


class _TargetModel:
    def __init__(self, *modules):
        self._modules = modules

    def modules(self):
        return iter(self._modules)


class _LogitsProcessor:
    """What the gate reads from the target's LogitsProcessor (the worker module's name is patched to this class)."""

    def __init__(self, **attrs):
        self.vocab_size = GATE_VOCAB
        self.final_logit_softcapping = None
        self.do_tensor_parallel_all_gather = True
        self.use_attn_tp_group = False
        self.do_tensor_parallel_all_gather_dp_attn = False
        self.use_fp32_lm_head = True
        self.use_fp32_lm_head_output = False
        self.defer_verify_gather = False
        self.defer_plain_gather = False
        for name, value in attrs.items():
            setattr(self, name, value)


def _gate_worker(
    processor,
    *,
    compact=False,
    simulated=None,
    tp_rank=0,
    width=GATE_WIDTH,
    more_processors=(),
    **attrs,
):
    """What the gate reads from the worker, as a plain stand-in for ``self``."""
    shard = VocabShard(start=GATE_RANK * width, width=width, gather=None)
    worker = SimpleNamespace(
        _sharded_accept=True,
        _vp_shard=None,
        _hosts_draft=True,
        _verify_epilogue=None,
        _simulated_num_correct_drafts=simulated,
        _target_tp_rank=tp_rank,
        _verify_planner=SimpleNamespace(is_compact_mode=compact),
        draft_model=SimpleNamespace(markov_head=SimpleNamespace(vocab_shard=shard)),
        target_worker=SimpleNamespace(
            model_runner=SimpleNamespace(
                model=_TargetModel(processor, *more_processors)
            )
        ),
    )
    vars(worker).update(attrs)
    return worker


def _build_shard_verify(
    worker, *, enabled=True, block_verification=False, observer=False, **parallel_attrs
):
    parallel = SimpleNamespace(
        tp_size=GATE_TP, tp_rank=GATE_RANK, attn_dp_enabled=False, pp_size=1
    )
    vars(parallel).update(parallel_attrs)
    spec = SimpleNamespace(speculative_use_block_verification=block_verification)
    with (
        envs.SGLANG_INKLING2_DSPARK_SHARDED_VERIFY.override(enabled),
        envs.SGLANG_DSPARK_DEBUG_CONFIDENCE_METRICS.override(observer),
        mock.patch.object(dspark_worker_v2, "LogitsProcessor", _LogitsProcessor),
        mock.patch.object(dspark_worker_v2, "get_parallel", return_value=parallel),
        mock.patch.object(dspark_worker_v2, "get_spec", return_value=spec),
    ):
        return DSparkWorkerV2._build_shard_verify(worker)


class TestShardVerifyGate(CustomTestCase):
    """The knob is on only where some step can take the shard; any other configuration, including one where every
    step would gather after the forward (slower than the knob off), is refused once, with its reason, and leaves the
    target forward alone."""

    def test_off_by_default_touches_nothing(self):
        processor = _LogitsProcessor()
        with self.assertNoLogs(dspark_worker_v2.logger, "WARNING"):
            result = _build_shard_verify(_gate_worker(processor), enabled=False)
        self.assertIsNone(result)
        self.assertFalse(processor.defer_verify_gather)

    def test_a_config_whose_steps_can_take_the_shard_enables_it(self):
        for name, (attrs, block_verification) in {
            "fp32 LM head": (dict(), False),
            "fp32 LM-head output": (
                dict(use_fp32_lm_head=False, use_fp32_lm_head_output=True),
                False,
            ),
            "block verification": (dict(), True),
        }.items():
            with self.subTest(name):
                processor = _LogitsProcessor(**attrs)
                result = _build_shard_verify(
                    _gate_worker(processor), block_verification=block_verification
                )
                self.assertIsInstance(result, ShardVerify)
                self.assertIs(result.processor, processor)
                self.assertEqual(result.row_align, 8)
                self.assertTrue(processor.defer_verify_gather)
                self.assertTrue(processor.defer_plain_gather)

    def test_each_refusal_logs_its_reason_once_and_defers_nothing(self):
        cases = {
            "sampling accept off": (
                dict(worker=dict(_sharded_accept=False)),
                "the sampling accept does not run on the vocab shards",
            ),
            "LM-head VP": (
                dict(worker=dict(_vp_shard=object())),
                "LM-head vocabulary parallelism manages verify logits",
            ),
            "verify epilogue": (
                dict(worker=dict(_verify_epilogue=object())),
                "the verify epilogue reads the logits inside the verify graph",
            ),
            "compact verify": (
                dict(worker=dict(compact=True)),
                "compact verify gathers the logits after every forward",
            ),
            "simulated acceptance": (
                dict(worker=dict(simulated=torch.zeros(1, dtype=torch.int64))),
                "simulated acceptance reads the whole-vocab logits",
            ),
            "attention DP": (dict(attn_dp_enabled=True), "attention DP"),
            "pipeline parallel": (dict(pp_size=2), "pipeline parallel"),
            "whole-vocab observer": (
                dict(observer=True),
                "an observer reads the whole-vocab target logits",
            ),
            "two LogitsProcessors": (
                dict(worker=dict(more_processors=[_LogitsProcessor()])),
                "2 target LogitsProcessors",
            ),
            "logits softcap": (
                dict(processor=dict(final_logit_softcapping=30.0)),
                "the logits softcap follows the gather",
            ),
            "bf16 LM-head output": (
                dict(processor=dict(use_fp32_lm_head=False)),
                "the LM head does not output fp32 logits",
            ),
            "attention-TP logits gather": (
                dict(processor=dict(use_attn_tp_group=True)),
                "no plain TP logits gather",
            ),
            "target vocab differs": (
                dict(processor=dict(vocab_size=GATE_VOCAB + 16)),
                "the draft's vocab shard is not the target's",
            ),
            # Rank 0's gathered row is 16-aligned and its 25130-column stride is not a multiple of 4.
            "no row alignment": (
                dict(
                    worker=dict(width=GATE_WIDTH + 2),
                    processor=dict(vocab_size=GATE_TP * (GATE_WIDTH + 2)),
                ),
                "no shard row alignment matches the gathered logits' on every rank",
            ),
        }
        for name, (case, reason) in cases.items():
            with self.subTest(name):
                processor = _LogitsProcessor(**case.pop("processor", {}))
                worker = _gate_worker(processor, **case.pop("worker", {}))
                with self.assertLogs(dspark_worker_v2.logger, "WARNING") as logs:
                    result = _build_shard_verify(worker, **case)
                self.assertIsNone(result)
                # The target forward keeps its in-graph gather: nothing is deferred.
                self.assertFalse(processor.defer_verify_gather)
                self.assertFalse(processor.defer_plain_gather)
                self.assertEqual(len(logs.records), 1)
                self.assertIn(GATE_WARNING + reason, logs.records[0].getMessage())

    def test_only_rank_zero_logs_the_refusal(self):
        processor = _LogitsProcessor(use_fp32_lm_head=False)
        with self.assertNoLogs(dspark_worker_v2.logger, "WARNING"):
            result = _build_shard_verify(_gate_worker(processor, tp_rank=1))
        self.assertIsNone(result)
        self.assertFalse(processor.defer_verify_gather)


# The fallback gather of the stock verify's rows, at Inkling2's 8 TP ranks and a padded vocab with invalid columns.
FB_TP, FB_WIDTH, FB_VALID = 8, 3141, 25000
FB_VOCAB = FB_TP * FB_WIDTH
FB_CHUNK = 16


def _gather_cast_reference(gathered, softcap, output):
    """The Triton gather-cast on the CPU: rank-major [world, rows, width] to vocab-major FP32 [rows, vocab]."""
    assert softcap is None
    world, rows, width = gathered.shape
    full = gathered.permute(1, 0, 2).reshape(rows, world * width)
    return output.copy_(full[: output.shape[0], : output.shape[1]].float())


class _RankMajorGroup:
    """The TP group as one rank sees it: the staging the gather fills is the peers' rows, in rank order, for the
    rows of the local shard that the input is a view of."""

    def __init__(self, peers, local):
        self.world_size = len(peers)
        self.rank_in_group = 2
        self._peers, self._local = peers, local
        self.staging_rows = []
        self.staging_storage = []

    def all_gather_into_tensor(self, out, local):
        rows = local.shape[0]
        row_bytes = local.shape[1] * local.element_size()
        start = (local.data_ptr() - self._local.data_ptr()) // row_bytes
        self.staging_rows.append(out.shape[0] // self.world_size)
        storage = out.untyped_storage()
        self.staging_storage.append((storage.data_ptr(), storage.nbytes()))
        stacked = torch.stack([peer[start : start + rows] for peer in self._peers])
        out.view(self.world_size, rows, -1).copy_(stacked)


def _bits(tensor):
    return tensor.contiguous().view(torch.int32)


class TestDeferredGatherIntoBuffer(CustomTestCase):
    """finish_deferred_gather(out=...): the whole-vocab logits of the fallback land in storage the caller holds (the
    graph's logits buffer), through a rank-major staging of FB_CHUNK rows at a time, bitwise what the one-shot gather
    gives. On a GPU the Triton gather-cast runs for real."""

    def _devices(self):
        return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

    def _peers(self, rows, device):
        generator = torch.Generator(device=device).manual_seed(0)
        peers = (
            torch.randn((FB_TP, rows, FB_WIDTH), generator=generator, device=device) * 3
        )
        # bit patterns a lossy copy would change; one padded column of the last rank is masked afterwards
        peers[:, ::5, 3] = float("inf")
        peers[:, 2::11, 5] = float("nan")
        peers[:, 3::13, 17] = -0.0
        peers[FB_TP - 1, ::3, FB_WIDTH - 1] = float("nan")
        return peers

    def _processor(self, peers):
        with published_topology():
            processor = LogitsProcessor(SimpleNamespace(vocab_size=FB_VOCAB))
        processor.valid_vocab_size = FB_VALID
        processor.final_logit_softcapping = None
        processor._logits_gatherer = lambda x: torch.cat(list(peers), dim=1)
        return processor

    def _run(self, device, rows, **processor_attrs):
        peers = self._peers(rows, device)
        shard = peers[2]
        group = _RankMajorGroup(peers, shard)
        processor = self._processor(peers)
        for name, value in processor_attrs.items():
            setattr(processor, name, value)
        patches = [
            mock.patch.object(
                logits_processor,
                "get_parallel",
                return_value=SimpleNamespace(tp_group=group),
            ),
            mock.patch.object(
                logits_processor, "_DEFERRED_GATHER_CHUNK_ROWS", FB_CHUNK
            ),
        ]
        if device == "cpu":
            patches.append(
                mock.patch.object(
                    logits_processor, "gathered_softcap_logits", _gather_cast_reference
                )
            )
        return processor, shard, group, patches

    def test_into_the_buffer_bitwise_the_one_shot_gather_with_bounded_staging(self):
        for device in self._devices():
            for rows in (1, 7, 64, 2048):
                with self.subTest(device=device, rows=rows):
                    processor, shard, group, patches = self._run(device, rows)
                    buffer = torch.full((rows, FB_VOCAB), 7.0, device=device)
                    with contextlib.ExitStack() as stack:
                        for patch in patches:
                            stack.enter_context(patch)
                        stock = processor.finish_deferred_gather(shard)
                        got = processor.finish_deferred_gather(shard, out=buffer)
                    self.assertEqual(got.data_ptr(), buffer.data_ptr())
                    self.assertTrue(torch.equal(_bits(got), _bits(stock)))
                    self.assertTrue(torch.isneginf(got[:, FB_VALID:]).all().item())
                    # chunks of at most FB_CHUNK rows, one collective each, never rows x vocab of staging
                    self.assertEqual(
                        group.staging_rows,
                        [min(FB_CHUNK, rows - r) for r in range(0, rows, FB_CHUNK)],
                    )
                    self.assertEqual(
                        len(group.staging_rows), math.ceil(rows / FB_CHUNK)
                    )
                    # one staging allocation for every chunk, FB_CHUNK rows of the rank-major layout
                    staging_bytes = FB_TP * min(FB_CHUNK, rows) * FB_WIDTH * 4
                    self.assertEqual(
                        set(group.staging_storage),
                        {(group.staging_storage[0][0], staging_bytes)},
                    )

    def test_a_buffer_that_does_not_fit_is_not_used(self):
        device = self._devices()[-1]
        rows = 20
        for name, make in {
            "dtype": lambda: torch.zeros(
                (rows, FB_VOCAB), dtype=torch.bfloat16, device=device
            ),
            "rows": lambda: torch.zeros((rows - 1, FB_VOCAB), device=device),
            "width": lambda: torch.zeros((rows, FB_VOCAB + 8), device=device),
        }.items():
            with self.subTest(name):
                processor, shard, group, patches = self._run(device, rows)
                buffer = make()
                with contextlib.ExitStack() as stack:
                    for patch in patches:
                        stack.enter_context(patch)
                    stock = processor.finish_deferred_gather(shard)
                    got = processor.finish_deferred_gather(shard, out=buffer)
                self.assertNotEqual(got.data_ptr(), buffer.data_ptr())
                self.assertTrue(torch.equal(_bits(got), _bits(stock)))
                self.assertFalse((buffer == buffer[0, 0]).logical_not().any().item())
                self.assertEqual(group.staging_rows, [])

    def test_softcap_keeps_its_own_gather(self):
        device = "cpu"
        rows = 20
        processor, shard, group, patches = self._run(
            device, rows, final_logit_softcapping=20.0
        )
        buffer = torch.full((rows, FB_VOCAB), 7.0)
        patches[-1] = mock.patch.object(
            logits_processor,
            "gathered_softcap_logits",
            lambda gathered, softcap, output: output.fill_(1.5),
        )
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            got = processor.finish_deferred_gather(shard, out=buffer)
        self.assertNotEqual(got.data_ptr(), buffer.data_ptr())
        self.assertTrue((buffer == 7.0).all().item())


if __name__ == "__main__":
    unittest.main()
