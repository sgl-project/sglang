"""Deferred decode must choose the same collective before any logits consumer."""

import datetime
import tempfile
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.debug_utils.tensor_dump_forward_hook import TensorDumper
from sglang.srt.environ import envs
from sglang.srt.layers import logits_processor
from sglang.srt.layers.logits_processor import (
    LogitsProcessor,
    LogitsProcessorOutput,
    configure_deferred_decode_logits,
    initialize_deferred_decode_logits,
)
from sglang.srt.layers.sampler import Sampler
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.gemma4_mm import Gemma4ForConditionalGeneration
from sglang.srt.models.gemma4_unified import Gemma4UnifiedForConditionalGeneration
from sglang.srt.models.unlimited_ocr_v2_support.greedy_graph import UocrGreedyGraph
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=70, stage="base-a", runner_config="cpu")


def _processor():
    processor = LogitsProcessor.__new__(LogitsProcessor)
    torch.nn.Module.__init__(processor)
    processor.defer_decode_gather = True
    processor.defer_decode_gather_available = True
    processor.beam_trie_output_head = None
    processor.vocab_size = 8
    processor.use_row_gather = False
    processor.final_logit_softcapping = None
    return processor


def _case(full=None, *, allowed=True):
    sampler = Sampler.__new__(Sampler)
    torch.nn.Module.__init__(sampler)
    if full is None:
        full = torch.arange(8, dtype=torch.float32).view(1, 8)
    events = []

    class Processor:
        def finish_deferred_gather(self, local):
            events.append(("gather", local.shape[1]))
            return torch.cat((local, full[:, 4:]), dim=1)

    output = LogitsProcessorOutput(
        next_token_logits=None,
        next_token_logits_shard=full[:, :4].clone(),
        next_token_logits_deferred_processor=Processor(),
    )
    batch = SimpleNamespace(
        sampling_info=SamplingBatchInfo(
            vocab_size=8, device="cpu", facts=SamplingFacts(all_greedy=True)
        ),
        return_logprob=False,
        top_logprobs_nums=[0],
        token_ids_logprobs=[None],
        positions=torch.tensor([0]),
        forward_mode=ForwardMode.DECODE,
    )
    return (
        SamplingPipeline(
            sampler=sampler, watermark=None, sharded_greedy_allowed=allowed
        ),
        output,
        batch,
        events,
    )


class TestDeferredConsumers(CustomTestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        for name in (
            "SGLANG_SANITIZE_NAN_LOGITS",
            "SGLANG_ENABLE_NAN_LOGITS_CHECK",
            "SGLANG_ENABLE_ASYNC_ASSERT",
        ):
            stack.enter_context(getattr(envs, name).override(False))
        stack.enter_context(
            patch("sglang.srt.layers.sampler.SYNC_TOKEN_IDS_ACROSS_TP", False)
        )
        stack.enter_context(patch("sglang.srt.layers.sampler._use_aiter", False))
        stack.enter_context(patch("sglang.srt.layers.sampler._is_hip", True))

    def test_sampling_observer_sees_full_logits_before_grammar(self):
        """Observer activation must never expose a shard as a full vocabulary."""
        for active in (False, True):
            with self.subTest(active=active):
                pipeline, output, batch, _ = _case(allowed=False)
                seen = []

                class Observer:
                    def is_active(self, info):
                        return active

                    def before_grammar(self, logits, info):
                        seen.append(logits.clone())
                        return logits.clone()

                    def after_sample(self, state, ids):
                        torch.testing.assert_close(
                            state, torch.arange(8).float().view(1, 8)
                        )
                        assert ids.tolist() == [7]

                ids = pipeline.sample(
                    output, batch, observer=Observer(), graph_token_ids=None
                )
                self.assertEqual(ids.tolist(), [7])
                torch.testing.assert_close(
                    output.next_token_logits, torch.arange(8).float().view(1, 8)
                )
                self.assertEqual(len(seen), int(active))
                self.assertIsNone(output.next_token_logits_deferred_processor)

    def test_full_logits_consumers_veto_candidate_reduction(self):
        # The normal stages below are mocked only after materialization: each
        # consumer verifies it receives the peer vocabulary before using it.
        for consumer in (
            "logprobs",
            "grammar",
            "penalty",
            "custom",
            "sampling_mask",
            "stochastic",
        ):
            with self.subTest(consumer=consumer):
                pipeline, output, batch, events = _case()
                if consumer == "logprobs":
                    batch.return_logprob = True
                elif consumer == "grammar":
                    batch.sampling_info.grammars = [object()]
                    batch.sampling_info.facts = SamplingFacts(
                        all_greedy=True, grammar=True
                    )
                elif consumer == "penalty":
                    batch.sampling_info.penalties = Mock()
                    batch.sampling_info.facts = SamplingFacts(
                        all_greedy=True, penalties=True
                    )
                elif consumer == "custom":
                    batch.sampling_info.facts = SamplingFacts(
                        all_greedy=True, custom_logit_processor=True
                    )
                elif consumer == "sampling_mask":
                    batch.sampling_info.sampling_mask_batch_indices = torch.tensor([0])
                elif consumer == "stochastic":
                    batch.sampling_info.facts = SamplingFacts(all_greedy=False)

                def check_full(logits, *args, **kwargs):
                    self.assertEqual(logits.shape, (1, 8))

                def sample_full(logits_output, *args, **kwargs):
                    check_full(logits_output.next_token_logits)
                    return torch.tensor([7])

                with (
                    patch(
                        "sglang.srt.sampling.sampling_pipeline._adjust_before_watermark",
                        side_effect=check_full,
                    ),
                    patch(
                        "sglang.srt.sampling.sampling_pipeline._adjust_after_watermark",
                        side_effect=check_full,
                    ),
                    patch.object(pipeline.sampler, "forward", side_effect=sample_full),
                ):
                    ids = pipeline.sample(
                        output, batch, observer=None, graph_token_ids=None
                    )
                self.assertEqual(ids.tolist(), [7])
                self.assertEqual(events, [("gather", 4)])
                self.assertIsNone(output.next_token_logits_deferred_processor)

    def test_frozen_full_logits_consumers_receive_global_vocab(self):
        # Startup vetoes are exercised against the actual runner separately.
        # Here check ordering at the full-logits consumer boundary.
        for consumer in ("watermark", "custom_sampler", "graph_ids"):
            with self.subTest(consumer=consumer):
                pipeline, output, batch, events = _case()
                sampler = Mock(return_value=torch.tensor([7]))
                graph_ids = torch.tensor([6]) if consumer == "graph_ids" else None
                engine = None
                if consumer == "watermark":
                    watermark = Mock()
                    watermark.sample_if_fused.side_effect = lambda logits, **kw: (
                        self.assertEqual(logits.shape, (1, 8)) or torch.tensor([5])
                    )
                    engine = Mock(bind_sample=Mock(return_value=watermark))
                pipeline = SamplingPipeline(sampler=sampler, watermark=engine)
                ids = pipeline.sample(
                    output, batch, observer=None, graph_token_ids=graph_ids
                )
                self.assertEqual(events, [("gather", 4)])
                if consumer == "watermark":
                    watermark.commit.assert_called_once_with(ids)
                elif consumer == "custom_sampler":
                    self.assertEqual(
                        sampler.call_args.args[0].next_token_logits.shape, (1, 8)
                    )
                else:
                    self.assertIs(ids, graph_ids)
                    sampler.assert_not_called()

    def test_tensor_dump_keeps_baseline_tensor_and_labels_deferred_storage(self):
        dumper = TensorDumper.__new__(TensorDumper)
        dumper._current_tensors = {}
        full = torch.arange(8).float().view(1, 8)
        dumper.add_tensor("head", LogitsProcessorOutput(next_token_logits=full))
        assert isinstance(dumper._current_tensors["head"], torch.Tensor)
        torch.testing.assert_close(dumper._current_tensors["head"], full)
        shard = full[:, 4:].contiguous()
        processor = SimpleNamespace(vocab_size=6, final_logit_softcapping=None)
        output = LogitsProcessorOutput(
            next_token_logits=None,
            next_token_logits_shard=shard,
            next_token_logits_deferred_processor=processor,
        )
        group = SimpleNamespace(rank_in_group=1, world_size=2)
        with patch.object(
            logits_processor,
            "get_parallel",
            return_value=SimpleNamespace(tp_group=group),
        ):
            dumper.add_tensor("deferred", output)
        assert "deferred" not in dumper._current_tensors
        torch.testing.assert_close(
            dumper._current_tensors["deferred.next_token_logits_shard"], shard
        )
        layout = dumper._current_tensors["deferred.next_token_logits_shard_layout"]
        assert layout == {
            "valid_width": 2,
            "tp_rank": 1,
            "tp_size": 2,
            "column_offset": 4,
            "padded_width": 4,
            "vocab_size": 6,
            "logit_softcap": None,
        }
        assert output.next_token_logits is None
        assert output.next_token_logits_shard is shard
        assert output.next_token_logits_deferred_processor is processor

    def test_logprobs_only_materializes_once_before_preprocessing(self):
        pipeline, output, batch, events = _case()
        batch.token_ids_logprobs = [[6]]

        def compute(logits_output, *args, preprocess_fn):
            self.assertEqual(logits_output.next_token_logits.shape, (1, 8))
            preprocess_fn(logits_output.next_token_logits)

        pipeline.sampler.compute_logprobs_only = Mock(side_effect=compute)
        pipeline.compute_logprobs_only(output, batch)
        pipeline.compute_logprobs_only(output, batch)
        self.assertEqual(events, [("gather", 4)])
        self.assertIsNone(output.next_token_logits_deferred_processor)

    def test_in_graph_argmax_materializes_before_sampling_and_relay(self):
        _, output, batch, events = _case()
        graph = UocrGreedyGraph(max_bs=1, device="cpu")
        relayed = []
        graph.bind_relay_tail(
            lambda runner, out, forward_batch, num_tokens: relayed.append(
                out.next_token_logits.shape
            )
        )
        graph.capture_tail_hook(None, output, batch, 1)
        self.assertEqual(graph.ids.tolist(), [7])
        self.assertEqual(events, [("gather", 4)])
        self.assertEqual(relayed, [(1, 8)])
        self.assertIsNone(output.next_token_logits_deferred_processor)


def _cpu_local_argmax(logits, cap, valid_width, col_offset, *, torch_compatible):
    # CPU oracle substitutes only the Triton launch in this collective test.
    # Native tests separately verify the actual local reduction and merge.
    assert torch_compatible
    values = logits[:, :valid_width].float()
    if cap:
        values = cap * torch.tanh(values / cap)
    index = values.argmax(-1)
    best = values.gather(1, index[:, None]).squeeze(1)
    return torch.stack((best, (index + col_offset).float()), dim=-1)


def _tp_worker(rank, world, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=30),
    )
    try:

        class Group:
            cpu_group = dist.group.WORLD
            world_size = world
            rank_in_group = rank

            def all_gather_into_tensor(self, output, local):
                dist.all_gather_into_tensor(output, local)

        with (
            patch.object(
                logits_processor,
                "get_parallel",
                return_value=SimpleNamespace(tp_group=Group(), tp_size=world),
            ),
            patch.object(
                logits_processor, "softcap_row_argmax", side_effect=_cpu_local_argmax
            ),
            patch.object(logits_processor, "is_hip", return_value=False),
            patch("sglang.srt.layers.sampler.SYNC_TOKEN_IDS_ACROSS_TP", False),
            patch("sglang.srt.layers.sampler._is_hip", True),
            patch("sglang.srt.layers.sampler._use_aiter", False),
            envs.SGLANG_SANITIZE_NAN_LOGITS.override(False),
            envs.SGLANG_ENABLE_NAN_LOGITS_CHECK.override(False),
            envs.SGLANG_ENABLE_ASYNC_ASSERT.override(False),
        ):
            for veto_rank in (None, 0, world - 1, None):
                processor = _processor()
                processor.defer_decode_gather = False
                processor._logits_gatherer = lambda local: torch.cat(
                    _all_gather(local, world), dim=-1
                )
                pipeline, _, batch, _ = _case()
                width = 8 // world
                full = torch.arange(8, dtype=torch.float32).view(1, 8)
                observer = None
                if rank == veto_rank:
                    observer = Mock(
                        is_active=Mock(side_effect=[False, True]),
                        before_grammar=Mock(return_value=None),
                    )
                    observer.before_grammar.side_effect = lambda logits, info: (
                        torch.testing.assert_close(logits, full) or None
                    )

                class Model(torch.nn.Module):
                    supports_deferred_decode_logits = True

                model = Model()
                model.logits_processor = processor
                with (
                    patch.object(logits_processor, "is_hip", return_value=True),
                    patch.object(
                        dist, "all_reduce", wraps=dist.all_reduce
                    ) as agreement,
                ):
                    allowed = initialize_deferred_decode_logits(
                        model, local_allowed=observer is None
                    )
                    assert agreement.call_count == 1
                pipeline = SamplingPipeline(
                    sampler=pipeline.sampler,
                    watermark=None,
                    sharded_greedy_allowed=allowed,
                )
                for _ in range(2):
                    output = LogitsProcessorOutput(
                        next_token_logits=None,
                        next_token_logits_shard=full[
                            :, rank * width : (rank + 1) * width
                        ].contiguous(),
                        next_token_logits_deferred_processor=processor,
                    )
                    with patch.object(
                        dist,
                        "all_reduce",
                        side_effect=AssertionError("per-step CPU agreement"),
                    ):
                        ids = pipeline.sample(
                            output, batch, observer=observer, graph_token_ids=None
                        )
                    assert ids.tolist() == [7]
                    assert output.next_token_logits_deferred_processor is None
                    assert (output.next_token_logits is None) == (veto_rank is None)
                    if veto_rank is not None:
                        torch.testing.assert_close(output.next_token_logits, full)
    finally:
        dist.destroy_process_group()


def _all_gather(local, world):
    peers = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(peers, local)
    return peers


def _suppression_worker(rank, world, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world
    )
    try:
        full = torch.arange(8, dtype=torch.float32).view(1, 8)
        local = full[:, rank * 4 : (rank + 1) * 4].contiguous()
        processor = _processor()
        processor.do_tensor_parallel_all_gather = True
        processor.do_tensor_parallel_all_gather_dp_attn = False
        processor.use_attn_tp_group = processor.use_tp_lm_head_all_to_all = False
        processor.defer_verify_gather = False
        processor.verify_lm_head = processor.final_logit_softcapping = (
            processor.logit_scale
        ) = None
        processor._gather_dp_attn_hidden_states = lambda hidden, metadata: (
            hidden,
            hidden,
        )
        processor._compute_lm_head = lambda *a, **kw: local
        processor._logits_gatherer = lambda x: torch.cat(_all_gather(x, world), -1)
        # Substitute the CPU device gate; all authorization and real full-logit
        # gather/copy behavior still run through the producing processor.
        processor._can_defer_decode_gather = lambda *a: processor.defer_decode_gather
        processor._can_use_tp_lm_head_all_to_all = lambda *a: False
        model = Gemma4UnifiedForConditionalGeneration.__new__(
            Gemma4UnifiedForConditionalGeneration
        )
        torch.nn.Module.__init__(model)
        model.logits_processor = processor
        model.register_buffer("_suppress_idx", torch.tensor([2, 6]))
        metadata = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            next_token_logits_buffer=None,
            decode_deferred_gather=False,
        )
        with (
            envs.SGLANG_ENABLE_SHARDED_GREEDY_DECODE.override(True),
            patch.object(
                Gemma4ForConditionalGeneration,
                "supports_deferred_decode_logits",
                True,
                create=True,
            ),
            patch.object(
                logits_processor,
                "get_forward",
                return_value=SimpleNamespace(scoped=lambda **kw: nullcontext()),
            ),
        ):
            assert not configure_deferred_decode_logits(model)
            logits = processor._get_logits(torch.ones(1, 4), None, metadata)
            assert not metadata.decode_deferred_gather
            output = LogitsProcessorOutput(next_token_logits=logits)
            with patch.object(
                Gemma4ForConditionalGeneration, "forward", return_value=output
            ):
                actual = model()
            assert actual.next_token_logits.shape == (1, 8)
            assert actual.next_token_logits_shard is None
            expected = full.clone()
            expected[:, [2, 6]] = torch.finfo(expected.dtype).min
            torch.testing.assert_close(actual.next_token_logits, expected)
    finally:
        dist.destroy_process_group()


class TestProducingModelCapability(CustomTestCase):
    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(), "CPU Gloo required"
    )
    def test_actual_suppression_model_under_tp2_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                _suppression_worker,
                args=(2, str(Path(directory) / "rendezvous")),
                nprocs=2,
                join=True,
            )


class TestDistributedConsumers(CustomTestCase):
    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(), "CPU Gloo required"
    )
    def test_rank_local_observer_freezes_fallback_even_while_inactive(self):
        for world in (2, 4):
            with self.subTest(world=world), tempfile.TemporaryDirectory() as directory:
                mp.spawn(
                    _tp_worker,
                    args=(world, str(Path(directory) / "rendezvous")),
                    nprocs=world,
                    join=True,
                )


if __name__ == "__main__":
    unittest.main()
