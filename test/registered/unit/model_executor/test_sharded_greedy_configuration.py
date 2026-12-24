"""A startup veto on one TP rank must preserve full logits on every rank."""

import datetime
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.environ import envs
from sglang.srt.layers import logits_processor, sampler
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner_components import sharded_greedy
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _startup_worker(rank, world, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        full = torch.arange(8, dtype=torch.float32).view(1, 8)
        local = full[:, rank * 4 : (rank + 1) * 4].contiguous()
        group = SimpleNamespace(cpu_group=dist.group.WORLD)

        def gather_logits(shard):
            peers = [torch.empty_like(shard) for _ in range(world)]
            dist.all_gather(peers, shard)
            return torch.cat(peers, -1)

        with (
            ExitStack() as stack,
            patch.object(logits_processor, "is_hip", return_value=True),
            patch.object(
                logits_processor,
                "get_parallel",
                return_value=SimpleNamespace(tp_group=group, tp_size=world),
            ),
            patch.object(
                sharded_greedy,
                "get_parallel",
                return_value=SimpleNamespace(tp_rank=rank),
            ),
            patch.object(sampler, "_is_hip", True),
            patch.object(sampler, "_disable_aiter_greedy_sample", False),
        ):
            stack.enter_context(envs.SGLANG_ENABLE_SHARDED_GREEDY_DECODE.override(True))
            for flag in (
                envs.SGLANG_SANITIZE_NAN_LOGITS,
                envs.SGLANG_ENABLE_NAN_LOGITS_CHECK,
                envs.SGLANG_ENABLE_ASYNC_ASSERT,
                envs.SGLANG_TRACE_LOGITS_E2E,
                envs.SGLANG_TRACE_LOGITS_E2E_SYNC,
            ):
                stack.enter_context(flag.override(False))
            for veto_rank, veto in (
                (None, None),
                (0, "custom_sampler"),
                (1, "custom_sampler"),
                (0, "greedy_contract"),
                (1, "greedy_contract"),
            ):

                class Model(torch.nn.Module):
                    supports_deferred_decode_logits = True

                model = Model()
                with (
                    published_topology(),
                    patch.object(logits_processor, "get_parallel", get_parallel),
                ):
                    processor = LogitsProcessor(
                        SimpleNamespace(vocab_size=8), skip_all_gather=True
                    )
                processor.defer_decode_gather_available = True
                processor.defer_decode_gather = processor.defer_verify_gather = False
                processor.vocab_size = 8
                processor.valid_vocab_size = None
                processor.beam_trie_output_head = processor.final_logit_softcapping = (
                    None
                )
                processor.verify_lm_head = processor.logit_scale = None
                processor._lm_head_vp_group = None
                processor.do_tensor_parallel_all_gather = True
                processor.do_tensor_parallel_all_gather_dp_attn = False
                processor.use_attn_tp_group = processor.use_tp_lm_head_all_to_all = (
                    False
                )
                processor._gather_dp_attn_hidden_states = lambda hidden, meta: (
                    hidden,
                    hidden,
                )
                processor._compute_lm_head = lambda *a, **kw: local
                processor._logits_gatherer = gather_logits
                # Replace the CPU device gate, retaining startup and output policy.
                processor._can_defer_decode_gather = lambda *a: (
                    processor.defer_decode_gather
                )
                processor._can_use_tp_lm_head_all_to_all = lambda *a: False
                model.logits_processor = processor

                class CustomSampler(sampler.Sampler):
                    pass

                sampler_type = (
                    CustomSampler
                    if rank == veto_rank and veto == "custom_sampler"
                    else sampler.Sampler
                )
                with (
                    published_topology(),
                    get_parallel().override(
                        tp_group=SimpleNamespace(device_group=dist.group.WORLD)
                    ),
                ):
                    sampling = sampler_type()
                with patch.object(
                    sampler,
                    "_use_aiter",
                    rank == veto_rank and veto == "greedy_contract",
                ):
                    pipeline = sharded_greedy.ShardedGreedyConfiguration().freeze(
                        model=model,
                        sampling_pipeline=SamplingPipeline(
                            sampler=sampling, watermark=None
                        ),
                        sampling_observer=None,
                        forward_observer=None,
                        forward_hooks=None,
                        uocr_greedy_graph=None,
                        hf_config=SimpleNamespace(architectures=["GptOssForCausalLM"]),
                    )
                metadata = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    next_token_logits_buffer=None,
                    logits_in_lm_head_dtype=False,
                    decode_deferred_gather=False,
                )
                actual = processor._get_logits(torch.ones(1, 4), None, metadata)
                if veto_rank is None:
                    torch.testing.assert_close(actual, local)
                    assert metadata.decode_deferred_gather
                else:
                    torch.testing.assert_close(actual, full)
                    assert not metadata.decode_deferred_gather
                    assert actual.argmax(-1).tolist() == [7]
                assert pipeline.sharded_greedy_allowed == (veto_rank is None)
    finally:
        dist.destroy_process_group()


class _NonTorchModel:
    """Like the MLX runner's stand-in model: a plain class without modules()."""

    @staticmethod
    def forward():
        pass


class TestStartupVeto(CustomTestCase):
    def test_option_off_skips_startup_collective(self):
        """Disabled decode deferral must not add a collective or touch the model."""
        module_model = torch.nn.Module()
        with published_topology():
            processor = LogitsProcessor(
                SimpleNamespace(vocab_size=8), skip_all_gather=True
            )
        processor.defer_decode_gather_available = True
        # A value only startup could change: the disabled option must not touch it.
        processor.defer_decode_gather = True
        module_model.logits_processor = processor
        with (
            published_topology(),
            get_parallel().override(tp_group=SimpleNamespace(device_group=None)),
        ):
            sampling = sampler.Sampler()
        pipeline = SamplingPipeline(sampler=sampling, watermark=None)
        with (
            envs.SGLANG_ENABLE_SHARDED_GREEDY_DECODE.override(False),
            patch.object(logits_processor, "is_hip", return_value=True),
            patch.object(
                logits_processor,
                "get_parallel",
                return_value=SimpleNamespace(
                    tp_size=2, tp_group=SimpleNamespace(cpu_group=object())
                ),
            ),
            patch.object(
                dist,
                "all_reduce",
                side_effect=AssertionError("option-off startup entered a collective"),
            ),
        ):
            for model in (module_model, _NonTorchModel()):
                for current in (None, pipeline):
                    with self.subTest(
                        model=type(model).__name__,
                        has_sampling_pipeline=current is not None,
                    ):
                        configuration = sharded_greedy.ShardedGreedyConfiguration()
                        actual = configuration.freeze(
                            model=model,
                            sampling_pipeline=current,
                            sampling_observer=None,
                            forward_observer=None,
                            forward_hooks=None,
                            uocr_greedy_graph=None,
                            hf_config=SimpleNamespace(
                                architectures=["GptOssForCausalLM"]
                            ),
                        )
                        self.assertIs(actual, current)
                        self.assertTrue(processor.defer_decode_gather)
                        configuration.check_observer_change(
                            observer=object(), previous=None
                        )

    def test_option_on_local_eligibility(self):
        """Forward hooks and a non-Torch model (MLX) keep full logits at startup."""

        class Model(torch.nn.Module):
            supports_deferred_decode_logits = True

        with (
            published_topology(),
            get_parallel().override(tp_group=SimpleNamespace(device_group=None)),
        ):
            sampling = sampler.Sampler()
        with (
            ExitStack() as stack,
            envs.SGLANG_ENABLE_SHARDED_GREEDY_DECODE.override(True),
            patch.object(logits_processor, "is_hip", return_value=False),
            patch.object(
                sharded_greedy,
                "get_parallel",
                return_value=SimpleNamespace(tp_rank=0),
            ),
            patch.object(sampler, "_is_hip", True),
            patch.object(sampler, "_use_aiter", False),
        ):
            # CI sets some of these (SGLANG_ENABLE_ASYNC_ASSERT); each one vetoes.
            for flag in (
                envs.SGLANG_SANITIZE_NAN_LOGITS,
                envs.SGLANG_ENABLE_NAN_LOGITS_CHECK,
                envs.SGLANG_ENABLE_ASYNC_ASSERT,
                envs.SGLANG_TRACE_LOGITS_E2E,
                envs.SGLANG_TRACE_LOGITS_E2E_SYNC,
            ):
                stack.enter_context(flag.override(False))
            for name, model, forward_hooks, expected in (
                ("eligible", Model(), None, True),
                ("forward_hooks", Model(), [{"target_modules": ["*"]}], False),
                ("non_torch_model", _NonTorchModel(), None, False),
            ):
                with self.subTest(name):
                    if isinstance(model, torch.nn.Module):
                        with published_topology():
                            processor = LogitsProcessor(
                                SimpleNamespace(vocab_size=8), skip_all_gather=True
                            )
                        processor.defer_decode_gather_available = True
                        model.logits_processor = processor
                    pipeline = sharded_greedy.ShardedGreedyConfiguration().freeze(
                        model=model,
                        sampling_pipeline=SamplingPipeline(
                            sampler=sampling, watermark=None
                        ),
                        sampling_observer=None,
                        forward_observer=None,
                        forward_hooks=forward_hooks,
                        uocr_greedy_graph=None,
                        hf_config=SimpleNamespace(architectures=["GptOssForCausalLM"]),
                    )
                    self.assertEqual(pipeline.sharded_greedy_allowed, expected)
                    if isinstance(model, torch.nn.Module):
                        self.assertEqual(processor.defer_decode_gather, expected)

    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(), "CPU Gloo required"
    )
    def test_rank_local_veto_preserves_full_logits_on_all_ranks(self):
        """Either rank's sampler veto must preserve full logits before token choice."""
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                _startup_worker,
                args=(2, str(Path(directory) / "rendezvous")),
                nprocs=2,
                join=True,
            )


if __name__ == "__main__":
    unittest.main()
