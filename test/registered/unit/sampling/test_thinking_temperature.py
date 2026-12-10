"""CPU coverage for phase-aware reasoning sampling."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch
from pydantic import ValidationError

from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    CompletionRequest,
    ResponsesRequest,
)
from sglang.srt.entrypoints.openai.serving_completions import OpenAIServingCompletion
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.sampler import Sampler
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL, SamplingParams
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool, SamplingRows
from sglang.srt.sampling.thinking_temperature import (
    ThinkingPhase,
    resolve_thinking_delimiters,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def make_req(prompt, *, temperature=0.0, thinking=0.9, top_k=TOP_K_ALL):
    return SimpleNamespace(
        origin_input_ids=list(prompt),
        output_ids=[],
        sampling_params=SamplingParams(
            temperature=temperature, thinking_temperature=thinking, top_k=top_k
        ),
        thinking_phase=(
            ThinkingPhase([10, 11], [12, 13]) if thinking is not None else None
        ),
        grammar=None,
        custom_logit_processor=None,
        return_sampling_mask=False,
        sampling_logprobs_mode=None,
    )


def rows_for(reqs):
    params = [r.sampling_params for r in reqs]
    top_ks = [p.top_k for p in params]
    return SamplingRows(
        temperatures=torch.tensor([[p.temperature] for p in params]),
        top_ps=torch.ones(len(reqs)),
        top_ks=torch.tensor(top_ks, dtype=torch.int32),
        min_ps=torch.zeros(len(reqs)),
        facts=SamplingFacts.from_top_ks(
            min(top_ks), max(top_ks), need_top_p=False, need_min_p=False
        ),
        sampling_seeds=None,
        penalties=None,
        watermark=None,
        logit_bias=None,
        has_thinking_temperature=any(r.thinking_phase is not None for r in reqs),
    )


class TestThinkingTemperature(unittest.TestCase):
    def test_params(self):
        for value in (None, 0.0, 0.9, 1.5):
            params = SamplingParams(thinking_temperature=value)
            params.verify(100)
        for value in (-0.1, float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(
                ValueError, "thinking_temperature"
            ):
                SamplingParams(thinking_temperature=value).verify(100)
        self.assertEqual(SamplingParams(temperature=0, top_k=7).top_k, 1)
        params = SamplingParams(temperature=0, thinking_temperature=0.9, top_k=7)
        self.assertEqual((params.temperature, params.top_k), (0, 7))
        params.verify(100)

    def test_incremental_multitoken_blocks(self):
        req = make_req([1, 10, 11])
        phase = req.thinking_phase

        def active():
            return phase.active_params(
                req.sampling_params, req.origin_input_ids, req.output_ids
            )

        self.assertEqual(active(), (0.9, TOP_K_ALL))
        self.assertTrue(phase.in_thinking)
        req.output_ids.extend([6, 12])
        self.assertEqual(active(), (0.9, TOP_K_ALL))
        req.output_ids.append(13)
        self.assertEqual(active(), (1.0, 1))
        self.assertFalse(phase.in_thinking)
        req.output_ids.extend([10, 11])
        self.assertEqual(active(), (0.9, TOP_K_ALL))
        req.output_ids.extend([12, 13, 10, 11, 12, 13])
        self.assertEqual(active(), (1.0, 1))
        # No consuming the same output twice; a reset discards old state.
        self.assertEqual(active(), (1.0, 1))
        req.output_ids.clear()
        self.assertEqual(active(), (0.9, TOP_K_ALL))

    def test_output_starts_and_enters_thinking(self):
        req = make_req([1, 10], temperature=0.6, thinking=0.0, top_k=7)
        phase = req.thinking_phase
        self.assertEqual(
            phase.active_params(req.sampling_params, req.origin_input_ids, []),
            (0.6, 7),
        )
        self.assertEqual(
            phase.active_params(req.sampling_params, req.origin_input_ids, [11]),
            (1.0, 1),
        )
        self.assertEqual(
            phase.active_params(
                req.sampling_params, req.origin_input_ids, [11, 12, 13]
            ),
            (0.6, 7),
        )

    def test_server_parser_delimiters(self):
        params = SamplingParams(thinking_temperature=0.9)
        with self.assertRaisesRegex(ValueError, "--reasoning-parser"):
            resolve_thinking_delimiters(params, None, None, 100)
        tokenizer = SimpleNamespace(
            encode=lambda tag, **kwargs: {"<think>": [10, 11], "</think>": [12, 13]}[
                tag
            ]
        )
        resolve_thinking_delimiters(params, "qwen3", tokenizer, 100)
        params.normalize(None)
        params = msgspec.msgpack.decode(
            msgspec.msgpack.encode(params), type=SamplingParams
        )
        phase = ThinkingPhase.from_params(params)
        self.assertEqual(phase.active_params(params, [10, 11], []), (0.9, TOP_K_ALL))
        self.assertFalse(ThinkingPhase.from_params(SamplingParams()))

    def test_protocol(self):
        chat = ChatCompletionRequest(
            messages=[{"role": "user", "content": "Hello"}], thinking_temperature=0.9
        )
        self.assertEqual(chat.to_sampling_params([], {})["thinking_temperature"], 0.9)
        completion = CompletionRequest(prompt="Hello", thinking_temperature=0)
        self.assertEqual(
            OpenAIServingCompletion._build_sampling_params(None, completion)[
                "thinking_temperature"
            ],
            0,
        )
        responses = ResponsesRequest(input="Hello", thinking_temperature=0)
        self.assertEqual(responses.to_sampling_params()["thinking_temperature"], 0)
        with self.assertRaises(ValidationError):
            CompletionRequest(prompt="Hello", thinking_temperature=float("nan"))

    def test_tokenizer_manager_validation(self):
        module = "sglang.srt.managers.tokenizer_manager"
        manager = SimpleNamespace(
            tokenizer=SimpleNamespace(
                encode=lambda tag, **kwargs: {"<think>": [10], "</think>": [11]}[tag]
            ),
            model_config=SimpleNamespace(token_id_vocab_size=100),
        )
        params = SamplingParams(thinking_temperature=0.9)
        serving = SimpleNamespace(reasoning_parser=None)
        spec = SimpleNamespace(speculative_algorithm=None)
        with (
            patch(f"{module}.get_serving", return_value=serving),
            patch(f"{module}.get_spec", return_value=spec),
            patch(
                f"{module}.get_exec",
                return_value=SimpleNamespace(dllm=SimpleNamespace(dllm_algorithm=None)),
            ),
            patch(
                f"{module}.get_parallel",
                return_value=SimpleNamespace(pp_size=1, attn_dp_enabled=False),
            ),
            patch(
                f"{module}.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch(f"{module}.watermark_request_enabled", return_value=False),
        ):
            with self.assertRaisesRegex(ValueError, "--reasoning-parser"):
                TokenizerManager._configure_thinking_temperature(manager, params)
            serving.reasoning_parser = "qwen3"
            TokenizerManager._configure_thinking_temperature(manager, params)
            self.assertTrue(ThinkingPhase.from_params(params))
            spec.speculative_algorithm = "EAGLE"
            with self.assertRaisesRegex(ValueError, "speculative decoding"):
                TokenizerManager._configure_thinking_temperature(manager, params)

    def test_schedule_batch_filter_and_merge(self):
        pool_module = "sglang.srt.sampling.sampling_params_pool"
        config = SimpleNamespace(
            features=SimpleNamespace(
                watermark_algorithm=None, enable_custom_logit_processor=False
            ),
            deterministic=SimpleNamespace(enable_deterministic_inference=False),
        )
        first = make_req([10, 11], top_k=7)
        second = make_req([], temperature=0.4, thinking=None)
        for slot, req in enumerate((first, second), 1):
            req.kv = SimpleNamespace(req_pool_idx=slot)
            req.filler_seed = 0
            req.penalty_index = None
            req.logit_bias_entries = None
            req.return_logprob = False
            req.return_hidden_states_mode = CaptureHiddenMode.NULL

        def make_batch(reqs):
            slots = torch.tensor([req.kv.req_pool_idx for req in reqs])
            return ScheduleBatch(
                reqs=reqs,
                device="cpu",
                model_config=SimpleNamespace(is_encoder_decoder=False),
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=slots,
                req_pool_indices_cpu=slots.clone(),
                seq_lens=torch.ones(len(reqs), dtype=torch.long),
                orig_seq_lens=torch.ones(len(reqs), dtype=torch.long),
                sampling_info=SamplingBatchInfo(vocab_size=100, device="cpu"),
            )

        with (
            patch(f"{pool_module}.get_exec", return_value=config),
            patch(f"{pool_module}.num_watermark_fields", return_value=0),
            patch(
                "sglang.srt.sampling.sampling_batch_info.get_exec", return_value=config
            ),
        ):
            pool = SamplingParamsPool(num_rows=4, vocab_size=100, device="cpu")
            pool.write([first, second])
            scheduler = SimpleNamespace(sampling_params_pool=pool)
            batch = make_batch([first, second])

            def launch():
                Scheduler._set_sampling_launch_state(scheduler, batch)
                return batch.sampling_info.top_ks.tolist()

            self.assertEqual(launch(), [7, TOP_K_ALL])
            cached = batch.decode_rows
            first.output_ids.extend([12, 13])
            self.assertEqual(launch(), [1, TOP_K_ALL])
            self.assertIs(batch.decode_rows, cached)
            batch.filter_batch(keep_indices=[1])
            self.assertEqual(launch(), [TOP_K_ALL])
            self.assertFalse(batch.sampling_info.has_thinking_temperature)
            batch.merge_batch(make_batch([first]))
            self.assertEqual(launch(), [TOP_K_ALL, 1])
            self.assertTrue(batch.sampling_info.has_thinking_temperature)
            # The overlap event loop must retire the old result before it
            # computes the next phase.
            self.assertTrue(Scheduler.should_process_last_batch_early(scheduler, batch))

    def test_launch_rows_follow_request_order_and_do_not_mutate_cached_rows(self):
        req = make_req([10, 11], top_k=7)
        normal = make_req([], temperature=0.3, thinking=None)
        info = SamplingBatchInfo(vocab_size=100, device="cpu")
        config = SimpleNamespace(
            features=SimpleNamespace(enable_custom_logit_processor=False)
        )
        with patch(
            "sglang.srt.sampling.sampling_batch_info.get_exec", return_value=config
        ):
            rows = rows_for([req, normal])
            info.set_launch_state([req, normal], rows, num_prefill_rows=2)
            torch.testing.assert_close(
                info.temperatures[:, 0], torch.tensor([0.9, 0.3])
            )
            self.assertEqual(info.top_ks.tolist(), [7, TOP_K_ALL])
            req.output_ids.extend([12, 13])
            info.set_launch_state([req, normal], rows, num_prefill_rows=0)
            self.assertEqual(info.top_ks.tolist(), [1, TOP_K_ALL])
            self.assertEqual(rows.top_ks.tolist(), [7, TOP_K_ALL])
            self.assertTrue(info.facts.any_greedy)
            # Filtering leaves the request's tracker intact; merging rebuilds
            # rows in the new batch order.
            info.set_launch_state([req], rows_for([req]), num_prefill_rows=0)
            self.assertTrue(info.facts.all_greedy)
            info.set_launch_state(
                [normal, req], rows_for([normal, req]), num_prefill_rows=0
            )
            self.assertEqual(info.top_ks.tolist(), [TOP_K_ALL, 1])
            self.assertFalse(info.facts.all_greedy)
            normal_rows = rows_for([normal])
            info.set_launch_state([normal], normal_rows, num_prefill_rows=0)
            self.assertIs(info.temperatures, normal_rows.temperatures)
            self.assertIs(info.top_ks, normal_rows.top_ks)

    def test_cpu_sampler_changes_distribution_and_greedy(self):
        reqs = [make_req([10, 11], thinking=2.0) for _ in range(256)]
        info = SamplingBatchInfo(vocab_size=2, device="cpu")
        config = SimpleNamespace(
            features=SimpleNamespace(
                enable_custom_logit_processor=False, sampling_mask_max_tokens=1024
            ),
            deterministic=SimpleNamespace(
                rl_on_policy_target=None, enable_deterministic_inference=False
            ),
            kernel=SimpleNamespace(sampling_backend="pytorch"),
        )
        parallel = SimpleNamespace(tp_group=SimpleNamespace(device_group=None))
        with (
            patch(
                "sglang.srt.sampling.sampling_batch_info.get_exec", return_value=config
            ),
            patch("sglang.srt.layers.sampler.get_exec", return_value=config),
            patch("sglang.srt.layers.sampler.get_parallel", return_value=parallel),
            patch(
                "sglang.srt.layers.sampler.is_dp_attention_enabled", return_value=False
            ),
        ):
            sampler = Sampler()

            def sample():
                info.set_launch_state(reqs, rows_for(reqs), num_prefill_rows=0)
                output = LogitsProcessorOutput(
                    next_token_logits=torch.tensor([[1.0, 0.0]] * len(reqs))
                )
                tokens = sampler.forward(
                    output,
                    info,
                    True,
                    [0] * len(reqs),
                    [None] * len(reqs),
                    torch.zeros(len(reqs), dtype=torch.long),
                )
                self.assertTrue(torch.isfinite(output.next_token_logprobs).all())
                return tokens

            torch.manual_seed(42)
            self.assertGreater(sample().sum().item(), 30)
            for req in reqs[:128]:
                req.output_ids.extend([12, 13])
            mixed = sample()
            self.assertEqual(mixed[:128].sum().item(), 0)
            self.assertGreater(mixed[128:].sum().item(), 15)
            self.assertTrue(info.facts.any_greedy)
            for req in reqs[128:]:
                req.output_ids.extend([12, 13])
            self.assertEqual(sample().sum().item(), 0)
            self.assertTrue(info.facts.all_greedy)


if __name__ == "__main__":
    unittest.main()
