import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.dllm.algorithm.gemma4_renoise import Gemma4Renoise, _sample_denoiser
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.dllm.overlap import needs_batch_result, run_overlap
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _config(*, block_size=3, fdfo=False, **algorithm_config):
    return DllmConfig(
        algorithm="Gemma4Renoise",
        algorithm_config=algorithm_config,
        block_size=block_size,
        mask_id=-1,
        max_running_requests=8,
        first_done_first_out_mode=fdfo,
        requires_separate_context_encoding=True,
    )


def _batch(rids, block_size, *, sampling_seeds=None, encoder=False, empty=False):
    sampling_info = (
        None
        if sampling_seeds is None
        else SimpleNamespace(sampling_seeds=torch.tensor(sampling_seeds))
    )
    num_tokens = 0 if empty else len(rids) * block_size
    return SimpleNamespace(
        batch_size=len(rids),
        input_ids=torch.full((num_tokens,), -1, dtype=torch.long),
        rids=list(rids),
        sampling_info=sampling_info,
        forward_mode=(ForwardMode.EXTEND if encoder else ForwardMode.DLLM_EXTEND),
        input_embeds=None,
        dllm_input_preparation_state=None,
        dllm_prompt_mask=None,
    )


class _ScaledEmbedding(torch.nn.Embedding):
    def __init__(self, weight, scale):
        super().__init__(*weight.shape)
        with torch.no_grad():
            self.weight.copy_(weight)
        self.embed_scale = scale


class _FakeRunner:
    def __init__(self, vocab_size=4, hidden_size=3):
        weight = torch.arange(vocab_size * hidden_size, dtype=torch.float32).view(
            vocab_size, hidden_size
        )
        self.embedding = _ScaledEmbedding(weight / 10, 1.5)
        self.prepared_signals = []
        self.model = SimpleNamespace(
            get_input_embeddings=lambda: self.embedding,
            prepare_dllm_input_embeds=self.prepare_dllm_input_embeds,
        )
        self.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                text_config=SimpleNamespace(vocab_size=vocab_size)
            )
        )
        self.records = []

    def prepare_dllm_input_embeds(self, input_ids, signal):
        self.prepared_signals.append(None if signal is None else signal.clone())
        input_embeds = self.embedding(input_ids)
        if signal is not None:
            input_embeds = input_embeds + signal
        return input_embeds

    def forward(self, forward_batch, pp_proxy_tensors=None):
        self.records.append(
            {
                "input_ids": forward_batch.input_ids.clone(),
                "input_embeds": forward_batch.input_embeds.clone(),
                "self_conditioning": self.prepared_signals[-1],
            }
        )
        vocab_size = self.model_config.hf_config.text_config.vocab_size
        logits = torch.zeros(forward_batch.input_ids.numel(), vocab_size)
        logits[:, 0] = 3
        return SimpleNamespace(
            logits_output=SimpleNamespace(full_logits=logits), can_run_graph=False
        )


class TestGemma4Renoise(unittest.TestCase):
    def _initialize(self, algorithm, batch, vocab_size=4, hidden_size=3):
        weight = torch.arange(vocab_size * hidden_size, dtype=torch.float32).view(
            vocab_size, hidden_size
        )
        algorithm.vocab_size = vocab_size
        algorithm.embed_tokens = _ScaledEmbedding(weight / 10, 1.5)
        states = algorithm.init_step_state(batch)
        runner = _FakeRunner(vocab_size=vocab_size, hidden_size=hidden_size)
        runner.embedding = algorithm.embed_tokens
        runner.model.get_input_embeddings = lambda: runner.embedding
        algorithm.prepare_inputs(runner, batch, states)
        return states

    @patch("sglang.srt.dllm.config.ModelConfig.from_server_args")
    def test_prefill_budget_must_fit_one_canvas(self, model_config):
        """A canvas wider than the pass budget would wait forever after prefill."""
        model_config.return_value = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["DiffusionGemmaForBlockDiffusion"], canvas_length=256
            )
        )
        args = SimpleNamespace(
            dllm_algorithm="Gemma4Renoise",
            model_path="dummy",
            revision=None,
            max_running_requests=1,
            max_prefill_tokens=255,
            dllm_algorithm_config=None,
            dllm_fdfo=True,
        )
        with self.assertRaisesRegex(ValueError, "Gemma4Renoise.*max_prefill_tokens"):
            DllmConfig.from_server_args(args)

        args.max_prefill_tokens = 256
        self.assertEqual(DllmConfig.from_server_args(args).block_size, 256)

    def test_overlap_preserves_renoise_state_across_reorder_and_early_exit(self):
        # Row a runs once, row b joins it, then a finishes one step before b.
        for confidence, steps in [(1.0, 2), (0.0, 4)]:
            config = _config(
                fdfo=True, max_denoising_steps=4, confidence_threshold=confidence
            )
            ref, opt = Gemma4Renoise(config), Gemma4Renoise(config)
            serial, async_runner = _FakeRunner(), _FakeRunner()
            reqs = {
                rid: SimpleNamespace(
                    dllm_block=None,
                    get_extend_ids=lambda: [0] * 3,
                    inflight_steps=1,
                    finished=lambda: False,
                )
                for rid in ("a", "b")
            }
            carried = {}
            for i in range(steps + 1):
                ids = ["a"] if i == 0 else ["b"] if i == steps else ["b", "a"]
                batch = SimpleNamespace(reqs=[reqs[r] for r in ids], dllm_config=config)
                _, outputs, lengths, state, _ = ref.run(
                    serial, _batch(ids, 3), [carried.get(r) for r in ids]
                )
                with (
                    patch.object(
                        torch.Tensor, "tolist", side_effect=AssertionError("early D2H")
                    ),
                    patch.object(
                        torch.Tensor, "item", side_effect=AssertionError("early scalar")
                    ),
                ):
                    result = run_overlap(opt, async_runner, _batch(ids, 3), batch)
                self.assertEqual(
                    result.dllm_block_done.tolist(), [n > 0 for n in lengths]
                )
                self.assertEqual(needs_batch_result(batch), any(lengths))
                for j, rid in enumerate(ids):
                    block = reqs[rid].dllm_block
                    self.assertEqual(block.can_launch(reqs[rid]), not lengths[j])
                    if lengths[j]:
                        self.assertEqual(result.next_token_ids[j].tolist(), outputs[j])
                        self.assertTrue(block.consume(reqs[rid], outputs[j], True))
                        self.assertIsNone(block.canvas)
                    else:
                        self.assertEqual(block.canvas["step"], state[j]["step"])
                        for name in (
                            "current",
                            "argmax",
                            "history",
                            "self_conditioning",
                        ):
                            torch.testing.assert_close(
                                block.canvas[name], state[j][name], rtol=0, atol=0
                            )
                        torch.testing.assert_close(
                            block.canvas["generator"].get_state(),
                            state[j]["generator"].get_state(),
                        )
                        carried[rid] = state[j]
                torch.testing.assert_close(
                    serial.records[-1], async_runner.records[-1], rtol=0, atol=0
                )

    def test_overlap_never_queues_past_first_step_stop(self):
        for kwargs in (
            dict(max_denoising_steps=1),
            dict(stability_threshold=0, confidence_threshold=1.0),
        ):
            alg = Gemma4Renoise(_config(fdfo=True, **kwargs))
            req = SimpleNamespace(dllm_block=None, get_extend_ids=lambda: [0] * 3)
            result = alg.run_overlap(
                _FakeRunner(), _batch(["a"], 3), SimpleNamespace(reqs=[req])
            )
            self.assertTrue(req.dllm_block.may_finish)
            self.assertEqual(result.dllm_block_done.tolist(), [True])

    def test_sampling_matches_multinomial_and_advances_request_rng(self):
        probabilities = torch.randn(64, 128).softmax(dim=-1)
        for seed in (0, 42, 12345):
            with self.subTest(seed=seed):
                generator = torch.Generator().manual_seed(seed)
                reference_generator = torch.Generator().manual_seed(seed)
                actual = _sample_denoiser(probabilities, generator)
                expected = torch.multinomial(
                    probabilities, num_samples=1, generator=reference_generator
                ).squeeze(-1)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(
                    generator.get_state(), reference_generator.get_state()
                )

    def test_configure_server_args_allows_quantized_checkpoints(self):
        hf_config = SimpleNamespace(
            tie_word_embeddings=True,
            text_config=SimpleNamespace(tie_word_embeddings=True),
        )
        for quant in ("compressed-tensors", "fp8", "modelopt_fp4"):
            quant_args = SimpleNamespace(
                device="cuda",
                _model_config=SimpleNamespace(hf_config=hf_config, quantization=quant),
                model_path="diffusiongemma",
                pp_size=1,
                dcp_size=1,
                attn_cp_size=1,
                attention_backend="triton",
                prefill_attention_backend=None,
                decode_attention_backend=None,
                disable_radix_cache=False,
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.FULL),
                    prefill=PhaseConfig(backend=Backend.DISABLED),
                ),
                chunked_prefill_size=128,
            )
            Gemma4Renoise.configure_server_args(quant_args)
            self.assertTrue(resolving_view(quant_args).disable_radix_cache)

    def test_request_rng_is_invariant_to_batch_order(self):
        values = dict(
            max_denoising_steps=4,
            stopping_config={
                "confidence_threshold": 1e-12,
                "stability_threshold": 10,
            },
        )
        first = Gemma4Renoise(_config(block_size=2, **values))
        second = Gemma4Renoise(_config(block_size=2, **values))
        first_batch = _batch(["alpha", "beta"], 2)
        second_batch = _batch(["beta", "alpha"], 2)
        first_states = self._initialize(first, first_batch, vocab_size=5)
        second_states = self._initialize(second, second_batch, vocab_size=5)

        logits_by_rid = {
            "alpha": torch.tensor([[3.0, 1.0, 0.0, -1.0, -2.0]] * 2),
            "beta": torch.tensor([[-1.0, 0.0, 1.0, 2.0, 3.0]] * 2),
        }
        first_logits = torch.cat([logits_by_rid[rid] for rid in first_batch.rids])
        second_logits = torch.cat([logits_by_rid[rid] for rid in second_batch.rids])
        first.step(first_batch, first_logits, first_states)
        second.step(second_batch, second_logits, second_states)

        first_by_rid = dict(zip(first_batch.rids, first_states))
        second_by_rid = dict(zip(second_batch.rids, second_states))
        for rid in first_by_rid:
            left, right = first_by_rid[rid], second_by_rid[rid]
            self.assertEqual(left["step"], right["step"])
            torch.testing.assert_close(
                left["generator"].get_state(), right["generator"].get_state()
            )
            for key in ("current", "argmax", "self_conditioning"):
                torch.testing.assert_close(left[key], right[key])

    def test_max_step_completion_is_idempotent(self):
        algorithm = Gemma4Renoise(
            _config(
                block_size=2,
                max_denoising_steps=2,
                stopping_config={
                    "confidence_threshold": 1e-12,
                    "stability_threshold": 10,
                },
                seed=5,
            )
        )
        batch = _batch(["request"], 2)
        state = self._initialize(algorithm, batch, vocab_size=4)[0]
        logits = torch.tensor([[0.0, 1.0, 2.0, 3.0]] * 2)

        self.assertEqual(algorithm.step(batch, logits, [state]), [False])
        self.assertEqual(algorithm.step(batch, logits, [state]), [True])
        self.assertEqual(state["step"], 0)
        self.assertTrue(state["finished"])
        self.assertIsNone(state["self_conditioning"])
        torch.testing.assert_close(state["current"], state["argmax"])
        final = state["current"].clone()

        self.assertEqual(algorithm.step(batch, logits, [state]), [True])
        self.assertEqual(state["step"], 0)
        torch.testing.assert_close(state["current"], final)


if __name__ == "__main__":
    unittest.main()
