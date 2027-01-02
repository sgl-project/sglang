import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.dllm.algorithm.gemma4_renoise import (
    Gemma4Renoise,
    _CanvasExchange,
    _denoiser_statistics,
    _sample_denoiser,
    _shard_statistics,
)
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.dllm.overlap import needs_batch_result, run_overlap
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
    def test_shard_statistics_preserves_position_and_temperature_order(self):
        # One owned canvas still belongs to a multi-canvas global batch.
        module = "sglang.srt.dllm.algorithm.gemma4_renoise"
        logits = torch.arange(3 * 4 * 7).float().view(3, 4, 7).sin()
        temperatures = torch.tensor([0.4, 0.6, 0.8])
        for k in (1, 3):
            with patch(
                f"{module}._compiled_shard_statistics", wraps=_denoiser_statistics
            ) as compute:
                actual = _shard_statistics(logits[:k], temperatures[:k])
            self.assertEqual(compute.call_args.args[0].shape, (2 * k, 2, 7))
            expected = _denoiser_statistics(logits[:k], temperatures[:k])
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_small_batches_finish_logits_before_sampling(self):
        from sglang.srt.models.gemma4_diffusion import _RenoiseLogitsProcessor

        with patch(
            "sglang.srt.models.gemma4_diffusion.LogitsProcessor.__init__",
            return_value=None,
        ):
            config = SimpleNamespace(text_config=None)
            self.assertEqual(_RenoiseLogitsProcessor(config).gather_limit, 8 * 256)
            config.canvas_length = 128
            self.assertEqual(_RenoiseLogitsProcessor(config).gather_limit, 8 * 128)
        processor = SimpleNamespace(gather_limit=8, _gather_softcap_fused=Mock())
        small = torch.empty(8, 16, dtype=torch.bfloat16)
        large = torch.empty(9, 16, dtype=torch.bfloat16)
        finish = _RenoiseLogitsProcessor._finish_logits
        self.assertIs(finish(processor, large, None, False), large)
        self.assertIs(
            finish(processor, small, None, False),
            processor._gather_softcap_fused.return_value,
        )
        processor._gather_softcap_fused.assert_called_once_with(small, None, False)

    def test_new_rows_are_contiguous_and_owners_survive_refill(self):
        group = SimpleNamespace(world_size=4, rank_in_group=0)
        states = [{} for _ in range(11)]
        initial = _CanvasExchange(states, group)
        self.assertTrue(initial.in_order)
        self.assertEqual(initial.counts, [3, 3, 3, 2])
        survivors = [states[i] for i in (9, 8, 7, 6, 1)]
        refill = _CanvasExchange(survivors + [{} for _ in range(7)], group)
        self.assertEqual(refill.counts, [3] * 4)
        self.assertEqual([s["sample_rank"] for s in survivors], [3, 2, 2, 2, 0])

    def test_exchange_preserves_order_and_empty_ranks(self):
        # Simulate the two directions of all-to-all on a small vocabulary.
        for owners in ([1, None, 0, 1, 0], [1], [0, 0, 1]):
            states = [{} if i is None else {"sample_rank": i} for i in owners]
            n = len(states)
            full = torch.arange(n * 3 * 8, dtype=torch.float32).view(n, 3, 8)
            for rank in range(2):
                group = SimpleNamespace(
                    world_size=2, rank_in_group=rank, device_group=None
                )
                plan = _CanvasExchange(states, group)
                k = len(plan.rows)
                local = full.chunk(2, dim=-1)[rank].contiguous()
                expected = full[plan.rows]
                packed = torch.cat(expected.chunk(2, dim=-1))

                def exchange(dst, src, sizes_out, sizes_in, *, group):
                    self.assertTrue(src.is_contiguous())
                    if src.dtype == torch.float32:
                        self.assertEqual((sizes_out, sizes_in), ([k, k], plan.counts))
                        torch.testing.assert_close(src, local[plan.order])
                        dst.copy_(packed)
                    else:
                        self.assertEqual((sizes_out, sizes_in), (plan.counts, [k, k]))
                        torch.testing.assert_close(src, packed.bfloat16())
                        dst.copy_(local[plan.order])

                with patch.object(
                    torch.distributed, "all_to_all_single", side_effect=exchange
                ):
                    logits = plan.gather_logits(local)
                    torch.testing.assert_close(logits, expected)
                    restored = plan.scatter_probs(logits, torch.bfloat16)
                    torch.testing.assert_close(restored, local.bfloat16())
                # A gather must not change which rank supplies a stop decision.
                with patch(
                    "sglang.srt.dllm.algorithm.gemma4_renoise.tensor_model_parallel_all_reduce",
                    side_effect=lambda x: x,
                ):
                    decisions = torch.arange(n) + 1
                    torch.testing.assert_close(
                        plan.replicate(decisions, partitioned=False),
                        plan.replicate(decisions[plan.rows]),
                    )
            for owner, state in zip(owners, states):
                if owner is not None:
                    self.assertEqual(state["sample_rank"], owner)

    def test_sampling_owner_follows_canvas_after_reorder(self):
        # Simulate the contributions of two TP ranks. Each row must use
        # exactly the same random draws as a single unsharded sampler.
        module = "sglang.srt.dllm.algorithm.gemma4_renoise"
        alg = Gemma4Renoise(_config(fdfo=True))
        alg.vocab_size = 11
        alg.embed_tokens = SimpleNamespace(tp_size=2)
        inputs = _batch(["a", "b", "c"], 3)
        reference, *ranks = [alg.init_step_state(inputs) for _ in range(3)]
        gen = torch.Generator().manual_seed(17)
        for order in ([0, 1], [1, 2, 0], [1]):
            probs = torch.rand(len(order), 3, 11, generator=gen)
            entropy = torch.rand(len(order), 3, generator=gen)
            expected = [reference[i] for i in order]
            alg._sample_canvas(expected, entropy, probs)
            target = torch.stack([row["current"] for row in expected])
            contributions = []
            for rank, rows in enumerate(ranks):
                current = [rows[i] for i in order]
                with (
                    patch(
                        module + ".tensor_model_parallel_all_reduce",
                        return_value=target,
                    ) as reduce,
                ):
                    layout = _CanvasExchange(
                        current, SimpleNamespace(world_size=2, rank_in_group=rank)
                    )
                    if len(order) > 1:
                        alg._sample_canvas(
                            current,
                            entropy[layout.rows],
                            probs[layout.rows],
                            layout,
                            partitioned=True,
                        )
                    else:
                        alg._sample_canvas(current, entropy, probs, layout)
                contributions.append(reduce.call_args.args[0])
                for state, ref in zip(current, expected):
                    torch.testing.assert_close(state["current"], ref["current"])
                    if state["sample_rank"] == rank:
                        torch.testing.assert_close(
                            state["generator"].get_state(), ref["generator"].get_state()
                        )
            torch.testing.assert_close(sum(contributions), target)

    def test_tp_sampling_preserves_finished_canvas(self):
        alg = Gemma4Renoise(_config(block_size=2, fdfo=True))
        alg.vocab_size = 4
        batch = _batch(["finished", "active", "remote_finished"], 2)
        committed = torch.tensor([3, 1])
        for partitioned in (False, True):
            with self.subTest(partitioned=partitioned):
                states = alg.init_step_state(batch)
                for done in (states[0], states[2]):
                    done.update(
                        finished=True, current=committed.clone(), argmax=committed
                    )
                rng = states[0]["generator"].get_state()
                layout = _CanvasExchange(
                    states, SimpleNamespace(world_size=2, rank_in_group=0)
                )
                n = len(layout.rows) if partitioned else len(states)
                probs = torch.zeros(n, 2, 4)
                probs[:, :, 2] = 1
                # Rank 1 owns only the last, finished row and contributes zeros.
                with patch(
                    "sglang.srt.dllm.algorithm.gemma4_renoise.tensor_model_parallel_all_reduce",
                    side_effect=lambda x: x,
                ):
                    alg._sample_canvas(
                        states,
                        torch.zeros(n, 2),
                        probs,
                        layout,
                        partitioned=partitioned,
                    )
                alg._write_input_ids(batch, states)
                torch.testing.assert_close(states[0]["generator"].get_state(), rng)
                self.assertEqual(batch.input_ids.tolist(), [3, 1, 2, 2, 3, 1])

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

    def test_overlap_uses_owner_results_after_small_batch_gather(self):
        # Rank 1 has full logits but rank 0 owns the only remaining canvas.
        alg = Gemma4Renoise(_config(fdfo=True, max_denoising_steps=2))
        runner = _FakeRunner()
        runner.model.logits_processor = SimpleNamespace(shard_renoise_rows=True)
        req = SimpleNamespace(dllm_block=None, get_extend_ids=lambda: [0] * 3)
        batch = SimpleNamespace(reqs=[req])
        group = SimpleNamespace(world_size=2, rank_in_group=1)
        module = "sglang.srt.dllm.algorithm.gemma4_renoise"
        argmax = torch.tensor([[1, 3, 2]])
        sampled = torch.tensor([[2, 1, 1]])
        entropy = torch.zeros(1)
        with (
            patch(
                f"{module}.get_parallel", return_value=SimpleNamespace(tp_group=group)
            ),
            patch(
                f"{module}.tensor_model_parallel_all_reduce",
                side_effect=[entropy, argmax, sampled, entropy, argmax],
            ),
            patch(
                f"{module}._sample_denoiser", side_effect=AssertionError("not owner")
            ),
        ):
            first = alg.run_overlap(runner, _batch(["a"], 3), batch)
            self.assertEqual(first.dllm_block_done.tolist(), [False])
            last = alg.run_overlap(runner, _batch(["a"], 3), batch)
        torch.testing.assert_close(runner.records[-1]["input_ids"], sampled.flatten())
        self.assertEqual(last.dllm_block_done.tolist(), [True])
        torch.testing.assert_close(last.next_token_ids, argmax)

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
