import hashlib
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.dllm.algorithm.flung_sde import (
    BLOCK_SEED_STRIDE,
    FIXED_SAMPLER,
    FlungSDE,
    block_seed,
    clean_probabilities,
    flung_schedule,
)
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.models.flung import FlungModel
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

BLOCK_SIZE = 128
HIDDEN_SIZE = 8
MAX_RUNNING_REQUESTS = 8
VOCAB_SIZE = 16
SCRIPTED_MARGIN = 10.0
INPUT_WEIGHT = 0.01


def _config(*, fdfo=False, **algorithm_config):
    return DllmConfig(
        algorithm="FlungSDE",
        algorithm_config=algorithm_config,
        block_size=BLOCK_SIZE,
        mask_id=-1,
        max_running_requests=MAX_RUNNING_REQUESTS,
        first_done_first_out_mode=fdfo,
        requires_separate_context_encoding=True,
    )


def _batch(rids, block_starts, seeds=None, temperature=0.3, top_p=0.9, top_k=TOP_K_ALL):
    batch_size = len(rids)
    return SimpleNamespace(
        batch_size=batch_size,
        input_ids=torch.zeros(batch_size * BLOCK_SIZE, dtype=torch.long),
        positions=torch.cat(
            [torch.arange(start, start + BLOCK_SIZE) for start in block_starts]
        ),
        rids=list(rids),
        forward_mode=ForwardMode.DLLM_EXTEND,
        sampling_info=SimpleNamespace(
            sampling_seeds=None if seeds is None else torch.tensor(seeds),
            temperatures=torch.full((batch_size, 1), temperature),
            top_ps=torch.full((batch_size,), top_p),
            top_ks=torch.full((batch_size,), top_k, dtype=torch.int32),
        ),
        input_embeds=None,
        dllm_prompt_mask=None,
    )


class _FakeModel:
    def __init__(self):
        generator = torch.Generator().manual_seed(0)
        self.config = SimpleNamespace(hidden_size=HIDDEN_SIZE)
        self.noise_levels = torch.zeros(MAX_RUNNING_REQUESTS, 2)
        self.self_cond_hints = torch.zeros(
            MAX_RUNNING_REQUESTS * BLOCK_SIZE, HIDDEN_SIZE
        )
        self.table = torch.nn.functional.normalize(
            torch.randn(VOCAB_SIZE, HIDDEN_SIZE, generator=generator), dim=-1
        )
        self.input_weight = torch.randn(
            2 * HIDDEN_SIZE, VOCAB_SIZE, generator=generator
        )
        self.estimates = 0

    def expected_state(self, probs):
        self.estimates += 1
        return (probs @ self.table) * 1.2


class _FakeRunner:
    """Each request's argmax follows `argmax_script[rid][k]` at its k-th forward
    (the last entry repeats); the inputs move the logits by less than the margin."""

    dtype = torch.float32

    def __init__(self, argmax_script):
        self.model = _FakeModel()
        self.argmax_script = argmax_script
        self.forwards = {rid: 0 for rid in argmax_script}
        self.inputs = {rid: [] for rid in argmax_script}
        self.buffer_addresses = set()

    def forward(self, forward_batch, pp_proxy_tensors=None):
        model = self.model
        self.buffer_addresses.add(
            (model.self_cond_hints.data_ptr(), model.noise_levels.data_ptr())
        )
        x = forward_batch.input_embeds.view(-1, BLOCK_SIZE, HIDDEN_SIZE)
        hint = model.self_cond_hints[: x.shape[0] * BLOCK_SIZE].view(
            -1, BLOCK_SIZE, HIDDEN_SIZE
        )
        rows = []
        for index, rid in enumerate(forward_batch.rids):
            self.inputs[rid].append(
                (
                    x[index].clone(),
                    hint[index].clone(),
                    tuple(self.model.noise_levels[index].tolist()),
                )
            )
            script = self.argmax_script[rid]
            token = script[min(self.forwards[rid], len(script) - 1)]
            self.forwards[rid] += 1
            logits = (
                torch.cat([x[index], hint[index]], dim=-1) @ self.model.input_weight
            )
            logits = logits * INPUT_WEIGHT
            logits[:, token] += SCRIPTED_MARGIN
            rows.append(logits)
        return SimpleNamespace(
            logits_output=SimpleNamespace(full_logits=torch.cat(rows)),
            can_run_graph=False,
        )


class _RecordingFlungSDE(FlungSDE):
    def init_step_state(self, forward_batch):
        self.states = super().init_step_state(forward_batch)
        return self.states


class TestFlungSchedule(unittest.TestCase):
    def test_backtrack_keeps_the_path_marginal(self):
        for steps in (2, 32, 64):
            with self.subTest(steps=steps):
                grid = torch.linspace(1.0, FIXED_SAMPLER["t_min"], steps + 1).tolist()
                schedule = flung_schedule(steps, torch.device("cpu"))
                self.assertEqual(len(schedule), steps)
                self.assertEqual(schedule[0].noise_level, 1.0)
                for t, t_next, step in zip(grid[:-1], grid[1:], schedule):
                    self.assertTrue(
                        math.isclose(
                            step.noise_std**2 + (step.keep * t) ** 2,
                            step.noise_level**2,
                            rel_tol=1e-12,
                        )
                    )
                    self.assertGreaterEqual(step.noise_level, t)
                    self.assertEqual(step.ref_noise_level, t_next)

    def test_every_level_stays_above_the_euler_cutoff(self):
        schedule = flung_schedule(64, torch.device("cpu"))
        lowest = min(step.ref_noise_level for step in schedule)
        self.assertGreater(lowest, FIXED_SAMPLER["eps_min"])


class TestCleanProbabilities(unittest.TestCase):
    def test_matches_the_dense_nucleus(self):
        logits = torch.randn(4, 50, generator=torch.Generator().manual_seed(1))
        for temperature, top_p in ((0.3, 0.9), (1.0, 0.5), (0.7, 1.0)):
            with self.subTest(temperature=temperature, top_p=top_p):
                scaled = (logits / temperature).double()
                expected = torch.zeros_like(scaled)
                for row in range(scaled.shape[0]):
                    order = scaled[row].argsort(descending=True)
                    probs = scaled[row].softmax(dim=-1)[order]
                    kept = order[probs.cumsum(dim=0) - probs <= top_p]
                    expected[row, kept] = scaled[row, kept].softmax(dim=-1)
                actual = clean_probabilities(logits, temperature, top_p)
                torch.testing.assert_close(actual.double(), expected, atol=1e-6, rtol=0)

    def test_temperature_zero_puts_all_mass_on_the_argmax(self):
        logits = torch.tensor([[0.0, 2.0, 1.0], [3.0, 0.0, 0.0]])
        probs = clean_probabilities(logits, 0.0, 0.9)
        torch.testing.assert_close(
            probs, torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        )

    def test_keeps_the_top_token_when_it_exceeds_top_p(self):
        logits = torch.tensor([[10.0, 0.0, 0.0]])
        probs = clean_probabilities(logits, 1.0, 0.5)
        torch.testing.assert_close(probs, torch.tensor([[1.0, 0.0, 0.0]]))


class TestFlungSDE(unittest.TestCase):
    def _run_sync(self, argmax_script, block_starts, seeds, **algorithm_config):
        algorithm = _RecordingFlungSDE(_config(**algorithm_config))
        runner = _FakeRunner(argmax_script)
        rids = list(argmax_script)
        batch = _batch(rids, block_starts, seeds)
        _, next_token_ids, _, _, _ = algorithm.run(runner, batch)
        committed = {rid: ids.tolist() for rid, ids in zip(rids, next_token_ids)}
        forwards = {rid: state.step for rid, state in zip(rids, algorithm.states)}
        return committed, forwards, runner

    def _run_fdfo(self, argmax_script, block_starts, seeds, **algorithm_config):
        algorithm = FlungSDE(_config(fdfo=True, **algorithm_config))
        runner = _FakeRunner(argmax_script)
        start_of = dict(zip(argmax_script, block_starts))
        seed_of = dict(zip(argmax_script, seeds))
        carried = {rid: None for rid in argmax_script}
        committed, forwards = {}, {rid: 0 for rid in argmax_script}
        while carried:
            rids = list(carried)
            batch = _batch(
                rids, [start_of[rid] for rid in rids], [seed_of[rid] for rid in rids]
            )
            _, next_token_ids, accepted, states, _ = algorithm.run(
                runner, batch, [carried[rid] for rid in rids]
            )
            for rid, ids, length, state in zip(rids, next_token_ids, accepted, states):
                forwards[rid] += 1
                if length:
                    committed[rid] = ids
                    del carried[rid]
                else:
                    carried[rid] = state
        return committed, forwards, runner

    def test_early_stop_needs_stable_stop_plus_one_equal_argmaxes(self):
        committed, forwards, runner = self._run_sync(
            {"a": [3]}, [100], [7], steps=64, stable_stop=4
        )
        self.assertEqual(forwards, {"a": 5})
        self.assertEqual(committed["a"], [3] * BLOCK_SIZE)
        self.assertEqual(runner.model.estimates, 4)

    def test_a_changed_argmax_resets_the_count(self):
        _, forwards, _ = self._run_sync(
            {"a": [0, 1, 2, 3]}, [100], [7], steps=64, stable_stop=4
        )
        self.assertEqual(forwards, {"a": 8})

    def test_last_step_commits_without_an_estimate(self):
        committed, forwards, runner = self._run_sync(
            {"a": [0, 1, 2, 3, 4, 5]}, [100], [7], steps=6, stable_stop=0
        )
        self.assertEqual(forwards, {"a": 6})
        self.assertEqual(committed["a"], [5] * BLOCK_SIZE)
        self.assertEqual(runner.model.estimates, 5)

    def test_sync_and_fdfo_agree(self):
        script = {"fast": [2, 5], "slow": [0, 1, 2, 3, 4, 6]}
        block_starts, seeds = [100, 356], [7, -3]
        sync_ids, sync_forwards, sync_runner = self._run_sync(
            script, block_starts, seeds, steps=64, stable_stop=2
        )
        fdfo_ids, fdfo_forwards, fdfo_runner = self._run_fdfo(
            script, block_starts, seeds, steps=64, stable_stop=2
        )
        self.assertEqual(sync_forwards, {"fast": 4, "slow": 8})
        self.assertEqual(fdfo_forwards, sync_forwards)
        self.assertEqual(fdfo_ids, sync_ids)
        for rid, count in sync_forwards.items():
            sync_inputs = sync_runner.inputs[rid][:count]
            fdfo_inputs = fdfo_runner.inputs[rid]
            self.assertEqual(len(fdfo_inputs), count)
            for (x, hint, levels), (fx, fhint, flevels) in zip(
                sync_inputs, fdfo_inputs
            ):
                torch.testing.assert_close(x, fx, atol=0, rtol=0)
                torch.testing.assert_close(hint, fhint, atol=0, rtol=0)
                self.assertEqual(levels, flevels)

    def test_inputs_are_written_into_the_model_buffers(self):
        # A captured CUDA graph reads the hints and noise levels at these addresses.
        _, forwards, runner = self._run_sync(
            {"a": [0, 1, 2], "b": [4]}, [100, 356], [7, 8], steps=64, stable_stop=2
        )
        self.assertEqual(forwards, {"a": 5, "b": 3})
        model = runner.model
        self.assertEqual(
            runner.buffer_addresses,
            {(model.self_cond_hints.data_ptr(), model.noise_levels.data_ptr())},
        )

    def test_first_forward_sees_pure_noise_and_no_hint(self):
        _, _, runner = self._run_sync({"a": [1]}, [100], [7], stable_stop=1)
        x, hint, levels = runner.inputs["a"][0]
        self.assertEqual(levels[0], 1.0)
        self.assertEqual(hint.abs().max().item(), 0.0)
        generator = torch.Generator().manual_seed(block_seed(7, 100))
        start = torch.randn((BLOCK_SIZE, HIDDEN_SIZE), generator=generator)
        backtrack = torch.randn((BLOCK_SIZE, HIDDEN_SIZE), generator=generator)
        step = flung_schedule(64, torch.device("cpu"))[0]
        torch.testing.assert_close(
            x, step.keep * start + step.noise_std * backtrack, atol=0, rtol=0
        )

    def test_block_noise_depends_on_seed_and_block_start(self):
        algorithm = FlungSDE(_config())
        algorithm.model = _FakeModel()
        batch = _batch(["a", "b", "c", "d"], [100, 228, 100, 100], [7, 7, 8, 7])
        states = algorithm.init_step_state(batch)
        self.assertFalse(torch.equal(states[0].x, states[1].x))
        self.assertFalse(torch.equal(states[0].x, states[2].x))
        torch.testing.assert_close(states[0].x, states[3].x, atol=0, rtol=0)
        self.assertEqual(block_seed(7, 100), (7 + 100 * BLOCK_SEED_STRIDE) % (1 << 64))
        self.assertEqual(block_seed(-1, 0), (1 << 64) - 1)

    def test_unseeded_requests_draw_from_their_rids(self):
        algorithm = FlungSDE(_config())
        algorithm.model = _FakeModel()
        states = algorithm.init_step_state(_batch(["a", "b", "a"], [100, 100, 100]))
        self.assertFalse(torch.equal(states[0].x, states[1].x))
        torch.testing.assert_close(states[0].x, states[2].x, atol=0, rtol=0)
        rid_seed = int.from_bytes(
            hashlib.blake2b(b"a", digest_size=8).digest(), "little"
        )
        generator = torch.Generator().manual_seed(block_seed(rid_seed, 100))
        expected = torch.randn((BLOCK_SIZE, HIDDEN_SIZE), generator=generator)
        torch.testing.assert_close(states[0].x, expected, atol=0, rtol=0)

    def test_requests_keep_their_temperature_and_top_p(self):
        algorithm = FlungSDE(_config())
        algorithm.model = _FakeModel()
        states = algorithm.init_step_state(
            _batch(["a"], [100], [7], temperature=0.5, top_p=0.75)
        )
        self.assertEqual(states[0].temperature, 0.5)
        self.assertEqual(states[0].top_p, 0.75)

    def test_greedy_requests_sample_at_temperature_zero(self):
        algorithm = FlungSDE(_config())
        algorithm.model = _FakeModel()
        # SGLang turns temperature 0 into top_k 1 and temperature 1.
        states = algorithm.init_step_state(
            _batch(["a"], [100], [7], temperature=1.0, top_k=1)
        )
        self.assertEqual(states[0].temperature, 0.0)


class TestFlungSDEValidation(unittest.TestCase):
    @staticmethod
    def _request(**sampling):
        params = dict(
            frequency_penalty=0.0,
            presence_penalty=0.0,
            repetition_penalty=1.0,
            min_new_tokens=0,
            min_p=0.0,
            top_k=TOP_K_ALL,
            sampling_seed=None,
            logit_bias=None,
            json_schema=None,
            regex=None,
            ebnf=None,
            structural_tag=None,
        )
        params.update(sampling)
        return SimpleNamespace(
            sampling_params=SimpleNamespace(**params),
            return_logprob=False,
            logprob=SimpleNamespace(top_logprobs_num=0, token_ids_logprob=None),
            return_flat_raw_top_logprobs=False,
            custom_logit_processor=None,
            return_sampling_mask=False,
        )

    def test_accepts_seed_temperature_and_top_p(self):
        self.assertIsNone(FlungSDE.validate_request(self._request(sampling_seed=5)))

    def test_accepts_temperature_zero(self):
        self.assertIsNone(FlungSDE.validate_request(self._request(top_k=1)))

    def test_refuses_what_the_sampler_ignores(self):
        for sampling in (
            {"top_k": 5},
            {"repetition_penalty": 1.1},
            {"min_p": 0.1},
            {"regex": "a+"},
        ):
            with self.subTest(**sampling):
                self.assertIsNotNone(
                    FlungSDE.validate_request(self._request(**sampling))
                )
        request = self._request()
        request.return_logprob = True
        self.assertIn("return_logprob", FlungSDE.validate_request(request))

    def test_refuses_bad_settings(self):
        for algorithm_config in (
            {"steps": 1},
            {"steps": 8, "stable_stop": 9},
            {"stable_stop": -1},
            {"steps": 64.0},
            {"threshold": 0.9},
        ):
            with self.subTest(**algorithm_config):
                with self.assertRaises(ValueError):
                    FlungSDE(_config(**algorithm_config))
        config = _config()
        config.block_size = 64
        with self.assertRaises(ValueError):
            FlungSDE(config)


class TestFlungWeightUpdates(unittest.TestCase):
    def test_direct_update_is_refused_before_any_write(self):
        model = FlungModel.__new__(FlungModel)
        nn.Module.__init__(model)
        model.self_cond_proj = nn.Linear(2, 2, bias=False)
        original = model.self_cond_proj.weight.detach().clone()
        updater = WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=lambda *args, **kwargs: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: None,
        )
        with patch(
            "sglang.srt.weight_cache.utils.get_model",
            return_value=SimpleNamespace(weight_cache_mode="off"),
        ):
            result = updater.update_weights_from_tensor(
                [("self_cond_proj.weight", torch.zeros_like(original))],
                load_format="direct",
            )
        self.assertEqual(result, (False, FlungModel._direct_weight_update_error))
        self.assertTrue(torch.equal(model.self_cond_proj.weight, original))


if __name__ == "__main__":
    unittest.main()
