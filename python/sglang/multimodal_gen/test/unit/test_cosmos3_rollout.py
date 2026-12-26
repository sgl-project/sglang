# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Cosmos3 RL rollout path: rollout scheduler grid
selection, the denoise loop on the serving scheduler and on a stopped rollout
schedule, and fused-parameter shard-id plumbing in the weights updater."""

import types
import unittest
from contextlib import nullcontext
from unittest import mock

import torch

from sglang.multimodal_gen.configs.post_training.rl_rollout import PRIMARY_STREAM
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_unipc_multistep import (
    FlowUniPCMultistepScheduler,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages import (
    cosmos3,
)
from sglang.multimodal_gen.runtime.post_training.rollout_scheduler import (
    prepare_rollout_request_scheduler,
)
from sglang.multimodal_gen.runtime.post_training.weights_updater import (
    _load_weights_into_module,
)

NUM_STEPS = 16
NUM_TRAIN_TIMESTEPS = 1000


def _serving_scheduler() -> FlowUniPCMultistepScheduler:
    """Mirror the Cosmos3 checkpoint's serving scheduler (UniPC, flow
    prediction) with the T2I per-mode flow_shift default applied."""
    scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=NUM_TRAIN_TIMESTEPS)
    scheduler.set_shift(3.0)
    scheduler.set_timesteps(NUM_STEPS, device="cpu")
    return scheduler


def _rollout_batch() -> types.SimpleNamespace:
    return types.SimpleNamespace(rollout=True, scheduler=None, timesteps=None)


def _prepare(serving, batch, explicit_shift):
    prepare_rollout_request_scheduler(
        batch,
        serving,
        explicit_shift=explicit_shift,
        num_inference_steps=NUM_STEPS,
        device=torch.device("cpu"),
    )


class TestPrepareRolloutRequestScheduler(unittest.TestCase):
    def test_inherits_serving_grid_without_explicit_shift(self):
        serving = _serving_scheduler()
        batch = _rollout_batch()

        _prepare(serving, batch, None)

        self.assertIsInstance(batch.scheduler, FlowMatchEulerDiscreteScheduler)
        self.assertIsNot(batch.scheduler, serving)
        # Serving grid inherited verbatim, terminal sigma re-appended as 0.
        torch.testing.assert_close(
            batch.scheduler.sigmas[:-1].float(),
            serving.sigmas[:-1].float(),
            atol=1e-6,
            rtol=0,
        )
        self.assertEqual(batch.scheduler.sigmas[-1].item(), 0.0)
        # batch.timesteps switches to the rollout grid (t = sigma * T).
        torch.testing.assert_close(
            batch.timesteps.float(),
            batch.scheduler.sigmas[:-1].float() * NUM_TRAIN_TIMESTEPS,
            atol=1e-3,
            rtol=0,
        )

    def test_explicit_flow_shift_selects_plain_shifted_grid(self):
        serving = _serving_scheduler()
        batch = _rollout_batch()
        shift = 2.0

        _prepare(serving, batch, shift)

        # Plain flow-match Euler grid under the requested shift, not the serving grid.
        base = torch.linspace(1.0, 1.0 / NUM_TRAIN_TIMESTEPS, NUM_STEPS)
        expected = shift * base / (1 + (shift - 1) * base)
        torch.testing.assert_close(
            batch.scheduler.sigmas[:-1].float(), expected.float(), atol=1e-5, rtol=0
        )
        self.assertFalse(
            torch.allclose(batch.scheduler.sigmas[:-1], serving.sigmas[:-1].float())
        )

    def test_rl_capable_serving_scheduler_passes_through(self):
        # An RL-capable serving scheduler is shared and keeps its serving grid.
        serving = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=NUM_TRAIN_TIMESTEPS
        )
        serving.set_shift(3.0)
        serving.set_timesteps(NUM_STEPS, device="cpu")
        expected = serving.sigmas.clone()
        batch = _rollout_batch()

        _prepare(serving, batch, 3.0)

        self.assertIs(batch.scheduler, serving)
        torch.testing.assert_close(serving.sigmas, expected)


class TestCosmos3ServingStep(unittest.TestCase):
    def test_serving_request_steps_unipc_without_rollout_kwargs(self):
        """A serving request runs Cosmos3's denoise loop on the UniPC serving
        scheduler, whose step() takes no ``transition``: the loop must not pass
        rollout-only keyword arguments to it."""
        stage = cosmos3.Cosmos3DenoisingStage.__new__(cosmos3.Cosmos3DenoisingStage)
        stage.scheduler = _serving_scheduler()
        stage.transformer = mock.Mock()
        stage._logged_parallel_config = True
        stage.log_info = mock.Mock()
        stage.progress_bar = lambda iterable, **kwargs: iterable
        stage.use_declared_component = lambda **kwargs: nullcontext()
        # Zero velocity: every UniPC step leaves the latents unchanged.
        stage._run_transformer = lambda **kwargs: torch.zeros_like(kwargs["latents"])
        text = torch.ones(1, 2, dtype=torch.long)
        batch = Req(
            sampling_params=SamplingParams(prompt="test", guidance_scale=1.0),
            latents=torch.ones(1, 1, 1, 1, 1),
            timesteps=stage.scheduler.timesteps,
            extra={
                "cond_text_ids": text,
                "cond_text_mask": text,
                "uncond_text_ids": text,
                "uncond_text_mask": text,
                "cond_text_seq_len": 2,
                "video_shape": (1, 1, 1),
            },
        )
        server_args = types.SimpleNamespace(
            pipeline_config=None, enable_cfg_parallel=False
        )
        with mock.patch.object(cosmos3, "get_sp_world_size", return_value=1):
            stage.forward(batch, server_args)
        torch.testing.assert_close(batch.latents, torch.ones_like(batch.latents))

    def test_rollout_stop_runs_the_controller_schedule(self):
        """Cosmos3 builds its rollout controller from the per-request scheduler, so
        a requested stop must shorten its loop too: steps 0..i run, step i lands
        on x_i's x0 prediction, and the scheduler's own grid stays whole."""
        stage = cosmos3.Cosmos3DenoisingStage.__new__(cosmos3.Cosmos3DenoisingStage)
        stage.scheduler = _serving_scheduler()
        stage.transformer = mock.Mock()
        stage._logged_parallel_config = True
        stage.log_info = mock.Mock()
        stage.progress_bar = lambda iterable, **kwargs: iterable
        stage.use_declared_component = lambda **kwargs: nullcontext()
        step_inputs = []

        def run_transformer(**kwargs):
            step_inputs.append(kwargs["latents"].clone())
            return torch.tanh(kwargs["latents"])

        stage._run_transformer = run_transformer
        scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=NUM_TRAIN_TIMESTEPS
        )
        scheduler.set_shift(3.0)
        scheduler.set_timesteps(4, device="cpu")
        stop_step_index = 1
        text = torch.ones(1, 2, dtype=torch.long)
        batch = Req(
            sampling_params=SamplingParams(
                prompt="test",
                guidance_scale=1.0,
                rollout=True,
                rollout_sde_type="ode",
                rollout_log_prob_no_const=True,
                rollout_stop_step_index=stop_step_index,
            ),
            latents=torch.randn(
                1, 1, 2, 2, 2, generator=torch.Generator().manual_seed(0)
            ),
            timesteps=scheduler.timesteps,
            scheduler=scheduler,
            extra={
                "cond_text_ids": text,
                "cond_text_mask": text,
                "uncond_text_ids": text,
                "uncond_text_mask": text,
                "cond_text_seq_len": 2,
                "video_shape": (1, 1, 1),
            },
        )
        server_args = types.SimpleNamespace(
            pipeline_config=None, enable_cfg_parallel=False
        )
        with mock.patch.object(cosmos3, "get_sp_world_size", return_value=1):
            stage.forward(batch, server_args)

        self.assertEqual(len(step_inputs), stop_step_index + 1)
        x_i = step_inputs[stop_step_index]
        x0_pred = x_i - scheduler.sigmas[stop_step_index] * torch.tanh(x_i)
        torch.testing.assert_close(batch.latents, x0_pred, rtol=0, atol=1e-6)
        self.assertEqual(
            batch.rollout_trajectory_data.streams[
                PRIMARY_STREAM
            ].rollout_log_probs.shape,
            (1, stop_step_index + 1),
        )
        self.assertEqual(len(scheduler.timesteps), 4)

    def test_zero_step_rollout_exits_before_transformer_component_use(self):
        """rollout_stop_step_index=-1 exits Cosmos3DenoisingStage before
        use_declared_component('transformer') or any transformer forward."""
        stage = cosmos3.Cosmos3DenoisingStage.__new__(cosmos3.Cosmos3DenoisingStage)
        stage.scheduler = _serving_scheduler()
        stage.transformer = mock.Mock()
        stage._logged_parallel_config = True
        stage.log_info = mock.Mock()
        stage.use_declared_component = mock.Mock(
            side_effect=AssertionError(
                "use_declared_component must not run on rollout_stop_step_index=-1"
            )
        )
        stage._run_transformer = mock.Mock(
            side_effect=AssertionError("transformer must not run on 0-step rollout")
        )
        scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=NUM_TRAIN_TIMESTEPS
        )
        scheduler.set_shift(3.0)
        scheduler.set_timesteps(4, device="cpu")
        expected_timesteps = scheduler.timesteps.clone()
        expected_sigmas = scheduler.sigmas.clone()
        text = torch.ones(1, 2, dtype=torch.long)
        initial_latents = torch.randn(
            1, 1, 2, 2, 2, generator=torch.Generator().manual_seed(7)
        )
        batch = Req(
            sampling_params=SamplingParams(
                prompt="test",
                guidance_scale=1.0,
                rollout=True,
                rollout_sde_type="sde",
                rollout_return_dit_trajectory=True,
                rollout_return_denoising_env=True,
                rollout_return_generated_output=False,
                rollout_stop_step_index=-1,
            ),
            latents=initial_latents.clone(),
            timesteps=expected_timesteps.clone(),
            scheduler=scheduler,
            extra={
                "cond_text_ids": text,
                "cond_text_mask": text,
                "uncond_text_ids": text,
                "uncond_text_mask": text,
                "cond_text_seq_len": 2,
                "video_shape": (1, 1, 1),
            },
        )
        pipeline_config = types.SimpleNamespace(
            shard_latents_for_sp=lambda *, batch, latents: (latents, False),
            gather_denoising_env_static_for_sp=lambda b, kwargs: kwargs,
        )
        server_args = types.SimpleNamespace(
            pipeline_config=pipeline_config,
            enable_cfg_parallel=False,
            enable_layerwise_nvtx_marker=False,
            comfyui_mode=False,
        )
        stage.server_args = server_args
        stage._current_batch_is_warmup = False
        stage._current_use_nvtx = False
        with mock.patch.object(cosmos3, "get_sp_world_size", return_value=1):
            stage(batch, server_args)

        stage.use_declared_component.assert_not_called()
        stage._run_transformer.assert_not_called()
        data = batch.rollout_trajectory_data
        self.assertIsNotNone(data)
        self.assertIsNotNone(data.denoising_env)
        traj = data.streams[PRIMARY_STREAM].dit_trajectory
        self.assertTrue(torch.equal(traj.latents[0, 0], initial_latents[0]))
        self.assertTrue(torch.equal(traj.uncut_timesteps, expected_timesteps))
        self.assertTrue(torch.equal(traj.uncut_sigmas, expected_sigmas))

    def test_cfg_window_check_reads_host_timesteps(self):
        """The per-step CFG window check reads a host copy of the schedule: a
        device read per step blocks the host on that step's kernels."""

        class DeviceReadForbidden(torch.Tensor):
            def item(self):
                raise AssertionError("device read inside the denoising loop")

            # float(t) and `lo <= t <= hi` read the value without calling item()
            __float__ = __bool__ = item

        stage = cosmos3.Cosmos3DenoisingStage.__new__(cosmos3.Cosmos3DenoisingStage)
        stage.scheduler = mock.Mock()
        stage.scheduler.step.side_effect = lambda noise_pred, t, latents, **_: (
            latents,
        )
        stage.transformer = mock.Mock()
        stage._logged_parallel_config = True
        stage.log_info = mock.Mock()
        stage.progress_bar = lambda iterable, **kwargs: iterable
        stage.use_declared_component = lambda **kwargs: nullcontext()
        forward_batch_sizes = []

        def run_transformer(**kwargs):
            forward_batch_sizes.append(kwargs["latents"].shape[0])
            return torch.zeros_like(kwargs["latents"])

        stage._run_transformer = run_transformer
        text = torch.ones(1, 2, dtype=torch.long)
        sampling_params = SamplingParams(prompt="test", guidance_scale=6.0)
        sampling_params.guidance_interval = (400.0, 1000.0)
        batch = Req(
            sampling_params=sampling_params,
            latents=torch.ones(1, 1, 1, 1, 1),
            timesteps=torch.tensor([999, 700, 400, 399, 100]).as_subclass(
                DeviceReadForbidden
            ),
            extra={
                "cond_text_ids": text,
                "cond_text_mask": text,
                "uncond_text_ids": text,
                "uncond_text_mask": text,
                "cond_text_seq_len": 2,
                "uncond_text_seq_len": 2,
                "video_shape": (1, 1, 1),
            },
        )
        server_args = types.SimpleNamespace(
            pipeline_config=None, enable_cfg_parallel=False
        )
        with mock.patch.object(cosmos3, "get_sp_world_size", return_value=1):
            stage.forward(batch, server_args)
        # batched CFG inside the [400, 1000] window, one cond forward outside it
        self.assertEqual(forward_batch_sizes, [2, 2, 2, 1, 1])


class _FusedParamModule(torch.nn.Module):
    """Diffusers-style q/k/v weights that map into one fused to_qkv param."""

    def __init__(self):
        super().__init__()
        qkv = torch.nn.Module()
        qkv.weight = torch.nn.Parameter(torch.zeros(6, 2))
        attn = torch.nn.Module()
        attn.to_qkv = qkv
        self.attn = attn
        self.out_proj = torch.nn.Linear(2, 2, bias=False)
        self.param_names_mapping = {
            r"^attn\.q\.(weight)$": (r"attn.to_qkv.\1", 0, 3),
            r"^attn\.k\.(weight)$": (r"attn.to_qkv.\1", 1, 3),
            r"^attn\.v\.(weight)$": (r"attn.to_qkv.\1", 2, 3),
            r"^proj\.(weight)$": r"out_proj.\1",
        }


class TestWeightsUpdaterFusedParams(unittest.TestCase):
    def test_merge_index_reaches_weight_loader_as_shard_id(self):
        module = _FusedParamModule()
        calls = []

        def loader(param, weight, *args):
            calls.append((weight.clone(), args))

        module.attn.to_qkv.weight.weight_loader = loader

        _load_weights_into_module(
            module,
            [
                ("attn.q.weight", torch.full((2, 2), 1.0)),
                ("attn.k.weight", torch.full((2, 2), 2.0)),
                ("attn.v.weight", torch.full((2, 2), 3.0)),
                ("proj.weight", torch.full((2, 2), 4.0)),
            ],
        )

        # Fused q/k/v parts arrive with their merge index as shard id.
        self.assertEqual([args for _, args in calls], [(0,), (1,), (2,)])
        # Renamed non-fused weight lands via plain in-place copy.
        torch.testing.assert_close(module.out_proj.weight.data, torch.full((2, 2), 4.0))

    def test_direct_hit_keeps_two_arg_weight_loader_call(self):
        module = _FusedParamModule()
        calls = []

        def loader(param, weight, *args):
            calls.append(args)

        module.attn.to_qkv.weight.weight_loader = loader

        _load_weights_into_module(module, [("attn.to_qkv.weight", torch.zeros(6, 2))])

        self.assertEqual(calls, [()])


if __name__ == "__main__":
    unittest.main()
