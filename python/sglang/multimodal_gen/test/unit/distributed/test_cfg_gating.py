import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.distributed.cfg_policy import CFGBranch, CFGPolicy
from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    DenoisingStage,
)


class _PipelineConfig:
    def get_classifier_free_guidance_scale(self, batch, current_guidance_scale):
        return current_guidance_scale

    def slice_noise_pred(self, noise_pred, latents):
        return noise_pred

    def postprocess_cfg_noise(self, batch, noise_pred, noise_pred_cond):
        return noise_pred


class TestCFGGating(unittest.TestCase):
    def _make_server_args(self, enable_cfg_parallel=False):
        return SimpleNamespace(
            enable_cfg_parallel=enable_cfg_parallel,
            pipeline_config=_PipelineConfig(),
        )

    def _make_batch(self, cfg_gate_step=None, refresh_every=0):
        return SimpleNamespace(
            cfg_normalization=0,
            guidance_rescale=0,
            do_classifier_free_guidance=True,
            is_cfg_negative=False,
            sampling_params=SimpleNamespace(
                cfg_gate_step=cfg_gate_step,
                cfg_gate_refresh_every=refresh_every,
                quality="lossless",
            ),
        )

    def _make_gate_state(self, gate_step=1, model_id=None, delta=None, refresh_every=0):
        return {
            "fraction": 0.5,
            "requested": True,
            "active": True,
            "gate_step": gate_step,
            "refresh_every": refresh_every,
            "delta": delta,
            "model_id": model_id,
            "fresh_uncond": 0,
            "reused": 0,
            "refreshes": 0,
            "invalidations": 0,
        }

    def _run_steps(self, stage, batch, policy, state, indices):
        latents = torch.zeros(1)
        for index in indices:
            stage._predict_noise_with_cfg(
                current_model=None,
                latent_model_input=latents,
                timestep=torch.tensor(index),
                batch=batch,
                timestep_index=index,
                attn_metadata=None,
                target_dtype=torch.float32,
                current_guidance_scale=4.0,
                cfg_policy=policy,
                cfg_gate_state=state,
                server_args=self._make_server_args(),
                guidance=None,
                latents=latents,
            )

    def test_reuses_unconditional_residual_after_gate_step(self):
        stage = DenoisingStage.__new__(DenoisingStage)
        batch = self._make_batch()
        server_args = self._make_server_args()
        policy = CFGPolicy().build(batch, {}, {}, {})
        calls = []

        def fake_predict_noise(**kwargs):
            self.assertEqual(get_forward_context().quality, "lossless")
            calls.append("neg" if batch.is_cfg_negative else "pos")
            timestep = kwargs["timestep"]
            timestep_value = float(timestep.item())
            offset = 0.25 if batch.is_cfg_negative else 1.25
            return torch.tensor([timestep_value + offset])

        stage._predict_noise = fake_predict_noise
        model = torch.nn.Identity()
        latents = torch.zeros(1)
        state = self._make_gate_state(gate_step=1)

        first = stage._predict_noise_with_cfg(
            current_model=model,
            latent_model_input=latents,
            timestep=torch.tensor(0),
            batch=batch,
            timestep_index=0,
            attn_metadata=None,
            target_dtype=torch.float32,
            current_guidance_scale=4.0,
            cfg_policy=policy,
            cfg_gate_state=state,
            server_args=server_args,
            guidance=None,
            latents=latents,
        )
        second = stage._predict_noise_with_cfg(
            current_model=model,
            latent_model_input=latents,
            timestep=torch.tensor(1),
            batch=batch,
            timestep_index=1,
            attn_metadata=None,
            target_dtype=torch.float32,
            current_guidance_scale=4.0,
            cfg_policy=policy,
            cfg_gate_state=state,
            server_args=server_args,
            guidance=None,
            latents=latents,
        )

        self.assertTrue(torch.equal(first, torch.tensor([4.25])))
        self.assertTrue(torch.equal(second, torch.tensor([5.25])))
        self.assertEqual(calls, ["pos", "neg", "pos"])
        self.assertEqual(state["fresh_uncond"], 1)
        self.assertEqual(state["reused"], 1)
        self.assertEqual(state["invalidations"], 0)

    def test_periodic_refresh_limits_delta_age(self):
        stage = DenoisingStage.__new__(DenoisingStage)
        batch = self._make_batch(refresh_every=2)
        policy = CFGPolicy().build(batch, {}, {}, {})
        negative_steps = []

        def fake_predict_noise(**kwargs):
            if batch.is_cfg_negative:
                negative_steps.append(int(kwargs["timestep"].item()))
            return torch.tensor([2.0 if batch.is_cfg_negative else 5.0])

        stage._predict_noise = fake_predict_noise
        state = self._make_gate_state(gate_step=2, refresh_every=2)
        self._run_steps(stage, batch, policy, state, range(6))

        # Before the gate: fresh at 0 and 1. At the gate, step 2 refreshes;
        # step 3 reuses. Steps 4 and 5 repeat the same two-step cadence.
        self.assertEqual(negative_steps, [0, 1, 2, 4])
        self.assertEqual(state["fresh_uncond"], 4)
        self.assertEqual(state["reused"], 2)
        self.assertEqual(state["refreshes"], 2)
        self.assertEqual(state["invalidations"], 0)

    def test_refresh_every_one_disables_reuse_after_gate(self):
        stage = DenoisingStage.__new__(DenoisingStage)
        batch = self._make_batch(refresh_every=1)
        policy = CFGPolicy().build(batch, {}, {}, {})
        calls = []

        def fake_predict_noise(**kwargs):
            calls.append("neg" if batch.is_cfg_negative else "pos")
            return torch.tensor([2.0 if batch.is_cfg_negative else 5.0])

        stage._predict_noise = fake_predict_noise
        state = self._make_gate_state(gate_step=1, refresh_every=1)
        self._run_steps(stage, batch, policy, state, [0, 1, 2])

        self.assertEqual(calls, ["pos", "neg"] * 3)
        self.assertEqual(state["fresh_uncond"], 3)
        self.assertEqual(state["reused"], 0)
        self.assertEqual(state["refreshes"], 2)

    def test_branch_topology_change_invalidates_cached_delta(self):
        class TopologyStage(DenoisingStage):
            def _cfg_branch_topology(self, cfg_policy):
                return tuple(
                    tuple(branch.kwargs.get("skip_layers", ()))
                    for branch in cfg_policy.branches
                )

        stage = TopologyStage.__new__(TopologyStage)
        batch = self._make_batch()
        policy = CFGPolicy().build(batch, {}, {}, {})
        negative_steps = []

        def fake_predict_noise(**kwargs):
            if batch.is_cfg_negative:
                negative_steps.append(int(kwargs["timestep"].item()))
            return torch.tensor([2.0 if batch.is_cfg_negative else 5.0])

        stage._predict_noise = fake_predict_noise
        state = self._make_gate_state(gate_step=0)
        self._run_steps(stage, batch, policy, state, [0, 1])
        negative_branch = policy.branches[1]
        changed_negative = CFGBranch(
            name=negative_branch.name,
            is_conditional=negative_branch.is_conditional,
            kwargs={**negative_branch.kwargs, "skip_layers": (22,)},
        )
        policy = CFGPolicy(branches=[policy.branches[0], changed_negative])
        self._run_steps(stage, batch, policy, state, [2, 3])

        self.assertEqual(negative_steps, [0, 2])
        self.assertEqual(state["reused"], 2)
        self.assertEqual(state["invalidations"], 1)

    def test_output_shape_change_invalidates_cached_delta(self):
        stage = DenoisingStage.__new__(DenoisingStage)
        batch = self._make_batch()
        policy = CFGPolicy().build(batch, {}, {}, {})
        calls = []

        def fake_predict_noise(**kwargs):
            calls.append("neg" if batch.is_cfg_negative else "pos")
            return torch.ones(2)

        stage._predict_noise = fake_predict_noise
        state = self._make_gate_state(gate_step=1, delta=(torch.ones(1),))

        stage._predict_noise_with_cfg(
            current_model=None,
            latent_model_input=torch.zeros(1),
            timestep=torch.tensor(1),
            batch=batch,
            timestep_index=1,
            attn_metadata=None,
            target_dtype=torch.float32,
            current_guidance_scale=4.0,
            cfg_policy=policy,
            cfg_gate_state=state,
            server_args=self._make_server_args(),
            guidance=None,
            latents=torch.zeros(1),
        )

        self.assertEqual(calls, ["pos", "neg"])
        self.assertEqual(state["invalidations"], 1)
        self.assertEqual(state["fresh_uncond"], 1)
        self.assertEqual(state["reused"], 0)
        self.assertEqual(state["delta"][0].shape, (2,))

    def test_model_switch_invalidates_cached_delta(self):
        stage = DenoisingStage.__new__(DenoisingStage)
        batch = self._make_batch()
        batch.sampling_params.quality = "exact"
        server_args = self._make_server_args()
        policy = CFGPolicy().build(batch, {}, {}, {})
        calls = []

        def fake_predict_noise(**kwargs):
            self.assertEqual(get_forward_context().quality, "exact")
            calls.append("neg" if batch.is_cfg_negative else "pos")
            value = 3.0 if batch.is_cfg_negative else 10.0
            return torch.tensor([value])

        stage._predict_noise = fake_predict_noise
        old_model = torch.nn.Identity()
        new_model = torch.nn.Identity()
        latents = torch.zeros(1)
        state = self._make_gate_state(
            gate_step=0,
            model_id=id(old_model),
            delta=(torch.tensor([2.0]),),
        )

        output = stage._predict_noise_with_cfg(
            current_model=new_model,
            latent_model_input=latents,
            timestep=torch.tensor(2),
            batch=batch,
            timestep_index=2,
            attn_metadata=None,
            target_dtype=torch.float32,
            current_guidance_scale=2.0,
            cfg_policy=policy,
            cfg_gate_state=state,
            server_args=server_args,
            guidance=None,
            latents=latents,
        )

        self.assertTrue(torch.equal(output, torch.tensor([17.0])))
        self.assertEqual(calls, ["pos", "neg"])
        self.assertEqual(state["model_id"], id(new_model))
        self.assertEqual(state["fresh_uncond"], 1)
        self.assertEqual(state["reused"], 0)
        self.assertEqual(state["invalidations"], 1)

    def test_cfg_parallel_disables_gate_state(self):
        stage = DenoisingStage.__new__(DenoisingStage)
        ctx = SimpleNamespace(timesteps=torch.arange(10), extra={}, is_warmup=True)
        batch = self._make_batch()
        server_args = self._make_server_args(enable_cfg_parallel=True)

        with patch.dict(os.environ, {"SGLANG_DIFFUSION_CFG_GATE_STEP": "0.5"}):
            stage._init_cfg_gate_state(ctx, batch, server_args)

        self.assertTrue(ctx.extra["cfg_gate_state"]["requested"])
        self.assertFalse(ctx.extra["cfg_gate_state"]["active"])
        self.assertEqual(ctx.extra["cfg_gate_state"]["gate_step"], 11)

    def test_rejects_invalid_gate_fraction(self):
        stage = DenoisingStage.__new__(DenoisingStage)
        ctx = SimpleNamespace(timesteps=torch.arange(10), extra={}, is_warmup=True)
        batch = self._make_batch()
        server_args = self._make_server_args()

        with patch.dict(os.environ, {"SGLANG_DIFFUSION_CFG_GATE_STEP": "1.5"}):
            with self.assertRaises(ValueError):
                stage._init_cfg_gate_state(ctx, batch, server_args)

    def test_request_fraction_overrides_env_default(self):
        stage = DenoisingStage.__new__(DenoisingStage)
        ctx = SimpleNamespace(timesteps=torch.arange(10), extra={}, is_warmup=True)
        batch = self._make_batch(cfg_gate_step=0.5)
        server_args = self._make_server_args()

        # env default is 1.0 (off); the request opts in.
        stage._init_cfg_gate_state(ctx, batch, server_args)

        state = ctx.extra["cfg_gate_state"]
        self.assertTrue(state["requested"])
        self.assertTrue(state["active"])
        self.assertEqual(state["gate_step"], 5)

    def test_request_fraction_disables_env_default(self):
        stage = DenoisingStage.__new__(DenoisingStage)
        ctx = SimpleNamespace(timesteps=torch.arange(10), extra={}, is_warmup=True)
        batch = self._make_batch(cfg_gate_step=1.0)
        server_args = self._make_server_args()

        with patch.dict(os.environ, {"SGLANG_DIFFUSION_CFG_GATE_STEP": "0.5"}):
            stage._init_cfg_gate_state(ctx, batch, server_args)

        state = ctx.extra["cfg_gate_state"]
        self.assertFalse(state["requested"])
        self.assertFalse(state["active"])

    def test_rejects_invalid_refresh_every(self):
        stage = DenoisingStage.__new__(DenoisingStage)
        ctx = SimpleNamespace(timesteps=torch.arange(10), extra={}, is_warmup=True)
        server_args = self._make_server_args()

        for invalid in (-1, 1.5, "2", True):
            batch = self._make_batch(refresh_every=invalid)
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(
                    ValueError, "cfg_gate_refresh_every must be"
                ):
                    stage._init_cfg_gate_state(ctx, batch, server_args)

    def test_rejects_invalid_request_fraction(self):
        stage = DenoisingStage.__new__(DenoisingStage)
        ctx = SimpleNamespace(timesteps=torch.arange(10), extra={}, is_warmup=True)
        batch = self._make_batch(cfg_gate_step=1.5)
        server_args = self._make_server_args()

        with self.assertRaises(ValueError):
            stage._init_cfg_gate_state(ctx, batch, server_args)


if __name__ == "__main__":
    unittest.main()
