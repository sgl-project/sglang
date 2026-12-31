import unittest
from collections import defaultdict
from contextlib import nullcontext
from types import SimpleNamespace

import torch

from sglang.multimodal_gen.configs.sample.ltx_2 import LTX23HQSamplingParams
from sglang.multimodal_gen.runtime.layers.lora.linear import (
    BaseLayerWithLoRA,
    wrap_with_lora_layer,
)
from sglang.multimodal_gen.runtime.pipelines.ltx_2_pipeline import (
    LTX2TwoStageHQPipeline,
    LTX2TwoStageResidencyController,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.denoising import (
    LTX2DenoisingContext,
    LTX2DenoisingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.denoising import (
    logger as ltx2_denoising_logger,
)

_DISTILLED_PATH = "/distilled.safetensors"


class _TinyDiT(torch.nn.Module):
    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        base = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False)
        with torch.no_grad():
            base.weight.copy_(weight)
        self.linear = wrap_with_lora_layer(base, lora_rank=1, lora_alpha=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _DummyScheduler:
    def __init__(self) -> None:
        self.begin_index: int | None = None

    def set_begin_index(self, begin_index: int = 0) -> None:
        self.begin_index = begin_index


class _CapturedGraphRunner:
    """Stand-in for BCG: freezes capture-time branch and weight buffer references."""

    def __init__(self, model: _TinyDiT) -> None:
        self.model = model
        self.captured_weight: torch.Tensor | None = None
        self.captured_dynamic_delta: torch.Tensor | None = None
        self.replays = 0

    def capture(self, **kwargs) -> bool:
        if self.captured_weight is not None:
            return True
        layer = self.model.linear
        assert isinstance(layer, BaseLayerWithLoRA)
        # Keep the live tensor reference without cloning: in-place .copy_() updates
        # are visible to replay, while rebinding weight.data leaves replay stale.
        self.captured_weight = layer.base_layer.weight.data
        x = kwargs["x"]
        base_out = x @ self.captured_weight.T
        full_out = self.model(**kwargs).detach()
        self.captured_dynamic_delta = (full_out - base_out).detach().clone()
        return True

    def __call__(self, **kwargs) -> torch.Tensor:
        if self.captured_weight is not None:
            self.replays += 1
            x = kwargs["x"]
            return x @ self.captured_weight.T + self.captured_dynamic_delta
        return self.model(**kwargs)


class _HarnessLTX2HQPipeline(LTX2TwoStageHQPipeline):
    def __init__(
        self,
        *,
        mode: str,
        base_weight: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
    ) -> None:
        self._stages = []
        self._stage_name_mapping = {}
        self.server_args = SimpleNamespace(
            lora_alpha=None,
            lora_merge_mode="merge",
            model_path="/model",
            ltx2_two_stage_device_mode=mode,
            pipeline_class_name="LTX2TwoStageHQPipeline",
            enable_cfg_parallel=False,
            use_fsdp_inference=False,
            quantization=None,
        )
        self.dit_1 = _TinyDiT(base_weight)
        self.modules = {"transformer": self.dit_1}
        self.lora_layers = {"linear": self.dit_1.linear}
        self.lora_layers_transformer_2 = {}
        self.lora_layers_critic = {}
        self.dit_2: _TinyDiT | None = None
        if mode == "resident":
            self.dit_2 = _TinyDiT(base_weight)
            self.modules["transformer_2"] = self.dit_2
            self.lora_layers_transformer_2 = {"linear": self.dit_2.linear}

        self.refinement_stage = SimpleNamespace(transformer=self.dit_1)
        self._stage_name_mapping["LTX2RefinementStage"] = self.refinement_stage

        self.lora_initialized = True
        self.lora_adapters = defaultdict(dict)
        self.loaded_adapter_paths = {}
        self.loaded_adapter_files = {}
        self.loaded_adapter_configs = {}
        self.loaded_adapter_fingerprints = {}
        self.loaded_adapter_alphas = {}
        for nickname in ("ltx2_stage1_distilled", "ltx2_stage2_distilled"):
            self.lora_adapters[nickname]["linear.lora_A"] = lora_a.clone()
            self.lora_adapters[nickname]["linear.lora_B"] = lora_b.clone()
            self.loaded_adapter_paths[nickname] = _DISTILLED_PATH
            self.loaded_adapter_alphas[nickname] = None
        self.cur_adapter_name = {}
        self.cur_adapter_path = {}
        self.cur_adapter_strength = {}
        self.cur_adapter_config = {}
        self.is_lora_merged = {}

        self._distilled_lora_path = _DISTILLED_PATH
        self._stage1_lora_path = None
        self._stage1_lora_scale = 1.0
        self._active_lora_signature = None
        self._stage1_distilled_in_base = False
        self._stage1_distilled_base_strength = None

        self._ltx2_residency = LTX2TwoStageResidencyController(self, self.server_args)
        self._use_premerged_stage2_transformer = (
            self._ltx2_residency.should_use_premerged
        )
        if mode == "resident":
            self.set_lora(
                lora_nickname="ltx2_stage2_distilled",
                lora_path=self._distilled_lora_path,
                target="transformer_2",
                strength=self.STAGE_2_DISTILLED_LORA_STRENGTH,
                merge_weights=True,
            )
            self._ltx2_residency._active_phase = "stage1"
            self._ltx2_residency._sync_refinement_stage_transformer("stage1")
        else:
            self._maybe_merge_stage1_distilled_into_base(self.server_args)

    @staticmethod
    def _should_merge_stage2_distilled_lora(server_args) -> bool:
        del server_args
        return True

    def _temporarily_disable_offload(self, *args, **kwargs):
        return nullcontext([])


def _hq_batch(stage1: float = 0.25, stage2: float = 0.5) -> Req:
    params = LTX23HQSamplingParams(
        distilled_lora_strength_stage_1=stage1,
        distilled_lora_strength_stage_2=stage2,
    )
    req = Req(sampling_params=params)
    params.apply_request_extra(req)
    return req


def _controller(
    mode: str, *, distilled_lora: str | None, stage1_lora: str | None = None
) -> LTX2TwoStageResidencyController:
    controller = object.__new__(LTX2TwoStageResidencyController)
    controller.mode = mode
    controller.pipeline = SimpleNamespace(
        _distilled_lora_path=distilled_lora, _stage1_lora_path=stage1_lora
    )
    return controller


class TestLTX2PremergedStage2(unittest.TestCase):
    def setUp(self):
        self.base_weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        self.lora_a = torch.tensor([[1.0, -1.0]])
        self.lora_b = torch.tensor([[2.0], [1.0]])
        self.delta_weight = self.lora_b @ self.lora_a
        self.x = torch.tensor([[2.0, -1.0]])

    def _expected(self, strength: float) -> torch.Tensor:
        return self.x @ (self.base_weight + strength * self.delta_weight).T

    def test_resident_mode_premerges_the_distilled_lora(self):
        self.assertTrue(
            _controller("resident", distilled_lora="lora").should_use_premerged
        )

    def test_original_mode_keeps_one_dit(self):
        self.assertFalse(
            _controller("original", distilled_lora="lora").should_use_premerged
        )

    def test_no_distilled_lora_or_a_user_lora_keeps_one_dit(self):
        # a pre-distilled DiT (LTX-2.5) has nothing to merge; a user stage-1 LoRA
        # still switches per request
        self.assertFalse(
            _controller("resident", distilled_lora=None).should_use_premerged
        )
        self.assertFalse(
            _controller(
                "resident", distilled_lora="lora", stage1_lora="user"
            ).should_use_premerged
        )

    def _run_phase_step(
        self,
        stage: LTX2DenoisingStage,
        pipeline: _HarnessLTX2HQPipeline,
        model: _TinyDiT,
        phase: str,
        req: Req,
        *,
        is_warmup: bool,
    ) -> torch.Tensor:
        ctx = LTX2DenoisingContext(
            latents=self.x,
            timesteps=torch.tensor([1.0]),
            scheduler=_DummyScheduler(),
            extra_step_kwargs={},
            target_dtype=torch.float32,
            autocast_enabled=False,
            num_inference_steps=1,
            num_warmup_steps=0,
            image_kwargs={},
            pos_cond_kwargs={},
            neg_cond_kwargs={},
            boundary_timestep=None,
            z=None,
            reserved_frames_mask=None,
            seq_len=None,
            guidance=None,
            audio_scheduler=_DummyScheduler(),
            stage=phase,
            is_warmup=is_warmup,
        )
        step = SimpleNamespace(current_model=model)
        stage._before_denoising_loop(ctx, req, pipeline.server_args)
        return stage._ltx2_call_current_model(ctx, step, {"x": self.x})

    def test_resident_hq_stage2_override_updates_transformer_2_and_recovers(self):
        """Resident HQ stage-2 overrides must update transformer_2 weights and restore default strength on the next request."""
        pipeline = _HarnessLTX2HQPipeline(
            mode="resident",
            base_weight=self.base_weight,
            lora_a=self.lora_a,
            lora_b=self.lora_b,
        )
        default_req = _hq_batch(stage1=0.25, stage2=0.5)
        stage2_zero_req = _hq_batch(stage1=0.25, stage2=0.0)
        stage1_zero_req = _hq_batch(stage1=0.0, stage2=0.5)

        # Default request merges 0.25 on transformer and keeps 0.5 on transformer_2.
        pipeline.switch_lora_phase("stage1", default_req)
        torch.testing.assert_close(pipeline.dit_1(self.x), self._expected(0.25))
        pipeline.switch_lora_phase("stage2", default_req)
        self.assertIs(pipeline.refinement_stage.transformer, pipeline.dit_2)
        torch.testing.assert_close(
            pipeline.refinement_stage.transformer(self.x), self._expected(0.5)
        )

        # Overriding stage 2 to 0.0 must deactivate transformer_2 without touching transformer.
        pipeline.switch_lora_phase("stage1", stage2_zero_req)
        pipeline.switch_lora_phase("stage2", stage2_zero_req)
        self.assertIs(pipeline.refinement_stage.transformer, pipeline.dit_2)
        torch.testing.assert_close(
            pipeline.refinement_stage.transformer(self.x), self._expected(0.0)
        )
        torch.testing.assert_close(pipeline.dit_1(self.x), self._expected(0.25))

        # Next default request must re-merge 0.5 onto transformer_2.
        pipeline.switch_lora_phase("stage1", default_req)
        pipeline.switch_lora_phase("stage2", default_req)
        torch.testing.assert_close(
            pipeline.refinement_stage.transformer(self.x), self._expected(0.5)
        )

        # Overriding stage 1 to 0.0 must deactivate transformer instead of short-circuiting.
        pipeline.switch_lora_phase("stage1", stage1_zero_req)
        torch.testing.assert_close(pipeline.dit_1(self.x), self._expected(0.0))
        torch.testing.assert_close(pipeline.dit_2(self.x), self._expected(0.5))

    def test_resident_hq_restores_adapter_after_external_unmerge(self):
        """External unmerge_lora_weights must not leave resident phase switching returning stale noop."""
        pipeline = _HarnessLTX2HQPipeline(
            mode="resident",
            base_weight=self.base_weight,
            lora_a=self.lora_a,
            lora_b=self.lora_b,
        )
        default_req = _hq_batch(stage1=0.25, stage2=0.5)

        pipeline.switch_lora_phase("stage1", default_req)
        torch.testing.assert_close(pipeline.dit_1(self.x), self._expected(0.25))

        pipeline.unmerge_lora_weights(target="transformer")
        torch.testing.assert_close(pipeline.dit_1(self.x), self._expected(0.0))

        # The next default stage-1 request must restore the 0.25 distilled adapter.
        pipeline.switch_lora_phase("stage1", default_req)
        torch.testing.assert_close(pipeline.dit_1(self.x), self._expected(0.25))

        pipeline.switch_lora_phase("stage2", default_req)
        pipeline.unmerge_lora_weights(target="transformer_2")
        torch.testing.assert_close(pipeline.dit_2(self.x), self._expected(0.0))

        pipeline.switch_lora_phase("stage2", default_req)
        torch.testing.assert_close(pipeline.dit_2(self.x), self._expected(0.5))

    def test_original_hq_stage1_override_bypasses_bcg_and_preserves_base_fast_path(
        self,
    ):
        """Original HQ stage-1 overrides must bypass captured default graphs without disabling _stage1_distilled_in_base."""
        pipeline = _HarnessLTX2HQPipeline(
            mode="original",
            base_weight=self.base_weight,
            lora_a=self.lora_a,
            lora_b=self.lora_b,
        )
        self.assertTrue(pipeline._stage1_distilled_in_base)
        committed_base = pipeline.dit_1.linear.weight.detach().clone()

        stage = LTX2DenoisingStage(
            transformer=pipeline.dit_1,
            scheduler=_DummyScheduler(),
            pipeline=pipeline,
        )
        runner = _CapturedGraphRunner(pipeline.dit_1)
        stage._maybe_get_bcg_runner = lambda _model: runner

        default_req = _hq_batch(stage1=0.25, stage2=0.5)
        override_req = _hq_batch(stage1=0.125, stage2=0.5)

        # Warmup captures the default 0.25 base-only branch.
        warmup_out = self._run_phase_step(
            stage, pipeline, pipeline.dit_1, "stage1", default_req, is_warmup=True
        )
        torch.testing.assert_close(warmup_out, self._expected(0.25))
        self.assertEqual(runner.replays, 1)

        # A 0.125 override activates dynamic delta -0.125, bypassing replay and logging once.
        with self.assertLogs(ltx2_denoising_logger, level="INFO") as logs:
            override_out = self._run_phase_step(
                stage, pipeline, pipeline.dit_1, "stage1", override_req, is_warmup=False
            )
            override_out_repeat = self._run_phase_step(
                stage, pipeline, pipeline.dit_1, "stage1", override_req, is_warmup=False
            )
        torch.testing.assert_close(override_out, self._expected(0.125))
        torch.testing.assert_close(override_out_repeat, self._expected(0.125))
        self.assertEqual(runner.replays, 1)
        bypass_logs = [m for m in logs.output if "Bypassing breakable CUDA graph" in m]
        self.assertEqual(len(bypass_logs), 1)
        self.assertIn("dynamic (unmerged) LoRA is active", bypass_logs[0])
        self.assertTrue(pipeline._stage1_distilled_in_base)
        torch.testing.assert_close(
            pipeline.dit_1.linear.weight, committed_base, rtol=0, atol=0
        )

        # Stage 2 still runs dynamic +0.25 delta on the same committed base.
        pipeline.switch_lora_phase("stage2", override_req)
        torch.testing.assert_close(pipeline.dit_1(self.x), self._expected(0.5))

        # The next default request returns to the premerged base and reuses the captured graph.
        restored_out = self._run_phase_step(
            stage, pipeline, pipeline.dit_1, "stage1", default_req, is_warmup=False
        )
        self.assertEqual(runner.replays, 2)
        torch.testing.assert_close(restored_out, self._expected(0.25))
        torch.testing.assert_close(pipeline.dit_1(self.x), self._expected(0.25))

    def test_resident_hq_inplace_merged_override_preserves_bcg_replay(self):
        """Resident HQ merged in-place overrides keep BCG replay; output offsets or storage rebinds bypass it."""
        pipeline = _HarnessLTX2HQPipeline(
            mode="resident",
            base_weight=self.base_weight,
            lora_a=self.lora_a,
            lora_b=self.lora_b,
        )
        stage1 = LTX2DenoisingStage(
            transformer=pipeline.dit_1,
            scheduler=_DummyScheduler(),
            pipeline=pipeline,
        )
        stage2 = LTX2DenoisingStage(
            transformer=pipeline.dit_2,
            scheduler=_DummyScheduler(),
            pipeline=pipeline,
        )
        runner1 = _CapturedGraphRunner(pipeline.dit_1)
        runner2 = _CapturedGraphRunner(pipeline.dit_2)
        stage1._maybe_get_bcg_runner = lambda _model: runner1
        stage2._maybe_get_bcg_runner = lambda _model: runner2

        default_req = _hq_batch(stage1=0.25, stage2=0.5)
        override_req = _hq_batch(stage1=0.125, stage2=0.25)
        zero_req = _hq_batch(stage1=0.0, stage2=0.0)
        stage1_ptr = pipeline.dit_1.linear.weight.data_ptr()
        stage2_ptr = pipeline.dit_2.linear.weight.data_ptr()

        # Warmup captures base-only dense graphs on both resident DiTs.
        torch.testing.assert_close(
            self._run_phase_step(
                stage1, pipeline, pipeline.dit_1, "stage1", default_req, is_warmup=True
            ),
            self._expected(0.25),
        )
        torch.testing.assert_close(
            self._run_phase_step(
                stage2, pipeline, pipeline.dit_2, "stage2", default_req, is_warmup=True
            ),
            self._expected(0.5),
        )
        self.assertEqual(runner1.replays, 1)
        self.assertEqual(runner2.replays, 1)

        # In-place merged and deactivated overrides update the same buffers and keep replay.
        torch.testing.assert_close(
            self._run_phase_step(
                stage1,
                pipeline,
                pipeline.dit_1,
                "stage1",
                override_req,
                is_warmup=False,
            ),
            self._expected(0.125),
        )
        self.assertEqual(runner1.replays, 2)
        self.assertEqual(pipeline.dit_1.linear.weight.data_ptr(), stage1_ptr)

        torch.testing.assert_close(
            self._run_phase_step(
                stage1, pipeline, pipeline.dit_1, "stage1", zero_req, is_warmup=False
            ),
            self._expected(0.0),
        )
        self.assertEqual(runner1.replays, 3)
        self.assertEqual(pipeline.dit_1.linear.weight.data_ptr(), stage1_ptr)

        torch.testing.assert_close(
            self._run_phase_step(
                stage2,
                pipeline,
                pipeline.dit_2,
                "stage2",
                override_req,
                is_warmup=False,
            ),
            self._expected(0.25),
        )
        self.assertEqual(runner2.replays, 2)
        self.assertEqual(pipeline.dit_2.linear.weight.data_ptr(), stage2_ptr)

        # An adapter with output offsets changes the forward branch and must bypass replay.
        offset = torch.tensor([0.5, -1.0])
        pipeline.lora_adapters["ltx2_stage1_distilled"]["linear.lora_output_offset"] = (
            offset
        )
        with self.assertLogs(ltx2_denoising_logger, level="INFO") as logs:
            offset_out = self._run_phase_step(
                stage1,
                pipeline,
                pipeline.dit_1,
                "stage1",
                override_req,
                is_warmup=False,
            )
            offset_out_repeat = self._run_phase_step(
                stage1,
                pipeline,
                pipeline.dit_1,
                "stage1",
                override_req,
                is_warmup=False,
            )
        torch.testing.assert_close(offset_out, self._expected(0.125) + 0.125 * offset)
        torch.testing.assert_close(
            offset_out_repeat, self._expected(0.125) + 0.125 * offset
        )
        self.assertEqual(runner1.replays, 3)
        offset_logs = [m for m in logs.output if "LoRA output offsets are active" in m]
        self.assertEqual(len(offset_logs), 1)

        # Dropping the offset restores merged in-place replay; rebinding weight storage bypasses it.
        del pipeline.lora_adapters["ltx2_stage1_distilled"]["linear.lora_output_offset"]
        torch.testing.assert_close(
            self._run_phase_step(
                stage1, pipeline, pipeline.dit_1, "stage1", default_req, is_warmup=False
            ),
            self._expected(0.25),
        )
        self.assertEqual(runner1.replays, 4)

        pipeline.dit_1.linear.base_layer.weight.data = (
            pipeline.dit_1.linear.base_layer.weight.data.clone()
        )
        with self.assertLogs(ltx2_denoising_logger, level="INFO") as rebind_logs:
            rebound_out = self._run_phase_step(
                stage1,
                pipeline,
                pipeline.dit_1,
                "stage1",
                override_req,
                is_warmup=False,
            )
        torch.testing.assert_close(rebound_out, self._expected(0.125))
        self.assertEqual(runner1.replays, 4)
        self.assertTrue(
            any(
                "LoRA weight storage changed after graph capture" in m
                for m in rebind_logs.output
            )
        )


if __name__ == "__main__":
    unittest.main()
