import unittest
from types import SimpleNamespace

from sglang.multimodal_gen.runtime.pipelines.ltx_2_pipeline import (
    LTX2TwoStageResidencyController,
    _plan_ltx2_lora_phase_switch,
)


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

    @staticmethod
    def _plan(
        phase: str,
        strength: float,
        *,
        strengths: dict[str, float],
        use_premerged_stage2: bool,
        base_strength: float | None = None,
    ):
        return _plan_ltx2_lora_phase_switch(
            phase=phase,
            distilled_lora_strength=strength,
            distilled_lora_path="distilled.safetensors",
            stage1_lora_path=None,
            stage1_lora_scale=1.0,
            stage1_distilled_base_strength=base_strength,
            use_premerged_stage2=use_premerged_stage2,
            target_distilled_strengths=strengths,
            merge_weights_for_phase=True,
        )

    def test_resident_hq_stage2_override_targets_transformer_2_and_recovers(self):
        """Stage-2 overrides in resident HQ must update transformer_2 without leaving stale short-circuit state."""
        strengths = {"transformer": 0.25, "transformer_2": 0.5}

        # Overriding stage 2 to 0.0 must deactivate transformer_2, not transformer.
        deactivate_plan = self._plan(
            "stage2", 0.0, strengths=strengths, use_premerged_stage2=True
        )
        self.assertEqual(deactivate_plan.action, "deactivate")
        self.assertEqual(deactivate_plan.target, "transformer_2")
        strengths[deactivate_plan.target] = 0.0

        # Next default request (0.5) must re-merge onto transformer_2, not short-circuit.
        restore_plan = self._plan(
            "stage2", 0.5, strengths=strengths, use_premerged_stage2=True
        )
        self.assertEqual(restore_plan.action, "set_lora")
        self.assertEqual(restore_plan.target, "transformer_2")
        self.assertEqual(restore_plan.targets, ("transformer_2",))
        self.assertEqual(restore_plan.strengths, (0.5,))
        self.assertIs(restore_plan.merge_weights, True)
        strengths[restore_plan.target] = 0.5

        # Subsequent default request short-circuits once transformer_2 holds 0.5 again.
        noop_plan = self._plan(
            "stage2", 0.5, strengths=strengths, use_premerged_stage2=True
        )
        self.assertEqual(noop_plan.action, "noop")
        self.assertEqual(noop_plan.target, "transformer_2")

        # Overriding stage 1 from 0.25 to 0.0 must deactivate transformer, not short-circuit.
        stage1_zero_plan = self._plan(
            "stage1", 0.0, strengths=strengths, use_premerged_stage2=True
        )
        self.assertEqual(stage1_zero_plan.action, "deactivate")
        self.assertEqual(stage1_zero_plan.target, "transformer")

    def test_base_merged_stage1_override_uses_dynamic_delta_without_unmerging(self):
        """A single stage-1 strength override in original HQ must apply a dynamic delta and preserve base-merged fast path."""
        override_plan = self._plan(
            "stage1",
            0.125,
            strengths={"transformer": 0.25},
            use_premerged_stage2=False,
            base_strength=0.25,
        )
        self.assertEqual(override_plan.action, "set_lora")
        self.assertEqual(override_plan.targets, ("transformer",))
        self.assertEqual(override_plan.strengths, (-0.125,))
        self.assertIs(override_plan.merge_weights, False)

        # Returning to the default 0.25 strength deactivates the delta back to the base.
        default_plan = self._plan(
            "stage1",
            0.25,
            strengths={"transformer": 0.125},
            use_premerged_stage2=False,
            base_strength=0.25,
        )
        self.assertEqual(default_plan.action, "deactivate")
        self.assertEqual(default_plan.target, "transformer")


if __name__ == "__main__":
    unittest.main()
