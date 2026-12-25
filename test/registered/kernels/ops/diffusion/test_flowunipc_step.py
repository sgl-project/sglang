"""FlowUniPC fused scheduler step against the eager scheduler update chain."""

import unittest

import torch

from sglang.kernels.ops.diffusion import (
    build_flow_unipc_coefficients,
    can_use_flow_unipc_step,
    flow_unipc_step,
)
from sglang.multimodal_gen.runtime.models.schedulers import (
    scheduling_flow_unipc_multistep as fu,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_unipc_multistep import (
    FlowUniPCMultistepScheduler,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

BF16 = torch.bfloat16


def _reset_gate(disabled: bool = False) -> None:
    gate = fu._FLOW_UNIPC_STEP_GATE
    gate.disabled = disabled
    gate.verified = False
    gate.verified_sigs = set()


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


class TestFlowUniPCStep(CustomTestCase):
    def tearDown(self):
        _reset_gate()

    def _scheduler(self, steps: int = 8, **cfg) -> FlowUniPCMultistepScheduler:
        sched = FlowUniPCMultistepScheduler(**cfg)
        sched.set_timesteps(steps, device="cuda")
        return sched

    def _trajectory(self, cfg: dict, steps: int, shape=(1, 4, 8, 8), seed: int = 0):
        torch.manual_seed(seed)
        sample = torch.randn(shape, device="cuda", dtype=BF16)
        mos = [torch.randn(shape, device="cuda", dtype=BF16) for _ in range(steps)]
        sched = FlowUniPCMultistepScheduler(**cfg)
        sched.set_timesteps(steps, device="cuda")
        x = sample
        outs = []
        for k, t in enumerate(sched.timesteps):
            x = sched.step(mos[k], t, x).prev_sample
            outs.append(x.clone())
        return outs, sched

    def _assert_trajectory_exact(
        self, cfg: dict, steps: int, shape=(1, 4, 8, 8), seed: int = 0
    ) -> None:
        _reset_gate(disabled=True)
        eager_outs, eager = self._trajectory(cfg, steps, shape, seed)
        _reset_gate()
        fused_outs, fused = self._trajectory(cfg, steps, shape, seed)
        gate = fu._FLOW_UNIPC_STEP_GATE
        self.assertFalse(gate.disabled)
        self.assertTrue(gate.verified_sigs)
        for k, (a, b) in enumerate(zip(eager_outs, fused_outs, strict=True)):
            self.assertTrue(_bits_equal(a, b), f"step {k} prev_sample mismatch")
        self.assertEqual(eager.lower_order_nums, fused.lower_order_nums)
        self.assertEqual(eager.this_order, fused.this_order)
        self.assertEqual(len(eager.model_outputs), len(fused.model_outputs))
        for a, b in zip(eager.model_outputs, fused.model_outputs, strict=True):
            if a is None or b is None:
                self.assertIs(a, b)
            else:
                self.assertTrue(_bits_equal(a, b))
        if eager.last_sample is None:
            self.assertIsNone(fused.last_sample)
        else:
            self.assertTrue(_bits_equal(eager.last_sample, fused.last_sample))

    def test_kernel_bit_exact_vs_eager(self):
        torch.manual_seed(0)
        steps = 8
        shape = (1, 4, 8, 8)
        sample = torch.randn(shape, device="cuda", dtype=BF16)
        model_output = torch.randn(shape, device="cuda", dtype=BF16)
        last_sample = torch.randn(shape, device="cuda", dtype=BF16)
        prev_m = torch.randn(shape, device="cuda", dtype=BF16)
        prev_prev_m = torch.randn(shape, device="cuda", dtype=BF16)
        for solver_type in ("bh2", "bh1"):
            sched = self._scheduler(steps, shift=3.0, solver_type=solver_type)
            table = build_flow_unipc_coefficients(
                sched.sigmas, solver_type=solver_type, num_steps=steps
            )
            for corr_order in (0, 1, 2):
                for pred_order in (1, 2):
                    k = 5 if corr_order == 2 else (4 if corr_order == 1 else 3)
                    sched._step_index = k
                    sched.model_outputs = [prev_prev_m, prev_m]
                    # Eager reference for the same snapshot state.
                    m_conv = sched.convert_model_output(model_output, sample=sample)
                    corrected = None
                    x_pred = sample
                    if corr_order:
                        corrected = sched.multistep_uni_c_bh_update(
                            this_model_output=m_conv,
                            last_sample=last_sample,
                            this_sample=sample,
                            order=corr_order,
                        )
                        x_pred = corrected
                    saved = sched.model_outputs
                    sched.model_outputs = [prev_m, m_conv]
                    try:
                        ref_prev = sched.multistep_uni_p_bh_update(
                            model_output=model_output, sample=x_pred, order=pred_order
                        )
                    finally:
                        sched.model_outputs = saved
                    prev, corr, mc = flow_unipc_step(
                        sample,
                        model_output,
                        table[k],
                        last_sample=last_sample if corr_order else None,
                        prev_model_output=prev_m,
                        prev_prev_model_output=prev_prev_m if corr_order == 2 else None,
                        corrector_order=corr_order,
                        predictor_order=pred_order,
                    )
                    tag = f"{solver_type} corr={corr_order} pred={pred_order}"
                    self.assertTrue(_bits_equal(prev, ref_prev), tag)
                    self.assertTrue(_bits_equal(mc, m_conv), tag)
                    if corr_order:
                        self.assertTrue(_bits_equal(corr, corrected), tag)
                    else:
                        self.assertIsNone(corr)

    def test_scheduler_step_uses_verified_fast_path(self):
        shape = (1, 4, 8, 8)
        _reset_gate()
        self._trajectory(dict(shift=3.0), 10, shape)
        gate = fu._FLOW_UNIPC_STEP_GATE
        self.assertFalse(gate.disabled)
        # first step has no corrector; middle steps use order 2 + order 2;
        # the final step drops the predictor to order 1 (lower_order_final).
        for sig in (
            (BF16, shape, 0, 1),
            (BF16, shape, 1, 2),
            (BF16, shape, 2, 2),
            (BF16, shape, 2, 1),
        ):
            self.assertTrue(gate.is_verified(sig), sig)

    def test_trajectory_bit_exact(self):
        self._assert_trajectory_exact(dict(shift=3.0), 50)
        self._assert_trajectory_exact(dict(shift=3.0), 50, (1, 16, 21, 60, 104))
        self._assert_trajectory_exact(dict(shift=3.0, solver_type="bh1"), 30)
        self._assert_trajectory_exact(dict(shift=1.0), 20)
        self._assert_trajectory_exact(dict(shift=3.0, disable_corrector=(0, 3, 7)), 20)
        self._assert_trajectory_exact(dict(shift=3.0), 4)
        self._assert_trajectory_exact(dict(shift=3.0), 3)
        self._assert_trajectory_exact(dict(shift=3.0), 2)
        self._assert_trajectory_exact(dict(shift=3.0), 1)
        self._assert_trajectory_exact(dict(shift=3.0, lower_order_final=False), 10)
        self._assert_trajectory_exact(dict(shift=3.0, solver_order=1), 10)
        self._assert_trajectory_exact(dict(shift=3.0, final_sigmas_type="sigma_min"), 8)

    def test_non_eligible_configs_fall_back(self):
        for cfg in (
            dict(shift=3.0, solver_order=3),
            dict(shift=3.0, thresholding=True),
            dict(shift=3.0, predict_x0=False),
        ):
            _reset_gate(disabled=True)
            eager_outs, _ = self._trajectory(cfg, 6)
            _reset_gate()
            fused_outs, _ = self._trajectory(cfg, 6)
            gate = fu._FLOW_UNIPC_STEP_GATE
            self.assertEqual(gate.verified_sigs, set(), cfg)
            self.assertFalse(gate.disabled)
            for a, b in zip(eager_outs, fused_outs, strict=True):
                self.assertTrue(_bits_equal(a, b))

    def test_can_use_rejects_unsupported(self):
        sched = self._scheduler(6)
        table = build_flow_unipc_coefficients(
            sched.sigmas, solver_type="bh2", num_steps=6
        )
        shape = (1, 4, 8, 8)
        sample = torch.randn(shape, device="cuda", dtype=BF16)
        model_output = torch.randn(shape, device="cuda", dtype=BF16)
        hist = torch.randn(shape, device="cuda", dtype=BF16)
        coef = table[2]
        for corr_order in (0, 1, 2):
            for pred_order in (1, 2):
                self.assertTrue(
                    can_use_flow_unipc_step(
                        sample,
                        model_output,
                        coef,
                        last_sample=hist if corr_order else None,
                        prev_model_output=hist
                        if (corr_order or pred_order == 2)
                        else None,
                        prev_prev_model_output=hist if corr_order == 2 else None,
                        corrector_order=corr_order,
                        predictor_order=pred_order,
                    )
                )
        # float32 latents are not covered
        self.assertFalse(
            can_use_flow_unipc_step(sample.float(), model_output.float(), coef)
        )
        # non-contiguous sample
        self.assertFalse(
            can_use_flow_unipc_step(sample.transpose(2, 3), model_output, coef)
        )
        # mismatched shape / dtype
        self.assertFalse(
            can_use_flow_unipc_step(
                sample,
                torch.randn(1, 4, 8, 4, device="cuda", dtype=BF16),
                coef,
            )
        )
        self.assertFalse(can_use_flow_unipc_step(sample, model_output.half(), coef))
        # coefficient row must be a contiguous fp32 vector of >= 12 entries
        self.assertFalse(can_use_flow_unipc_step(sample, model_output, coef.double()))
        self.assertFalse(can_use_flow_unipc_step(sample, model_output, coef[:4]))
        # history tensors are required by the matching orders
        self.assertFalse(
            can_use_flow_unipc_step(
                sample, model_output, coef, corrector_order=1, predictor_order=1
            )
        )
        self.assertFalse(
            can_use_flow_unipc_step(
                sample,
                model_output,
                coef,
                last_sample=hist,
                prev_model_output=hist,
                corrector_order=2,
                predictor_order=1,
            )
        )
        self.assertFalse(
            can_use_flow_unipc_step(sample, model_output, coef, predictor_order=2)
        )
        # unsupported orders
        self.assertFalse(
            can_use_flow_unipc_step(
                sample, model_output, coef, corrector_order=3, predictor_order=1
            )
        )
        self.assertFalse(
            can_use_flow_unipc_step(sample, model_output, coef, predictor_order=3)
        )
        # cpu tensors
        self.assertFalse(
            can_use_flow_unipc_step(sample.cpu(), model_output.cpu(), coef.cpu())
        )
        # invalid coefficient-table requests
        with self.assertRaises(ValueError):
            build_flow_unipc_coefficients(sched.sigmas, solver_type="heun", num_steps=6)
        with self.assertRaises(ValueError):
            build_flow_unipc_coefficients(sched.sigmas, solver_type="bh2", num_steps=7)


if __name__ == "__main__":
    unittest.main()
