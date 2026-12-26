"""FlowMatch Euler fused scheduler step against the eager scheduler update."""

import unittest

import torch

from sglang.kernels.ops.diffusion import (
    can_use_flowmatch_euler_step,
    flowmatch_euler_step,
)
from sglang.multimodal_gen.runtime.models.schedulers import (
    scheduling_flow_match_euler_discrete as fme,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestFlowMatchEulerStep(CustomTestCase):
    def _scheduler(self, steps: int = 50) -> FlowMatchEulerDiscreteScheduler:
        sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)
        sched.set_timesteps(steps, device="cuda")
        return sched

    def test_kernel_bit_exact_vs_eager(self):
        torch.manual_seed(0)
        sched = self._scheduler()
        for dtype in (torch.bfloat16, torch.float16):
            for shape in ((1, 16, 83, 83), (1, 16, 21, 60, 104)):
                sample = torch.randn(shape, device="cuda", dtype=dtype)
                model_output = torch.randn(shape, device="cuda", dtype=dtype)
                for step in (0, 7, 23, 49):
                    assert can_use_flowmatch_euler_step(
                        sample, model_output, sched.sigmas, step
                    )
                    out = flowmatch_euler_step(sample, model_output, sched.sigmas, step)
                    dt = sched.sigmas[step + 1] - sched.sigmas[step]
                    ref = (sample.float() + dt * model_output).to(dtype)
                    self.assertEqual(out.dtype, dtype)
                    self.assertTrue(
                        torch.equal(out.view(torch.int16), ref.view(torch.int16))
                    )

    def test_scheduler_step_uses_verified_fast_path(self):
        torch.manual_seed(0)
        sched = self._scheduler()
        for dtype in (torch.bfloat16, torch.float16):
            shape = (1, 16, 21, 60, 104)
            sample = torch.randn(shape, device="cuda", dtype=dtype)
            model_output = torch.randn(shape, device="cuda", dtype=dtype)
            for step in (0, 7, 49):
                sched._step_index = step
                out = sched.step(
                    model_output=model_output,
                    timestep=sched.timesteps[step],
                    sample=sample,
                    return_dict=False,
                )[0]
                sched._step_index = step
                ref = (
                    sample.float()
                    + (sched.sigmas[step + 1] - sched.sigmas[step]) * model_output
                ).to(dtype)
                self.assertTrue(
                    torch.equal(out.view(torch.int16), ref.view(torch.int16))
                )
            self.assertTrue(fme._EULER_STEP_GATE.is_verified((dtype, tuple(shape))))

    def test_can_use_rejects_unsupported(self):
        sched = self._scheduler()
        sample = torch.randn(1, 4, 8, 8, device="cuda", dtype=torch.bfloat16)
        model_output = torch.randn_like(sample)
        self.assertTrue(
            can_use_flowmatch_euler_step(sample, model_output, sched.sigmas, 0)
        )
        # float32 model dtype is not covered
        self.assertFalse(
            can_use_flowmatch_euler_step(
                sample.float(), model_output.float(), sched.sigmas, 0
            )
        )
        # non-contiguous sample
        self.assertFalse(
            can_use_flowmatch_euler_step(
                sample.transpose(2, 3), model_output, sched.sigmas, 0
            )
        )
        # sigma index past the schedule
        self.assertFalse(
            can_use_flowmatch_euler_step(
                sample, model_output, sched.sigmas, sched.sigmas.numel() - 1
            )
        )
        # uninitialised step index (None)
        self.assertFalse(
            can_use_flowmatch_euler_step(sample, model_output, sched.sigmas, None)
        )


if __name__ == "__main__":
    unittest.main()
