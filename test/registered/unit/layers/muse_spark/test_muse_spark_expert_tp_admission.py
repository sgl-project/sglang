"""Muse expert TP admits an NVFP4 shard that Marlin pads (96 wide at TP2) as
long as the checkpoint splits into whole 16-value scale groups per rank, and
keeps the 128-aligned shard check for TRT-LLM and for BF16 experts."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.models import muse_spark
from sglang.srt.runtime_context import get_flags
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


class _Admitted(Exception):
    pass


class TestMuseExpertTpAdmission(CustomTestCase):
    def test_marlin_takes_unaligned_nvfp4_shards(self):
        moe = get_flags().moe
        saved = moe.runner_backend
        self.addCleanup(setattr, moe, "runner_backend", saved)
        parallel = SimpleNamespace(
            tp_size=2, moe_tp_size=2, moe_tp_rank=0, moe_ep_size=1, moe_ep_rank=0
        )
        config = SimpleNamespace(
            num_shared_experts=0,
            num_local_experts=4,
            num_experts_per_tok=2,
            routed_scaling_factor=1.0,
            output_multiplier=1.0,
            hidden_size=256,
            moe_hidden_size=256,
            moe_intermediate_size=192,
        )
        marlin, trtllm = MoeRunnerBackend.MARLIN, MoeRunnerBackend.FLASHINFER_TRTLLM
        for backend, nvfp4, width, refusal in (
            (marlin, True, 192, None),
            # 200 / 2 = 100 per rank splits a 16-value scale group.
            (marlin, True, 200, "divisible by 32"),
            (trtllm, True, 192, "divisible by 256"),
            (marlin, False, 192, "divisible by 256"),
        ):
            with self.subTest(backend=backend.value, nvfp4=nvfp4, width=width):
                moe.runner_backend = backend
                config.moe_intermediate_size = width
                with (
                    mock.patch.object(
                        muse_spark, "get_parallel", return_value=parallel
                    ),
                    mock.patch.object(
                        muse_spark, "is_dp_attention_enabled", return_value=False
                    ),
                    mock.patch.object(muse_spark, "is_cuda", return_value=True),
                    mock.patch.object(
                        torch.cuda, "get_device_capability", return_value=(10, 0)
                    ),
                    # The router is the first module built after the checks.
                    mock.patch.object(
                        muse_spark, "MuseSpark1xRouter", side_effect=_Admitted
                    ),
                ):
                    expected = (
                        self.assertRaises(_Admitted)
                        if refusal is None
                        else self.assertRaisesRegex(ValueError, refusal)
                    )
                    with expected:
                        muse_spark.MuseSpark1xMoE(
                            config, 0, nvfp4_checkpoint=nvfp4, prefix="mlp"
                        )


if __name__ == "__main__":
    unittest.main()
