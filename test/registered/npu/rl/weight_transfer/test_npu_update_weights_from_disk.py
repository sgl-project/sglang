"""Regression for in-place disk reload of BF16 experts in Ascend NZ format."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path

from safetensors.torch import load_file, save_file

from sglang.test.ascend.test_ascend_utils import QWEN3_30B_A3B_WEIGHTS_PATH
from sglang.test.ascend.test_npu_rl_utils import (
    assert_logprob_signature_equal,
    logprob_signature,
    npu_rl_env,
    npu_server,
    post,
)
from sglang.test.ascend.test_npu_rl_weights import (
    SIGNATURE_PROMPTS,
    FixedRandomWeightSource,
    WeightUpdateModelCase,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=120, suite="extra-b-test-2-npu-a3")

TOLERANCE = 1e-4
SERVER_ARGS = (
    "--tp-size",
    "2",
    "--dtype",
    "bfloat16",
    "--attention-backend",
    "ascend",
    "--disable-radix-cache",
    "--disable-overlap-schedule",
    "--disable-prefill-cuda-graph",
    "--cuda-graph-max-bs-decode",
    "1",
    "--context-length",
    "256",
    "--mem-fraction-static",
    "0.2",
)


class TestNPUDiskWeightUpdate(CustomTestCase):
    def test_reload_and_restore_bf16_moe_weights(self):
        model = os.environ.get(
            "SGLANG_TEST_NPU_QWEN3_MOE_MODEL", QWEN3_30B_A3B_WEIGHTS_PATH
        )
        case = WeightUpdateModelCase(
            id="qwen3-moe-disk-reload",
            model=model,
            hf_overrides={
                "num_hidden_layers": 2,
                "hidden_size": 512,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 128,
                "intermediate_size": 512,
            },
        )
        env = {
            **npu_rl_env(),
            "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT": "0",
            "HCCL_NPU_SOCKET_PORT_RANGE": os.environ.get(
                "HCCL_NPU_SOCKET_PORT_RANGE",
                f"{30000 + (os.getpid() * 7) % 20000}-{30099 + (os.getpid() * 7) % 20000}",
            ),
        }
        with tempfile.TemporaryDirectory() as directory:
            original = Path(directory) / "original"
            changed = Path(directory) / "changed"
            FixedRandomWeightSource(case).write_checkpoint(str(original))
            shutil.copytree(
                original, changed, ignore=shutil.ignore_patterns("*.safetensors")
            )
            weights = load_file(original / "model.safetensors")
            experts = [
                name
                for name in weights
                if ".mlp.experts." in name and name.endswith(".down_proj.weight")
            ]
            self.assertTrue(experts)
            for name in experts:
                weights[name] = weights[name].new_zeros(weights[name].shape)
            save_file(weights, changed / "model.safetensors", metadata={"format": "pt"})
            del weights

            with npu_server(str(original), extra_args=SERVER_ARGS, env=env) as url:

                def signature():
                    return logprob_signature(url, SIGNATURE_PROMPTS)

                def load(path):
                    response = post(
                        url, "/update_weights_from_disk", {"model_path": str(path)}
                    ).json()
                    self.assertTrue(response["success"], response)

                def assert_baseline(message):
                    assert_logprob_signature_equal(
                        signature(), baseline, message, logprob_tolerance=TOLERANCE
                    )

                baseline = signature()
                for step in range(2):
                    load(original)
                    assert_baseline(f"unchanged checkpoint reload {step + 1}")
                load(changed)
                changed_signature = signature()
                self.assertTrue(
                    any(
                        ids != ref_ids
                        or any(abs(a - b) > TOLERANCE for a, b in zip(lp, ref_lp))
                        for (ids, lp), (ref_ids, ref_lp) in zip(
                            changed_signature, baseline
                        )
                    ),
                    "reloading changed expert weights did not change the output",
                )
                load(original)
                assert_baseline(
                    "reloading original checkpoint did not restore startup output"
                )


if __name__ == "__main__":
    unittest.main()
