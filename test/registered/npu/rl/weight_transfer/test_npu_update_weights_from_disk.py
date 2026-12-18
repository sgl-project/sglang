"""Regression for in-place disk reload of BF16 experts in Ascend NZ format."""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from safetensors.torch import load_file, save_file

from sglang import Engine
from sglang.test.ascend.test_ascend_utils import QWEN3_30B_A3B_WEIGHTS_PATH
from sglang.test.ascend.test_npu_rl_utils import (
    assert_logprob_signature_equal,
    npu_rl_env,
)
from sglang.test.ascend.test_npu_rl_weights import (
    SIGNATURE_PROMPTS,
    FixedRandomWeightSource,
    WeightUpdateModelCase,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=240, suite="extra-b-test-2-npu-a3")

TOLERANCE = 1e-4
ENGINE_ARGS = {
    "device": "npu",
    "tp_size": 2,
    "dtype": "bfloat16",
    "attention_backend": "ascend",
    "disable_radix_cache": True,
    "disable_overlap_schedule": True,
    "disable_prefill_cuda_graph": True,
    "cuda_graph_max_bs_decode": 1,
    "context_length": 256,
    "mem_fraction_static": 0.2,
}


def signature(engine):
    result = []
    for prompt in SIGNATURE_PROMPTS:
        output = engine.generate(
            prompt, {"temperature": 0, "max_new_tokens": 8}, return_logprob=True
        )
        logprobs = output["meta_info"]["output_token_logprobs"]
        result.append((output["output_ids"], [item[0] for item in logprobs]))
    return result


class TestNPUDiskWeightUpdate(CustomTestCase):
    def assert_signature_equal(self, engine, baseline, message):
        assert_logprob_signature_equal(
            signature(engine), baseline, message, logprob_tolerance=TOLERANCE
        )

    def reload(self, engine, path):
        success, message, *_ = engine.update_weights_from_disk(
            str(path), load_format="auto"
        )
        self.assertTrue(success, message)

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
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, env):
            original = Path(directory) / "original"
            changed = Path(directory) / "changed"
            broken = Path(directory) / "broken"
            sharded = Path(directory) / "sharded"
            FixedRandomWeightSource(case).write_checkpoint(str(original))
            for path in (changed, broken, sharded):
                shutil.copytree(
                    original, path, ignore=shutil.ignore_patterns("*.safetensors")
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
            # Safetensors loads the MoE tensors before the final model norm.
            # Fail after writing changed expert weights, not during file discovery.
            weights["model.norm.weight"] = weights["model.norm.weight"][:-1].clone()
            save_file(weights, broken / "model.safetensors", metadata={"format": "pt"})
            del weights

            with Engine(model_path=str(original), **ENGINE_ARGS) as engine:
                baseline = signature(engine)
                for step in range(2):
                    self.reload(engine, original)
                    self.assert_signature_equal(
                        engine, baseline, f"unchanged checkpoint reload {step + 1}"
                    )
                self.reload(engine, changed)
                changed_signature = signature(engine)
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
                self.reload(engine, original)
                self.assert_signature_equal(engine, baseline, "restore original")
                engine.save_sharded_model(
                    path=str(sharded), pattern=None, max_size=None
                )

            with Engine(
                model_path=str(sharded), load_format="sharded_state", **ENGINE_ARGS
            ) as engine:
                self.assert_signature_equal(engine, baseline, "load sharded checkpoint")
                success, message, *_ = engine.update_weights_from_disk(
                    str(broken), load_format="auto"
                )
                self.assertFalse(success, message)
                self.assertIn("Rolled back to original weights", message)
                self.assert_signature_equal(engine, baseline, "sharded rollback")
                self.reload(engine, changed)
                self.assert_signature_equal(
                    engine, changed_signature, "retry after sharded rollback"
                )


if __name__ == "__main__":
    unittest.main()
