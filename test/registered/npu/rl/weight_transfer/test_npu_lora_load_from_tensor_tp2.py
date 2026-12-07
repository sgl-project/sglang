"""Verify per-rank LoRA tensor loading on two Ascend NPUs."""

import os
import tempfile
import unittest

from sglang.test.ascend.test_ascend_utils import QWEN3_0_6B_WEIGHTS_PATH as MODEL
from sglang.test.ascend.test_npu_rl_utils import (
    LORA_LOGPROB_TOLERANCE,
    LORA_TEST_PROMPTS,
    LORA_TEST_SERVER_ARGS,
    assert_logprob_signature_equal,
    assert_zero_lora_matches_base,
    load_lora_adapter,
    load_lora_adapter_from_tensors,
    logprob_signature,
    lora_adapter_config,
    lora_adapter_tensors,
    npu_rl_env,
    npu_server,
    write_lora_adapter,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=600, suite="extra-b-test-2-npu-a3")
register_npu_ci(est_time=600, suite="nightly-test-2-npu-a3", nightly=True)

HAVE_MODEL = os.path.isfile(os.path.join(MODEL, "config.json"))
TP_SIZE = 2


@unittest.skipUnless(HAVE_MODEL, f"model not found: {MODEL}")
class TestNpuLoraLoadFromTensorTP2(CustomTestCase):
    def test_tensor_payloads_match_disk_adapter(self):
        tensors = lora_adapter_tensors(MODEL)
        config = lora_adapter_config(MODEL)
        env = npu_rl_env()
        first_port = 30000 + (os.getpid() * 7) % 20000
        env["HCCL_NPU_SOCKET_PORT_RANGE"] = os.environ.get(
            "HCCL_NPU_SOCKET_PORT_RANGE", f"{first_port}-{first_port + 99}"
        )
        with (
            tempfile.TemporaryDirectory(prefix="npu-lora-tp2-") as temp_dir,
            npu_server(
                MODEL,
                extra_args=(*LORA_TEST_SERVER_ARGS, "--tp-size", str(TP_SIZE)),
                env=env,
            ) as base_url,
        ):
            adapter_dir = write_lora_adapter(
                os.path.join(temp_dir, "adapter"), tensors, config
            )
            baseline = logprob_signature(base_url, LORA_TEST_PROMPTS)
            assert_zero_lora_matches_base(
                base_url, os.path.join(temp_dir, "zero"), tensors, config, baseline
            )
            load_lora_adapter(base_url, "disk-adapter", adapter_dir)
            from_disk = logprob_signature(
                base_url, LORA_TEST_PROMPTS, lora_path="disk-adapter"
            )
            self.assertNotEqual(
                [item[0] for item in from_disk],
                [item[0] for item in baseline],
                "the disk adapter had no effect on TP=2",
            )

            for name, load_format in (
                ("tensor-adapter", None),
                ("flat-adapter", "flattened_bucket"),
            ):
                load_lora_adapter_from_tensors(
                    base_url,
                    name,
                    tensors,
                    config,
                    load_format=load_format,
                    tp_size=TP_SIZE,
                )
                assert_logprob_signature_equal(
                    logprob_signature(base_url, LORA_TEST_PROMPTS, lora_path=name),
                    from_disk,
                    f"{name} does not match the disk adapter on TP=2",
                    logprob_tolerance=LORA_LOGPROB_TOLERANCE,
                )


if __name__ == "__main__":
    unittest.main()
