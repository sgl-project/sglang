"""Phase 3 NPU tests: LoRA adapters delivered as serialized tensors.

An RL trainer holds adapter weights in memory, so the engine must accept them
without a checkpoint. Both payload shapes the trainer can send are covered:
one serialized state dict per rank, and one flattened buffer per rank. The
oracle is the *same* adapter loaded from disk by ``/load_lora_adapter``: the
two paths must produce identical tokens and token logprobs.
"""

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
    unload_lora_adapter,
    write_lora_adapter,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=600, suite="extra-b-test-1-npu-a3")
register_npu_ci(est_time=600, suite="nightly-test-1-npu-a3", nightly=True)

HAVE_MODEL = os.path.isfile(os.path.join(MODEL, "config.json"))


@unittest.skipUnless(HAVE_MODEL, f"model not found: {MODEL}")
class TestNpuLoraLoadFromTensor(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.tensors = lora_adapter_tensors(MODEL)
        cls.config = lora_adapter_config(MODEL)
        adapter_dir = tempfile.TemporaryDirectory(prefix="npu-lora-adapter-")
        cls.addClassCleanup(adapter_dir.cleanup)
        cls.adapter_dir = write_lora_adapter(
            os.path.join(adapter_dir.name, "adapter"), cls.tensors, cls.config
        )
        server = npu_server(MODEL, extra_args=LORA_TEST_SERVER_ARGS, env=npu_rl_env())
        cls.base_url = server.__enter__()
        cls.addClassCleanup(server.__exit__, None, None, None)
        cls.baseline = logprob_signature(cls.base_url, LORA_TEST_PROMPTS)
        assert_zero_lora_matches_base(
            cls.base_url,
            os.path.join(adapter_dir.name, "zero"),
            cls.tensors,
            cls.config,
            cls.baseline,
        )

    def tearDown(self):
        for lora_name in (
            "disk-adapter",
            "tensor-adapter",
            "flat-adapter",
        ):
            try:
                unload_lora_adapter(self.base_url, lora_name)
            except Exception:
                pass

    def _load_disk_adapter(self, lora_name: str) -> None:
        load_lora_adapter(self.base_url, lora_name, self.adapter_dir)

    def _signature(self, lora_name: str):
        return logprob_signature(self.base_url, LORA_TEST_PROMPTS, lora_path=lora_name)

    def test_01_tensor_load_matches_disk_adapter(self):
        self._load_disk_adapter("disk-adapter")
        from_disk = self._signature("disk-adapter")
        self.assertNotEqual(
            [item[0] for item in from_disk],
            [item[0] for item in self.baseline],
            "the adapter had no effect -- the payload is a no-op",
        )

        load_lora_adapter_from_tensors(
            self.base_url, "tensor-adapter", self.tensors, self.config
        )
        assert_logprob_signature_equal(
            self._signature("tensor-adapter"),
            from_disk,
            "adapter loaded from tensors does not match the same adapter on disk",
            logprob_tolerance=LORA_LOGPROB_TOLERANCE,
        )

        # The adapter just loaded must not be aliased to the disk one: with the
        # disk adapter gone, the tensor-loaded copy still has to produce it.
        unload_lora_adapter(self.base_url, "disk-adapter")
        assert_logprob_signature_equal(
            self._signature("tensor-adapter"),
            from_disk,
            "unloading the disk adapter changed the tensor-loaded adapter",
            logprob_tolerance=LORA_LOGPROB_TOLERANCE,
        )
        assert_logprob_signature_equal(
            logprob_signature(self.base_url, LORA_TEST_PROMPTS),
            self.baseline,
            "requests without lora_path changed while an adapter was loaded",
            logprob_tolerance=LORA_LOGPROB_TOLERANCE,
        )

    def test_02_flattened_bucket_matches_per_tensor(self):
        self._load_disk_adapter("disk-adapter")
        from_disk = self._signature("disk-adapter")

        load_lora_adapter_from_tensors(
            self.base_url, "tensor-adapter", self.tensors, self.config
        )
        per_tensor = self._signature("tensor-adapter")

        load_lora_adapter_from_tensors(
            self.base_url,
            "flat-adapter",
            self.tensors,
            self.config,
            load_format="flattened_bucket",
        )
        assert_logprob_signature_equal(
            self._signature("flat-adapter"),
            per_tensor,
            "flattened_bucket adapter does not match the per-tensor payload",
            logprob_tolerance=LORA_LOGPROB_TOLERANCE,
        )
        assert_logprob_signature_equal(
            self._signature("flat-adapter"),
            from_disk,
            "flattened_bucket adapter does not match the same adapter on disk",
            logprob_tolerance=LORA_LOGPROB_TOLERANCE,
        )


if __name__ == "__main__":
    unittest.main()
