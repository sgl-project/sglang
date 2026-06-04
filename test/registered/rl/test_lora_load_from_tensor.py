import json
import os
import unittest
from types import SimpleNamespace

from huggingface_hub import snapshot_download
from safetensors.torch import load_file

import sglang as sgl
from sglang.srt.utils import retry
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="nightly", runner_config="1-gpu-small")
# backend-specific: the HIP build of the Triton LoRA kernels serving an adapter
# that arrived as serialized tensors, checked by the exact-text oracle.
register_amd_ci(est_time=90, suite="nightly-test-1-gpu-amd", nightly=True)

MODEL_PATH = "Qwen/Qwen3-0.6B"
LORA_REPO = "charent/self_cognition_Alice"
TEST_PROMPT = "Hello, my name is"
EXPECTED_OUTPUT = (
    " Alice, and I am a software engineer. I am excited to share my journey"
)
MAX_NEW_TOKENS = 16


def load_lora_via_stream(engine, lora_name, tensors, config_dict):
    """Wire-load an adapter over the stream path: register (control plane) +
    prefixed tensors through a sync_base=False weight-update session."""
    result = engine.register_lora_adapter(lora_name=lora_name, config_dict=config_dict)
    if not result.success:
        return SimpleNamespace(success=False, error_message=result.error_message)
    engine.begin_weight_update(selector="all", sync_base=False)
    engine.update_weights_from_tensor(
        named_tensors=[
            (f"{lora_name}:{key}", tensor) for key, tensor in tensors.items()
        ]
    )
    success, message = engine.end_weight_update()
    return SimpleNamespace(success=success, error_message=message)


def loaded_adapter_names(engine):
    return list(engine.tokenizer_manager.lora_registry._registry.keys())


class TestLoRALoadFromTensor(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = sgl.Engine(
            model_path=MODEL_PATH,
            enable_lora=True,
            max_lora_rank=64,
            lora_target_modules=["all"],
            mem_fraction_static=0.6,
            log_level="error",
        )

        # The hub's API quota is shared by every CI runner, and a 429 asks for
        # a wait of about a minute; a setUpClass failure is not retried by CI.
        lora_adapter = retry(
            lambda: snapshot_download(
                repo_id=LORA_REPO,
                allow_patterns=["adapter_model.safetensors", "adapter_config.json"],
            ),
            max_retry=3,
            initial_delay=30,
        )
        # Load tensors and config from downloaded adapter
        cls.lora_tensors = load_file(
            os.path.join(lora_adapter, "adapter_model.safetensors")
        )
        with open(os.path.join(lora_adapter, "adapter_config.json"), "r") as f:
            cls.lora_config_dict = json.load(f)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "engine"):
            cls.engine.shutdown()

    def _load(self, lora_name):
        result = load_lora_via_stream(
            self.engine, lora_name, self.lora_tensors, self.lora_config_dict
        )
        self.assertTrue(
            result.success, f"Failed to load LoRA from tensors: {result.error_message}"
        )

    def _generate(self, lora_path):
        """The first len(EXPECTED_OUTPUT) characters generated for TEST_PROMPT."""
        output = self.engine.generate(
            prompt=[TEST_PROMPT],
            sampling_params={"max_new_tokens": MAX_NEW_TOKENS, "temperature": 0.0},
            lora_path=lora_path,
        )
        print(f"[lora_path={lora_path}] {output[0]}")
        return output[0]["text"][: len(EXPECTED_OUTPUT)]

    def test_lora_stream_register_rejected_over_cap(self):
        """Streamed adapters have no path to reload from, so the cap rejects new
        registrations instead of evicting; same-name upserts stay allowed."""
        MAX_LOADED_LORAS = 8
        test_engine = sgl.Engine(
            model_path=MODEL_PATH,
            enable_lora=True,
            max_lora_rank=64,
            lora_target_modules=["all"],
            mem_fraction_static=0.6,
            log_level="error",
            max_loaded_loras=MAX_LOADED_LORAS,
        )

        TEST_LORA_COUNT = 10
        for i in range(TEST_LORA_COUNT):
            result = load_lora_via_stream(
                test_engine,
                f"self_cognition_Alice_{i}",
                self.lora_tensors,
                self.lora_config_dict,
            )
            if i < MAX_LOADED_LORAS:
                self.assertTrue(
                    result.success,
                    f"Failed to load LoRA adapter {i}: {result.error_message}",
                )
            else:
                self.assertFalse(
                    result.success,
                    f"Adapter {i} should have been rejected over the cap",
                )
                self.assertIn("max-loaded-loras", result.error_message)

        loaded = loaded_adapter_names(test_engine)
        self.assertEqual(
            loaded,
            [f"self_cognition_Alice_{i}" for i in range(MAX_LOADED_LORAS)],
            f"Loaded adapters do not match the first {MAX_LOADED_LORAS} registrations: {loaded}",
        )

        # Same-name upsert must still pass at the cap.
        result = load_lora_via_stream(
            test_engine,
            "self_cognition_Alice_0",
            self.lora_tensors,
            self.lora_config_dict,
        )
        self.assertTrue(result.success, f"Upsert at cap failed: {result.error_message}")

    def test_register_rejects_name_holding_the_separator(self):
        """A name holding ':' could never be matched by its own streamed tensors,
        since the first ':' is what splits adapter from tensor key."""
        result = self.engine.register_lora_adapter(
            lora_name="team:alice",
            config_dict=self.lora_config_dict,
        )
        self.assertFalse(result.success, "':' in an adapter name must be rejected")
        self.assertIn("must not contain ':'", result.error_message)
        self.assertNotIn("team:alice", loaded_adapter_names(self.engine))

    def test_lora_e2e_load_from_tensor_params(self):
        """Load, generate, unload, reload, generate: the adapted text must be
        exact after the first load and again after the reload."""
        lora_name = "self_cognition_Alice"
        self._load(lora_name)

        self.assertNotEqual(
            self._generate(lora_path=None),
            EXPECTED_OUTPUT,
            "Output before applying LoRA should not match expected result",
        )
        self.assertEqual(
            self._generate(lora_path=[lora_name]),
            EXPECTED_OUTPUT,
            "Output after applying LoRA does not match expected result",
        )

        result = self.engine.unload_lora_adapter(lora_name)
        self.assertTrue(
            result.success, f"Failed to unload LoRA: {result.error_message}"
        )

        self._load(lora_name)
        self.assertEqual(
            self._generate(lora_path=[lora_name]),
            EXPECTED_OUTPUT,
            "Output after reloading LoRA does not match expected result",
        )

    def test_lora_e2e_load_from_flattened_bucket(self):
        """Test loading LoRA via FlattenedTensorBucket format (RL weight sync path)."""
        from sglang.srt.utils import MultiprocessingSerializer
        from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket

        lora_name = "self_cognition_Alice_flattened"
        named_tensors = [
            (f"{lora_name}:{key}", tensor) for key, tensor in self.lora_tensors.items()
        ]
        bucket = FlattenedTensorBucket(named_tensors=named_tensors)
        bucket_dict = {
            "flattened_tensor": bucket.get_flattened_tensor(),
            "metadata": bucket.get_metadata(),
        }
        serialized = MultiprocessingSerializer.serialize(bucket_dict, output_str=True)

        result = self.engine.register_lora_adapter(
            lora_name=lora_name, config_dict=self.lora_config_dict
        )
        self.assertTrue(result.success, f"Failed: {result.error_message}")
        self.engine.begin_weight_update(selector="all", sync_base=False)
        self.engine.update_weights_from_tensor(
            named_tensors=[serialized], load_format="flattened_bucket"
        )
        success, message = self.engine.end_weight_update()
        self.assertTrue(success, f"Failed: {message}")

        output = self.engine.generate(
            prompt=[TEST_PROMPT],
            sampling_params={"max_new_tokens": MAX_NEW_TOKENS, "temperature": 0.0},
            lora_path=["self_cognition_Alice_flattened"],
        )
        self.assertEqual(
            output[0]["text"][: len(EXPECTED_OUTPUT)],
            EXPECTED_OUTPUT,
            "Output after applying LoRA via flattened bucket does not match expected",
        )


if __name__ == "__main__":
    unittest.main()
