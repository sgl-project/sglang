import unittest

import openai

from sglang.test.ascend.test_ascend_utils import COSMOS3_NANO_REASONER_WEIGHTS_PATH
from sglang.test.ascend.vlm_utils import TestVLMModels


class TestCosmos3NanoReasoner(TestVLMModels):
    """Testcase: verify the Cosmos3-Nano Reasoner (understanding tower) on Ascend NPU.

    [Test Category] Model
    [Test Target] nvidia/Cosmos3-Nano

    Cosmos3-Nano is a unified diffusers-layout checkpoint that stores a Qwen3-VL
    understanding tower next to a generation (diffusion) tower. Only the
    understanding tower is served: ``Cosmos3ForConditionalGeneration`` loads the
    LLM from ``transformer/*.safetensors`` and the ViT from
    ``vision_encoder/model.safetensors``, dropping every generation-tower weight
    in ``hf_to_sglang_mapper``. The tests below therefore only cover Reasoner
    text/understanding behaviour.

    The understanding tower is 8.64B params (Qwen3-VL-8B-Instruct text tower +
    Qwen3-VL ViT), so a single 64G card is enough; KV cache is 144KB/token, hence
    ``--context-length`` is pinned instead of inheriting the checkpoint's 256K.

    The checkpoint is not provisioned on the Ascend CI runners, so this case lives
    under ``test/manual/ascend`` instead of being registered with ``register_npu_ci``.
    """

    model = COSMOS3_NANO_REASONER_WEIGHTS_PATH

    # Lower bound only. The understanding tower matches Qwen3-VL-8B-Instruct, so
    # reuse the threshold of the sibling Qwen3-VL-8B NPU test and tighten it once
    # the first NPU baseline is on record.
    mmmu_accuracy = 0.2

    other_args = [
        # The checkpoint ships a diffusers `model_index.json`, so `sglang serve`
        # auto-detects the generation pipeline. This test covers the Reasoner
        # (LLM) tower, so pin the backend to the LLM path.
        "--model-type",
        "llm",
        "--trust-remote-code",
        "--enable-multimodal",
        "--attention-backend",
        "ascend",
        "--mm-attention-backend",
        "ascend_attn",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        "--mem-fraction-static",
        0.80,
        "--context-length",
        32768,
        "--tp-size",
        1,
        "--log-level",
        "info",
    ]

    def test_vlm_mmmu_benchmark(self):
        self._run_vlm_mmmu_test()

    def test_text_reasoning_smoke(self):
        """Text-only path: must answer without touching the vision encoder."""
        client = openai.Client(api_key=self.api_key, base_url=f"{self.base_url}/v1")
        response = client.chat.completions.create(
            model="default",
            messages=[
                {
                    "role": "user",
                    "content": "What is 17 * 23? Reply with the number only.",
                }
            ],
            temperature=0,
            max_tokens=64,
        )
        out = (response.choices[0].message.content or "").strip().rstrip(".")
        self.assertEqual(
            out,
            "391",
            f"text-only reasoning returned an unexpected answer: {out!r}",
        )


if __name__ == "__main__":
    unittest.main()
