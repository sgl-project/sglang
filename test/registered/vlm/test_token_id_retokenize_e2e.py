"""E2E test for SGLANG_MM_AVOID_RETOKENIZE on the pre-tokenized VLM path.

A client may send a multimodal request as input_ids (list[int]) instead of text.
On that path the server decodes the ids back to text and the HF processor
re-tokenizes them. If the original ids were non-canonical (decode -> re-encode is
not identity), that re-tokenization drifts: the reported prompt_tokens changes.

With SGLANG_MM_AVOID_RETOKENIZE ON (default), the server keeps the user's
original tokens verbatim and only expands the image placeholder, so prompt_tokens
stays faithful to what the client sent.

The test uses JPEG so CUDA decoding returns a CHW tensor, covering the same
exact-token path as PIL-backed images.

For each model we launch a real server twice with the same predefined,
non-canonical prompt ("Describe" split into "D"+"escribe") plus one image:

  * flag OFF -> the prompt re-tokenizes (drift): prompt_tokens shrinks by the
    drift delta.
  * flag ON  -> no drift: prompt_tokens equals the original length (with the
    image placeholder expanded).
  * --enable-token-space-processor with the flag OFF -> no drift either: the
    token-space processor never decodes the IDs.
"""

import base64
import io
import unittest

import requests
from PIL import Image
from transformers import AutoProcessor

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=141, stage="base-b", runner_config="1-gpu-small")
register_cpu_ci(est_time=185, suite="extra-test-cpu-intel")
register_amd_ci(est_time=230, stage="base-b", runner_config="1-gpu-small-amd")


def _data_uri():
    img = Image.new("RGB", (64, 64), (128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _build_drift_prompt(model, image_token):
    """Return (input_ids, drift_delta).

    input_ids is a predefined non-canonical prompt: "Describe" is split into
    "D"+"escribe" (decodes to the same text but re-encodes to the single merged
    token), followed by one image placeholder. drift_delta is how many extra
    tokens the non-canonical form carries vs. the canonical re-tokenization.
    """
    tok = AutoProcessor.from_pretrained(model, trust_remote_code=True).tokenizer

    def enc(text):
        return tok.encode(text, add_special_tokens=False)

    input_ids = enc("D") + enc("escribe") + enc(" the picture: ") + enc(image_token)
    canonical = enc(tok.decode(input_ids))
    drift_delta = len(input_ids) - len(canonical)
    return input_ids, drift_delta


def _prompt_tokens(base_url, input_ids, image):
    resp = requests.post(
        base_url + "/generate",
        json={
            "input_ids": input_ids,
            "image_data": [image],
            "sampling_params": {"temperature": 0.0, "max_new_tokens": 1},
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["meta_info"]["prompt_tokens"]


class TestQwenVLTokenIdRetokenize(CustomTestCase):
    model = "Qwen/Qwen2.5-VL-3B-Instruct"
    image_token = "<|vision_start|><|image_pad|><|vision_end|>"
    other_args = [
        "--trust-remote-code",
        "--mem-fraction-static",
        "0.7",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
    ]

    def test_flag_off_drifts_flag_on_does_not(self):
        input_ids, drift_delta = _build_drift_prompt(self.model, self.image_token)
        self.assertGreater(drift_delta, 0, "prompt is canonical; no drift to exercise")
        image = _data_uri()

        prompt_tokens = {}
        for flag in ("0", "1"):
            process = popen_launch_server(
                self.model,
                DEFAULT_URL_FOR_TEST,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=self.other_args,
                env={"SGLANG_MM_AVOID_RETOKENIZE": flag},
            )
            try:
                prompt_tokens[flag] = _prompt_tokens(
                    DEFAULT_URL_FOR_TEST, input_ids, image
                )
            finally:
                kill_process_tree(process.pid)

        # ON keeps the user's original tokens; OFF loses the drift_delta tokens.
        pt_off, pt_on = prompt_tokens["0"], prompt_tokens["1"]
        self.assertEqual(pt_on - pt_off, drift_delta, f"on={pt_on}, off={pt_off}")

    def test_token_space_processor_keeps_input_ids_with_flag_off(self):
        """Token-space must keep the client's IDs even with the legacy flag off."""
        input_ids, drift_delta = _build_drift_prompt(self.model, self.image_token)
        self.assertGreater(drift_delta, 0, "prompt is canonical; no drift to exercise")
        processor = AutoProcessor.from_pretrained(self.model, trust_remote_code=True)
        image_tokens = processor._get_num_multimodal_tokens(
            image_sizes=[(64, 64)]
        ).num_image_tokens[0]
        process = popen_launch_server(
            self.model,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=self.other_args + ["--enable-token-space-processor"],
            env={"SGLANG_MM_AVOID_RETOKENIZE": "0"},
        )
        try:
            prompt_tokens = _prompt_tokens(DEFAULT_URL_FOR_TEST, input_ids, _data_uri())
        finally:
            kill_process_tree(process.pid)
        # Only the image placeholder is replaced by its image tokens.
        self.assertEqual(prompt_tokens, len(input_ids) - 1 + int(image_tokens))


if __name__ == "__main__":
    unittest.main()
