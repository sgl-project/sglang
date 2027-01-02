"""Drive native Rust metadata through the scheduler and a real model via /generate."""

import base64
import io
import tempfile
import unittest
import wave

import av
import numpy as np
import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.server_fixtures.default_fixture import DefaultServerBase
from sglang.test.server_fixtures.rust_mm_transport_fixture import solid_image_data_url
from sglang.test.test_utils import is_rust_server_built

register_cuda_ci(est_time=240, stage="extra-a", runner_config="1-gpu-small")


def blue_video():
    # VP8 uses libvpx, so the metadata test also runs on workers without NVDEC.
    # Four frames at the native sampling rate give two temporal patches.
    buf = io.BytesIO()
    with av.open(buf, "w", format="webm") as container:
        stream = container.add_stream("libvpx", rate=2)
        stream.width, stream.height = 448, 224
        stream.pix_fmt = "yuv420p"
        rgb = np.full((224, 448, 3), (0, 0, 255), dtype=np.uint8)
        for _ in range(4):
            container.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, "rgb24")))
        container.mux(stream.encode())
    return "data:video/webm;base64," + base64.b64encode(buf.getvalue()).decode()


def silence(samples):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(2 * samples))
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()


@unittest.skipUnless(is_rust_server_built(), "embedded Rust server extension not built")
class NativeMmMetadataBase(DefaultServerBase):
    server_env = {"SGLANG_RUST_SERVER": "1"}
    other_args = [
        "--enable-multimodal",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        "--max-total-tokens",
        "4096",
    ]

    def transport(self):
        response = requests.get(self.base_url + "/server_info", timeout=30)
        response.raise_for_status()
        return response.json()["internal_states"][0]["rust_mm_transport"]

    def generate(self, text, **media):
        before = self.transport()
        response = requests.post(
            self.base_url + "/generate",
            json={
                "text": text,
                **media,
                "sampling_params": {"temperature": 0, "max_new_tokens": 8},
            },
            timeout=90,
        )
        self.assertEqual(response.status_code, 200, response.text)
        # A 200 response alone does not prove the scheduler wrapped mm.meta.
        after = self.transport()
        self.assertEqual(
            after["inline_features"] - before["inline_features"],
            sum(len(items) for items in media.values()),
        )
        self.assertEqual(after["copies"], before["copies"])
        result = response.json()
        self.assertGreater(result["meta_info"]["completion_tokens"], 0, result)
        return result


class TestRustVideoMetadata(NativeMmMetadataBase):
    model = "Qwen/Qwen3-VL-2B-Instruct"

    def test_video_before_image(self):
        # prompt order differs from the worker's image-then-video buffer order
        result = self.generate(
            "<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|>"
            "<|vision_start|><|image_pad|><|vision_end|>"
            "What color is the video? One word.<|im_end|>\n<|im_start|>assistant\n",
            video_data=[blue_video()],
            image_data=[solid_image_data_url()],
        )
        # each merged vision token covers 32 x 32 pixels
        self.assertEqual(result["meta_info"]["video_tokens"], 2 * 7 * 14)
        # Qwen3-VL resizes the 64-pixel square to its 256-pixel minimum
        self.assertEqual(result["meta_info"]["image_tokens"], 8 * 8)
        self.assertRegex(result["text"].lower(), r"\bblue\b")


class TestRustAudioMetadata(NativeMmMetadataBase):
    model = "Qwen/Qwen3-ASR-0.6B"
    server_env = {
        **NativeMmMetadataBase.server_env,
        "SGLANG_ENABLE_EXPERIMENTAL_RUST_AUDIO": "1",
    }

    @classmethod
    def setUpClass(cls):
        from transformers import AutoFeatureExtractor, AutoTokenizer

        # The ASR repo ships vocab.json and merges.txt. The Rust server needs
        # tokenizer.json. Export the same tokenizer without changing the HF cache.
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        AutoTokenizer.from_pretrained(cls.model).save_pretrained(directory.name)
        AutoFeatureExtractor.from_pretrained(cls.model).save_pretrained(directory.name)
        cls.other_args = [
            *NativeMmMetadataBase.other_args,
            "--tokenizer-path",
            directory.name,
        ]
        super().setUpClass()

    def test_audio_mask_and_offsets(self):
        prompt = (
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n"
            "<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
        )
        # one extra sample starts a new 100-frame chunk, even though the
        # padded mel shape stays the same and both clips are silent
        for samples, tokens in ((16000, 13), (16001, 14)):
            with self.subTest(samples=samples):
                result = self.generate(prompt, audio_data=[silence(samples)])
                self.assertEqual(result["meta_info"]["audio_tokens"], tokens)


if __name__ == "__main__":
    unittest.main(verbosity=3)
