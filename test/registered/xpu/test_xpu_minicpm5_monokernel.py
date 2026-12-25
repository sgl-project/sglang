# SPDX-License-Identifier: Apache-2.0
"""MiniCPM5 TP2 decode and DSpark verify with synthetic weights on Xe2."""

import tempfile
import unittest
from pathlib import Path

import requests
import torch
from transformers import Qwen3Config

from sglang.srt.configs.minicpm5 import MiniCPM5Config
from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_xpu_ci(est_time=360, suite="nightly-kernel-main-test-2-gpu-xpu", nightly=True)


def _two_mono_gpus():
    if not torch.xpu.is_available() or torch.xpu.device_count() < 2:
        return False
    try:
        from sgl_kernel import minicpm5_decode
    except ImportError:
        return False
    return minicpm5_decode.is_available() and all(
        minicpm5_decode.work_groups(torch.device("xpu", rank)) == 32
        for rank in range(2)
    )


@unittest.skipUnless(_two_mono_gpus(), "needs two full-grid Xe2 GPUs and MiniCPM5 ops")
class TestXPUMiniCPM5Monokernel(CustomTestCase):
    def _serve(self, model_path, mono, extra):
        args = [
            "--device",
            "xpu",
            "--tp-size",
            "2",
            "--dtype",
            "bfloat16",
            "--load-format",
            "dummy",
            "--quantization",
            "fp8",
            "--attention-backend",
            "intel_xpu",
            "--page-size",
            "64",
            "--disable-shared-experts-fusion",
            "--disable-custom-all-reduce",
            "--skip-tokenizer-init",
            "--disable-radix-cache",
            "--cuda-graph-backend-decode",
            "full",
            "--cuda-graph-max-bs-decode",
            "2",
            "--max-running-requests",
            "2",
            "--max-total-tokens",
            "4096",
            "--random-seed",
            "7",
        ] + extra
        if mono:
            args.append("--enable-xpu-monokernel")
        with tempfile.TemporaryFile("w+") as log:
            process = popen_launch_server(
                str(model_path),
                DEFAULT_URL_FOR_TEST,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=args,
                return_stdout_stderr=(log, log),
            )
            try:
                outputs = []
                for ids in ([19, 23, 31, 37], [101, 17, 13, 123, 127]):
                    response = requests.post(
                        DEFAULT_URL_FOR_TEST + "/generate",
                        json={
                            "input_ids": ids,
                            "sampling_params": {
                                "max_new_tokens": 16,
                                "temperature": 0,
                                "ignore_eos": True,
                            },
                            "return_logprob": True,
                        },
                        timeout=180,
                    )
                    response.raise_for_status()
                    metadata = response.json()["meta_info"]
                    if extra:
                        self.assertGreater(metadata["spec_verify_ct"], 0)
                    tokens = metadata["output_token_logprobs"]
                    self.assertEqual(len(tokens), 16)
                    outputs.append(tokens)
            finally:
                kill_process_tree(process.pid)
            log.seek(0)
            return outputs, log.read()

    def _compare(self, *, speculative):
        with tempfile.TemporaryDirectory() as path:
            model = Path(path) / "target"
            MiniCPM5Config(
                architectures=["MiniCPM5ForCausalLM"],
                num_hidden_layers=2,
                max_position_embeddings=1024,
                vocab_size=4096,
                eos_token_id=1,
            ).save_pretrained(model)
            extra = []
            if speculative:
                draft = Path(path) / "draft"
                Qwen3Config(
                    architectures=["Qwen3DSparkModel"],
                    vocab_size=4096,
                    draft_vocab_size=4096,
                    hidden_size=2048,
                    intermediate_size=8192,
                    num_hidden_layers=1,
                    num_attention_heads=32,
                    num_key_value_heads=2,
                    head_dim=128,
                    max_position_embeddings=1024,
                    rms_norm_eps=1e-6,
                    attention_mode="gqa",
                    block_size=7,
                    markov_head_type="vanilla",
                    markov_rank=256,
                    projector_type="dspark",
                    mask_token_id=5,
                    num_target_layers=2,
                    target_layer_ids=[0],
                    enable_confidence_head=False,
                ).save_pretrained(draft)
                extra = [
                    "--speculative-algorithm",
                    "DSPARK",
                    "--speculative-draft-model-path",
                    str(draft),
                    "--speculative-draft-load-format",
                    "dummy",
                    "--speculative-dspark-block-size",
                    "7",
                    "--speculative-num-draft-tokens",
                    "8",
                ]
            stock, _ = self._serve(model, False, extra)
            mono, log = self._serve(model, True, extra)

        mode = "target_verify" if speculative else "decode"
        self.assertIn(f"monokernel MiniCPM5 Xe2 decode on xe2 runs {mode} steps", log)
        if speculative:
            self.assertIn("monokernel MiniCPM5 Xe2 DSpark draft on xe2: widths", log)
            self.assertIn(
                "batch size [1] x 8 tokens (1 of 2 captured decode graphs)", log
            )
        agree = 0
        for baseline, candidate in zip(stock, mono, strict=True):
            for (base_lp, base_id, _), (mono_lp, mono_id, _) in zip(
                baseline, candidate, strict=True
            ):
                if base_id != mono_id:
                    break
                agree += 1
                self.assertLess(abs(base_lp - mono_lp), 0.02)
        self.assertGreaterEqual(agree, 0.75 * sum(len(tokens) for tokens in stock))

    def test_decode(self):
        self._compare(speculative=False)

    def test_dspark_k7(self):
        self._compare(speculative=True)


if __name__ == "__main__":
    unittest.main()
