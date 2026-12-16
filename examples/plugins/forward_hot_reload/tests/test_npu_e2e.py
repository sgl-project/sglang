"""Opt-in Ascend test. Use an offline model with at least 44 vocabulary entries."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

MODEL = os.getenv("SGLANG_FORWARD_HOT_RELOAD_NPU_MODEL")

# Use different markers for prefill and captured decode. An eager fallback
# during decode would repeat the prefill marker and fail the token check.
CANDIDATE = """
import torch

def make_forward(original):
    def forward(*args, **kwargs):
        out = original(*args, **kwargs)
        token = {decode} if torch.npu.is_current_stream_capturing() else {prefill}
        out.next_token_logits[:, token].fill_(10000)
        return out
    return forward
"""


@unittest.skipUnless(MODEL, "set SGLANG_FORWARD_HOT_RELOAD_NPU_MODEL on Ascend")
class TestAscendReload(unittest.TestCase):
    @patch.dict(os.environ, SGLANG_FORWARD_HOT_RELOAD="1")
    def test_switch_and_restore(self):
        from sglang_forward_hot_reload import hot_reload_forward, restore_forward

        import sglang as sgl
        from sglang.srt.server_args import prepare_server_args

        args = prepare_server_args(
            ["--model-path", MODEL]
            + (
                "--device npu --tp-size 1 --attention-backend ascend "
                "--cuda-graph-backend-prefill disabled --cuda-graph-backend-decode full "
                "--cuda-graph-bs-decode 1 2 --skip-tokenizer-init --skip-server-warmup "
                "--max-running-requests 2 --max-total-tokens 4096 --context-length 1024"
            ).split()
        )
        engine = sgl.Engine(server_args=args)
        self.addCleanup(engine.shutdown)

        def generate():
            return engine.generate(
                input_ids=[1, 10, 30, 11],
                sampling_params={
                    "temperature": 0,
                    "max_new_tokens": 8,
                    "ignore_eos": True,
                },
            )["output_ids"]

        baseline = generate()
        with tempfile.TemporaryDirectory() as tmp:
            candidate = Path(tmp) / "candidate.py"
            for prefill, decode in [(42, 43), (43, 42)]:
                candidate.write_text(CANDIDATE.format(prefill=prefill, decode=decode))
                status = hot_reload_forward(engine, str(candidate))
                self.assertGreater(status["calls"][0]["capture"], 0)
                self.assertEqual(generate(), [prefill] + [decode] * 7)
            restore_forward(engine)
            self.assertEqual(generate(), baseline)
