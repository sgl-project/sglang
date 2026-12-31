"""Weights streamed by Run:ai Model Streamer onto XPU must match the default loader.

Covers both streaming destinations: host memory (the default for local paths) and
the XPU device itself, which `distributed: true` selects even at TP=1. With one
rank the streamer has no peer to broadcast to, so it reads into host memory and
copies each tensor onto the requested XPU device.

Usage:
python3 -m unittest test_xpu_runai_model_streamer.TestXPURunaiModelStreamer
"""

import json
import unittest

import sglang as sgl
from sglang.srt.managers.io_struct import ShutdownReq
from sglang.srt.managers.tokenizer_manager import wait_for_schedulers_to_exit
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import DEFAULT_SMALL_MODEL_NAME_FOR_TEST, CustomTestCase

register_xpu_ci(est_time=240, suite="extra-test-1-gpu-xpu")

PROMPTS = [
    "The capital of France is",
    "The future of AI is",
]
SAMPLING_PARAMS = {"temperature": 0, "max_new_tokens": 16}


def _generate(
    load_format: str, model_loader_extra_config: dict | None = None
) -> list[str]:
    engine = sgl.Engine(
        model_path=DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
        load_format=load_format,
        model_loader_extra_config=json.dumps(model_loader_extra_config or {}),
        device="xpu",
        mem_fraction_static=0.5,
    )
    try:
        outputs = engine.generate(PROMPTS, SAMPLING_PARAMS)
    finally:
        # Work around Intel xe BCS engine reset/hang when Engine.shutdown()
        # SIGKILLs an active scheduler between back-to-back Engine instances.
        tm = getattr(engine, "tokenizer_manager", None)
        if tm is not None:
            if tm._subprocess_watchdog is not None:
                tm._subprocess_watchdog.stop()
            try:
                tm._dispatch_to_scheduler(ShutdownReq())
                wait_for_schedulers_to_exit()
            except Exception:
                pass
        engine.shutdown()
    return [output["text"] for output in outputs]


class TestXPURunaiModelStreamer(CustomTestCase):
    def test_greedy_output_matches_default_loader(self):
        expected = _generate("auto")
        self.assertTrue(all(expected), expected)
        for name, extra_config in (
            ("host", None),
            ("device", {"distributed": True}),
        ):
            with self.subTest(destination=name):
                actual = _generate("runai_streamer", extra_config)
                self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
