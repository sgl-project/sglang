"""CPU checks of the K3.1 verify binding's lm_head hand-off (attach_verify_head): which
lm_heads get the megakernel's verify head, and the cause logged for each that does not."""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.kernel_plugins.nvidia import kimi_k31_verify_binding as k31
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")

_HEAD_MODULE = "sgl_nvidia_mega.kimi_k31.verify_head"


def _lm(*, fp32=False, fp32_output=False, lora=False, quant_method=None):
    lm_head = SimpleNamespace(weight=torch.zeros(16, 8, dtype=torch.bfloat16))
    if lora:
        lm_head.set_lora = lambda *a: None
    lm_head.quant_method = quant_method
    processor = SimpleNamespace(
        use_fp32_lm_head=fp32, use_fp32_lm_head_output=fp32_output, verify_lm_head=None
    )
    return SimpleNamespace(logits_processor=processor, lm_head=lm_head)


def _plugin(calls):
    module = ModuleType(_HEAD_MODULE)

    def verify_head(weight, rows):
        calls.append((weight, list(rows)))
        return "head", "active"

    module.verify_head = verify_head
    return module


class TestAttachVerifyHead(CustomTestCase):
    def attach(self, lm, module):
        with (
            patch.dict(sys.modules, {_HEAD_MODULE: module}),
            self.assertLogs(k31.logger, "INFO") as logs,
        ):
            k31.attach_verify_head(lm, [8, 16])
        return logs.output[-1]

    def test_a_plain_bf16_lm_head_gets_the_head(self):
        calls = []
        lm = _lm()
        log = self.attach(lm, _plugin(calls))
        self.assertEqual(lm.logits_processor.verify_lm_head, "head")
        self.assertEqual(calls, [(lm.lm_head.weight, [8, 16])])
        self.assertIn("megakernel split-K GEMM", log)

    def test_a_plugin_without_the_head_keeps_sglang_lm_head(self):
        lm = _lm()
        log = self.attach(
            lm, None
        )  # None in sys.modules: the import raises ImportError
        self.assertIsNone(lm.logits_processor.verify_lm_head)
        self.assertIn("no verify head", log)

    def test_unserved_lm_heads_keep_sglang_lm_head_with_the_cause(self):
        unquantized = type(
            "UnquantizedEmbeddingMethod", (), {"apply": lambda *a: None}
        )()
        quantized = type("Fp8LinearMethod", (), {"apply": lambda *a: None})()
        for kwargs, cause in (
            (dict(lora=True), "LoRA"),
            (dict(quant_method=quantized), "quantized"),
            (dict(fp32=True), "FP32"),
            (dict(fp32_output=True), "FP32"),
        ):
            with self.subTest(cause=cause, **{k: str(v) for k, v in kwargs.items()}):
                calls = []
                lm = _lm(**kwargs)
                log = self.attach(lm, _plugin(calls))
                self.assertIsNone(lm.logits_processor.verify_lm_head)
                self.assertEqual(calls, [])
                self.assertIn(cause, log)
        calls = []
        lm = _lm(quant_method=unquantized)
        self.attach(lm, _plugin(calls))
        self.assertEqual(lm.logits_processor.verify_lm_head, "head")


if __name__ == "__main__":
    unittest.main()
