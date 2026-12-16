"""Compare A3 System One decisions with the published PPLX-Decider examples."""

import os
import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ascend.test_ascend_utils import MODEL_WEIGHTS_DIR
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_npu_ci(est_time=400, suite="full-test-2-npu-a3", nightly=True)

STATE = "My Stripe integration keeps failing. I'm losing sales. Please help ASAP."
ROUTING = {
    "type": "choice",
    "instructions": "Which team should handle this request?",
    "criteria": {
        "billing": "Charges and refunds",
        "technical_support": "Integration errors",
        "sales": "Questions about buying a product",
    },
}
URGENCY = {"type": "noul", "instructions": "Does this message express urgency?"}
# Score example from docs/docs/supported-models/decision_models.mdx.
FRUSTRATION = {
    "type": "score",
    "instructions": "How frustrated is the customer?",
    "criteria": ["Calm", "Frustrated but civil", "Very angry"],
}
COLOR = {
    "type": "choice",
    "instructions": "What is the dominant color?",
    "criteria": {
        "red": "Red",
        "green": "Green",
        "blue": "Blue",
        "other": "Another color",
    },
}
# 512x512 all-red PNG, the pixel input documented in the v1.1 cookbook.
RED_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAgAAAAIAAQMAAADOtka5AAAAA1BMVEX/AAAZ4gk3"
    "AAAANklEQVR42u3BAQEAAACCIP+vbkhAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAB8G4IAAAFjdVCkAAAAAElFTkSuQmCC"
)
# docs/cookbook/autoregressive/Perplexity/PPLX-Decider-{v1,v1.1}-27B.mdx, §4.
GPU_TEXT = {
    "v1": {
        "routing": {
            "billing": 0.004840538662952211,
            "technical_support": 0.9919029312724412,
            "sales": 0.0032565300646064375,
        },
        "confidence": 0.987854396908662,
        "urgency": 0.9929980993021188,
    },
    "v1.1": {
        "routing": {
            "billing": 0.0014030901008239556,
            "technical_support": 0.9985105687834377,
            "sales": 8.634111573847184e-05,
        },
        "confidence": 0.9977658531751561,
        "urgency": 0.9995671977710632,
    },
}
GPU_RED_V11 = {
    "red": 0.9991838134687421,
    "green": 6.743375714875418e-05,
    "blue": 8.12085765657198e-05,
    "other": 0.0006675441975434462,
}

# Absolute tolerances for these high-confidence BF16 examples only.
PROB_ATOL = 0.002


class TestPplxDecider(CustomTestCase):
    def test_decider(self):
        for version, reference in GPU_TEXT.items():
            with self.subTest(version=version):
                name = f"pplx-decider-{version}-27b"
                model_dir = os.environ.get(
                    "PPLX_DECIDER_MODEL_DIR",
                    os.path.join(MODEL_WEIGHTS_DIR, "perplexity-ai"),
                )
                process = popen_launch_server(
                    os.path.join(model_dir, name),
                    DEFAULT_URL_FOR_TEST,
                    timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                    device="npu",
                    other_args=[
                        "--device",
                        "npu",
                        "--attention-backend",
                        "ascend",
                        "--tp-size",
                        "2",
                        "--served-model-name",
                        name,
                        "--dtype",
                        "bfloat16",
                        "--context-length",
                        "4096",
                        "--max-running-requests",
                        "4",
                        "--disable-radix-cache",
                        "--disable-decode-cuda-graph",
                        "--disable-prefill-cuda-graph",
                    ],
                    env={"ASCEND_USE_FA": "0", "ASCEND_USE_FIA": "1"},
                )
                try:
                    self._check_decisions(name, version, reference)
                finally:
                    kill_process_tree(process.pid)

    def _ask(self, model, questions, state=STATE, **extra):
        response = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/v1/systemone",
            json={"model": model, "state": state, "questions": questions, **extra},
            timeout=90,
        )
        response.raise_for_status()
        result = response.json()
        self.assertEqual(result["usage"]["output_tokens"], 0)
        answers = result["answers"]
        self.assertEqual(answers.keys(), questions.keys())
        for key, answer in answers.items():
            self.assertEqual(answer["type"], questions[key]["type"])
            self.assertNotIn("x_label_mass", answer)
            if answer["type"] == "noul":
                self.assertTrue(0 <= answer["noul"] <= 1)
                continue
            probs = answer["probabilities"]
            self.assertTrue(all(0 <= p <= 1 for p in probs.values()))
            self.assertAlmostEqual(sum(probs.values()), 1, delta=1e-6)
            if answer["type"] == "choice":
                self.assertEqual(answer["choice"], max(probs, key=probs.get))
        return answers

    def _compare(self, actual, expected):
        self.assertEqual(actual.keys(), expected.keys())
        for key, value in expected.items():
            self.assertAlmostEqual(actual[key], value, delta=PROB_ATOL, msg=key)

    def _check_decisions(self, model, version, reference):
        questions = {"routing": ROUTING, "urgency": URGENCY}
        cookbook = self._ask(model, questions)
        routing = cookbook["routing"]
        self.assertEqual(routing["choice"], "technical_support")
        self._compare(routing["probabilities"], reference["routing"])
        self.assertAlmostEqual(
            routing["confidence"], reference["confidence"], delta=0.003
        )
        self.assertAlmostEqual(
            cookbook["urgency"]["noul"], reference["urgency"], delta=PROB_ATOL
        )

        # Same questions, first as individual prompts, then together in one request.
        mixed = {**questions, "frustration": FRUSTRATION}
        single = {k: self._ask(model, {k: q})[k] for k, q in mixed.items()}
        batch = self._ask(model, mixed)
        for answers in (single, batch):
            self.assertEqual(answers["routing"]["choice"], routing["choice"])
            self._compare(answers["routing"]["probabilities"], reference["routing"])
            self.assertAlmostEqual(
                answers["urgency"]["noul"], reference["urgency"], delta=PROB_ATOL
            )
            score = answers["frustration"]
            probs = score["probabilities"]
            self.assertEqual(set(probs), {"0", "1", "2"})
            self.assertAlmostEqual(
                score["score"], sum(int(i) * p for i, p in probs.items()), delta=1e-6
            )
        for key in ("routing", "frustration"):
            self._compare(batch[key]["probabilities"], single[key]["probabilities"])
        for key, field in (("urgency", "noul"), ("frustration", "score")):
            self.assertAlmostEqual(
                batch[key][field], single[key][field], delta=PROB_ATOL
            )

        color = self._ask(
            model,
            {"color": COLOR},
            state="Look at the supplied image.",
            images=[RED_PNG],
        )["color"]
        self.assertEqual(color["choice"], "red")
        # Only the v1.1 cookbook specifies the exact pixels.
        if version == "v1.1":
            self._compare(color["probabilities"], GPU_RED_V11)


if __name__ == "__main__":
    unittest.main()
