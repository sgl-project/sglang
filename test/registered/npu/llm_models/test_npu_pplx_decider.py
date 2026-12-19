"""NPU e2e tests for the PPLX-Decider decision checkpoints on /v1/systemone.

Each case launches the checkpoint on two Ascend dies and checks that the decisions
SGLang returns match the checkpoint's own DecisionModel (Transformers, BF16) run
on the same questions on Ascend A3. v1.1 runs its full-attention layers
noncausally, so its case is repeated with ASCEND_USE_FIA=1 and with
ASCEND_USE_FA=1: both kernels are causal and must not serve those layers. v1 keeps
causal full attention, so it is repeated with ASCEND_USE_FIA=1 to check that the
kernel still serves causal layers. Every case also serves two different-length
prompts together and checks that neither answer moves, which is what keeps the
noncausal attention inside its own request.
"""

import os
import unittest
from abc import ABC
from concurrent.futures import ThreadPoolExecutor

import requests

from sglang.test.ascend.test_ascend_utils import (
    PPLX_DECIDER_V1_1_27B_WEIGHTS_PATH,
    PPLX_DECIDER_V1_27B_WEIGHTS_PATH,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(est_time=2500, suite="full-test-2-npu-a3", nightly=True)

STATE = "My Stripe integration keeps failing. I am losing sales. Please help ASAP."
QUESTIONS = {
    "urgency": {"type": "noul", "instructions": "Does this message express urgency?"},
    "routing": {
        "type": "choice",
        "instructions": "Which team should handle this request?",
        "criteria": {
            "billing": "Charges and refunds",
            "technical_support": "Integration errors",
            "sales": "Questions about buying a product",
        },
    },
    "frustration": {
        "type": "score",
        "instructions": "How frustrated is the customer?",
        "criteria": ["Calm", "Frustrated but civil", "Very angry"],
    },
}

# Probabilities of the checkpoint's own DecisionModel on Ascend A3, BF16.
REFERENCE = {
    "v1": {
        "urgency": {"true": 0.993192},
        "routing": {
            "billing": 0.004839,
            "technical_support": 0.991516,
            "sales": 0.003646,
        },
        "frustration": {"0": 0.027995, "1": 0.790622, "2": 0.181383},
    },
    "v1.1": {
        "urgency": {"true": 0.999593},
        "routing": {
            "billing": 0.001095,
            "technical_support": 0.998823,
            "sales": 0.000081,
        },
        "frustration": {"0": 0.010253, "1": 0.944389, "2": 0.045358},
    },
}
# The largest gap SGLang showed against the reference on these questions was 0.009.
TOLERANCE = 0.03
# A prompt served next to another one may only move within kernel noise.
BATCH_TOLERANCE = 0.01
# A second, longer prompt, so the two requests in a batch differ in length.
OTHER_STATE = (
    "Hi, I was charged twice for my subscription last month and the refund still "
    "has not arrived. I emailed support twice without a reply. Could someone look "
    "at invoice 44821 and tell me when the money will be back on my card? I would "
    "rather not cancel the account, but if this is not resolved this week I will "
    "have to. Thanks."
)


def _served_probabilities(answer):
    """The probability mass a decision answer exposes, keyed by option."""
    if "probabilities" in answer:
        return answer["probabilities"]
    return {"true": answer["noul"]}


class PPLXDeciderMixin(ABC):
    model = ""
    reference = {}
    # Pin both kernel switches, so an inherited setting cannot turn the native
    # baseline into a duplicate of a kernel case.
    env = {**os.environ, "ASCEND_USE_FIA": "0", "ASCEND_USE_FA": "0"}

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=["--tp-size", "2", "--attention-backend", "ascend"],
            env=cls.env,
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process") and cls.process:
            terminate_and_kill_process_tree(cls.process)

    def _ask(self, state):
        response = requests.post(
            self.base_url + "/v1/systemone",
            json={"state": state, "model": self.model, "questions": QUESTIONS},
            timeout=300,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["answers"]

    def test_decisions_match_reference(self):
        answers = self._ask(STATE)

        self.assertGreater(answers["urgency"]["noul"], 0.9)
        self.assertEqual(answers["routing"]["choice"], "technical_support")

        for question_id, expected in self.reference.items():
            served = _served_probabilities(answers[question_id])
            for option, probability in expected.items():
                self.assertAlmostEqual(
                    served[option],
                    probability,
                    delta=TOLERANCE,
                    msg=f"{question_id}.{option} differs from the reference",
                )

    def test_batched_prompts_match_standalone(self):
        """Two different-length prompts served together must not change each other."""
        states = [STATE, OTHER_STATE]
        with ThreadPoolExecutor(max_workers=len(states)) as pool:
            batched = list(pool.map(self._ask, states))

        for state, answers in zip(states, batched):
            standalone = self._ask(state)
            for question_id in QUESTIONS:
                served = _served_probabilities(answers[question_id])
                alone = _served_probabilities(standalone[question_id])
                for option, probability in served.items():
                    self.assertAlmostEqual(
                        probability,
                        alone[option],
                        delta=BATCH_TOLERANCE,
                        msg=f"{question_id}.{option} moved when served with another prompt",
                    )


class TestPPLXDeciderV1(PPLXDeciderMixin, CustomTestCase):
    """PPLX-Decider-v1-27B, causal full attention."""

    model = PPLX_DECIDER_V1_27B_WEIGHTS_PATH
    reference = REFERENCE["v1"]


class TestPPLXDeciderV1FIA(PPLXDeciderMixin, CustomTestCase):
    """PPLX-Decider-v1-27B with ASCEND_USE_FIA=1.

    v1's full attention is causal, so the FIA kernels must keep serving it.
    The ASCEND_USE_FA counterpart is left out: the FA kernel is not installed on
    the Ascend A3 host these cases were validated on.
    """

    model = PPLX_DECIDER_V1_27B_WEIGHTS_PATH
    reference = REFERENCE["v1"]
    env = {**os.environ, "ASCEND_USE_FIA": "1", "ASCEND_USE_FA": "0"}


class TestPPLXDeciderV11(PPLXDeciderMixin, CustomTestCase):
    """PPLX-Decider-v1.1-27B, noncausal full attention on the native path."""

    model = PPLX_DECIDER_V1_1_27B_WEIGHTS_PATH
    reference = REFERENCE["v1.1"]


class TestPPLXDeciderV11FIA(PPLXDeciderMixin, CustomTestCase):
    """PPLX-Decider-v1.1-27B with ASCEND_USE_FIA=1.

    Before the Ascend backend kept noncausal layers off the causal FIA kernels,
    this case answered with causal attention and missed the reference by 0.2.
    """

    model = PPLX_DECIDER_V1_1_27B_WEIGHTS_PATH
    reference = REFERENCE["v1.1"]
    env = {**os.environ, "ASCEND_USE_FIA": "1", "ASCEND_USE_FA": "0"}


class TestPPLXDeciderV11FA(PPLXDeciderMixin, CustomTestCase):
    """PPLX-Decider-v1.1-27B with ASCEND_USE_FA=1.

    The FA kernel is causal as well, so the noncausal layers must stay off it.
    A decision request is one prefill, so the FA branch is never entered on a
    host without the FA kernel; losing the guard fails this case there.
    """

    model = PPLX_DECIDER_V1_1_27B_WEIGHTS_PATH
    reference = REFERENCE["v1.1"]
    env = {**os.environ, "ASCEND_USE_FIA": "0", "ASCEND_USE_FA": "1"}


if __name__ == "__main__":
    unittest.main()
