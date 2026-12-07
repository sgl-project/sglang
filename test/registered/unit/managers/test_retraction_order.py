import unittest
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _req(output_len: int, input_len: int = 8, priority=None):
    return SimpleNamespace(
        output_ids=[0] * output_len,
        origin_input_ids=[0] * input_len,
        priority=priority,
    )


def _args(policy: str = "length", low_first: bool = False):
    """The retraction order reads the schedule bag, so the policy has to be
    published rather than handed in."""
    return ServerArgs(
        model_path="dummy",
        retraction_policy=policy,
        schedule_low_priority_values_first=low_first,
    )


def _order(reqs, args):
    publish(args, role="test")
    try:
        return ScheduleBatch._get_decode_retraction_order(reqs)
    finally:
        reset_context()


class TestRetractionOrder(CustomTestCase):
    """The retraction loop pops from the END of the returned list, so the
    last index is the first request retracted."""

    def test_priority_policy_low_values_first(self):
        # Low value = more important; None sorts as least important.
        reqs = [_req(4, priority=2), _req(4, priority=0), _req(4, priority=None)]
        self.assertEqual(_order(reqs, _args("priority", low_first=True)), [1, 0, 2])

    def test_priority_policy_high_values_first(self):
        reqs = [_req(4, priority=2), _req(4, priority=0), _req(4, priority=None)]
        self.assertEqual(_order(reqs, _args("priority", low_first=False)), [0, 1, 2])

    def test_priority_ties_fall_back_to_length(self):
        reqs = [_req(1, priority=1), _req(5, priority=1)]
        self.assertEqual(_order(reqs, _args("priority", low_first=True)), [1, 0])


class TestRetractedRequestPositions(CustomTestCase):
    def test_preparing_again_extends_positions_once(self):
        """A retracted multimodal request waiting for memory is prepared on every
        pass; its positions must keep covering exactly its prompt and output."""
        req = Req(
            "retracted",
            "",
            array("q", range(1, 5)),
            SamplingParams(max_new_tokens=8, temperature=0),
            vocab_size=128,
        )
        req.output_ids = array("q", [5, 6, 7])
        req.is_retracted = True
        req.multimodal_inputs = SimpleNamespace(
            mrope_positions=torch.arange(4).expand(3, -1)
        )

        for _ in range(3):
            req.init_next_round_input()

        positions = req.multimodal_inputs.mrope_positions
        self.assertEqual(positions.tolist(), [list(range(7))] * 3)


if __name__ == "__main__":
    unittest.main()
