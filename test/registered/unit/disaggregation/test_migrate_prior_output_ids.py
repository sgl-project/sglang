"""The detokenizer's count of the output ids a request came with when another decode engine handed it over
(disaggregation/migrate.py), without a GPU."""

import unittest
from array import array

from sglang.srt.managers.incremental_detokenize import (
    DetokenizeState,
    build_detokenize_header,
)
from sglang.srt.managers.req import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class PriorOutputIds(unittest.TestCase):
    def header(self, **attrs):
        req = Req(
            "r",
            "",
            array("q", [1, 2, 3]),
            SamplingParams(max_new_tokens=8),
            vocab_size=100,
        )
        req.__dict__.update(attrs)
        return build_detokenize_header(req)

    def test_the_detokenizer_counts_from_the_ids_a_handed_over_request_came_with(self):
        for attrs, prior in (
            ({}, 0),
            ({"pd_migrate_resumed_len": 0}, 0),
            ({"pd_migrate_resumed_len": 4}, 4),
        ):
            header = self.header(**attrs)
            state = DetokenizeState.from_header(header=header, vocab_size=100)
            self.assertEqual(
                (header.num_prior_output_ids, state.num_received_ids),
                (prior, prior),
                attrs,
            )


if __name__ == "__main__":
    unittest.main()


if __name__ == "__main__":
    unittest.main()
