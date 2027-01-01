import unittest
from dataclasses import dataclass, field

from sglang.benchmark.steady_state import (
    calculate_steady_state_metrics,
    find_steady_state_window,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


class _StringTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


@dataclass
class _RequestOutput:
    generated_text: str
    success: bool
    start_time: float
    latency: float
    ttft: float
    itl: list[float] = field(default_factory=list)
    output_len: int = 0
    output_len_reported: bool = True


@dataclass
class _InputRequest:
    prompt_len: int


def _request(start_time, latency, ttft, itl, output_len):
    return _RequestOutput(
        generated_text=" ".join(["token"] * output_len),
        success=True,
        start_time=start_time,
        latency=latency,
        ttft=ttft,
        itl=itl,
        output_len=output_len,
    )


class TestSteadyStateMetrics(unittest.TestCase):
    def test_peak_output_throughput_ignores_unreported_cap(self):
        """Peak weights use reported usage when present, else retokenized length."""
        cases = (
            (False, "one two three", 0.1, [0.1, 0.1], 128, 3),
            (False, "", 0.0, [], 128, 0),
            (True, "one two three", 0.1, [0.1, 0.1], 8, 8),
        )
        for reported, text, ttft, itl, output_len, expected_peak in cases:
            with self.subTest(reported=reported, text=text):
                output = _RequestOutput(
                    generated_text=text,
                    success=True,
                    start_time=1.0,
                    latency=0.5,
                    ttft=ttft,
                    itl=itl,
                    output_len=output_len,
                    output_len_reported=reported,
                )
                metrics = calculate_steady_state_metrics(
                    outputs=[output],
                    tokenizer=_StringTokenizer(),
                    concurrency_ratio=1.0,
                )
                self.assertEqual(metrics.peak_output_throughput, expected_peak)
                self.assertEqual(metrics.total_output, output_len)
                self.assertEqual(metrics.total_output_retokenized, len(text.split()))

    def test_usage_only_tokens_are_counted_at_completion(self):
        """Count reported tokens at completion without moving an unreported cap."""
        outputs = [
            _RequestOutput("", True, start_time=0, latency=3, ttft=0, output_len=8),
            _RequestOutput("", True, start_time=1, latency=4, ttft=0, output_len=5),
            # The unreported cap starts outside [1, 3] and must stay there.
            _RequestOutput(
                "",
                True,
                start_time=0,
                latency=3,
                ttft=0,
                output_len=128,
                output_len_reported=False,
            ),
        ]

        metrics = calculate_steady_state_metrics(
            outputs=outputs, tokenizer=_StringTokenizer(), concurrency_ratio=1.0
        )

        self.assertEqual((metrics.window_start, metrics.window_end), (1, 3))
        self.assertEqual(metrics.total_output, 8)
        self.assertEqual(metrics.peak_output_throughput, 8)

    def test_trims_ramp_up_and_drain(self):
        outputs = [
            _request(0.0, 10.0, 1.0, [2.0, 2.0, 2.0, 2.0], 5),
            _request(2.0, 6.0, 1.0, [2.0, 2.0], 3),
            _request(2.0, 6.0, 1.0, [2.0, 2.0], 3),
        ]

        metrics = calculate_steady_state_metrics(
            outputs=outputs,
            tokenizer=_StringTokenizer(),
            concurrency_ratio=0.8,
            input_requests=[
                _InputRequest(prompt_len=100),
                _InputRequest(prompt_len=200),
                _InputRequest(prompt_len=300),
            ],
        )

        self.assertEqual(metrics.window_start, 2.0)
        self.assertEqual(metrics.window_end, 8.0)
        self.assertEqual(metrics.duration, 6.0)
        self.assertEqual(metrics.concurrency_threshold, 3)
        self.assertEqual(metrics.completed, 2)
        self.assertEqual(metrics.total_input, 500)
        self.assertEqual(metrics.input_throughput, 500 / 6)
        self.assertEqual(metrics.total_output, 9.0)
        self.assertEqual(metrics.output_throughput, 1.5)
        self.assertEqual(metrics.output_throughput_retokenized, 1.5)
        self.assertEqual(metrics.average_concurrency, 3.0)
        self.assertEqual(metrics.peak_concurrency, 3)
        self.assertEqual(metrics.peak_output_throughput, 3.0)

    def test_selects_longest_continuous_high_concurrency_span(self):
        outputs = [
            _request(0.0, 2.0, 0.5, [0.5], 2),
            _request(0.0, 2.0, 0.5, [0.5], 2),
            _request(3.0, 4.0, 0.5, [0.5], 2),
            _request(3.0, 4.0, 0.5, [0.5], 2),
        ]

        window = find_steady_state_window(outputs, concurrency_ratio=1.0)

        self.assertEqual((window.start, window.end), (3.0, 7.0))
        self.assertEqual(window.concurrency_threshold, 2)


if __name__ == "__main__":
    unittest.main()
