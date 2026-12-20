import asyncio
import json
import os
import re
import unittest
from typing import Any, List, Optional, Tuple

import aiohttp

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    STDERR_FILENAME,
    STDOUT_FILENAME,
    CustomTestCase,
    is_in_amd_ci,
    popen_launch_server,
    send_concurrent_generate_requests_with_custom_params,
)

register_cuda_ci(est_time=230, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=195, suite="extra-a-test-1-gpu-small-amd")


class TestPriorityScheduling(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DEFAULT_SMALL_MODEL_NAME_FOR_TEST
        cls.base_url = DEFAULT_URL_FOR_TEST

        cls.stdout = open(STDOUT_FILENAME, "w")
        cls.stderr = open(STDERR_FILENAME, "w")

        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=(
                "--max-running-requests",  # Enforce max request concurrency is 1
                "1",
                "--max-queued-requests",  # Enforce max queued request number is 3
                "3",
                "--enable-priority-scheduling",  # Enable priority scheduling
            ),
            return_stdout_stderr=(cls.stdout, cls.stderr),
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)
        _verify_max_running_requests_and_max_queued_request_validation(1, 3)
        cls.stdout.close()
        cls.stderr.close()
        os.remove(STDOUT_FILENAME)
        os.remove(STDERR_FILENAME)

    def test_priority_scheduling_request_ordering_validation(self):
        """Verify pending requests are ordered by priority and received timestamp."""

        responses, finish_times = _send_in_waves(
            self.base_url,
            [
                [_HOLDER | {"priority": 0}],  # starts being processed first
                [{"priority": 1}],  # third
                [{"priority": 1}],  # fourth
                [{"priority": 2}],  # second
            ],
        )

        expected_status_and_error_messages = [
            (200, None),
            (200, None),
            (200, None),
            (200, None),
        ]

        _verify_genereate_responses(responses, expected_status_and_error_messages, [])
        assert finish_times[0] < finish_times[3] < finish_times[1] < finish_times[2]

    def test_priority_scheduling_existing_requests_abortion_validation(self):
        """Verify lower priority requests are aborted when incoming requests have higher priority"""

        responses, finish_times = _send_in_waves(
            self.base_url,
            [
                # starts being processed first and holds the running queue capacity
                [_HOLDER | {"priority": 1}],
                # fill the waiting queue; each is aborted by a later request
                [{"priority": 2}, {"priority": 3}, {"priority": 4}],
                # finish fourth, third, second
                [{"priority": 5}, {"priority": 6}, {"priority": 7}],
            ],
        )

        expected_status_and_error_messages = [
            (200, None),
            (503, "The request is aborted by a higher priority request."),
            (503, "The request is aborted by a higher priority request."),
            (503, "The request is aborted by a higher priority request."),
            (200, None),
            (200, None),
            (200, None),
        ]

        _verify_genereate_responses(responses, expected_status_and_error_messages, [])
        assert finish_times[0] < finish_times[6] < finish_times[5] < finish_times[4]

    def test_priority_scheduling_incoming_request_rejection_validation(self):
        """Verify incoming requests are rejected when existing requests have higher priority"""

        responses, finish_times = _send_in_waves(
            self.base_url,
            [
                # starts being processed first and holds the running queue capacity
                [_HOLDER | {"priority": 7}],
                # fill the waiting queue; finish second, third, fourth
                [{"priority": 6}, {"priority": 5}, {"priority": 4}],
                # rejected: the queue is full of higher-priority requests
                [{"priority": 3}, {"priority": 2}, {"priority": 1}],
            ],
        )

        expected_status_and_error_messages = [
            (200, None),
            (200, None),
            (200, None),
            (200, None),
            (503, "The request queue is full."),
            (503, "The request queue is full."),
            (503, "The request queue is full."),
        ]

        _verify_genereate_responses(responses, expected_status_and_error_messages, [])
        assert finish_times[0] < finish_times[1] < finish_times[2] < finish_times[3]

    def test_priority_scheduling_preemption_meeting_threshold_validation(self):
        """Verify running requests are preempted by requests with priorities meeting the preemption threshold"""

        responses = asyncio.run(
            send_concurrent_generate_requests_with_custom_params(
                self.base_url,
                [
                    {
                        "priority": 0,
                        "sampling_params": {"max_new_tokens": 10000},
                    },  # starts being processed first then preempted or pushed by later requests, and finishes last.
                    {
                        "priority": 10,
                        "sampling_params": {"max_new_tokens": 10000},
                    },  # scheduled after the third request, and finishes second.
                    {
                        "priority": 20,
                        "sampling_params": {"max_new_tokens": 10000},
                    },  # finishes first.
                ],
            )
        )

        expected_status_and_error_messages = [
            (200, None),
            (200, None),
            (200, None),
        ]

        e2e_latencies = []
        _verify_genereate_responses(
            responses, expected_status_and_error_messages, e2e_latencies
        )

        assert e2e_latencies[2] < e2e_latencies[1] < e2e_latencies[0]

    def test_priority_scheduling_preemption_below_threshold_validation(self):
        """Verify running requests are not preempted by requests with priorities below preemption threshold"""

        # Stagger sends so priority=0 occupies the running queue before
        # priority=5 arrives -- asyncio.gather gives no arrival-order guarantee.
        # ignore_eos on both: priority=0 stays running when priority=5 arrives
        # (exercises the no-preempt path), and priority=5's runtime must exceed
        # the stagger so its server-side e2e_latency stays > priority=0's.
        async def _send(priority, **sampling):
            return await send_concurrent_generate_requests_with_custom_params(
                self.base_url,
                [{"priority": priority, "sampling_params": sampling}],
            )

        async def _run():
            first = asyncio.create_task(_send(0, max_new_tokens=1000, ignore_eos=True))
            await asyncio.sleep(1.0)
            second = asyncio.create_task(_send(5, max_new_tokens=1000, ignore_eos=True))
            return (await first) + (await second)

        responses = asyncio.run(_run())

        expected_status_and_error_messages = [
            (200, None),
            (200, None),
        ]

        e2e_latencies = []
        _verify_genereate_responses(
            responses, expected_status_and_error_messages, e2e_latencies
        )

        assert e2e_latencies[0] < e2e_latencies[1]


class TestPrioritySchedulingMultipleRunningRequests(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DEFAULT_SMALL_MODEL_NAME_FOR_TEST
        cls.base_url = DEFAULT_URL_FOR_TEST

        cls.stdout = open(STDOUT_FILENAME, "w")
        cls.stderr = open(STDERR_FILENAME, "w")

        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=(
                "--max-running-requests",  # Enforce max request concurrency is 2
                "2",
                "--max-queued-requests",  # Enforce max queued request number is 3
                "3",
                "--enable-priority-scheduling",  # Enable priority scheduling
            ),
            return_stdout_stderr=(cls.stdout, cls.stderr),
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)
        _verify_max_running_requests_and_max_queued_request_validation(2, 3)
        cls.stdout.close()
        cls.stderr.close()
        os.remove(STDOUT_FILENAME)
        os.remove(STDERR_FILENAME)

    def test_priority_scheduling_with_multiple_running_requests_preemption(self):
        """Verify preempting a subset of running requests is safe."""

        responses = asyncio.run(
            send_concurrent_generate_requests_with_custom_params(
                self.base_url,
                [
                    {
                        "priority": 10,
                        "sampling_params": {"max_new_tokens": 10000},
                    },  # finishes first
                    {
                        "priority": 5,
                        "sampling_params": {"max_new_tokens": 10000},
                    },  # preempted by fourth request, then finishes third
                    {
                        "priority": 15,
                        "sampling_params": {"max_new_tokens": 10000},
                    },  # preempt the first request
                ],
            )
        )

        expected_status_and_error_messages = [
            (200, None),
            (200, None),
            (200, None),
            (200, None),
        ]

        _verify_genereate_responses(responses, expected_status_and_error_messages, [])

    def test_priority_scheduling_preemption_token_offset_calculation(self):
        """
        Verify correct token offset calculation during preemption.

        This test specifically targets the bug where rem_total_token_offset was incorrectly
        calculated using the incoming request's tokens instead of the preempted request's tokens
        (related to issue #13111 and PR #13201).

        THE BUG:
        In schedule_policy.py line 700, the code was using:
            self.rem_total_token_offset -= self._get_running_request_total_token_offset(req)
        Instead of:
            self.rem_total_token_offset -= self._get_running_request_total_token_offset(running_req)

        WHY THIS TEST CATCHES THE BUG:
        - Request 1 (preempted): 8000 tokens - This is what SHOULD be freed
        - Request 3 (incoming):  1000 tokens - This is what WAS freed (bug)
        - Token difference: 8000 - 1000 = 7000 tokens incorrectly accounted

        With the bug, the system thinks it only freed 1000 tokens instead of 8000 tokens.
        This causes incorrect memory accounting and can lead to:
        1. Scheduler believes less memory is available than actually is
        2. Subsequent requests (like Request 4) may fail to schedule or cause issues
        3. Memory calculations become increasingly inaccurate with each preemption

        The test creates a scenario where:
        1. A low-priority request with many tokens (8000) starts running
        2. A high-priority request with few tokens (1000) arrives and triggers preemption
        3. The system must correctly free 8000 tokens from the preempted request
        4. Additional requests can be scheduled only if tokens were correctly freed
        5. Execution order validates priority-based scheduling works correctly

        The large token difference (8x) makes the bug's impact obvious and testable.
        """
        responses = asyncio.run(
            send_concurrent_generate_requests_with_custom_params(
                self.base_url,
                [
                    {
                        "priority": 0,
                        "sampling_params": {"max_new_tokens": 8000},
                    },  # Low priority, large token count - will be preempted
                    {
                        "priority": 1,
                        "sampling_params": {"max_new_tokens": 5000},
                    },  # Medium priority, medium token count - queued initially
                    {
                        "priority": 100,
                        "sampling_params": {"max_new_tokens": 1000},
                    },  # High priority, small token count - triggers preemption
                    {
                        "priority": 50,
                        "sampling_params": {"max_new_tokens": 2000},
                    },  # Should be schedulable after correct token accounting
                ],
            )
        )

        # All requests should complete successfully
        # The key is that the fourth request should be schedulable because
        # the system correctly freed tokens from the first (preempted) request
        expected_status_and_error_messages = [
            (200, None),
            (200, None),
            (200, None),
            (200, None),
        ]

        e2e_latencies = []
        _verify_genereate_responses(
            responses, expected_status_and_error_messages, e2e_latencies
        )

        # Verify execution order: high priority requests finish before low priority ones
        # Request 3 (priority 100) should finish first
        # Request 4 (priority 50) should finish second
        # Request 2 (priority 1) should finish third
        # Request 1 (priority 0) should finish last (after being preempted)

        # FIXME(harrison lim)
        # assert e2e_latencies[2] < e2e_latencies[3] < e2e_latencies[1] < e2e_latencies[0]


# Holds the only running slot while later waves arrive: ignore_eos keeps it
# running for its full length.
_HOLDER = {"sampling_params": {"max_new_tokens": 1000, "ignore_eos": True}}


def _send_in_waves(
    base_url: str, waves: List[List[dict]], gap_s: float = 0.3
) -> Tuple[List[Tuple[int, Any]], List[Optional[float]]]:
    """Send each wave concurrently, gap_s after the previous one.

    asyncio.gather gives no arrival-order guarantee, so requests whose
    relative arrival matters go in separate waves. Returns the responses in
    order and each request's finish time (send offset + server e2e latency),
    or None for a failed request.
    """

    async def _run():
        tasks, offsets = [], []
        for i, wave in enumerate(waves):
            if i:
                await asyncio.sleep(gap_s)
            tasks.append(
                asyncio.create_task(
                    send_concurrent_generate_requests_with_custom_params(base_url, wave)
                )
            )
            offsets += [i * gap_s] * len(wave)
        responses = []
        for task in tasks:
            responses += await task
        return responses, offsets

    responses, offsets = asyncio.run(_run())
    finish_times = [
        offset + body["meta_info"]["e2e_latency"] if status == 200 else None
        for (status, body), offset in zip(responses, offsets)
    ]
    return responses, finish_times


def _verify_genereate_responses(
    responses: Tuple[int, Any, float],
    expected_code_and_error_message: Tuple[int, Any],
    e2e_latencies: List[Optional[float]],
):
    """
    Verify generate response results are as expected based on status code and response json object content.
    In addition, collects e2e latency info to verify scheduling and processing ordering.
    """
    for got, expected in zip(responses, expected_code_and_error_message):
        got_status, got_json = got
        expected_status, expected_err_msg = expected

        # Check status code is as expected
        assert got_status == expected_status

        # Check error message content or fields' existence based on status code
        if got_status != 200:
            assert got_json["object"] == "error"
            assert got_json["message"] == expected_err_msg
        else:
            assert "object" not in got_json
            assert "message" not in got_json

        # Collect e2e latencies for scheduling validation
        e2e_latencies.append(
            got_json["meta_info"]["e2e_latency"] if got_status == 200 else None
        )


@unittest.skipIf(is_in_amd_ci(), "Not validated on AMD.")
class TestPrioritySchedulingUnifiedMemory(
    TestPrioritySchedulingMultipleRunningRequests
):
    """A smoke test of preemption on a unified memory pool: the requests of
    the inherited cases all complete. Their order, and which of them were
    preempted, is not checked here; the unit tests of the admission check
    cover that."""

    @classmethod
    def setUpClass(cls):
        cls.model = "google/gemma-4-E2B-it"
        cls.base_url = DEFAULT_URL_FOR_TEST

        cls.stdout = open(STDOUT_FILENAME, "w")
        cls.stderr = open(STDERR_FILENAME, "w")

        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=(
                "--enable-unified-memory",
                "--attention-backend",
                "triton",
                "--mem-fraction-static",
                "0.55",
                "--max-running-requests",
                "2",
                "--max-queued-requests",
                "3",
                "--enable-priority-scheduling",
            ),
            return_stdout_stderr=(cls.stdout, cls.stderr),
        )

    def test_a_high_priority_request_retracts_a_running_one_that_then_resumes(self):
        """With both running slots held by long low-priority requests, a short
        high-priority one preempts at least one of them, and every victim
        resumes and decodes the full length it asked for."""
        low_tokens, high_tokens = 3000, 16

        async def run():
            both_decoding = asyncio.Event()
            started = 0

            async def generate(priority, max_new_tokens, stream):
                nonlocal started
                payload = {
                    "text": "Count upward from one, one number per line:",
                    "priority": priority,
                    "stream": True,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": max_new_tokens,
                        "ignore_eos": True,
                    },
                }
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        f"{self.base_url}/generate", json=payload
                    ) as response:
                        self.assertEqual(response.status, 200)
                        last, first = None, True
                        async for line in response.content:
                            line = line.decode().strip()
                            if not line.startswith("data:") or line.endswith("[DONE]"):
                                continue
                            last = json.loads(line[len("data:") :])
                            if first and stream:
                                first = False
                                started += 1
                                if started == 2:
                                    both_decoding.set()
                        return last["meta_info"]

            lows = [
                asyncio.create_task(generate(0, low_tokens, True)) for _ in range(2)
            ]
            await asyncio.wait_for(both_decoding.wait(), timeout=120)
            high = await generate(100, high_tokens, False)
            return high, [await task for task in lows]

        high, lows = asyncio.run(run())

        self.assertEqual(high["completion_tokens"], high_tokens)
        self.assertGreaterEqual(sum(m["num_retractions"] for m in lows), 1)
        for meta in lows:
            self.assertEqual(meta["completion_tokens"], low_tokens)


def _verify_max_running_requests_and_max_queued_request_validation(
    max_running_requests: int, max_queued_requests: int
):
    """Verify running request and queued request numbers based on server logs."""
    rr_pattern = re.compile(r"#running-req:\s*(\d+)")
    qr_pattern = re.compile(r"#queue-req:\s*(\d+)")

    with open(STDERR_FILENAME) as lines:
        for line in lines:
            rr_match, qr_match = rr_pattern.search(line), qr_pattern.search(line)
            if rr_match:
                assert int(rr_match.group(1)) <= max_running_requests
            if qr_match:
                assert int(qr_match.group(1)) <= max_queued_requests


if __name__ == "__main__":
    unittest.main()
