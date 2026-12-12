"""Unified memory pool against the static pools on the same model and flags.

A test class sets ``model`` and ``other_args``; ``test_unified_matches_static``
serves the model twice, without and with ``--enable-unified-memory``, runs the
same few-shot GSM8K on each, and checks that the unified pool keeps the static
pools' accuracy and speculative acceptance length. Subclasses that serve
through more than one process (PD disaggregation) override ``launch``.
"""

from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Tuple

import requests

from sglang.test.run_eval import run_eval
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

UNIFIED_ARGS = ["--enable-unified-memory"]


def avg_spec_accept_length(base_url: str) -> Optional[float]:
    """The server's average speculative acceptance length, if it reports one."""
    info = requests.get(base_url + "/server_info", timeout=60).json()
    try:
        return float(info["internal_states"][0]["avg_spec_accept_length"])
    except (KeyError, IndexError, TypeError):
        return None


class UnifiedPoolParityMixin:
    model: str
    other_args: List[str] = []
    env: Optional[Dict[str, str]] = None
    launch_timeout: int = DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH
    num_examples: int = 200
    num_threads: int = 128
    num_shots: int = 5
    # Greedy GSM8K over 200 questions moves by a question or two between
    # batch compositions; a broken pool loses far more.
    score_tolerance: float = 0.03
    accept_length_tolerance: float = 0.1

    def launch(self, unified: bool) -> Tuple[str, Callable[[], None]]:
        """Serve the model; return its base URL and how to stop it."""
        process = popen_launch_server(
            self.model,
            DEFAULT_URL_FOR_TEST,
            timeout=self.launch_timeout,
            other_args=list(self.other_args) + (UNIFIED_ARGS if unified else []),
            env=self.env,
        )
        return DEFAULT_URL_FOR_TEST, lambda: terminate_and_kill_process_tree(process)

    def measure(self, unified: bool) -> Tuple[float, Optional[float]]:
        base_url, stop = self.launch(unified)
        try:
            metrics = run_eval(
                SimpleNamespace(
                    base_url=base_url,
                    model=self.model,
                    eval_name="gsm8k",
                    api="completion",
                    max_tokens=512,
                    num_examples=self.num_examples,
                    num_threads=self.num_threads,
                    num_shots=self.num_shots,
                )
            )
            return metrics["score"], avg_spec_accept_length(base_url)
        finally:
            stop()

    def test_unified_matches_static(self):
        static_score, static_accept = self.measure(unified=False)
        unified_score, unified_accept = self.measure(unified=True)
        print(
            f"{type(self).__name__}: gsm8k static={static_score:.3f} "
            f"unified={unified_score:.3f}; accept length static={static_accept} "
            f"unified={unified_accept}"
        )
        self.assertGreaterEqual(unified_score, static_score - self.score_tolerance)
        self.assertEqual(static_accept is None, unified_accept is None)
        if static_accept is not None:
            self.assertGreaterEqual(
                unified_accept, static_accept - self.accept_length_tolerance
            )
