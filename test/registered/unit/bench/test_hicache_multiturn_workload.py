import queue
import random
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestMultiTurnWorkload(CustomTestCase):
    def test_seeded_followups_do_not_depend_on_completion_order(self):
        """A faster client must not inherit another client's input or budget."""
        path = (
            Path(__file__).resolve().parents[4] / "benchmark/hicache/bench_multiturn.py"
        )
        bench = runpy.run_path(str(path))
        argv = [
            str(path),
            "--num-clients",
            "2",
            "--num-rounds",
            "2",
            "--disable-random-sample",
            "--range-ratio",
            "0.5",
            "--request-length",
            "16",
            "--output-length",
            "17",
            "--ready-queue-policy",
            "fifo",
            "--seed",
            "7",
        ]
        with patch("sys.argv", argv):
            args = bench["parse_args"]()

        def replay(order):
            gen_type = bench["WorkloadGenerator"]
            with patch.dict(
                gen_type.__init__.__globals__,
                get_tokenizer=lambda _: SimpleNamespace(vocab_size=1000),
            ):
                # Preserve the surrounding process's RNG state.
                py_state, np_state = random.getstate(), np.random.get_state()
                try:
                    random.seed(args.seed)
                    np.random.seed(args.seed)
                    generator = gen_type(args)
                finally:
                    random.setstate(py_state)
                    np.random.set_state(np_state)
            self.addCleanup(generator.pbar.close)
            originals = dict(generator.ready_queue.pop() for _ in range(2))

            class ResponseQueue(queue.Queue):
                def get(self, block=True, timeout=None):
                    try:
                        return super().get(block=False)
                    except queue.Empty:
                        generator.pbar.n = generator.pbar.total
                        raise

            generator.response_queue = ResponseQueue()
            for client in order:
                generator.response_queue.put(
                    (
                        client,
                        SimpleNamespace(
                            success=True,
                            output_ids=[90 + client],
                            ttft=0.1,
                            tpot=None,
                            itl=[],
                            latency=0.2,
                            prompt_len=len(originals[client]["input_ids"]),
                            cached_tokens=0,
                            generated_len=1,
                        ),
                    )
                )
            generator.response_handler()
            return dict(generator.ready_queue.pop() for _ in range(2))

        forward, reverse = replay((0, 1)), replay((1, 0))

        def observed(results):
            return {
                client: (
                    tuple(payload["input_ids"]),
                    payload["sampling_params"]["max_new_tokens"],
                )
                for client, payload in results.items()
            }

        self.assertEqual(observed(forward), observed(reverse))
        budgets = {
            payload["sampling_params"]["max_new_tokens"] for payload in forward.values()
        }
        self.assertEqual(len(budgets), 2)


if __name__ == "__main__":
    import unittest

    unittest.main()
