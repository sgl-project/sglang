import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.entrypoints import engine
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestDetokenizerLaunch(unittest.TestCase):
    def test_launch(self):
        for skip in (False, True):
            for workers in (1, 2):
                with self.subTest(skip=skip, workers=workers):
                    self.check_launch(skip, workers)

    def check_launch(self, skip, workers):
        serving = SimpleNamespace(
            skip_tokenizer_init=skip, detokenizer_worker_num=workers
        )
        ports = SimpleNamespace(detokenizer_ipc_name="ipc://test")
        with (
            patch.object(engine, "get_serving", return_value=serving),
            patch.object(engine, "get_observability") as observability,
            patch.object(engine.tempfile, "NamedTemporaryFile"),
            patch.object(engine.mp, "Process", side_effect=lambda **kw: Mock()) as proc,
        ):
            observability.return_value.enable_metrics = False
            processes, names = engine.Engine._launch_detokenizer_subprocesses(
                Mock(), ports, Mock()
            )

        if skip:
            expected = []
        elif workers == 1:
            expected = ["detokenizer"]
        else:
            expected = ["detokenizer_0", "detokenizer_1", "detokenizer_router"]
        self.assertEqual(names, expected)
        self.assertEqual(proc.call_count, len(expected))
        self.assertEqual(len(processes), len(expected))
        for process in processes:
            process.start.assert_called_once_with()
        self.assertEqual(ports.detokenizer_ipc_name, "ipc://test")


if __name__ == "__main__":
    unittest.main()
