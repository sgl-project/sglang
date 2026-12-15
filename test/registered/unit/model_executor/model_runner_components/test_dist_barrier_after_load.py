"""Unit tests for post-load distributed barrier timeout resolution."""

import datetime
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs, validate_env_values
from sglang.srt.model_executor.model_runner_components import load_model_utils
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")


class TestDistBarrierAfterLoad(CustomTestCase):
    def setUp(self):
        timeout_override = envs.SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S.override("")
        timeout_override.__enter__()
        self.addCleanup(timeout_override.__exit__, None, None, None)

    def _run_barrier(self, *, dist_timeout=None, side_effect=None):
        cpu_group = object()
        with (
            get_context().override_server_args(dist_timeout=dist_timeout),
            get_parallel().override(tp_group=SimpleNamespace(cpu_group=cpu_group)),
            patch.object(
                load_model_utils.dist,
                "monitored_barrier",
                side_effect=side_effect,
            ) as mock_barrier,
        ):
            load_model_utils.dist_barrier_after_load(
                elastic_ep_backend=None,
                tp_rank=0,
            )
            return mock_barrier, cpu_group

    def test_default_timeout(self):
        self.assertIsNone(envs.SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S.get())
        mock_barrier, cpu_group = self._run_barrier()
        mock_barrier.assert_called_once_with(
            group=cpu_group,
            timeout=datetime.timedelta(
                seconds=load_model_utils.UNBALANCED_MODEL_LOADING_TIMEOUT_S
            ),
            wait_all_ranks=True,
        )

    def test_env_var_overrides_default_and_dist_timeout(self):
        with envs.SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S.override(3600):
            mock_barrier, _ = self._run_barrier(dist_timeout=1800)
        self.assertEqual(
            mock_barrier.call_args.kwargs["timeout"],
            datetime.timedelta(seconds=3600),
        )

        with envs.SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S.override(120):
            mock_barrier, _ = self._run_barrier(dist_timeout=3600)
        self.assertEqual(
            mock_barrier.call_args.kwargs["timeout"],
            datetime.timedelta(seconds=120),
        )

    def test_dist_timeout_extends_default_when_env_unset(self):
        mock_barrier, _ = self._run_barrier(dist_timeout=3600)
        self.assertEqual(
            mock_barrier.call_args.kwargs["timeout"],
            datetime.timedelta(seconds=3600),
        )

        mock_barrier, _ = self._run_barrier(dist_timeout=120)
        self.assertEqual(
            mock_barrier.call_args.kwargs["timeout"],
            datetime.timedelta(
                seconds=load_model_utils.UNBALANCED_MODEL_LOADING_TIMEOUT_S
            ),
        )

    def test_invalid_env_var_rejected_before_model_loading(self):
        for bad_value in (0, -10):
            with (
                self.subTest(value=bad_value),
                envs.SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S.override(bad_value),
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    r"Invalid value for SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S: .*positive integer",
                ):
                    validate_env_values()

    def test_invalid_env_var_rejected_in_barrier(self):
        cpu_group = object()
        with (
            get_context().override_server_args(),
            get_parallel().override(tp_group=SimpleNamespace(cpu_group=cpu_group)),
        ):
            for bad_value in (0, -10):
                with (
                    self.subTest(value=bad_value),
                    envs.SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S.override(bad_value),
                ):
                    with self.assertRaisesRegex(
                        ValueError,
                        r"Invalid value for SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S: .*positive integer",
                    ):
                        load_model_utils.dist_barrier_after_load(
                            elastic_ep_backend=None,
                            tp_rank=0,
                        )

    def test_runtime_error_reports_effective_timeout(self):
        with envs.SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S.override(2400):
            with self.assertRaisesRegex(
                ValueError,
                r"within 2400s.*SGLANG_UNBALANCED_MODEL_LOADING_TIMEOUT_S.*if the environment variable is unset",
            ):
                self._run_barrier(side_effect=RuntimeError("barrier timed out"))


if __name__ == "__main__":
    unittest.main()
