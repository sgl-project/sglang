"""CPU unit tests for --flashinfer-autotune-mode resolution and validation."""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, publish, reset_context
from sglang.srt.server_args import ServerArgs

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestFlashInferAutotuneMode(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def test_server_args_mode_resolution(self):
        # Default mode is "tune".
        publish(ServerArgs(model_path="dummy"), role="test")
        self.assertEqual(get_exec().kernel.flashinfer_autotune_mode, "tune")
        self.assertFalse(get_exec().kernel.disable_flashinfer_autotune)

        # --disable-flashinfer-autotune maps to mode="off".
        reset_context()
        publish(
            ServerArgs(model_path="dummy", disable_flashinfer_autotune=True),
            role="test",
        )
        self.assertEqual(get_exec().kernel.flashinfer_autotune_mode, "off")
        self.assertTrue(get_exec().kernel.disable_flashinfer_autotune)

        # --flashinfer-autotune-mode off sets disable_flashinfer_autotune=True.
        reset_context()
        publish(
            ServerArgs(model_path="dummy", flashinfer_autotune_mode="off"),
            role="test",
        )
        self.assertEqual(get_exec().kernel.flashinfer_autotune_mode, "off")
        self.assertTrue(get_exec().kernel.disable_flashinfer_autotune)

        # --flashinfer-autotune-mode replay keeps disable_flashinfer_autotune=False.
        reset_context()
        publish(
            ServerArgs(model_path="dummy", flashinfer_autotune_mode="replay"),
            role="test",
        )
        self.assertEqual(get_exec().kernel.flashinfer_autotune_mode, "replay")
        self.assertFalse(get_exec().kernel.disable_flashinfer_autotune)

    def test_invalid_replay_combinations_rejected(self):
        with self.assertRaisesRegex(ValueError, "disable-flashinfer-autotune"):
            ServerArgs(
                model_path="dummy",
                disable_flashinfer_autotune=True,
                flashinfer_autotune_mode="replay",
            ).resolve_once()

        with self.assertRaisesRegex(ValueError, "flashinfer_megamoe"):
            ServerArgs(
                model_path="dummy",
                flashinfer_autotune_mode="replay",
                moe_runner_backend="flashinfer_megamoe",
            ).resolve_once()

        with self.assertRaisesRegex(ValueError, "flashinfer_megamoe"):
            ServerArgs(
                model_path="dummy",
                flashinfer_autotune_mode="replay",
                speculative_moe_runner_backend="flashinfer_megamoe",
            ).resolve_once()

        with envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.override(False):
            with self.assertRaisesRegex(ValueError, "SGLANG_FLASHINFER_AUTOTUNE_CACHE"):
                ServerArgs(
                    model_path="dummy", flashinfer_autotune_mode="replay"
                ).resolve_once()


if __name__ == "__main__":
    unittest.main()
