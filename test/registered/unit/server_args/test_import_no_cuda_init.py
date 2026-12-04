"""Import-time CUDA regressions, runnable without a GPU."""

import os
import subprocess
import sys
import textwrap
import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class TestImportNoCudaInit(CustomTestCase):
    def run_fresh(self, code):
        env = os.environ.copy()
        for key in (
            "SGLANG_PLATFORM",
            "SGLANG_PLUGINS",
            "SGLANG_USE_CPU_ENGINE",
            "PYTORCH_NVML_BASED_CUDA_CHECK",
        ):
            env.pop(key, None)
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_startup_boundaries_do_not_probe_cuda(self):
        for module in ("sglang.srt.server_args", "sglang.srt.utils", "@first_hook"):
            with self.subTest(module=module):
                self.run_fresh(
                    f"""
                    import importlib
                    from unittest.mock import patch
                    import torch

                    def unexpected_probe(*args, **kwargs):
                        raise AssertionError("CUDA probed while importing {module}")

                    # Exercise the NVIDIA path even on a CPU-only CI worker.
                    # is_initialized() alone misses driver-only initialization.
                    with (
                        patch.object(torch.version, "hip", None),
                        patch.object(torch.version, "cuda", torch.version.cuda or "12.8"),
                        patch.object(torch.cuda, "is_available", unexpected_probe),
                        patch.object(torch.cuda, "_lazy_init", unexpected_probe),
                        patch.object(torch._C, "_cuda_init", unexpected_probe, create=True),
                        patch.object(torch._C, "_cuda_getDeviceCount", unexpected_probe, create=True),
                    ):
                        if "{module}" == "@first_hook":
                            from sglang.srt.server_args import prepare_server_args
                            from sglang.srt.arg_groups import resolution_hooks

                            class FirstHookReached(Exception):
                                pass

                            # Stop before executing the first hook, without
                            # pre-importing pipeline and hiding its side effects.
                            with patch.object(
                                resolution_hooks, "run_hook", side_effect=FirstHookReached
                            ) as first_hook:
                                try:
                                    args = prepare_server_args(["--model-path", "dummy"])
                                    args.resolve_once()
                                except FirstHookReached:
                                    pass
                                else:
                                    raise AssertionError("No resolution hook reached")
                                first_hook.assert_called_once()
                        else:
                            importlib.import_module("{module}")
                        from sglang.srt import platforms
                        assert platforms._current_platform is None
                    """
                )

    def test_general_plugin_registers_cli_choice_and_hook(self):
        self.run_fresh(
            """
            import argparse
            import os
            from unittest.mock import Mock, patch
            from sglang.srt import platforms, plugins
            from sglang.srt.plugins.hook_registry import HookRegistry, HookType
            from sglang.srt.server_args import prepare_server_args

            def add_cli_option(result, parser):
                parser.add_argument(
                    "--plugin-context-length", dest="context_length", type=int,
                    default=argparse.SUPPRESS,
                )

            def register():
                from sglang.srt.mem_cache.platform_kv_cache_dtype import register_kv_cache_dtype
                register_kv_cache_dtype("deferred-test-kv")
                HookRegistry.register(
                    "sglang.srt.server_args.ServerArgs.add_cli_args",
                    add_cli_option, HookType.AFTER,
                )

            callback = Mock(side_effect=register)
            entry = Mock()
            entry.name = "deferred-cli-test"
            entry.dist = None
            entry.load.return_value = callback
            with (
                patch.dict(os.environ, SGLANG_PLUGINS=entry.name),
                patch.object(plugins, "entry_points", return_value=[entry]),
            ):
                plugins.load_plugins()
                args = prepare_server_args([
                    "--model-path", "dummy", "--kv-cache-dtype", "deferred-test-kv",
                    "--plugin-context-length", "256",
                ])
                assert args.kv_cache_dtype == "deferred-test-kv"
                assert args.context_length == 256
                assert platforms._current_platform is None
                entry.load.assert_called_once_with()
                callback.assert_called_once_with()
            """
        )

    def test_first_device_use_activates_selected_plugin_once(self):
        self.run_fresh(
            """
            import os
            from unittest.mock import Mock, patch
            from sglang.srt import platforms
            from sglang.srt.platforms.device_mixin import PlatformEnum
            from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform

            class TestPlatform(SRTPlatform):
                _enum = PlatformEnum.OOT
                capabilities = PlatformCapabilities(supports_triton=True)

            activate = Mock(return_value="__main__.TestPlatform")
            entry = Mock()
            entry.name = "deferred-test"
            entry.load.return_value = activate
            with (
                patch.dict(os.environ, SGLANG_PLATFORM="deferred-test"),
                patch.object(platforms, "entry_points", return_value=[entry]),
            ):
                import sglang.srt.server_args
                from sglang.srt.utils.device import is_cpu
                from sglang.srt.utils.triton_utils import support_triton
                entry.load.assert_not_called()
                activate.assert_not_called()

                assert not is_cpu()
                selected = platforms.current_platform
                assert isinstance(selected, TestPlatform)
                assert support_triton("triton")
                assert not support_triton("torch_native")
                assert platforms.current_platform is selected
                entry.load.assert_called_once_with()
                activate.assert_called_once_with()
            """
        )


if __name__ == "__main__":
    unittest.main()
