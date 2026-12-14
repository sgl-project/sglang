"""Tests for ServerArgs CLI argument auto-derivation from A[T, Arg(...)] annotations.

Each test covers a distinct edge case in how add_cli_args_from_dataclass
translates field annotations into argparse arguments.
"""

import argparse
import contextlib
import io
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups.choices import REMOVED_CHOICES
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.parallel_hook import handle_shared_experts_tp
from sglang.srt.multimodal.media_io import (
    configure_media_url_security,
)
from sglang.srt.server_args import (
    REMOVED_FLAGS,
    ServerArgs,
    reject_removed_kwargs,
    translate_renamed_kwargs,
)
from sglang.srt.utils.server_args_config_parser import ConfigArgumentMerger
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestServerArgsAnnotatedCli(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(cls.parser)

    def _parse(self, args_list):
        args = self.parser.parse_args(["--model", "dummy"] + args_list)
        server_args = ServerArgs.from_cli_args(args)
        # Parsing hands back the raw record; the cases below read values that
        # resolution normalises, so resolve here the way a launcher would.
        server_args.resolve_once()
        return server_args

    def test_media_url_security_args(self):
        try:
            sa = self._parse(
                [
                    "--allowed-media-domains",
                    "Media.Example.com.",
                    "127.0.0.1",
                    "--media-url-max-file-size-mb",
                    "32",
                ]
            )
            # The normalization is a declaration.
            self.assertEqual(
                resolution_result(sa, "allowed_media_domains"),
                ["127.0.0.1", "media.example.com"],
            )
            self.assertEqual(sa.media_url_max_file_size_mb, 32)
        finally:
            configure_media_url_security([], max_file_size_mb=64)

    def test_media_url_security_args_reject_invalid_values(self):
        try:
            with self.assertRaises(ValueError):
                self._parse(["--allowed-media-domains", "https://media.example.com"])
            with self.assertRaises(ValueError):
                self._parse(["--media-url-max-file-size-mb", "-1"])
            with self.assertRaises(ValueError):
                self._parse(["--media-url-timeout", "0"])
        finally:
            configure_media_url_security([], max_file_size_mb=64)

    def test_continuous_decode_steps_is_a_deprecated_noop(self):
        from sglang.srt.entrypoints.engine import Engine

        flag = "--num-continuous-decode-steps"
        field = "num_continuous_decode_steps"
        with tempfile.TemporaryDirectory() as tmp:
            config = os.path.join(tmp, "config.yaml")
            with open(config, "w") as handle:
                handle.write("num-continuous-decode-steps: 2\n")
            yaml_args = ConfigArgumentMerger(self.parser).merge_config_with_args(
                ["--config", config]
            )
            for source, argv in (("CLI", [flag, "2"]), ("YAML", yaml_args)):
                with self.subTest(source=source):
                    with self.assertLogs() as logs:
                        args = self._parse(argv)
                    self.assertIn(f"'{flag}' is deprecated", "\n".join(logs.output))
                    self.assertIsNone(resolution_result(args, field))

        # Stop the offline Engine at the subprocess boundary.
        with (
            patch("sglang.srt.entrypoints.engine.atexit.register"),
            patch.object(
                Engine, "_launch_subprocesses", side_effect=StopIteration
            ) as launch,
            self.assertRaises(StopIteration),
        ):
            Engine(model_path="dummy", num_continuous_decode_steps=2)
        args = launch.call_args.kwargs["server_args"]
        with self.assertLogs() as logs:
            args.resolve_once()
        self.assertIn(f"{field} is deprecated", "\n".join(logs.output))
        self.assertIsNone(resolution_result(args, field))

    def test_removed_flags_name_their_replacement(self):
        """A flag removed in SGLang 1.0 stops the launch with a message naming
        what to pass instead, not argparse's generic "unrecognized arguments";
        so does its key in a YAML `--config` file and its keyword to `Engine`."""
        # A bare flag, and one that took a value.
        for argv in (["--show-time-cost"], ["--monokernel-backend", "amd"]):
            flag = argv[0]
            replacement = REMOVED_FLAGS[flag]
            with self.subTest(flag=flag):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit):
                        self.parser.parse_args(["--model", "dummy", *argv])
                self.assertIn(
                    f"{flag} was removed in SGLang 1.0; {replacement}.",
                    " ".join(stderr.getvalue().split()),
                )

        with tempfile.TemporaryDirectory() as tmp:
            config = os.path.join(tmp, "config.yaml")
            with open(config, "w") as handle:
                handle.write("model-path: dummy\nshow-time-cost: true\n")
            with self.assertRaises(ValueError) as raised:
                ConfigArgumentMerger(self.parser).merge_config_with_args(
                    ["--config", config]
                )
            self.assertEqual(
                str(raised.exception),
                "--show-time-cost was removed in SGLang 1.0; "
                f"{REMOVED_FLAGS['--show-time-cost']}.",
            )

        with self.assertRaisesRegex(
            TypeError,
            "enable_dp_attention was removed in SGLang 1.0; use --attn-dp-size",
        ):
            reject_removed_kwargs(ServerArgs, {"enable_dp_attention": True})
        # `disable_cuda_graph` is still a field; only its flag was removed.
        reject_removed_kwargs(ServerArgs, {"disable_cuda_graph": True})

    def test_removed_choices_name_their_replacement(self):
        """A removed choice value stops the launch with a message naming the
        value to pass instead, not argparse's generic invalid-choice list.
        Each field wires its own parser type, so each is checked once."""
        for field, removed in REMOVED_CHOICES.items():
            flag = "--" + field.replace("_", "-")
            value, replacement = next(iter(removed.items()))
            with self.subTest(flag=flag, value=value):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit):
                        self.parser.parse_args(["--model", "dummy", flag, value])
                self.assertIn(
                    f"{value} was removed in SGLang 1.0; use {replacement}",
                    " ".join(stderr.getvalue().split()),
                )

    def test_kda_dwdp_size_alias_sets_dense_dwdp_size(self):
        args = self.parser.parse_args(["--model", "dummy", "--kda-dwdp-size", "8"])
        self.assertEqual(ServerArgs.from_cli_args(args).dense_dwdp_size, 8)

    def test_renamed_lora_flags_set_new_fields(self):
        argv = ["--model", "dummy", "--max-loaded-loras", "6"]
        argv += ["--max-loras-per-batch", "3", "--lora-eviction-policy", "fifo"]
        server_args = ServerArgs.from_cli_args(self.parser.parse_args(argv))
        self.assertEqual(server_args.max_host_loras, 6)
        self.assertEqual(server_args.max_device_loras, 3)
        self.assertEqual(server_args.device_lora_eviction_policy, "fifo")

    def test_renamed_kwargs_move_to_new_names(self):
        for old_key, new_key in (
            ("max_loaded_loras", "max_host_loras"),
            ("max_loras_per_batch", "max_device_loras"),
            ("lora_eviction_policy", "device_lora_eviction_policy"),
        ):
            with self.subTest(old_key=old_key):
                kwargs = {old_key: 3}
                with self.assertLogs(
                    "sglang.srt.arg_groups.argparse_actions", "WARNING"
                ) as cm:
                    translate_renamed_kwargs(kwargs)
                self.assertEqual(kwargs, {new_key: 3})
                self.assertIn("will be removed in a future release", cm.output[0])
                self.assertIn(f"'{new_key}'", cm.output[0])
        with self.assertRaisesRegex(TypeError, "Pass only max_device_loras"):
            translate_renamed_kwargs({"max_loras_per_batch": 3, "max_device_loras": 4})

    def test_shared_experts_attn_tp_sets_attention_tp_size(self):
        argv = ["--model", "dummy", "--tp-size", "8", "--attn-dp-size", "2"]
        argv += ["--moe-a2a-backend", "deepep", "--enable-shared-experts-attn-tp"]
        server_args = ServerArgs.from_cli_args(self.parser.parse_args(argv))
        server_args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["KimiK3ForConditionalGeneration"])
        )
        handle_shared_experts_tp(server_args)
        self.assertEqual(resolution_result(server_args, "shared_experts_tp_size"), 4)

    def test_each_deprecation_shape_does_its_job(self):
        """Four `Deprecated*Action` shapes, on a throwaway parser.

        `ServerArgs` registers `DeprecatedAction` with `error_message=` (the
        removed flags, covered above), `DeprecatedAliasStoreAction`
        (`--mamba-max-states-per-path`) and `DeprecatedStoreTrueAction`
        (`--enable-shared-experts-attn-tp`). The other shapes are kept for the
        next flag that needs them, which makes this the only thing standing
        between them and silent rot -- and it doubles as the worked example of
        which shape to reach for.
        """
        from sglang.srt.arg_groups.argparse_actions import (
            DeprecatedAction,
            DeprecatedAliasStoreAction,
            DeprecatedStoreConstAction,
            DeprecatedStoreTrueAction,
        )

        def parser_with(**kwargs):
            parser = argparse.ArgumentParser()
            parser.add_argument("--old", **kwargs)
            return parser

        # An old boolean whose field survives.
        args = parser_with(
            action=DeprecatedStoreTrueAction, dest="new", new_flag="--new"
        ).parse_args(["--old"])
        self.assertIs(args.new, True)

        # An old boolean replaced by one value of a valued flag.
        args = parser_with(
            action=DeprecatedStoreConstAction,
            dest="backend",
            const_value="disabled",
            new_flag="--backend",
        ).parse_args(["--old"])
        self.assertEqual(args.backend, "disabled")

        # An old valued flag, renamed: the value survives the move.
        args = parser_with(
            action=DeprecatedAliasStoreAction, dest="new", new_flag="--new"
        ).parse_args(["--old", "fa3"])
        self.assertEqual(args.new, "fa3")

        # Retired outright: stop, and say what to use instead.
        parser = parser_with(
            action=DeprecatedAction, dest="gone", error_message="use --new instead"
        )
        with self.assertRaises(SystemExit):
            parser.parse_args(["--old"])

        # Without a message it is a no-op that warns rather than a hard stop.
        args = parser_with(action=DeprecatedAction, dest="gone").parse_args(["--old"])
        self.assertIsNone(args.gone)


if __name__ == "__main__":
    unittest.main()
