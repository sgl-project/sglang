"""Transitional inline parity suite; not evidence of runtime support."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.disaggregation.role_switch.local import role_switch_profiles as profiles
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestRoleSwitchProfiles(unittest.TestCase):
    def args(self, **changes):
        values = dict(
            model_path="dummy",
            enable_pd_role_switch=True,
            pd_role_switch_local=True,
            disaggregation_mode="prefill",
            pd_role_switch_config={},
        )
        values.update(changes)
        return ServerArgs(**values)

    def test_json_types(self):
        for value in ("[]", "null", "true", "1", '"x"', "{", '{"x":1,"x":2}'):
            with (
                self.subTest(value=value),
                self.assertRaises(argparse.ArgumentTypeError),
            ):
                profiles.parse_role_profile(value)
        self.assertEqual(
            profiles.parse_role_profile('{"attn_cp_size":4}'), {"attn_cp_size": 4}
        )

    def test_config_envelope(self):
        for value in (
            "[]",
            "null",
            '{"unknown":{}}',
            '{"prefill":null}',
            '{"decode":[]}',
            '{"prefill":"{}"}',
            '{"decode":{},"decode":{}}',
        ):
            with (
                self.subTest(value=value),
                self.assertRaises(argparse.ArgumentTypeError),
            ):
                profiles.parse_role_switch_config(value)
        self.assertEqual(
            profiles.parse_role_switch_config('{"prefill":{}}'), {"prefill": {}}
        )

    def test_cli_and_yaml(self):
        from sglang.srt.utils.server_args_config_parser import ConfigArgumentMerger

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        profile = {"attn_cp_size": 4, "chunked_prefill_size": 8192}
        cli = parser.parse_args(
            [
                "--model-path",
                "dummy",
                "--pd-role-switch-config",
                json.dumps({"prefill": profile}),
            ]
        )
        self.assertEqual(cli.pd_role_switch_config, json.dumps({"prefill": profile}))
        self.assertEqual(
            profiles.parse_role_switch_config(cli.pd_role_switch_config),
            {"prefill": profile},
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(
                "model-path: dummy\npd-role-switch-config:\n"
                "  prefill:\n    attn_cp_size: 4\n    chunked_prefill_size: 8192\n"
                "  decode:\n    attn_dp_size: 4\n"
            )
            yaml_only = parser.parse_args(
                ConfigArgumentMerger(parser).merge_config_with_args(
                    ["--config", str(path)]
                )
            )
            self.assertEqual(
                profiles.parse_role_switch_config(yaml_only.pd_role_switch_config),
                {"prefill": profile, "decode": {"attn_dp_size": 4}},
            )
            merged = ConfigArgumentMerger(parser).merge_config_with_args(
                [
                    "--config",
                    str(path),
                    "--pd-role-switch-config",
                    '{"decode":{"decode_log_interval":7}}',
                ]
            )
            parsed = parser.parse_args(merged)
            self.assertEqual(
                profiles.parse_role_switch_config(parsed.pd_role_switch_config),
                {"decode": {"decode_log_interval": 7}},
            )

    def test_nested_graph_schema_reuses_phase_parser_and_shared_precedence(self):
        sa = self.args(
            pd_role_switch_config={
                "prefill": {"cuda_graph_config": {"max_bs": 2048}},
                "decode": {"cuda_graph_config": {"bs": [1, 2, 4]}},
            },
            cuda_graph_config={"decode": {"bs": [1, 2]}},
        )
        profiles.resolve_role_profiles(sa)
        self.assertEqual(
            resolving_view(sa).cuda_graph_config,
            {"prefill": {"max_bs": 2048}, "decode": {"bs": [1, 2]}},
        )
        with self.assertRaises(argparse.ArgumentTypeError):
            profiles.resolve_role_profiles(
                self.args(
                    pd_role_switch_config={
                        "decode": {"cuda_graph_config": {"unknown": 1}}
                    }
                )
            )

    def test_inheritance_precedence_and_raw_input(self):
        sa = self.args(
            attn_cp_size=1,
            chunked_prefill_size=4096,
            pd_role_switch_config={
                "prefill": {
                    "chunked_prefill_size": 8192,
                    "cuda_graph_max_bs_prefill": 2048,
                },
                "decode": {
                    "decode_log_interval": 7,
                    "cuda_graph_bs_decode": [1, 2, 4],
                },
            },
        )
        profiles.resolve_role_profiles(sa)
        cfg = resolving_view(sa)
        self.assertEqual(sa.attn_cp_size, 1)
        self.assertEqual(sa.chunked_prefill_size, 4096)
        self.assertEqual(cfg.attn_cp_size, 4)
        self.assertEqual(cfg.chunked_prefill_size, 8192)
        self.assertEqual(cfg.cuda_graph_max_bs_prefill, 2048)
        self.assertEqual(cfg.cuda_graph_bs_decode, [1, 2, 4])
        self.assertEqual(cfg.pd_role_switch_config["decode"]["attn_dp_size"], 4)
        # Model the final normal graph/tuning resolution without GPU/model IO.
        declare_resolution(
            sa,
            "test.resolution",
            cuda_graph_config=CudaGraphConfig(
                prefill=PhaseConfig(max_bs=2048, bs=[256, 512, 1024, 2048]),
                decode=PhaseConfig(max_bs=4, bs=[1, 2, 4]),
            ),
            chunked_prefill_size=8192,
        )
        profiles.finalize_role_profiles(sa)
        self.assertIsInstance(cfg.pd_role_switch_config, profiles.RoleSwitchConfig)
        self.assertIsInstance(
            cfg.pd_role_switch_config.decode.cuda_graph_config, PhaseConfig
        )
        p = cfg.pd_role_switch_config["prefill"]
        d = cfg.pd_role_switch_config["decode"]
        self.assertEqual(p["chunked_prefill_size"], 8192)
        self.assertEqual(d["decode_log_interval"], 7)
        self.assertEqual(d["disaggregation_decode_polling_interval"], 1)
        self.assertEqual(d["cuda_graph_bs_decode"], [1, 2, 4])
        self.assertEqual(json.loads(json.dumps(d)), d)
        self.assertEqual(
            sa.resolved_dict()["pd_role_switch_config"]["decode"]["cuda_graph_config"][
                "bs"
            ],
            d["cuda_graph_bs_decode"],
        )
        self.assertEqual(p["decode_log_interval"], sa.decode_log_interval)

    def test_one_profile_uses_compatible_other_topology(self):
        sa = self.args(pd_role_switch_config={"decode": {}})
        profiles.resolve_role_profiles(sa)
        cfg = resolving_view(sa)
        self.assertEqual(
            cfg.pd_role_switch_config["prefill"], profiles.TOPOLOGY["prefill"]
        )
        self.assertEqual(
            cfg.pd_role_switch_config["decode"], profiles.TOPOLOGY["decode"]
        )

    def test_layout_disabled_and_legacy_no_profile_are_unchanged(self):
        with patch(
            "sglang.srt.disaggregation.role_switch.local.role_switch_config.local_role_switch_enabled",
            return_value=False,
        ):
            sa = ServerArgs(model_path="dummy")
            profiles.resolve_role_profiles(sa)
            self.assertFalse(hasattr(sa, "_resolved_overrides"))
            profiles.finalize_role_profiles(sa)
            with self.assertRaisesRegex(ValueError, "require"):
                profiles.resolve_role_profiles(self.args(pd_role_switch_local=False))
        for changes in (
            {"enable_pd_role_switch": False},
            {"disaggregation_mode": "decode"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                profiles.resolve_role_profiles(self.args(**changes))

    def test_reject_unsupported_and_invalid_fields(self):
        for role, fields in (
            ("prefill", {"model_path": "other"}),
            ("decode", {"tp_size": 8}),
            ("decode", {"ep_size": 4}),
            ("decode", {"kv_cache_dtype": "fp8_e4m3"}),
            ("prefill", {"nnodes": 1}),
            ("decode", {"max_running_requests": 256}),
            ("prefill", {"page_size": 256}),
            ("decode", {"decode_attention_backend": "dsv4"}),
            ("decode", {"mem_fraction_static": 0.7}),
            ("decode", {"chunked_prefill_size": 2048}),
            ("prefill", {"unknown": 1}),
            ("prefill", {"attn_cp_size": 2}),
            ("decode", {"attn_dp_size": 1}),
            ("decode", {"attn_cp_size": True}),
            ("decode", {"cp_strategy": "interleave"}),
            ("prefill", {"enable_prefill_cp": 1}),
            ("prefill", {"chunked_prefill_size": 0}),
            ("decode", {"decode_log_interval": 1.5}),
            ("decode", {"disaggregation_decode_polling_interval": False}),
            ("decode", {"cuda_graph_bs_decode": [1, 1]}),
            ("decode", {"cuda_graph_bs_decode": [True]}),
            ("decode", {"cuda_graph_bs_decode": []}),
            ("prefill", {"cuda_graph_max_bs_prefill": -1}),
        ):
            with self.subTest(role=role, fields=fields), self.assertRaises(ValueError):
                profiles.resolve_role_profiles(
                    self.args(pd_role_switch_config={role: fields})
                )

    def test_resolved_topology_cannot_be_silently_changed(self):
        sa = self.args()
        profiles.resolve_role_profiles(sa)
        declare_resolution(sa, "test.conflict", attn_cp_size=2)
        with self.assertRaisesRegex(ValueError, "changed attn_cp_size"):
            profiles.finalize_role_profiles(sa)

    def test_runtime_application_and_legacy_noop(self):
        p = {
            **profiles.TOPOLOGY["prefill"],
            "chunked_prefill_size": 8192,
            "decode_log_interval": 40,
            "disaggregation_decode_polling_interval": 1,
        }
        d = {
            **profiles.TOPOLOGY["decode"],
            "chunked_prefill_size": 8192,
            "decode_log_interval": 7,
            "disaggregation_decode_polling_interval": 2,
        }
        disagg = SimpleNamespace(pd_role_switch_config={"prefill": p, "decode": d})
        scheduler = SimpleNamespace(
            chunked_prefill_size=4096,
            metrics_reporter=SimpleNamespace(decode_log_interval=40),
        )
        ctx = MagicMock()
        with (
            patch("sglang.srt.runtime_context.get_disagg", return_value=disagg),
            patch("sglang.srt.runtime_context.get_context", return_value=ctx),
        ):
            profiles.apply_role_profile(scheduler, "decode")
            self.assertEqual(scheduler.metrics_reporter.decode_log_interval, 7)
            ctx.override.assert_called_with(
                "role_profiles.decode",
                decode_log_interval=7,
                disaggregation_decode_polling_interval=2,
                chunked_prefill_size=8192,
            )
            profiles.apply_role_profile(scheduler, "prefill")
            self.assertEqual(scheduler.metrics_reporter.decode_log_interval, 40)
            ctx.override.assert_called_with(
                "role_profiles.prefill",
                **{name: p[name] for name in profiles.RUNTIME_FIELDS},
            )
            self.assertEqual(scheduler.chunked_prefill_size, 8192)
            p["chunked_prefill_size"] = -1
            profiles.apply_role_profile(scheduler, "prefill")
            self.assertIsNone(scheduler.chunked_prefill_size)
        ctx.reset_mock()
        with patch(
            "sglang.srt.runtime_context.get_disagg", return_value=SimpleNamespace()
        ):
            profiles.apply_role_profile(scheduler, "decode")
        ctx.override.assert_not_called()

    def test_graph_plan_uses_existing_precedence_and_normalization(self):
        from sglang.srt.arg_groups.cuda_graph_hook import parse_cuda_graph_config

        sa = self.args(
            cuda_graph_max_bs_decode=16,
            pd_role_switch_config={"decode": {"cuda_graph_max_bs_decode": 32}},
            cuda_graph_config=CudaGraphConfig(decode=PhaseConfig(max_bs=64)),
        )
        profiles.resolve_role_profiles(sa)
        parse_cuda_graph_config(sa)
        self.assertEqual(resolving_view(sa).cuda_graph_config.decode.max_bs, 64)
        profiles.finalize_role_profiles(sa)
        self.assertEqual(
            resolving_view(sa).pd_role_switch_config["decode"][
                "cuda_graph_max_bs_decode"
            ],
            64,
        )

    def test_explicit_graph_override_cannot_silently_recapture(self):
        worker = MagicMock()
        worker.get_decode_cuda_graph_bs.return_value = [1, 2, 4]
        scheduler = SimpleNamespace(tp_worker=worker)
        req = SimpleNamespace(new_role="decode", decode_cuda_graph_bs=[1, 2])
        with patch(
            "sglang.srt.runtime_context.get_disagg",
            return_value=SimpleNamespace(pd_role_switch_config={"decode": {}}),
        ):
            self.assertIn(
                "requires a restart", profiles.reject_graph_change(scheduler, req)
            )
            req.decode_cuda_graph_bs = [4, 2, 1]
            self.assertIsNone(profiles.reject_graph_change(scheduler, req))
            req.decode_cuda_graph_bs = None
            self.assertIsNone(profiles.reject_graph_change(scheduler, req))
            worker.get_decode_cuda_graph_bs.return_value = []
            req.decode_cuda_graph_bs = [1, 2]
            self.assertIsNone(profiles.reject_graph_change(scheduler, req))
            req.decode_cuda_graph_bs = [True]
            self.assertIn(
                "positive integers", profiles.reject_graph_change(scheduler, req)
            )


if __name__ == "__main__":
    unittest.main()
