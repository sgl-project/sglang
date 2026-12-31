"""Declaration-style profile hooks must not be treated as dict-returning passes."""

from unittest.mock import patch

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.disaggregation.role_switch.local import resolution
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def test_early_profile_declarations_precede_original_step():
    args = ServerArgs(
        model_path="dummy",
        enable_pd_role_switch=True,
        pd_role_switch_local=True,
        disaggregation_mode="prefill",
        pd_role_switch_config='{"prefill":{},"decode":{}}',
    )
    observed = []
    resolution.early(
        args, lambda args: observed.append(resolving_view(args).attn_cp_size)
    )
    assert observed == [4]
    assert isinstance(resolving_view(args).pd_role_switch_config, dict)


def test_late_declaration_hook_runs_after_original_without_dict_requirement():
    args = ServerArgs(model_path="dummy", pd_role_switch_config="{}")
    events = []
    with patch.object(
        resolution,
        "finalize_role_profiles",
        side_effect=lambda args: events.append("finalize"),
    ):
        resolution.late(args, lambda args: events.append("original"))
    assert events == ["original", "finalize"]


def test_local_dspark_retains_replicated_head_after_cp_startup_normalization():
    from sglang.srt.arg_groups.overrides import declare_resolution

    args = ServerArgs(
        model_path="dummy",
        pd_role_switch_local=True,
        pd_role_switch_config="{}",
        speculative_algorithm="DSPARK",
        enable_dp_lm_head=True,
    )

    def previous(args):
        declare_resolution(args, "cp_startup", enable_dp_lm_head=False)

    with patch.object(resolution, "finalize_role_profiles"):
        resolution.late(args, previous)
    assert resolving_view(args).enable_dp_lm_head


class LocalDSparkResolutionRegression(CustomTestCase):
    def test_pd_validation_sees_automatic_head_before_late_normalization(self):
        """The default raw DP-head=False must not reject local DSpark at PD resolution."""
        from types import SimpleNamespace

        from sglang.srt.environ import envs

        args = ServerArgs(
            model_path="dummy",
            device="cuda",
            tp_size=4,
            ep_size=4,
            enable_pd_role_switch=True,
            pd_role_switch_local=True,
            disaggregation_mode="prefill",
            attn_cp_size=4,
            attn_dp_size=1,
            enable_prefill_cp=True,
            cp_strategy="interleave",
            moe_a2a_backend="deepep",
            deepep_mode="auto",
            speculative_algorithm="DSPARK",
        )
        self.assertFalse(args.enable_dp_lm_head)
        model = SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="deepseek_v4", architectures=["DeepseekV4ForCausalLM"]
            )
        )
        with (
            envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
            patch.object(resolution, "model_config_of", return_value=model),
        ):
            resolution.pd(args, lambda args: None)
        self.assertTrue(resolving_view(args).enable_dp_lm_head)
        self.assertFalse(args.enable_dp_lm_head)  # declarations do not rewrite input


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
