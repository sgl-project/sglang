"""Keep ERNIE's DeepEP admission independent of Bailing's hardware qualification."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import _handle_dspark
from sglang.srt.configs.ernie55 import ERNIE5_5_MOE_ARCH
from sglang.srt.environ import envs
from sglang.srt.models.ernie55_dspark import Ernie5_5_MoeForCausalLMDSpark
from sglang.srt.runtime_context import get_parallel, override_platform
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
    _validate_dp_deepep_draft,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.mark.parametrize("sm90", [True, False])
@pytest.mark.parametrize(
    "architecture", [ERNIE5_5_MOE_ARCH, "BailingMoeV3VLForConditionalGeneration"]
)
def test_dspark_deepep_launcher_and_worker(sm90, architecture):
    args = ServerArgs(
        model_path="dummy",
        device="cuda",
        tp_size=4,
        attn_dp_size=4,
        ep_size=4,
        moe_a2a_backend="deepep",
        enable_dp_lm_head=True,
        speculative_algorithm="DSPARK",
        speculative_draft_model_path="test/draft",
        speculative_dspark_block_size=3,
        quantization="fp8",
    )
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[architecture])
    )
    with (
        override_platform(is_sm90=sm90, is_sm100=not sm90, is_sail=False),
        envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
        envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.override(False),
        patch(
            "sglang.srt.arg_groups.speculative_hook.model_config_of",
            return_value=model_config,
        ),
        patch(
            "sglang.srt.speculative.dspark_components.dspark_config.read_draft_checkpoint_config",
            return_value=None,
        ),
    ):
        if architecture != ERNIE5_5_MOE_ARCH and not sm90:
            with pytest.raises(ValueError, match="Hopper"):
                _handle_dspark(args)
            return
        _handle_dspark(args)
        assert resolution_result(args, "speculative_num_draft_tokens") == 4
        assert resolution_result(args, "moe_a2a_backend") == "deepep"
        if architecture == ERNIE5_5_MOE_ARCH:
            with (
                get_parallel().override(attn_dp_enabled=True),
                patch(
                    "sglang.srt.speculative.dspark_components.dspark_worker_v2.get_moe_a2a_backend",
                    return_value=SimpleNamespace(is_deepep=lambda: True),
                ),
            ):
                _validate_dp_deepep_draft(
                    Ernie5_5_MoeForCausalLMDSpark.draft_parallel_spec
                )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
