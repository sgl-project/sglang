# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import pytest

from sglang.srt.arg_groups import model_hook
from sglang.srt.platforms.interface import PlatformEnum, SRTPlatform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


class ExternalPlatform(SRTPlatform):
    _enum = PlatformEnum.OOT

    def supports_gpt_oss_attention_backend(self, backend):
        return backend == "external-test"


@pytest.mark.parametrize("decode_backend", ["external-test", "triton", "unsupported"])
def test_gpt_oss_checks_both_resolved_attention_backends(monkeypatch, decode_backend):
    monkeypatch.setattr(model_hook, "current_platform", ExternalPlatform())
    monkeypatch.setattr(model_hook, "is_mps", lambda: False)
    monkeypatch.setattr(model_hook, "is_nemotron_decision", lambda _: False)
    monkeypatch.setattr(model_hook, "handle_mamba_radix_cache", lambda *_: None)
    monkeypatch.setattr(model_hook, "run_post_process_pass", lambda *_: None)
    monkeypatch.setattr(
        model_hook,
        "model_config_of",
        lambda _: SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["GptOssForCausalLM"]),
            decision_config=None,
        ),
    )
    args = ServerArgs(
        model_path="dummy",
        prefill_attention_backend="external-test",
        decode_attention_backend=decode_backend,
    )
    if decode_backend == "unsupported":
        with pytest.raises(AssertionError, match="Decode: unsupported"):
            model_hook.handle_model_specific_adjustments(args)
    else:
        model_hook.handle_model_specific_adjustments(args)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
