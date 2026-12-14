# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import pytest

from sglang.srt.arg_groups import model_hook
from sglang.srt.platforms.interface import (
    PlatformCapabilities,
    PlatformEnum,
    SRTPlatform,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


class ExternalPlatform(SRTPlatform):
    _enum = PlatformEnum.OOT


@pytest.mark.parametrize(
    "declared_backends,prefill_backend,decode_backend,rejected_backend",
    [
        ({"external-test"}, "external-test", "external-test", None),
        ({"external-test"}, "external-test", "triton", None),
        ({"external-test"}, "external-test", "unsupported", "Decode: unsupported"),
        ({"external-test"}, "unsupported", "external-test", "Prefill: unsupported"),
        (set(), "external-test", "triton", "Prefill: external-test"),
        (set(), "triton", "triton", None),
    ],
)
def test_gpt_oss_checks_both_resolved_attention_backends(
    monkeypatch, declared_backends, prefill_backend, decode_backend, rejected_backend
):
    platform = ExternalPlatform()
    platform.capabilities = PlatformCapabilities(
        gpt_oss_attention_backends=frozenset(declared_backends)
    )
    monkeypatch.setattr(model_hook, "current_platform", platform)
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
        prefill_attention_backend=prefill_backend,
        decode_attention_backend=decode_backend,
    )
    if rejected_backend is not None:
        with pytest.raises(AssertionError, match=rejected_backend):
            model_hook.handle_model_specific_adjustments(args)
    else:
        model_hook.handle_model_specific_adjustments(args)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
