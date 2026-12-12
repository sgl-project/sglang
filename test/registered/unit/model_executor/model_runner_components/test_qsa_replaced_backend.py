"""QSA models get their full-attention backend from the model wrapper, so the
configured one is not built (its workspace would never be read)."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.srt.layers.attention import attention_registry
from sglang.srt.model_executor.model_runner_components import (
    attention_backend_setup,
)
from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
    ResolvedAttentionBackendStr,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "gdn, qsa, expected",
    [(None, True, False), (object(), False, False), (object(), True, True)],
)
def test_builds_own_full_attention_backend(gdn, qsa, expected):
    runner = SimpleNamespace(model_config=SimpleNamespace(hf_config=object()))
    with (
        patch.object(attention_registry, "hybrid_gdn_config", return_value=gdn),
        patch("sglang.srt.layers.attention.qsa.config.is_qwen_qsa", return_value=qsa),
    ):
        assert attention_registry.builds_own_full_attention_backend(runner) is expected


def test_backend_the_wrapper_replaces_is_not_built():
    """The DCP target-verify gate still checks the backend that runs verify."""
    runner = SimpleNamespace(is_draft_worker=False)
    qsa_backend = object()
    wrapped_backend = SimpleNamespace(full_attn_backend=qsa_backend)
    wrapper_inputs = []
    verified = []

    def never_built(_runner):
        raise AssertionError("the replaced backend must not be built")

    def wrap(_runner, backend):
        wrapper_inputs.append(backend)
        return wrapped_backend

    for resolved in (
        ResolvedAttentionBackendStr(decode="never-test", prefill="never-test"),
        ResolvedAttentionBackendStr(decode="never-test", prefill="other-test"),
    ):
        with (
            patch.dict(
                attention_backend_setup.ATTENTION_BACKENDS,
                {"never-test": never_built, "other-test": never_built},
            ),
            patch.object(
                attention_backend_setup, "attn_backend_wrapper", side_effect=wrap
            ),
            patch.object(
                attention_backend_setup,
                "builds_own_full_attention_backend",
                return_value=True,
            ),
            patch.object(
                attention_backend_setup,
                "_require_dcp_target_verify",
                side_effect=lambda _runner, backend: verified.append(backend),
            ),
        ):
            result = attention_backend_setup._build_resolved_backend(
                model_runner=runner,
                resolved=resolved,
                init_new_workspace=False,
            )
        assert result is wrapped_backend
    assert wrapper_inputs == [None, None]
    assert verified == [qsa_backend, qsa_backend]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
