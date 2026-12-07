"""Algorithm selection must read the same draft revision as model loading."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.srt.arg_groups.speculative_hook import (
    _resolve_speculative_algorithm_alias,
    handle_speculative_decoding,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.mark.parametrize("sidecar", [False, True])
def test_dspark_alias_uses_pinned_draft_revision(tmp_path, sidecar):
    metadata = tmp_path / "dspark_config.json"
    metadata.write_text(
        json.dumps(
            {
                "dspark_bundle_format": "namespaced_safetensors",
                "dspark_bundle_version": 1,
                "dspark_config": {"architectures": ["LingV3ForCausalLMDSparkMLA"]},
            }
        )
    )
    seen = []

    def cached_file(path, filename, *, revision):
        assert (path, filename, revision) == (
            "test/draft",
            "dspark_config.json",
            "release",
        )
        seen.append("sidecar")
        return str(metadata) if sidecar else None

    def get_config(path, *, revision, **kwargs):
        assert (path, revision) == (
            ("test/target", "target-release") if sidecar else ("test/draft", "release")
        )
        seen.append("config")
        return SimpleNamespace(architectures=["BailingMoeV3ForCausalLM"])

    with (
        patch("transformers.utils.cached_file", side_effect=cached_file),
        patch("sglang.srt.hf_transformers.get_config", side_effect=get_config),
    ):
        assert (
            _resolve_speculative_algorithm_alias(
                "DSPARK",
                "test/draft",
                speculative_draft_model_revision="release",
                target_model_path="test/target",
                target_revision="target-release",
            )
            == "DSPARK"
        )
    assert seen == ["sidecar", "config"]


def test_handler_threads_draft_revision_to_alias_resolution():
    args = ServerArgs(
        model_path="dummy",
        speculative_algorithm="DSPARK",
        speculative_draft_model_path="test/draft",
        speculative_draft_model_revision="release",
    )

    class RevisionResolved(Exception):
        pass

    def resolve(*args, speculative_draft_model_revision, **kwargs):
        assert speculative_draft_model_revision == "release"
        raise RevisionResolved

    with patch(
        "sglang.srt.arg_groups.speculative_hook._resolve_speculative_algorithm_alias",
        side_effect=resolve,
    ):
        with pytest.raises(RevisionResolved):
            handle_speculative_decoding(args)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
