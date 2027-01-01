# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import httpx
import requests
from huggingface_hub.errors import (
    GatedRepoError,
    RemoteEntryNotFoundError,
)

from sglang.cli.utils import (
    get_git_commit_hash,
    get_is_diffusion_model,
    get_model_path,
    get_pipeline_class_name,
    try_get_model_path,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


def _hub_error(error_type, status_code):
    request = httpx.Request("GET", "https://huggingface.co/test/model")
    response = httpx.Response(status_code, request=request)
    return error_type("test error", response=response)


class TestDiffusionModelDetection(CustomTestCase):
    def setUp(self):
        super().setUp()
        for target in (
            "sglang.cli.utils._is_diffusion_model_from_registry",
            "sglang.cli.utils._is_overlay_diffusion_model",
            "sglang.cli.utils.os.path.isdir",
        ):
            patcher = patch(target, return_value=False)
            patcher.start()
            self.addCleanup(patcher.stop)

        modelscope_patcher = patch(
            "sglang.cli.utils.envs.SGLANG_USE_MODELSCOPE.get", return_value=False
        )
        modelscope_patcher.start()
        self.addCleanup(modelscope_patcher.stop)

    def test_remote_modular_index(self):
        from modelscope.hub.errors import NotExistError

        repo = "test/modular-pipeline"
        # ModelScope's compatibility client wraps its missing-file error.
        missing = requests.HTTPError("file not found")
        missing.__cause__ = NotExistError("file not found")
        hubs = (
            (
                False,
                "huggingface_hub.hf_hub_download",
                _hub_error(RemoteEntryNotFoundError, 404),
            ),
            (True, "modelscope.model_file_download", missing),
        )
        with tempfile.TemporaryDirectory() as tmp:
            index = Path(tmp) / "modular_model_index.json"
            index.write_text('{"_diffusers_version": "0.39.0"}')
            for use_modelscope, target, error in hubs:
                with (
                    self.subTest(target=target),
                    patch(
                        "sglang.cli.utils.envs.SGLANG_USE_MODELSCOPE.get",
                        return_value=use_modelscope,
                    ),
                    patch(target, side_effect=[error, str(index)]) as download,
                ):
                    self.assertTrue(get_is_diffusion_model(repo))
                    self.assertEqual(
                        download.call_args_list,
                        [call(repo, "model_index.json"), call(repo, index.name)],
                    )

    @patch("huggingface_hub.HfApi")
    @patch("huggingface_hub.hf_hub_download")
    def test_gated_diffusion_repo_uses_metadata_fallback(
        self, mock_download, mock_hf_api
    ):
        mock_download.side_effect = _hub_error(GatedRepoError, 401)
        mock_hf_api.return_value.model_info.return_value = SimpleNamespace(
            library_name="diffusers"
        )

        self.assertTrue(get_is_diffusion_model("test/gated-diffusion-model"))
        mock_hf_api.return_value.model_info.assert_called_once()


class TestModelPathConfigFallback(CustomTestCase):
    def _write_config(self, suffix, content):
        with tempfile.NamedTemporaryFile(
            "w", suffix=suffix, delete=False
        ) as config_file:
            config_file.write(content)
            config_path = config_file.name
        self.addCleanup(os.unlink, config_path)
        return config_path

    def test_model_path_from_json_config(self):
        config_path = self._write_config(
            ".json", json.dumps({"model_path": "json-model"})
        )

        self.assertEqual(try_get_model_path(["--config", config_path]), "json-model")
        self.assertEqual(get_model_path(["--config", config_path]), "json-model")

    def test_model_path_from_yaml_config_equals_form(self):
        config_path = self._write_config(
            ".yaml", "model_path: yaml-model\nprompt: hello\n"
        )

        self.assertEqual(try_get_model_path([f"--config={config_path}"]), "yaml-model")

    def test_explicit_model_path_overrides_config(self):
        config_path = self._write_config(
            ".json", json.dumps({"model_path": "config-model"})
        )

        self.assertEqual(
            try_get_model_path(["--config", config_path, "--model-path", "cli-model"]),
            "cli-model",
        )
        self.assertEqual(
            try_get_model_path(["--model=cli-model", f"--config={config_path}"]),
            "cli-model",
        )

    def test_malformed_yaml_config_is_ignored(self):
        config_path = self._write_config(".yaml", "model_path: [unterminated\n")

        self.assertIsNone(try_get_model_path(["--config", config_path]))

    def test_unsupported_model_alias_in_config_is_ignored(self):
        config_path = self._write_config(
            ".yaml", "model: Qwen/Qwen-Image\nprompt: hello\n"
        )

        self.assertIsNone(try_get_model_path(["--config", config_path]))

    def test_pipeline_class_name_from_config(self):
        config_path = self._write_config(
            ".json", json.dumps({"pipeline_class_name": "TestPipeline"})
        )

        self.assertEqual(
            get_pipeline_class_name(["--config", config_path]), "TestPipeline"
        )


class TestGitCommitHash(CustomTestCase):
    def test_does_not_report_the_working_directory_repository(self):
        """`sglang version` must not print the HEAD of an unrelated repository the
        shell happens to be in."""
        get_git_commit_hash.cache_clear()
        self.addCleanup(get_git_commit_hash.cache_clear)
        original_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as repo, patch.dict(os.environ):
            os.environ.pop("SGLANG_GIT_COMMIT", None)
            git = ["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t.io"]
            subprocess.run(["git", "init", "-q", repo], check=True)
            subprocess.run(
                [*git, "commit", "-q", "--allow-empty", "-m", "init"], check=True
            )
            unrelated_head = subprocess.check_output(
                [*git, "rev-parse", "HEAD"], text=True
            ).strip()
            os.chdir(repo)
            try:
                self.assertNotEqual(get_git_commit_hash(), unrelated_head)
            finally:
                os.chdir(original_cwd)


if __name__ == "__main__":
    unittest.main()
