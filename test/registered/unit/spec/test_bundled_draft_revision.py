import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups.overrides import declare_resolution, resolution_result
from sglang.srt.arg_groups.speculative_hook import _handle_dspark, _handle_eagle_family
from sglang.srt.environ import envs
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_MODEL_PATH = "deepseek-ai/DeepSeek-V3"
_DSPARK_MODEL_PATH = "deepseek-ai/DeepSeek-V4-Flash"


def _make_nextn_server_args(*, draft_revision) -> ServerArgs:
    server_args = ServerArgs(model_path="dummy")
    server_args.model_path = _MODEL_PATH
    server_args.revision = "target"
    server_args.device = "cuda"
    server_args.speculative_algorithm = "EAGLE"
    server_args.speculative_draft_model_path = None
    server_args.speculative_draft_model_revision = draft_revision
    server_args.speculative_num_steps = 3
    server_args.speculative_eagle_topk = 1
    server_args.speculative_num_draft_tokens = 4
    server_args._model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["DeepseekV3ForCausalLM"])
    )
    return server_args


def _make_dspark_server_args(*, draft_revision, bundled: bool) -> ServerArgs:
    hf_config = SimpleNamespace(architectures=["DeepseekV4ForCausalLM"])
    if bundled:
        hf_config.dspark_block_size = 5
        hf_config.dspark_markov_rank = 256
        hf_config.dspark_target_layer_ids = [40, 41, 42]
        hf_config.dspark_noise_token_id = 128799
    server_args = ServerArgs(model_path="dummy")
    server_args.model_path = _DSPARK_MODEL_PATH
    server_args.revision = "target"
    server_args.device = "cuda"
    server_args.speculative_algorithm = "DSPARK"
    server_args.speculative_draft_model_path = None
    server_args.speculative_draft_model_revision = draft_revision
    server_args.speculative_dspark_block_size = 5
    server_args._model_config = SimpleNamespace(hf_config=hf_config)
    return server_args


class TestBundledDraftRevision(CustomTestCase):
    def test_nextn_bundled_draft_keeps_an_explicit_draft_revision(self):
        for draft_revision, expected in ((None, "target"), ("draft", "draft")):
            with self.subTest(draft_revision=draft_revision):
                server_args = _make_nextn_server_args(draft_revision=draft_revision)
                _handle_eagle_family(server_args)
                self.assertEqual(
                    resolution_result(server_args, "speculative_draft_model_path"),
                    _MODEL_PATH,
                )
                self.assertEqual(
                    resolution_result(server_args, "speculative_draft_model_revision"),
                    expected,
                )

    def test_mistral_large_4_eagle_requires_a_draft_path(self):
        """Mistral Large 4 bundles only a DSpark head: EAGLE / EAGLE3 without a draft
        path must fail at arg resolution, not load the target as the draft."""
        for algorithm in ("EAGLE", "EAGLE3"):
            for draft_path in (None, "mistralai/ml4-eagle"):
                with self.subTest(algorithm=algorithm, draft_path=draft_path):
                    server_args = _make_nextn_server_args(draft_revision=None)
                    server_args.speculative_algorithm = algorithm
                    server_args.speculative_draft_model_path = draft_path
                    server_args._model_config = SimpleNamespace(
                        hf_config=SimpleNamespace(
                            architectures=["MistralLarge4ForCausalLM"]
                        )
                    )
                    if draft_path is None:
                        with self.assertRaisesRegex(
                            ValueError, "requires --speculative-draft-model-path"
                        ):
                            _handle_eagle_family(server_args)
                    else:
                        _handle_eagle_family(server_args)

    @patch(
        "sglang.srt.arg_groups.speculative_hook.current_platform",
        new_callable=CudaSRTPlatform,
    )
    def test_dspark_bundled_draft_keeps_an_explicit_draft_revision(self, _):
        for draft_revision, expected in ((None, "target"), ("draft", "draft")):
            with self.subTest(draft_revision=draft_revision):
                server_args = _make_dspark_server_args(
                    draft_revision=draft_revision, bundled=True
                )
                _handle_dspark(server_args)
                self.assertEqual(
                    resolution_result(server_args, "speculative_draft_model_revision"),
                    expected,
                )

    @patch(
        "sglang.srt.arg_groups.speculative_hook.current_platform",
        new_callable=CudaSRTPlatform,
    )
    def test_dspark_subfolder_downloads_the_draft_revision(self, _):
        for draft_revision, expected in ((None, "target"), ("draft", "draft")):
            with self.subTest(draft_revision=draft_revision):
                server_args = _make_dspark_server_args(
                    draft_revision=draft_revision, bundled=False
                )
                with (
                    patch("huggingface_hub.hf_hub_download"),
                    patch(
                        "huggingface_hub.snapshot_download",
                        side_effect=lambda repo_id, revision, **_: f"/hub/{revision}",
                    ),
                ):
                    _handle_dspark(server_args)
                self.assertEqual(
                    resolution_result(server_args, "speculative_draft_model_path"),
                    f"/hub/{expected}/dspark",
                )

    def test_modelscope_rejects_another_revision_for_a_bundled_draft(self):
        for revision, draft_revision, raises in (
            ("target", "target", False),
            ("target", "draft", True),
            (None, "master", False),
            (None, "draft", True),
        ):
            with self.subTest(revision=revision, draft_revision=draft_revision):
                server_args = _make_nextn_server_args(draft_revision=draft_revision)
                server_args.revision = revision
                declare_resolution(
                    server_args, "_handle_modelscope_paths", model_path="/ms/snapshot"
                )
                with envs.SGLANG_USE_MODELSCOPE.override(True):
                    if raises:
                        with self.assertRaisesRegex(ValueError, "local download"):
                            _handle_eagle_family(server_args)
                    else:
                        _handle_eagle_family(server_args)

    def test_modelscope_check_reads_the_resolution_not_the_disk(self):
        # A cold ModelScope download can create the raw path in the working
        # directory before the check runs.
        with tempfile.TemporaryDirectory() as raw_path:
            server_args = _make_nextn_server_args(draft_revision="draft")
            server_args._raw_input = {"model_path": raw_path}
            declare_resolution(
                server_args, "_handle_modelscope_paths", model_path="/ms/snapshot"
            )
            with (
                envs.SGLANG_USE_MODELSCOPE.override(True),
                self.assertRaisesRegex(ValueError, "local download"),
            ):
                _handle_eagle_family(server_args)

    def test_modelscope_check_ignores_a_later_model_path_change(self):
        server_args = _make_nextn_server_args(draft_revision="draft")
        declare_resolution(
            server_args, "_handle_modelscope_paths", model_path=_MODEL_PATH
        )
        declare_resolution(server_args, "handle_expert_pack", model_path="/meta")
        with envs.SGLANG_USE_MODELSCOPE.override(True):
            _handle_eagle_family(server_args)

    def test_hub_gguf_rejects_another_revision_for_a_bundled_draft(self):
        for draft_revision, raises in (("main", False), ("draft", True)):
            with self.subTest(draft_revision=draft_revision):
                server_args = _make_nextn_server_args(draft_revision=draft_revision)
                server_args.revision = None
                declare_resolution(
                    server_args,
                    "_resolve_hf_gguf_model_path",
                    model_path="/hf/model.gguf",
                )
                declare_resolution(
                    server_args, "handle_expert_pack", model_path="/meta"
                )
                if raises:
                    with self.assertRaisesRegex(ValueError, "local download"):
                        _handle_eagle_family(server_args)
                else:
                    _handle_eagle_family(server_args)


if __name__ == "__main__":
    unittest.main()
