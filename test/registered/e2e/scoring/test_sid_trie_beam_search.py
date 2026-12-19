"""End-to-end coverage for a model-bundled SID catalog."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file

from sglang.srt.entrypoints.engine import Engine
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="extra-a", runner_config="1-gpu-small")

MODEL = "Qwen/Qwen3-0.6B"
CATALOG = ((50, 52, 54), (50, 53, 55), (51, 52, 54))


class TestSIDTrieBeamSearch(CustomTestCase):
    def test_retrieve_complete_catalog_with_full_vocab_scores(self):
        """Decode valid, unique SIDs and preserve their full-vocabulary scores."""
        snapshot = Path(
            snapshot_download(
                MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt"]
            )
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            config = json.loads((snapshot / "config.json").read_text())
            config["beam_trie_output_head"] = True
            (model_dir / "config.json").write_text(json.dumps(config))
            for path in snapshot.iterdir():
                if path.name != "config.json":
                    (model_dir / path.name).symlink_to(path)
            save_file(
                {
                    "root_token_ids": torch.tensor([0, 1]),
                    "level1_offsets": torch.tensor([0, 2, 3]),
                    "level1_token_ids": torch.tensor([0, 1, 0]),
                    "level2_offsets": torch.tensor([0, 1, 2, 3]),
                    "level2_token_ids": torch.tensor([0, 1, 0]),
                },
                str(model_dir / "trie_output_head.safetensors"),
                metadata={
                    "format_version": "1",
                    "token_start": "50",
                    "codebook_size": "2",
                    "num_codebooks": "3",
                },
            )

            engine = Engine(
                model_path=str(model_dir),
                attention_backend="flashinfer",
                disable_radix_cache=True,
                disable_cuda_graph=True,
                mem_fraction_static=0.2,
                page_size=1,
            )
            try:
                prompt = [1000, 1001, 1002]
                beams = engine.generate(
                    input_ids=prompt,
                    sampling_params={"beam_width": 3, "n": 3, "max_new_tokens": 3},
                )["meta_info"]["beam_results"]

                tokens = [tuple(beam["output_ids"]) for beam in beams]
                self.assertCountEqual(tokens, CATALOG)
                scores = [beam["meta_info"]["sequence_score"] for beam in beams]
                self.assertEqual(scores, sorted(scores, reverse=True))

                # Teacher-force every prefix using ordinary next-token scoring.
                # With width three, the beam can retain every catalog prefix.
                prefixes = [prompt + list(sid[:i]) for sid in tokens for i in range(3)]
                labels = [[token] for sid in tokens for token in sid]
                reference = engine.score(
                    query=[],
                    items=prefixes,
                    label_token_ids=labels,
                    return_token_logprobs=True,
                )
                expected = torch.tensor(reference.token_logprobs).reshape(-1, 3).mean(1)
                torch.testing.assert_close(
                    torch.tensor(scores), expected, atol=0.05, rtol=0
                )
            finally:
                engine.shutdown()


if __name__ == "__main__":
    unittest.main()
