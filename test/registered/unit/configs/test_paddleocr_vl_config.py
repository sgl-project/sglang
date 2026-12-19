import json
import tempfile
import unittest
from pathlib import Path

from sglang.srt.hf_transformers import get_config
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# Shrunk PaddleOCR-VL config.json. Like the published checkpoints, the text
# params sit at the root (flat) and only the vision tower is nested.
_PADDLEOCR_VL_CONFIG = {
    "architectures": ["PaddleOCRVLForConditionalGeneration"],
    "model_type": "paddleocr_vl",
    "head_dim": 16,
    "hidden_act": "silu",
    "hidden_size": 64,
    "image_token_id": 100295,
    "intermediate_size": 128,
    "max_position_embeddings": 4096,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-05,
    "rope_scaling": {"mrope_section": [2, 3, 3], "rope_type": "default"},
    "rope_theta": 500000,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "use_bias": False,
    "video_token_id": 101307,
    "vision_config": {
        "model_type": "paddleocr_vl",
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 32,
        "image_size": 56,
        "intermediate_size": 64,
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "patch_size": 14,
        "spatial_merge_size": 2,
    },
    "vision_end_token_id": 101306,
    "vision_start_token_id": 101305,
    "vocab_size": 1024,
}


class TestPaddleOCRVLTieWordEmbeddings(CustomTestCase):
    def _load(self, tie_word_embeddings):
        raw = dict(_PADDLEOCR_VL_CONFIG, tie_word_embeddings=tie_word_embeddings)
        with tempfile.TemporaryDirectory() as model_dir:
            (Path(model_dir) / "config.json").write_text(json.dumps(raw))
            return get_config(
                model_dir,
                trust_remote_code=False,
                model_config_parser="hf",
                local_files_only=True,
            )

    def test_untied_checkpoint_keeps_its_lm_head(self):
        config = self._load(tie_word_embeddings=False)
        self.assertFalse(config.tie_word_embeddings)
        self.assertFalse(config.get_text_config().tie_word_embeddings)

    def test_tied_checkpoint_stays_tied(self):
        config = self._load(tie_word_embeddings=True)
        self.assertTrue(config.tie_word_embeddings)
        self.assertTrue(config.get_text_config().tie_word_embeddings)


if __name__ == "__main__":
    unittest.main()
