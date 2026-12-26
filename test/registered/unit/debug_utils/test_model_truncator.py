import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from sglang.srt.debug_utils import model_truncator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestModelTruncator(CustomTestCase):
    def test_copies_assets_from_literal_paths(self):
        """Spaces and glob characters in model paths used to drop tokenizer files."""
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "model [1]"
            target = Path(folder) / "small model"
            source.mkdir()
            (source / "config.json").write_text("{}")
            (source / "model.safetensors.index.json").write_text('{"weight_map": {}}')
            (source / "tokenizer_files").mkdir()
            assets = ["tokenizer.json", "tokenizer_files/vocab.txt", "modeling.py"]
            for name in assets:
                (source / name).write_text(name)
            (source / "unrelated.txt").write_text("extra")

            model_truncator.main(
                Namespace(input=source, output=target, keep_num_layers=1)
            )

            for name in assets:
                self.assertEqual((target / name).read_text(), name)
            self.assertFalse((target / "unrelated.txt").exists())


if __name__ == "__main__":
    unittest.main()
