"""CPU tests for the offline throughput benchmark."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from sglang.benchmark.offline_throughput import BenchArgs, throughput_test
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestOfflineThroughput(unittest.TestCase):
    def test_skip_warmup_runs_generated_dataset_without_sharegpt(self):
        raw_tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "word": 1}, unk_token="[UNK]"))
        raw_tokenizer.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw_tokenizer, unk_token="[UNK]"
        )
        args = BenchArgs(
            dataset_name="generated-shared-prefix",
            num_prompts=1,
            gsp_num_groups=1,
            gsp_prompts_per_group=1,
            gsp_system_prompt_len=4,
            gsp_question_len=2,
            gsp_output_len=1,
            skip_warmup=True,
        )
        backend = Mock()
        backend.generate.return_value = [{"meta_info": {"completion_tokens": 1}}]
        backend.get_server_info.return_value = {
            "internal_states": [{"last_gen_throughput": 1}]
        }

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch(
                "sglang.benchmark.datasets.generated_shared_prefix.get_gen_prefix_cache_path",
                return_value=Path(tmpdir) / "prompts.pkl",
            ),
            patch("sglang.benchmark.offline_throughput.resolving_view") as view,
            patch("sglang.benchmark.offline_throughput.Engine", return_value=backend),
            patch(
                "sglang.benchmark.offline_throughput.get_tokenizer",
                return_value=tokenizer,
            ),
            patch("sglang.benchmark.offline_throughput.set_ulimit"),
            patch(
                "sglang.benchmark.datasets.random.download_and_cache_hf_file",
                side_effect=AssertionError("skip warmup must not fetch ShareGPT"),
            ),
        ):
            view.return_value.use_ray = False
            result = throughput_test(Mock(), args)

        self.assertEqual(result["successful_requests"], 1)
        backend.generate.assert_called_once()
        backend.shutdown.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
