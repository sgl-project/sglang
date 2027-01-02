"""Integration tests for the full prefill CUDA graph backend.

The Qwen3-8B test checks end-to-end accuracy with FlashInfer. The smaller
DeepSeek-Coder-V2-Lite test checks that an MLA radix-prefix hit selects the
OSS FA4 cached-prefix graph variant and matches an eager cold request.
The EAGLE3 test checks that target prefills replay FullCG rather than silently
falling back to eager while speculative decoding remains active.

The attention backend is pinned to flashinfer: plain EXTEND under full
CUDA graph requires the backend's init_forward_metadata_out_graph to
support extend (capture-stable plan state). flashinfer and the
FlashAttention backend (fa4; fa3 untested — needs SM90 hardware)
implement it; the FA4 case is restricted to Blackwell.
"""

import re
import unittest
from types import SimpleNamespace

import requests

from sglang.srt.utils import get_device_sm, kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.mock_model.utils import run_mock_model_bench_server_traffic
from sglang.test.run_eval import run_eval
from sglang.test.server_fixtures.spec_eagle_fixture import Eagle3Base
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

# OSS FA4 coverage requires Blackwell. The PP test uses two GPUs; the other
# tests use one GPU.
register_cuda_ci(est_time=258, stage="extra-b", runner_config="4-gpu-b200")


def _prefill_graph_count(base_url: str) -> float:
    metrics = requests.get(base_url + "/metrics", timeout=30).text
    matches = re.findall(
        r'^sglang:cuda_graph_passes_total\{[^}]*mode="prefill_cuda_graph"[^}]*\}'
        r"\s+([0-9.eE+-]+)$",
        metrics,
        re.MULTILINE,
    )
    return sum(map(float, matches), 0.0)


class TestFullCudaGraphPrefill(CustomTestCase):
    """Integration: Qwen3-8B with --cuda-graph-backend-prefill=full on mgsm_en."""

    @classmethod
    def setUpClass(cls):
        cls.model = "Qwen/Qwen3-8B"
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--cuda-graph-backend-prefill=full",
                "--attention-backend=flashinfer",
            ],
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_gsm8k_accuracy(self):
        args = SimpleNamespace(
            base_url=self.base_url,
            model=self.model,
            eval_name="mgsm_en",
            num_examples=1319,
            num_threads=1024,
        )

        metrics = run_eval(args)
        score = metrics["score"]
        print(f"mgsm_en accuracy with full prefill CUDA graph: {score:.3f}")

        self.assertGreaterEqual(score, 0.80)


class TestFullCudaGraphPipelineParallel(CustomTestCase):
    def test_pp_replays_full_prefill_cuda_graph(self) -> None:
        result = run_mock_model_bench_server_traffic(
            extra_server_args=[
                "--pp-size",
                "2",
                "--attention-backend",
                "flashinfer",
                "--cuda-graph-config",
                '{"prefill":{"backend":"full","bs":[32,64],"max_bs":64,'
                '"full_prefill_max_req":1}}',
            ],
            num_prompts=1,
            random_input_len=47,
            random_output_len=2,
        )
        self.assertRegex(
            result.log_text,
            r"Prefill batch.*cuda graph: True",
            "The PP request did not replay a full prefill CUDA graph.",
        )


class TestFullCudaGraphPrefillWithEagle3(Eagle3Base):
    """EAGLE3 target prefills replay a FullCG captured with full hidden states."""

    spec_steps = 3
    spec_topk = 1
    spec_tokens = 4
    mem_fraction_static = 0.6
    max_running_requests = 1
    chunked_prefill_size = 64
    extra_args = (
        "--enable-metrics",
        "--disable-flashinfer-autotune",
        "--cuda-graph-config",
        (
            '{"decode":{"backend":"full","max_bs":1},'
            '"prefill":{"backend":"full","bs":[16],'
            '"full_prefill_max_req":1}}'
        ),
    )

    def test_eagle_target_prefill_replays_full_cuda_graph(self):
        prompt = (
            "The capital of France is Paris. Write a concise paragraph about "
            "its history, architecture, food, and culture."
        )
        tokenized = requests.post(
            self.base_url + "/tokenize",
            json={"model": self.model, "prompt": prompt, "add_special_tokens": True},
            timeout=30,
        )
        tokenized.raise_for_status()
        input_ids = tokenized.json()["tokens"][:16]
        self.assertEqual(len(input_ids), 16)
        graph_count = _prefill_graph_count(self.base_url)

        response = requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": input_ids,
                "sampling_params": {"max_new_tokens": 32, "temperature": 0},
            },
            timeout=120,
        )
        response.raise_for_status()
        output = response.json()

        self.assertTrue(output["output_ids"])
        self.assertGreater(output["meta_info"]["spec_verify_ct"], 0)
        self.assertGreater(output["meta_info"]["spec_num_proposed_drafts"], 0)
        self.assertEqual(_prefill_graph_count(self.base_url), graph_count + 1)


@unittest.skipIf(get_device_sm() < 100, "Test requires CUDA SM 100 or higher")
class TestFullCudaGraphChunkedPrefix(unittest.TestCase):
    """A radix-cache hit replays the OSS FA4 FullCG prefix variant."""

    @classmethod
    def setUpClass(cls):
        cls.model = "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct"
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--trust-remote-code",
                "--prefill-attention-backend=fa4",
                "--decode-attention-backend=flashinfer",
                "--disable-flashinfer-autotune",
                "--context-length=256",
                "--max-total-tokens=512",
                "--max-running-requests=1",
                "--chunked-prefill-size=256",
                "--skip-server-warmup",
                "--enable-metrics",
                "--cuda-graph-config",
                (
                    '{"decode":{"backend":"disabled"},'
                    '"prefill":{"backend":"full","bs":[32],"max_bs":32,'
                    '"full_prefill_max_req":1,'
                    '"full_prefill_prefix_chunk_tokens":64}}'
                ),
            ],
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def _generate(self, input_ids):
        response = requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": input_ids,
                "sampling_params": {"max_new_tokens": 4, "temperature": 0},
            },
            timeout=120,
        )
        response.raise_for_status()
        return response.json()

    def _prefill_graph_count(self):
        metrics = requests.get(self.base_url + "/metrics", timeout=30).text
        match = re.search(
            r'^sglang:cuda_graph_passes_total\{[^}]*mode="prefill_cuda_graph"[^}]*\}'
            r"\s+([0-9.eE+-]+)$",
            metrics,
            re.MULTILINE,
        )
        return float(match.group(1)) if match else 0.0

    def test_cached_prefix_replays_full_cuda_graph(self):
        prefix = list(range(1000, 1048))
        prompt = prefix + list(range(2000, 2032))

        requests.post(self.base_url + "/flush_cache", timeout=30).raise_for_status()
        cold = self._generate(prompt)

        requests.post(self.base_url + "/flush_cache", timeout=30).raise_for_status()
        self._generate(prefix)
        graph_count = self._prefill_graph_count()
        cached = self._generate(prompt)

        self.assertEqual(cached["meta_info"]["cached_tokens"], len(prefix))
        self.assertEqual(cached["output_ids"], cold["output_ids"])
        self.assertEqual(self._prefill_graph_count(), graph_count + 1)

    def test_cached_prefix_replays_two_64_token_full_cuda_graph_chunks(self):
        prefix = list(range(1000, 1128))
        prompt = prefix + list(range(2000, 2032))

        # The 160-token cold reference fits in one scheduler prefill chunk, so
        # only the 32-token cache-hit suffix is eligible for this FullCG bucket.
        requests.post(self.base_url + "/flush_cache", timeout=30).raise_for_status()
        cold = self._generate(prompt)

        requests.post(self.base_url + "/flush_cache", timeout=30).raise_for_status()
        self._generate(prefix)
        graph_count = self._prefill_graph_count()
        cached = self._generate(prompt)

        self.assertEqual(cached["meta_info"]["cached_tokens"], len(prefix))
        self.assertEqual(cached["output_ids"], cold["output_ids"])
        self.assertEqual(self._prefill_graph_count(), graph_count + 1)


if __name__ == "__main__":
    unittest.main()
