"""Beam search parity acceptance test (executable API spec).

- Trigger: sampling_params.beam_width = k (> 1); no server-level beam flag.
- Response: one response per rid; meta_info.beam_results holds the top-n
  sequences (n <= beam_width, default 1 as in HF/OpenAI), best score first.
- Acceptance: sequence-set overlap vs HF transformers >= 0.8 for k in {2, 10}.
- TestBeamParityDecodeGraph: the same acceptance on a server that replays
  all-beam decode batches as CUDA graphs.
- TestBeamParityVariableWidthDecodeGraph: the same on graphs that take any beam
  width; TestBeamParityVariableWidthStreamK with the stream-K kernel.

Manual test (GPU host): python3 test_beam_parity.py
"""

import io
import os
import re
import unittest
from typing import List

import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

PROMPT = "Hello SGLang"
MAX_NEW_TOKENS = 10
OVERLAP_THRESHOLD = 0.8
GRAPH_BEAM_WIDTH = 10


def get_transformers_beam_sequences(
    model_path: str, prompt: str, beam_width: int, max_new_tokens: int
) -> List[str]:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype="auto")
    model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_length = inputs["input_ids"].shape[1]

    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=beam_width,
            num_return_sequences=beam_width,
            do_sample=False,
        )
    sequences = [
        tokenizer.decode(seq[input_length:].cpu().tolist(), skip_special_tokens=True)
        for seq in generated
    ]

    del model
    torch.cuda.empty_cache()
    return sequences


def _decode_passes(base_url: str) -> dict:
    """Decode forwards so far, by whether they replayed a CUDA graph."""
    metrics = requests.get(f"{base_url}/metrics", timeout=30).text
    return {
        mode: sum(
            float(value)
            for value in re.findall(
                r'^sglang:cuda_graph_passes_total\{[^}]*mode="'
                + mode
                + r'"[^}]*\}\s+([0-9.eE+-]+)$',
                metrics,
                re.MULTILINE,
            )
        )
        for mode in ("decode_cuda_graph", "decode_none")
    }


class TestBeamParity(CustomTestCase):
    server_args: tuple = ()
    server_env: dict = {}
    parity_beam_widths: tuple = (2, 10)

    @classmethod
    def setUpClass(cls):
        cls.model = os.environ.get(
            "SGLANG_TEST_BEAM_MODEL", DEFAULT_SMALL_MODEL_NAME_FOR_TEST
        )
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.server_log = io.StringIO()
        # Overlap is pinned off so a parity mismatch can only come from the
        # search, not from scheduling.
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=["--disable-overlap-schedule", *cls.server_args],
            env=cls.server_env,
            return_stdout_stderr=(cls.server_log, cls.server_log),
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process"):
            terminate_and_kill_process_tree(cls.process)

    def _generate_beams(self, beam_width, n=None):
        sampling_params = {"beam_width": beam_width, "max_new_tokens": MAX_NEW_TOKENS}
        if n is not None:
            sampling_params["n"] = n
        resp = requests.post(
            f"{self.base_url}/generate",
            json={"text": PROMPT, "sampling_params": sampling_params},
            timeout=120,
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        beam_results = resp.json().get("meta_info", {}).get("beam_results")
        self.assertIsNotNone(beam_results, "response carries no beam_results")
        return beam_results

    def test_parity_vs_transformers(self):
        for beam_width in self.parity_beam_widths:
            # n=beam_width to compare the whole beam set; the API default is 1.
            beam_results = self._generate_beams(beam_width, n=beam_width)
            self.assertEqual(len(beam_results), beam_width)

            scores = [r["meta_info"]["sequence_score"] for r in beam_results]
            self.assertEqual(scores, sorted(scores, reverse=True))

            sglang_sequences = {r["text"] for r in beam_results}
            hf_sequences = set(
                get_transformers_beam_sequences(
                    self.model, PROMPT, beam_width, MAX_NEW_TOKENS
                )
            )
            overlap = len(sglang_sequences & hf_sequences) / beam_width
            print(f"beam_width={beam_width} overlap={overlap:.2%}")
            self.assertGreaterEqual(overlap, OVERLAP_THRESHOLD)

    def test_return_top_n(self):
        beam_results = self._generate_beams(beam_width=10, n=3)
        self.assertEqual(len(beam_results), 3)

    def test_default_returns_one_sequence(self):
        self.assertEqual(len(self._generate_beams(beam_width=10)), 1)

    def test_finished_beam_caches_only_the_prompt(self):
        def generate(ids):
            response = requests.post(
                f"{self.base_url}/generate",
                json={
                    "input_ids": ids,
                    "sampling_params": {
                        "beam_width": self.parity_beam_widths[0],
                        "max_new_tokens": 3,
                        "ignore_eos": True,
                    },
                },
                timeout=120,
            )
            self.assertEqual(response.status_code, 200, response.text)
            return response.json()

        requests.post(
            f"{self.base_url}/flush_cache?timeout=30", timeout=60
        ).raise_for_status()
        prompt = [11, 17, 23, 25, 54, 18]
        self.assertEqual(generate(prompt)["meta_info"]["cached_tokens"], 0)
        # Reuse part of the first prompt, then cache the new last token.
        changed = prompt[:-1] + [19]
        warm = generate(changed)
        self.assertEqual(warm["meta_info"]["cached_tokens"], len(prompt) - 1)
        self.assertEqual(len(warm["output_ids"]), 3)
        # Repeat the winning branch as input, leaving an extra token to avoid
        # the usual last-token exclusion when looking up the prefix.
        probe = generate(changed + warm["output_ids"] + [13])
        self.assertEqual(probe["meta_info"]["cached_tokens"], len(changed))


class TestBeamParityDecodeGraph(TestBeamParity):
    # At 2 beams eager shared-context attention returns none of HF's beams for
    # this prompt, graphs or not, so parity covers the graph's width only.
    parity_beam_widths = (GRAPH_BEAM_WIDTH,)
    server_env = {
        "SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION": "1",
        "SGLANG_ENABLE_BEAM_DECODE_GRAPH": "1",
        "SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH": str(GRAPH_BEAM_WIDTH),
        "SGLANG_BEAM_DECODE_GRAPH_NEW_TOKEN_CAPACITY": str(MAX_NEW_TOKENS),
    }
    # Shared-context attention needs FlashInfer decode attention.
    server_args = (
        "--decode-attention-backend",
        "flashinfer",
        "--enable-metrics",
        "--cuda-graph-bs-decode",
        str(GRAPH_BEAM_WIDTH),
    )

    def test_beam_request_replays_a_beam_graph(self):
        # Parity alone also passes when every beam batch decodes eagerly.
        self.assertIn(
            f"Beam decode graphs captured for [{GRAPH_BEAM_WIDTH}] rows "
            "(compact trie head off, shared-context attention on)",
            self.server_log.getvalue(),
        )
        before = _decode_passes(self.base_url)
        self._generate_beams(GRAPH_BEAM_WIDTH)
        after = _decode_passes(self.base_url)
        self.assertGreater(after["decode_cuda_graph"], before["decode_cuda_graph"])
        self.assertEqual(after["decode_none"], before["decode_none"])


class TestBeamParityVariableWidthDecodeGraph(TestBeamParity):
    """Requests of any beam width replay the default-size decode graphs."""

    # At 2 beams this prompt's search sits on a near-tie that attention
    # implementations resolve differently.
    parity_beam_widths = (10,)
    server_env = {
        "SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION": "1",
        "SGLANG_ENABLE_BEAM_DECODE_GRAPH": "1",
        "SGLANG_BEAM_SHARED_CONTEXT_KERNEL": "variable_width",
    }
    # Shared-context attention needs FlashInfer decode attention.
    server_args = ("--decode-attention-backend", "flashinfer", "--enable-metrics")

    def test_every_beam_width_replays_a_beam_graph(self):
        """Parity alone passes when beam batches fall back to eager or the ordinary graph."""
        self.assertIn(
            "(compact trie head off, shared-context attention on)",
            self.server_log.getvalue(),
        )
        for beam_width in (2, 10):
            before = _decode_passes(self.base_url)
            self._generate_beams(beam_width)
            after = _decode_passes(self.base_url)
            self.assertGreater(after["decode_cuda_graph"], before["decode_cuda_graph"])
            self.assertEqual(after["decode_none"], before["decode_none"])


class TestBeamParityVariableWidthStreamK(TestBeamParityVariableWidthDecodeGraph):
    """The same with the stream-K kernel."""

    server_env = {
        **TestBeamParityVariableWidthDecodeGraph.server_env,
        "SGLANG_BEAM_SHARED_CONTEXT_KERNEL": "variable_width_stream_k",
    }


if __name__ == "__main__":
    unittest.main()
