"""A peer-only L1 hit must restore the full prefix and preserve greedy decoding."""

import json
import subprocess
import tempfile
import unittest

import numpy as np
import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kl_multiturn_utils import _replay_and_compare_kl
from sglang.test.kl_test_utils import _extract_output_logprobs, _flush_cache
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    CustomTestCase,
    find_available_port,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=165, stage="extra-b", runner_config="2-gpu-gb300")

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PAGE_SIZE = 64
PREFIX_LEN = 4096
OUTPUT_LEN = 32


def _peer_config(directory, urls):
    # FABRIC uses mutually authenticated TCP even for peers on the same host.
    cert = f"{directory}/cert.pem"
    key = f"{directory}/key.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1"]
        + ["-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1"]
        + ["-keyout", key, "-out", cert],
        check=True,
        capture_output=True,
    )
    return {
        "transport": "nvlink_fabric",
        "tls": {"ca": cert, "certificate": cert, "private_key": key},
        "peers": {
            url: [f"127.0.0.1:{find_available_port(35000 + 1000 * i)}"]
            for i, url in enumerate(urls)
        },
    }


class TestSupernodeLinkerParity(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.urls = [
            f"http://127.0.0.1:{find_available_port(p)}" for p in (30000, 31000)
        ]
        peer = _peer_config(directory.name, cls.urls)
        for gpu, url in enumerate(cls.urls):
            config = {
                "model_id": MODEL,
                "domain": "l1-test",
                "prefetch_policy": "wait_complete",
                "peer": {**peer, "worker_url": url},
            }
            process = popen_launch_server(
                MODEL,
                url,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=[
                    "--base-gpu-id",
                    str(gpu),
                    "--page-size",
                    str(PAGE_SIZE),
                    "--max-total-tokens",
                    "6144",
                    "--max-running-requests",
                    "1",
                    "--disable-decode-cuda-graph",
                    "--disable-prefill-cuda-graph",
                    "--enable-cache-report",
                    "--enable-unified-cache-external-linker",
                    "--unified-cache-external-linker-backend",
                    "supernode",
                    "--unified-cache-external-linker-config",
                    json.dumps(config),
                ],
            )
            cls.addClassCleanup(terminate_and_kill_process_tree, process)

    def _generate(self, url, prompt, peer_hint=None):
        payload = {
            "input_ids": prompt,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": OUTPUT_LEN,
                "ignore_eos": True,
            },
            "return_logprob": True,
            "logprob_start_len": -1,
        }
        if peer_hint:
            payload["sampling_params"]["custom_params"] = {"supernode_peer": peer_hint}
        response = requests.post(url + "/generate", json=payload, timeout=90)
        response.raise_for_status()
        result = response.json()
        self.assertEqual(len(result["output_ids"]), OUTPUT_LEN)
        self.assertEqual(len(_extract_output_logprobs(result)), OUTPUT_LEN)
        return result

    def _check_transfer(self, source, target, *, seed, local_prefix=0, peer_hint=None):
        # Keep the last partial page uncached, including the generated continuation.
        prompt = (
            np.random.default_rng(seed).integers(100, 10000, PREFIX_LEN + 16).tolist()
        )
        cold = self._generate(source, prompt)
        self.assertEqual(cold["meta_info"]["cached_tokens"], 0)
        local = self._generate(source, prompt)
        self.assertEqual(
            local["meta_info"]["cached_tokens_details"]["device"], PREFIX_LEN
        )
        if local_prefix:
            partial = self._generate(target, prompt[: local_prefix + 16])
            self.assertEqual(
                partial["meta_info"]["cached_tokens_details"]["storage"], local_prefix
            )
        remote = self._generate(target, prompt, peer_hint=peer_hint)
        # With no fallback linker, only a completed peer read counts as storage.
        meta = remote["meta_info"]
        self.assertEqual(meta["cached_tokens"], PREFIX_LEN)
        self.assertEqual(
            meta["cached_tokens_details"]["storage"], PREFIX_LEN - local_prefix
        )
        self.assertEqual(meta["cached_tokens_details"]["device"], local_prefix)
        self.assertEqual(remote["output_ids"], local["output_ids"])
        actual = _extract_output_logprobs(remote)
        expected = _extract_output_logprobs(local)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0.01)
        print(
            f"{source} -> {target}: {meta['cached_tokens_details']['storage']} peer tokens, "
            f"max logprob diff={np.max(np.abs(np.subtract(actual, expected)))}"
        )
        # Replay the same continuation with logprob_start_len=0 to force
        # recomputation even if either worker still owns this prefix.
        _replay_and_compare_kl(
            base_url=source,
            model_name=MODEL,
            kl_threshold=0.03,
            replay_input_ids=[prompt + remote["output_ids"]],
            output_logprobs=[actual],
            label="supernode peer vs cold prefill",
            sampling_temperature=0,
        )

    def test_bidirectional_peer_hits(self):
        for url in self.urls:
            _flush_cache(url)
        # Two prefixes exceed the pool capacity, forcing slot reuse on reversal.
        a, b = self.urls
        self._check_transfer(a, b, seed=0)
        self._check_transfer(b, a, seed=1, peer_hint=b)

    def test_extend_local_prefix_from_peer(self):
        for url in self.urls:
            _flush_cache(url)
        self._check_transfer(*self.urls, seed=2, local_prefix=1024)


if __name__ == "__main__":
    unittest.main(verbosity=3)
