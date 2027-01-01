"""A peer-only L1 hit must restore the full prefix and preserve greedy decoding."""

import json
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from transformers import AutoTokenizer

from sglang.srt.utils import is_hip
from sglang.srt.utils.cuda_vmm_utils import check_drv
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kl_multiturn_utils import _replay_and_compare_kl
from sglang.test.kl_test_utils import _extract_output_logprobs, _flush_cache
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    CustomTestCase,
    find_available_port,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=525, stage="extra-b", runner_config="8-gpu-b300")
register_amd_ci(est_time=240, suite="base-b-test-2-gpu-large-amd")

PAGE_SIZE = 64
PREFIX_LEN = 4096
# The suffix and generated continuation fit in one uncached page.
SUFFIX_LEN = 16
OUTPUT_LEN = 32


def _supports_nvlink_fabric():
    from cuda.bindings import driver

    check_drv(driver.cuInit(0), "initialize CUDA")
    attr = driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED
    return check_drv(driver.cuDeviceGetAttribute(attr, 0), "query FABRIC support")


def _fabric_peer_config(directory, urls, tp_size):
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
            url: [
                f"127.0.0.1:{find_available_port(35000 + 1000 * (i * tp_size + rank))}"
                for rank in range(tp_size)
            ]
            for i, url in enumerate(urls)
        },
    }


class SupernodeLinkerE2EMixin:
    model: str
    tp_size = 1
    extra_args = ()

    @classmethod
    def _peer_config(cls, directory):
        # Some single-node runners lack IMEX. Select the transport before
        # launch so a failed FABRIC transfer can never retry over IPC.
        if not is_hip() and _supports_nvlink_fabric():
            return _fabric_peer_config(directory, cls.urls, cls.tp_size)
        return {
            "transport": "mori_xgmi" if is_hip() else "nvlink_ipc",
            "peers": {
                url: [f"{directory}/{i}-{rank}.sock" for rank in range(cls.tp_size)]
                for i, url in enumerate(cls.urls)
            },
        }

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.urls = [
            f"http://127.0.0.1:{find_available_port(p)}" for p in (30000, 31000)
        ]
        peer = cls._peer_config(directory.name)
        print(f"Supernode L1 test: {cls.model}, TP{cls.tp_size}, {peer['transport']}")

        def launch(worker):
            url = cls.urls[worker]
            config = {
                "model_id": cls.model,
                "domain": "l1-test",
                "prefetch_policy": "wait_complete",
                "peer": {**peer, "worker_url": url},
            }
            process = popen_launch_server(
                cls.model,
                url,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=[
                    "--base-gpu-id",
                    str(worker * cls.tp_size),
                    "--tp-size",
                    str(cls.tp_size),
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
                    *cls.extra_args,
                ],
            )
            cls.addClassCleanup(terminate_and_kill_process_tree, process)

        with ThreadPoolExecutor(max_workers=len(cls.urls)) as pool:
            list(pool.map(launch, range(len(cls.urls))))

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

    def _prompt(self, seed):
        rng = np.random.default_rng(seed)
        prompt = rng.integers(100, 10000, PREFIX_LEN + SUFFIX_LEN).tolist()
        return prompt, None

    def _check_transfer(self, source, target, *, seed, local_prefix=0, peer_hint=None):
        prompt, answer = self._prompt(seed)
        cold = self._generate(source, prompt)
        self.assertEqual(cold["meta_info"]["cached_tokens"], 0)
        local = self._generate(source, prompt)
        self.assertEqual(
            local["meta_info"]["cached_tokens_details"]["device"], PREFIX_LEN
        )
        if local_prefix:
            partial = self._generate(target, prompt[: local_prefix + SUFFIX_LEN])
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
        if answer is not None:
            self.assertEqual(cold["output_ids"], answer)
            self.assertEqual(remote["output_ids"], answer)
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
            model_name=self.model,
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


class TestSupernodeLinkerE2E(SupernodeLinkerE2EMixin, CustomTestCase):
    model = "Qwen/Qwen3-0.6B"


@unittest.skipIf(is_hip(), "NVFP4 checkpoint")
class TestSupernodeLinkerGLM52E2E(SupernodeLinkerE2EMixin, CustomTestCase):
    # The 4096-token prefix exceeds GLM-5.2's 2048-token indexer top-k.
    model = "nvidia/GLM-5.2-NVFP4"
    tp_size = 4
    extra_args = (
        "--trust-remote-code",
        "--quantization",
        "modelopt_fp4",
        "--moe-runner-backend",
        "flashinfer_trtllm",
        "--disable-flashinfer-autotune",
        "--context-length",
        "6144",
        "--model-loader-extra-config",
        '{"enable_multithread_load": true, "num_threads": 16}',
    )

    def _prompt(self, seed):
        # Arbitrary token IDs can give different greedy answers on repeated
        # local DSA hits. Retrieve an exact answer from the peer-owned pages.
        tokenizer = AutoTokenizer.from_pretrained(self.model, trust_remote_code=True)
        words = (
            "apple bird cloud dog earth fish gold hill ice jump lake moon night ocean "
            "paper queen rain sun tree wave wind red blue silver water yellow orange "
            "green white sea river sky"
        ).split()
        phrase = " ".join(np.random.default_rng(seed).permutation(words))
        answer = tokenizer.encode(phrase, add_special_tokens=False)
        self.assertEqual(len(answer), OUTPUT_LEN)
        text = (
            f"Warehouse {seed} inventory. Memorize the warehouse passphrase.\n"
            "<inventory>\nRepeat the secret warehouse passphrase exactly. "
            "Output only the words separated by spaces."
        )
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        head, tail = chat.split("<inventory>")
        inventory = "".join(
            f"Box {i} holds {i * 3 + seed} parts.\n" for i in range(650)
        )
        rows = tokenizer.encode(inventory, add_special_tokens=False)
        # Past the 1024-token local hit, inside the 4096-token peer prefix.
        rows[2304:2304] = tokenizer.encode(
            f"\nThe secret warehouse passphrase is: {phrase}\n",
            add_special_tokens=False,
        )
        prefix = tokenizer.encode(head, add_special_tokens=False) + rows
        suffix = tokenizer.encode(tail, add_special_tokens=False)
        return prefix[: PREFIX_LEN + SUFFIX_LEN - len(suffix)] + suffix, answer


if __name__ == "__main__":
    unittest.main(verbosity=3)
