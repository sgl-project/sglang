"""PD accuracy and per-rank KV footprint with logical-page KV cache sharding.

Each prefill TP rank owns a subset of logical KV pages and stores and sends only
those pages; decode pulls from both prefill ranks. A wrong owner, local page
id, or send position corrupts decode's KV and collapses GSM8K accuracy. A prompt
whose KV is larger than one prefill rank's whole pool can only be served if no
rank keeps a full copy. Mooncake storage persists the prompt across a prefill
restart while the decode worker and router keep running.
"""

import random
import re
import time
import unittest

import requests

from sglang.srt.hf_transformers import get_tokenizer
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
from sglang.test.mooncake_utils import MooncakeTestServices
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
)
from sglang.test.test_utils import (
    DEFAULT_MLA_MODEL_NAME_FOR_TEST,
    get_gpu_count,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=400, stage="extra-b", runner_config="4-gpu-b200")

PAGE_SIZE = 64
# trtllm_mla is the Blackwell MLA backend that supports KV sharding.
COMMON_ARGS = ["--attention-backend", "trtllm_mla", "--page-size", str(PAGE_SIZE)]
# Physical KV rows per prefill rank. 512 logical pages, so GSM8K's prefill
# radix footprint (~243 pages) never forces eviction.
PREFILL_POOL_TOKENS = 16384
# 1.5x one rank's rows, well under the sharded bootstrap limit 2 * 16384 - 3 * 64.
LONG_PROMPT_TOKENS = 24576
# Page p of a fresh prompt is owned by prefill rank p % 2, so these needles sit
# on different ranks. Page 20 ends before the last 16448 tokens; page 341
# starts after token 16448: a 16448-row full copy could not hold both.
NEEDLE_PAGES = {"red": 20, "blue": 341}
FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. "
    "Here we go. There and back again. "
)


def build_needle_prompt(tokenizer, keys: dict[str, int], color: str) -> list[int]:
    """Token ids of LONG_PROMPT_TOKENS; each pass key starts its own page."""
    filler = tokenizer.encode(FILLER, add_special_tokens=False)

    def pad_to(ids: list[int], length: int) -> list[int]:
        while len(ids) < length:
            ids = ids + filler[: length - len(ids)]
        return ids

    ids = tokenizer.encode(
        "There is important info hidden inside a lot of irrelevant text. "
        "Find it and memorize it.\n"
    )
    for name, page in sorted(NEEDLE_PAGES.items(), key=lambda item: item[1]):
        ids = pad_to(ids, page * PAGE_SIZE)
        ids += tokenizer.encode(
            f"The pass key for the {name} door is {keys[name]}. Remember it. ",
            add_special_tokens=False,
        )
    # Prefill samples only the space; decode generates every digit from the KV
    # it received.
    question = tokenizer.encode(
        f"\nWhat is the pass key for the {color} door? "
        f"The pass key for the {color} door is",
        add_special_tokens=False,
    )
    return pad_to(ids, LONG_PROMPT_TOKENS - len(question)) + question


class TestDisaggregationKVCacheSharding(PDDisaggregationServerBase, GSM8KMixin):
    model = DEFAULT_MLA_MODEL_NAME_FOR_TEST
    prefill_tp_size = 2
    decode_tp_size = 2
    decode_base_gpu_id = 2
    # 256-token chunks split each 5-shot prompt, so later chunks read a
    # sharded prefix and every rank sends pages from several chunks.
    extra_prefill_args = COMMON_ARGS + [
        "--enable-kv-cache-sharding",
        "--chunked-prefill-size",
        "256",
        "--max-total-tokens",
        str(PREFILL_POOL_TOKENS),
    ]
    extra_decode_args = COMMON_ARGS
    gsm8k_score_threshold = 0.70

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.launch_all()

    def _server_info(self, url: str) -> dict:
        response = requests.get(url + "/server_info", timeout=60)
        response.raise_for_status()
        return response.json()

    def test_prompt_kv_larger_than_one_rank_pool(self):
        prefill_info = self._server_info(self.prefill_url)
        # Fail fast: a prefill-side reject reaches the client only through
        # decode's 300 s KV-wait timeout.
        self.assertGreater(prefill_info["max_req_input_len"], LONG_PROMPT_TOKENS)
        prefill_mem = prefill_info["internal_states"][0]["memory_usage"]
        decode_mem = self._server_info(self.decode_url)["internal_states"][0][
            "memory_usage"
        ]
        self.assertEqual(prefill_mem["token_capacity"], PREFILL_POOL_TOKENS)
        # kvcache is summed from the pool tensors. Decode's unsharded pool of
        # the same model gives the full KV size per token.
        full_kv_gb_per_token = decode_mem["kvcache"] / decode_mem["token_capacity"]
        prompt_kv_gb = LONG_PROMPT_TOKENS * full_kv_gb_per_token
        print(f"{prompt_kv_gb=:.3f} vs one prefill rank's pool {prefill_mem=}")
        self.assertGreater(prompt_kv_gb, 1.3 * prefill_mem["kvcache"])

        tokenizer = get_tokenizer(self.model)
        rng = random.Random(0)
        for color in NEEDLE_PAGES:
            # New keys per request: a flush does not zero the pools, so a
            # reused key could be answered from stale rows.
            keys = {name: rng.randint(10000, 99999) for name in NEEDLE_PAGES}
            input_ids = build_needle_prompt(tokenizer, keys, color)
            # Start from an empty prefill cache so every page is allocated now.
            requests.post(
                self.prefill_url + "/flush_cache", params={"timeout": 30}, timeout=60
            ).raise_for_status()
            response = requests.post(
                self.lb_url + "/generate",
                json={
                    "input_ids": input_ids,
                    "sampling_params": {"temperature": 0, "max_new_tokens": 8},
                },
                timeout=300,
            )
            self.assertEqual(response.status_code, 200, response.text)
            output = response.json()
            meta_info = output["meta_info"]
            print(f"{color}: {output['text']!r} {meta_info['cached_tokens']=}")
            self.assertEqual(meta_info["prompt_tokens"], LONG_PROMPT_TOKENS)
            self.assertEqual(meta_info["cached_tokens"], 0)
            answer = re.search(r"\d+", output["text"])
            self.assertIsNotNone(answer, output["text"])
            self.assertEqual(answer.group(), str(keys[color]), output["text"])


@unittest.skipUnless(get_gpu_count() >= 4, "Requires four CUDA GPUs")
class TestKVShardMooncakeStorage(PDDisaggregationServerBase):
    """Reload a sharded prompt from Mooncake after restarting its prefill worker."""

    expect_server_exit = True
    model = DEFAULT_MLA_MODEL_NAME_FOR_TEST
    prefill_tp_size = decode_tp_size = 2
    decode_base_gpu_id = 2

    _server_args = COMMON_ARGS + [
        "--context-length",
        "4096",
        "--max-total-tokens",
        "8192",
        "--mem-fraction-static",
        "0.45",
        "--cuda-graph-backend-decode",
        "disabled",
        "--cuda-graph-backend-prefill",
        "disabled",
    ]
    extra_decode_args = _server_args + ["--disable-radix-cache"]
    extra_prefill_args = _server_args + [
        "--enable-kv-cache-sharding",
        "--chunked-prefill-size",
        "2048",
        "--max-prefill-tokens",
        "2048",
        "--enable-hierarchical-cache",
        "--hicache-ratio",
        "2",
        "--hicache-mem-layout",
        "page_first",
        "--hicache-write-policy",
        "write_through",
        "--hicache-storage-prefetch-policy",
        "wait_complete",
        "--hicache-storage-backend",
        "mooncake",
        "--hicache-storage-key-scheme",
        "rank-suffix",
        "--enable-metrics",
    ]

    @classmethod
    def setUpClass(cls):
        storage = MooncakeTestServices(protocol="tcp", store_segment_size=2 << 30)
        cls.addClassCleanup(storage.stop)
        storage.start()
        cls.extra_prefill_env = storage.server_env()
        super().setUpClass()
        cls._servers_stopped = False
        cls.addClassCleanup(cls._stop_servers)
        cls.launch_all()

    @classmethod
    def _stop_servers(cls):
        if not cls._servers_stopped:
            cls._servers_stopped = True
            super().tearDownClass()

    @classmethod
    def tearDownClass(cls):
        cls._stop_servers()

    def _generate(self, text):
        response = requests.post(
            self.lb_url + "/generate",
            json={
                "text": text,
                "sampling_params": {"temperature": 0, "max_new_tokens": 16},
            },
            timeout=180,
        )
        response.raise_for_status()
        return response.json()

    def _backuped_tokens(self):
        response = requests.get(self.prefill_url + "/metrics", timeout=15)
        response.raise_for_status()
        return sum(
            float(line.rsplit(" ", 1)[1])
            for line in response.text.splitlines()
            if line.startswith("sglang:backuped_tokens_total{")
            and 'tp_rank="0"' in line
        )

    def test_storage_reload_after_prefill_restart(self):
        rng = random.Random(0)
        code = str(rng.randrange(100000, 1000000))
        words = (
            "the a quick brown fox jumps over lazy dog and then runs far away".split()
        )
        filler = " ".join(rng.choice(words) for _ in range(1800))
        target = (
            f"The secret code is {code}. Remember it.\n{filler}\n"
            "Question: what is the secret code? Answer: The secret code is"
        )
        backup_before = self._backuped_tokens()
        cold = self._generate(target)
        self.assertIn(code, cold["text"])
        self.assertEqual(cold["meta_info"]["cached_tokens"], 0)

        # TP ranks report the same logical prefix. Wait for one rank's
        # counter to advance by the whole cacheable prompt.
        prompt_tokens = cold["meta_info"]["prompt_tokens"]
        cacheable_tokens = (prompt_tokens - 1) // PAGE_SIZE * PAGE_SIZE
        self.assertGreaterEqual(cacheable_tokens, 1024)
        deadline = time.monotonic() + 120
        while self._backuped_tokens() - backup_before < cacheable_tokens:
            self.assertLess(
                time.monotonic(), deadline, "Mooncake backup did not finish"
            )
            time.sleep(1)

        # Disable the fixture's fail-fast watcher before deliberately stopping
        # its prefill worker. Decode, router, and the storage segment stay up.
        self._fail_fast_stop.set()
        terminate_and_kill_process_tree(self.process_prefill, wait_timeout=60)
        self.__class__.start_prefill()
        self.wait_server_ready(
            self.prefill_url + "/health", process=self.process_prefill
        )
        reloaded = self._generate(target)
        self.assertEqual(reloaded["output_ids"], cold["output_ids"])
        details = reloaded["meta_info"]["cached_tokens_details"]
        self.assertEqual(details["storage"], cacheable_tokens)
        self.assertEqual(details["device"], 0)
        self.assertEqual(details["host"], 0)


if __name__ == "__main__":
    unittest.main()
