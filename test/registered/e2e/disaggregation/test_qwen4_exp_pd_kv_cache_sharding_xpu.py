"""Qwen4-Exp PD with KV cache sharding on a CP-TP prefill, on Intel XPU.

The XPU counterpart of test_qwen4_exp_pd_kv_cache_sharding.py. The prefill runs
TP2 with prefill CP2 (CP-TP group sharing) and --enable-kv-cache-sharding, so
each rank stores only the KV pages it owns; the plain-TP2 decode pulls KV pages
from both prefill ranks and its GDN head shard from the rank with the same TP
rank. The model has random weights, so instead of needles HF fp32 scores every
token decode generates: a wrong owner, page id or state peer corrupts decode's
KV or GDN state and moves those logprobs far past bf16 noise.

Requirements: 4 XPUs (prefill TP2 on 0-1, decode TP2 on 2-3) and Mooncake built
with XPU/TENT support (docker/xpu.Dockerfile).
"""

import shutil
import statistics
import tempfile
import unittest

import requests
import torch

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
)
from sglang.test.test_utils import is_in_ci
from sglang.test.xpu.tiny_qwen4_exp import (
    build_tiny_qwen4_exp,
    hf_reference_logprobs,
)

register_xpu_ci(est_time=900, suite="nightly-kernel-main-test-4-gpu-xpu", nightly=True)

_XPU_DEVICE_COUNT = torch.xpu.device_count() if torch.xpu.is_available() else 0
_SKIP_REASON = f"Qwen4-Exp KV sharding PD needs 4 XPUs, found {_XPU_DEVICE_COUNT}"

CP_SIZE = 2
CHUNK_SIZE = 1024
# Token rows per prefill rank; a sharded rank holds every other page.
PREFILL_POOL_TOKENS = 4096
# More KV than one prefill rank's pool: servable only if no rank keeps it all.
LONG_PROMPT_TOKENS = 6000
MAX_NEW_TOKENS = 32
COMMON_ARGS = [
    "--device",
    "xpu",
    "--trust-remote-code",
    "--context-length",
    "8192",
    "--chunked-prefill-size",
    str(CHUNK_SIZE),
    "--cuda-graph-backend-decode",
    "disabled",
]
PREFILL_ARGS = COMMON_ARGS + [
    # The cached-prefix case needs the chunk-boundary GDN states that level 2
    # never publishes.
    "--hybrid-cache-checkpoints-level",
    "3",
    "--attn-cp-size",
    str(CP_SIZE),
    "--enable-prefill-cp",
    "--cp-strategy",
    "zigzag",
    "--enable-kv-cache-sharding",
    "--max-total-tokens",
    str(PREFILL_POOL_TOKENS),
    "--mem-fraction-static",
    "0.5",
]
DECODE_ARGS = COMMON_ARGS + ["--mem-fraction-static", "0.5"]
# Measured on Arc Pro B60 over 32 generated tokens: a correct transfer has a
# median gap to HF fp32 of 0.0017-0.0025 (bf16 noise); prefill rank 1 sending
# none of its KV pages raised it to 0.014-0.020.
MAX_MEDIAN_LOGPROB_DELTA = 0.005


def _prompt_ids(length: int, seed: int) -> list[int]:
    return [100 + (i * 7919 + seed * 104729) % 50000 for i in range(length)]


@unittest.skipUnless(_XPU_DEVICE_COUNT >= 4 or is_in_ci(), _SKIP_REASON)
class TestQwen4ExpPDKVCacheShardingXpu(PDDisaggregationServerBase):
    prefill_tp_size = CP_SIZE
    decode_tp_size = CP_SIZE
    decode_base_gpu_id = CP_SIZE
    use_rdma = False
    extra_prefill_env = {"MC_USE_TENT": "1"}
    extra_decode_env = {"MC_USE_TENT": "1"}
    extra_prefill_args = PREFILL_ARGS
    extra_decode_args = DECODE_ARGS

    @classmethod
    def setUpClass(cls):
        if _XPU_DEVICE_COUNT < 4:
            raise RuntimeError(_SKIP_REASON)
        cls.model_dir = tempfile.mkdtemp(prefix="qwen4-exp-tiny-")
        build_tiny_qwen4_exp(cls.model_dir)
        cls.model = cls.model_dir
        super().setUpClass()
        cls.transfer_backend = ["--disaggregation-transfer-backend", "mooncake"]
        cls.rdma_devices = []
        cls.launch_all()

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        shutil.rmtree(cls.model_dir, ignore_errors=True)

    def _server_info(self, url: str) -> dict:
        response = requests.get(url + "/server_info", timeout=60)
        response.raise_for_status()
        return response.json()

    def _generate(self, input_ids: list[int]) -> dict:
        response = requests.post(
            self.lb_url + "/generate",
            json={
                "input_ids": input_ids,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "ignore_eos": True,
                },
                "return_logprob": True,
            },
            timeout=600,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["meta_info"]

    def _assert_matches_hf(self, prompts: list[list[int]], metas: list[dict]):
        generated = [[t for _, t, _ in m["output_token_logprobs"]] for m in metas]
        reference = hf_reference_logprobs(
            self.model_dir,
            [p + g for p, g in zip(prompts, generated)],
            num_scored=MAX_NEW_TOKENS,
        )
        for prompt, meta, ref in zip(prompts, metas, reference):
            with self.subTest(prompt_tokens=len(prompt)):
                served = [lp for lp, _, _ in meta["output_token_logprobs"]]
                self.assertEqual(len(served), MAX_NEW_TOKENS)
                # Token 0 is sampled on prefill; the rest come from decode's
                # transferred KV and GDN state.
                deltas = [abs(a - b) for a, b in zip(served, ref)]
                # The median: one near-uniform step can carry a bf16 gap of 0.06.
                median = statistics.median(deltas)
                print(f"prompt {len(prompt)}: median |logprob - HF| {median:.4f}")
                self.assertLess(median, MAX_MEDIAN_LOGPROB_DELTA)

    def test_a_topology_and_footprint(self):
        info = self._server_info(self.prefill_url)
        self.assertTrue(info["enable_cp_tp_group_sharing"])
        self.assertTrue(info["enable_kv_cache_sharding"])
        self.assertEqual(info["attn_cp_size"], CP_SIZE)
        # Fail fast: a prefill-side reject reaches the client only through
        # decode's KV-wait timeout.
        self.assertGreater(info["max_req_input_len"], LONG_PROMPT_TOKENS)
        memory = info["internal_states"][0]["memory_usage"]
        self.assertEqual(memory["token_capacity"], PREFILL_POOL_TOKENS)

    def test_b_decode_matches_hf(self):
        # 7 tokens leave one rank without a page: it sends only its GDN shard.
        prompts = [_prompt_ids(n, seed=0) for n in (7, 1000, LONG_PROMPT_TOKENS)]
        metas = []
        for prompt in prompts:
            requests.post(
                self.prefill_url + "/flush_cache", params={"timeout": 30}, timeout=60
            ).raise_for_status()
            metas.append(self._generate(prompt))
            self.assertEqual(metas[-1]["cached_tokens"], 0)
        self._assert_matches_hf(prompts, metas)

    def test_c_cached_prefix_transfers_every_page(self):
        requests.post(
            self.prefill_url + "/flush_cache", params={"timeout": 30}, timeout=60
        ).raise_for_status()
        docs = [_prompt_ids(3000, seed=s) for s in (1, 2)]
        for doc in docs:
            self._generate(doc + _prompt_ids(16, seed=3))
        # The first document again with a new tail: prefill serves most of it
        # from its sharded radix cache, while decode still needs every page,
        # written into pages that held the second document.
        prompt = docs[0] + _prompt_ids(16, seed=4)
        meta = self._generate(prompt)
        self.assertGreaterEqual(meta["cached_tokens"], CHUNK_SIZE)
        self._assert_matches_hf([prompt], [meta])


if __name__ == "__main__":
    unittest.main()
