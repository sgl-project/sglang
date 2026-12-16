import asyncio
import logging
import unittest

import aiohttp
import numpy as np
import requests

from sglang.srt.state_capturer.indexer_topk import (
    extract_indexer_topk_from_meta_info,
)
from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=260, stage="extra-b", runner_config="8-gpu-h200")

DEEPSEEK_V32_MODEL_PATH = "deepseek-ai/DeepSeek-V3.2"

# V3.2 config: the expected response shape (mirrors test_return_routed_experts.py).
NUM_INDEXER_LAYERS = 61
INDEX_TOPK = 2048

# index_topk_freq=2 → layers 2,4,6,... reuse layer L-1's topk; exercises the
# forward_mla.py skip_topk capture path.
INDEX_TOPK_FREQ = 2

logger = logging.getLogger(__name__)


class TestReturnIndexerTopk(CustomTestCase):
    """Indexer-topk capture e2e test for DSv3.2 (DSA).

    Single server with `--enable-return-indexer-topk` and `index_topk_freq=2`.
    Validates the native `/generate` endpoint only — OpenAI-protocol surface
    (`SglExt.indexer_topk`) not yet wired up; follow-up PR.

    Per response, validates:
      1. Captured tensor decodes to (seqlen-1, num_indexer_layers, index_topk).
      2. Indices are positional sentinels in [-1, +inf); -1 marks padding.
      3. With freq=2, layers L in {2,4,6,...} byte-equal layer L-1's slot —
         regression-protects the skip_topk capture path in forward_mla.py.
    """

    @classmethod
    def setUpClass(cls):
        cls.other_args = [
            "--trust-remote-code",
            "--tp",
            "8",
            "--attn-dp-size",
            "8",
            "--enable-return-indexer-topk",
            # Cap KV pool so the indexer-topk host buffer (488 KB / token for
            # V3.2) stays bounded; with the default ~600k tokens × 8 procs the
            # pinned allocation runs into TB-scale and OOMs the CI host.
            "--max-total-tokens",
            "32768",
            "--model-loader-extra-config",
            '{"enable_multithread_load": true, "num_threads": 64}',
            "--json-model-override-args",
            f'{{"index_topk_freq": {INDEX_TOPK_FREQ}}}',
        ]
        cls.sampling_args = {"temperature": 0, "max_new_tokens": 16}
        cls.texts = [
            "What is the capital of France?",
            "Solve: 2 + 3 = ?",
        ]
        cls.process = popen_launch_server(
            DEEPSEEK_V32_MODEL_PATH,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=cls.other_args,
            # Keep the short prompts on MHA and exercise sparse capture for the page.
            env={"SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD": "32"},
        )
        try:
            cls.captured = asyncio.run(cls._collect_async())
        except Exception:
            kill_process_tree(cls.process.pid)
            raise

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_indexer_topk_generate(self):
        for topk in self.captured:
            self._check_shape_and_range(topk)
            self._check_skip_topk_equality(topk)

    def test_cached_prefix_rows_come_from_the_request_that_computed_them(self):
        """A radix prefix hit skips the indexer for the cached tokens, so their
        rows are the ones the earlier request captured."""
        # V3.2 on H200 reuses complete 64-token pages.
        prefix = list(range(1000, 1064))
        first, _ = self._generate_on_dp_rank_0(prefix + [2000])
        second_prompt = prefix + [3000, 3001]
        second, cached_tokens = self._generate_on_dp_rank_0(second_prompt)

        self.assertEqual(cached_tokens, len(prefix))
        np.testing.assert_array_equal(second[:cached_tokens], first[:cached_tokens])
        # Each short row contains every visible key once, including the new suffix.
        valid = (second[: len(second_prompt)] >= 0).sum(axis=-1)
        expected = np.arange(1, len(second_prompt) + 1)[:, None]
        np.testing.assert_array_equal(valid, np.broadcast_to(expected, valid.shape))
        self._check_shape_and_range(second)
        self._check_skip_topk_equality(second)

    def _generate_on_dp_rank_0(self, input_ids: list[int]):
        # Each DP rank keeps its own radix cache.
        res = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/generate",
            json={
                "input_ids": input_ids,
                "sampling_params": self.sampling_args,
                "return_indexer_topk": True,
                "routed_dp_rank": 0,
            },
        ).json()
        topk = extract_indexer_topk_from_meta_info(res).reshape(
            -1, NUM_INDEXER_LAYERS, INDEX_TOPK
        )
        return topk, res["meta_info"]["cached_tokens"]

    def _check_shape_and_range(self, topk: np.ndarray):
        self.assertEqual(topk.ndim, 3)
        seqlen_minus_1, num_layers, topk_size = topk.shape
        self.assertGreater(seqlen_minus_1, 0)
        self.assertEqual(num_layers, NUM_INDEXER_LAYERS)
        self.assertEqual(topk_size, INDEX_TOPK)
        # Indices are token positions; valid values are >= -1 (-1 = padding sentinel).
        self.assertTrue((topk >= -1).all(), f"min index {topk.min()} < -1")

    def _check_skip_topk_equality(self, topk: np.ndarray):
        """Layers L in {2, 4, 6, ...} must byte-equal layer L-1 with freq=2.

        With `skip_topk = max(layer_id - 1, 0) % freq != 0`, freq=2 yields
        skip=True for L >= 2 with L-1 odd → L even (>= 2). The forward_mla.py
        skip-path mirrors prev_topk_indices into layer L's slot.
        """
        for L in range(2, NUM_INDEXER_LAYERS, 2):
            np.testing.assert_array_equal(
                topk[:, L, :],
                topk[:, L - 1, :],
                err_msg=f"layer {L} should reuse layer {L - 1}'s topk (skip_topk path)",
            )

    @classmethod
    async def _collect_async(cls):
        async with aiohttp.ClientSession() as session:
            tasks = [
                asyncio.create_task(
                    make_request(
                        session,
                        f"{DEFAULT_URL_FOR_TEST}/generate",
                        {
                            "text": text,
                            "sampling_params": cls.sampling_args,
                            "return_indexer_topk": True,
                        },
                    )
                )
                for text in cls.texts
            ]
            http_results = await asyncio.gather(*tasks)
            # Reshape raw int32 bytes into (seqlen-1, num_indexer_layers, index_topk)
            # with the response's own layer count, which _check_shape_and_range verifies.
            return [
                extract_indexer_topk_from_meta_info(res).reshape(
                    -1, res["meta_info"]["indexer_topk_num_layers"], INDEX_TOPK
                )
                for res in http_results
            ]


async def make_request(session, url, payload):
    async with session.post(url=url, json=payload) as response:
        return await response.json()


if __name__ == "__main__":
    unittest.main()
