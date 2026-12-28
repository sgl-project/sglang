"""Run with SGLANG_TREE_TARGET and SGLANG_TREE_DRAFT set to local checkpoints."""

import os
import unittest
from contextlib import contextmanager


@unittest.skipUnless(
    os.getenv("SGLANG_TREE_TARGET") and os.getenv("SGLANG_TREE_DRAFT"),
    "Set SGLANG_TREE_TARGET and SGLANG_TREE_DRAFT on an Ascend host",
)
class TestMegaTreeServer(unittest.TestCase):
    prompts = [
        "Continue the sequence 1, 2, 3,",
        "Write a short Python function that adds two integers.",
        "Explain why the sky is blue in one sentence.",
        "List five cities in China.",
    ]

    @contextmanager
    def server(self, *, tree, eager):
        from sglang.test.test_utils import (
            DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            DEFAULT_URL_FOR_TEST,
            popen_launch_server,
            terminate_and_kill_process_tree,
        )

        args = [
            "--device",
            "npu",
            "--dtype",
            "bfloat16",
            "--max-running-requests",
            "4",
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            os.environ["SGLANG_TREE_DRAFT"],
            "--disable-prefill-cuda-graph",
            "--enable-metrics",
        ]
        if tree:
            args.extend(["--speculative-dflash-tree-budget", "32"])
        if eager:
            args.append("--disable-decode-cuda-graph")
        else:
            # Three live requests must use the four-request bucket.
            args.extend(["--cuda-graph-bs-decode", "1", "2", "4"])
        process = popen_launch_server(
            os.environ["SGLANG_TREE_TARGET"],
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=args,
        )
        try:
            yield DEFAULT_URL_FOR_TEST
        finally:
            terminate_and_kill_process_tree(process)

    def generate(self, url, indices, sampled=False):
        import requests

        params = [
            dict(
                max_new_tokens=32,
                ignore_eos=True,
                temperature=0.7 if sampled and i % 2 else 0,
                sampling_seed=42 + i,
            )
            for i in indices
        ]
        response = requests.post(
            url + "/generate",
            json={
                "text": [self.prompts[i] for i in indices],
                "sampling_params": params,
            },
            timeout=180,
        )
        response.raise_for_status()
        rows = response.json()
        self.assertEqual(len(rows), len(indices))
        for row in rows:
            self.assertEqual(len(row["output_ids"]), 32)
            self.assertGreater(row["meta_info"]["spec_verify_ct"], 0)
        return {i: row["output_ids"] for i, row in zip(indices, rows)}

    def graph_passes(self, url):
        import requests
        from prometheus_client.parser import text_string_to_metric_families

        response = requests.get(url + "/metrics", timeout=30)
        response.raise_for_status()
        return sum(
            sample.value
            for family in text_string_to_metric_families(response.text)
            for sample in family.samples
            if sample.name == "sglang:cuda_graph_passes_total"
            and sample.labels.get("mode") == "decode_cuda_graph"
        )

    def test_greedy_and_seeded_replay(self):
        import requests

        batches = [[0], [1, 2], [0, 1, 2, 3], [3, 0, 1], [2, 0, 3]]
        with self.server(tree=False, eager=True) as url:
            baseline = [self.generate(url, batch) for batch in batches]
        for eager in (True, False):
            with self.server(tree=True, eager=eager) as url:
                rejected = requests.post(
                    url + "/generate",
                    json={
                        "text": self.prompts[0],
                        "sampling_params": {"temperature": 0},
                        "return_sampling_mask": True,
                    },
                    timeout=30,
                )
                self.assertEqual(rejected.status_code, 400)
                for batch, expected in zip(batches, baseline):
                    with self.subTest(eager=eager, batch=batch):
                        self.assertEqual(self.generate(url, batch), expected)
                before = self.graph_passes(url)
                first = self.generate(url, [0, 1, 3], sampled=True)
                if eager:
                    self.assertEqual(self.graph_passes(url), before)
                else:
                    self.assertGreater(self.graph_passes(url), before)
                reordered = self.generate(url, [3, 0, 1], sampled=True)
                self.assertEqual(first, reordered)


if __name__ == "__main__":
    unittest.main()
