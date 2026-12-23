"""End-to-end GPU test for per-request targeted prefix checkpoint hints on a
hybrid GDN model under ``--hybrid-cache-checkpoints-level 2``."""

import unittest

import requests
from transformers import AutoTokenizer

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=140, stage="extra-a", runner_config="1-gpu-small")

MODEL = "Qwen/Qwen3.5-0.8B"
CHECKPOINT_GRID = 64
MAX_SCORE_DELTA = 3.0
SERVER_ARGS = [
    "--random-seed",
    "1",
    "--linear-attn-backend",
    "triton",
    "--mamba-backend",
    "triton",
    "--mamba-radix-cache-strategy",
    "extra_buffer",
    "--hybrid-cache-checkpoints-level",
    "2",
    "--enable-cache-report",
    "--max-mamba-cache-size",
    "16",
    "--max-running-requests",
    "4",
    "--chunked-prefill-size",
    "512",
    "--max-total-tokens",
    "16384",
    "--mem-fraction-static",
    "0.3",
]


def _make_shared_messages(session_id: int, repeats: int = 10) -> list[dict[str, str]]:
    sys_msg = (
        f"You are reviewing Engineering Spec SPEC-{session_id:03d} for cluster "
        f"NodeGroup-{session_id:03d}. Answer briefly and factually."
    )
    body = "\n".join(
        f"[SPEC-{session_id:03d} Sec {i:02d}] Subsystem shard-{session_id:03d}-{i:02d} "
        f"uses a 64 MiB write-ahead log, CRC32C checksums, quorum size 5, "
        f"failover timeout {250 + session_id * 10} ms, and epoch token {1000 + session_id}."
        for i in range(repeats)
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": f"Index SPEC-{session_id:03d}:\n{body}"},
        {
            "role": "assistant",
            "content": f"Indexed SPEC-{session_id:03d} for NodeGroup-{session_id:03d}.",
        },
    ]


class TestMambaTargetedPrefixCheckpoint(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            MODEL,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=SERVER_ARGS,
        )
        cls.tokenizer = AutoTokenizer.from_pretrained(MODEL)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process") and cls.process:
            terminate_and_kill_process_tree(cls.process)

    def _flush_cache(self):
        requests.post(
            self.base_url + "/flush_cache", params={"timeout": 30}, timeout=60
        ).raise_for_status()

    def _chat(self, messages, extra=None, max_tokens=20):
        body = {
            "model": MODEL,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if extra:
            body.update(extra)
        response = requests.post(
            self.base_url + "/v1/chat/completions", json=body, timeout=120
        )
        response.raise_for_status()
        return response.json()

    def _generate(self, body):
        body.setdefault("sampling_params", {}).setdefault("temperature", 0.0)
        response = requests.post(self.base_url + "/generate", json=body, timeout=120)
        response.raise_for_status()
        return response.json()

    def _cached_tokens_openai(self, payload: dict) -> int:
        details = (payload.get("usage") or {}).get("prompt_tokens_details") or {}
        return details.get("cached_tokens") or 0

    def _render_ids(self, messages, *, add_generation_prompt: bool) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _lcp(self, a: list[int], b: list[int]) -> int:
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return n

    def _aligned_message_prefix(self, shared_messages, user_content: str) -> int:
        prefix_ids = self._render_ids(shared_messages, add_generation_prompt=False)
        full_ids = self._render_ids(
            shared_messages + [{"role": "user", "content": user_content}],
            add_generation_prompt=True,
        )
        lcp = self._lcp(prefix_ids, full_ids)
        return (lcp // CHECKPOINT_GRID) * CHECKPOINT_GRID

    def _aligned_common_prefix(
        self, shared_messages, turn_a: str, turn_b: str
    ) -> tuple[int, int]:
        ids_a = self._render_ids(
            shared_messages + [{"role": "user", "content": turn_a}],
            add_generation_prompt=True,
        )
        ids_b = self._render_ids(
            shared_messages + [{"role": "user", "content": turn_b}],
            add_generation_prompt=True,
        )
        lcp = self._lcp(ids_a, ids_b)
        return lcp, (lcp // CHECKPOINT_GRID) * CHECKPOINT_GRID

    def test_chat_message_index_checkpoint_and_accuracy(self):
        shared = _make_shared_messages(0, repeats=12)
        # Keep each volatile final turn > CHECKPOINT_GRID (64 tokens) so
        # level 2's default prompt-end checkpoint always lands past the
        # divergence point regardless of prompt_len % CHECKPOINT_GRID.
        q_a = (
            "Audit request alpha-001 for the storage operations team: review every "
            "replication and durability parameter recorded above, verify the cluster "
            "naming conventions, confirm whether lease-based reads apply to every "
            "shard, and summarize the WAL configuration. Finally, list the quorum "
            "size and WAL size in one short sentence."
        )
        q_b = (
            "Incident triage beta-002 for the on-call reliability engineer: check "
            "the recovery timers and leader-fencing configuration recorded above, "
            "confirm how standby nodes validate incoming epochs during network "
            "partitions, and ignore unrelated compaction figures. Finally, state "
            "the failover timeout and epoch token in one short sentence."
        )
        expected_cached = self._aligned_message_prefix(shared, q_a)
        self.assertGreater(expected_cached, 512)

        msgs_a = shared + [{"role": "user", "content": q_a}]
        msgs_b = shared + [{"role": "user", "content": q_b}]

        self._flush_cache()
        cold_b = self._chat(msgs_b)
        cold_text = cold_b["choices"][0]["message"]["content"]

        # Without a hint, level 2 checkpoints only at prompt end so a divergent
        # final user turn misses the recurrent state.
        self._flush_cache()
        self._chat(msgs_a)
        baseline_b = self._chat(msgs_b)
        self.assertEqual(self._cached_tokens_openai(baseline_b), 0)

        # With cache_checkpoint_message_index=-1, the shared prefix is reusable
        # on the very first divergent follow-up and matches the cold output.
        self._flush_cache()
        self._chat(msgs_a, extra={"cache_checkpoint_message_index": -1})
        targeted_b = self._chat(msgs_b, extra={"cache_checkpoint_message_index": -1})
        self.assertEqual(self._cached_tokens_openai(targeted_b), expected_cached)
        self.assertEqual(targeted_b["choices"][0]["message"]["content"], cold_text)

        # Mutual exclusivity is rejected with HTTP 400.
        bad = requests.post(
            self.base_url + "/v1/chat/completions",
            json={
                "model": MODEL,
                "messages": msgs_a,
                "prefix_checkpoint_len": 128,
                "cache_checkpoint_message_index": -1,
                "max_tokens": 4,
            },
            timeout=60,
        )
        self.assertEqual(bad.status_code, 400)

    def test_generate_and_completions_prefix_checkpoint_len_and_logprob_parity(self):
        shared = _make_shared_messages(1, repeats=12)
        q_a = (
            "Audit request gamma-003 for storage review: check all durability "
            "and consensus settings across every indexed section above, ignore "
            "unrelated timing numbers, and list the WAL segment size for this "
            "cluster in one short sentence."
        )
        q_b = (
            "Incident check delta-004 for failover verification: inspect all "
            "recovery and fencing values across every indexed section above, "
            "ignore unrelated WAL details, and state the failover timeout and "
            "epoch token for this cluster in one short sentence."
        )

        def render_ids(q):
            text = self.tokenizer.apply_chat_template(
                shared + [{"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            return self.tokenizer.encode(text, add_special_tokens=False)

        ids_a = render_ids(q_a)
        ids_b = render_ids(q_b)
        lcp, expected_cached = self._aligned_common_prefix(shared, q_a, q_b)
        self.assertGreater(expected_cached, 512)

        def score_suffix(body):
            res = self._generate(
                {
                    **body,
                    "sampling_params": {"temperature": 0.0, "max_new_tokens": 12},
                    "return_logprob": True,
                    "logprob_start_len": expected_cached,
                }
            )
            logprobs = [
                lp
                for lp, _tok, _txt in res["meta_info"]["input_token_logprobs"]
                if lp is not None
            ]
            return logprobs, res["meta_info"]["cached_tokens"], res["output_ids"]

        self._flush_cache()
        miss_lp, miss_cached, miss_ids = score_suffix({"input_ids": ids_b})
        self.assertEqual(miss_cached, 0)

        self._flush_cache()
        self._generate(
            {
                "input_ids": ids_a,
                "prefix_checkpoint_len": lcp,
                "sampling_params": {"temperature": 0.0, "max_new_tokens": 8},
            }
        )
        hit_lp, hit_cached, hit_ids = score_suffix(
            {"input_ids": ids_b, "prefix_checkpoint_len": lcp}
        )
        self.assertEqual(hit_cached, expected_cached)
        self.assertEqual(hit_ids, miss_ids)
        self.assertEqual(len(hit_lp), len(miss_lp))
        delta = sum(abs(a - b) for a, b in zip(hit_lp, miss_lp))
        self.assertLess(
            delta,
            MAX_SCORE_DELTA,
            f"targeted checkpoint suffix diverged by {delta:.2f} nats",
        )

        # OpenAI /v1/completions forwards prefix_checkpoint_len as well.
        self._flush_cache()
        for prompt_ids in (ids_a, ids_b):
            r = requests.post(
                self.base_url + "/v1/completions",
                json={
                    "model": MODEL,
                    "prompt": prompt_ids,
                    "prefix_checkpoint_len": lcp,
                    "temperature": 0.0,
                    "max_tokens": 8,
                },
                timeout=120,
            )
            r.raise_for_status()
            comp_resp = r.json()
        self.assertEqual(self._cached_tokens_openai(comp_resp), expected_cached)

    def test_bounded_mamba_pool_skips_volatile_tail_across_sessions(self):
        # With --max-mamba-cache-size 16 and extra_buffer, keeping a second
        # volatile-tail state per session would exceed the pool and evict
        # early sessions before Round 2.
        q_a = (
            "Session check alpha: inspect all replication and durability fields "
            "recorded in the indexed engineering specification above, ignore "
            "unrelated recovery numbers, and list the quorum size."
        )
        q_b = (
            "Session check beta: inspect all recovery and fencing fields "
            "recorded in the indexed engineering specification above, ignore "
            "unrelated durability numbers, and state the failover timeout."
        )
        sessions = [_make_shared_messages(10 + i, repeats=10) for i in range(8)]
        expected = [self._aligned_message_prefix(s, q_a) for s in sessions]
        for target in expected:
            self.assertGreater(target, 0)

        self._flush_cache()
        for msgs in sessions:
            self._chat(
                msgs + [{"role": "user", "content": q_a}],
                extra={"cache_checkpoint_message_index": -1},
                max_tokens=8,
            )

        for idx, (msgs, target) in enumerate(zip(sessions, expected)):
            resp = self._chat(
                msgs + [{"role": "user", "content": q_b}],
                extra={"cache_checkpoint_message_index": -1},
                max_tokens=8,
            )
            self.assertEqual(
                self._cached_tokens_openai(resp),
                target,
                f"session {idx} evicted or missed targeted prefix under bounded Mamba pool",
            )


if __name__ == "__main__":
    unittest.main(verbosity=3)
