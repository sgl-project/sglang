"""A new model worker continues committed tokens with every optional cache off."""

import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import requests
from transformers import AutoTokenizer

from sglang.srt.session.durable_service import DurableStoreClient
from sglang.srt.session.durable_types import StoreUnavailable
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=220, stage="base-b", runner_config="1-gpu-small")


class DurableReplayFixture(CustomTestCase):
    model = DEFAULT_SMALL_MODEL_NAME_FOR_TEST
    base_url = DEFAULT_URL_FOR_TEST

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.database = cls.root / "facts.db"
        cls.socket_path = cls.root / "ledger.sock"
        cls.start_ledger()
        cls.start_model(cls.writer_args())

    @classmethod
    def writer_args(cls):
        return []

    @classmethod
    def start_ledger(cls):
        cls.ledger_process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "sglang.srt.session.durable_service",
                "--database",
                str(cls.database),
                "--socket",
                str(cls.socket_path),
            ]
        )

        async def ready():
            client = DurableStoreClient(str(cls.socket_path), timeout=1)
            async with asyncio.timeout(15):
                while True:
                    if cls.ledger_process.poll() is not None:
                        raise RuntimeError("Durable ledger exited during startup")
                    try:
                        await client.call("health")
                        return
                    except StoreUnavailable:
                        await asyncio.sleep(0.02)

        asyncio.run(ready())

    @classmethod
    def start_model(cls, extra_args=()):
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--durable-session-store-socket",
                str(cls.socket_path),
                "--durable-session-model-identity",
                "durable-replay-test-model-v1",
                "--durable-session-checkpoint-dir",
                str(cls.root / "artifacts"),
                "--disable-radix-cache",
                "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph",
                "--attention-backend",
                "triton",
                "--context-length",
                "512",
                "--max-total-tokens",
                "1024",
                "--max-running-requests",
                "2",
                "--mem-fraction-static",
                "0.72",
                "--skip-server-warmup",
                *extra_args,
            ],
        )

    @classmethod
    def restart_workers(cls):
        terminate_and_kill_process_tree(cls.process)
        cls.process = None
        terminate_and_kill_process_tree(cls.ledger_process)
        cls.ledger_process = None
        cls.start_ledger()
        cls.start_model()

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process)
        if getattr(cls, "ledger_process", None) is not None:
            terminate_and_kill_process_tree(cls.ledger_process)
        if getattr(cls, "temporary", None) is not None:
            cls.temporary.cleanup()
        super().tearDownClass()

    def post(self, path, payload):
        response = requests.post(self.base_url + path, json=payload, timeout=120)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def history(self, session_id):
        response = requests.get(
            f"{self.base_url}/v1/durable/sessions/{session_id}",
            params={"include_tokens": "true", "include_checkpoints": "true"},
            timeout=30,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()


class TestDurableReplay(DurableReplayFixture):
    def test_committed_turn_replays_after_both_processes_restart(self):
        session = self.post("/v1/durable/sessions", {"session_id": "restart"})
        first_body = {
            "session_id": "restart",
            "incarnation_id": session["key"]["incarnation_id"],
            "turn_id": "t1",
            "idempotency_key": "k1",
            "expected_head_version": 0,
            "input_ids": [7, 42, 100],
            "sampling_params": {
                "temperature": 0,
                "ignore_eos": True,
                "max_new_tokens": 4,
            },
        }
        first = self.post("/v1/durable/generate", first_body)
        self.assertTrue(first["meta_info"]["durable_session"]["durable"])
        self.assertEqual(len(first["output_ids"]), 4)
        self.assertEqual(first["meta_info"]["cached_tokens"], 0)
        expected_history = first_body["input_ids"] + first["output_ids"]
        fork = self.post(
            "/v1/durable/sessions/restart/branches",
            {
                "incarnation_id": first_body["incarnation_id"],
                "branch_id": "fork",
                "source_branch_id": "main",
                "source_commit_id": first["meta_info"]["durable_session"]["commit_id"],
            },
        )
        self.assertEqual(fork["head_version"], 0)
        self.assertEqual(
            requests.post(self.base_url + "/flush_cache", timeout=30).status_code, 200
        )

        self.restart_workers()

        second_body = {
            **first_body,
            "turn_id": "t2",
            "idempotency_key": "k2",
            "expected_head_version": 1,
            "input_ids": [200, 300],
        }
        second = self.post("/v1/durable/generate", second_body)
        expected_input = expected_history + second_body["input_ids"]
        self.assertEqual(second["meta_info"]["prompt_tokens"], len(expected_input))
        self.assertEqual(second["meta_info"]["cached_tokens"], 0)
        receipt = second["meta_info"]["durable_session"]
        self.assertTrue(receipt["durable"])
        self.assertEqual(receipt["head_version"], 2)
        stored = self.history("restart")
        self.assertEqual(stored["token_ids"], expected_input + second["output_ids"])
        self.assertIsNone(stored["head"]["lease_owner"])
        self.assertEqual(stored["published_checkpoints"], [])

        retry = self.post("/v1/durable/generate", first_body)
        self.assertEqual(retry["text"], first["text"])
        self.assertEqual(retry["output_ids"], first["output_ids"])
        self.assertEqual(
            retry["meta_info"]["durable_session"], first["meta_info"]["durable_session"]
        )
        self.post(
            "/v1/durable/sessions/restart/branches/main/close",
            {"incarnation_id": first_body["incarnation_id"]},
        )
        fork_body = {
            **first_body,
            "branch_id": "fork",
            "turn_id": "fork-turn",
            "idempotency_key": "fork-turn",
            "input_ids": second_body["input_ids"],
        }
        fork_result = self.post("/v1/durable/generate", fork_body)
        self.assertEqual(fork_result["meta_info"]["prompt_tokens"], len(expected_input))
        self.assertEqual(fork_result["meta_info"]["cached_tokens"], 0)
        self.assertEqual(fork_result["output_ids"], second["output_ids"])
        self.assertEqual(fork_result["meta_info"]["durable_session"]["head_version"], 1)
        fork_history = requests.get(
            self.base_url + "/v1/durable/sessions/restart",
            params={"branch_id": "fork", "include_tokens": "true"},
            timeout=30,
        )
        self.assertEqual(fork_history.status_code, 200, fork_history.text)
        self.assertEqual(
            fork_history.json()["token_ids"], expected_input + fork_result["output_ids"]
        )
        self.assertEqual(
            requests.post(self.base_url + "/flush_cache", timeout=30).status_code, 200
        )


class TestDurableSpeculativeReplay(DurableReplayFixture):
    # This tokenizer encodes each digit separately, independently of adjacent digits.
    model = "Qwen/Qwen2.5-0.5B"
    cases = (
        (
            "full",
            "Fifty maps are marked here Figure 841531:",
            "777777777777777777",
            "77777",
            3,
        ),
        (
            "partial",
            "Find each new value in section 218392:",
            "778888888888888888",
            "777",
            1,
        ),
        (
            "rejected",
            "Court record files printed code 513947:",
            "788888888888888888",
            "77",
            0,
        ),
        (
            "grammar-stop",
            "The vault access code index 715698:",
            "778912345678912345",
            "778",
            3,
        ),
    )

    @classmethod
    def writer_args(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(cls.model)
        corpus = cls.root / "corpus.jsonl"
        # The first generated digit anchors the three drafts in each corpus entry.
        corpus.write_text(
            "".join(
                json.dumps(prompt + candidate) + "\n"
                for _, prompt, candidate, _, _ in cls.cases
            ),
            encoding="utf-8",
        )
        return [
            "--disable-overlap-schedule",
            "--grammar-backend",
            "xgrammar",
            "--speculative-algorithm",
            "NGRAM",
            "--speculative-num-draft-tokens",
            "4",
            "--speculative-ngram-max-bfs-breadth",
            "1",
            "--speculative-ngram-capacity",
            "200000",
            "--speculative-ngram-external-sam-budget",
            "3",
            "--speculative-ngram-external-corpus-path",
            str(corpus),
        ]

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def test_retained_speculative_tokens_replay_after_restart(self):
        digit, stop_token = self.encode("78")
        sampling = {"temperature": 0, "logit_bias": {str(digit): 100}}
        committed = []
        for session_id, prompt, _, expected, correct_drafts in self.cases:
            with self.subTest(session=session_id):
                session = self.post("/v1/durable/sessions", {"session_id": session_id})
                params = {**sampling, "max_new_tokens": len(expected)}
                if session_id == "grammar-stop":
                    params.update(
                        max_new_tokens=10, regex="7789", stop_token_ids=[stop_token]
                    )
                body = {
                    "session_id": session_id,
                    "incarnation_id": session["key"]["incarnation_id"],
                    "turn_id": "t1",
                    "idempotency_key": "k1",
                    "expected_head_version": 0,
                    "input_ids": self.encode(prompt),
                    "sampling_params": params,
                }
                result = self.post("/v1/durable/generate", body)
                meta = result["meta_info"]
                self.assertEqual(meta["spec_verify_ct"], 1)
                self.assertEqual(meta["spec_num_proposed_drafts"], 3)
                self.assertEqual(meta["spec_num_correct_drafts"], correct_drafts)
                if session_id == "grammar-stop":
                    self.assertEqual(
                        meta["finish_reason"], {"type": "stop", "matched": stop_token}
                    )
                self.assertTrue(meta["durable_session"]["durable"])
                self.assertEqual(result["output_ids"], self.encode(expected))
                tokens = body["input_ids"] + result["output_ids"]
                stored = self.history(session_id)
                self.assertEqual(stored["token_ids"], tokens)
                self.assertEqual(stored["published_checkpoints"], [])
                committed.append((body, result, tokens))

        self.restart_workers()

        continuation = self.encode(" Continue:")
        for body, result, tokens in committed:
            session_id = body["session_id"]
            with self.subTest(session=session_id):
                retry = self.post("/v1/durable/generate", body)
                self.assertEqual(retry["output_ids"], result["output_ids"])
                self.assertEqual(
                    retry["meta_info"]["durable_session"],
                    result["meta_info"]["durable_session"],
                )
                second = self.post(
                    "/v1/durable/generate",
                    {
                        **body,
                        "turn_id": "t2",
                        "idempotency_key": "k2",
                        "expected_head_version": 1,
                        "input_ids": continuation,
                        "sampling_params": {**sampling, "max_new_tokens": 3},
                    },
                )
                expected_input = tokens + continuation
                self.assertEqual(second["output_ids"], [digit] * 3)
                self.assertEqual(second["meta_info"]["cached_tokens"], 0)
                self.assertEqual(
                    second["meta_info"]["prompt_tokens"], len(expected_input)
                )
                stored = self.history(session_id)
                self.assertEqual(stored["head"]["head_version"], 2)
                self.assertEqual(
                    stored["token_ids"], expected_input + second["output_ids"]
                )
                self.assertEqual(stored["published_checkpoints"], [])


if __name__ == "__main__":
    unittest.main()
