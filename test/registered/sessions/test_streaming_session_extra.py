import json
import threading
import time
import unittest
import uuid

import requests

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.streaming_session_kit import StreamingSessionKitMixin
from sglang.test.server_fixtures.streaming_session_fixture import (
    StreamingSessionServerBase,
)
from sglang.test.test_utils import (
    DEFAULT_DRAFT_MODEL_EAGLE3,
    DEFAULT_TARGET_MODEL_EAGLE3,
)

register_cuda_ci(est_time=556, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=607, suite="extra-a-test-1-gpu-large-amd")


class _StreamedGenerate(threading.Thread):
    """A streamed /generate that keeps its latest meta_info and signals its
    first retraction."""

    def __init__(self, base_url, payload):
        super().__init__(daemon=True)
        self.url = base_url + "/generate"
        self.payload = {**payload, "stream": True}
        self.meta_info = None
        self.retracted = threading.Event()

    def run(self):
        with requests.post(self.url, json=self.payload, stream=True, timeout=300) as r:
            for line in r.iter_lines():
                if not line.startswith(b"data:") or line == b"data: [DONE]":
                    continue
                self.meta_info = json.loads(line[len(b"data:") :])["meta_info"]
                if self.meta_info["num_retractions"] > 0:
                    self.retracted.set()


class TestStreamingSessionRetractMixedChunk(
    StreamingSessionServerBase, StreamingSessionKitMixin
):
    """Retract + --enable-mixed-chunk."""

    extra_args = ["--chunked-prefill-size", "128", "--enable-mixed-chunk"]
    env_overrides = [("SGLANG_TEST_RETRACT", True)]

    def _open_session(self, **params):
        resp = requests.post(
            self.base_url + "/open_session",
            json={"capacity_of_str_len": 50000, "streaming": True, **params},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()

    def _generate(self, session_id, text, max_new_tokens=8):
        return requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": self.tokenizer.encode(text),
                "sampling_params": {"temperature": 0, "max_new_tokens": max_new_tokens},
                "session_params": {"id": session_id, "rid": None},
            },
            timeout=60,
        )

    def _start_retracted_turn(self, session_id, max_new_tokens):
        """Starts a long session turn beside a filler request (retraction keeps
        one running request) and waits until the turn is retracted."""
        filler = _StreamedGenerate(
            self.base_url,
            {
                "rid": uuid.uuid4().hex,
                "input_ids": self.tokenizer.encode("Count from one to ten thousand."),
                "sampling_params": {"max_new_tokens": 8192, "ignore_eos": True},
            },
        )
        turn = _StreamedGenerate(
            self.base_url,
            {
                "rid": uuid.uuid4().hex,
                "input_ids": self.tokenizer.encode(" Continue the story in detail."),
                "sampling_params": {
                    "max_new_tokens": max_new_tokens,
                    "ignore_eos": True,
                },
                "session_params": {"id": session_id, "rid": None},
            },
        )
        filler.start()
        turn.start()
        self.addCleanup(self._abort, filler)
        self.assertTrue(turn.retracted.wait(timeout=60), "the turn was not retracted")
        return turn

    def _abort(self, streamed):
        requests.post(
            self.base_url + "/abort_request", json={"rid": streamed.payload["rid"]}
        )
        streamed.join(timeout=60)

    def test_retracted_turn_stays_in_flight(self):
        """A retracted turn is still the session's turn in flight: the next turn
        is rejected while it runs, and aborting it rolls the session back to
        the turn before it."""
        requests.post(self.base_url + "/flush_cache")
        session_id = self._open_session()
        try:
            resp_1 = self._generate(session_id, "Tell me a story about a wizard.")
            self.assertEqual(resp_1.status_code, 200, resp_1.text)
            meta_1 = resp_1.json()["meta_info"]
            turn_1_total = meta_1["prompt_tokens"] + meta_1["completion_tokens"]

            turn_2 = self._start_retracted_turn(session_id, max_new_tokens=8192)
            resp_3 = self._generate(session_id, " This turn must wait.")
            self.assertIn("already has an active request", resp_3.text)

            self._abort(turn_2)
            self.assertEqual(turn_2.meta_info["finish_reason"]["type"], "abort")

            ids_4 = self.tokenizer.encode(" What happens next?")
            resp_4 = self._generate(session_id, " What happens next?")
            self.assertEqual(resp_4.status_code, 200, resp_4.text)
            meta_4 = resp_4.json()["meta_info"]
            bos = 1 if ids_4[0] == self.tokenizer.bos_token_id else 0
            self.assertEqual(meta_4["prompt_tokens"], turn_1_total + len(ids_4) - bos)
            # Nothing of the aborted turn is reused.
            self.assertLessEqual(meta_4["cached_tokens"], turn_1_total)
        finally:
            requests.post(
                self.base_url + "/close_session", json={"session_id": session_id}
            )
        self.assertEqual(requests.get(self.base_url + "/health").status_code, 200)

    def test_close_waits_for_retracted_turn(self):
        """A session that times out while its turn is retracted closes only
        once the turn finishes."""
        requests.post(self.base_url + "/flush_cache")
        session_id = self._open_session(timeout=1)
        max_new_tokens = 1024
        turn = self._start_retracted_turn(session_id, max_new_tokens=max_new_tokens)
        # Past the timeout and the reaper's one-second interval.
        time.sleep(3)
        self.assertTrue(turn.is_alive(), "the turn ended before the timeout")
        self.assertIn("close was requested", self._generate(session_id, " Next.").text)

        turn.join(timeout=120)
        self.assertEqual(turn.meta_info["finish_reason"]["type"], "length")
        self.assertEqual(turn.meta_info["completion_tokens"], max_new_tokens)
        for _ in range(10):
            if "does not exist" in self._generate(session_id, " Next.").text:
                break
            time.sleep(1)
        else:
            self.fail("the session did not close after its turn finished")
        self.assertEqual(requests.get(self.base_url + "/health").status_code, 200)


class TestStreamingSessionRetractLargePage(
    StreamingSessionServerBase, StreamingSessionKitMixin
):
    """Retract + page=256: exercises page-aligned `_free_tail`. Partial-page
    free would corrupt pages still holding committed tokens."""

    extra_args = ["--chunked-prefill-size", "4096", "--page-size", "256"]
    env_overrides = [("SGLANG_TEST_RETRACT", True)]


# Common EAGLE3 spec args; reused by Eagle/EagleV2/EagleRetractLargePage variants.
_EAGLE3_SPEC_ARGS = [
    "--dtype=float16",
    "--speculative-algorithm",
    "EAGLE3",
    "--speculative-draft-model",
    DEFAULT_DRAFT_MODEL_EAGLE3,
    "--speculative-num-steps",
    "3",
    "--speculative-eagle-topk",
    "1",
    "--speculative-num-draft-tokens",
    "4",
    "--mem-fraction-static",
    "0.7",
]


class TestStreamingSessionEagle(StreamingSessionServerBase, StreamingSessionKitMixin):
    """EAGLE3 spec v2, overlap disabled."""

    model = DEFAULT_TARGET_MODEL_EAGLE3
    extra_args = [
        "--disable-overlap-schedule",
        "--chunked-prefill-size",
        "512",
        *_EAGLE3_SPEC_ARGS,
    ]
    env_overrides = [("SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN", True)]


class TestStreamingSessionEagleV2(StreamingSessionServerBase, StreamingSessionKitMixin):
    """EAGLE3 spec v2 (overlap on)."""

    model = DEFAULT_TARGET_MODEL_EAGLE3
    extra_args = [
        "--chunked-prefill-size",
        "512",
        *_EAGLE3_SPEC_ARGS,
    ]
    env_overrides = [
        ("SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN", True),
    ]


class TestStreamingSessionEagleRetractLargePage(
    StreamingSessionServerBase, StreamingSessionKitMixin
):
    """EAGLE3 spec v2 (overlap disabled) + retract + page=256: max-pressure on
    `_free_tail` (spec tail + retract alloc-commit gap + page alignment)."""

    model = DEFAULT_TARGET_MODEL_EAGLE3
    extra_args = [
        "--disable-overlap-schedule",
        "--chunked-prefill-size",
        "4096",
        *_EAGLE3_SPEC_ARGS,
        "--page-size",
        "256",
    ]
    env_overrides = [
        ("SGLANG_TEST_RETRACT", True),
        ("SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN", True),
    ]


if __name__ == "__main__":
    unittest.main()
