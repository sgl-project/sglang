"""Streaming-session test method mixins.

Pair these with `StreamingSessionServerBase` (from sglang.test.server_fixtures.streaming_session_fixture)
to assemble a concrete test class. Per the sglang fixture/kit split:
the fixture only launches the server; the kit owns the `test_*` methods.

- `StreamingSessionKitMixin`: KV-inheritance + chunked-prefill + abort-recovery
  + concurrent-logprob/stress test methods.
- `AbortLeakReproKitMixin`: single test method for abort-heavy chunked-prefill leak repro.
- `SessionShareHistoryKitMixin`: a session that shares its history on every turn
  (`SessionParams.share_history`) serves other requests exactly.
- `SessionForkKitMixin`: a fork of a session (a negative `SessionParams.offset`)
  answers as the same context sent in full.
"""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from sglang.test.server_fixtures.streaming_session_fixture import (
    LEAK_FILLER,
    _abort_repro_run_all,
    _concurrent_logprob_run,
    _stress_run_all,
)


class StreamingSessionKitMixin:
    """Streaming-session KV-inheritance + retract/abort-recovery suite."""

    # Allowed inherited-cache offsets vs the previous turn's total. The last
    # output token's KV is only computed by a later forward: a turn that ends
    # by length skips that forward, so the next turn prefills the token (-1).
    kv_inherit_offsets = (0, -1)

    def test_kv_cache_inheritance(self, gen_len=12):
        """Each turn's cached_tokens must equal previous turn's prompt+completion
        (modulo kv_inherit_offsets)."""
        chunks = [
            "Let me tell you something about France.",
            "The capital of France is",
            "The population of the city is",
        ]
        chunks_ids = [self.tokenizer.encode(x) for x in chunks]
        for i in range(1, len(chunks_ids)):
            if chunks_ids[i][0] == self.tokenizer.bos_token_id:
                chunks_ids[i] = chunks_ids[i][1:]

        # === Part 1: streaming session — check KV inheritance ===
        requests.post(self.base_url + "/flush_cache")
        session_id = requests.post(
            self.base_url + "/open_session",
            json={"capacity_of_str_len": 1000, "streaming": True},
        ).json()
        rid = None

        prev_kv_len = 0
        for turn_idx, chunk_ids in enumerate(chunks_ids):
            response = requests.post(
                self.base_url + "/generate",
                json={
                    "input_ids": chunk_ids,
                    "session_params": {"id": session_id, "rid": rid},
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": gen_len,
                        "no_stop_trim": True,
                        "skip_special_tokens": False,
                    },
                },
            ).json()
            rid = response["meta_info"]["id"]
            cached = response["meta_info"]["cached_tokens"]
            prompt_tokens = response["meta_info"]["prompt_tokens"]
            completion_tokens = response["meta_info"]["completion_tokens"]

            if turn_idx == 0:
                # Turn 1: cache flushed, no hit.
                self.assertEqual(cached, 0, "Turn 1: clean start, no cache hit")
            else:
                # Turns 2+: cached_tokens reflects KV inherited from previous turn
                # (via inherit_kv_states, not radix tree matching).
                allowed = {prev_kv_len + off for off in self.kv_inherit_offsets}
                self.assertIn(
                    cached,
                    allowed,
                    f"Turn {turn_idx + 1}: inherited {cached} not in {sorted(allowed)}",
                )
            prev_kv_len = prompt_tokens + completion_tokens

        # Close the session.
        ret = requests.post(
            self.base_url + "/close_session",
            json={"session_id": session_id},
        )
        self.assertEqual(ret.status_code, 200)

    def test_leak_logprob_concurrent(self) -> None:
        """Concurrent multi-session × 3 logprob modes (output / input / none),
        watch for KV leak."""
        requests.post(self.base_url + "/flush_cache")
        # Output logprob
        asyncio.run(
            _concurrent_logprob_run(self.base_url, self.tokenizer, return_logprob=True)
        )
        # Input logprob (logprob_start_len=0)
        asyncio.run(
            _concurrent_logprob_run(
                self.base_url,
                self.tokenizer,
                return_logprob=True,
                logprob_start_len=0,
            )
        )
        # No logprob
        asyncio.run(_concurrent_logprob_run(self.base_url, self.tokenizer))
        time.sleep(3)
        assert requests.get(self.base_url + "/health").status_code == 200, (
            "Server unhealthy after concurrent logprob sessions."
        )

    def test_stress_concurrent_sessions(self) -> None:
        """High concurrency streaming + non-streaming with retract pressure;
        scheduler must roll back streaming KV without leaking."""
        requests.post(self.base_url + "/flush_cache")
        asyncio.run(_stress_run_all(self.base_url, self.tokenizer))

        for i in range(3):
            ids = self.tokenizer.encode(f"Post-stress cleanup {i}.")
            requests.post(
                self.base_url + "/generate",
                json={
                    "input_ids": ids,
                    "sampling_params": {"temperature": 0, "max_new_tokens": 4},
                },
            )

        time.sleep(5)
        health = requests.get(self.base_url + "/health")
        self.assertEqual(
            health.status_code,
            200,
            "Server unhealthy after concurrent stress test — "
            "likely a token leak from retract/mixed-chunk + streaming session.",
        )

    def test_nth_mid_abort_recovery(self) -> None:
        """Abort an Nth-turn request mid-decode; session rolls back to last
        successful turn."""
        requests.post(self.base_url + "/flush_cache")

        resp = requests.post(
            self.base_url + "/open_session",
            json={"capacity_of_str_len": 50000, "streaming": True},
        )
        self.assertEqual(resp.status_code, 200)
        session_id = resp.json()

        try:
            # Turn 1: normal generate to create slot.
            ids_1 = self.tokenizer.encode("Tell me a very long story about a wizard.")
            resp_1 = requests.post(
                self.base_url + "/generate",
                json={
                    "input_ids": ids_1,
                    "sampling_params": {"temperature": 0, "max_new_tokens": 16},
                    "session_params": {"id": session_id, "rid": None},
                },
                timeout=30,
            )
            self.assertEqual(resp_1.status_code, 200, resp_1.text)
            data_1 = resp_1.json()
            turn_1_total = (
                data_1["meta_info"]["prompt_tokens"]
                + data_1["meta_info"]["completion_tokens"]
            )

            # Turn 2: long generate, then abort mid-decode.
            ids_2 = self.tokenizer.encode(" Continue the story in great detail.")

            import threading

            result = [None]

            def do_generate():
                r = requests.post(
                    self.base_url + "/generate",
                    json={
                        "input_ids": ids_2,
                        "sampling_params": {
                            "temperature": 0,
                            "max_new_tokens": 4096,
                            "ignore_eos": True,
                        },
                        "session_params": {"id": session_id, "rid": None},
                    },
                    timeout=60,
                )
                result[0] = r

            t = threading.Thread(target=do_generate)
            t.start()
            time.sleep(0.5)
            abort_resp = requests.post(
                self.base_url + "/abort_request",
                json={"rid": "", "abort_all": True},
                timeout=10,
            )
            self.assertEqual(abort_resp.status_code, 200, abort_resp.text)
            t.join(timeout=30)

            self.assertIsNotNone(result[0], "Turn 2 should have returned")
            self.assertEqual(result[0].status_code, 200, result[0].text)
            data_2 = result[0].json()
            self.assertEqual(
                data_2["meta_info"]["finish_reason"]["type"],
                "abort",
                "Turn 2 should be aborted, not finished normally",
            )

            # Turn 3: recovery. Rolls back to turn 1.
            ids_3 = self.tokenizer.encode(" What happens next?")
            for attempt in range(20):
                resp_3 = requests.post(
                    self.base_url + "/generate",
                    json={
                        "input_ids": ids_3,
                        "sampling_params": {"temperature": 0, "max_new_tokens": 8},
                        "session_params": {"id": session_id, "rid": None},
                    },
                    timeout=30,
                )
                if resp_3.status_code == 200:
                    break
                time.sleep(0.5)
            self.assertEqual(resp_3.status_code, 200, resp_3.text)
            data_3 = resp_3.json()
            # prompt_tokens = turn_1_total + append (BOS stripped).
            bos = 1 if ids_3[0] == self.tokenizer.bos_token_id else 0
            expected_prompt_3 = turn_1_total + len(ids_3) - bos
            self.assertEqual(
                data_3["meta_info"]["prompt_tokens"],
                expected_prompt_3,
                "prompt_tokens must equal turn_1_total + append (no stale abort context)",
            )
        finally:
            requests.post(
                self.base_url + "/close_session",
                json={"session_id": session_id},
            )

        health = requests.get(self.base_url + "/health", timeout=10)
        self.assertEqual(health.status_code, 200)

    def test_first_mid_abort_recovery(self) -> None:
        """Abort the very first request mid-decode (no slot yet; ephemeral
        slot is created and nuked). Session must still be usable."""
        requests.post(self.base_url + "/flush_cache")

        resp = requests.post(
            self.base_url + "/open_session",
            json={"capacity_of_str_len": 50000, "streaming": True},
        )
        self.assertEqual(resp.status_code, 200)
        session_id = resp.json()

        try:
            ids_1 = self.tokenizer.encode("Tell me a very long story about a wizard.")

            import threading

            result = [None]

            def do_generate():
                r = requests.post(
                    self.base_url + "/generate",
                    json={
                        "input_ids": ids_1,
                        "sampling_params": {
                            "temperature": 0,
                            "max_new_tokens": 4096,
                            "ignore_eos": True,
                        },
                        "session_params": {"id": session_id, "rid": None},
                    },
                    timeout=60,
                )
                result[0] = r

            t = threading.Thread(target=do_generate)
            t.start()
            time.sleep(0.5)
            abort_resp = requests.post(
                self.base_url + "/abort_request",
                json={"rid": "", "abort_all": True},
                timeout=10,
            )
            self.assertEqual(abort_resp.status_code, 200, abort_resp.text)
            t.join(timeout=30)

            self.assertIsNotNone(result[0], "Turn 1 should have returned")
            self.assertEqual(result[0].status_code, 200, result[0].text)
            data_1 = result[0].json()
            self.assertEqual(
                data_1["meta_info"]["finish_reason"]["type"],
                "abort",
                "Turn 1 should be aborted, not finished normally",
            )

            # Turn 2: recovery. No inherited context (turns empty).
            ids_2 = self.tokenizer.encode("Tell me a short joke.")
            for attempt in range(20):
                resp_2 = requests.post(
                    self.base_url + "/generate",
                    json={
                        "input_ids": ids_2,
                        "sampling_params": {"temperature": 0, "max_new_tokens": 8},
                        "session_params": {"id": session_id, "rid": None},
                    },
                    timeout=30,
                )
                if resp_2.status_code == 200:
                    break
                time.sleep(0.5)
            self.assertEqual(resp_2.status_code, 200, resp_2.text)
            data_2 = resp_2.json()
            self.assertEqual(
                data_2["meta_info"]["prompt_tokens"],
                len(ids_2),
                "prompt_tokens must equal turn 2 input only (no inherited context)",
            )
        finally:
            requests.post(
                self.base_url + "/close_session",
                json={"session_id": session_id},
            )

        health = requests.get(self.base_url + "/health", timeout=10)
        self.assertEqual(health.status_code, 200)

    def test_preabort_recovery(self) -> None:
        """Pre-abort (rejected by create_req) preserves the slot; next turn
        inherits correctly."""
        requests.post(self.base_url + "/flush_cache")

        resp = requests.post(
            self.base_url + "/open_session",
            json={"capacity_of_str_len": 50000, "streaming": True},
        )
        self.assertEqual(resp.status_code, 200)
        session_id = resp.json()

        try:
            # Turn 1: normal generate to create slot.
            ids_1 = self.tokenizer.encode("Tell me a very long story about a wizard.")
            resp_1 = requests.post(
                self.base_url + "/generate",
                json={
                    "input_ids": ids_1,
                    "sampling_params": {"temperature": 0, "max_new_tokens": 16},
                    "session_params": {"id": session_id, "rid": None},
                },
                timeout=30,
            )
            self.assertEqual(resp_1.status_code, 200, resp_1.text)
            data_1 = resp_1.json()
            turn_1_total = (
                data_1["meta_info"]["prompt_tokens"]
                + data_1["meta_info"]["completion_tokens"]
            )

            # Turn 2: pre-aborted via unsupported offset parameter.
            ids_2 = self.tokenizer.encode(" This should be rejected.")
            resp_2 = requests.post(
                self.base_url + "/generate",
                json={
                    "input_ids": ids_2,
                    "sampling_params": {"temperature": 0, "max_new_tokens": 8},
                    "session_params": {
                        "id": session_id,
                        "rid": None,
                        "offset": 1,
                    },
                },
                timeout=30,
            )
            self.assertIn(resp_2.status_code, (200, 400), resp_2.text)

            # Turn 3: normal append. Slot should be intact from turn 1.
            ids_3 = self.tokenizer.encode(" What happens next?")
            resp_3 = requests.post(
                self.base_url + "/generate",
                json={
                    "input_ids": ids_3,
                    "sampling_params": {"temperature": 0, "max_new_tokens": 8},
                    "session_params": {"id": session_id, "rid": None},
                },
                timeout=30,
            )
            self.assertEqual(resp_3.status_code, 200, resp_3.text)
            data_3 = resp_3.json()
            bos = 1 if ids_3[0] == self.tokenizer.bos_token_id else 0
            expected_prompt_3 = turn_1_total + len(ids_3) - bos
            self.assertEqual(
                data_3["meta_info"]["prompt_tokens"],
                expected_prompt_3,
                "prompt_tokens must equal turn_1_total + append (slot preserved)",
            )
        finally:
            requests.post(
                self.base_url + "/close_session",
                json={"session_id": session_id},
            )

        health = requests.get(self.base_url + "/health", timeout=10)
        self.assertEqual(health.status_code, 200)


class AbortLeakReproKitMixin:
    """Abort-heavy chunked-prefill leak repro."""

    def test_abort_heavy_chunked_prefill_does_not_leak(self) -> None:
        requests.post(self.base_url + "/flush_cache")

        asyncio.run(_abort_repro_run_all(self.base_url, self.tokenizer))

        for i in range(3):
            ids = self.tokenizer.encode(f"Post-session cleanup request {i}.")
            response = requests.post(
                self.base_url + "/generate",
                json={
                    "input_ids": ids,
                    "sampling_params": {"temperature": 0, "max_new_tokens": 4},
                },
                timeout=30,
            )
            self.assertEqual(response.status_code, 200, response.text)

        time.sleep(5)
        self.assertIsNone(
            self.process.poll(),
            "Server crashed during abort-heavy streaming session repro.",
        )

        health = requests.get(self.base_url + "/health", timeout=10)
        self.assertEqual(
            health.status_code,
            200,
            "Server unhealthy after abort-heavy streaming session cleanup.",
        )


class SessionShareHistoryKitMixin:
    """A streaming session that sets `SessionParams.share_history` puts its KV into the
    prefix cache on every turn, and another request with its context reuses it.
    On a `--enable-deterministic-inference` server it must also answer as a fresh
    prefill: the same tokens, and logprobs within `SHARED_LOGPROB_ATOL`."""

    # Whether the server is deterministic, so a reused prefix must match.
    exact_answers = True
    # Published KV holds decoded tokens, which a decode step does not compute bit
    # for bit as a prefill does, even deterministically. The stock prefix cache
    # reusing a finished request's decoded KV differs as much: up to 0.12
    # measured (Llama-3.2-1B, triton).
    SHARED_LOGPROB_ATOL = 0.25
    shared_turns = 6

    def _session_generate(
        self, input_ids, max_new_tokens: int = 8, **payload
    ) -> requests.Response:
        return requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": input_ids,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": max_new_tokens,
                },
                "return_logprob": True,
                **payload,
            },
            timeout=120,
        )

    def _open_streaming_session(self) -> str:
        resp = requests.post(
            self.base_url + "/open_session",
            json={"capacity_of_str_len": 100000, "streaming": True},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()

    def _close_session(self, session_id: str) -> None:
        resp = requests.post(
            self.base_url + "/close_session", json={"session_id": session_id}
        )
        self.assertEqual(resp.status_code, 200, resp.text)

    def _turn_ids(self, turn: int) -> list:
        text = f"Turn {turn}: {LEAK_FILLER[turn * 300 : turn * 300 + 1500]}"
        ids = self.tokenizer.encode(text)
        if turn > 0 and ids[0] == self.tokenizer.bos_token_id:
            ids = ids[1:]
        return ids

    def _assert_same_answer(
        self, label: str, expected: dict, actual: dict, atol: float = 0.0
    ) -> None:
        self.assertEqual(actual["output_ids"], expected["output_ids"], label)
        got = [t[0] for t in actual["meta_info"]["output_token_logprobs"]]
        want = [t[0] for t in expected["meta_info"]["output_token_logprobs"]]
        if atol == 0.0:
            self.assertEqual(got, want, label)
            return
        gap = max(abs(a - b) for a, b in zip(got, want))
        self.assertLessEqual(gap, atol, f"{label}: max logprob gap {gap}")

    def test_shared_history_serves_a_request_with_the_same_context(self):
        requests.post(self.base_url + "/flush_cache")
        session_id = self._open_streaming_session()
        context: list = []
        rid = None
        first_turn_len = 0
        for turn in range(self.shared_turns):
            turn_ids = self._turn_ids(turn)
            resp = self._session_generate(
                turn_ids,
                session_params={"id": session_id, "rid": rid, "share_history": True},
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            result = resp.json()
            rid = result["meta_info"]["id"]
            context += turn_ids + result["output_ids"]
            first_turn_len = first_turn_len or len(context)

        # While the session is still open, a sessionless request with its context.
        reused = self._session_generate(context).json()
        scratch = self._session_generate(context, extra_key="from-scratch").json()
        self._close_session(session_id)

        self.assertEqual(scratch["meta_info"]["cached_tokens"], 0)
        # Without share_history only the first prompt would be in the prefix cache.
        self.assertGreater(
            reused["meta_info"]["cached_tokens"], first_turn_len, reused["meta_info"]
        )
        if self.exact_answers:
            self._assert_same_answer(
                "published KV vs from scratch",
                scratch,
                reused,
                atol=self.SHARED_LOGPROB_ATOL,
            )


class SessionForkKitMixin(SessionShareHistoryKitMixin):
    """A request with a negative `SessionParams.offset` forks a streaming session:
    it sends only its own tokens and reads the history before them from the
    session. It must answer as the same context sent in full: exactly, or with
    `share_history` within `SHARED_LOGPROB_ATOL`."""

    def test_fork_answers_as_the_same_context_sent_in_full(self):
        for share_history in (False, True):
            with self.subTest(share_history=share_history):
                self._check_forks(share_history)

    def _check_forks(self, share_history: bool) -> None:
        requests.post(self.base_url + "/flush_cache")
        session_id = self._open_streaming_session()
        suffix = self.tokenizer.encode(" Now answer the question:")
        if suffix[0] == self.tokenizer.bos_token_id:
            suffix = suffix[1:]

        def fork(rid: str, dropped: int) -> dict:
            params = {"id": session_id, "rid": rid, "offset": -dropped}
            resp = self._session_generate(suffix, session_params=params)
            self.assertEqual(resp.status_code, 200, resp.text)
            return resp.json()

        context: list = []
        turns: list = []  # (rid, context length through the turn, output length)
        forks: list = []  # (label, the context the fork stands for, its answer)
        with ThreadPoolExecutor(max_workers=1) as executor:
            for turn in range(self.shared_turns):
                params = {"id": session_id, "rid": turns[-1][0] if turns else None}
                if share_history:
                    params["share_history"] = True
                turn_ids = self._turn_ids(turn)
                # While this turn runs, fork the turn before it.
                racing = None
                if turns:
                    previous_rid, previous_len, _ = turns[-1]
                    racing = (
                        context[: previous_len - 1] + suffix,
                        executor.submit(fork, previous_rid, 1),
                    )
                resp = self._session_generate(turn_ids, session_params=params)
                self.assertEqual(resp.status_code, 200, resp.text)
                result = resp.json()
                if racing is not None:
                    label = f"turn {turn - 1} while turn {turn} ran"
                    forks.append((label, racing[0], racing[1].result()))
                rid = result["meta_info"]["id"]
                output_ids = result["output_ids"]
                context += turn_ids + output_ids
                turns.append((rid, len(context), len(output_ids)))
                # An offset of 0 would append, so a fork drops at least one token.
                for dropped in sorted({1, max(1, len(output_ids) // 2)}):
                    forks.append(
                        (
                            f"turn {turn} minus {dropped} tokens",
                            context[: len(context) - dropped] + suffix,
                            fork(rid, dropped),
                        )
                    )
            early_rid, early_len, _ = turns[1]
            forks.append(
                (
                    "turn 1 after the last",
                    context[: early_len - 1] + suffix,
                    fork(early_rid, 1),
                )
            )

        # Only a known turn, and only its own output, can be forked from.
        last_rid, _, last_output_len = turns[-1]
        for refused in (
            {"id": session_id, "rid": last_rid, "offset": -(last_output_len + 1)},
            {"id": session_id, "rid": "no-such-turn", "offset": -1},
        ):
            resp = self._session_generate(suffix, session_params=refused)
            self.assertEqual(resp.status_code, 400, resp.text)
        self._close_session(session_id)

        for i, (label, full_context, answer) in enumerate(forks):
            self.assertEqual(
                answer["meta_info"]["prompt_tokens"], len(full_context), label
            )
            in_full = self._session_generate(
                full_context, extra_key=f"from-scratch-{i}"
            ).json()
            self.assertEqual(in_full["meta_info"]["cached_tokens"], 0, label)
            # With share_history the fork reads shared KV of decoded tokens.
            atol = self.SHARED_LOGPROB_ATOL if share_history else 0.0
            self._assert_same_answer(label, in_full, answer, atol=atol)

        if share_history:
            # The last turn's fork starts from KV the session shared.
            (last,) = [
                answer
                for label, _, answer in forks
                if label == f"turn {self.shared_turns - 1} minus 1 tokens"
            ]
            self.assertGreater(
                last["meta_info"]["cached_tokens"], turns[1][1], last["meta_info"]
            )
