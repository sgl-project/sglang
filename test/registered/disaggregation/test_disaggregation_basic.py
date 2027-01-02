import asyncio
import json
import os
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import aiohttp
import openai
import requests
from transformers import AutoTokenizer

from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.eventually import eventually
from sglang.test.kits.pause_generation_kit import PauseResumeInPlaceMixin
from sglang.test.kits.spec_server_kits import SpecGrammarKit
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
    assert_process_healthy,
)
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import (
    ADMIN_HEADERS_FOR_TEST,
    ADMIN_LAUNCH_ARGS_FOR_TEST,
    DEFAULT_MODEL_NAME_FOR_TEST,
    DEFAULT_TARGET_MODEL_NGRAM,
)

register_cuda_ci(est_time=684, stage="base-b", runner_config="2-gpu-large")


class TestDisaggregationAccuracy(PauseResumeInPlaceMixin, PDDisaggregationServerBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model = DEFAULT_MODEL_NAME_FOR_TEST
        cls.pause_generate_url = cls.lb_url
        cls.pause_target_urls = [cls.prefill_url, cls.decode_url]
        cls.extra_prefill_args = [*ADMIN_LAUNCH_ARGS_FOR_TEST]
        cls.extra_decode_args = [*ADMIN_LAUNCH_ARGS_FOR_TEST]
        cls.launch_all()

    def test_gsm8k(self):
        args = SimpleNamespace(
            base_url=f"http://{self.base_host}:{self.lb_port}",
            eval_name="gsm8k",
            max_tokens=512,
            num_examples=200,
            num_threads=128,
        )
        metrics = run_sgl_eval(args)
        print(f"Evaluation metrics: {metrics}")

        self.assertGreater(metrics["score"], 0.62)

    def test_logprob(self):
        prompt = "The capital of france is "
        response = requests.post(
            self.lb_url + "/generate",
            json={
                "text": prompt,
                "sampling_params": {"temperature": 0},
                "return_logprob": True,
                "return_input_logprob": True,
                "logprob_start_len": 0,
            },
        )

        j = response.json()
        completion_tokens = j["meta_info"]["completion_tokens"]
        input_logprobs = j["meta_info"]["input_token_logprobs"]
        output_logprobs = j["meta_info"]["output_token_logprobs"]

        assert len(output_logprobs) == completion_tokens, (
            f"output_logprobs and completion_tokens should have the same length, but got {len(output_logprobs)} and {completion_tokens}"
        )
        assert len(input_logprobs) > 0, (
            f"input_logprobs should have at least one token, but got {len(input_logprobs)}"
        )

    def test_chat_completion_top_logprobs(self):
        client = openai.Client(api_key="empty", base_url=f"{self.lb_url}/v1")
        response = client.chat.completions.create(
            model="dummy",
            messages=[
                {"role": "system", "content": "You are a helpful AI assistant."},
                {"role": "user", "content": "What is the capital of France?"},
            ],
            temperature=0,
            max_tokens=8,
            logprobs=True,
            top_logprobs=5,
        )

        self.assertIsNotNone(response.choices[0].logprobs)
        content_logprobs = response.choices[0].logprobs.content
        self.assertGreater(len(content_logprobs), 0)

        first_top_logprobs = next(
            (item.top_logprobs for item in content_logprobs if item.top_logprobs),
            None,
        )
        self.assertIsNotNone(first_top_logprobs)
        self.assertEqual(len(first_top_logprobs), 5)
        self.assertIsInstance(first_top_logprobs[0].token, str)
        self.assertIsInstance(first_top_logprobs[0].logprob, float)

    def test_structured_output(self):
        json_schema = json.dumps(
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "pattern": "^[\\w]+$"},
                    "population": {"type": "integer"},
                },
                "required": ["name", "population"],
            }
        )

        # JSON
        response = requests.post(
            f"{self.lb_url}/generate",
            json={
                "text": "Here is the information of the capital of France in the JSON format.\n",
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 64,
                    "json_schema": json_schema,
                },
            },
        )
        output = response.json()["text"]
        # ensure the output is a valid JSON
        json.loads(output)

    def test_prefill_answers_one_token_request_alone(self):
        def generate(url, prompt, max_new_tokens, n=1):
            return requests.post(
                url + "/generate",
                json={
                    "text": prompt,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": max_new_tokens,
                        "n": n,
                    },
                },
                timeout=60,
            )

        # A request for one token that names no decode gets from the prefill
        # server the answer the prefill and decode give through the router.
        prompt = "The capital of France is"
        routed = generate(self.lb_url, prompt, 1).json()
        alone = generate(self.prefill_url, prompt, 1)
        self.assertEqual(alone.status_code, 200, alone.text)
        alone = alone.json()
        self.assertEqual(alone["output_ids"], routed["output_ids"])
        self.assertEqual(
            alone["meta_info"]["finish_reason"], routed["meta_info"]["finish_reason"]
        )

        # Its prompt is cached like any other, unlike a fake-bootstrap probe's.
        unseen = " ".join(["An unseen prompt about cached prefixes."] * 40)
        first = generate(self.prefill_url, unseen, 1).json()["meta_info"]
        again = generate(self.prefill_url, unseen, 1).json()["meta_info"]
        self.assertGreater(again["cached_tokens"], first["cached_tokens"])

        # A request for no token is answered too, with none.
        empty = generate(self.prefill_url, prompt, 0)
        self.assertEqual(empty.status_code, 200, empty.text)
        self.assertEqual(empty.json()["output_ids"], [])

        # Parallel samples first warm the prompt up with such a request.
        samples = generate(self.prefill_url, prompt, 1, n=2)
        self.assertEqual(samples.status_code, 200, samples.text)
        self.assertEqual(
            [sample["output_ids"] for sample in samples.json()],
            [routed["output_ids"]] * 2,
        )

        # Nothing would continue a longer request.
        longer = generate(self.prefill_url, prompt, 2)
        self.assertEqual(longer.status_code, 400, longer.text)

    def test_sampling_mask_without_a_real_handoff(self):
        payload = {
            "text": "The capital of France is",
            "sampling_params": {"temperature": 0, "max_new_tokens": 1},
            "return_sampling_mask": True,
            "return_sampling_logprobs": True,
        }
        response = requests.post(
            self.prefill_url + "/generate", json=payload, timeout=60
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        (sampled_token,) = result["output_ids"]
        self.assertEqual(
            result["meta_info"]["output_sampling_mask_logprobs"],
            [[[0.0, sampled_token]]],
        )
        self.assertEqual(result["meta_info"]["output_token_sampling_logprobs"], [0.0])

        empty = requests.post(
            self.prefill_url + "/generate",
            json={
                **payload,
                "sampling_params": {"temperature": 0, "max_new_tokens": 0},
            },
            timeout=60,
        )
        self.assertEqual(empty.status_code, 200, empty.text)
        result = empty.json()
        self.assertEqual(result["output_ids"], [])
        self.assertEqual(result["meta_info"]["output_sampling_mask_logprobs"], [])
        self.assertEqual(result["meta_info"]["output_token_sampling_logprobs"], [])

        for budget in (0, 1):
            with self.subTest(fake_decode_budget=budget):
                response = requests.post(
                    self.decode_url + "/generate",
                    json={
                        **payload,
                        "sampling_params": {"temperature": 0, "max_new_tokens": budget},
                        "bootstrap_host": FAKE_BOOTSTRAP_HOST,
                        "bootstrap_room": 7,
                    },
                    timeout=60,
                )
                self.assertEqual(response.status_code, 400, response.text)
                self.assertIn("synthesizes its first token", response.text)

    def test_sampling_mask_real_pd_zero_output(self):
        """An internal handoff token must not appear as a sampling row in zero output."""
        for mask in (False, True):
            with self.subTest(mask=mask):
                response = requests.post(
                    self.lb_url + "/generate",
                    json={
                        "text": "The capital of France is",
                        "sampling_params": {"top_p": 0.7, "max_new_tokens": 0},
                        "return_sampling_mask": mask,
                        "return_sampling_logprobs": True,
                    },
                    timeout=60,
                )
                self.assertEqual(response.status_code, 200, response.text)
                data = response.json()
                self.assertEqual(data["output_ids"], [])
                self.assertEqual(data["meta_info"]["completion_tokens"], 0)
                if mask:
                    self.assertEqual(
                        data["meta_info"]["output_sampling_mask_logprobs"], []
                    )
                else:
                    self.assertNotIn("output_sampling_mask_logprobs", data["meta_info"])
                self.assertEqual(
                    data["meta_info"]["output_token_sampling_logprobs"], []
                )

    def test_first_token_finish(self):
        client = openai.Client(api_key="empty", base_url=f"{self.lb_url}/v1")
        tokenizer = AutoTokenizer.from_pretrained(self.model)
        eos_token = tokenizer.eos_token_id
        prompt = "The best programming language for AI is"

        # First token EOS
        res = client.completions.create(
            model="dummy", prompt=prompt, logit_bias={eos_token: 42}
        ).model_dump()
        print(f"{res=}")

        assert res["usage"]["completion_tokens"] == 1, (
            "Expected completion_tokens to be 1 when first token is EOS, "
            f"but got {res['usage']['completion_tokens']}"
        )

        # First token EOS with ignore_eos
        res = client.completions.create(
            model="dummy",
            prompt=prompt,
            logit_bias={eos_token: 42},
            extra_body={"ignore_eos": True},
        ).model_dump()
        print(f"{res=}")

        assert res["usage"]["completion_tokens"] > 1, (
            "Expected completion_tokens to be greater than 1 when ignore_eos is True, "
            f"but got {res['usage']['completion_tokens']}"
        )

        # First token with specified stop token
        stop_token_id = tokenizer.encode(" hello", add_special_tokens=False)[0]
        res = client.completions.create(
            model="dummy",
            prompt=prompt,
            logit_bias={stop_token_id: 42},
            stop=[" hello"],
        ).model_dump()
        print(f"{res=}")

        assert res["usage"]["completion_tokens"] == 1, (
            "Expected completion_tokens to be 1 when first token is stop token, "
            f"but got {res['usage']['completion_tokens']}"
        )


class TestDisaggregationMooncakeFailure(PDDisaggregationServerBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # Inject transfer failures so the retry path is actually exercised.
        # Entered before launch_all() so the server subprocesses inherit it.
        cls._disagg_failure_ctx = envs.SGLANG_TEST_DISAGG_FAILURE_PROB.override(0.05)
        cls._disagg_failure_ctx.__enter__()
        cls.model = DEFAULT_MODEL_NAME_FOR_TEST
        cls.launch_all()

    @classmethod
    def tearDownClass(cls):
        cls._disagg_failure_ctx.__exit__(None, None, None)
        super().tearDownClass()

    def test_servers_survive_transfer_failures(self):
        # Failures are injected on every poll, so nearly every request fails.
        # Send them directly: an eval client retries each failure with backoff
        # and spends minutes waiting without checking anything more.
        def generate(i):
            return requests.post(
                self.lb_url + "/generate",
                json={
                    "text": f"Request {i}: The capital of France is",
                    "sampling_params": {"max_new_tokens": 32},
                },
                timeout=120,
            )

        with ThreadPoolExecutor(max_workers=64) as pool:
            statuses = [r.status_code for r in pool.map(generate, range(64))]
        print(f"Response status counts: {Counter(statuses)}")

        # Requests may fail, but neither server may crash or stop serving.
        for name, process, url in [
            ("prefill", self.process_prefill, self.prefill_url),
            ("decode", self.process_decode, self.decode_url),
        ]:
            assert_process_healthy(self, name, process, url, "/health_generate")


class TestDisaggregationNgram(SpecGrammarKit, PDDisaggregationServerBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model = DEFAULT_TARGET_MODEL_NGRAM
        spec_args = [
            "--speculative-algorithm",
            "NGRAM",
            "--speculative-num-draft-tokens",
            "16",
            "--cuda-graph-max-bs-decode",
            "8",
        ]
        cls.extra_prefill_args = spec_args
        cls.extra_decode_args = spec_args
        cls.launch_all()

    def test_decode_continues_from_the_prefill_first_token(self):
        # PD prefill samples the first token and NGRAM drafts from the decode's
        # token history, so a dropped or repeated first token shows in the text.
        response = requests.post(
            self.lb_url + "/generate",
            json={
                "text": "Count from 1 to 30: 1, 2, 3,",
                "sampling_params": {"temperature": 0, "max_new_tokens": 48},
            },
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)
        out = response.json()
        self.assertTrue(
            out["text"].lstrip().startswith("4, 5, 6, 7, 8, 9, 10"), out["text"]
        )
        self.assertGreater(out["meta_info"]["spec_verify_ct"], 0)

    def test_decode_drafts_a_copy_of_the_prompt(self):
        # The decode worker runs no extend, so only a prompt seeded into its corpus
        # at admission can draft this copy; otherwise accept length stays near 1.
        words = (
            "amber falcon river quartz lantern meadow copper violet harbor thistle "
            "marble orchid canyon ember glacier pepper walnut saddle compass velvet "
            "anchor blossom cobalt dragon eclipse fountain granite hammock island "
            "jasmine kettle lagoon mirror nectar oyster pillow quiver rocket sapphire "
            "timber umbrella vessel willow yarrow zephyr bridge candle desert engine "
            "forest garden hollow ivory jungle kernel ladder magnet needle office "
            "palace quarry ribbon spindle temple unicorn valley wagon xylophone "
            "yonder zenith apron basket castle dolphin emerald feather goblet helmet "
            "iguana jacket kitten locket mantle napkin oracle parrot quilt rabbit"
        )
        response = requests.post(
            self.lb_url + "/generate",
            json={
                "text": f"Copy the word list exactly.\nWord list: {words}\nCopy:",
                "sampling_params": {"temperature": 0, "max_new_tokens": 96},
            },
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)
        meta_info = response.json()["meta_info"]
        accept_length = meta_info["completion_tokens"] / meta_info["spec_verify_ct"]
        self.assertGreater(accept_length, 2.0, meta_info)


class TestDisaggregationSimulatedRetract(PDDisaggregationServerBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        os.environ["SGLANG_TEST_RETRACT"] = "true"
        cls.model = DEFAULT_MODEL_NAME_FOR_TEST
        cls.launch_all()

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("SGLANG_TEST_RETRACT")
        super().tearDownClass()

    def test_gsm8k(self):
        args = SimpleNamespace(
            base_url=f"http://{self.base_host}:{self.lb_port}",
            eval_name="gsm8k",
            max_tokens=512,
            num_examples=200,
            num_threads=128,
        )
        metrics = run_sgl_eval(args)
        print(f"Evaluation metrics: {metrics}")

        self.assertGreater(metrics["score"], 0.62)


class TestDisaggregationPauseResumeDecodeRetract(PDDisaggregationServerBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model = DEFAULT_MODEL_NAME_FOR_TEST
        cls.extra_decode_args = [*ADMIN_LAUNCH_ARGS_FOR_TEST]
        cls.launch_all()

    def test_retract_pause_decode_running_batch(self):
        """Retract-mode pause on a disagg decode node must preserve in-flight
        requests that are already in running_batch."""
        asyncio.run(self._run_pause_on_decode_running_batch("retract"))

    def test_retract_weight_update_decode_running_batch(self):
        """Retract pause + weight update on a disagg decode node.

        This guards the core reason retract mode exists: while paused, the
        running_batch AND the rebootstrap preallocation queue are empty, so the
        scheduler is fully idle and the post-update cache flush succeeds (a
        regression here trips ``assert ..., "Cache flush failed after updating
        weights"`` and crashes the decode worker). On continue, the retracted
        requests rebootstrap-recompute their prefix KV under the updated weights
        and resume to completion.
        """
        asyncio.run(
            self._run_pause_on_decode_running_batch("retract", weight_update=True)
        )

    async def _run_pause_on_decode_running_batch(self, mode, weight_update=False):
        num_requests = 2
        max_new_tokens = 512
        prompt = "Write a detailed numbered explanation of distributed inference. " * 12
        decode_started = [asyncio.Event() for _ in range(num_requests)]

        async def _post(session, url, json_data, timeout=30):
            async with session.post(
                url,
                json=json_data,
                headers=ADMIN_HEADERS_FOR_TEST,
                timeout=aiohttp.ClientTimeout(total=timeout),
            ) as resp:
                resp.raise_for_status()
                return await resp.json()

        async def _generate(session, request_id):
            async with session.post(
                self.lb_url + "/generate",
                json={
                    "text": f"Request {request_id}: {prompt}",
                    "background": True,
                    "stream": True,
                    "sampling_params": {
                        "temperature": 0,
                        "ignore_eos": True,
                        "max_new_tokens": max_new_tokens,
                    },
                },
                timeout=aiohttp.ClientTimeout(total=180),
            ) as resp:
                resp.raise_for_status()
                response = None
                async for line in resp.content:
                    line = line.strip()
                    if not line.startswith(b"data: "):
                        continue
                    data = line[len(b"data: ") :]
                    if data == b"[DONE]":
                        break
                    response = json.loads(data)
                    self.assertNotIn("error", response)
                    # Prefill produces the first token. A later token proves this
                    # request has reached running_batch on the decode worker.
                    if response["meta_info"]["completion_tokens"] > 1:
                        decode_started[request_id].set()
                self.assertIsNotNone(response, "Generation stream returned no output")
                return response

        async with aiohttp.ClientSession() as session:
            tasks = [
                asyncio.create_task(_generate(session, i)) for i in range(num_requests)
            ]
            decode_paused = False

            try:
                # /v1/loads can still report a previous batch. Wait for every
                # current request to decode so none can arrive in the prealloc
                # queue after the pause and prevent the weight-update flush.
                await asyncio.wait_for(
                    asyncio.gather(*(event.wait() for event in decode_started)),
                    timeout=30,
                )

                self.assertTrue(
                    all(not task.done() for task in tasks),
                    "A request finished before decode retract pause was issued.",
                )

                await _post(
                    session,
                    self.decode_url + "/pause_generation",
                    {"mode": mode},
                )
                decode_paused = True
                await asyncio.sleep(1)

                if weight_update:
                    # Reload the same weights from disk while retract-paused. The
                    # update mechanism (disk/tensor/distributed/ipc) is irrelevant
                    # here: they all share flush_cache_after_weight_update, whose
                    # flush asserts the scheduler is fully idle. This must not
                    # crash, proving retracted reqs are not stuck in the prealloc
                    # queue.
                    wu = await _post(
                        session,
                        self.decode_url + "/update_weights_from_disk",
                        {"model_path": self.model},
                        timeout=180,
                    )
                    self.assertTrue(
                        wu.get("success", False),
                        f"update_weights_from_disk failed during retract pause: {wu}",
                    )

                await _post(session, self.decode_url + "/continue_generation", {})
                decode_paused = False

                responses = await asyncio.wait_for(asyncio.gather(*tasks), timeout=180)
            finally:
                if decode_paused:
                    try:
                        await _post(
                            session, self.decode_url + "/continue_generation", {}
                        )
                    except Exception:
                        pass

                unfinished = [task for task in tasks if not task.done()]
                if unfinished:
                    for url in [self.prefill_url, self.decode_url]:
                        try:
                            await _post(
                                session,
                                url + "/abort_request",
                                {"abort_all": True},
                            )
                        except Exception:
                            pass
                    for task in unfinished:
                        task.cancel()
                    await asyncio.gather(*unfinished, return_exceptions=True)

            for response in responses:
                self.assertIn("text", response)
                self.assertGreater(len(response["text"]), 0)
                self.assertEqual(
                    response["meta_info"]["completion_tokens"], max_new_tokens
                )

            self.assertGreater(
                sum(
                    response.get("meta_info", {}).get("num_retractions", 0)
                    for response in responses
                ),
                0,
                "Expected pause_generation(retract) to retract a running decode request.",
            )


class TestDisaggregationPauseResumePrefillLeak(PDDisaggregationServerBase):
    """Regression test: pause_generation must not leak prefill requests into
    running_batch.  With a small --max-running-requests the leak fills the
    scheduling budget and blocks all subsequent prefills."""

    MAX_RUNNING = 4

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model = DEFAULT_MODEL_NAME_FOR_TEST
        cls.extra_prefill_args = [
            "--max-running-requests",
            str(cls.MAX_RUNNING),
            "--enable-metrics",
            *ADMIN_LAUNCH_ARGS_FOR_TEST,
        ]
        cls.launch_all()

    def test_retract_pause_no_leak_on_prefill(self):
        """Retract-mode pause on a disagg prefill node must not leak prefill
        requests into running_batch. Without the fix, each retract pause merges
        last_batch into running_batch, but the prefill event loop never cleans
        them up via update_running_batch. After enough cycles the
        max-running-requests budget is exhausted and all new prefills hang."""
        asyncio.run(self._run_pause_resume_leak_test("retract"))

    def test_retract_pause_empty_running_batch(self):
        """Retract-mode pause must not crash when running_batch is empty.
        Regression test for issue #20272."""
        asyncio.run(self._run_pause_on_idle("retract"))

    async def _run_pause_on_idle(self, mode):
        """Pause/resume on an idle prefill node (no in-flight requests)."""
        async with aiohttp.ClientSession() as session:
            async with session.post(
                self.prefill_url + "/pause_generation",
                json={"mode": mode},
                headers=ADMIN_HEADERS_FOR_TEST,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                resp.raise_for_status()
            async with session.post(
                self.prefill_url + "/continue_generation",
                json={},
                headers=ADMIN_HEADERS_FOR_TEST,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                resp.raise_for_status()

            # Verify the engine still works after pause/resume
            async with session.post(
                self.lb_url + "/generate",
                json={
                    "text": "What is 1+1?",
                    "sampling_params": {"temperature": 0, "max_new_tokens": 1},
                },
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                resp.raise_for_status()
                body = await resp.json()
                self.assertIn("text", body)
                self.assertGreater(len(body["text"]), 0)

    async def _get_num_running_reqs(self, session):
        """Query sglang:num_running_reqs from prefill node's /metrics."""
        async with session.get(
            self.prefill_url + "/metrics",
            timeout=aiohttp.ClientTimeout(total=5),
        ) as resp:
            resp.raise_for_status()
            text = await resp.text()
            for line in text.splitlines():
                # Match the gauge line, skip HELP/TYPE comments and
                # per-priority breakdowns (which have priority="<int>")
                if (
                    line.startswith("sglang:num_running_reqs{")
                    and "priority=" not in line
                ):
                    return int(float(line.split()[-1]))
            return 0

    async def _run_pause_resume_leak_test(self, mode):
        NUM_WORKERS = 64
        NUM_PAUSE_RESUME_CYCLES = self.MAX_RUNNING * 4
        MAX_NEW_TOKENS = 1
        LONG_PROMPT = "Tell me a story. " * 200

        async def _background_worker(session, worker_id, cancel_event):
            """Send requests sequentially until cancelled."""
            seq = 0
            while not cancel_event.is_set():
                try:
                    async with session.post(
                        self.lb_url + "/generate",
                        json={
                            "text": f"[w{worker_id}-{seq}] {LONG_PROMPT}",
                            "sampling_params": {
                                "temperature": 0,
                                "max_new_tokens": MAX_NEW_TOKENS,
                            },
                        },
                        timeout=aiohttp.ClientTimeout(total=30),
                    ) as resp:
                        await resp.read()
                except Exception:
                    pass
                seq += 1

        async def _post(session, url, json_data):
            async with session.post(
                url,
                json=json_data,
                headers=ADMIN_HEADERS_FOR_TEST,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                resp.raise_for_status()

        cancel_event = asyncio.Event()

        async with aiohttp.ClientSession() as session:
            workers = [
                asyncio.create_task(_background_worker(session, i, cancel_event))
                for i in range(NUM_WORKERS)
            ]

            for _ in range(NUM_PAUSE_RESUME_CYCLES):
                await _post(
                    session,
                    self.prefill_url + "/pause_generation",
                    {"mode": mode},
                )
                await _post(
                    session,
                    self.prefill_url + "/continue_generation",
                    {},
                )
                await asyncio.sleep(0.1)

            # Stop workers and abort all in-flight requests
            cancel_event.set()
            await _post(
                session, self.prefill_url + "/abort_request", {"abort_all": True}
            )
            await _post(
                session, self.decode_url + "/abort_request", {"abort_all": True}
            )
            await asyncio.gather(*workers, return_exceptions=True)

            # Wait for abort cleanup, then check for leaked phantom requests.
            # With the bug, running_batch accumulates phantom prefill requests
            # that are never cleaned up, so this never reaches 0.
            @eventually(timeout=30, interval=0.2)
            async def _no_phantom_running_reqs():
                num_running = await self._get_num_running_reqs(session)
                self.assertEqual(
                    num_running,
                    0,
                    f"Prefill node has {num_running} phantom running requests "
                    f"after abort — pause_generation is leaking into running_batch",
                )

            await _no_phantom_running_reqs()


if __name__ == "__main__":
    unittest.main()
