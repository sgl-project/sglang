"""Independent LM-head references for Qwen3.5 pointwise and setwise scoring."""

import gc
import unittest
from pathlib import Path

import requests
import torch
from filelock import FileLock
from huggingface_hub import constants, snapshot_download
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from sglang.srt.constants import MIS_DELIMITER_TOKEN_ID
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.environ import envs
from sglang.srt.model_loader.ci_weight_validation import _get_lock_file_path
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_cuda_ci(est_time=600, stage="extra-a", runner_config="1-gpu-small")

ANCHOR = "<|object_ref_start|>"


def _engine_args(revision, enable_mis):
    return dict(
        revision=revision,
        dtype="bfloat16",
        enable_mis=enable_mis,
        attention_backend="flashinfer",
        linear_attn_prefill_backend="triton",
        disable_radix_cache=True,
        chunked_prefill_size=-1,
        disable_decode_cuda_graph=True,
        disable_prefill_cuda_graph=True,
        mem_fraction_static=0.8,
        context_length=4096,
        max_running_requests=64,
        max_prefill_tokens=30000,
        log_level="warning",
    )


def _server_args(revision, enable_mis):
    args = []
    for key, value in _engine_args(revision, enable_mis).items():
        if value is not False:
            args.append("--" + key.replace("_", "-"))
            if value is not True:
                args.append(str(value))
    return args


class Qwen35ScoreAPIMixin:
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cache_dir = constants.HF_HUB_CACHE
        offline_only = constants.HF_HUB_OFFLINE or envs.SGLANG_HF_CACHE_READ_ONLY.get()
        if offline_only:
            snapshot = snapshot_download(
                cls.model,
                revision=cls.revision,
                cache_dir=cache_dir,
                local_files_only=True,
            )
        else:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            # Share the CI loader lock so concurrent runs don't delete incomplete blobs.
            with FileLock(_get_lock_file_path(cls.model, cache_dir), mode=0o666):
                snapshot = snapshot_download(
                    cls.model,
                    revision=cls.revision,
                    cache_dir=cache_dir,
                    local_files_only=False,
                    max_workers=1,
                )
        cls.tokenizer = AutoTokenizer.from_pretrained(
            snapshot, local_files_only=True, trust_remote_code=False
        )
        cls.labels = []
        for label in (" yes", " no", " maybe"):
            (token_id,) = cls.tokenizer.encode(label, add_special_tokens=False)
            cls.labels.append(token_id)
        assert len(set(cls.labels)) == 3 and not (
            set(cls.labels) & set(cls.tokenizer.all_special_ids)
        )
        (cls.anchor_id,) = cls.tokenizer.encode(ANCHOR, add_special_tokens=False)
        assert cls.anchor_id == cls.tokenizer.convert_tokens_to_ids(ANCHOR)
        assert cls.anchor_id != cls.tokenizer.unk_token_id

        def encode(text):
            return cls.tokenizer.encode(text, add_special_tokens=False)

        cat = encode("cat")
        assert len(cat) == 1, f"{cls.model}: expected 'cat' to be a single token"
        anchor_query = encode("Judge whether each passage describes an animal: ")
        candidates = [
            encode(f"Candidate A: a cat.{ANCHOR}"),
            encode(f" Candidate B: a table.{ANCHOR}"),
            encode(f" Candidate C: a whale.{ANCHOR}"),
        ]
        cls.cases = [
            {
                "query": encode("Judge whether each passage describes an animal: "),
                "items": [
                    encode("A cat sleeps on a warm chair."),
                    encode("A table stands beside the window."),
                    encode("A blue whale swims in the ocean. " * 8),
                ],
            },
            {
                "query": [],
                "items": [cat * length for length in (63, 64, 65)],
            },
            {
                "query": anchor_query,
                "items": [candidates[0] + candidates[1], candidates[2]],
                "setwise": True,
            },
            {
                "query": encode("cat") * 64 + [MIS_DELIMITER_TOKEN_ID],
                "items": [encode("dog") * 130, [MIS_DELIMITER_TOKEN_ID, 1000]],
            },
            {
                "query": encode("Judge whether this describes an animal: "),
                "items": [[], encode("cat"), [], []],
            },
            {
                "query": encode("Judge whether this describes an animal: "),
                "items": [[]],
            },
            {
                "query": anchor_query,
                "items": [candidates[0], candidates[1] + candidates[2]],
                "setwise": True,
            },
        ]
        # Match serving precision, but keep the eager HF forward unpacked and
        # compute reference log-probabilities in FP32.
        hf, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
            snapshot,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            trust_remote_code=False,
            output_loading_info=True,
        )
        assert not loading.get("missing_keys"), loading
        assert not loading.get("unexpected_keys"), loading
        hf = hf.eval().to("cuda")
        cls.references = []
        with torch.inference_mode():
            for case in cls.cases:
                references = []
                for item in case["items"]:
                    ids = case["query"] + item
                    positions = (
                        [i for i, token in enumerate(ids) if token == cls.anchor_id]
                        if case.get("setwise")
                        else [len(ids) - 1]
                    )
                    logits = (
                        hf(
                            input_ids=torch.tensor([ids], device="cuda"),
                            logits_to_keep=torch.tensor(positions, device="cuda"),
                            use_cache=False,
                        )
                        .logits[0]
                        .float()
                    )
                    references.append(
                        torch.log_softmax(logits, dim=-1)[:, cls.labels].cpu().clone()
                    )
                cls.references.append(references)
        del hf, loading
        gc.collect()
        torch.cuda.empty_cache()

    def _cases_with_references(self, enable_mis):
        for case, references in zip(self.cases, self.references):
            if not enable_mis or all(case["items"]):
                yield case, references

    def _payload(self, case, *, normalized, ragged=False, temperature=1.0):
        labels = (
            [
                list(reversed(self.labels)) if i % 2 else self.labels[:2]
                for i in range(len(case["items"]))
            ]
            if ragged
            else self.labels[:2]
        )
        payload = dict(
            query=case["query"],
            items=case["items"],
            label_token_ids=labels,
            apply_softmax=normalized,
            temperature=temperature,
        )
        if case.get("setwise"):
            payload["score_extraction_token"] = ANCHOR
        else:
            payload["return_token_logprobs"] = True
        return payload

    def _assert_reference(self, body, payload, references, setwise=False):
        self.assertEqual(len(body["scores"]), len(references))
        shared = isinstance(payload["label_token_ids"][0], int)
        for i, (actual, logprobs) in enumerate(zip(body["scores"], references)):
            labels = (
                payload["label_token_ids"] if shared else payload["label_token_ids"][i]
            )
            indices = [self.labels.index(label) for label in labels]
            expected_logprobs = logprobs[:, indices].double()
            actual = torch.tensor(actual if setwise else [actual]).double()
            self.assertEqual(actual.shape, expected_logprobs.shape)
            self.assertTrue(torch.isfinite(actual).all())
            if payload["apply_softmax"]:
                expected = torch.softmax(
                    expected_logprobs / payload["temperature"], dim=-1
                )
                torch.testing.assert_close(
                    actual.sum(-1), torch.ones(actual.shape[0]).double()
                )
                torch.testing.assert_close(actual, expected, atol=0.06, rtol=0)
            else:
                self.assertTrue((actual > 0).all())
                self.assertTrue((actual <= 1).all())
                expected = torch.softmax(expected_logprobs, dim=-1)
                torch.testing.assert_close(
                    actual / actual.sum(-1, keepdim=True),
                    expected,
                    atol=0.06,
                    rtol=0,
                )
            if not setwise:
                returned = torch.tensor(body["token_logprobs"][i]).double()
                self.assertEqual(returned.shape, expected_logprobs[0].shape)
                self.assertTrue(torch.isfinite(returned).all())
                expected_from_logprobs = (
                    torch.softmax(returned / payload["temperature"], dim=-1)
                    if payload["apply_softmax"]
                    else torch.exp(returned)
                )
                torch.testing.assert_close(
                    actual[0],
                    expected_from_logprobs,
                    atol=1e-6 if payload["apply_softmax"] else 1e-12,
                    rtol=1e-6,
                )

    def _engine_result(self, engine, payload):
        args = dict(payload)
        if args.pop("score_extraction_token", None) is not None:
            args["score_extraction_token_id"] = self.anchor_id
        result = engine.score(**args)
        return {"scores": result.scores, "token_logprobs": result.token_logprobs}

    def _check_engine(self, enable_mis):
        engine = Engine(
            model_path=self.model, **_engine_args(self.revision, enable_mis)
        )
        try:
            for index, (case, references) in enumerate(
                self._cases_with_references(enable_mis)
            ):
                for normalized, temperature, ragged in (
                    (False, 1.0, False),
                    (True, 1.0, False),
                    (True, 2.0, True),
                ):
                    with self.subTest(
                        enable_mis=enable_mis,
                        case=index,
                        normalized=normalized,
                        temperature=temperature,
                        ragged=ragged,
                    ):
                        payload = self._payload(
                            case,
                            normalized=normalized,
                            ragged=ragged,
                            temperature=temperature,
                        )
                        self._assert_reference(
                            self._engine_result(engine, payload),
                            payload,
                            references,
                            case.get("setwise", False),
                        )
            self._check_isolation(engine)
            if enable_mis:
                with self.assertRaisesRegex(ValueError, "does not support empty items"):
                    self._engine_result(engine, self._empty_item_payload())
            else:
                payload = self._item_first_payload()
                self._assert_reference(
                    self._engine_result(engine, payload),
                    payload,
                    [self.references[0][0]],
                )
        finally:
            engine.shutdown()
            torch.cuda.empty_cache()

    def _check_isolation(self, engine):
        # Regrouping is covered by separate fixtures with independent HF readouts.
        case = self.cases[2]
        payload = self._payload(case, normalized=True)
        target = case["items"][0]
        for items in (
            [target],
            list(reversed(case["items"])),
            [case["items"][-1], target, target],
        ):
            changed = dict(payload, items=items)
            references = [
                self.references[2][case["items"].index(item)] for item in items
            ]
            self._assert_reference(
                self._engine_result(engine, changed), changed, references, setwise=True
            )

    def test_engine_pointwise_and_setwise(self):
        self._check_engine(False)

    def test_engine_mis_and_setwise_mis(self):
        self._check_engine(True)

    def _item_first_payload(self):
        case = self.cases[0]
        payload = self._payload(case, normalized=True)
        payload.update(query=case["items"][0], items=[case["query"]], item_first=True)
        return payload

    def _empty_item_payload(self):
        return self._payload(
            dict(query=self.cases[0]["query"], items=[self.cases[0]["items"][0], []]),
            normalized=True,
        )

    def _check_text_inputs(self, post, enable_mis):
        pointwise_items = (
            ["cat", "table"] if enable_mis else ["", "cat", "", "table", ""]
        )
        for setwise in (False, True):
            payload = dict(
                query="Rate:",
                items=(
                    [f"cat{ANCHOR} table{ANCHOR}", f"whale{ANCHOR}"]
                    if setwise
                    else pointwise_items
                ),
                label_token_ids=self.labels[:2],
                apply_softmax=True,
            )
            if setwise:
                payload["score_extraction_token"] = ANCHOR
            # SIS tokenizes whole strings; MIS tokenizes query/items separately.
            tokens = dict(
                payload,
                query=self.tokenizer.encode(payload["query"]) if enable_mis else [],
                items=[
                    self.tokenizer.encode(
                        item if enable_mis else payload["query"] + item,
                        add_special_tokens=not enable_mis,
                    )
                    for item in payload["items"]
                ],
            )
            actual_scores, expected_scores = (
                post(payload)["scores"],
                post(tokens)["scores"],
            )
            self.assertEqual(len(actual_scores), len(payload["items"]))
            self.assertEqual(len(actual_scores), len(expected_scores))
            for actual, expected in zip(actual_scores, expected_scores):
                torch.testing.assert_close(
                    torch.tensor(actual), torch.tensor(expected), atol=0.01, rtol=0.02
                )

    def _check_http(self, enable_mis):
        process = popen_launch_server(
            self.model,
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=_server_args(self.revision, enable_mis),
        )
        try:

            def post(payload):
                response = requests.post(
                    DEFAULT_URL_FOR_TEST + "/v1/score", json=payload, timeout=60
                )
                self.assertEqual(response.status_code, 200, response.text)
                body = response.json()
                self.assertEqual(body["object"], "scoring")
                self.assertEqual(body["usage"]["completion_tokens"], 0)
                return body

            for index, (case, references) in enumerate(
                self._cases_with_references(enable_mis)
            ):
                for normalized, ragged, temperature in (
                    (False, True, 1.0),
                    (True, False, 1.0),
                    (True, True, 2.0),
                ):
                    with self.subTest(
                        case=index, normalized=normalized, temperature=temperature
                    ):
                        payload = self._payload(
                            case,
                            normalized=normalized,
                            ragged=ragged,
                            temperature=temperature,
                        )
                        self._assert_reference(
                            post(payload),
                            payload,
                            references,
                            case.get("setwise", False),
                        )
            if not enable_mis:
                payload = self._item_first_payload()
                self._assert_reference(post(payload), payload, [self.references[0][0]])
            self._check_text_inputs(post, enable_mis)
            omitted_query = self._payload(self.cases[1], normalized=True)
            omitted_query.pop("query")
            self._assert_reference(
                post(omitted_query), omitted_query, self.references[1]
            )
            setwise = self._payload(self.cases[2], normalized=True)
            bad_payloads = [
                dict(setwise, query=[self.anchor_id]),
                dict(setwise, items=[[1000]]),
                dict(setwise, item_first=True),
            ]
            if enable_mis:
                bad_payloads.append(self._empty_item_payload())
            for bad in bad_payloads:
                response = requests.post(
                    DEFAULT_URL_FOR_TEST + "/v1/score", json=bad, timeout=60
                )
                self.assertEqual(response.status_code, 400, response.text)
            payload = self._payload(self.cases[0], normalized=True)
            self._assert_reference(post(payload), payload, self.references[0])
        finally:
            terminate_and_kill_process_tree(process)

    def test_http_pointwise_and_setwise(self):
        self._check_http(False)

    def test_http_mis_and_setwise_mis(self):
        self._check_http(True)


class TestQwen35_4BScoreAPI(Qwen35ScoreAPIMixin, CustomTestCase):
    model = "Qwen/Qwen3.5-4B"
    revision = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


class TestQwen35_08BScoreAPI(Qwen35ScoreAPIMixin, CustomTestCase):
    model = "Qwen/Qwen3.5-0.8B"
    revision = "2fc06364715b967f1860aea9cf38778875588b17"


if __name__ == "__main__":
    unittest.main()
