"""Unit tests for benchmark.serving accuracy routing (#1096 / #36064)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.benchmark.accuracy import (
    REQUIRED_ACCURACY_DATASETS,
    cli_accuracy_mode,
    resolve_eval_name,
    resolve_request_model,
    run_accuracy_eval,
    uses_sgl_eval,
    validate_accuracy_dataset_path,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.sgl_eval_utils import SGL_EVAL_BENCHMARKS
from sglang.test.simple_eval_aime import (
    extract_aime_final_answer,
    load_aime_examples,
    normalize_aime_answer,
    score_aime_response,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_EXPECTED_EVAL = {
    "gsm8k": ("gsm8k", False),
    "gpqa": ("gpqa", True),
    "aime24": ("aime24", False),
    "aime25": ("aime25", True),
    "aime26": ("aime26", True),
    "mmmu": ("mmmu", False),
}


class TestAccuracyRouting(CustomTestCase):
    def test_required_datasets_resolve_to_supported_scorer(self):
        self.assertEqual(
            set(REQUIRED_ACCURACY_DATASETS),
            {"gsm8k", "gpqa", "aime24", "aime25", "aime26", "mmmu"},
        )
        for dataset in REQUIRED_ACCURACY_DATASETS:
            eval_name, expect_sgl = _EXPECTED_EVAL[dataset]
            self.assertEqual(resolve_eval_name(dataset), eval_name)
            self.assertEqual(uses_sgl_eval(eval_name), expect_sgl)
            if expect_sgl:
                self.assertIn(eval_name, SGL_EVAL_BENCHMARKS)

    def test_gpqa_aliases_select_diamond_sgl_eval_benchmark(self):
        self.assertEqual(resolve_eval_name("gpqa"), "gpqa")
        self.assertEqual(resolve_eval_name("gpqa_diamond"), "gpqa")
        self.assertTrue(uses_sgl_eval("gpqa"))
        self.assertIn("gpqa", SGL_EVAL_BENCHMARKS)

    def test_run_accuracy_eval_routes_all_six_datasets(self):
        fake_metrics = {
            "score": 0.5,
            "num_examples": 7,
            "latency": 1.2,
            "output_throughput": 3.4,
        }
        for dataset, (eval_name, expect_sgl) in _EXPECTED_EVAL.items():
            args = SimpleNamespace(
                dataset_name=dataset,
                dataset_path=None,
                max_concurrency=8,
                num_prompts=7,
                host="127.0.0.1",
                port=30000,
                model="dummy-model",
                temperature=0.0,
                top_p=1.0,
                gsm8k_num_shots=5,
                response_answer_regex=None,
                hf_endpoint=None,
            )
            with (
                mock.patch(
                    "sglang.test.run_eval.run_eval", return_value=fake_metrics
                ) as mock_run_eval,
                mock.patch(
                    "sglang.test.sgl_eval_utils.run_sgl_eval",
                    return_value=fake_metrics,
                ) as mock_run_sgl,
            ):
                result = run_accuracy_eval(args, base_url="http://127.0.0.1:30000")
            self.assertEqual(result.dataset, dataset)
            self.assertEqual(result.eval_name, eval_name)
            self.assertAlmostEqual(result.accuracy, 0.5)
            self.assertEqual(result.num_samples, 7)
            if expect_sgl:
                mock_run_sgl.assert_called_once()
                mock_run_eval.assert_not_called()
                self.assertEqual(
                    mock_run_sgl.call_args.args[0].eval_name, eval_name
                )
            else:
                mock_run_eval.assert_called_once()
                mock_run_sgl.assert_not_called()
                self.assertEqual(
                    mock_run_eval.call_args.args[0].eval_name, eval_name
                )

    def test_num_samples_prefers_scored_count_not_cli_request(self):
        # Review P2: 12 local rows, 5 few-shot, --num-prompts 10 -> 7 scored.
        args = SimpleNamespace(
            dataset_name="gsm8k",
            dataset_path="/tmp/fake_gsm8k.jsonl",
            max_concurrency=8,
            num_prompts=10,
            host="127.0.0.1",
            port=30000,
            model="dummy-model",
            temperature=0.0,
            top_p=1.0,
            gsm8k_num_shots=5,
            response_answer_regex=None,
            hf_endpoint=None,
        )
        fake_metrics = {"score": 0.25, "num_examples": 7}
        with mock.patch(
            "sglang.test.run_eval.run_eval", return_value=fake_metrics
        ), mock.patch(
            "sglang.test.sgl_eval_utils.run_sgl_eval", return_value=fake_metrics
        ):
            result = run_accuracy_eval(args, base_url="http://127.0.0.1:30000")
        self.assertEqual(result.num_samples, 7)
        self.assertNotEqual(result.num_samples, args.num_prompts)

    def test_num_samples_uses_mmmu_overall_num(self):
        args = SimpleNamespace(
            dataset_name="mmmu",
            dataset_path=None,
            max_concurrency=8,
            num_prompts=100,
            host="127.0.0.1",
            port=30000,
            model="dummy-model",
            temperature=0.0,
            top_p=1.0,
            gsm8k_num_shots=5,
            response_answer_regex=None,
            hf_endpoint=None,
        )
        fake_metrics = {
            "score": 0.53,
            "Overall": {"num": 100, "acc": 0.53},
        }
        with mock.patch(
            "sglang.test.run_eval.run_eval", return_value=fake_metrics
        ), mock.patch(
            "sglang.test.sgl_eval_utils.run_sgl_eval", return_value=fake_metrics
        ):
            result = run_accuracy_eval(args, base_url="http://127.0.0.1:30000")
        self.assertEqual(result.num_samples, 100)

    def test_served_model_name_shared_by_both_backends(self):
        fake_metrics = {"score": 0.5, "num_examples": 1}
        cases = (("gsm8k", False), ("aime25", True))
        for dataset, expect_sgl in cases:
            for served, expected in (
                ("my-qwen", "my-qwen"),
                ("", "/models/Qwen"),
                (None, "/models/Qwen"),
            ):
                args = SimpleNamespace(
                    dataset_name=dataset,
                    dataset_path=None,
                    max_concurrency=8,
                    num_prompts=1,
                    host="127.0.0.1",
                    port=30000,
                    model="/models/Qwen",
                    served_model_name=served,
                    temperature=0.0,
                    top_p=1.0,
                    gsm8k_num_shots=5,
                    response_answer_regex=None,
                    hf_endpoint=None,
                )
                self.assertEqual(resolve_request_model(args), expected)
                with (
                    mock.patch(
                        "sglang.test.run_eval.run_eval", return_value=fake_metrics
                    ) as mock_run_eval,
                    mock.patch(
                        "sglang.test.sgl_eval_utils.run_sgl_eval",
                        return_value=fake_metrics,
                    ) as mock_run_sgl,
                ):
                    result = run_accuracy_eval(
                        args, base_url="http://127.0.0.1:30000"
                    )
                called = mock_run_sgl if expect_sgl else mock_run_eval
                other = mock_run_eval if expect_sgl else mock_run_sgl
                called.assert_called_once()
                other.assert_not_called()
                self.assertEqual(called.call_args.args[0].model, expected)
                self.assertEqual(result.model, expected)

    def test_dataset_path_rejected_for_non_gsm8k_accuracy(self):
        validate_accuracy_dataset_path("gsm8k", "/tmp/x.jsonl")
        with self.assertRaises(ValueError):
            validate_accuracy_dataset_path("aime24", "/tmp/x.jsonl")
        with self.assertRaises(ValueError):
            validate_accuracy_dataset_path("gpqa", "/tmp/x.jsonl")
        with self.assertRaises(ValueError):
            validate_accuracy_dataset_path("mmmu", "/tmp/x.jsonl")


class TestAccuracyCliMode(CustomTestCase):
    def test_eval_accuracy_exits_after_scoring(self):
        for dataset in ("gsm8k", "gpqa", "aime25", "mmmu"):
            self.assertEqual(
                cli_accuracy_mode(
                    dataset, eval_accuracy=True, accuracy_only=False
                ),
                "score_and_exit",
            )
            self.assertEqual(
                cli_accuracy_mode(
                    dataset, eval_accuracy=False, accuracy_only=True
                ),
                "score_and_exit",
            )

    def test_mmmu_throughput_without_accuracy_flag(self):
        self.assertEqual(
            cli_accuracy_mode("mmmu", eval_accuracy=False, accuracy_only=False),
            "throughput",
        )

    def test_pure_accuracy_datasets_refuse_without_flag(self):
        for dataset in ("gsm8k", "gpqa", "aime24", "aime25", "aime26"):
            self.assertEqual(
                cli_accuracy_mode(
                    dataset, eval_accuracy=False, accuracy_only=False
                ),
                "refuse",
            )

    def test_accuracy_flag_refuses_unsupported_dataset(self):
        # Review P2: sharegpt + --accuracy-only must not fall through to throughput.
        self.assertEqual(
            cli_accuracy_mode(
                "sharegpt", eval_accuracy=False, accuracy_only=True
            ),
            "refuse",
        )
        self.assertEqual(
            cli_accuracy_mode(
                "sharegpt", eval_accuracy=True, accuracy_only=False
            ),
            "refuse",
        )


class TestAimeAnswerNormalization(CustomTestCase):
    def test_leading_zeros_and_rejects(self):
        self.assertEqual(normalize_aime_answer("042"), "42")
        self.assertEqual(normalize_aime_answer("42"), "42")
        self.assertEqual(normalize_aime_answer("000"), "0")
        self.assertEqual(normalize_aime_answer("999"), "999")
        self.assertIsNone(normalize_aime_answer("42.9"))
        self.assertIsNone(normalize_aime_answer("1/2"))
        self.assertIsNone(normalize_aime_answer("1e999"))
        self.assertIsNone(normalize_aime_answer("nan"))
        self.assertIsNone(normalize_aime_answer("inf"))
        self.assertIsNone(normalize_aime_answer("1000"))

    def test_final_answer_line_wins(self):
        text = "Answer: 1\nwork...\nAnswer: 042\n"
        extracted = extract_aime_final_answer(text)
        self.assertEqual(extracted, "042")
        self.assertEqual(normalize_aime_answer(extracted), "42")
        text2 = "Answer: 42.9\nAnswer: 042\n"
        self.assertEqual(
            normalize_aime_answer(extract_aime_final_answer(text2)), "42"
        )
        self.assertEqual(
            normalize_aime_answer(extract_aime_final_answer("Answer: 042")),
            normalize_aime_answer("042"),
        )
        self.assertEqual(score_aime_response(text, "42"), 1.0)

    def test_empty_final_answer_scores_zero(self):
        # "Answer: 99\nAnswer:" used to skip the empty marker and score 99.
        text = "Answer: 99\nAnswer:"
        self.assertEqual(extract_aime_final_answer(text), "")
        self.assertEqual(score_aime_response(text, "099"), 0.0)
        self.assertEqual(score_aime_response(text, "99"), 0.0)
        self.assertEqual(score_aime_response("Answer: 99\nAnswer:   ", "99"), 0.0)


class TestAimeLoadFallback(CustomTestCase):
    def test_aime24_uses_fallback_when_primary_empty(self):
        secondary = [{"question": "s1", "answer": "2"}] * 30

        def fake_load(source):
            if "HuggingFaceH4" in source.hf_id:
                return []
            if "Maxwell-Jia" in source.hf_id:
                return list(secondary)
            return []

        with mock.patch(
            "sglang.test.simple_eval_aime._load_source", side_effect=fake_load
        ):
            examples = load_aime_examples(24)
        self.assertEqual(len(examples), 30)
        self.assertEqual(examples[0]["question"], "s1")

    def test_aime24_does_not_extend_both_sources(self):
        primary = [{"question": "p1", "answer": "1"}] * 30
        secondary = [{"question": "s1", "answer": "2"}] * 30

        def fake_load(source):
            if "HuggingFaceH4" in source.hf_id:
                return list(primary)
            if "Maxwell-Jia" in source.hf_id:
                return list(secondary)
            return []

        with mock.patch(
            "sglang.test.simple_eval_aime._load_source", side_effect=fake_load
        ):
            examples = load_aime_examples(24)
        self.assertEqual(len(examples), 30)
        self.assertEqual(examples[0]["question"], "p1")


if __name__ == "__main__":
    unittest.main()
