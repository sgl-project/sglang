"""Few-shot GSM8K completion benchmarks shared by hardware suites."""

import ast
import re
import time

import numpy as np

from sglang.utils import download_and_cache_file, read_jsonl

INVALID = -9999999


def get_one_example(lines, i, include_answer):
    """Format a single GSM8K example."""
    ret = "Question: " + lines[i]["question"] + "\nAnswer:"
    if include_answer:
        ret += " " + lines[i]["answer"]
    return ret


def get_few_shot_examples(lines, k):
    """Get k few-shot examples for prompting."""
    ret = ""
    for i in range(k):
        ret += get_one_example(lines, i, True) + "\n\n"
    return ret


def get_answer_value(answer_str):
    """Extract numerical answer from response."""
    answer_str = answer_str.replace(",", "")
    numbers = re.findall(r"\d+", answer_str)
    if len(numbers) < 1:
        return INVALID
    try:
        return ast.literal_eval(numbers[-1])
    except SyntaxError:
        return INVALID


def _run_gsm8k(base_url, num_questions, num_shots, parallel, *, validate_labels):
    import sglang as sgl
    from sglang.lang.backend.runtime_endpoint import RuntimeEndpoint

    url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
    data_path = download_and_cache_file(url)
    lines = list(read_jsonl(data_path))

    few_shot_examples = get_few_shot_examples(lines, num_shots)

    questions = []
    labels = []
    for i, line in enumerate(lines[:num_questions]):
        questions.append(get_one_example(lines, i, False))
        labels.append(get_answer_value(line["answer"]))
    if validate_labels:
        assert all(label != INVALID for label in labels)
    arguments = [{"question": q} for q in questions]

    @sgl.function
    def few_shot_gsm8k(s, question):
        s += few_shot_examples + question
        s += sgl.gen(
            "answer", max_tokens=512, stop=["Question", "Assistant:", "<|separator|>"]
        )

    backend = RuntimeEndpoint(base_url)
    sgl.set_default_backend(backend)

    tic = time.perf_counter()
    states = few_shot_gsm8k.run_batch(
        arguments, temperature=0, num_threads=parallel, progress_bar=True
    )
    latency = time.perf_counter() - tic

    preds = [get_answer_value(states[i]["answer"]) for i in range(len(states))]
    acc = np.mean(np.array(preds) == np.array(labels))
    return float(acc), preds, float(latency)


def run_gsm8k_benchmark(
    base_url: str, num_questions: int = 200, num_shots: int = 5, parallel: int = 64
) -> tuple[float, float, float]:
    """Validate labels and return accuracy, invalid rate and elapsed seconds."""
    acc, preds, latency = _run_gsm8k(
        base_url, num_questions, num_shots, parallel, validate_labels=True
    )
    return acc, float(np.mean(np.array(preds) == INVALID)), latency


def run_gsm8k_accuracy(base_url, num_questions=200, num_shots=5, parallel=64):
    """Legacy two-value benchmark, which accepts invalid labels."""
    acc, _, latency = _run_gsm8k(
        base_url, num_questions, num_shots, parallel, validate_labels=False
    )
    return acc, latency
