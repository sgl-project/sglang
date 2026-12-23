"""Accuracy evaluation runner for benchmark.serving (#1096)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional

from sglang.test.sgl_eval_utils import SGL_EVAL_BENCHMARKS

# Datasets that support --eval-accuracy / --accuracy-only.
ACCURACY_DATASET_NAMES = frozenset(
    {
        "gsm8k",
        "gpqa",
        "gpqa_diamond",
        "aime",
        "aime24",
        "aime25",
        "aime26",
        "mmmu",
    }
)

# Pure accuracy corpora: without --eval-accuracy/--accuracy-only the CLI refuses
# them. ``mmmu`` is dual-use (throughput via MMMUDataset + accuracy via run_eval),
# so it is intentionally excluded here.
ACCURACY_ONLY_DATASET_NAMES = frozenset(
    {
        "gsm8k",
        "gpqa",
        "gpqa_diamond",
        "aime",
        "aime24",
        "aime25",
        "aime26",
    }
)

_DATASET_TO_EVAL_NAME = {
    "gsm8k": "gsm8k",
    # sgl-eval's ``gpqa`` benchmark is GPQA-Diamond (198 questions).
    "gpqa": "gpqa",
    "gpqa_diamond": "gpqa",
    "aime": "aime25",
    "aime24": "aime24",
    "aime25": "aime25",
    "aime26": "aime26",
    "mmmu": "mmmu",
}

# The six acceptance datasets that must resolve to a supported scorer.
REQUIRED_ACCURACY_DATASETS = (
    "gsm8k",
    "gpqa",
    "aime24",
    "aime25",
    "aime26",
    "mmmu",
)


@dataclass
class AccuracyResult:
    dataset: str
    accuracy: float
    num_samples: int
    model: Optional[str] = None
    eval_name: Optional[str] = None
    latency: Optional[float] = None
    output_throughput: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "dataset": self.dataset,
            "accuracy": self.accuracy,
            "num_samples": self.num_samples,
            "model": self.model,
            "eval_name": self.eval_name,
            "latency": self.latency,
            "output_throughput": self.output_throughput,
        }
        payload.update(self.extra)
        return payload


def _local_data_path(args) -> Optional[str]:
    path = getattr(args, "dataset_path", None)
    if path is None:
        return None
    path = str(path).strip()
    return path or None



def validate_accuracy_dataset_path(dataset_name: str, dataset_path: Optional[str]) -> None:
    """Reject --dataset-path for accuracy datasets that do not load local files."""
    path = (dataset_path or "").strip()
    if not path:
        return
    # Only the GSM8K legacy scorer currently consumes a local corpus path.
    if dataset_name == "gsm8k":
        return
    raise ValueError(
        f"--dataset-path is not supported for accuracy dataset '{dataset_name}'. "
        "Only gsm8k loads a local corpus today; omit --dataset-path or use "
        "--dataset-name gsm8k."
    )


def resolve_request_model(args) -> Optional[str]:
    """Model id sent on the request and stored on AccuracyResult.

    ``--served-model-name`` wins when set. Otherwise fall back to ``--model``,
    matching the throughput path in server_traffic.
    """
    served = getattr(args, "served_model_name", None)
    if isinstance(served, str) and served.strip():
        return served.strip()
    model = getattr(args, "model", None)
    if model is None:
        return None
    model = str(model).strip()
    return model or None


def resolve_eval_name(dataset_name: str) -> str:
    # Prefer explicit aime24/25/26 names; bare 'aime' maps to aime25.
    # gpqa / gpqa_diamond both map to sgl-eval ``gpqa`` (Diamond subset).
    try:
        return _DATASET_TO_EVAL_NAME[dataset_name]
    except KeyError as exc:
        raise ValueError(
            f"dataset '{dataset_name}' is not an accuracy dataset; "
            f"choose one of {sorted(ACCURACY_DATASET_NAMES)}"
        ) from exc


def uses_sgl_eval(eval_name: str) -> bool:
    """True when scoring must go through ``run_sgl_eval`` (not legacy ``run_eval``)."""
    return eval_name in SGL_EVAL_BENCHMARKS


def cli_accuracy_mode(
    dataset_name: str, *, eval_accuracy: bool, accuracy_only: bool
) -> str:
    """
    Decide how ``benchmark.serving`` should treat ``dataset_name``.

    Returns:
      - ``"refuse"``: pure accuracy corpus without an accuracy flag, or an
        accuracy flag set on a dataset that does not support scoring
      - ``"score_and_exit"``: run accuracy scoring then return (no throughput)
      - ``"throughput"``: continue into the serving throughput path
    """
    want_accuracy = bool(eval_accuracy or accuracy_only)
    if want_accuracy:
        # Accuracy flags must not fall through into a load-test on sharegpt/etc.
        if dataset_name not in ACCURACY_DATASET_NAMES:
            return "refuse"
        return "score_and_exit"
    if dataset_name in ACCURACY_ONLY_DATASET_NAMES:
        return "refuse"
    return "throughput"


def _build_run_eval_args(args, base_url: str, eval_name: str) -> SimpleNamespace:
    num_threads = args.max_concurrency or 64

    num_examples = args.num_prompts
    if num_examples is None or num_examples <= 0:
        num_examples = None

    api = "chat"
    if eval_name == "gsm8k":
        api = "completion"

    dataset_path = getattr(args, "dataset_path", None) or None
    if dataset_path == "":
        dataset_path = None

    return SimpleNamespace(
        base_url=base_url,
        host=args.host,
        port=args.port,
        model=resolve_request_model(args),
        eval_name=eval_name,
        api=api,
        num_examples=num_examples,
        num_threads=num_threads,
        max_tokens=2048,
        temperature=getattr(args, "temperature", 0.0),
        top_p=getattr(args, "top_p", 1.0),
        repeat=1,
        num_shots=getattr(args, "gsm8k_num_shots", 5),
        gsm8k_data_path=_local_data_path(args),
        data_path=_local_data_path(args),
        response_answer_regex=getattr(args, "response_answer_regex", None),
        return_latency=False,
    )



def _resolve_num_samples(metrics: Dict[str, Any]) -> int:
    """Prefer the count actually scored by the evaluator, not the CLI request."""
    num_samples = metrics.get("num_examples")
    if num_samples is None:
        overall = metrics.get("Overall")
        if isinstance(overall, dict) and overall.get("num") is not None:
            num_samples = overall["num"]
    if num_samples is None:
        num_samples = metrics.get("n")
    try:
        return int(num_samples) if num_samples is not None else 0
    except (TypeError, ValueError):
        return 0


def run_accuracy_eval(args, base_url: str) -> AccuracyResult:
    """
    Run dataset accuracy via ``run_sgl_eval`` (gpqa / aime25 / aime26) or
    legacy ``run_eval`` (gsm8k / aime24 / mmmu).
    """
    import os

    hf_endpoint = getattr(args, "hf_endpoint", None) or os.environ.get("HF_ENDPOINT")
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint

    from sglang.test.run_eval import run_eval
    from sglang.test.sgl_eval_utils import run_sgl_eval

    dataset_name = args.dataset_name
    if dataset_name not in ACCURACY_DATASET_NAMES:
        raise ValueError(
            f"dataset '{dataset_name}' is not an accuracy dataset; "
            f"choose one of {sorted(ACCURACY_DATASET_NAMES)}"
        )

    validate_accuracy_dataset_path(dataset_name, getattr(args, "dataset_path", None))

    eval_name = resolve_eval_name(dataset_name)
    eval_args = _build_run_eval_args(args, base_url, eval_name)

    if uses_sgl_eval(eval_name):
        metrics = run_sgl_eval(eval_args)
    else:
        metrics = run_eval(eval_args)

    score = metrics.get("score", metrics.get("mean_score", metrics.get("accuracy")))
    if score is None:
        raise KeyError("accuracy metrics missing score")

    num_samples = _resolve_num_samples(metrics)

    return AccuracyResult(
        dataset=dataset_name,
        accuracy=float(score),
        num_samples=int(num_samples) if num_samples else 0,
        model=eval_args.model,
        eval_name=eval_name,
        latency=metrics.get("latency"),
        output_throughput=metrics.get("output_throughput"),
        extra={
            k: v
            for k, v in metrics.items()
            if k
            not in {
                "score",
                "accuracy",
                "latency",
                "output_throughput",
                "mean_score",
            }
        },
    )


def write_accuracy_result(
    result: AccuracyResult, output_path: Optional[str] = None
) -> str:
    path = output_path or f"accuracy_{result.dataset}.json"
    if not path:
        path = f"accuracy_{result.dataset}.json"

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(result.to_dict(), fh, indent=2)
        fh.write("\n")
    return str(out)
