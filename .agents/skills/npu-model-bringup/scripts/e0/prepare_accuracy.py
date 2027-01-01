"""Run under the verified target container's Python; stdin carries only pinned GPQA data."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, distributions, version
from pathlib import Path


def install_missing(release):
    # A broken installation or missing entry point is not a clean environment.
    try:
        installed = version("evalscope")
    except PackageNotFoundError:
        pass
    else:
        sys.exit(
            f"EvalScope {installed} installed but CLI unavailable; check container PATH"
        )

    with tempfile.TemporaryDirectory() as scratch:
        constraints = Path(scratch) / "installed.txt"
        constraints.write_text(
            "".join(f"{d.name}=={d.version}\n" for d in distributions() if d.name),
            encoding="utf-8",
        )
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-input",
                "--no-cache-dir",
                "--constraint",
                str(constraints),
                f"evalscope=={release}",
            ],
            stdin=subprocess.DEVNULL,
            stdout=sys.stderr,
            check=True,
            timeout=1800,
        )


def verify_data(cfg):
    data = Path(cfg["dataset_dir"])
    source = data / "train.jsonl"
    if source.resolve() != source:
        sys.exit("Unsafe GPQA dataset path")
    if not source.exists():
        if data.exists() and (not data.is_dir() or any(data.iterdir())):
            sys.exit("Conflicting GPQA directory")
        raw = sys.stdin.buffer.read(4000001)
        if not raw:
            print("needs_data")
            sys.exit(0)
        if hashlib.sha256(raw).hexdigest() != cfg["sha256"]:
            sys.exit("GPQA transfer digest mismatch")
        data.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=data) as tmp:
            tmp.write(raw)
            tmp.flush()
            os.link(tmp.name, source)
    if (
        not source.is_file()
        or source.stat().st_size > 4000000
        or set(data.iterdir()) != {source}
    ):
        sys.exit("Invalid GPQA directory")
    if hashlib.sha256(source.read_bytes()).hexdigest() != cfg["sha256"]:
        sys.exit("GPQA-Diamond dataset digest mismatch")
    return data


def probe(cfg, cli, data):
    help_text = subprocess.run(
        [sys.executable, "-I", "-B", cli, "eval", "--help"],
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    ).stdout
    required = (
        "--judge ",
        "--no-timestamp",
        "--dataset-args",
        "--generation-config",
        "--eval-batch-size",
        "openai_api",
    )
    if not all(opt in help_text for opt in required):
        raise ValueError("Incompatible EvalScope CLI in the target container")

    from evalscope.api.registry import get_benchmark
    from evalscope.config import TaskConfig
    from evalscope.report.report import Report

    name = cfg["dataset"]
    config = TaskConfig(
        model="preflight",
        eval_type="openai_api",
        api_url="http://127.0.0.1:1/v1",
        datasets=[name],
        judge={"strategy": "rule"},
        dataset_args={name: {"local_path": str(data), "few_shot_num": 0}},
    )
    adapter = get_benchmark(name, config)
    if (
        adapter.dataset_id != str(data)
        or adapter.eval_split != "train"
        or adapter.metric_list != ["accuracy"]
        or config.judge.strategy != "rule"
        or "execution_summary" not in Report.model_fields
        or not Report.primary_metric
        or not callable(Report.from_json)
    ):
        raise ValueError("Incompatible EvalScope API in the target container")
    count = sum(len(part) for part in adapter.load_dataset().values())
    installed = version("evalscope")
    if count != cfg["samples"]:
        sys.exit("GPQA-Diamond sample count mismatch")
    print(json.dumps(dict(cfg, cli=cli, version=installed)))


def main():
    cfg = json.loads(sys.argv[1])
    cli = shutil.which("evalscope")
    if not cli and sys.argv[2] == "apply":
        install_missing(sys.argv[3])
        cli = shutil.which("evalscope")
    if not cli:
        sys.exit("Missing EvalScope CLI in the target container")
    data = verify_data(cfg)
    with tempfile.TemporaryDirectory() as home:
        os.environ.update(
            HOME=home,
            HF_HOME=home,
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            MODELSCOPE_CACHE=home,
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        )
        probe(cfg, cli, data)


if __name__ == "__main__":
    main()
