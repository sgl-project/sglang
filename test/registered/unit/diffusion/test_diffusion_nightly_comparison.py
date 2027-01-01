import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_script(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = _load_script(
    "diffusion_nightly_runner",
    "scripts/ci/utils/diffusion/run_comparison.py",
)
dashboard = _load_script(
    "diffusion_nightly_dashboard",
    "scripts/ci/utils/diffusion/generate_diffusion_dashboard.py",
)
bench_helper = _load_script(
    "bench_diffusion_denoise",
    "python/sglang/multimodal_gen/.agents/skills/"
    "sglang-diffusion-benchmark-profile/scripts/bench_diffusion_denoise.py",
)


def test_sglang_launch_is_exactly_the_recipe():
    # An outside benchmark launches the published recipe as-is, so the harness
    # must not add shape-specific warmup flags of its own.
    case = {
        "model": "example/model",
        "num_gpus": 2,
        "width": 768,
        "height": 512,
        "num_frames": 121,
    }
    command = runner._build_sglang_cmd(
        case,
        {"serve_args": "--warmup-mode server --tp-size 2"},
        30000,
    )

    assert "--warmup-resolutions" not in command
    assert "--warmup-num-frames" not in command
    assert command[-4:] == ["--warmup-mode", "server", "--tp-size", "2"]


def test_requests_of_a_run_never_repeat_an_input(monkeypatch):
    # sglang reuses the encodings of inputs it has seen, so a repeated prompt
    # or image would time that reuse instead of the encoders
    buffer = io.BytesIO()
    Image.new("RGB", (1024, 704), (200, 100, 50)).save(buffer, format="PNG")
    monkeypatch.setattr(runner, "_cached_ref_image", buffer.getvalue())
    monkeypatch.setattr(runner, "_ref_image_variants", {})
    case = {"prompt": "Make the cat wear a red hat"}

    requests = [runner._request_case(case, index) for index in range(10)]
    prompts = [request["prompt"] for request in requests]
    downscaled = [
        Image.open(
            io.BytesIO(runner._get_ref_image_variant({}, request["input_variant"]))
        )
        .resize((256, 176), Image.BICUBIC)
        .tobytes()
        for request in requests
    ]

    assert len(set(prompts)) == len(set(downscaled)) == 10
    assert len({len(prompt) for prompt in prompts}) == 1
    assert case == {"prompt": "Make the cat wear a red hat"}


class _FakeResponse:
    def __init__(self, payload=None, content=b""):
        self._payload = payload
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


@pytest.mark.parametrize("task", ["text-to-video", "image-to-video"])
def test_sglang_video_latency_includes_polling_and_download(monkeypatch, task):
    """Video jobs reject image response formats and serve bytes via /content."""
    statuses = iter(["queued", "in_progress", "completed"])
    fetched = []

    class FakeRequests:
        @staticmethod
        def post(url, *, json=None, data=None, files=None, timeout=None):
            assert url == "http://host/v1/videos"
            assert "response_format" not in (json if json is not None else data)
            return _FakeResponse({"id": "job-1"})

        @staticmethod
        def get(url, timeout=None):
            fetched.append(url)
            if url.endswith("/content"):
                return _FakeResponse(content=b"mp4-bytes")
            return _FakeResponse({"status": next(statuses)})

    sleeps = []
    monkeypatch.setattr(runner, "requests", FakeRequests)
    monkeypatch.setattr(runner.time, "sleep", sleeps.append)
    monkeypatch.setattr(runner, "_cached_ref_image", b"ref")
    case = {
        "model": "example/model",
        "prompt": "p",
        "width": 64,
        "height": 64,
        "task": task,
        "reference_image": task == "image-to-video",
    }

    latency = runner.send_request("http://host", case)

    assert latency >= 0
    assert fetched[-1] == "http://host/v1/videos/job-1/content"
    assert fetched.count("http://host/v1/videos/job-1") == 3
    assert sleeps == [runner.POLL_INTERVAL_S] * 2


def test_explicit_server_warmup_shape_is_preserved():
    case = {
        "model": "example/model",
        "num_gpus": 1,
        "width": 1024,
        "height": 1024,
        "num_frames": 81,
    }
    command = runner._build_sglang_cmd(
        case,
        {
            "serve_args": (
                "--warmup-mode server --warmup-resolutions 512x512 "
                "--warmup-num-frames 25"
            )
        },
        30000,
    )

    assert command.count("--warmup-resolutions") == 1
    assert command.count("--warmup-num-frames") == 1
    assert command[command.index("--warmup-resolutions") + 1] == "512x512"
    assert command[command.index("--warmup-num-frames") + 1] == "25"


def test_health_wait_fails_fast_when_the_server_exits(monkeypatch):
    class ExitedProc:
        returncode = 1

        def poll(self):
            return self.returncode

    def unreachable(*args, **kwargs):
        raise runner.requests.exceptions.ConnectionError("refused")

    monkeypatch.setattr(runner.requests, "get", unreachable)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    try:
        runner.wait_for_health("http://host:1", proc=ExitedProc(), timeout=3600)
    except RuntimeError as e:
        assert "exited with code 1" in str(e)
    else:
        raise AssertionError("wait_for_health should fail once the server exits")


@pytest.mark.parametrize(
    "serve_args, output_root",
    [("", "outputs"), ("--output-path 'model outputs'", "model outputs")],
)
def test_sglang_archives_perf_dumps_from_server_output_root(
    monkeypatch, tmp_path, serve_args, output_root
):
    monkeypatch.chdir(tmp_path)
    log_dir = tmp_path / "comparison-logs"
    log_dir.mkdir()
    monkeypatch.setattr(runner, "_cleanup_sglang_processes", lambda: None)
    monkeypatch.setattr(runner, "_require_ports_available", lambda ports: None)
    monkeypatch.setattr(runner, "wait_for_health", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "kill_server", lambda proc: None)
    monkeypatch.setattr(
        runner.subprocess,
        "Popen",
        lambda *args, **kwargs: SimpleNamespace(stdout=io.StringIO()),
    )

    def record_request(*args, perf_dump_path):
        path = Path(perf_dump_path)
        assert path.is_relative_to(tmp_path / output_root)
        path.write_text('{"total_duration_ms": 250}')
        return 0.5

    monkeypatch.setattr(runner, "send_request", record_request)
    case = dict(
        id="sample",
        model="example/model",
        task="text-to-image",
        num_gpus=1,
        prompt="test",
    )
    result = runner.run_single(
        case,
        "sglang",
        {"serve_args": serve_args},
        30000,
        log_dir,
        measurement_repeats=2,
    )

    assert result["error"] is None
    assert result["first_request_latency_s"] == 0.5
    assert result["server_latency_samples_s"] == [0.25, 0.25]
    for sample in ("first", "measured", "measured_2"):
        dump = log_dir / f"perf_sample_{sample}.json"
        assert json.loads(dump.read_text())["total_duration_ms"] == 250


def test_video_status_polls_are_summarized_only_in_console(
    monkeypatch, tmp_path, capsys
):
    poll = 'INFO: 127.0.0.1:1 - "GET /v1/videos/test HTTP/1.1" 200 OK\n'
    colored = poll.replace("GET", "\x1b[1mGET").replace('1.1"', '1.1\x1b[0m"')
    download = poll.replace("/test ", "/test/content ")
    failed = poll.replace("200 OK", "404 Not Found")
    raw = poll + colored + download + failed
    monkeypatch.setattr(
        runner.subprocess,
        "Popen",
        lambda *a, **kw: SimpleNamespace(stdout=io.StringIO(raw)),
    )
    monkeypatch.setattr(runner, "wait_for_health", lambda *a, **kw: None)
    monkeypatch.setattr(runner, "kill_server", lambda proc: None)
    monkeypatch.setattr(runner, "send_request", lambda *a, **kw: 0.5)
    case = {"id": "sample", "model": "test", "task": "text-to-video", "prompt": "test"}
    result = runner.run_single(case, "vllm-omni", {}, 30000, tmp_path)

    assert result["error"] is None
    assert (tmp_path / "sample_vllm-omni.log").read_text() == raw
    console = capsys.readouterr().out
    assert poll not in console and colored not in console
    assert download in console and failed in console
    assert "2 successful video status polls" in console


def test_perf_dump_summary_uses_medians():
    perf_dumps = [
        {
            "total_duration_ms": 1000.0,
            "steps": [
                {"name": "TextEncodingStage", "duration_ms": 100.0},
                {"name": "DenoisingStage", "duration_ms": 800.0},
            ],
            "denoise_steps_ms": [{"duration_ms": 8.0}, {"duration_ms": 10.0}],
        },
        {
            "total_duration_ms": 3000.0,
            "steps": [
                {"name": "TextEncodingStage", "duration_ms": 300.0},
                {"name": "DenoisingStage", "duration_ms": 2400.0},
            ],
            "denoise_steps_ms": [{"duration_ms": 30.0}],
        },
        {
            "total_duration_ms": 1100.0,
            "steps": [
                {"name": "TextEncodingStage", "duration_ms": 110.0},
                {"name": "DenoisingStage", "duration_ms": 880.0},
            ],
            "denoise_steps_ms": [{"duration_ms": 11.0}],
        },
    ]

    summary = runner._summarize_perf_dumps(perf_dumps)

    assert summary["server_latency_s"] == 1.1
    assert summary["server_stage_medians_ms"] == {
        "DenoisingStage": 880.0,
        "TextEncodingStage": 110.0,
    }
    assert summary["median_denoise_step_ms"] == 10.5


def test_dashboard_uses_historical_median_and_shows_server_breakdown():
    current = {
        "timestamp": "2026-09-04T00:00:00+00:00",
        "commit_sha": "abcdef123456",
        "methodology": "client-e2e-v1",
        "warmup_requests": 1,
        "results": [
            {
                "case_id": "example",
                "framework": "sglang",
                "model": "example/model",
                "first_request_latency_s": 25.0,
                "latency_s": 10.4,
                "latency_samples_s": [10.3, 10.4, 10.5],
                "measurement_count": 3,
                "server_latency_samples_s": [9.9, 10.0],
                "server_latency_s": 10.0,
                "missing_perf_dumps": 1,
                "server_stage_medians_ms": {
                    "TextEncodingStage": 100.0,
                    "DenoisingStage": 9800.0,
                    "DecodingStage": 100.0,
                },
                "median_denoise_step_ms": 196.0,
            }
        ],
    }
    history = [
        {
            "methodology": "client-e2e-v1",
            "warmup_requests": 1,
            "results": [
                {
                    "case_id": "example",
                    "framework": "sglang",
                    "latency_s": value,
                }
            ],
        }
        for value in (10.0, 30.0, 9.8)
    ]

    baseline, count = dashboard._historical_latency_baseline(
        "example", "sglang", history
    )
    markdown, alerts = dashboard.generate_dashboard(current, history)

    assert baseline == 10.0
    assert count == 3
    assert alerts == []
    assert "Incomplete Server Telemetry" in markdown
    assert "**model**: 2/3 server samples available" in markdown
    assert "| model | ✅ | 3 | 2/3 | 25.00 | **10.40** |" in markdown
    assert "Methodology `client-e2e-v1`" in markdown
    assert "## SGLang Server-Side Breakdown" in markdown
    assert "| model | 10.00 | 0.10 | 9.80 | 0.10 | 196.00 |" in markdown


@pytest.mark.parametrize(
    "current_metadata,history_metadata,comparable",
    [
        ({}, {}, True),
        ({"benchmark_ref": "main"}, {"benchmark_ref": "main"}, True),
        ({"benchmark_ref": "main"}, {"benchmark_ref": "release/v1.0.0"}, False),
        ({"benchmark_ref": "main"}, {}, False),
        ({"methodology": "client-e2e-v1", "warmup_requests": 1}, {}, False),
        ({}, {"methodology": "client-e2e-v1", "warmup_requests": 1}, False),
        (
            {"methodology": "client-e2e-v1", "warmup_requests": 1},
            {"methodology": "client-e2e-v2", "warmup_requests": 1},
            False,
        ),
        (
            {"methodology": "client-e2e-v1", "warmup_requests": 1},
            {"methodology": "client-e2e-v1", "warmup_requests": 0},
            False,
        ),
        (
            {"methodology": "client-e2e-v1", "warmup_requests": 1},
            {"methodology": "client-e2e-v1", "warmup_requests": 1},
            True,
        ),
    ],
)
def test_dashboard_compares_only_matching_measurements(
    current_metadata, history_metadata, comparable, tmp_path
):
    current = {
        **current_metadata,
        "results": [
            {
                "case_id": "example",
                "framework": "sglang",
                "model": "example/model",
                "latency_s": 12.0,
            }
        ],
    }
    history = [
        {
            **history_metadata,
            "results": [
                {"case_id": "example", "framework": "sglang", "latency_s": 10.0}
            ],
        }
    ]
    charts_dir = tmp_path / "charts"

    markdown, alerts = dashboard.generate_dashboard(
        current, history, str(charts_dir) if not comparable else None
    )

    assert bool(alerts) == comparable
    risk = "⚠️" if comparable else "Not assessed (no baseline)"
    assert f"| model | {risk} |" in markdown
    assert ("Performance Regression Detected" in markdown) == comparable
    assert ("Excluded 1 historical run(s)" in markdown) != comparable
    assert not charts_dir.exists()


def test_dashboard_filters_before_limiting_baseline_window():
    metadata = {"methodology": "client-e2e-v1", "warmup_requests": 1}
    current = {
        **metadata,
        "results": [
            {
                "case_id": "example",
                "framework": "sglang",
                "model": "example/model",
                "latency_s": 12.0,
            }
        ],
    }
    incompatible = {
        "results": [{"case_id": "example", "framework": "sglang", "latency_s": 30.0}]
    }
    comparable = {
        **metadata,
        "results": [{"case_id": "example", "framework": "sglang", "latency_s": 10.0}],
    }
    history = [incompatible] * dashboard.HISTORICAL_BASELINE_RUNS + [comparable]

    markdown, alerts = dashboard.generate_dashboard(current, history)

    assert len(alerts) == 1
    assert "+20.0% vs 1-run median" in alerts[0]
    assert "1-run median 10.00s" in markdown


def test_dashboard_risk_uses_only_comparisons_for_the_same_case():
    def result(case, framework, latency):
        return dict(case_id=case, model=case, framework=framework, latency_s=latency)

    current = {
        "results": [
            result("missing", "sglang", 10),
            result("missing", "vllm-omni", None),
            result("new", "sglang", 10),
            result("regressed", "sglang", 12),
            result("regressed", "vllm-omni", 8),
            result("broken", "sglang", None),
            result("broken", "vllm-omni", 8),
            result("slower", "sglang", 10),
            result("slower", "vllm-omni", 8),
            result("advantage", "sglang", 8),
            result("advantage", "vllm-omni", 10),
            result("strong", "sglang", 7),
            result("strong", "vllm-omni", 10),
        ],
    }
    history = [
        {
            "results": [
                result("missing", "sglang", None),
                result("regressed", "sglang", 10),
            ]
        }
    ]

    markdown, alerts = dashboard.generate_dashboard(current, history)

    for case, risk in {
        "missing": "Not assessed (no baseline)",
        "new": "Not assessed (no baseline)",
        "regressed": "⚠️",
        "broken": "❌",
        "slower": "🔴",
        "advantage": "🟡",
        "strong": "🟢",
    }.items():
        assert f"| {case} | {risk} |" in markdown
    assert [reason.split(":")[0] for reason in alerts] == [
        "regressed",
        "broken",
        "slower",
    ]


@pytest.mark.parametrize("model_key", ["flux3-base", "flux3-distilled"])
def test_bench_helper_counts_flux3_image_denoise_stage_without_step_timings(
    model_key, monkeypatch, tmp_path, capsys
):
    """Flux3ImagePipeline logs Flux3ImageDenoiseStage with empty denoise_steps_ms;
    the benchmark helper must report its stage duration rather than n/a."""
    monkeypatch.setenv("HF_TOKEN", "test-token")
    perf_dump = {
        "total_duration_ms": 310.79,
        "steps": [
            {"name": "Flux3ImageTextEncodeStage", "duration_ms": 22.72},
            {"name": "Flux3ImageConditionEncodeStage", "duration_ms": 0.02},
            {"name": "Flux3ImageDenoiseStage", "duration_ms": 244.19},
            {"name": "Flux3ImageDecodeStage", "duration_ms": 45.51},
        ],
        "denoise_steps_ms": [],
        "memory_checkpoints": {
            "after_Flux3ImageDenoiseStage": {"peak_reserved_mb": 17654.0},
        },
    }

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            perf_path = Path(cmd[cmd.index("--perf-dump-path") + 1])
            output_dir = Path(cmd[cmd.index("--output-path") + 1])
            output_name = cmd[cmd.index("--output-file-name") + 1]
            perf_path.write_text(json.dumps(perf_dump), encoding="utf-8")
            (output_dir / f"{output_name}.png").write_bytes(b"png")
            self.stdout = io.StringIO("")

        def poll(self):
            return 0

        def wait(self):
            return 0

    monkeypatch.setattr(bench_helper.subprocess, "Popen", FakePopen)

    result = bench_helper._run_benchmark_once_impl(
        model_key,
        "baseline",
        tmp_path,
        cuda_visible_devices="0",
    )

    assert result["error"] is False
    assert result["denoise_latency_s"] == pytest.approx(0.24419)
    assert result["e2e_latency_s"] == pytest.approx(0.31079)
    assert result["peak_memory_gb"] == pytest.approx(17654.0 / 1024.0)

    capsys.readouterr()
    bench_helper.print_results_table([result])
    table_lines = [
        line for line in capsys.readouterr().out.splitlines() if model_key in line
    ]
    assert len(table_lines) == 1
    assert "0.24" in table_lines[0]
    assert "n/a" not in table_lines[0]


def test_bench_helper_denoise_stage_aggregation_excludes_setup_stages(tmp_path):
    """Setup stages ending in BeforeDenoisingStage/BeforeDenoiseStage must stay
    excluded while genuine denoise/refinement stages sum and step fallback works."""
    multi_stage_dump = tmp_path / "multi_stage.json"
    multi_stage_dump.write_text(
        json.dumps(
            {
                "total_duration_ms": 2000.0,
                "steps": [
                    {
                        "name": "QwenImageLayeredBeforeDenoisingStage",
                        "duration_ms": 120.0,
                    },
                    {"name": "CustomBeforeDenoiseStage", "duration_ms": 80.0},
                    {"name": "LTX2AVDenoisingStage", "duration_ms": 1100.0},
                    {"name": "LTX2RefinementStage", "duration_ms": 400.0},
                    {"name": "DecodingStage", "duration_ms": 300.0},
                ],
                "denoise_steps_ms": [],
                "memory_checkpoints": {},
            }
        ),
        encoding="utf-8",
    )
    assert bench_helper._parse_perf_dump(multi_stage_dump)[
        "denoise_latency_s"
    ] == pytest.approx(1.5)

    fallback_dump = tmp_path / "fallback.json"
    fallback_dump.write_text(
        json.dumps(
            {
                "total_duration_ms": 500.0,
                "steps": [
                    {
                        "name": "QwenImageLayeredBeforeDenoisingStage",
                        "duration_ms": 120.0,
                    },
                    {"name": "Flux3BeforeDenoiseStage", "duration_ms": 80.0},
                    {"name": "DecodingStage", "duration_ms": 50.0},
                ],
                "denoise_steps_ms": [
                    {"step": 0, "duration_ms": 100.0},
                    {"step": 1, "duration_ms": 150.0},
                ],
                "memory_checkpoints": {},
            }
        ),
        encoding="utf-8",
    )
    assert bench_helper._parse_perf_dump(fallback_dump)[
        "denoise_latency_s"
    ] == pytest.approx(0.25)

    setup_only_dump = tmp_path / "setup_only.json"
    setup_only_dump.write_text(
        json.dumps(
            {
                "total_duration_ms": 250.0,
                "steps": [
                    {
                        "name": "QwenImageLayeredBeforeDenoisingStage",
                        "duration_ms": 120.0,
                    },
                    {"name": "Flux3BeforeDenoiseStage", "duration_ms": 80.0},
                ],
                "denoise_steps_ms": [],
                "memory_checkpoints": {},
            }
        ),
        encoding="utf-8",
    )
    assert bench_helper._parse_perf_dump(setup_only_dump)["denoise_latency_s"] is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
