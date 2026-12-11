# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import os
import subprocess
import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock, patch

import meteorjson
import pytest

from sglang.multimodal_gen.apps.webui.minimax_h3 import (
    _generate_minimax_h3,
    build_minimax_h3_sampling_params_kwargs,
    minimax_h3_tasks_for_server,
)
from sglang.multimodal_gen.configs.task_type import DataType
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.request_validation import (
    minimax_h3_validate_canonical_request,
)


def _h3_kwargs(**overrides):
    values = {
        "prompt": "A quiet city street with synchronized ambient audio",
        "task": "t2va",
        "first_frame": None,
        "last_frame": None,
        "reference_image": None,
        "reference_video": None,
        "reference_audio": None,
        "seed": 42,
        "num_inference_steps": 50,
        "short_edge": 768,
        "aspect_ratio": "16:9",
        "duration_seconds": 5.0,
        "flow_shift": 12.0,
        "audio_flow_shift": 3.0,
    }
    values.update(overrides)
    return build_minimax_h3_sampling_params_kwargs(**values)


def test_h3_webui_tasks_follow_loaded_partition():
    assert minimax_h3_tasks_for_server(
        SimpleNamespace(model_variant="fl2va", model_subfolder=None)
    ) == ("t2va", "fl2va")
    assert minimax_h3_tasks_for_server(
        SimpleNamespace(model_variant="ref2va", model_subfolder=None)
    ) == ("ref2va",)
    assert minimax_h3_tasks_for_server(
        SimpleNamespace(model_variant="hybrid", model_subfolder=None)
    ) == ("t2va", "fl2va", "ref2va")
    assert minimax_h3_tasks_for_server(
        SimpleNamespace(model_variant="fl2va+ref2va", model_subfolder=None)
    ) == ("t2va", "fl2va", "ref2va")
    from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
        PiH3PipelineConfig,
    )

    assert minimax_h3_tasks_for_server(
        SimpleNamespace(
            model_variant="2step",
            model_subfolder=None,
            pipeline_config=PiH3PipelineConfig(),
        )
    ) == ("t2va", "fl2va")


def test_h3_t2va_uses_native_contract_without_generic_cfg_fields():
    kwargs = _h3_kwargs()

    assert kwargs["conditions"] == []
    assert kwargs["target"] == {
        "short_edge": 768,
        "aspect_ratio": "16:9",
        "duration_seconds": 5.0,
    }
    assert {
        "negative_prompt",
        "guidance_scale",
        "num_frames",
        "fps",
        "width",
        "height",
        "enable_teacache",
    }.isdisjoint(kwargs)
    assert minimax_h3_validate_canonical_request(**kwargs)["task"] == "t2va"


def test_h3_fl2va_maps_first_and_last_keyframes_in_order(tmp_path):
    first_frame = tmp_path / "first.png"
    kwargs = _h3_kwargs(
        task="fl2va",
        first_frame=first_frame,
        last_frame="https://example.com/last.png",
        aspect_ratio="auto",
    )

    assert kwargs["conditions"] == [
        {
            "type": "image",
            "uri": first_frame.resolve().as_uri(),
            "role": "keyframe",
            "frame_index": 0,
        },
        {
            "type": "image",
            "uri": "https://example.com/last.png",
            "role": "keyframe",
            "frame_index": -1,
        },
    ]
    canonical = minimax_h3_validate_canonical_request(**kwargs)
    assert [item["frame_index"] for item in canonical["conditions"]] == [0, -1]


def test_h3_ref2va_maps_multimodal_references_in_order():
    kwargs = _h3_kwargs(
        task="ref2va",
        reference_image="https://example.com/person.png",
        reference_video="https://example.com/motion.mp4",
        reference_audio="https://example.com/voice.wav",
    )

    assert [(item["type"], item["role"]) for item in kwargs["conditions"]] == [
        ("image", "reference"),
        ("video_audio", "reference"),
        ("audio", "reference"),
    ]
    assert minimax_h3_validate_canonical_request(**kwargs)["task"] == "ref2va"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"task": "fl2va"}, "requires a first frame"),
        ({"task": "ref2va"}, "requires a reference"),
        (
            {"task": "t2va", "reference_image": "https://example.com/a.png"},
            "does not accept conditioning media",
        ),
    ],
)
def test_h3_webui_rejects_invalid_task_media(overrides, message):
    with pytest.raises(ValueError, match=message):
        _h3_kwargs(**overrides)


def _video_request():
    return SimpleNamespace(
        data_type=DataType.VIDEO,
        fps=24,
        save_output=True,
        output_compression=50,
        x264_preset="ultrafast",
        output_file_path=Mock(return_value="/tmp/generated.mp4"),
    )


def test_h3_generation_runs_video_lifecycle_and_preserves_audio():
    server_args = SimpleNamespace(model_path="MiniMaxAI/MiniMax-H3")
    sampling_params = Mock()
    request = _video_request()
    result = SimpleNamespace(
        output=[object()],
        audio=object(),
        audio_sample_rate=24000,
        error=None,
    )

    with (
        patch(
            "sglang.multimodal_gen.apps.webui.minimax_h3."
            "SamplingParams.from_user_sampling_params_args",
            return_value=sampling_params,
        ),
        patch(
            "sglang.multimodal_gen.apps.webui.minimax_h3.prepare_request",
            return_value=request,
        ),
        patch(
            "sglang.multimodal_gen.apps.webui.minimax_h3.sync_scheduler_client.forward",
            return_value=result,
        ),
        patch(
            "sglang.multimodal_gen.apps.webui.minimax_h3.save_outputs",
            return_value=["/tmp/generated.mp4"],
        ) as save_outputs,
    ):
        output = _generate_minimax_h3(server_args, {"prompt": "test"})

    assert output == "/tmp/generated.mp4"
    sampling_params.prepare_video_request_for_queue.assert_called_once_with(request)
    sampling_params.validate_video_final_outputs.assert_called_once_with(
        ["/tmp/generated.mp4"], request
    )
    sampling_params.cleanup_video_request.assert_called_once_with(request)
    assert save_outputs.call_args.kwargs["audio"] is result.audio
    assert save_outputs.call_args.kwargs["audio_sample_rate"] == 24000
    assert save_outputs.call_args.kwargs["x264_preset"] == "ultrafast"


def test_h3_generation_cleans_up_after_scheduler_error():
    server_args = SimpleNamespace(model_path="MiniMaxAI/MiniMax-H3")
    sampling_params = Mock()
    request = _video_request()

    with (
        patch(
            "sglang.multimodal_gen.apps.webui.minimax_h3."
            "SamplingParams.from_user_sampling_params_args",
            return_value=sampling_params,
        ),
        patch(
            "sglang.multimodal_gen.apps.webui.minimax_h3.prepare_request",
            return_value=request,
        ),
        patch(
            "sglang.multimodal_gen.apps.webui.minimax_h3.sync_scheduler_client.forward",
            return_value=SimpleNamespace(error="generation failed"),
        ),
        pytest.raises(RuntimeError, match="generation failed"),
    ):
        _generate_minimax_h3(server_args, {"prompt": "test"})

    sampling_params.cleanup_video_request.assert_called_once_with(request)


def _webui_install(case):
    """`sys.modules` entries that make Gradio and its `import orjson` resolve as
    in a real install; building the UI fails the test."""
    if case == "missing gradio":
        return {"gradio": None}
    gradio = types.ModuleType("gradio")
    gradio.Blocks = Mock(side_effect=AssertionError("the UI was built"))
    if case == "meteorjson redirect":
        return {"gradio": gradio, "orjson": meteorjson}
    return {"gradio": gradio, "orjson": types.ModuleType("orjson")}


_INSTALL_HINT = "pip install gradio==6.1.0 'meteorjson[orjson]>=3.13.0,<4'"


@pytest.mark.parametrize(
    "case, reason",
    [
        ("real orjson", r"needs the meteorjson\[orjson\] extra"),
        ("missing gradio", "could not import Gradio"),
    ],
)
def test_webui_check_refuses_unsafe_installs(case, reason):
    from sglang.multimodal_gen.apps.webui import require_gradio_json_redirect

    with (
        patch.dict(sys.modules, _webui_install(case)),
        pytest.raises(RuntimeError, match=reason) as refused,
    ):
        require_gradio_json_redirect()

    assert _INSTALL_HINT in str(refused.value)


def test_webui_check_allows_the_meteorjson_redirect():
    from sglang.multimodal_gen.apps.webui import require_gradio_json_redirect

    with patch.dict(sys.modules, _webui_install("meteorjson redirect")):
        require_gradio_json_redirect()


@pytest.mark.parametrize("minimax_h3", [False, True])
def test_exported_launcher_refuses_before_starting_either_ui(minimax_h3):
    from sglang.multimodal_gen.apps import webui
    from sglang.multimodal_gen.apps.webui import main as webui_main

    with (
        patch.dict(sys.modules, _webui_install("real orjson")),
        patch.object(webui_main, "is_minimax_h3", return_value=minimax_h3) as choose,
        patch.object(webui_main, "run_minimax_h3_webui") as minimax_ui,
        patch.object(webui_main, "sync_scheduler_client") as scheduler,
        pytest.raises(RuntimeError, match=r"meteorjson\[orjson\]"),
    ):
        webui.run_sgl_diffusion_webui(SimpleNamespace(model_path="org/model"))

    choose.assert_not_called()
    minimax_ui.assert_not_called()
    scheduler.initialize.assert_not_called()


def test_exported_launcher_starts_the_ui_with_the_meteorjson_redirect():
    from sglang.multimodal_gen.apps import webui
    from sglang.multimodal_gen.apps.webui import main as webui_main

    server_args = SimpleNamespace(model_path="org/model")
    with (
        patch.dict(sys.modules, _webui_install("meteorjson redirect")),
        patch.object(webui_main, "is_minimax_h3", return_value=True),
        patch.object(webui_main, "run_minimax_h3_webui") as minimax_ui,
    ):
        webui.run_sgl_diffusion_webui(server_args)

    minimax_ui.assert_called_once_with(server_args)


@pytest.mark.parametrize("case", ["real orjson", "missing gradio"])
def test_serve_refuses_before_launching_anything(case):
    from sglang.multimodal_gen.runtime.entrypoints.cli import serve

    with (
        patch.dict(sys.modules, _webui_install(case)),
        patch.object(
            serve.ServerArgs,
            "from_cli_args",
            return_value=SimpleNamespace(webui=True),
        ),
        patch.object(serve, "dispatch_launch") as launch,
        patch.object(serve, "run_sgl_diffusion_webui") as run_webui,
        pytest.raises(RuntimeError, match="pip install gradio"),
    ):
        serve.execute_serve_cmd(SimpleNamespace(), [])

    launch.assert_not_called()
    run_webui.assert_not_called()


# Serves Gradio's /config and counts which module's `dumps` rendered it.
_GRADIO_PROBE = """
import json, sys
from sglang.srt.utils.json_response import orjson_import_is_safe
safe = orjson_import_is_safe()
import gradio as gr
from fastapi import FastAPI
from fastapi.testclient import TestClient
calls = {}
modules = (sys.modules.get("orjson"), sys.modules.get("meteorjson"))
for module in {id(m): m for m in modules if m is not None}.values():
    def counted(*args, _dumps=module.dumps, _name=module.__name__, **kwargs):
        calls[_name] = calls.get(_name, 0) + 1
        return _dumps(*args, **kwargs)
    module.dumps = counted
with gr.Blocks() as demo:
    gr.Textbox(label="prompt")
app = gr.mount_gradio_app(FastAPI(), demo, path="/")
status = TestClient(app).get("/config").status_code
print(json.dumps({"safe": safe, "status": status, "calls": calls}))
"""


@pytest.mark.skipif(
    importlib.util.find_spec("gradio") is None, reason="gradio is not installed"
)
def test_gradio_renders_with_the_module_the_webui_check_reports():
    """In a fresh interpreter, where the meteorjson[orjson] startup hook decides
    what Gradio's ``import orjson`` returns."""
    result = subprocess.run(
        [sys.executable, "-c", _GRADIO_PROBE],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "GRADIO_ANALYTICS_ENABLED": "False"},
    )
    assert result.returncode == 0, result.stderr[-2000:]
    probe = json.loads(result.stdout.strip().splitlines()[-1])

    assert probe["status"] == 200
    if probe["safe"]:
        assert probe["calls"].get("orjson", 0) == 0
        assert probe["calls"].get("meteorjson", 0) > 0
    else:
        assert probe["calls"].get("orjson", 0) > 0
