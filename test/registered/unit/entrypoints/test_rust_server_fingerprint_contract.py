"""The Python launch inputs shared with Rust's render fingerprint helper."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import pytest

from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.rust_server import config as rust_config
from sglang.srt.rust_server.multimodal import RustMmAudioSpec, RustMmSpec
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _scheduler_for_typed_config(load_snapshot_writer=None):
    return SimpleNamespace(
        server_args=SimpleNamespace(
            enable_return_hidden_states=True,
            return_hidden_states_mode="last",
            engine_info_bootstrap_url="http://127.0.0.1:6789",
        ),
        model_config=SimpleNamespace(
            context_len=2048,
            vocab_size=1000,
            is_multimodal=False,
            is_image_understandable_model=False,
            is_audio_understandable_model=False,
            hf_config=SimpleNamespace(model_type=None, architectures=None),
            get_default_sampling_params=lambda: {},
        ),
        get_init_info=MagicMock(
            side_effect=AssertionError("typed config must not read late init info")
        ),
        kv_events_publisher=SimpleNamespace(
            local_kv_event_sources=MagicMock(
                return_value=[{"endpoint": "tcp://127.0.0.1:5557"}]
            )
        ),
        page_size=16,
        tree_cache=None,
        rust_server_tokenizer_path=lambda: "tokenizer",
        tokenizer=None,
        max_total_num_tokens=1024,
        max_req_len=1024,
        max_req_input_len=1018,
        load_snapshot_writer=load_snapshot_writer,
        rust_server_endpoints=[{"dp_rank": 0, "endpoint": "http://127.0.0.1:30000"}],
    )


@pytest.mark.parametrize("mode,expected", [("ignore", False), ("reject", True)])
def test_typed_config_forwards_fingerprint_policy(mode, expected):
    extension = MagicMock()
    with (
        get_context().override_server_args(on_fingerprint_mismatch=mode),
        get_parallel().override(attn_dp_rank=0, dp_rank=None),
        patch.object(rust_config, "compute_num_reserved_tokens", return_value=0),
        patch.object(rust_config, "_launch_server_info", return_value="{}"),
    ):
        rust_config._build_server_args(
            _scheduler_for_typed_config(), extension=extension
        )
    args = extension.ServerArgs.call_args.kwargs
    assert args["reject_fingerprint_mismatch"] is expected
    assert args["mm_render_config"] is None


@pytest.mark.parametrize("resample", [None, "aten_u8"], ids=["golden", "aten_u8"])
def test_typed_config_fingerprints_the_resolved_mm_pipeline(resample):
    # The processor's render_fingerprint test consumes this worker payload
    # and pins its SHA-256 for other rendering hosts.
    fixture = (
        Path(__file__).resolve().parents[4]
        / "rust/sglang-processor/tests/fixtures/render_fingerprint_mm_v1.json"
    )
    vector = json.loads(fixture.read_text(encoding="utf-8"))
    settings = vector["mm_render_config"]
    if resample is not None:
        settings["resample"] = resample
    scheduler = _scheduler_for_typed_config()
    scheduler.model_config.is_multimodal = True
    scheduler.model_config.context_len = vector["context_length"]
    extension = MagicMock()
    with (
        get_context().override_server_args(
            default_chat_template_kwargs=vector["default_chat_template_kwargs"],
            incremental_streaming_output=vector["incremental_streaming_output"],
            reasoning_parser=vector["reasoning_parser"],
        ),
        get_parallel().override(attn_dp_rank=0, dp_rank=None),
        patch.object(rust_config, "compute_num_reserved_tokens", return_value=0),
        patch.object(rust_config, "_launch_server_info", return_value="{}"),
    ):
        for feature_shm in (False, True):
            spec = msgspec.convert(dict(settings, feature_shm=feature_shm), RustMmSpec)
            rust_config._build_server_args(scheduler, extension=extension, mm_spec=spec)
            args = extension.ServerArgs.call_args.kwargs
            payload = json.loads(args["mm_render_config"])
            # Keep 1.0 distinguishable from 1 while allowing JSON key reordering.
            assert json.dumps(payload, sort_keys=True) == json.dumps(
                settings, sort_keys=True
            )
            assert (
                json.loads(args["default_chat_template_kwargs"])
                == vector["default_chat_template_kwargs"]
            )
            assert (
                args["incremental_streaming_output"]
                is vector["incremental_streaming_output"]
            )
            assert args["reasoning_parser"] == vector["reasoning_parser"]
            assert (
                extension.ModelConfig.call_args.kwargs["context_len"]
                == vector["context_length"]
            )


@pytest.mark.parametrize("max_frames", [480_000, 240_000])
def test_typed_config_fingerprints_the_resolved_audio_pipeline(max_frames):
    settings = {
        "max_frames": max_frames,
        "max_bytes": 1 << 20,
        "audio_token_id": 10,
        "audio_start_id": 11,
        "audio_end_id": 12,
    }
    scheduler = _scheduler_for_typed_config()
    scheduler.model_config.is_multimodal = True
    extension = MagicMock()
    with (
        get_context().override_server_args(on_fingerprint_mismatch="reject"),
        get_parallel().override(attn_dp_rank=0, dp_rank=None),
        patch.object(rust_config, "compute_num_reserved_tokens", return_value=0),
        patch.object(rust_config, "_launch_server_info", return_value="{}"),
    ):
        rust_config._build_server_args(
            scheduler, extension=extension, mm_spec=RustMmAudioSpec(**settings)
        )
    args = extension.ServerArgs.call_args.kwargs
    assert args["reject_fingerprint_mismatch"] is True
    assert json.loads(args["mm_render_config"]) == {"family": "qwen3_asr", **settings}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
