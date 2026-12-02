"""Unit tests for try_detect_fp4_experts (DeepSeek V4 routed-expert layout).

Regression tests for https://github.com/sgl-project/sglang/issues/44810:
a training-exported BF16 DeepSeek-V4 checkpoint has no `quantization_config`,
so ModelConfig falls back to the SGLANG_DSV4_FP4_EXPERTS env default (True)
unless the detector explicitly returns False for unquantized dtypes.
"""

import json
import logging
import os
import struct
from unittest.mock import patch

import pytest

from sglang.srt.configs.deepseek_v4 import try_detect_fp4_experts
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_EXPERT_KEY = "model.layers.0.mlp.experts.0.w1.weight"


def _make_checkpoint(tmp_path, dtype: str) -> str:
    """Build a minimal fake checkpoint dir with one safetensors shard whose
    header declares one routed-expert weight tensor of the given dtype."""
    header = json.dumps({_EXPERT_KEY: {"dtype": dtype, "shape": [2048, 4096]}}).encode()
    shard = os.path.join(str(tmp_path), "model.safetensors")
    with open(shard, "wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
    return str(tmp_path)


@pytest.mark.parametrize("dtype", ["BF16", "F16", "F32"], ids=["bf16", "f16", "f32"])
def test_unquantized_expert_dtype_detects_not_fp4(tmp_path, dtype):
    """Unquantized checkpoints must route to the unquantized expert path."""
    assert try_detect_fp4_experts(_make_checkpoint(tmp_path, dtype)) is False


@pytest.mark.parametrize(
    "dtype,expected", [("U8", True), ("I8", True), ("F4", True), ("F8_E4M3", False)]
)
def test_quantized_expert_dtype_detection_unchanged(tmp_path, dtype, expected):
    """Genuine MXFP4-packed checkpoints keep True; FP8-converted keep False."""
    assert try_detect_fp4_experts(_make_checkpoint(tmp_path, dtype)) is expected


def test_unreadable_header_returns_none(tmp_path):
    """None (fall back to the user/env default) when there is nothing to probe."""
    assert try_detect_fp4_experts(os.path.join(str(tmp_path), "does-not-exist")) is None
    assert try_detect_fp4_experts(str(tmp_path)) is None  # no safetensors shard


def test_index_without_local_shard_returns_none_without_warning(tmp_path, caplog):
    """Metadata-only dir (index.json present, *.safetensors absent) returns None cleanly."""
    index_path = os.path.join(str(tmp_path), "model.safetensors.index.json")
    with open(index_path, "w") as f:
        json.dump(
            {"weight_map": {_EXPERT_KEY: "model-00009-of-00048.safetensors"}},
            f,
        )

    with caplog.at_level(logging.WARNING, logger="sglang.srt.configs.deepseek_v4"):
        assert try_detect_fp4_experts(str(tmp_path)) is None
    assert not caplog.records


@pytest.mark.parametrize(
    "dtype,expected", [("U8", True), ("F8_E4M3", False), ("BF16", False)]
)
def test_runai_sharded_remote_header_probe(tmp_path, dtype, expected):
    """RunAI metadata cache + remote object-storage URI probes the target shard header."""
    index_path = os.path.join(str(tmp_path), "model.safetensors.index.json")
    with open(index_path, "w") as f:
        json.dump(
            {"weight_map": {_EXPERT_KEY: "model-00009-of-00048.safetensors"}},
            f,
        )

    probed_uris = []

    def _fake_read_header(uri: str) -> dict:
        probed_uris.append(uri)
        return {_EXPERT_KEY: {"dtype": dtype, "shape": [2048, 4096]}}

    with patch(
        "sglang.srt.utils.runai_utils.read_safetensors_header",
        side_effect=_fake_read_header,
    ):
        result = try_detect_fp4_experts(
            str(tmp_path),
            weights_path="s3://my-bucket/deepseek-v4/",
        )

    assert result is expected
    assert probed_uris == [
        "s3://my-bucket/deepseek-v4/model-00009-of-00048.safetensors"
    ]


def test_runai_unindexed_remote_header_probe(tmp_path):
    """Without index.json, RunAI remote probing falls back to listing remote shards."""
    probed_uris = []

    def _fake_read_header(uri: str) -> dict:
        probed_uris.append(uri)
        return {_EXPERT_KEY: {"dtype": "F8_E4M3", "shape": [2048, 4096]}}

    with (
        patch(
            "sglang.srt.utils.runai_utils.list_safetensors",
            return_value=[
                "gs://bucket/dsv4/model-00002-of-00002.safetensors",
                "gs://bucket/dsv4/model-00001-of-00002.safetensors",
            ],
        ),
        patch(
            "sglang.srt.utils.runai_utils.read_safetensors_header",
            side_effect=_fake_read_header,
        ),
    ):
        result = try_detect_fp4_experts(
            str(tmp_path),
            weights_path="gs://bucket/dsv4",
        )

    assert result is False
    assert probed_uris == ["gs://bucket/dsv4/model-00001-of-00002.safetensors"]


def test_runai_read_safetensors_header_local_file(tmp_path):
    """Verify read_safetensors_header against real runai_model_streamer.FileStreamer."""
    pytest.importorskip("runai_model_streamer")
    from sglang.srt.utils.runai_utils import read_safetensors_header

    ckpt_dir = _make_checkpoint(tmp_path, "F8_E4M3")
    shard = os.path.join(ckpt_dir, "model.safetensors")
    header = read_safetensors_header(shard)
    assert header[_EXPERT_KEY]["dtype"] == "F8_E4M3"


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
