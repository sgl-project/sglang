import numpy as np
import pybase64
import pytest
from sglang_router import mini_lb


def _b64(rows: np.ndarray) -> str:
    return pybase64.b64encode(rows.tobytes()).decode()


def test_base64_int32_payloads_splice_by_bytes():
    prefill = np.arange(6 * 2, dtype=np.int32)
    decode = np.full(10 * 2, -7, dtype=np.int32)
    meta = {"routed_experts": _b64(decode)}
    assert mini_lb._merge_routed_experts({"routed_experts": _b64(prefill)}, meta)
    assert meta["routed_experts"] == _b64(np.concatenate([prefill, decode[12:]]))


def test_zstd_payloads_merge_by_rows():
    codec = pytest.importorskip("sglang.srt.state_capturer.routed_experts_codec")
    encoder = codec.RoutedExpertsEncoder()
    rng = np.random.default_rng(0)
    prefill = rng.integers(0, 128, (6, 3, 2), dtype=np.uint8)
    decode = rng.integers(0, 128, (10, 3, 2), dtype=np.uint8)
    meta = {"routed_experts": encoder.encode(decode)}
    assert mini_lb._merge_routed_experts(
        {"routed_experts": encoder.encode(prefill)}, meta
    )
    np.testing.assert_array_equal(
        codec.decode_routed_experts(meta["routed_experts"]),
        np.concatenate([prefill, decode[6:]]),
    )
