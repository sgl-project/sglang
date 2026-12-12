"""When Inkling2's gated decode takes the ROCm split-KV kernel: the init-time
thresholds (model, architecture, determinism, DCP, KV dtype) and the per-call rule
(gated decode only, per-layer-type batch threshold)."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.triton_backend_hip import (
    split_decode_min_bs,
    takes_split_decode,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _min_bs(**overrides):
    args = dict(
        is_inkling2=True,
        is_gfx95=True,
        deterministic=False,
        dcp_size=1,
        kv_cache_dtype=torch.bfloat16,
    )
    return split_decode_min_bs(**(args | overrides))


def test_split_decode_thresholds():
    """Global layers from 16 requests, window layers from 64 (the gfx950 sweep), and
    never where the kernel was not tuned or cannot read the cache."""
    assert _min_bs() == (16, 64)
    assert _min_bs(kv_cache_dtype=torch.float16) == (16, 64)
    assert _min_bs(is_inkling2=False) is None
    assert _min_bs(is_gfx95=False) is None
    assert _min_bs(deterministic=True) is None
    assert _min_bs(dcp_size=2) is None
    # no K / V descale in the kernel: an FP8 cache keeps decode_attention_fwd
    assert _min_bs(kv_cache_dtype=torch.float8_e4m3fn) is None
    assert _min_bs(kv_cache_dtype=torch.float8_e5m2) is None


@pytest.mark.parametrize("window", [None, -1, 512])
def test_takes_split_decode(window):
    """Only gated decode (relative bias, gate + sink, no LSE, sinks or soft-cap) from
    the layer type's threshold up; the gate off disables it everywhere."""
    decode = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True))
    extend = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: False))
    layer = SimpleNamespace(k_scale=None, sliding_window_size=window)
    threshold = 64 if window == 512 else 16

    def takes(bs, min_bs=(16, 64), fb=decode, rel_bias=object(), **kw):
        args = (
            dict(
                gate_sink=(object(), object()),
                return_lse=False,
                logits_soft_cap=0.0,
                sinks=None,
            )
            | kw
        )
        return takes_split_decode(
            SimpleNamespace(split_decode_min_bs=min_bs),
            q=torch.empty(bs, 1),
            layer=layer,
            forward_batch=fb,
            rel_bias=rel_bias,
            **args,
        )

    assert takes(threshold) and takes(128)
    assert not takes(threshold - 1)
    assert not takes(128, min_bs=None)
    assert not takes(128, fb=extend)
    assert not takes(128, rel_bias=None)
    assert not takes(128, gate_sink=None)
    assert not takes(128, return_lse=True)
    assert not takes(128, sinks=object())
    assert not takes(128, logits_soft_cap=30.0)
    layer.k_scale = 1.0
    assert not takes(128)
