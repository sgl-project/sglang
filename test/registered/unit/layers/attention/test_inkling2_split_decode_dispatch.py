"""When Inkling2's gated decode takes the ROCm split-KV kernel: the init-time
switch (model, architecture, determinism, DCP, KV and model dtypes) and the per-call
rule (gated decode only, at every batch size)."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.triton_backend_hip import (
    should_use_split_decode,
    takes_split_decode,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _enabled(**overrides):
    args = dict(
        is_inkling2=True,
        is_gfx95=True,
        deterministic=False,
        dcp_size=1,
        kv_cache_dtype=torch.bfloat16,
        model_dtype=torch.bfloat16,
    )
    return should_use_split_decode(**(args | overrides))


def test_should_use_split_decode():
    """On for 16-bit caches of the model's dtype, and never where the kernel was not
    tuned or cannot read the cache."""
    assert _enabled() is True
    assert _enabled(kv_cache_dtype=torch.float16, model_dtype=torch.float16) is True
    assert _enabled(is_inkling2=False) is False
    assert _enabled(is_gfx95=False) is False
    assert _enabled(deterministic=True) is False
    assert _enabled(dcp_size=2) is False
    # no K / V descale in the kernel: an FP8 cache keeps decode_attention_fwd
    assert _enabled(kv_cache_dtype=torch.float8_e4m3fn) is False
    assert _enabled(kv_cache_dtype=torch.float8_e5m2) is False
    # the kernel asserts one dtype for q, keys and values;
    # an fp16 model on a bf16 cache (--kv-cache-dtype bf16) keeps decode_attention_fwd
    assert _enabled(model_dtype=torch.float16) is False
    assert _enabled(kv_cache_dtype=torch.float16) is False
    # one dtype, but not 16-bit: a float32 model with its float32 cache
    assert _enabled(kv_cache_dtype=torch.float32, model_dtype=torch.float32) is False


@pytest.mark.parametrize("window", [None, -1, 512])
def test_takes_split_decode(window):
    """Only gated decode (relative bias, gate + sink, no LSE, sinks or soft-cap), on
    every layer type and with no batch-size input; the switch off disables it
    everywhere."""
    decode = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True))
    extend = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: False))
    layer = SimpleNamespace(k_scale=None, sliding_window_size=window)

    def takes(enabled=True, fb=decode, rel_bias=object(), **kw):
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
            SimpleNamespace(use_split_decode=enabled),
            layer=layer,
            forward_batch=fb,
            rel_bias=rel_bias,
            **args,
        )

    assert takes()
    assert not takes(enabled=False)
    assert not takes(fb=extend)
    assert not takes(rel_bias=None)
    assert not takes(gate_sink=None)
    assert not takes(return_lse=True)
    assert not takes(sinks=object())
    assert not takes(logits_soft_cap=30.0)
    layer.k_scale = 1.0
    assert not takes()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
