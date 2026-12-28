"""When Inkling2's gated decode takes the ROCm split-KV kernel: the init-time
switch (model, architecture, determinism, explicit KV split settings, DCP, KV and
model dtypes) and the per-call rule (gated decode only, at every batch size)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.configs.inkling2 import INKLING2_ARCHS
from sglang.srt.layers.attention import triton_backend_hip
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
        static_kv_splits=False,
        split_tile_size=None,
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
    # an explicit split setting is decode_attention_fwd's to honour
    assert _enabled(static_kv_splits=True) is False
    assert _enabled(split_tile_size=256) is False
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


def _init_backend(arch, backend_fields=None, **runner_dtypes):
    """A backend with the fields init_inkling2_state reads (and backend_fields on top),
    after init_inkling2_state on gfx950 for a runner of the given architecture with
    only the dtypes given."""
    fields = dict(
        use_mla=False,
        enable_deterministic=False,
        static_kv_splits=False,
        split_tile_size=None,
        max_kv_splits=8,
        dcp_size=1,
        window_lengths={},
    )
    backend = SimpleNamespace(**fields | (backend_fields or {}))
    runner = SimpleNamespace(
        is_draft_worker=False,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[arch]), context_len=4096
        ),
        **runner_dtypes,
    )
    with patch.object(triton_backend_hip, "is_gfx95_supported", return_value=True):
        triton_backend_hip.init_inkling2_state(backend, runner, max_bs=4)
    return backend


def _init_switch(arch, **runner_dtypes):
    """use_split_decode as init_inkling2_state sets it on gfx950."""
    return _init_backend(arch, **runner_dtypes).use_split_decode


_GATED_DECODE = dict(
    layer=SimpleNamespace(k_scale=None, sliding_window_size=None),
    forward_batch=SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True)),
    rel_bias=object(),
    gate_sink=(object(), object()),
    return_lse=False,
    logits_soft_cap=0.0,
    sinks=None,
)


def test_init_switch_reads_the_dtypes_only_for_inkling2():
    """Other runners need not carry kv_cache_dtype / dtype: DSpark's TritonAttnBackend
    stand-ins build without them."""
    assert _init_switch("DSparkDraftModel") is False
    bf16 = dict(kv_cache_dtype=torch.bfloat16, dtype=torch.bfloat16)
    assert _init_switch(INKLING2_ARCHS[0], **bf16) is True
    assert _init_switch(INKLING2_ARCHS[0], **bf16 | dict(dtype=torch.float16)) is False


@pytest.mark.parametrize(
    "explicit", [dict(static_kv_splits=True), dict(split_tile_size=256)]
)
def test_explicit_kv_splits_keep_decode_attention_fwd(explicit):
    """SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS=1 with --triton-attention-num-kv-splits
    8 (or a split tile size) keeps gated decode on decode_attention_fwd and its
    requested split count: the split kernel would plan up to 128 splits of its own."""
    bf16 = dict(kv_cache_dtype=torch.bfloat16, dtype=torch.bfloat16)
    default = _init_backend(INKLING2_ARCHS[0], **bf16)
    assert default.use_split_decode is True
    assert takes_split_decode(default, **_GATED_DECODE)

    backend = _init_backend(INKLING2_ARCHS[0], backend_fields=explicit, **bf16)
    assert backend.use_split_decode is False
    assert not takes_split_decode(backend, **_GATED_DECODE)
    # nor does the Inkling2 split sizing raise the count or set a minimum length
    assert backend.max_kv_splits == 8
    assert getattr(backend, "decode_split_min_tokens", 0) == 0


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
