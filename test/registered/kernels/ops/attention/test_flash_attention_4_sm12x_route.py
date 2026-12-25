"""Which forward the FA4 entry points pick, per architecture.

On SM12x main serves every FA4 forward with the fa4_sm120 kernels; the synced interface does
not call them. So on SM12x the wrapper sends every call to the frozen copy with its arguments
unchanged, the SM12x text backend and the direct callers of the interface (Inkling2 vision,
the QSA fallback) call the copy's forward. Every other architecture keeps the synced forward
for these calls. The device capability is mocked: no kernel runs.
"""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires a CUDA device for the input tensors"
)

TOTAL_Q, HEADS, KV_HEADS, HEAD_DIM, PAGE = 64, 8, 2, 128, 64
SM12X = [(12, 0), (12, 1)]
OTHER = [(9, 0), (10, 0), (10, 3), (11, 0)]


@pytest.fixture
def route(monkeypatch):
    """Returns a function that sets the mocked capability, and the list of (forward, kwargs)
    calls recorded."""
    import sglang.kernels.ops.attention.flash_attention_v4 as wrapper
    import sglang.kernels.ops.attention.flash_attention_v4_legacy as legacy
    from sglang.kernels.ops.attention.flash_attn import cute, cute_legacy

    # Every capability check in the wrapper is cached per device.
    cached = [
        fn
        for fn in vars(wrapper).values()
        if callable(fn) and hasattr(fn, "cache_clear")
    ]
    seen = []

    def _out(q, v):
        return torch.empty(*q.shape[:-1], v.shape[-1], dtype=q.dtype, device=q.device)

    def spy(name, *, value_key="v", pair):
        def record(*args, **kwargs):
            q = args[0] if args else kwargs["q"]
            v = args[2] if len(args) > 2 else kwargs[value_key]
            seen.append((name, kwargs))
            out = _out(q, v)
            return (out, None) if pair else out

        return record

    monkeypatch.setattr(wrapper, "_flash_attn_varlen_func", spy("synced", pair=True))
    monkeypatch.setattr(legacy, "flash_attn_varlen_func", spy("legacy", pair=False))
    monkeypatch.setattr(
        legacy,
        "flash_attn_with_kvcache",
        spy("legacy-kvcache", value_key="v_cache", pair=False),
    )
    # The public interface functions the direct callers import, from the package or its
    # interface module.
    for package, name in (
        (cute, "synced-interface"),
        (cute_legacy, "legacy-interface"),
    ):
        interface_spy = spy(name, pair=True)
        monkeypatch.setattr(package, "flash_attn_varlen_func", interface_spy)
        monkeypatch.setattr(package.interface, "flash_attn_varlen_func", interface_spy)

    def set_capability(capability):
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda device=None: capability
        )
        for fn in cached:
            fn.cache_clear()

    yield set_capability, seen
    for fn in cached:
        fn.cache_clear()


def _rand(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")


def _varlen_kwargs():
    cu_seqlens = torch.tensor([0, 16, TOTAL_Q], dtype=torch.int32, device="cuda")
    return dict(
        q=_rand(TOTAL_Q, HEADS, HEAD_DIM),
        k=_rand(TOTAL_Q, KV_HEADS, HEAD_DIM),
        v=_rand(TOTAL_Q, KV_HEADS, HEAD_DIM),
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=48,
        max_seqlen_k=48,
    )


def _plain_varlen():
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func

    kwargs = _varlen_kwargs()
    flash_attn_varlen_func(**kwargs)
    return kwargs


def _dense():
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func

    kwargs = dict(
        q=_rand(2, 48, HEADS, HEAD_DIM),
        k=_rand(2, 48, KV_HEADS, HEAD_DIM),
        v=_rand(2, 48, KV_HEADS, HEAD_DIM),
    )
    flash_attn_varlen_func(**kwargs)
    return kwargs


def _causal_open_split():
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func

    kwargs = dict(_varlen_kwargs(), causal=True, num_splits=0, window_size=(32, 0))
    flash_attn_varlen_func(**kwargs)
    return kwargs


def _score_mod():
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_varlen_func

    kwargs = dict(
        _varlen_kwargs(), score_mod=lambda score, b, h, q_idx, kv_idx, aux: score
    )
    flash_attn_varlen_func(**kwargs)
    return kwargs


def _paged_decode():
    from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_with_kvcache

    kwargs = dict(
        q=_rand(2, 1, HEADS, HEAD_DIM),
        k_cache=_rand(8, PAGE, KV_HEADS, HEAD_DIM),
        v_cache=_rand(8, PAGE, KV_HEADS, HEAD_DIM),
        cache_seqlens=torch.tensor([100, 200], dtype=torch.int32, device="cuda"),
        page_table=torch.arange(8, dtype=torch.int32, device="cuda").reshape(2, 4),
        return_softmax_lse=True,
    )
    flash_attn_with_kvcache(**kwargs)
    return kwargs


CALLS = {
    "plain_varlen": (_plain_varlen, "legacy", "synced"),
    "dense": (_dense, "legacy", "synced"),
    "causal_open_split": (_causal_open_split, "legacy", "synced"),
    "score_mod": (_score_mod, "legacy", "synced"),
    # Off SM12x the wrapper's kvcache call runs its own varlen function on the synced forward.
    "paged_decode": (_paged_decode, "legacy-kvcache", "synced"),
}


def _assert_forwarded(sent, received):
    """Every argument the caller passed reaches the copy unchanged (tensors by identity)."""
    for name, value in sent.items():
        if name in ("q", "v", "v_cache"):
            continue  # Consumed by the spy's signature.
        if torch.is_tensor(value):
            assert received[name] is value, name
        else:
            assert received[name] == value, name


@pytest.mark.parametrize("capability", SM12X)
@pytest.mark.parametrize("call", CALLS)
def test_sm12x_wrapper_call_runs_on_the_frozen_copy(route, call, capability):
    set_capability, seen = route
    set_capability(capability)
    fn, sm12x_route, _ = CALLS[call]
    sent = fn()

    assert [taken for taken, _ in seen] == [sm12x_route]
    _assert_forwarded(sent, seen[0][1])


@pytest.mark.parametrize("capability", OTHER)
@pytest.mark.parametrize("call", CALLS)
def test_wrapper_call_stays_on_the_synced_forward_off_sm12x(route, call, capability):
    set_capability, seen = route
    set_capability(capability)
    fn, _, other_route = CALLS[call]
    fn()

    assert [taken for taken, _ in seen] == [other_route]


def test_sm12x_text_backend_calls_the_frozen_copy_forward():
    """flash_attention_v4_sm120 (the SM12x FA backend) must call main's forward: the synced
    one takes no window_size and does not build the fa4_sm120 kernels."""
    import sglang.kernels.ops.attention.flash_attention_v4 as wrapper
    import sglang.kernels.ops.attention.flash_attention_v4_legacy as legacy
    import sglang.kernels.ops.attention.flash_attention_v4_sm120 as sm12x

    assert sm12x._flash_attn_varlen_func is legacy._flash_attn_varlen_func
    assert sm12x._flash_attn_varlen_func is not wrapper._flash_attn_varlen_func


def _inkling2_vision(monkeypatch):
    import sglang.srt.models.inkling2_vision as vision

    # The rotary kernel would be compiled for the mocked architecture.
    monkeypatch.setattr(vision, "_rotary", lambda q, k, positions: (q, k))
    width, heads, lengths = HEADS * HEAD_DIM, HEADS, [16, 48]
    attention = vision.Inkling2VisionAttention(width, heads).cuda()
    cu_seqlens = torch.tensor([0, 16, 64], dtype=torch.int32, device="cuda")
    with torch.no_grad():
        attention(_rand(sum(lengths), width), None, lengths, cu_seqlens)


def _qsa_fallback(monkeypatch):
    import sglang.srt.layers.attention.qwen_sparse_attn_backend as qsa

    # Without the pip flash_attn the resolver falls back to the vendored FA4 interface.
    monkeypatch.setitem(sys.modules, "flash_attn", None)
    monkeypatch.setattr("sglang.srt.utils.is_hip", lambda: False)
    varlen = qsa._resolve_default_flash_attn_varlen_func()
    varlen(**_varlen_kwargs(), softmax_scale=HEAD_DIM**-0.5, causal=True)


DIRECT_CALLERS = {"inkling2_vision": _inkling2_vision, "qsa_fallback": _qsa_fallback}


@pytest.mark.parametrize("caller", DIRECT_CALLERS)
@pytest.mark.parametrize("capability", SM12X + OTHER)
def test_direct_interface_callers_use_the_frozen_copy_on_sm12x(
    route, monkeypatch, caller, capability
):
    set_capability, seen = route
    set_capability(capability)
    if caller == "inkling2_vision" and capability[0] == 11:
        with pytest.raises(ValueError, match="Hopper or Blackwell"):
            DIRECT_CALLERS[caller](monkeypatch)
        assert seen == []
        return
    DIRECT_CALLERS[caller](monkeypatch)

    expected = "legacy-interface" if capability[0] == 12 else "synced-interface"
    assert [taken for taken, _ in seen] == [expected]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
