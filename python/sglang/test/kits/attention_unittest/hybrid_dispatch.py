"""Check metadata dispatch to both children even when their outputs agree."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
    MambaAttnBackendBase,
)


def _make_dispatch_spy_backend():
    full_attn_backend = MagicMock(name="full_attn_backend")
    # `HybridLinearAttnBackend.__init__` aliases these buffer refs.
    full_attn_backend.token_to_kv_pool = object()
    full_attn_backend.req_to_token_pool = object()

    linear_attn_backend = MagicMock(
        spec=MambaAttnBackendBase, name="linear_attn_backend"
    )

    backend = HybridLinearAttnBackend(
        full_attn_backend,
        linear_attn_backend,
        full_attn_layers=[],
    )
    return backend, full_attn_backend, linear_attn_backend


def _assert_fanout_forwarded(method_mock, *sentinels):
    # Check identity while allowing both positional and keyword forwarding.
    method_mock.assert_called_once()
    call = method_mock.call_args
    forwarded = list(call.args) + list(call.kwargs.values())
    for sentinel in sentinels:
        if not any(v is sentinel for v in forwarded):
            raise AssertionError(
                f"sentinel {sentinel!r} not forwarded by "
                f"{method_mock._mock_name or method_mock}; call_args={call}"
            )


def check_eager_dispatch():
    backend, full, linear = _make_dispatch_spy_backend()
    fb = SimpleNamespace(forward_mode=SimpleNamespace(is_draft_extend_v2=lambda: False))
    backend.init_forward_metadata(fb)
    for child in (full, linear):
        _assert_fanout_forwarded(child.init_forward_metadata, fb)


def check_graph_dispatch(fb, *, in_capture=False):
    backend, full, linear = _make_dispatch_spy_backend()
    if in_capture:
        backend.init_forward_metadata_out_graph(fb, in_capture=True)
    else:
        backend.init_forward_metadata_out_graph(fb)
    for child in (full, linear):
        _assert_fanout_forwarded(child.init_forward_metadata_out_graph, fb)
