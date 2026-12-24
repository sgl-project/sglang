# SPDX-License-Identifier: Apache-2.0
"""Exercise dense USP dispatch on CPU at the SDK and collective boundaries."""

import sys
from inspect import signature
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from sglang.multimodal_gen.runtime.layers import usp
from sglang.multimodal_gen.runtime.layers.attention import layer
from sglang.multimodal_gen.runtime.layers.attention.backends import ascend_fa
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context


@pytest.fixture
def group(monkeypatch):
    # The CPU loopback group has no CUDA IPC peers, even on GPU test hosts.
    monkeypatch.setenv("SGLANG_DIFFUSION_IPC_A2A", "0")
    group = object()
    sp = SimpleNamespace(
        ulysses_group=group, ulysses_shm_handle=None, ring_group=object()
    )
    for module in (layer, usp):
        monkeypatch.setattr(module, "get_sp_group", lambda: sp)
        monkeypatch.setattr(module, "get_ulysses_parallel_world_size", lambda: 2)
    monkeypatch.setattr(layer, "get_sequence_parallel_world_size", lambda: 2)
    monkeypatch.setattr(layer, "get_ring_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        layer, "get_attn_backend", lambda *a, **kw: ascend_fa.AscendFABackend
    )
    monkeypatch.setattr(
        ascend_fa, "current_platform", SimpleNamespace(is_npu=lambda: True)
    )
    monkeypatch.setattr(usp, "current_platform", SimpleNamespace(is_cpu=lambda: False))
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    return group


@pytest.fixture
def qkv():
    q = torch.arange(548).reshape(1, 137, 4, 1).expand(-1, -1, -1, 64).bfloat16()
    return q, q + 32, q + 64


def run(qkv, config=None, *, options=None, **kwargs):
    metadata = ascend_fa.AscendFAMetadataBuilder().build(
        attention_backend_config=config
    )
    with set_forward_context(0, metadata):
        return layer.USPAttention(num_heads=4, head_size=64, **(options or {}))(
            *qkv, **kwargs
        )


MX = {"precision": "mxfp8", "comm_dtype": "mxfp8"}


@pytest.fixture
def dispatch(monkeypatch, group):
    # A loopback of both exchanges around an identity attention returns Q.
    exchange = Mock(side_effect=lambda out, x, **kw: out.copy_(x))
    vote = Mock(return_value=None)
    monkeypatch.setattr(dist, "all_to_all_single", exchange)
    monkeypatch.setattr(dist, "all_reduce", vote)
    monkeypatch.setattr(usp, "_GROUP_AGREEMENT", {})
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(is_current_stream_capturing=lambda: False),
        raising=False,
    )
    quant = Mock(side_effect=lambda q, *a, **kw: q)
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(quant_attention=quant))
    sdk = SimpleNamespace(
        distributed_mxfp8_attention=Mock(side_effect=lambda q, *a, **kw: q),
        supports_mxfp8_usp_reuse=Mock(return_value=True),
        ParallelState=Mock(side_effect=SimpleNamespace),
    )
    monkeypatch.setitem(sys.modules, "mindiesd.parallel", sdk)
    return SimpleNamespace(sdk=sdk, vote=vote, quant=quant, exchange=exchange)


@pytest.mark.parametrize("comm", [None, "", "fp8", "fp8_e4m3", 4])
def test_invalid_codec(comm):
    with pytest.raises(ValueError, match="comm_dtype"):
        ascend_fa.AscendFAMetadataBuilder().build(
            attention_backend_config={**MX, "comm_dtype": comm}
        )


@pytest.mark.parametrize("precision", [None, "bf16", "fp8", "mxfp4"])
def test_reuse_requires_explicit_mxfp8_compute(precision):
    config = {"comm_dtype": "mxfp8"}
    if precision:
        config["precision"] = precision
    with pytest.raises(ValueError, match="comm_dtype"):
        ascend_fa.AscendFAMetadataBuilder().build(attention_backend_config=config)


@pytest.mark.parametrize("precision", ["mxfp8", "fp8", "mxfp4"])
@pytest.mark.parametrize("config", [{}, {"comm_dtype": "none"}])
def test_compute_alone_keeps_sglang_exchange(
    monkeypatch, dispatch, qkv, precision, config
):
    wants_fp8 = Mock(return_value=False)
    monkeypatch.setattr(
        layer.ulysses_fp8_exchange, "request_wants_fp8_exchange", wants_fp8
    )
    torch.testing.assert_close(run(qkv, {**config, "precision": precision}), qkv[0])
    wants_fp8.assert_called_once_with()
    dispatch.sdk.ParallelState.assert_not_called()
    dispatch.sdk.supports_mxfp8_usp_reuse.assert_not_called()
    dispatch.vote.assert_not_called()
    dispatch.sdk.distributed_mxfp8_attention.assert_not_called()
    assert dispatch.exchange.call_count == 4
    assert dispatch.quant.called


@pytest.mark.parametrize("rotation", ["online", "disabled", "offline"])
@pytest.mark.parametrize("chunk", [0, 3])
def test_delegate_once_before_exchange(dispatch, group, qkv, rotation, chunk):
    config = {**MX, "head_chunk_size": chunk}
    if rotation == "disabled":
        config["qk_rotation"] = False
    options = dict(
        softmax_scale=0.37,
        quant_config=SimpleNamespace(use_offline_qk_rotation=rotation == "offline"),
    )
    dispatch.sdk.distributed_mxfp8_attention.side_effect = lambda q, k, v, **kw: v
    torch.testing.assert_close(run(qkv, config, options=options), qkv[2])
    dispatch.quant.assert_not_called()
    dispatch.exchange.assert_not_called()
    dispatch.sdk.distributed_mxfp8_attention.assert_called_once()
    args, kw = dispatch.sdk.distributed_mxfp8_attention.call_args
    assert all(x is y for x, y in zip(args, qkv, strict=True))
    dispatch.sdk.ParallelState.assert_called_once_with(group=group, quantized_comm=True)
    state = kw["state"]
    assert state.group is group and state.quantized_comm
    assert dispatch.sdk.supports_mxfp8_usp_reuse.call_args.kwargs["state"] is state
    assert set(kw) == {"state", "q_rot", "k_rot", "scale", "fia_head_chunk_size"}
    assert kw["q_rot"] is kw["k_rot"]
    assert (kw["q_rot"] is not None) == (rotation == "online")
    assert kw["scale"] == 0.37 and kw["fia_head_chunk_size"] == (chunk or None)


def test_share_parallel_state_across_layers(dispatch, group, qkv):
    for _ in range(2):
        run(qkv, MX)
    dispatch.sdk.ParallelState.assert_called_once_with(group=group, quantized_comm=True)
    first, second = dispatch.sdk.distributed_mxfp8_attention.call_args_list
    assert first.kwargs["state"] is second.kwargs["state"]
    dispatch.vote.assert_called_once()


def test_parallel_state_tracks_group_and_device(dispatch, group):
    sdk = ascend_fa.AscendQuantAttention._usp_sdk
    sdk(group, torch.device("cpu"))
    sdk(group, torch.device("cpu:1"))
    other = object()
    sdk(other, torch.device("cpu:1"))
    assert dispatch.sdk.ParallelState.call_count == 3
    dispatch.sdk.ParallelState.assert_called_with(group=other, quantized_comm=True)


@pytest.mark.parametrize(
    "mode",
    [
        "missing",
        "old",
        "old_probe",
        "old_signature",
        "missing_state",
        "old_state",
        "shape",
        "peer",
    ],
)
def test_decline_before_exchange(monkeypatch, dispatch, group, qkv, mode):
    sdk = dispatch.sdk
    if mode == "missing":
        monkeypatch.setitem(sys.modules, "mindiesd.parallel", None)
    elif mode == "old":
        del sdk.supports_mxfp8_usp_reuse
    elif mode == "old_probe":
        sdk.supports_mxfp8_usp_reuse = lambda q, k, v: True
    elif mode == "old_signature":
        sdk.distributed_mxfp8_attention.__signature__ = signature(lambda q, k, v: q)
    elif mode == "missing_state":
        del sdk.ParallelState
    elif mode == "old_state":
        sdk.ParallelState = lambda *, group: None
    elif mode == "shape":
        sdk.supports_mxfp8_usp_reuse.return_value = False

    def vote(tensor, **kw):
        assert kw == {"op": dist.ReduceOp.MIN, "group": group}
        assert tensor.item() == int(mode == "peer")
        tensor.zero_()

    dispatch.vote.side_effect = vote
    for _ in range(2):
        torch.testing.assert_close(run(qkv, MX), qkv[0])
    dispatch.vote.assert_called_once()
    sdk.distributed_mxfp8_attention.assert_not_called()
    assert dispatch.exchange.call_count == 8
    assert dispatch.quant.called


@pytest.mark.parametrize("mode", ["capture", "compile"])
def test_graph_skips_even_a_warmed_vote(monkeypatch, dispatch, qkv, mode):
    run(qkv, MX)
    if mode == "capture":
        monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    else:
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    run(qkv, MX)
    dispatch.vote.assert_called_once()
    dispatch.sdk.distributed_mxfp8_attention.assert_called_once()
    assert dispatch.exchange.call_count == 4


@pytest.mark.parametrize("fail", [True, False])
def test_no_retry_on_collective_error_or_invalid_return(dispatch, qkv, fail):
    dispatch.sdk.distributed_mxfp8_attention.side_effect = (
        RuntimeError("exchange failed") if fail else lambda *a, **kw: None
    )
    with pytest.raises(RuntimeError, match="exchange failed" if fail else "output"):
        run(qkv, MX)
    dispatch.exchange.assert_not_called()
    dispatch.quant.assert_not_called()


@pytest.mark.parametrize("config", [{}, {"precision": "bf16"}])
def test_native_does_not_load_mindiesd(monkeypatch, dispatch, qkv, config):
    monkeypatch.setitem(sys.modules, "mindiesd", None)
    monkeypatch.setattr(
        ascend_fa,
        "fused_infer_attention_score",
        lambda q, k, v, **kw: (q, None),
        raising=False,
    )
    torch.testing.assert_close(run(qkv, config), qkv[0])
    dispatch.vote.assert_not_called()
    dispatch.sdk.distributed_mxfp8_attention.assert_not_called()
    assert dispatch.exchange.call_count == 4


@pytest.mark.parametrize("mode", ["pre_exchanged", "single", "skip", "explicit_fp8"])
def test_non_eligible_route_keeps_original_dispatch(monkeypatch, dispatch, qkv, mode):
    kwargs = {}
    if mode == "single":
        monkeypatch.setattr(layer, "get_sequence_parallel_world_size", lambda: 1)
    if mode == "pre_exchanged":
        qkv = tuple(torch.cat([x, x], dim=1)[:, :, :2] for x in qkv)
        kwargs["qkv_pre_all_to_all"] = True
    if mode == "skip":
        kwargs["skip_sequence_parallel_override"] = True
    if mode == "explicit_fp8":
        monkeypatch.setattr(
            layer.ulysses_fp8_exchange, "request_wants_fp8_exchange", lambda: True
        )
    run(qkv, MX, **kwargs)
    dispatch.vote.assert_not_called()
    dispatch.sdk.distributed_mxfp8_attention.assert_not_called()
    assert dispatch.quant.called
