"""Regression tests for CUDA graph capture no-grad guard and OPT FP8 KV capture (#56140).

During engine startup (ModelRunner.__init__), autograd is enabled because the
scheduler event loop's @DynamicGradMode() has not been entered yet. Models that
use standard torch.nn modules (e.g. OPT's nn.LayerNorm / nn.Embedding) keep
requires_grad=True parameters; without torch.no_grad() around graph capture,
warmup, and OPTForCausalLM.forward, in-place FP8 KV scaling on QKV views
triggers:
  RuntimeError: Output 0 of ViewBackward0 is a view and is being modified inplace.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

from sglang.srt.model_executor.runner import decode_cuda_graph_runner as dgr_mod
from sglang.srt.model_executor.runner import prefill_cuda_graph_runner as pgr_mod
from sglang.srt.model_executor.runner.base_runner import BaseRunner
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.models.opt import OPTForCausalLM
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class _StubFoundryAdapter:
    enabled = False

    def capture_scope(self, **kwargs):
        return contextlib.nullcontext()


class _StubRunner(BaseRunner):
    def can_run_graph(self, *args, **kwargs):
        return False

    def load_batch(self, *args, **kwargs):
        pass

    def execute(self, *args, **kwargs):
        pass


def test_decode_prefill_capture_and_warmup_disable_grad():
    """Decode/Prefill capture() and BaseRunner.warmup() must disable autograd."""
    observed: dict[str, bool] = {}

    with (
        torch.enable_grad(),
        mock.patch.object(
            dgr_mod, "get_foundry_adapter", return_value=_StubFoundryAdapter()
        ),
        mock.patch.object(
            pgr_mod, "get_foundry_adapter", return_value=_StubFoundryAdapter()
        ),
    ):
        assert torch.is_grad_enabled()

        dgr = object.__new__(DecodeCudaGraphRunner)
        dgr.model_runner = SimpleNamespace(model=None)
        dgr.model_context = lambda: contextlib.nullcontext()
        dgr._capture = lambda: observed.__setitem__(
            "decode_capture", torch.is_grad_enabled()
        )
        dgr.capture()

        pgr = object.__new__(PrefillCudaGraphRunner)
        pgr.model_runner = SimpleNamespace(model=None)
        pgr.model_context = lambda: contextlib.nullcontext()
        pgr._capture = lambda: observed.__setitem__(
            "prefill_capture", torch.is_grad_enabled()
        )
        pgr._prime_rank_barrier_breaks = lambda: None
        pgr.capture()

        br = object.__new__(_StubRunner)
        br.model_context = lambda: contextlib.nullcontext()
        br._warmup = lambda: observed.__setitem__(
            "base_warmup", torch.is_grad_enabled()
        )
        br.warmup()

        assert torch.is_grad_enabled()

    assert observed == {
        "decode_capture": False,
        "prefill_capture": False,
        "base_warmup": False,
    }


def test_opt_for_causal_lm_forward_runs_under_no_grad():
    """OPTForCausalLM.forward must execute under torch.no_grad() even when called directly."""
    seen_grad: list[bool] = []

    opt = object.__new__(OPTForCausalLM)
    nn.Module.__init__(opt)

    def _fake_model(**kwargs):
        seen_grad.append(torch.is_grad_enabled())
        return torch.zeros((2, 4))

    opt.model = _fake_model
    opt.capture_aux_hidden_states = False
    opt.pp_group = SimpleNamespace(is_last_rank=False)

    with torch.enable_grad():
        assert torch.is_grad_enabled()
        out = opt.forward(
            input_ids=torch.tensor([1, 2]),
            positions=torch.tensor([0, 1]),
            forward_batch=SimpleNamespace(),
        )
        assert not out.requires_grad
        assert torch.is_grad_enabled()

    assert seen_grad == [False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_opt_fp8_kv_view_inplace_cuda_graph_capture_and_replay():
    """OPT LayerNorm + QKV view + in-place FP8 KV scaling must capture and replay cleanly."""
    device = torch.device("cuda")
    dtype = torch.float16
    embed_dim = 768
    num_heads = 12
    head_dim = embed_dim // num_heads
    bs = 4

    torch.manual_seed(0)
    ln = nn.LayerNorm(embed_dim, device=device, dtype=dtype).eval()
    assert ln.weight.requires_grad  # Standard nn.LayerNorm default in OPT
    qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, device=device, dtype=dtype).eval()
    qkv_proj.weight.requires_grad_(False)
    qkv_proj.bias.requires_grad_(False)

    k_buf = torch.zeros(
        (64, num_heads, head_dim), device=device, dtype=torch.float8_e4m3fn
    )
    v_buf = torch.zeros(
        (64, num_heads, head_dim), device=device, dtype=torch.float8_e4m3fn
    )
    k_scale = torch.tensor(1.5, device=device, dtype=torch.float32)
    v_scale = torch.tensor(0.75, device=device, dtype=torch.float32)
    loc = torch.arange(1, bs + 1, device=device, dtype=torch.int64)
    static_hidden = torch.randn((bs, embed_dim), device=device, dtype=dtype)
    graph_out = torch.empty((bs, embed_dim), device=device, dtype=dtype)

    def opt_fp8_kv_step():
        h = ln(static_hidden)
        qkv = qkv_proj(h)
        q, k, v = qkv.chunk(chunks=3, dim=-1)
        k_view = k.view(-1, num_heads, head_dim)
        v_view = v.view(-1, num_heads, head_dim)
        k_view.div_(k_scale)
        v_view.div_(v_scale)
        k_buf[loc] = k_view.to(torch.float8_e4m3fn)
        v_buf[loc] = v_view.to(torch.float8_e4m3fn)
        return q

    # Reference under eager torch.no_grad()
    with torch.no_grad():
        ref_q = opt_fp8_kv_step().clone()
        ref_k = k_buf[loc].clone()
        ref_v = v_buf[loc].clone()

    k_buf.zero_()
    v_buf.zero_()

    captured_graph = torch.cuda.CUDAGraph()

    def _capture_body():
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _ = opt_fp8_kv_step()
            with torch.cuda.graph(captured_graph):
                out = opt_fp8_kv_step()
                graph_out.copy_(out)
        torch.cuda.current_stream().wait_stream(s)

    dgr = object.__new__(DecodeCudaGraphRunner)
    dgr.model_runner = SimpleNamespace(model=None)
    dgr.model_context = lambda: contextlib.nullcontext()
    dgr._capture = _capture_body

    with (
        torch.enable_grad(),
        mock.patch.object(
            dgr_mod, "get_foundry_adapter", return_value=_StubFoundryAdapter()
        ),
    ):
        dgr.capture()

    k_buf.zero_()
    v_buf.zero_()
    captured_graph.replay()
    torch.cuda.synchronize()

    assert not graph_out.requires_grad
    assert torch.equal(graph_out, ref_q)
    assert torch.equal(k_buf[loc].view(torch.uint8), ref_k.view(torch.uint8))
    assert torch.equal(v_buf[loc].view(torch.uint8), ref_v.view(torch.uint8))
