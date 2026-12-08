"""The fused launch's bytes and ROCm MLA's one-shot prepare/core handoff."""

import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _interpret():
    from dataclasses import replace

    import triton
    from triton.runtime.errors import InterpreterError
    from triton.runtime.interpreter import interpreter_builder

    from sglang.kernels.ops.attention.dsa.dsa_fused_front_mxfp4 import (
        Mxfp4DsMlaRows,
        dsa_fused_front_mxfp4,
    )
    from sglang.kernels.ops.attention.dsa.head_gate import (
        _indexer_q_quant_head_gate_kernel,
    )
    from sglang.kernels.ops.attention.dsa.index_k_norm_store import index_k_norm_store
    from sglang.kernels.ops.kvcache.dsa_quant_mxfp4 import set_mla_kv_buffer_mxfp4

    # The interpreter does not inherit TRITON_DEBUG into its builder options.
    # Enable its real device assertions rather than replacing the kernel or assert.
    interpreter_builder.options = replace(interpreter_builder.options, debug=True)
    torch.manual_seed(91)
    heads = 5  # includes partial blocks and rows crossing token boundaries
    softmax = 128**-0.5
    eps = 1e-5
    nw, nb = torch.randn(128), torch.randn(128)

    def inputs(t):
        q = torch.randn(t, heads, 128, dtype=torch.bfloat16)
        kg = torch.randn(t, 128 + heads, dtype=torch.bfloat16)
        nope = torch.randn(t, 1, 512, dtype=torch.bfloat16)
        pe = torch.randn(t, 1, 128, dtype=torch.bfloat16)[..., ::2]
        loc = torch.empty(t * 2, dtype=torch.int64)[::2]
        return q, kg[:, 128:], kg[:, :128], nope, pe, loc

    def caches(cap):
        # Importantly, index-K and MLA need not have the same capacity.
        idx = torch.full((3, 64, 132), 0xA5, dtype=torch.uint8)
        return idx.view(torch.float8_e4m3fn), torch.full(
            (cap, 1, 400), 0xA5, dtype=torch.uint8
        )

    def run(t, scale_fmt, dcp_size=1, dcp_rank=0):
        q, g, k, nope, pe, loc = inputs(t)
        idx, kv = caches(38)
        ref_idx, ref_kv = caches(38)
        loc.copy_(4 * torch.arange(t) + dcp_rank if dcp_size > 1 else torch.arange(t))
        # Cross preshuffle tile and page boundaries; retain exactly one index slot 0.
        if dcp_size == 1 and t > 5:
            loc[4:6] = torch.tensor([34, 36])
        if t:
            nope[0].fill_(float("nan"))
            pe[0].fill_(float("nan"))
        if t > 1:
            q[1].zero_()
            nope[1, 0, :32].zero_()
            nope[1, 0, 32:64] = 2**-40
            nope[1, 0, 64:96].zero_()
            nope[1, 0, 64:79] = torch.tensor(
                [
                    0.25,
                    0.75,
                    1.25,
                    1.75,
                    2.5,
                    3.5,
                    5.0,
                    -0.25,
                    -0.75,
                    -1.25,
                    -1.75,
                    -2.5,
                    -3.5,
                    -5.0,
                    6.0,
                ]
            )
        if t > 6:
            loc[-1] = -1
            k[-1].fill_(float("nan"))
            nope[-1].fill_(float("nan"))
            pe[-1].fill_(float("nan"))
            if dcp_size > 1:
                loc[2] += 1
                nope[2].fill_(1e12)
                pe[2].fill_(float("nan"))
                loc[3] = 0
                nope[3].fill_(float("nan"))
                pe[3].fill_(float("nan"))

        q8, w = dsa_fused_front_mxfp4(
            q,
            g,
            k,
            nw,
            nb,
            eps,
            idx,
            Mxfp4DsMlaRows(nope, pe, kv, loc, dcp_size, dcp_rank),
            softmax,
            scale_fmt,
        )
        # The public Q-only wrapper is CUDA-only. Run its real kernel directly.
        ref_q = torch.empty_like(q8)
        ref_w = torch.empty_like(w)
        if t:
            _indexer_q_quant_head_gate_kernel[(triton.cdiv(t * heads, 32),)](
                q,
                g,
                ref_q,
                ref_w,
                t * heads,
                heads,
                g.stride(0),
                heads**-0.5,
                softmax,
                scale_fmt is not None,
                32,
            )
        index_k_norm_store(k, nw, nb, eps, ref_idx, loc.contiguous())
        # Only the final row can be negative; preserve the original strides.
        keep = slice(None, -1) if t > 6 else slice(None)
        set_mla_kv_buffer_mxfp4(
            ref_kv,
            loc[keep],
            nope[keep],
            pe[keep],
            dcp_world_size=dcp_size,
            dcp_rank=dcp_rank,
        )
        for name, a, b in zip(
            ("q8", "weights", "index-K", "MLA KV"),
            (q8, w, idx, kv),
            (ref_q, ref_w, ref_idx, ref_kv),
        ):
            diff = (a.view(torch.uint8) != b.view(torch.uint8)).count_nonzero().item()
            assert diff == 0, (name, t, scale_fmt, dcp_size, diff)
        assert (kv[0] == 0xA5).all()
        if t > 1:
            assert kv[1, 0, :32].tolist() == [0] * 32
            assert kv[1, 0, 256:258].tolist() == [127, 127]
            assert kv[1, 0, 32:40].tolist() == [
                0x20,
                0x42,
                0x64,
                0x86,
                0xAA,
                0xCC,
                0xEE,
                0x07,
            ]
        if dcp_size > 1:
            assert (kv[2:4] == 0xA5).all()
            assert (kv[4] != 0xA5).any()

    def assert_device_reject(call, message):
        # Interpreter wraps kernel assertions; require the actual AssertionError.
        with pytest.raises(InterpreterError) as exc:
            call()
        error = exc.value
        while error.__cause__ is not None:
            error = error.__cause__
        assert isinstance(error, AssertionError) and message in str(error), repr(error)

    for scale_fmt in ("ue8m0", None):
        for t in (0, 1, 6, 12, 33):
            run(t, scale_fmt)
        run(33, scale_fmt, dcp_size=4, dcp_rank=2)

    q, g, k, nope, pe, loc = inputs(1)
    idx, kv = caches(6)

    def standalone():
        return set_mla_kv_buffer_mxfp4(kv, loc, nope, pe, dcp_world_size=4, dcp_rank=2)

    def fused():
        return dsa_fused_front_mxfp4(
            q, g, k, nw, nb, eps, idx, Mxfp4DsMlaRows(nope, pe, kv, loc, 4, 2), softmax
        )

    loc.fill_(-1)
    assert_device_reject(standalone, "location is out of bounds")
    loc.fill_(kv.shape[0] * 4)
    for call in (standalone, fused):
        assert_device_reject(call, "native MXFP4 write location is out of bounds")
    index_cap = idx.shape[0] * 64
    # Keep this location valid for MLA, so only the FP8 index-K bound can reject it.
    _, kv = caches(index_cap + 3)
    loc.fill_(index_cap + 2)  # rank 2, with index_cap <= loc < kv.shape[0]
    assert_device_reject(fused, "fused FP8 index-K location is out of bounds")
    _, kv = caches(6)
    loc.fill_(10)  # rank 2, local slot 2
    for tensor, bad in (
        (nope, float("nan")),
        (nope, float("inf")),
        (nope, 1e12),
        (pe, float("nan")),
    ):
        saved = tensor[0, 0, 0].item()
        tensor[0, 0, 0] = bad
        for call in (standalone, fused):
            assert_device_reject(call, "requires finite BF16")
            assert (kv == 0xA5).all()
        tensor[0, 0, 0] = saved
    # CAP * DCP_SIZE is 2**31. Both writers must reach owned local slot 1.
    loc.fill_(65537)
    idx = torch.empty((1025, 64, 132), dtype=torch.float8_e4m3fn)
    _, kv = caches(32768)
    ref_kv = kv.clone()
    dsa_fused_front_mxfp4(
        q, g, k, nw, nb, eps, idx, Mxfp4DsMlaRows(nope, pe, kv, loc, 65536, 1), softmax
    )
    set_mla_kv_buffer_mxfp4(ref_kv, loc, nope, pe, dcp_world_size=65536, dcp_rank=1)
    assert torch.equal(kv, ref_kv)
    assert (kv[1] != 0xA5).any()
    assert (kv[0] == 0xA5).all() and (kv[2:] == 0xA5).all()
    print(
        "interpreted parity: 12 cases, zero differing bytes; "
        "assertion controls and DCP capacity regression passed"
    )


def test_interpreter_byte_equality_and_assertions():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1])['_interpret']()",
            __file__,
        ],
        env={**os.environ, "TRITON_INTERPRET": "1", "TRITON_DEBUG": "1"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "12 cases, zero differing bytes" in result.stdout


class _CoreReached(Exception):
    pass


@pytest.fixture
def host(monkeypatch):
    from sglang.srt.layers.attention.dsa import dsa_indexer
    from sglang.srt.layers.attention.dsa import indexer_prologue_hip as pro
    from sglang.srt.layers.layernorm import LayerNorm
    from sglang.srt.model_executor import forward_context
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models.deepseek_common.attention_forward_methods import (
        forward_mla_rocm as mla,
    )

    class Attn(mla.DeepseekMLARocmForwardMixin):
        _split_q_nope_pe = staticmethod(
            lambda q, latent: (q, q, latent[:, 512:].unsqueeze(1))
        )

        def is_dcp_q_replicate_phase(self, *_):
            return False

        is_dcp_mla_decode_phase = is_dcp_q_replicate_phase

        def _fuse_rope_for_trtllm_mla(self, *_):
            return False

        def should_run_indexer(self, *_):
            return True

    prologue = pro.RocmNoPEPrologue()
    x = torch.zeros(2, 128, dtype=torch.bfloat16)
    latent = torch.zeros(2, 576, dtype=torch.bfloat16)
    nope = torch.zeros(2, 512, dtype=torch.bfloat16)
    indexer = Mock(
        skip_rope=True,
        bf16_head_gate=True,
        use_dsa_indexer_fusion=False,
        use_aiter_fused_fp8_writer=False,
        fp4_index_k=False,
        head_dim=128,
        block_size=128,
        n_heads=1,
        scale_fmt="ue8m0",
        softmax_scale=128**-0.5,
        k_norm=LayerNorm(128),
        rocm_nope_prologue=prologue,
        _mono_pre=dict(k=x, w=x[:, :1], q=x),
    )
    tokens = []

    def call_indexer(*, forward_batch, layer_id, **_):
        tokens.append(prologue._armed_mxfp4_front)
        return prologue.forward(indexer, None, None, forward_batch, layer_id, None)

    indexer.side_effect = call_indexer
    pool = SimpleNamespace(
        index_page_size=64,
        dsa_kv_cache_store_mxfp4=True,
        get_key_buffer=Mock(return_value=torch.zeros(8, 1, 400, dtype=torch.uint8)),
        get_index_k_with_scale_buffer=Mock(
            return_value=torch.zeros(1, 64 * 132, dtype=torch.uint8)
        ),
        invalidate_index_buffer_for_layer=Mock(),
    )
    monkeypatch.setattr(forward_context, "get_token_to_kv_pool", lambda: pool)
    monkeypatch.setattr(pro, "get_token_to_kv_pool", lambda: pool)
    monkeypatch.setattr(pro, "aiter_can_use_preshuffle_paged_mqa", lambda: True)
    monkeypatch.setattr(dsa_indexer, "_index_k_dcp", lambda: (1, 0))
    fused = Mock(return_value=(object(), object()))
    monkeypatch.setattr(pro, "dsa_fused_front_mxfp4", fused)
    fallback = Mock(return_value=(object(), object()))
    monkeypatch.setattr(pro, "indexer_q_quant_head_gate", fallback)
    monkeypatch.setattr(pro, "indexer_q_fp4_head_gate", fallback)
    attn = Attn()
    vars(attn).update(
        kv_cache_dtype="mxfp4_ds_mla",
        rotary_emb=None,
        dcp_size=1,
        current_attention_backend="dsa",
        indexer=indexer,
        layer_id=2,
        q_lora_rank=128,
        num_local_heads=1,
        qk_head_dim=128,
        kv_lora_rank=512,
        use_deep_gemm_bmm=False,
        attn_mqa=Mock(side_effect=_CoreReached),
        _mono_pre=dict(
            q=x, latent=latent, k_nope=nope, q_lora=x, q_nope_out=nope.unsqueeze(1)
        ),
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        out_cache_loc=torch.tensor([1, 3]),
        attn_dcp_metadata=None,
    )
    monkeypatch.setenv("SGLANG_OPT_K3_DSA_FUSED_FRONT", "1")
    return SimpleNamespace(
        pro=pro,
        attn=attn,
        batch=batch,
        x=x,
        pool=pool,
        fused=fused,
        fallback=fallback,
        tokens=tokens,
        prepare=lambda: attn.forward_absorb_rocm_prepare(
            torch.arange(2), x, batch, None
        ),
    )


def test_prepare_consumes_once_and_core_skips_write(host):
    prepared = host.prepare()
    (front,) = host.tokens
    assert front.consumed and prepared[-1] is True
    assert host.attn.indexer.rocm_nope_prologue._armed_mxfp4_front is None
    host.pool.invalidate_index_buffer_for_layer.assert_called_once_with(
        host.attn.layer_id
    )
    with pytest.raises(_CoreReached):
        host.attn.forward_absorb_rocm_core(*prepared)
    assert host.attn.attn_mqa.call_args.kwargs["save_kv_cache"] is False
    host.fallback.assert_not_called()
    host.fused.assert_called_once()


def test_same_arm_cannot_be_consumed_twice(host):
    attn = host.attn
    indexer = attn.indexer
    prologue = indexer.rocm_nope_prologue
    pre = attn._mono_pre
    with host.pro.arm_mxfp4_fused_front(
        indexer,
        pre["k_nope"].unsqueeze(1),
        pre["latent"][:, 512:].unsqueeze(1),
        attn.layer_id,
    ) as front:
        prologue.forward(indexer, None, None, host.batch, attn.layer_id, None)
        assert front.consumed
        prologue.forward(indexer, None, None, host.batch, attn.layer_id, None)
    host.fused.assert_called_once()
    host.fallback.assert_called_once()


def test_failed_launch_restores_previous_arm(host):
    host.fused.side_effect = RuntimeError("launch failed")
    prologue = host.attn.indexer.rocm_nope_prologue
    with host.pro.arm_mxfp4_fused_front(host.attn.indexer, host.x, host.x, 99) as outer:
        with pytest.raises(RuntimeError, match="launch failed"):
            host.prepare()
        (front,) = host.tokens
        assert not front.consumed
        assert prologue._armed_mxfp4_front is outer
    assert prologue._armed_mxfp4_front is None


@pytest.mark.parametrize(
    "reason",
    ["env", "layer", "stream", "page", "physical", "fp4", "rope", "dcp", "extend"],
)
def test_declines_without_suppressing_core_write(host, reason, monkeypatch):
    from sglang.srt.model_executor.forward_mode import ForwardMode

    attn = host.attn
    if reason == "env":
        monkeypatch.setenv("SGLANG_OPT_K3_DSA_FUSED_FRONT", "0")
    elif reason == "layer":
        run = attn.indexer.side_effect
        attn.indexer.side_effect = lambda **kwargs: run(**(kwargs | {"layer_id": 99}))
    elif reason == "stream":
        # Simulate CUDA query metadata on this CPU-only lane; the armed stream
        # is None for the CPU rows and must not match the query's current stream.
        query = Mock(is_cuda=True, device=torch.device("cuda:0"))
        attn.indexer._mono_pre["q"] = Mock(view=Mock(return_value=query))
        monkeypatch.setattr(torch.cuda, "current_stream", lambda _: object())
    elif reason == "page":
        host.pool.index_page_size = 1
    elif reason == "physical":
        host.pool.requires_physical_write_loc = True
    elif reason == "fp4":
        attn.indexer.fp4_index_k = True
    elif reason == "rope":
        # Use an identity RoPE to exercise real prepare's fallback placement.
        attn.rotary_emb = lambda positions, q, k: (q, k)
        attn.use_dsa = True
    elif reason == "dcp":
        attn.dcp_size = 2
    elif reason == "extend":
        host.batch.forward_mode = ForwardMode.EXTEND

    prepared = host.prepare()
    assert prepared[-1] is False
    (front,) = host.tokens
    if reason in {"layer", "stream", "page", "physical", "fp4"}:
        assert front is not None and not front.consumed
    else:
        assert front is None
    with pytest.raises(_CoreReached):
        attn.forward_absorb_rocm_core(*prepared)
    assert attn.attn_mqa.call_args.kwargs["save_kv_cache"] is True
    host.pool.invalidate_index_buffer_for_layer.assert_not_called()
    host.fused.assert_not_called()
    host.fallback.assert_called_once()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
