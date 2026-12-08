"""gfx1250 e4m3fn: compare fused Q bytes with the disabled native quantizer.

Manual validation on gfx1250 is required; the generic AMD CI stage may skip it.
"""

import sys
from types import SimpleNamespace

import pytest
import torch

import sglang.kernels.ops.quantization.fp8_kernel as fp8_kernel
from sglang.kernels.ops.attention.fused_qk_rope_reshape_and_cache import (
    fused_qk_rope_reshape_and_cache,
)
from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype, scaled_fp8_quant
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")


@pytest.fixture
def gfx1250():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("Requires gfx1250")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1250":
        pytest.skip("Requires gfx1250")


def _run(q, k, v, kc, vc, slots, pos, cos_sin, q_out, scale):
    return fused_qk_rope_reshape_and_cache(
        q=q,
        k=k,
        v=v,
        key_cache=kc,
        value_cache=vc,
        slot_mapping=slots,
        pos=pos,
        cos_sin=cos_sin,
        k_scale=scale,
        v_scale=scale,
        is_neox=True,
        flash_layout=True,
        offs=None,
        q_out=q_out,
        k_out=k.clone(),
        output_zeros=False,
    )


@pytest.mark.parametrize(
    "tokens,qh,kh,cos_dtype",
    [
        (1, 32, 4, torch.float32),
        (44, 32, 4, torch.bfloat16),
        (168, 32, 4, torch.float32),
        (84, 64, 8, torch.float32),
        (192, 32, 4, torch.bfloat16),
        # >= 256 tokens with an fp32 cos/sin table takes the tiled kernel
        (512, 32, 4, torch.float32),
    ],
)
@pytest.mark.parametrize("magnitude", [1.0, 600.0])
@pytest.mark.parametrize("q_dtype", [torch.bfloat16, torch.float16])
def test_fp8_q_out_matches_disabled(
    gfx1250, tokens, qh, kh, cos_dtype, magnitude, q_dtype
):
    torch.manual_seed(tokens * 31 + qh)
    d, page, pages = 64, 64, 64
    dev = "cuda"
    # q as a strided view into a fused qkv row, as gpt-oss hands it over
    qkv = torch.randn(tokens, (qh + 2 * kh) * d, device=dev, dtype=q_dtype) * magnitude
    q = qkv[:, : qh * d].view(tokens, qh, d)
    k = qkv[:, qh * d : (qh + kh) * d].view(tokens, kh, d)
    v = qkv[:, (qh + kh) * d :].reshape(tokens, kh, d)
    pos = torch.randint(0, 4096, (tokens,), device=dev)
    inv = 1.0 / (150000 ** (torch.arange(0, d, 2, device=dev, dtype=torch.float32) / d))
    t = torch.arange(4096, device=dev, dtype=torch.float32)
    freqs = torch.outer(t, inv)
    cos_sin = torch.cat([freqs.cos(), freqs.sin()], dim=-1).to(cos_dtype)
    slots = torch.randperm(pages * page, device=dev)[:tokens].long()
    scale = torch.ones(1, device=dev, dtype=torch.float32)

    def caches():
        return (
            torch.zeros(pages, page, kh, d, device=dev, dtype=fp8_dtype),
            torch.zeros(pages, page, kh, d, device=dev, dtype=fp8_dtype),
        )

    qkv_before = qkv.clone()
    kc0, vc0 = caches()
    q_original = torch.empty(tokens, qh, d, device=dev, dtype=q_dtype)
    _run(q, k, v, kc0, vc0, slots, pos, cos_sin, q_original, scale)
    want, _ = scaled_fp8_quant(q_original.flatten(1), scale)
    kc1, vc1 = caches()
    q8 = torch.empty(tokens, qh, d, device=dev, dtype=fp8_dtype)
    _run(q, k, v, kc1, vc1, slots, pos, cos_sin, q8, scale)
    torch.cuda.synchronize()

    assert torch.isfinite(q8.float()).all()
    assert torch.equal(q8.view(torch.uint8), want.view_as(q8).view(torch.uint8))
    assert torch.equal(kc0.view(torch.uint8), kc1.view(torch.uint8))
    assert torch.equal(vc0.view(torch.uint8), vc1.view(torch.uint8))
    # neither call writes the input qkv when q_out and k_out are separate tensors
    assert torch.equal(qkv.view(torch.int16), qkv_before.view(torch.int16))


@pytest.mark.parametrize("tokens", [1, 168])
def test_fp8_q_graph_replay(gfx1250, tokens):
    torch.manual_seed(51 + tokens)
    device, qh, kh, d, page = "cuda", 32, 4, 64, 64
    qkv = torch.randn(tokens, (qh + 2 * kh) * d, device=device, dtype=torch.bfloat16)
    q = qkv[:, : qh * d].view(tokens, qh, d)
    k = qkv[:, qh * d : (qh + kh) * d].view(tokens, kh, d)
    v = qkv[:, (qh + kh) * d :].view(tokens, kh, d)
    slots = torch.arange(tokens, device=device, dtype=torch.int64)
    positions = torch.arange(tokens, device=device, dtype=torch.int64)
    cos_sin = torch.randn(tokens, d, device=device, dtype=torch.float32)
    shape = ((tokens + page - 1) // page, page, kh, d)
    kc, vc = [torch.zeros(shape, device=device, dtype=fp8_dtype) for _ in range(2)]
    q8 = torch.empty(tokens, qh, d, device=device, dtype=fp8_dtype)
    scale = torch.ones(1, device=device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            _run(q, k, v, kc, vc, slots, positions, cos_sin, q8, scale)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(q, k, v, kc, vc, slots, positions, cos_sin, q8, scale)
    for magnitude in (1.0, 600.0):
        qkv.normal_().mul_(magnitude)
        before = qkv.clone()
        graph.replay()
        kc_ref, vc_ref = [torch.zeros_like(kc) for _ in range(2)]
        q_original = torch.empty(tokens, qh, d, device=device, dtype=q.dtype)
        _run(q, k, v, kc_ref, vc_ref, slots, positions, cos_sin, q_original, scale)
        want, _ = scaled_fp8_quant(q_original.flatten(1), scale)
        torch.cuda.synchronize()
        assert torch.equal(q8.view(torch.uint8), want.view_as(q8).view(torch.uint8))
        assert torch.equal(kc.view(torch.uint8), kc_ref.view(torch.uint8))
        assert torch.equal(vc.view(torch.uint8), vc_ref.view(torch.uint8))
        assert torch.equal(qkv.view(torch.int16), before.view(torch.int16))


@pytest.mark.parametrize("tokens", [1, 512])
@pytest.mark.parametrize("q_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_aiter", [False, True])
def test_midpoints_saturation_and_nonfinite(
    gfx1250, monkeypatch, tokens, q_dtype, use_aiter
):
    # Both writer variants must retain intermediate rounding, including values
    # that direct FP8 rounding sends to the adjacent bin. Identity RoPE with a
    # scaled cosine produces these FP32 values from exactly representable Q.
    qh, kh, d, page = 8, 2, 64, 64
    q = torch.ones(tokens, qh, d, device="cuda", dtype=q_dtype)
    k = torch.zeros(tokens, kh, d, device="cuda", dtype=q_dtype)
    v = torch.zeros_like(k)
    values = torch.tensor(
        [
            1.0626,
            1.0624,
            -1.0626,
            -1.0624,
            448.1,
            -448.1,
            70000.0,
            -70000.0,
            float("inf"),
            -float("inf"),
            float("nan"),
            0.0,
            -0.0,
            2**-12,
            -(2**-12),
        ],
        device="cuda",
        dtype=torch.float32,
    )
    cos = values.repeat((d // 2 + values.numel() - 1) // values.numel())[: d // 2]
    table = torch.cat((cos, torch.zeros_like(cos))).unsqueeze(0)
    slots = torch.arange(tokens, device="cuda")
    pos = torch.zeros(tokens, device="cuda", dtype=torch.int64)
    shape = ((tokens + page - 1) // page, page, kh, d)
    kc, vc = [torch.zeros(shape, device="cuda", dtype=fp8_dtype) for _ in range(2)]
    q_original = torch.empty_like(q)
    q8 = torch.empty(q.shape, device="cuda", dtype=fp8_dtype)
    scale = torch.ones(1, device="cuda")
    monkeypatch.setattr(fp8_kernel, "_use_aiter", use_aiter)
    if use_aiter:
        from aiter import static_per_tensor_quant

        monkeypatch.setattr(
            fp8_kernel,
            "static_per_tensor_quant",
            static_per_tensor_quant,
            raising=False,
        )
    with envs.SGLANG_USE_AITER.override(use_aiter):
        _run(q, k, v, kc, vc, slots, pos, table, q_original, scale)
        want, _ = scaled_fp8_quant(q_original.flatten(1), scale)
        _run(q, k, v, kc, vc, slots, pos, table, q8, scale)
    assert torch.equal(q8.view(torch.uint8), want.view_as(q8).view(torch.uint8))
    # Prove this fixture detects the original direct-rounding regression.
    direct = cos[:4].to(fp8_dtype)
    intermediate = cos[:4].to(q_dtype).float().to(fp8_dtype)
    assert not torch.equal(direct.view(torch.uint8), intermediate.view(torch.uint8))


@pytest.mark.parametrize("window", [-1, 17])
def test_native_writer_backend_decode_graph(gfx1250, window):
    """Reach the native prepared-Q handoff with calibrated KV and graph replay."""
    from aiter.ops.triton.attention.unified_attention import unified_attention

    from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend
    from sglang.srt.model_executor.forward_mode import ForwardMode

    torch.manual_seed(73)
    bs, qh, kh, d, page = 2, 8, 2, 64, 64
    qkv = torch.randn(bs, (qh + 2 * kh) * d, device="cuda", dtype=torch.bfloat16)
    q, k, v = (
        qkv[:, : qh * d].view(bs, qh, d),
        qkv[:, qh * d : (qh + kh) * d].view(bs, kh, d),
        qkv[:, (qh + kh) * d :].view(bs, kh, d),
    )
    kc, vc = [
        torch.randn(4, page, kh, d, device="cuda").to(fp8_dtype) for _ in range(2)
    ]
    reference_k, reference_v = kc.clone(), vc.clone()
    k_scale, v_scale = [torch.tensor([s], device="cuda") for s in (0.2, 0.3)]
    q_scale = torch.ones(1, device="cuda")
    slots = torch.tensor([64, 192], device="cuda", dtype=torch.int64)
    positions = torch.tensor([64, 64], device="cuda", dtype=torch.int64)
    table = torch.randn(65, d, device="cuda")
    q8 = torch.empty(q.shape, device="cuda", dtype=fp8_dtype)
    q_original, k_out = torch.empty_like(q), torch.empty_like(k)
    kv = SimpleNamespace(kv=lambda: (kc.flatten(0, 1), vc.flatten(0, 1)))
    backend = object.__new__(AiterAttnBackend)
    backend._rope_fp8_q_enabled = True
    backend.use_mla = backend.kv_cache_is_vectorized_5d = False
    backend.use_muse_attention_paths = False
    backend.use_triton_unified_attention = True
    backend.dcp_world_size = 1
    backend.page_size, backend.kv_cache_dtype = page, fp8_dtype
    backend.input_dtype = torch.bfloat16
    backend.q_scale, backend.k_scale, backend.v_scale = q_scale, k_scale, v_scale
    backend.token_to_kv_pool = SimpleNamespace(
        requires_physical_write_loc=False,
        layer_router=SimpleNamespace(read=lambda _: kv),
    )
    block_table = torch.tensor([[0, 1], [2, 3]], device="cuda", dtype=torch.int32)
    cu_q = torch.arange(bs + 1, device="cuda", dtype=torch.int32)
    seq_lens = torch.full((bs,), 65, device="cuda", dtype=torch.int32)
    backend.forward_metadata = SimpleNamespace(
        kv_indices=block_table,
        swa_page_table=None,
        qo_indptr=cu_q,
        max_q_len=1,
    )
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=qh,
        tp_k_head_num=kh,
        tp_v_head_num=kh,
        qk_head_dim=d,
        v_head_dim=d,
        is_cross_attention=False,
        sliding_window_size=window,
        scaling=d**-0.5,
        logit_cap=0.0,
        k_scale=k_scale,
        v_scale=v_scale,
        rope_output_dtype=None,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        spec_info=None,
        batch_size=bs,
        seq_lens=seq_lens,
        out_cache_loc=slots,
    )
    assert backend.get_fused_rope_q_dtype(layer, batch, kc, vc) == fp8_dtype

    def writer(output, key_cache, value_cache):
        return fused_qk_rope_reshape_and_cache(
            q=q,
            k=k,
            v=v,
            key_cache=key_cache,
            value_cache=value_cache,
            slot_mapping=slots,
            pos=positions,
            cos_sin=table,
            k_scale=k_scale,
            v_scale=v_scale,
            is_neox=True,
            flash_layout=True,
            offs=None,
            q_out=output,
            k_out=k_out,
            output_zeros=False,
        )

    def fused_decode():
        writer(q8, kc, vc)
        return backend.forward_decode(q8, None, None, layer, batch, save_kv_cache=False)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fused_decode()
        writer(q_original, reference_k, reference_v)
        scaled_fp8_quant(q_original.flatten(1), q_scale)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = fused_decode()
    previous = None
    for magnitude in (1.0, 3.0):
        qkv.normal_().mul_(magnitude)
        table.normal_()
        before = qkv.clone()
        graph.replay()
        writer(q_original, reference_k, reference_v)
        independent_q, _ = scaled_fp8_quant(q_original.flatten(1), q_scale)
        expected = torch.empty_like(actual).view(bs, qh, d)
        unified_attention(
            q=independent_q.view(bs, qh, d),
            k=reference_k,
            v=reference_v,
            out=expected,
            cu_seqlens_q=cu_q,
            seqused_k=seq_lens,
            max_seqlen_q=1,
            max_seqlen_k=2 * page,
            softmax_scale=layer.scaling,
            causal=True,
            window_size=(-1, -1) if window < 0 else (window - 1, 0),
            block_table=block_table,
            softcap=0.0,
            q_descale=q_scale,
            k_descale=k_scale,
            v_descale=v_scale,
            sinks=None,
        )
        torch.cuda.synchronize()
        assert torch.equal(
            q8.view(torch.uint8), independent_q.view_as(q8).view(torch.uint8)
        )
        assert torch.equal(kc.view(torch.uint8), reference_k.view(torch.uint8))
        assert torch.equal(vc.view(torch.uint8), reference_v.view(torch.uint8))
        assert torch.equal(qkv.view(torch.int16), before.view(torch.int16))
        torch.testing.assert_close(actual.view_as(expected), expected, rtol=0, atol=0)
        if previous is not None:
            assert not torch.equal(actual, previous)
        previous = actual.clone()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
