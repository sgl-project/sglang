"""gfx1250 writer-to-AITER decode and changed-input graph integration.

Skips off gfx1250.
"""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.fused_qk_rope_reshape_and_cache import (
    fused_qk_rope_reshape_and_cache,
)
from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype, scaled_fp8_quant
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, stage="base-b", runner_config="1-gpu-small-amd")


@pytest.fixture
def gfx1250():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("Requires gfx1250")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1250":
        pytest.skip("Requires gfx1250")


@pytest.mark.parametrize("window", [-1, 17])
def test_native_writer_backend_decode_graph(gfx1250, window):
    """Reach the native prepared-Q handoff with calibrated KV and graph replay."""
    from aiter.ops.triton.attention.unified_attention import unified_attention

    from sglang.srt.configs.model_config import AttentionArch
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.test.test_utils import published_topology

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
    pool = SimpleNamespace(
        get_v_head_dim=lambda: d,
        requires_physical_write_loc=False,
        layer_router=SimpleNamespace(sub_pool=lambda _: None),
    )
    runner = SimpleNamespace(
        device="cuda",
        is_draft_worker=False,
        runner_ids=None,
        kv_cache_dtype=fp8_dtype,
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            is_multimodal=False,
            num_attention_heads=qh,
            head_dim=d,
            get_num_kv_heads=lambda _: kh,
            attention_arch=AttentionArch.MHA,
            hf_config=SimpleNamespace(model_type="gpt_oss"),
        ),
        req_to_token_pool=SimpleNamespace(
            size=bs,
            row_width=4096,
            req_to_token=torch.zeros(bs, 4096, dtype=torch.int32, device="cuda"),
        ),
        token_to_kv_pool=pool,
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: pool),
    )
    with (
        published_topology(page_size=page),
        envs.SGLANG_USE_AITER_UNIFIED_ATTN.override(True),
    ):
        backend = AiterAttnBackend(runner, skip_prefill=True)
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
        head_dim=d,
        qk_head_dim=d,
        v_head_dim=d,
        is_cross_attention=False,
        sliding_window_size=window,
        scaling=d**-0.5,
        logit_cap=0.0,
        k_scale=k_scale,
        v_scale=v_scale,
        rope_output_dtype=None,
        # RoPE runs in the fused KV-store writer below.
        rotary_emb=SimpleNamespace(can_fuse_kv_store=lambda head_dim: True),
        allow_fused_kv_store=True,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        spec_info=None,
        batch_size=bs,
        seq_lens=seq_lens,
        out_cache_loc=slots,
    )
    assert backend.fp8_query_dtype(layer, batch) == fp8_dtype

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
