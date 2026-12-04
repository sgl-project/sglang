"""Static-Q prefill agrees with unified attention using the same prepared Q.

CPU tests cover dispatch; these HIP tests exercise the actual static quantizer,
calibrated KV scales, attention sinks, and full/sliding-window prefill kernels.
"""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd")


@pytest.fixture
def hip_device():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires HIP with AITER unified attention")


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("window", [-1, 2047])
@pytest.mark.parametrize("lengths", [(2, 3), (64, 65)])
def test_static_prefill_q_reference(hip_device, enabled, window, lengths):
    from aiter.ops.triton.attention.unified_attention import unified_attention

    torch.manual_seed(sum(lengths))
    device, hq, hk, d, page = "cuda", 32, 4, 64, 64
    total = sum(lengths)
    backend = object.__new__(AiterAttnBackend)
    backend._fp8_prefill_q_enabled = enabled
    backend.page_size = page
    backend.input_dtype = torch.bfloat16
    backend.kv_cache_dtype = fp8_dtype
    backend.q_scale = torch.ones(1, device=device)
    backend.k_scale = torch.tensor([0.2], device=device)
    backend.v_scale = torch.tensor([0.3], device=device)
    backend.muse_reuse_extend_metadata = True
    backend.muse_extend_gluon = False
    # Other Muse flags have False class defaults; keep generic attention here.
    block_table = torch.arange(8, device=device, dtype=torch.int32).view(2, 4)
    cu_q = torch.tensor([0, lengths[0], total], device=device, dtype=torch.int32)
    seq_lens = torch.tensor(
        [64 + lengths[0], 128 + lengths[1]], device=device, dtype=torch.int32
    )
    backend.forward_metadata = SimpleNamespace(
        kv_indices=block_table,
        swa_page_table=None,
        qo_indptr=cu_q,
        max_q_len=max(lengths),
    )
    k = torch.randn(8, page, hk, d, device=device).clamp(-10, 10).to(fp8_dtype)
    v = torch.randn(8, page, hk, d, device=device).clamp(-10, 10).to(fp8_dtype)
    backend.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(read=lambda _: SimpleNamespace(kv=lambda: (k, v)))
    )
    qkv = torch.randn(total, (hq + 2 * hk) * d, device=device, dtype=torch.bfloat16)
    q = qkv[:, : hq * d]
    before = qkv.clone()
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=hq,
        tp_k_head_num=hk,
        tp_v_head_num=hk,
        qk_head_dim=d,
        v_head_dim=d,
        scaling=d**-0.5,
        sliding_window_size=window,
        logit_cap=0.0,
        is_cross_attention=False,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        spec_info=None,
        batch_size=2,
        seq_lens=seq_lens,
        _attn_output=torch.empty(total, hq * d, device=device, dtype=torch.bfloat16),
    )
    sinks = torch.randn(hq, device=device, dtype=torch.float32)
    actual = backend._forward_extend_unified(
        q, layer, batch, 2, (-1, -1), sinks, backend.k_scale, backend.v_scale
    )
    q_ref, q_descale = backend._quantize_q_fp8(q) if enabled else (q, None)
    reference = torch.empty(total, hq, d, device=device, dtype=torch.bfloat16)
    unified_attention(
        q=q_ref.view(total, hq, d),
        k=k,
        v=v,
        out=reference,
        cu_seqlens_q=cu_q,
        seqused_k=seq_lens,
        max_seqlen_q=max(lengths),
        max_seqlen_k=4 * page,
        softmax_scale=layer.scaling,
        causal=True,
        window_size=((window - 1, 0) if window > 0 else (-1, -1)),
        block_table=block_table,
        softcap=0.0,
        sinks=sinks,
        q_descale=q_descale,
        k_descale=backend.k_scale,
        v_descale=backend.v_scale,
    )
    torch.cuda.synchronize()
    assert actual.data_ptr() == batch._attn_output.data_ptr()
    assert torch.equal(qkv.view(torch.int16), before.view(torch.int16))
    torch.testing.assert_close(actual.view_as(reference), reference, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
