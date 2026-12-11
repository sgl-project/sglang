"""Single-card A3/A5 accuracy for the framework's eager MLA FIA decode path."""

import math
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=45, suite="extra-b-test-1-npu-a3")
register_npu_ci(est_time=45, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=90, suite="nightly-acc-test-4-npu-a5", nightly=True)


@pytest.fixture(scope="module")
def npu():
    from sglang.srt.hardware_backend.npu.attention.mla_preprocess import (
        is_fia_nz,
        is_mla_preprocess_enabled,
    )

    with pytest.MonkeyPatch.context() as env:
        env.setenv("SGLANG_USE_FIA_NZ", "0")
        env.setenv("SGLANG_NPU_USE_MLAPO", "0")
        is_mla_preprocess_enabled.cache_clear()
        is_fia_nz.cache_clear()
        yield torch.device("npu")
    is_mla_preprocess_enabled.cache_clear()
    is_fia_nz.cache_clear()


@pytest.mark.parametrize("heads", range(1, 9), ids=lambda n: f"{n}q-1kv")
@pytest.mark.parametrize("modelslim", [False, True], ids=["bf16-fia-v1", "fp8-fia-v2"])
def test_paged_mla_decode(npu, heads, modelslim):
    from sgl_kernel_npu.operators import attention
    from sgl_kernel_npu.operators.utils.generation import Generation, get_hardware

    from sglang.srt.hardware_backend.npu.attention import ascend_backend
    from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool
    from sglang.srt.layers.quantization.modelslim.schemes import (
        ModelSlimQFP8DynamicKVFP8Scheme,
    )
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.runtime_context import get_parallel

    if modelslim and get_hardware().generation is Generation.ARCH22:
        pytest.skip("The ModelSlim MLA FP8 KV cache requires A5")

    # DeepSeek-V2 MLA uses the pre-absorption QK scale, including YaRN.
    latent, rope, page = 512, 64, 128
    scale = 192**-0.5 * (1 + 0.1 * 0.707 * math.log(40)) ** 2
    layer = RadixAttention(
        heads, latent + rope, scale, 1, layer_id=0, v_head_dim=latent
    )
    lengths = [255, 129]
    table = torch.tensor([[2, 1], [4, 3]], dtype=torch.int32, device="cpu")
    generator = torch.Generator(device="cpu").manual_seed(42)

    def randn(*shape):
        return torch.randn(shape, device="cpu", generator=generator).to(torch.bfloat16)

    query = randn(2, heads, latent + rope)
    cache = randn(5, page, 1, latent + rope)
    q, q_rope = (t.contiguous().to(npu) for t in query.split((latent, rope), dim=-1))
    kv, k_rope = (t.contiguous().to(npu) for t in cache.split((latent, rope), dim=-1))
    ref_q_rope = query[..., latent:].float()
    q_descale = None
    if modelslim:
        scheme = ModelSlimQFP8DynamicKVFP8Scheme("self_attn", "fp8_e4m3")
        scheme.create_weights(
            layer,
            kv_lora_rank=latent,
            qk_rope_head_dim=rope,
            params_dtype=torch.bfloat16,
        )
        layer.to(npu)
        layer.fa_k_scale.data.fill_(1 / 32)
        layer.fa_k_scale.modelslim_loaded = True
        scheme.process_weights_after_loading(layer)
        layer.scheme = scheme
        q, q_descale = scheme.quantize_query(q)
        kv, k_rope, _ = scheme.quantize_cache(kv, k_rope)
        # Match the BF16 RoPE compensation in DeepSeek's MLA prepare step.
        q_rope = (q_rope.float() / (q_descale * scheme.k_scale)).bfloat16()
        ref_q = q.float().cpu() * q_descale.cpu()
        ref_q_rope = q_rope.float().cpu() * (q_descale.cpu() * scheme.k_scale.cpu())
        ref_kv = kv.float().cpu() * scheme.k_scale.cpu()
        operator = "fused_infer_attention_score_v2"
    else:
        ref_q = query[..., :latent].float()
        ref_kv = cache[..., :latent].float()
        operator = "fused_infer_attention_score"

    with get_parallel().override(attn_dcp_size=1, attn_dcp_rank=0):
        pool = NPUMLATokenToKVPool(
            size=(cache.shape[0] - 1) * page,  # The pool adds a padding page.
            page_size=page,
            dtype=kv.dtype,
            kv_lora_rank=latent,
            qk_rope_head_dim=rope,
            layer_num=1,
            device=npu.type,
            enable_memory_saver=False,
            modelslim_cache_layout=(
                scheme.get_cache_layout(use_mla_backend=True) if modelslim else None
            ),
        )
    key_buffer = pool.get_key_buffer(layer.layer_id)
    rope_buffer = pool.get_value_buffer(layer.layer_id)
    key_buffer.copy_(kv)
    rope_buffer.copy_(k_rope)

    # Leave the newest token in each request for forward_decode to write.
    slots = [
        int(table[i, (length - 1) // page]) * page + (length - 1) % page
        for i, length in enumerate(lengths)
    ]
    for slot in slots:
        key_buffer.flatten(0, 1)[slot].view(torch.uint8).zero_()
        rope_buffer.flatten(0, 1)[slot].zero_()
    current_k, current_rope = (
        t.contiguous().to(npu)
        for t in cache.flatten(0, 1)[slots].split((latent, rope), dim=-1)
    )

    backend = object.__new__(ascend_backend.AscendAttnBackend)
    backend.use_mla = backend.use_fia = True
    backend.graph_mode = backend.dense_mla_dcp_target = False
    backend.page_size, backend.kv_lora_rank, backend.qk_rope_head_dim = (
        page,
        latent,
        rope,
    )
    backend.forward_metadata = ascend_backend.ForwardMetadata(
        block_tables=table.to(npu), seq_lens_cpu_list=lengths
    )
    backend.token_to_kv_pool = pool
    batch = SimpleNamespace(
        batch_size=len(lengths),
        out_cache_loc=torch.tensor(slots, dtype=torch.int64, device=npu),
    )
    public_op = getattr(attention, operator)
    assert getattr(ascend_backend, operator) is public_op
    with patch.object(ascend_backend, operator, wraps=public_op) as fia:
        result = backend.forward_decode(
            q,
            current_k,
            current_k,
            layer,
            batch,
            q_rope=q_rope,
            k_rope=current_rope,
            q_descale=q_descale,
        )
    fia.assert_called_once()
    # Exact storage checks also catch a missing write when attention weights are tiny.
    assert torch.equal(key_buffer.view(torch.uint8).cpu(), kv.view(torch.uint8).cpu())
    assert torch.equal(rope_buffer.cpu(), k_rope.cpu())

    expected = []
    for i, length in enumerate(lengths):
        pages = table[i].long()
        keys = ref_kv[pages].reshape(-1, latent)[:length]
        key_rope = cache[pages, ..., latent:].reshape(-1, rope)[:length].float()
        logits = ref_q[i] @ keys.T + ref_q_rope[i] @ key_rope.T
        expected.append((logits * scale).softmax(dim=-1) @ keys)
    expected = torch.stack(expected).reshape(len(lengths), heads * latent).bfloat16()
    assert result.device.type == "npu"
    actual = result.cpu()
    if modelslim:
        # FIA v2 quantizes softmax probabilities to FP8 E4M3 before P @ V,
        # which introduces larger elementwise noise than BF16 FIA v1.
        cos = torch.nn.functional.cosine_similarity(
            actual.float().reshape(len(lengths), heads, latent),
            expected.float().reshape(len(lengths), heads, latent),
            dim=-1,
        )
        assert cos.min().item() >= 0.995, f"min cosine similarity too low: {cos}"
        torch.testing.assert_close(actual, expected, atol=6e-2, rtol=6e-2)
    else:
        torch.testing.assert_close(actual, expected, atol=4e-3, rtol=6e-3)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
