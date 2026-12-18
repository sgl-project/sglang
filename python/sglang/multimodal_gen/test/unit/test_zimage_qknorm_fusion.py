import unittest
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

import sglang.kernels.ops.diffusion as diffusion_ops
from sglang.kernels.ops.diffusion import BitExactFusionGate
from sglang.kernels.ops.gemm.convrot_fp8 import (
    convrot_fp8_rmsnorm_scale_prologue_supported,
    convrot_fp8_supported_capabilities,
    convrot_fp8_zimage_qk_fold_supported,
)
from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod
from sglang.multimodal_gen.runtime.layers.quantization import (
    convrot_fp8_jit,
    get_quantization_config,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding import RotaryEmbedding
from sglang.multimodal_gen.runtime.models.dits import zimage_convrot
from sglang.multimodal_gen.runtime.models.dits.zimage import (
    ZImageRMSNorm,
    ZImageTransformer2DModel,
    ZImageTransformerBlock,
    zimage_native_qk_rmsnorm,
)
from sglang.multimodal_gen.runtime.platforms import current_platform

HEAD_DIM = 128
# 6 heads of 128 and an FFN width of 2048: every linear of the block divides
# into the 256-wide groups convrot_fp8 rotates over.
BLOCK_DIM = 768


# Capability only: on a listed GPU a failed kernel build must fail the test.
_RUNS_HERE = (
    torch.cuda.is_available()
    and current_platform.is_cuda()
    and torch.cuda.get_device_capability() in convrot_fp8_supported_capabilities()
)
requires_kernel = pytest.mark.skipif(
    not _RUNS_HERE, reason="needs a GPU in the convrot_fp8 capability table"
)


class _Attend(torch.nn.Module):
    # Stands in for USPAttention: a deterministic function of the Q/K/V it is
    # handed. The attention reads both attributes to size its head padding.
    sp_attention_mode = "ulysses"
    skip_sequence_parallel = True

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        return q + 2 * k + 3 * v


class _NoRope(torch.nn.Module):
    def forward(
        self, query: torch.Tensor, key: torch.Tensor, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return query, key


def _block(quant_config, seed=None, dim=BLOCK_DIM):
    block = ZImageTransformerBlock(
        layer_id=0,
        dim=dim,
        n_heads=dim // HEAD_DIM,
        n_kv_heads=dim // HEAD_DIM,
        norm_eps=1e-5,
        qk_norm=True,
        quant_config=quant_config,
        prefix="layers.0",
    ).to(device="cuda", dtype=torch.bfloat16)
    block.attention.attn = _Attend()
    block.attention.rotary_emb = _NoRope()
    if seed is None:
        return block
    gen = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for name, param in block.named_parameters():
            noise = torch.randn(param.shape, device="cuda", generator=gen)
            if param.dim() == 1 and "norm" in name:
                param.copy_((1.0 + 0.1 * noise).to(torch.bfloat16))
            else:
                param.copy_((0.05 * noise).to(torch.bfloat16))
    for layer in _linears(block):
        layer.quant_method.process_weights_after_loading(layer)
    return block


def _linears(block):
    return (
        block.attention.to_qkv,
        block.attention.to_out[0],
        block.feed_forward.w13,
        block.feed_forward.w2,
    )


def _bf16_glue_twin(block):
    """The block as the unquantized model builds it, running `block`'s own
    layers: the BF16 model's fused glue around the quantized linears."""
    twin = _block(None)
    twin.attention.to_qkv = block.attention.to_qkv
    twin.attention.to_out = block.attention.to_out
    twin.attention.norm_q = block.attention.norm_q
    twin.attention.norm_k = block.attention.norm_k
    twin.feed_forward = block.feed_forward
    twin.attention_norm1 = block.attention_norm1
    twin.attention_norm2 = block.attention_norm2
    twin.ffn_norm1 = block.ffn_norm1
    twin.ffn_norm2 = block.ffn_norm2
    twin.adaLN_modulation = block.adaLN_modulation
    return twin


def _forward_counting_glue(block, x, adaln_input, **rope):
    """The block's output and, per fused glue op, how many calls ran the kernel
    (a call that declines returns None and the caller falls to the eager chain)."""
    # Read here, not at import: the first access to an op imports Triton.
    glue_ops = (
        diffusion_ops.rmsnorm_scale,
        diffusion_ops.rmsnorm_tanh_residual,
        diffusion_ops.zimage_qk_rmsnorm_native,
    )
    engaged = {op: 0 for op in glue_ops}

    def recording(op):
        def call(*args, **kwargs):
            out = op(*args, **kwargs)
            engaged[op] += out is not None
            return out

        return call

    with ExitStack() as stack, torch.no_grad():
        for op in glue_ops:
            stack.enter_context(
                patch.object(diffusion_ops, op.__name__, new=recording(op))
            )
        out = block(x, None, adaln_input, **rope)
    return out, tuple(engaged[op] for op in glue_ops)


def _block_inputs(seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(
        2, 40, BLOCK_DIM, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    adaln_input = torch.randn(
        2, 256, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    return x, adaln_input


@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@requires_kernel
def test_convrot_fp8_block_keeps_the_fused_glue_of_the_bf16_block(
    single_process_model_parallel,
):
    """A Z-Image block whose linears are convrot_fp8 must launch the BF16
    block's fused norm kernels (2 RMSNorm-scale, 2 RMSNorm-tanh-residual, 2 QK
    RMSNorm); glue that falls back to the eager chains keeps the image right,
    which only the launch counts catch. The bit comparison is against the
    block the unquantized model builds around the same layer objects, so it
    turns red on a forward that branches on the quantization config."""
    block = _block(get_quantization_config("convrot_fp8")(), seed=7)
    for layer in _linears(block):
        assert not isinstance(layer.quant_method, UnquantizedLinearMethod)
    x, adaln_input = _block_inputs(seed=8)

    out, engaged = _forward_counting_glue(block, x, adaln_input)
    assert engaged == (2, 2, 2)
    ref, ref_engaged = _forward_counting_glue(_bf16_glue_twin(block), x, adaln_input)
    assert ref_engaged == (2, 2, 2)
    assert torch.equal(out, ref)


# Z-Image's width: the RMSNorm-scale rotate prologue is built for K = 3840.
MODEL_DIM = 3840


def _rope_tables(seq_len, seed):
    """(cos_sin_cache, positions, freqs_complex) as the model builds them for
    one sample: a 2D cos | sin table, no positions, and its complex twin."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    angles = 3 * torch.randn(seq_len, HEAD_DIM // 2, device="cuda", generator=gen)
    tables = ZImageTransformer2DModel._build_rope_cache(
        (torch.cos(angles), torch.sin(angles))
    )
    return tables


@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@pytest.mark.skipif(
    # A CC 10.0 or family compile target has no fold module by design.
    not (
        _RUNS_HERE
        and convrot_fp8_rmsnorm_scale_prologue_supported()
        and convrot_fp8_zimage_qk_fold_supported()
    ),
    reason="needs a convrot_fp8 compile target with the RMSNorm-scale prologue "
    "and the Z-Image q / k fold",
)
@pytest.mark.parametrize("seq_len", [4160, 4096])
def test_convrot_fp8_block_projects_v_as_the_third_batch_of_the_qk_launch(
    seq_len, single_process_model_parallel
):
    """Once the q / k fold is verified q, k and v are one three-batch launch,
    bitwise the block that keeps v in a GEMM of its own."""
    block = _block(get_quantization_config("convrot_fp8")(), seed=41, dim=MODEL_DIM)
    block.attention.rotary_emb = RotaryEmbedding(
        head_size=HEAD_DIM,
        rotary_dim=HEAD_DIM,
        is_neox_style=False,
        use_precomputed_cache=False,
    )
    gen = torch.Generator(device="cuda").manual_seed(42)
    clean = torch.randn(
        1, seq_len, MODEL_DIM, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    # Rows of every kind; first sight runs on `clean`, since NaN never equals NaN.
    special = clean.float()
    special[0, 1::8] += 3.0
    special[0, 2::8] = 0.0
    special[0, 3::8] *= 1e-39
    special[0, 4, 5], special[0, 12, 7] = float("nan"), float("inf")
    special[0, 20, 9] = float("-inf")
    special = special.to(torch.bfloat16)
    adaln_input = torch.randn(
        1, 256, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    cache, positions, freqs_complex = _rope_tables(seq_len, seed=43)
    qkv_op = convrot_fp8_jit.convrot_fp8_zimage_qkv_norm_rope_prequant
    qk_op = convrot_fp8_jit.convrot_fp8_zimage_qk_norm_rope_prequant

    def forward(x=clean):
        """The block's output and the launches of its q / k / v projection:
        (three-batch ops, two-batch folds)."""
        with (
            patch.object(
                convrot_fp8_jit,
                "convrot_fp8_zimage_qkv_norm_rope_prequant",
                wraps=qkv_op,
            ) as merged,
            patch.object(
                convrot_fp8_jit, "convrot_fp8_zimage_qk_norm_rope_prequant", wraps=qk_op
            ) as folded,
        ):
            out, _ = _forward_counting_glue(
                block,
                x,
                adaln_input,
                rope_cos_sin_cache=cache,
                rope_positions=positions,
                rope_freqs_complex=freqs_complex,
            )
        return out, (merged.call_count, folded.call_count)

    def gates(v_gate=None):
        """Fresh first-sight gates for the three folds of the block."""
        stack = ExitStack()
        folds = zimage_convrot
        for name in ("_NORM_SCALE_FOLD", "_QK_FOLD_FUSION"):
            stack.enter_context(patch.object(folds, name, BitExactFusionGate(name)))
        stack.enter_context(
            patch.object(folds, "_V_BATCH_FUSION", v_gate or BitExactFusionGate("v"))
        )
        return stack

    shut = BitExactFusionGate("v, shut")
    shut.disable()
    with gates(shut):
        forward()
        ref, calls = forward()
        assert calls == (0, 1)
        special_ref, calls = forward(special)
        assert calls == (0, 1)
    assert ref.isfinite().all()
    assert special_ref.isnan().any() and special_ref.isfinite().any()

    with gates():
        # The q / k fold's first sight keeps v in its own GEMM.
        first, calls = forward()
        assert calls == (0, 1)
        assert zimage_convrot._QK_FOLD_FUSION.verified
        assert not zimage_convrot._V_BATCH_FUSION.verified
        # First sight of the third batch: it runs beside the two-batch fold.
        second, calls = forward()
        assert calls == (1, 1) and zimage_convrot._V_BATCH_FUSION.verified
        steady, calls = forward()
        assert calls == (1, 0)
        for out in (first, second, steady):
            assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
        out, calls = forward(special)
        assert calls == (1, 0)
        assert torch.equal(out.view(torch.int16), special_ref.view(torch.int16))


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestZImageQkNormFusion(unittest.TestCase):
    def _make_norm(self, seed):
        torch.manual_seed(seed)
        norm = ZImageRMSNorm(HEAD_DIM, eps=1e-5)
        with torch.no_grad():
            norm.weight.copy_(torch.randn(HEAD_DIM) * 0.5 + 1.0)
        return norm.to(device="cuda", dtype=torch.bfloat16)

    def test_bit_exact_on_strided_qkv_view(self):
        norm_q, norm_k = self._make_norm(1), self._make_norm(2)
        heads, kv_heads = 4, 4
        total = (heads + 2 * kv_heads) * HEAD_DIM
        qkv = (torch.randn(1, 64, total, device="cuda")).to(torch.bfloat16)
        q = qkv[..., : heads * HEAD_DIM].view(1, 64, heads, HEAD_DIM)
        k = qkv[..., heads * HEAD_DIM : (heads + kv_heads) * HEAD_DIM].view(
            1, 64, kv_heads, HEAD_DIM
        )

        fused = zimage_native_qk_rmsnorm(q, k, norm_q, norm_k, HEAD_DIM)
        self.assertIsNotNone(fused)
        q_out, k_out = fused
        self.assertTrue(q_out.is_contiguous() and k_out.is_contiguous())
        self.assertTrue(
            torch.equal(q_out, norm_q(q.reshape(-1, HEAD_DIM)).view(q.shape))
        )
        self.assertTrue(
            torch.equal(k_out, norm_k(k.reshape(-1, HEAD_DIM)).view(k.shape))
        )

    def test_unsupported_head_dim_falls_back(self):
        norm = ZImageRMSNorm(64, eps=1e-5).to(device="cuda", dtype=torch.bfloat16)
        q = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        self.assertIsNone(zimage_native_qk_rmsnorm(q, k, norm, norm, 64))


if __name__ == "__main__":
    unittest.main()
