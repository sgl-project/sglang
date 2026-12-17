"""Unit tests for convrot_fp8: layer selection, the JIT method and its helpers."""

from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    BitExactFusionGate,
    fused_layernorm_modulate,
    residual_gate_add,
)
from sglang.kernels.ops.gemm.convrot_fp8 import (
    convrot_fp8_layernorm_scale_prologue_supported,
    convrot_fp8_supported_capabilities,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    LinearBase,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.lora.linear import wrap_with_lora_layer
from sglang.multimodal_gen.runtime.layers.quantization import (
    ONLINE_QUANTIZATIONS,
    QUANTIZATION_METHODS,
    convrot,
    convrot_fp8_jit,
    convrot_int8_jit,
    get_quantization_config,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.convrot_fp8_config import (
    ConvRotFp8Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.convrot_int8_config import (
    ConvRotInt8Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.convrot_fp8_jit import (
    ConvRotFp8JitLinearMethod,
    apply_convrot_fp8_gelu_input,
    apply_convrot_fp8_shared_input,
    apply_convrot_fp8_shared_input_out,
    convrot_fp8_folds_layernorm_scale,
    convrot_fp8_fuses_gelu_input,
    convrot_fp8_shares_input,
)

_JIT_MODULE = "sglang.multimodal_gen.runtime.layers.quantization.convrot_fp8_jit"
_QWEN_MODULE = "sglang.multimodal_gen.runtime.models.dits.qwen_image"
_LOAD_JIT_KERNEL = f"{_JIT_MODULE}._load_jit_kernel"
_SP_WORLD_SIZE = f"{_QWEN_MODULE}.get_sp_world_size"


def _spy(fn):
    """A recording pass-through for the kernel op `fn` as the method module
    calls it: launch counts hold whichever helper a model reaches the op through."""
    return patch.object(convrot_fp8_jit, fn.__name__, wraps=fn)


# Per-layer rel-L2 of W8A8 e4m3 against the BF16 linear on Gaussian operands:
# each operand rounds to 3 mantissa bits (about 2.5 percent rms), the GEMM reads
# about 3.5 percent. Below the band the output is not FP8 at all.
REL_L2_BAND = (0.025, 0.055)

# Capability only: on a supported GPU a failed kernel build must fail the tests.
_ON_SUPPORTED_GPU = (
    torch.cuda.is_available()
    and torch.cuda.get_device_capability() in convrot_fp8_supported_capabilities()
)
requires_kernel = pytest.mark.skipif(
    not _ON_SUPPORTED_GPU, reason="needs a GPU in the convrot_fp8 capability table"
)
# A CC 10.0 or family compile target has no LayerNorm-scale rotate prologue.
requires_layernorm_fold = pytest.mark.skipif(
    not (_ON_SUPPORTED_GPU and convrot_fp8_layernorm_scale_prologue_supported()),
    reason="needs a convrot_fp8 compile target with the LayerNorm-scale prologue",
)


def _method_for(config, prefix, input_size=3072, output_size=32):
    layer = LinearBase(input_size=input_size, output_size=output_size)
    return config.get_quant_method(layer, prefix)


@patch(_LOAD_JIT_KERNEL)
def test_eligibility_screens_the_group_width_and_the_output_multiple_of_16(_load):
    """The rotation needs the input width to divide into groups and the FP8 GEMM
    stores 16 outputs per access: a 24-wide output must stay BF16, and both
    misses are counted as skipped, not raised, so one odd layer loads."""
    config = ConvRotFp8Config()
    assert isinstance(
        _method_for(config, "blocks.0.mod", input_size=2688), UnquantizedLinearMethod
    )
    assert isinstance(
        _method_for(config, "blocks.0.narrow", output_size=24), UnquantizedLinearMethod
    )
    selected = _method_for(config, "blocks.0.attn.to_q")
    assert isinstance(selected, ConvRotFp8JitLinearMethod)
    assert config.skipped == ["blocks.0.mod(in=2688)", "blocks.0.narrow(out=24)"]
    assert config.selected == ["blocks.0.attn.to_q"]
    assert not config.supports_input_partition("blocks.0.attn.to_out", 1536 + 128)
    assert config.supports_input_partition("blocks.0.attn.to_out", 1536)


@patch(_LOAD_JIT_KERNEL)
def test_shared_input_and_gelu_helpers_refuse_deferred_bias_and_lora(_load):
    """The helpers stand in for `layer(x)`; a layer that returns its bias
    separately would silently lose it, and a LoRA-wrapped projection is not a
    `LinearBase` at all, so eligibility must say no to both instead of
    crashing on the wrapper."""
    config = ConvRotFp8Config()
    plain = ReplicatedLinear(256, 16, quant_config=config, prefix="q")
    deferred = ReplicatedLinear(
        256, 16, skip_bias_add=True, quant_config=config, prefix="k"
    )
    bf16 = ReplicatedLinear(256, 16, quant_config=None, prefix="v")
    wrapped = wrap_with_lora_layer(plain)

    assert convrot_fp8_shares_input([plain, plain])
    assert not convrot_fp8_shares_input([plain, deferred])
    assert not convrot_fp8_shares_input([plain, bf16])
    assert not convrot_fp8_shares_input([wrapped, plain])
    assert not convrot_fp8_shares_input([])
    assert convrot_fp8_fuses_gelu_input(plain)
    assert not convrot_fp8_fuses_gelu_input(deferred)
    assert not convrot_fp8_fuses_gelu_input(bf16)
    assert not convrot_fp8_fuses_gelu_input(wrapped)


def test_convrot_fp8_name_is_registered():
    """The method census is hand-maintained: the CLI spelling must resolve to
    this config, or --quantization convrot_fp8 is an invalid method, and it
    must be listed as an online method, or the config is built without the
    --quantization-ignored-layers patterns."""
    assert "convrot_fp8" in QUANTIZATION_METHODS
    assert "convrot_fp8" in ONLINE_QUANTIZATIONS
    assert get_quantization_config("convrot_fp8") is ConvRotFp8Config


@patch(_LOAD_JIT_KERNEL)
@patch.object(convrot_int8_jit, "_load_jit_kernel")
def test_convrot_family_helpers_dispatch_on_the_method_of_the_layers(_int8, _fp8):
    """The model files reach both ConvRot methods through the family module
    only: its predicates must answer for an INT8, an FP8 and a BF16 layer what
    the method's own predicate answers, and its apply must hand the method's
    apply the arguments it was given. A dispatch that drops a method keeps the
    image right and loses that method's fusions."""
    int8_config = ConvRotInt8Config(backend="jit")
    int8 = ReplicatedLinear(256, 16, quant_config=int8_config, prefix="q")
    fp8 = ReplicatedLinear(256, 16, quant_config=ConvRotFp8Config(), prefix="q")
    bf16 = ReplicatedLinear(256, 16, quant_config=None, prefix="q")
    assert convrot_int8_jit.convrot_int8_shares_input([int8])
    assert convrot_fp8_shares_input([fp8])
    layers = (int8, fp8, bf16)
    shares = [convrot.convrot_shares_input([layer]) for layer in layers]
    fuses_gelu = [convrot.convrot_fuses_gelu_input(layer) for layer in layers]
    assert shares == fuses_gelu == [True, True, False]
    assert not convrot.convrot_shares_input([int8, fp8])

    x = torch.zeros(2, 256)
    forms = ("shared_input", "shared_input_out", "gelu_input")
    for layer, method in ((int8, "int8"), (fp8, "fp8")):
        # Patched in the family module, which binds each method's helper by name.
        with ExitStack() as stack:
            shared, shared_out, gelu = (
                stack.enter_context(
                    patch.object(convrot, f"apply_convrot_{method}_{form}")
                )
                for form in forms
            )
            assert convrot.apply_convrot_shared_input(x, [layer]) is shared.return_value
            convrot.apply_convrot_shared_input_out(x, [layer], [x])
            assert convrot.apply_convrot_gelu_input(layer, x) is gelu.return_value
        shared.assert_called_once_with(x=x, layers=[layer])
        shared_out.assert_called_once_with(x=x, layers=[layer], outs=[x])
        gelu.assert_called_once_with(layer=layer, x=x)


def _qwen_attention(quant_config, *, device):
    from sglang.multimodal_gen.runtime.models.dits.qwen_image import (
        QwenImageCrossAttention,
    )

    with torch.device(device):
        return QwenImageCrossAttention(
            dim=256,
            num_heads=2,
            head_dim=128,
            added_kv_proj_dim=256,
            quant_config=quant_config,
            prefix="transformer_blocks.0.attn",
        )


def _seed_and_quantize(layer, seed):
    """Gaussian BF16 weights and bias into `layer`, then the loader's post-load
    hook; returns the BF16 (weight, bias) it quantized."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        layer.weight.copy_(
            (torch.randn(layer.weight.shape, device="cuda", generator=gen) * 0.02).to(
                torch.bfloat16
            )
        )
        if layer.bias is not None:
            layer.bias.copy_(
                torch.randn(layer.bias.shape, device="cuda", generator=gen).to(
                    torch.bfloat16
                )
            )
    bias = None if layer.bias is None else layer.bias.data.clone()
    reference = (layer.weight.data.clone(), bias)
    layer.quant_method.process_weights_after_loading(layer)
    return reference


def _quantized_layer(config, in_features, out_features, prefix, seed):
    layer = ReplicatedLinear(
        in_features,
        out_features,
        bias=True,
        params_dtype=torch.bfloat16,
        quant_config=config,
        prefix=prefix,
    ).cuda()
    return layer, _seed_and_quantize(layer, seed)


@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@requires_kernel
def test_apply_matches_the_bf16_linear_within_the_e4m3_band():
    """End to end through the loader's post-load hook and `layer(x)`: the
    weight lands as e4m3 [N, K] with an fp32 [N] scale, the output sits in
    the W8A8 e4m3 error band against the BF16 linear (below the band it is not
    FP8, above it a scale or layout is wrong), FP16 activations round-trip, and
    the shared-input and gelu-input helpers reproduce `layer(x)` bitwise."""
    config = ConvRotFp8Config()
    q, (w_q, b_q) = _quantized_layer(config, 3072, 3072, "attn.to_q", seed=1)
    k, _ = _quantized_layer(config, 3072, 3072, "attn.to_k", seed=2)
    assert q.weight.dtype == torch.float8_e4m3fn
    assert tuple(q.weight.shape) == (3072, 3072)
    assert q.weight_scale.dtype == torch.float32
    assert tuple(q.weight_scale.shape) == (3072,)

    gen = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn(64, 3072, device="cuda", dtype=torch.bfloat16, generator=gen)
    out = q(x)[0]
    reference = F.linear(x, w_q, b_q).float()
    rel_l2 = (
        (out.float() - reference).norm() / (reference - b_q.float()).norm()
    ).item()
    assert REL_L2_BAND[0] <= rel_l2 <= REL_L2_BAND[1], rel_l2

    assert q(x.to(torch.float16))[0].dtype == torch.float16

    assert convrot_fp8_shares_input([q, k])
    shared = apply_convrot_fp8_shared_input(x, [q, k])
    assert torch.equal(shared[0], out)
    assert torch.equal(shared[1], k(x)[0])
    joint = torch.zeros(2, 64, 3072, device="cuda", dtype=torch.bfloat16)
    apply_convrot_fp8_shared_input_out(x, [q, k], [joint[0], joint[1]])
    assert torch.equal(joint[0], out)
    assert torch.equal(joint[1], shared[1])

    assert convrot_fp8_fuses_gelu_input(q)
    assert torch.equal(
        apply_convrot_fp8_gelu_input(q, x), q(F.gelu(x, approximate="tanh"))[0]
    )


@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@requires_kernel
def test_qwen_feed_forward_takes_the_fused_gelu_input_branch_once():
    """The FFN's forward must run the GELU inside the rotate of a convrot_fp8
    down-projection and reproduce the eager GELU-then-layer chain bitwise; a
    branch that silently falls to the plain path keeps the output right and
    loses the fusion, which only the launches catch."""
    from sglang.multimodal_gen.runtime.models.dits.qwen_image import (
        QwenImageFeedForward,
    )

    ffn = QwenImageFeedForward(
        256,
        256,
        quant_config=ConvRotFp8Config(),
        prefix="transformer_blocks.0.img_mlp",
        replicated=True,
    ).cuda()
    assert isinstance(ffn.net[2].quant_method, ConvRotFp8JitLinearMethod)
    _seed_and_quantize(ffn.net[0].proj, seed=11)
    _seed_and_quantize(ffn.net[2], seed=12)
    assert ffn.net[2].weight.dtype == torch.float8_e4m3fn
    gen = torch.Generator(device="cuda").manual_seed(13)
    x = torch.randn(1, 64, 256, device="cuda", dtype=torch.bfloat16, generator=gen)

    with _spy(convrot_fp8_jit.convrot_fp8_fused_linear) as linear:
        out, out_bias = ffn.forward_with_bias(x)
    # the up-projection, then the down-projection with the GELU in its rotate
    gelu_inputs = [
        call.kwargs.get("gelu_input", False) for call in linear.call_args_list
    ]
    assert gelu_inputs == [False, True]
    assert out_bias is None
    eager, _ = ffn.net[2](F.gelu(ffn.net[0].proj(x)[0], approximate="tanh"))
    assert torch.equal(out, eager)


class _RecordingAttention(torch.nn.Module):
    # Stands in for USPAttention: a deterministic function of the Q/K/V it is
    # handed, in the [B, S, H, D] layout, so the projections decide the output.
    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        if kwargs["q_prefix"] is not None:
            q = torch.cat([kwargs["q_prefix"], q], dim=1)
            k = torch.cat([kwargs["k_prefix"], k], dim=1)
            v = torch.cat([kwargs["v_prefix"], v], dim=1)
        return q + k + v


class _Passthrough(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return x, None


@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@requires_kernel
def test_qwen_attention_forward_takes_the_fp8_shared_input_path_once_per_stream(
    single_process_model_parallel,
):
    """The attention's forward must rotate and quantize each stream once for
    its three projections: on the joint text-image buffer path with the six
    GEMMs writing into the buffers, on a masked forward and through the
    dispatch of dits/common.py with none doing so, each bitwise the per-layer
    projections; a branch that silently falls to the per-layer path keeps the
    output right and triples the rotate launches."""
    attn = _qwen_attention(ConvRotFp8Config(), device="cuda")
    text_qkv = (attn.add_q_proj, attn.add_k_proj, attn.add_v_proj)
    for i, layer in enumerate((attn.to_q, attn.to_k, attn.to_v, *text_qkv)):
        _seed_and_quantize(layer, seed=20 + i)
    attn.attn = _RecordingAttention()
    attn.to_out = torch.nn.ModuleList([_Passthrough()])
    attn.to_add_out = _Passthrough()
    gen = torch.Generator(device="cuda").manual_seed(26)
    hidden = torch.randn(1, 13, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
    encoder = torch.randn(1, 5, 256, device="cuda", dtype=torch.bfloat16, generator=gen)
    mask = torch.ones(1, 5, dtype=torch.bool, device="cuda")

    def forward(**kwargs):
        with (
            torch.no_grad(),
            patch(_SP_WORLD_SIZE, return_value=1),
            _spy(convrot_fp8_jit.convrot_fp8_rotate_quantize_activation) as rotate,
            _spy(convrot_fp8_jit.convrot_fp8_linear_prequant) as gemm,
        ):
            out = attn.forward(
                hidden_states=hidden,
                encoder_hidden_states=encoder,
                image_rotary_emb=None,
                **kwargs,
            )
        into_buffers = sum("out" in call.kwargs for call in gemm.call_args_list)
        return out, (rotate.call_count, gemm.call_count, into_buffers)

    joint_out, launches = forward()
    assert launches == (2, 6, 6)
    masked_out, launches = forward(encoder_hidden_states_mask=mask)
    assert launches == (2, 6, 0)

    # Without its own flag the attention projects through dits/common.py.
    attn.separate_convrot_qkv_proj = False
    common_out, launches = forward()
    assert launches == (2, 6, 0)
    # The per-layer chain: no predicate accepts the layers either.
    with patch.object(convrot_fp8_jit, "_is_jit_fp8", return_value=False):
        ref_out, launches = forward()
        assert launches == (0, 0, 0)
        ref_masked, launches = forward(encoder_hidden_states_mask=mask)
        assert launches == (0, 0, 0)
    for got, expected in (
        (joint_out, ref_out),
        (masked_out, ref_masked),
        (common_out, ref_out),
    ):
        assert torch.equal(got[0], expected[0])
        assert torch.equal(got[1], expected[1])


class _CapturingAttention(torch.nn.Module):
    # Stands in for an attention op: keeps the Q, K and V it is handed, so a test
    # compares the projections themselves, and returns a function of them.
    def __init__(self):
        super().__init__()
        self.seen: list[torch.Tensor] = []

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        self.seen.extend((q.clone(), k.clone(), v.clone()))
        return q + k.sum(dim=1, keepdim=True) + 2 * v.sum(dim=1, keepdim=True)

    def forward_with_replicated_kv_prefix(self, q, kp, vp, k, v):
        return self(q, torch.cat([kp, k], 1), torch.cat([vp, v], 1))

    def take_seen(self) -> list[torch.Tensor]:
        seen, self.seen = self.seen, []
        return seen


def _layernorm_rows(rows, width, seed):
    """BF16 [1, rows, width] hidden states: Gaussian rows far from zero mean,
    then an all-zero row, a subnormal row and a row that carries a NaN."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = 40.0 * torch.randn(rows, width, device="cuda", generator=gen)
    x += 300.0 * torch.randn(1, width, device="cuda", generator=gen)
    x[rows - 3] = 0.0
    x[rows - 2] *= 1e-40
    x[rows - 1, 7] = float("nan")
    return x.to(torch.bfloat16)[None]


@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@requires_layernorm_fold
def test_qwen_image21_block_stacks_its_folds_on_a_cached_prefix_step(
    single_process_model_parallel,
):
    """On a cached-prefix step the modulation, into-buffer, SiLU-mul and
    residual folds stack, bitwise the block on a build without the rotate
    prologues and the residual epilogue, which runs the kernels they replace."""
    from sglang.kernels.ops.diffusion import qknorm_complex_rope_pack_
    from sglang.multimodal_gen.configs.models.dits.qwenimage21 import (
        QwenImage21ArchConfig,
    )
    from sglang.multimodal_gen.runtime.models.dits import qwen_image21

    block = qwen_image21.QwenImage21TransformerBlock(
        QwenImage21ArchConfig(), ConvRotFp8Config(), "transformer_blocks.0", 0
    ).to(device="cuda", dtype=torch.bfloat16)
    attn, mlp = block.attn, block.img_mlp
    projections = (attn.to_q, attn.to_k, attn.to_v, attn.to_out[0])
    for i, layer in enumerate((*projections, mlp.gate_layer, mlp.proj, mlp.out)):
        assert isinstance(layer.quant_method, ConvRotFp8JitLinearMethod)
        _seed_and_quantize(layer, seed=110 + i)
    attention = _CapturingAttention()
    attn.local_attn = attn.target_attn = attention
    # 3 text tokens in front of a 32x32 target grid
    layout = qwen_image21.build_layout([False] * 3, [(1, 32, 32)], (16, 56, 56), "cuda")
    ropes = [layout["target_rope"]]
    # 1024 rows: a GEMM tile that has the residual epilogue
    x = _layernorm_rows(1024, 4096, seed=117)
    gen = torch.Generator(device="cuda").manual_seed(118)
    prefix = torch.randn(1, 3, 4096, device="cuda", generator=gen).to(torch.bfloat16)

    def modulation():
        scale1, gate1, scale2, gate2 = (
            (0.5 * torch.randn(1, 4 * 4096, device="cuda", generator=gen))
            .to(torch.bfloat16)[:, None]
            .chunk(4, dim=-1)
        )
        return scale1, gate1.tanh(), scale2, gate2.tanh()

    target_modulation, prefix_modulation = modulation(), modulation()
    caches = [[{}]]

    def forward(prefix_states=None):
        return block(
            x,
            target_modulation,
            [{"hidden_states": prefix_states}],
            prefix_modulation,
            [layout],
            ropes,
            caches,
            None,
        )

    # The rotate with the modulation, the GEMM with the residual add, and the
    # two in one linear with the SiLU-mul in its rotate.
    fold_ops = (
        convrot_fp8_jit.convrot_fp8_rotate_quantize_layernorm_scale,
        convrot_fp8_jit.convrot_fp8_fused_linear_residual,
        convrot_fp8_jit.convrot_fp8_fused_linear_gated_residual,
    )
    replaced = {
        "qknorm_complex_rope_pack_": qknorm_complex_rope_pack_,
        "fused_layernorm_modulate": fused_layernorm_modulate,
        "residual_gate_add": residual_gate_add,
    }

    def step():
        """The block's outputs, the launches of each fold op and of each kernel
        a fold replaces, and whether the pack kernel was handed K and V."""
        with torch.no_grad(), ExitStack() as stack:
            folds = [stack.enter_context(_spy(op)) for op in fold_ops]
            pack, *kernels = [
                stack.enter_context(patch.object(qwen_image21, name, wraps=op))
                for name, op in replaced.items()
            ]
            out = forward()
        sources = [
            (call.args[8] is not None, call.args[9] is not None)
            for call in pack.call_args_list
        ]
        launches = [mock.call_count for mock in (*folds, *kernels)]
        return (out, *attention.take_seen()), launches, sources

    fresh_gates = (
        patch.object(qwen_image21, "_MODULATION_FUSION", BitExactFusionGate("t")),
        patch.object(qwen_image21, "_MODULATION_FOLD", BitExactFusionGate("t")),
        patch.object(qwen_image21, "_KV_PACK_CUDA_FUSION", BitExactFusionGate("t")),
    )
    with fresh_gates[0], fresh_gates[1], fresh_gates[2]:
        # The prefill fills the prefix cache and passes every first-call check.
        with torch.no_grad():
            forward(prefix)
        attention.take_seen()
        pack_gate = qwen_image21._KV_PACK_CUDA_FUSION
        assert pack_gate.verified and not pack_gate.disabled
        assert qwen_image21._MODULATION_FOLD.verified

        outs, launches, sources = step()
        # K and V were written into the pack kernel's buffers by their GEMMs.
        assert (launches, sources) == ([2, 1, 1, 0, 0], [(False, False)])
        with ExitStack() as stack:
            for capability in (
                "convrot_fp8_layernorm_scale_prologue_supported",
                "convrot_fp8_gated_prologue_supported",
                "convrot_fp8_gemm_folds_residual",
            ):
                stack.enter_context(
                    patch.object(convrot_fp8_jit, capability, return_value=False)
                )
            ref_outs, launches, _ = step()
        assert launches == [0, 0, 0, 2, 2]
        for got, expected in zip(outs, ref_outs, strict=True):
            assert torch.equal(got.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skip(reason="Temporarily disabled: convrot_fp8 GPU tests, see #56869")
@requires_layernorm_fold
def test_layernorm_scale_fold_screens_what_its_kernel_does_not_take():
    """The fold stands in for the modulation kernel plus the shared-input
    rotate only on operands its kernel loads: a contiguous 32-byte aligned
    BF16 [B, S, 4096] and BF16 [B, 4096] modulation rows on the layers'
    device. Anything else must decline, not reach the kernel's refusal."""
    config = ConvRotFp8Config()
    layer, _ = _quantized_layer(config, 4096, 256, "to_q", seed=80)
    narrow, _ = _quantized_layer(config, 2048, 256, "to_q", seed=81)
    x = torch.randn(2, 8, 4096, device="cuda").to(torch.bfloat16)
    scale = torch.randn(2, 4 * 4096, device="cuda").to(torch.bfloat16)[:, 8192:12288]
    offset = torch.empty(2 * 8 * 4096 + 8, device="cuda", dtype=torch.bfloat16)[8:]

    assert convrot_fp8_folds_layernorm_scale([layer, layer], x, scale)
    assert not convrot_fp8_folds_layernorm_scale(
        [wrap_with_lora_layer(layer)], x, scale
    )
    assert not convrot_fp8_folds_layernorm_scale(
        [narrow], x[..., :2048].contiguous(), scale[:, :2048].contiguous()
    )
    assert not convrot_fp8_folds_layernorm_scale([layer], x.float(), scale)
    assert not convrot_fp8_folds_layernorm_scale([layer], x[:, ::2], scale)
    assert not convrot_fp8_folds_layernorm_scale([layer], x, scale[:1])
    assert not convrot_fp8_folds_layernorm_scale(
        [layer], offset.view(2, 8, 4096), scale
    )
    with patch(
        f"{_JIT_MODULE}.convrot_fp8_layernorm_scale_prologue_supported",
        return_value=False,
    ):
        assert not convrot_fp8_folds_layernorm_scale([layer, layer], x, scale)
