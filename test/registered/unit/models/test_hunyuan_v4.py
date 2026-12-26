import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang.srt.configs.hy_v4 import HYV4Config
from sglang.srt.models import hunyuan_v4
from sglang.srt.models.deepseek_common import deepseek_weight_loader
from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
    _decode_indexer_block_scale,
    _load_fused_indexer_wk,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TupleLinear(nn.Module):
    def __init__(self, input_size, output_size, dtype):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(output_size, input_size, dtype=dtype), requires_grad=False
        )

    def forward(self, inputs):
        return nn.functional.linear(inputs, self.weight), None


def test_attention_gate_non_bf16_model_fallback_parity():
    torch.manual_seed(0)
    attention = hunyuan_v4.HYV4Attention.__new__(hunyuan_v4.HYV4Attention)
    nn.Module.__init__(attention)
    attention.linear_gate = TupleLinear(8, 256, torch.float32)
    attention.local_gate_width = 256
    attention._gate_backend = "eager"
    attention._gate_fallback_backend = "eager"
    hidden_states = torch.randn(3, 8)
    attn_out = torch.randn(3, 256)

    gate = attention.prepare_attention_output_gate(hidden_states)
    actual = attention.apply_attention_output_gate(attn_out, gate)
    expected = attn_out * torch.sigmoid(
        nn.functional.linear(hidden_states, attention.linear_gate.weight)
    )

    torch.testing.assert_close(actual, expected)


def test_pipeline_parallelism_disables_hyv4_input_scattering():
    from sglang.srt.arg_groups.parallel_hook import _boundary_parallelism_overrides
    from sglang.srt.server_args import ServerArgs

    args = ServerArgs(
        model_path="dummy", pp_size=2, enable_attn_tp_input_scattered=True
    )
    for arch in ("HYV4ForCausalLM", "HYV4VLForConditionalGeneration"):
        assert _boundary_parallelism_overrides(args, "hunyuan_v4", arch) == {
            "enable_attn_tp_input_scattered": False
        }


def test_nextn_checkpoint_head_and_indexer_layout():
    from sglang.srt.models.hunyuan_v4_nextn import _check_single_mtp_head_weight

    suffix = "self_attn.indexer.wq_b.weight"
    name = f"model.mtp_layers.0.{suffix}"
    _check_single_mtp_head_weight(name, 2)
    for prefix in ("model.mtp_layers.1", "model.layers.2"):
        with pytest.raises(ValueError, match="single draft head"):
            _check_single_mtp_head_weight(f"{prefix}.{suffix}", 2)

    config = HYV4Config(index_n_heads=2, index_head_dim=4, qk_rope_head_dim=2)
    permute = hunyuan_v4.permute_hyv4_indexer_weight
    weight = permute(name, torch.arange(8).view(8, 1), config)
    assert weight.flatten().tolist() == [2, 3, 0, 1, 6, 7, 4, 5]
    scales = torch.tensor([2.0, 3.0])
    assert permute(name + "_scale", scales, config) is scales
    with pytest.raises(ValueError, match="align with index_head_dim"):
        permute(name + "_scale", torch.ones(4), config)


def _ref_ue8m0_dequant(
    weight: torch.Tensor, scale_u8: torch.Tensor, block_size: list[int]
) -> torch.Tensor:
    scale_f32 = torch.pow(2.0, scale_u8.to(torch.float32) - 127.0).masked_fill(
        scale_u8 == 255, float("nan")
    )
    scale_rep = scale_f32.repeat_interleave(block_size[0], dim=-2).repeat_interleave(
        block_size[1], dim=-1
    )[: weight.shape[0], : weight.shape[1]]
    return (weight.to(torch.float32) * scale_rep).to(torch.bfloat16)


def _load_wk_pair(weight, scale, quant_config, scale_suffix="weight_scale_inv"):
    fused_name = "model.layers.0.self_attn.indexer.wk_weights_proj.weight"
    fused = nn.Parameter(
        torch.zeros(weight.shape[0] + 2, weight.shape[1], dtype=torch.bfloat16),
        requires_grad=False,
    )
    pending = {}
    assert _load_fused_indexer_wk(
        f"model.layers.0.self_attn.indexer.wk.{scale_suffix}",
        scale,
        {fused_name: fused},
        pending,
        quant_config,
    )
    assert _load_fused_indexer_wk(
        "model.layers.0.self_attn.indexer.wk.weight",
        weight,
        {fused_name: fused},
        pending,
        quant_config,
    )
    assert pending == {}
    return fused


def test_fused_indexer_wk_mxfp8_ue8m0_uint8_and_permute():
    torch.manual_seed(0)
    cfg = SimpleNamespace(index_head_dim=16, qk_rope_head_dim=4, index_n_heads=2)
    wk_weight = (torch.randn(16, 64) * 2.0).to(torch.float8_e4m3fn)
    wk_scale_u8 = torch.tensor(
        [[0, 112], [113, 114], [115, 116], [117, 127]] * 4, dtype=torch.uint8
    )
    wk_name = "model.layers.0.self_attn.indexer.wk.weight"
    perm_w = hunyuan_v4.permute_hyv4_indexer_weight(wk_name, wk_weight, cfg)
    perm_s = hunyuan_v4.permute_hyv4_indexer_weight(
        "model.layers.0.self_attn.indexer.wk.weight_scale", wk_scale_u8, cfg
    )
    fused = _load_wk_pair(perm_w, perm_s, SimpleNamespace(weight_block_size=[1, 32]))
    expected = hunyuan_v4.permute_hyv4_indexer_weight(
        wk_name, _ref_ue8m0_dequant(wk_weight, wk_scale_u8, [1, 32]), cfg
    )
    torch.testing.assert_close(fused[:16], expected, atol=0, rtol=0)
    assert torch.equal(fused[16:], torch.zeros(2, 64, dtype=torch.bfloat16))


@pytest.mark.skipif(
    not hasattr(torch, "float8_e8m0fnu"), reason="torch.float8_e8m0fnu unavailable"
)
def test_fused_indexer_wk_float8_e8m0fnu_scale():
    torch.manual_seed(1)
    wk_weight = torch.randn(8, 64).to(torch.float8_e4m3fn)
    scale_u8 = torch.randint(112, 118, (8, 2), dtype=torch.uint8)
    fused = _load_wk_pair(
        wk_weight,
        scale_u8.view(torch.float8_e8m0fnu),
        SimpleNamespace(weight_block_size=[1, 32]),
    )
    torch.testing.assert_close(
        fused[:8], _ref_ue8m0_dequant(wk_weight, scale_u8, [1, 32]), atol=0, rtol=0
    )


def test_fused_indexer_wk_block128_ue8m0_and_float32_invariance(monkeypatch):
    torch.manual_seed(2)
    wk_weight = torch.randn(16, 128).to(torch.float8_e4m3fn)
    qcfg = SimpleNamespace(weight_block_size=[128, 128])
    out_u8 = _load_wk_pair(wk_weight, torch.tensor([[115]], dtype=torch.uint8), qcfg)
    out_f32 = _load_wk_pair(
        wk_weight, torch.tensor([[2.0 ** (115 - 127)]], dtype=torch.float32), qcfg
    )
    torch.testing.assert_close(out_u8[:16], out_f32[:16], atol=0, rtol=0)

    monkeypatch.setattr(deepseek_weight_loader, "_FLOAT8_E8M0FNU", None)
    decoded = _decode_indexer_block_scale(
        torch.tensor([0, 112, 127, 254, 255], dtype=torch.uint8)
    )
    torch.testing.assert_close(
        decoded[:4],
        torch.tensor([2.0**-127, 2.0**-15, 1.0, 2.0**127], dtype=torch.float32),
        atol=0,
        rtol=0,
    )
    assert torch.isnan(decoded[4])


def test_fused_indexer_wk_duplicate_aliases_inference_and_mismatch():
    torch.manual_seed(3)
    wk_weight = torch.randn(8, 64).to(torch.float8_e4m3fn)
    scale_old = torch.full((8, 2), 112, dtype=torch.uint8)
    scale_new = torch.full((8, 2), 116, dtype=torch.uint8)
    fused_name = "model.layers.0.self_attn.indexer.wk_weights_proj.weight"
    fused = nn.Parameter(torch.zeros(10, 64, dtype=torch.bfloat16), requires_grad=False)
    pending = {}
    assert _load_fused_indexer_wk(
        "model.layers.0.self_attn.indexer.wk.weight_scale",
        scale_old,
        {fused_name: fused},
        pending,
        None,
    )
    assert _load_fused_indexer_wk(
        "model.layers.0.self_attn.indexer.wk.weight_scale_inv",
        scale_new,
        {fused_name: fused},
        pending,
        SimpleNamespace(weight_block_size=None),
    )
    assert list(pending["model.layers.0.self_attn.indexer.wk"]) == ["weight_scale_inv"]
    assert _load_fused_indexer_wk(
        "model.layers.0.self_attn.indexer.wk.weight",
        wk_weight,
        {fused_name: fused},
        pending,
        SimpleNamespace(weight_block_size=None),
    )
    assert pending == {}
    torch.testing.assert_close(
        fused[:8], _ref_ue8m0_dequant(wk_weight, scale_new, [1, 32]), atol=0, rtol=0
    )

    with pytest.raises(ValueError, match="scale shape"):
        _load_wk_pair(
            wk_weight, scale_new, SimpleNamespace(weight_block_size=[128, 128])
        )


@pytest.mark.parametrize("precision", ["int4", "fp8"])
def test_hyv4_flash_expert_weight_loading(monkeypatch, precision):
    from types import SimpleNamespace

    from sglang.srt.configs.hy_v4_dfly import flatten_dfly_config_groups
    from sglang.srt.configs.hy_v4_flash import HYV4FlashConfig
    from sglang.srt.layers.moe import initialize_moe_config
    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    from sglang.srt.layers.rotary_embedding import base as rope_base
    from sglang.srt.models.hunyuan_v4_flash import HYV4FlashForConditionalGeneration
    from sglang.srt.runtime_context import get_context, get_device, get_parallel

    def grp_cfg(is_int4, act_strategy, target, **act_kw):
        w = (
            {"num_bits": 4, "type": "int", "strategy": "group", "group_size": 128}
            if is_int4
            else {
                "num_bits": 8,
                "type": "float",
                "strategy": "block",
                "block_structure": [128, 128],
            }
        )
        return {
            "format": "pack-quantized" if is_int4 else "float-quantized",
            "weights": {**w, "symmetric": True, "dynamic": False},
            "input_activations": {
                "num_bits": 8,
                "type": "float",
                "strategy": act_strategy,
                "symmetric": True,
                "dynamic": True,
                **act_kw,
            },
            "targets": [target],
        }

    attn_re = r"re:.*model\.layers\.\d+\.self_attn\.(?:linear_gate|o_proj|q_b_proj)$"
    moe_re = (
        r"re:.*model\.layers\.\d+\.mlp\.experts\.\d+\.(?:down_proj|gate_proj|up_proj)$"
    )
    lc_re = r"re:.*model\.dfly_layers\.logit_correction\.(?:gate|up|down|out)_proj$"
    raw_quant = {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "config_groups": {
            "linear_fp8": grp_cfg(False, "group", attn_re, group_size=128),
            "moe_int4": grp_cfg(True, "token", moe_re),
            "draft_fp8_block_dfly": {
                **grp_cfg(
                    False, "tensor", r"re:.*model\.dfly_layers\.\d+\.mlp\.down_proj$"
                ),
                "dfly_lc_proj": grp_cfg(True, "token", lc_re),
            },
        },
        "ignore": [
            r"re:^(?:language_model\.)?lm_head$",
            attn_re.replace(r"\d+", "0"),
            r"re:.*model\.dfly_layers\.\d+\.self_attn\.(?:q_a_proj|kv_a_proj_with_mqa)$",
        ],
    }
    text_cfg = {
        "vocab_size": 256,
        "max_position_embeddings": 256,
        "hidden_size": 128,
        "intermediate_size": 256,
        "moe_intermediate_size": 128,
        "routed_expert_hidden_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "swa_num_attention_heads": 2,
        "q_lora_rank": 128,
        "kv_lora_rank": 128,
        "qk_nope_head_dim": 64,
        "v_head_dim": 64,
        "n_routed_experts": 2,
        "num_experts_per_tok": 1,
        "index_topk": 128,
        "compressed_indexer_group_topk": 32,
        "mlp_layer_types": ["dense", "sparse"],
        "layer_types": ["deepseek_sparse_attention", "sliding_attention"],
        "indexer_types": ["full", "full"],
    }
    lm_kw = {
        "text_config": text_cfg,
        "vision_config": None,
        "language_model_only": True,
    }
    cfg = HYV4FlashConfig(**lm_kw, quantization_config=raw_quant)
    assert cfg.quantization_config["config_groups"] == flatten_dfly_config_groups(
        raw_quant["config_groups"]
    )
    assert "dfly_lc_proj" in cfg.quantization_config["config_groups"]
    assert cfg.text_config.quantization_config == cfg.quantization_config

    monkeypatch.setattr(
        CompressedTensorsConfig,
        "_check_scheme_supported",
        lambda self, min_cap, error=True: True,
    )
    monkeypatch.setattr(rope_base, "_is_cpu", True)
    ct_quant = CompressedTensorsConfig.from_config(cfg.quantization_config)
    ct_quant.update_packed_modules_mapping(
        HYV4FlashForConditionalGeneration.packed_modules_mapping
    )
    ct_quant.apply_weight_name_mapper(
        HYV4FlashForConditionalGeneration.hf_to_sglang_mapper
    )
    grp = SimpleNamespace(
        world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True
    )
    prefixes = ("tp", "pp", "attn_tp", "attn_dp", "attn_cp", "moe_tp", "moe_ep")
    par_kw = {
        **{f"{k}_size": 1 for k in prefixes},
        **{f"{k}_rank": 0 for k in prefixes},
        "tp_group": grp,
        "pp_group": grp,
        "attn_tp_group": grp,
    }
    with (
        get_context().override_server_args(model_path="dummy", device="cpu"),
        get_device().override(device="cuda"),
        get_parallel().override(**par_kw),
    ):
        initialize_moe_config()
        p_exp = "model.layers.1.mlp.experts"
        if precision == "fp8":
            fp8_quant = Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
                weight_block_size=[128, 128],
            )
            fp8_model = HYV4FlashForConditionalGeneration(
                HYV4FlashConfig(**lm_kw), quant_config=fp8_quant
            )
            fp8_gu, fp8_qb = torch.full((2, 2, 1), 0.75), torch.full((2, 1), 0.5)
            fp8_model.load_weights(
                [
                    (f"{p_exp}.gate_up_proj_scale_inv", fp8_gu),
                    ("model.layers.1.self_attn.q_b_proj.weight_scale", fp8_qb),
                ]
            )
            torch.testing.assert_close(
                fp8_model.model.layers[1].mlp.experts.w13_weight_scale_inv, fp8_gu
            )
            torch.testing.assert_close(
                fp8_model.model.layers[1].self_attn.q_b_proj.weight_scale_inv, fp8_qb
            )
            return

        pytest.importorskip(
            "sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a8_fp8",
            reason="Mixed INT4/FP8 loading requires compressed-tensors W4A8 FP8 support",
        )
        model = HYV4FlashForConditionalGeneration(cfg, quant_config=ct_quant)
        assert model.quant_config.ignore_unmatched_layers is True
        assert (
            model.quant_config.get_scheme_dict(
                nn.Linear(4, 4, device="meta"),
                "model.dfly_layers.0.self_attn.fused_qkv_a_proj_with_mqa",
            )
            is None
        )

        unloaded_seen = []
        monkeypatch.setattr(
            model,
            "_check_loaded_weights",
            lambda unloaded_params, **_kw: unloaded_seen.append(unloaded_params),
        )
        gu_p = torch.arange(2 * 256 * 16, dtype=torch.int32).reshape(2, 256, 16)
        dn_p = torch.arange(2 * 128 * 16, dtype=torch.int32).reshape(2, 128, 16)
        gu_s = torch.full((2, 256, 1), 0.25, dtype=torch.bfloat16)
        dn_s = torch.full((2, 128, 1), 0.5, dtype=torch.bfloat16)
        qb_s = torch.full((2, 1), 0.125, dtype=torch.bfloat16)
        model.load_weights(
            [
                (f"{p_exp}.gate_up_proj_packed", gu_p),
                (f"{p_exp}.down_proj_packed", dn_p),
                (f"{p_exp}.gate_up_proj_scale", gu_s),
                (f"{p_exp}.down_proj_scale", dn_s),
                ("model.layers.1.self_attn.q_b_proj.weight_scale", qb_s),
            ]
        )
        experts = model.model.layers[1].mlp.experts
        assert torch.equal(experts.w13_weight_packed, gu_p)
        assert torch.equal(experts.w2_weight_packed, dn_p)
        torch.testing.assert_close(experts.w13_weight_scale, gu_s.float())
        torch.testing.assert_close(experts.w2_weight_scale, dn_s.float())
        torch.testing.assert_close(
            model.model.layers[1].self_attn.q_b_proj.weight_scale, qb_s.float()
        )
        assert not (
            {f"{p_exp}.w13_weight_shape", f"{p_exp}.w2_weight_shape"} & unloaded_seen[0]
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
