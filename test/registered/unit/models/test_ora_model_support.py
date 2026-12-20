from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.linear import ColumnParallelLinear, ReplicatedLinear
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
    ModelOptFp4LinearMethod,
)
from sglang.srt.layers.quantization.row_fp8_weights import (
    PrepackedNvFp4Linear,
    expand_row_scale_weight,
    expand_row_scale_weights,
    get_row_fp8_precision,
    has_learned_mask_embedding,
    reject_unexpanded_row_fp8_weight,
    resolve_row_fp8_quantization,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.models.dflash import CandidateSelector, DFlash2DraftModel
from sglang.srt.speculative.dflash_candidate_topk import _project_candidate_logits
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def test_row_fp8_expansion_parity_and_w8a8_corrections():
    raw = torch.tensor([[1.0, -2.0, 0.5, 4.0], [0.25, -0.5, 0.0, 1.5]])
    s = raw.abs().amax(dim=1) / 448.0
    p = (raw / s[:, None]).to(torch.float8_e4m3fn)
    exp = (p.float() * s[:, None].float()).to(torch.bfloat16)
    assert torch.equal(expand_row_scale_weight(p, s, name="proj.weight"), exp)

    tb = int(p.view(torch.uint8).view(-1)[1].item()) ^ 0x01
    idx, val = torch.tensor([1]), torch.tensor([tb], dtype=torch.uint8)
    assert torch.equal(
        expand_row_scale_weight(p, s, w8a8_indices=idx, w8a8_values=val), exp
    )
    patched = expand_row_scale_weight(
        p, s, w8a8_indices=idx, w8a8_values=val, apply_w8a8_corrections=True
    )
    p2 = p.clone()
    p2.view(torch.uint8).view(-1)[1] = tb
    assert torch.equal(patched, (p2.float() * s[:, None].float()).to(torch.bfloat16))

    bf16 = torch.ones(4, dtype=torch.bfloat16)
    out = list(
        expand_row_scale_weights(
            [
                ("norm.weight", bf16),
                ("proj.row_scale", s),
                ("proj.weight", p),
                ("proj.w8a8_indices", idx),
                ("proj.w8a8_values", val),
            ],
            apply_w8a8_corrections=True,
        )
    )
    assert out[0] == ("norm.weight", bf16) and out[1][0] == "proj.weight"
    assert torch.equal(out[1][1], patched)


def test_row_fp8_refuses_silent_skip():
    with pytest.raises(ValueError, match="without float8_e4m3fn"):
        list(expand_row_scale_weights([("proj.row_scale", torch.ones(4))]))
    with pytest.raises(ValueError, match="without .row_scale"):
        list(
            expand_row_scale_weights(
                [
                    ("proj.w8a8_indices", torch.tensor([0])),
                    ("proj.w8a8_values", torch.tensor([1], dtype=torch.uint8)),
                ]
            )
        )
    for suf in (
        ".row_scale",
        ".w8a8_indices",
        ".w8a8_values",
        ".packed_weight",
        ".block_scale",
        ".input_quant",
        ".weight_quant",
    ):
        with pytest.raises(ValueError, match="refusing to silently skip"):
            reject_unexpanded_row_fp8_weight(f"layers.0.self_attn.q_proj{suf}")
    reject_unexpanded_row_fp8_weight("model.layers.0.self_attn.rotary_emb.inv_freq")


def test_model_config_auto_detects_ora_precision():
    _cfg = lambda p: SimpleNamespace(
        architectures=["Qwen3_5ForConditionalGeneration"], ora_precision=p
    )
    assert resolve_row_fp8_quantization(_cfg("fp8"), None) == "fp8"
    assert resolve_row_fp8_quantization(_cfg("bf16"), None) is None
    for prec, base_q, expl, exp in [
        ("bf16", "modelopt_fp4", False, None),
        ("nvfp4", "modelopt_fp4", False, None),
        ("fp8", "modelopt_fp4", False, "fp8"),
        (
            "fp8",
            None,
            True,
            None,
        ),  # explicit --speculative-draft-model-quantization unquant
        ("bf16", "fp8", True, "fp8"),
    ]:
        assert (
            resolve_row_fp8_quantization(
                _cfg(prec),
                base_q,
                is_draft_model=True,
                is_draft_quantization_explicit=expl,
            )
            == exp
        )


def test_modelopt_fp4_mixed_row_fp8_dispatch():
    quant_dict = {
        "quant_algo": "NVFP4_AWQ",
        "group_size": 16,
        "exclude_modules": [
            "*self_attn*",
            "*linear_attn*",
            "lm_head",
            "model.visual*",
        ],
        "hf_config": SimpleNamespace(ora_precision="nvfp4"),
        "packed_modules_mapping": {},
    }
    mixed_cfg = ModelOptFp4Config.from_config(quant_dict)
    mixed_cfg.packed_modules_mapping = {}
    assert isinstance(mixed_cfg.excluded_linear_fp8_config, Fp8Config)

    with published_topology():
        linear_layer = ColumnParallelLinear(16, 16, bias=False)
        lm_head_layer = ParallelLMHead(32, 16)

    for name, expected_cls in [
        ("model.layers.0.mlp.gate_up_proj", ModelOptFp4LinearMethod),
        ("model.layers.0.self_attn.qkv_proj", Fp8LinearMethod),
        ("model.layers.0.linear_attn.out_proj", Fp8LinearMethod),
    ]:
        assert isinstance(mixed_cfg.get_quant_method(linear_layer, name), expected_cls)
    assert isinstance(
        mixed_cfg.get_quant_method(lm_head_layer, "lm_head"), UnquantizedLinearMethod
    )

    # standard NVFP4 checkpoint without ora_precision keeps excluded layers unquantized
    plain_cfg = ModelOptFp4Config.from_config(
        {
            "quant_algo": "NVFP4_AWQ",
            "group_size": 16,
            "exclude_modules": ["*self_attn*", "lm_head"],
            "hf_config": SimpleNamespace(),
        }
    )
    plain_cfg.packed_modules_mapping = {}
    assert plain_cfg.excluded_linear_fp8_config is None
    assert isinstance(
        plain_cfg.get_quant_method(linear_layer, "model.layers.0.self_attn.qkv_proj"),
        UnquantizedLinearMethod,
    )


def test_prepacked_nvfp4_linear_forward_and_helpers():
    assert get_row_fp8_precision(SimpleNamespace(ora_precision="NVFP4")) == "nvfp4"
    assert has_learned_mask_embedding(SimpleNamespace(ora={"mask_embedding": True}))
    assert not has_learned_mask_embedding(
        SimpleNamespace(ora={"mask_embedding": False})
    )

    packed_weight = torch.randint(0, 255, (16, 16), dtype=torch.uint8)
    block_scale = torch.randint(0, 255, (16, 2), dtype=torch.uint8)
    input_quant = torch.tensor([2.0], dtype=torch.float32)
    weight_quant = torch.tensor([4.0], dtype=torch.float32)
    layer = PrepackedNvFp4Linear(packed_weight, block_scale, input_quant, weight_quant)
    assert torch.allclose(layer.alpha, torch.tensor([0.125]))

    captured = {}

    def _fake_fp4_quantize(rows, global_scale, *, sf_vec_size, is_sf_swizzled_layout):
        captured["quant_args"] = (rows.shape, sf_vec_size, is_sf_swizzled_layout)
        m, k = rows.shape
        return torch.zeros((m, k // 2), dtype=torch.uint8), torch.zeros(
            (m, k // 16), dtype=torch.uint8
        )

    def _fake_mm_fp4(a, b, a_s, b_s, alpha, out_dtype, *, backend):
        captured["mm_args"] = (
            a.shape,
            b.shape,
            a_s.shape,
            b_s.shape,
            out_dtype,
            backend,
        )
        return torch.full((a.shape[0], b.shape[1]), 3.0, dtype=out_dtype)

    x = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    mod = "sglang.srt.layers.quantization.row_fp8_weights"
    with (
        patch(f"{mod}.fp4_quantize", _fake_fp4_quantize),
        patch(f"{mod}._flashinfer_mm_fp4", _fake_mm_fp4),
    ):
        out, bias = layer(x)
    assert bias is None and out.shape == (2, 5, 16) and out.dtype == torch.bfloat16
    assert captured["quant_args"] == ((10, 32), 16, True)
    assert captured["mm_args"] == (
        (10, 16),
        (16, 16),
        (10, 2),
        (2, 16),
        torch.bfloat16,
        "cutlass",
    )

    # Real numerical parity check on Blackwell (catches layout/transpose/scale regressions).
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10:
        from sglang.srt.layers.quantization.fp4_utils import fp4_quantize

        torch.manual_seed(0)
        dev = torch.device("cuda:0")
        w_ref = torch.randn((128, 128), dtype=torch.bfloat16, device=dev) * 0.25
        x_real = torch.randn((16, 128), dtype=torch.bfloat16, device=dev) * 0.5
        gs = torch.tensor([1.0], dtype=torch.float32, device=dev)
        pw, bs = fp4_quantize(w_ref, gs, sf_vec_size=16, is_sf_swizzled_layout=True)
        real_layer = PrepackedNvFp4Linear(pw, bs, gs, gs).to(dev)
        y_fp4, _ = real_layer(x_real)
        y_ref = torch.nn.functional.linear(x_real.float(), w_ref.float())
        cos = torch.nn.functional.cosine_similarity(
            y_fp4.float().flatten(), y_ref.flatten(), dim=0
        ).item()
        assert cos > 0.99, f"PrepackedNvFp4Linear numerical mismatch: cos={cos:.4f}"


def test_odd_vocab_candidate_projection_parity():
    torch.manual_seed(0)
    num_org, pad_v = 173, 192
    h, w = (
        torch.randn(4, 32, dtype=torch.bfloat16),
        torch.randn(pad_v, 32, dtype=torch.bfloat16),
    )
    ref = torch.matmul(h, w[:num_org].T)
    p = _project_candidate_logits(
        h, SimpleNamespace(weight=w), num_org=num_org, use_quant_head=False
    )
    assert p.shape == (4, pad_v) and torch.allclose(
        p[:, :num_org], ref, atol=1e-2, rtol=1e-2
    )
    assert torch.isneginf(p[:, num_org:]).all()
    u = _project_candidate_logits(
        h, SimpleNamespace(weight=w[:num_org]), num_org=num_org, use_quant_head=False
    )
    assert u.shape == (4, num_org) and torch.allclose(u, ref, atol=1e-2, rtol=1e-2)


def test_dflash2_selector_quant_and_mask_embedding_and_skip_hook():
    fp8_cfg = Fp8Config(is_checkpoint_fp8_serialized=False)
    sel = CandidateSelector(
        hidden_size=16,
        vocab_size=32,
        state_rank=8,
        top_k=4,
        quant_config=fp8_cfg,
        prefix="candidate_selector",
    )
    assert isinstance(sel.hidden_projection, ReplicatedLinear)
    assert DFlash2DraftModel.own_quant_config(SimpleNamespace(), fp8_cfg) is fp8_cfg

    seen = []
    with patch.object(
        sel.hidden_projection,
        "forward",
        side_effect=lambda x: (
            seen.append(x.is_contiguous())
            or torch.zeros((*x.shape[:-1], 8), dtype=x.dtype),
            None,
        ),
    ):
        nc = torch.randn(2, 4, 16)[:, 1:, :]
        assert not nc.is_contiguous()
        sel.build_lattice(
            candidate_ids=torch.zeros((2, 3, 4), dtype=torch.int64),
            unary_logits=torch.zeros((2, 3, 4)),
            hidden_states=nc,
            anchor_token_ids=torch.zeros((2,), dtype=torch.int64),
        )
    assert seen == [True]

    w = SimpleNamespace(
        draft_model=SimpleNamespace(mask_embedding=torch.zeros(16)),
        server_args=None,
        corrector=None,
        selector=sel,
        _selector_sampling_enabled=True,
        _lilicorr_sampling_enabled=False,
        _acceptance_estimator=None,
        _verify_planner=None,
    )
    DFlashWorkerV2._maybe_merge_trained_mask_embedding(w)
    g_info = SimpleNamespace(facts=SimpleNamespace(all_greedy=True))
    s_info = SimpleNamespace(facts=SimpleNamespace(all_greedy=False))
    r_done = SimpleNamespace(
        sampling_params=SimpleNamespace(max_new_tokens=5), output_ids=[1, 2, 3, 4]
    )
    r_more = SimpleNamespace(
        sampling_params=SimpleNamespace(max_new_tokens=5), output_ids=[1, 2]
    )
    skip = DFlashWorkerV2._should_skip_draft_forward
    assert skip(w, SimpleNamespace(reqs=[r_done], sampling_info=g_info)) is True
    assert (
        skip(w, SimpleNamespace(reqs=[r_done, r_more], sampling_info=g_info)) is False
    )
    assert skip(w, SimpleNamespace(reqs=[], sampling_info=g_info)) is False
    target = (
        "sglang.srt.speculative.dflash_worker_v2.is_dflash_sampling_verify_available"
    )
    for avail in (True, False):
        with patch(target, return_value=avail):
            assert (
                skip(w, SimpleNamespace(reqs=[r_done], sampling_info=s_info)) is avail
            )


def _make_dflash2_cfg(**extra):
    dflash_cfg = {
        "block_size": 4,
        "mask_token_id": 60,
        "selector_rank": 8,
        "selector_top_k": 4,
        "target_layer_ids": [0, 1],
    }
    dflash_cfg.update(extra.pop("dflash_config", {}))
    cfg = SimpleNamespace(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        max_position_embeddings=128,
        rope_theta=10000.0,
        layer_types=["full_attention"],
        dflash_config=dflash_cfg,
        **extra,
    )
    cfg.get_text_config = lambda: cfg
    return cfg


def test_dflash2_load_weights_ora_nvfp4_and_mask_embedding():
    draft_cfg = _make_dflash2_cfg(
        ora_precision="nvfp4",
        ora={"mask_embedding": True, "positions": "kept_row_index"},
        dflash_config={"conv_kernel_size": 2, "conv_group_size": 16},
    )

    def _nvfp4_entries(prefix, out_f, in_f):
        return [
            (
                f"{prefix}.packed_weight",
                torch.zeros((out_f, in_f // 2), dtype=torch.uint8),
            ),
            (
                f"{prefix}.block_scale",
                torch.zeros((out_f, in_f // 16), dtype=torch.uint8),
            ),
            (f"{prefix}.input_quant", torch.tensor([2.0])),
            (f"{prefix}.weight_quant", torch.tensor([4.0])),
        ]

    with published_topology():
        model = DFlash2DraftModel(draft_cfg, quant_config=None)
        assert model.mask_embedding is not None and tuple(
            model.mask_embedding.shape
        ) == (32,)
        with pytest.raises(ValueError, match="mask_embedding"):
            model.load_weights([])

        fc_dense = torch.randn(32, 64, dtype=torch.float32)
        fc_scale = fc_dense.abs().amax(dim=1).clamp_min(1e-6) / 448.0
        fc_fp8 = (fc_dense / fc_scale[:, None]).to(torch.float8_e4m3fn)
        mask_vec = torch.arange(32, dtype=torch.bfloat16)

        model.load_weights(
            [
                ("mask_embedding", mask_vec),
                ("fc.weight", fc_fp8),
                ("fc.row_scale", fc_scale),
                *_nvfp4_entries("layers.0.mlp.gate_up_proj", 128, 32),
                *_nvfp4_entries("layers.0.mlp.down_proj", 32, 64),
            ]
        )

    assert torch.equal(model.mask_embedding, mask_vec)
    assert torch.allclose(
        model.fc.weight.float(),
        (fc_fp8.float() * fc_scale[:, None].float()).to(torch.bfloat16).float(),
    )
    assert isinstance(model.layers[0].mlp.gate_up_proj, PrepackedNvFp4Linear)
    assert isinstance(model.layers[0].mlp.down_proj, PrepackedNvFp4Linear)


def test_row_fp8_streaming_releases_each_projection_before_next_shard(tmp_path):
    from safetensors.torch import save_file

    from sglang.srt.layers.quantization.row_fp8_weights import (
        row_fp8_safetensors_weights_iterator,
    )

    scale = torch.tensor([0.5, 0.25], dtype=torch.float32)
    packed = torch.ones((2, 4), dtype=torch.float8_e4m3fn)
    corr_idx = torch.tensor([0], dtype=torch.int64)
    corr_val = torch.tensor([0x38], dtype=torch.uint8)

    # 1. Cross-shard safetensors: shard 0 holds only packed weights; shard 1 holds
    #    row_scale and w8a8 corrections. Projection-local streaming must expand p0
    #    immediately without retaining p1, and must never lose p0's corrections.
    shard0 = str(tmp_path / "model-00001-of-00002.safetensors")
    shard1 = str(tmp_path / "model-00002-of-00002.safetensors")
    save_file({"p0.weight": packed.clone(), "p1.weight": packed.clone()}, shard0)
    save_file(
        {
            "p0.row_scale": scale.clone(),
            "p0.w8a8_indices": corr_idx,
            "p0.w8a8_values": corr_val,
            "p1.row_scale": scale.clone(),
        },
        shard1,
    )
    out = dict(
        row_fp8_safetensors_weights_iterator(
            [shard0, shard1], apply_w8a8_corrections=True, disable_mmap=True
        )
    )
    assert set(out.keys()) == {"p0.weight", "p1.weight"}
    expected_p0 = expand_row_scale_weight(
        packed,
        scale,
        w8a8_indices=corr_idx,
        w8a8_values=corr_val,
        apply_w8a8_corrections=True,
    )
    expected_p1 = expand_row_scale_weight(packed, scale)
    assert torch.equal(out["p0.weight"], expected_p0)
    assert torch.equal(out["p1.weight"], expected_p1)

    # 2. expand_row_scale_weights across shard boundaries: p0 corrections arriving
    #    after p1 must NOT prematurely flush p0 or raise.
    cross_shard_stream = [
        ("p0.row_scale", scale),
        ("p0.weight", packed),
        ("p1.row_scale", scale),
        ("p1.weight", packed),
        ("p0.w8a8_indices", corr_idx),
        ("p0.w8a8_values", corr_val),
    ]
    names = [n for n, _ in cross_shard_stream]
    expanded = dict(
        expand_row_scale_weights(
            cross_shard_stream, apply_w8a8_corrections=True, known_tensor_names=names
        )
    )
    assert torch.equal(expanded["p0.weight"], expected_p0)
    assert torch.equal(expanded["p1.weight"], expected_p1)


def test_dflash2_bf16_draft_keeps_tp_fc_split_when_fc_is_unquantized():
    from sglang.srt.environ import envs

    draft_cfg = _make_dflash2_cfg()
    inherited_fp4 = ModelOptFp4Config.from_config(
        {
            "quant_algo": "NVFP4",
            "group_size": 16,
            "exclude_modules": ["*fc*", "*self_attn*", "*mlp*", "*candidate_selector*"],
            "hf_config": SimpleNamespace(),
        }
    )
    inherited_fp4.packed_modules_mapping = {}
    with (
        published_topology(tp_size=2, ranks={"world_rank": 1}),
        envs.SGLANG_OPT_DFLASH_TP_AUX_FC.override(True),
        patch("sglang.srt.models.dflash._is_cuda", False),
    ):
        model = DFlash2DraftModel(draft_cfg, quant_config=inherited_fp4)
        assert model._fc_is_quantized is False and model.fc_tp_columns == (16, 32)
        assert isinstance(model.fc, torch.nn.Linear) and model.fc.out_features == 16
        assert model.target_hidden_width == 64
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model = model.to(device=dev, dtype=torch.bfloat16)
        with patch.object(
            model,
            "_gather_fc_columns",
            side_effect=lambda local: torch.cat([local, local], dim=-1),
        ):
            projected = model.project_target_hidden(
                torch.randn(2, 64, device=dev, dtype=torch.bfloat16)
            )
        assert tuple(projected.shape) == (2, 32)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
