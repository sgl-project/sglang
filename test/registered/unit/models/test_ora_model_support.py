from types import SimpleNamespace as NS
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
    should_apply_row_fp8_w8a8_corrections,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.models.dflash import CandidateSelector, DFlash2DraftModel
from sglang.srt.speculative.dflash_candidate_topk import _project_candidate_logits
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
T, Z = torch.tensor, torch.zeros


def _fp4_cfg(exclude, hf_cfg=None, algo="NVFP4_AWQ"):
    cfg = ModelOptFp4Config.from_config(
        {
            "quant_algo": algo,
            "group_size": 16,
            "exclude_modules": exclude,
            "hf_config": hf_cfg or NS(),
        }
    )
    cfg.packed_modules_mapping = {}
    return cfg


def test_row_fp8_expansion_parity_and_w8a8_corrections():
    raw = T([[1.0, -2.0, 0.5, 4.0], [0.25, -0.5, 0.0, 1.5]])
    s = raw.abs().amax(dim=1) / 448.0
    p = (raw / s[:, None]).to(torch.float8_e4m3fn)
    exp = (p.float() * s[:, None].float()).to(torch.bfloat16)
    assert torch.equal(expand_row_scale_weight(p, s, name="proj.weight"), exp)

    tb = int(p.view(torch.uint8).view(-1)[1].item()) ^ 0x01
    idx, val = T([1]), T([tb], dtype=torch.uint8)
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
    items = [
        ("norm.weight", bf16),
        ("proj.row_scale", s),
        ("proj.weight", p),
        ("proj.w8a8_indices", idx),
        ("proj.w8a8_values", val),
    ]
    out = list(expand_row_scale_weights(items, apply_w8a8_corrections=True))
    assert out[0] == ("norm.weight", bf16) and out[1][0] == "proj.weight"
    assert torch.equal(out[1][1], patched)


def test_row_fp8_refuses_silent_skip():
    with pytest.raises(ValueError, match="without float8_e4m3fn"):
        list(expand_row_scale_weights([("proj.row_scale", torch.ones(4))]))
    with pytest.raises(ValueError, match="without .row_scale"):
        list(
            expand_row_scale_weights(
                [
                    ("proj.w8a8_indices", T([0])),
                    ("proj.w8a8_values", T([1], dtype=torch.uint8)),
                ]
            )
        )
    sufs = (
        ".row_scale",
        ".w8a8_indices",
        ".w8a8_values",
        ".packed_weight",
        ".block_scale",
        ".input_quant",
        ".weight_quant",
    )
    for suf in sufs:
        with pytest.raises(ValueError, match="refusing to silently skip"):
            reject_unexpanded_row_fp8_weight(f"layers.0.self_attn.q_proj{suf}")
    reject_unexpanded_row_fp8_weight("model.layers.0.self_attn.rotary_emb.inv_freq")


def test_model_config_auto_detects_ora_precision():
    _cfg = lambda p: NS(
        architectures=["Qwen3_5ForConditionalGeneration"], ora_precision=p
    )
    assert resolve_row_fp8_quantization(_cfg("fp8"), None) == "fp8"
    assert resolve_row_fp8_quantization(_cfg("bf16"), None) is None
    assert should_apply_row_fp8_w8a8_corrections("fp8", "fp8") is True
    assert should_apply_row_fp8_w8a8_corrections("fp8", "w8a8_fp8") is True
    assert should_apply_row_fp8_w8a8_corrections("fp8", "mxfp8") is False
    assert should_apply_row_fp8_w8a8_corrections("fp8", None) is False
    assert should_apply_row_fp8_w8a8_corrections("nvfp4", "fp8") is False
    cases = [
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
    ]
    for prec, base_q, expl, exp in cases:
        got = resolve_row_fp8_quantization(
            _cfg(prec), base_q, is_draft_model=True, is_draft_quantization_explicit=expl
        )
        assert got == exp


def test_modelopt_fp4_mixed_row_fp8_dispatch():
    mixed = _fp4_cfg(
        ["*self_attn*", "*linear_attn*", "lm_head", "model.visual*"],
        NS(ora_precision="nvfp4"),
    )
    assert isinstance(mixed.excluded_linear_fp8_config, Fp8Config)
    with published_topology():
        lin, head = ColumnParallelLinear(16, 16, bias=False), ParallelLMHead(32, 16)
    for name, cls in [
        ("model.layers.0.mlp.gate_up_proj", ModelOptFp4LinearMethod),
        ("model.layers.0.self_attn.qkv_proj", Fp8LinearMethod),
        ("model.layers.0.linear_attn.out_proj", Fp8LinearMethod),
    ]:
        assert isinstance(mixed.get_quant_method(lin, name), cls)
    assert isinstance(mixed.get_quant_method(head, "lm_head"), UnquantizedLinearMethod)

    plain = _fp4_cfg(["*self_attn*", "lm_head"])
    assert plain.excluded_linear_fp8_config is None
    assert isinstance(
        plain.get_quant_method(lin, "model.layers.0.self_attn.qkv_proj"),
        UnquantizedLinearMethod,
    )


def test_prepacked_nvfp4_linear_forward_and_helpers():
    assert get_row_fp8_precision(NS(ora_precision="NVFP4")) == "nvfp4"
    assert has_learned_mask_embedding(NS(ora={"mask_embedding": True}))
    assert not has_learned_mask_embedding(NS(ora={"mask_embedding": False}))

    pw = torch.randint(0, 255, (16, 16), dtype=torch.uint8)
    bs = torch.randint(0, 255, (16, 2), dtype=torch.uint8)
    layer = PrepackedNvFp4Linear(pw, bs, T([2.0]), T([4.0]))
    assert torch.allclose(layer.alpha, T([0.125]))

    cap = {}

    def _fq(rows, gs, *, sf_vec_size, is_sf_swizzled_layout):
        cap["q"] = (rows.shape, sf_vec_size, is_sf_swizzled_layout)
        m, k = rows.shape
        return Z((m, k // 2), dtype=torch.uint8), Z((m, k // 16), dtype=torch.uint8)

    def _mm(a, b, a_s, b_s, alpha, dt, *, backend):
        cap["m"] = (a.shape, b.shape, a_s.shape, b_s.shape, dt, backend)
        return torch.full((a.shape[0], b.shape[1]), 3.0, dtype=dt)

    mod = "sglang.srt.layers.quantization.row_fp8_weights"
    with patch(f"{mod}.fp4_quantize", _fq), patch(f"{mod}._flashinfer_mm_fp4", _mm):
        out, bias = layer(torch.randn(2, 5, 32, dtype=torch.bfloat16))
    assert bias is None and out.shape == (2, 5, 16) and out.dtype == torch.bfloat16
    assert cap["q"] == ((10, 32), 16, True)
    assert cap["m"] == ((10, 16), (16, 16), (10, 2), (2, 16), torch.bfloat16, "cutlass")

    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10:
        from sglang.srt.layers.quantization.fp4_utils import fp4_quantize

        torch.manual_seed(0)
        dev = torch.device("cuda:0")
        w_ref = torch.randn((128, 128), dtype=torch.bfloat16, device=dev) * 0.25
        x_r = torch.randn((16, 128), dtype=torch.bfloat16, device=dev) * 0.5
        gs = T([1.0], device=dev)
        rpw, rbs = fp4_quantize(w_ref, gs, sf_vec_size=16, is_sf_swizzled_layout=True)
        y_fp4, _ = PrepackedNvFp4Linear(rpw, rbs, gs, gs).to(dev)(x_r)
        y_ref = torch.nn.functional.linear(x_r.float(), w_ref.float())
        cos = torch.nn.functional.cosine_similarity(
            y_fp4.float().flatten(), y_ref.flatten(), dim=0
        ).item()
        assert cos > 0.99, f"PrepackedNvFp4Linear numerical mismatch: cos={cos:.4f}"


def test_odd_vocab_candidate_projection_parity():
    torch.manual_seed(0)
    num_org, pad_v = 173, 192
    h = torch.randn(4, 32, dtype=torch.bfloat16)
    w = torch.randn(pad_v, 32, dtype=torch.bfloat16)
    ref = torch.matmul(h, w[:num_org].T)
    p = _project_candidate_logits(
        h, NS(weight=w), num_org=num_org, use_quant_head=False
    )
    assert p.shape == (4, pad_v) and torch.allclose(
        p[:, :num_org], ref, atol=1e-2, rtol=1e-2
    )
    assert torch.isneginf(p[:, num_org:]).all()
    u = _project_candidate_logits(
        h, NS(weight=w[:num_org]), num_org=num_org, use_quant_head=False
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
    assert DFlash2DraftModel.own_quant_config(NS(), fp8_cfg) is None

    seen = []
    fn = lambda x: (
        seen.append(x.is_contiguous()) or Z((*x.shape[:-1], 8), dtype=x.dtype),
        None,
    )
    with patch.object(sel.hidden_projection, "forward", side_effect=fn):
        nc = torch.randn(2, 4, 16)[:, 1:, :]
        assert not nc.is_contiguous()
        sel.build_lattice(
            candidate_ids=Z((2, 3, 4), dtype=torch.int64),
            unary_logits=Z((2, 3, 4)),
            hidden_states=nc,
            anchor_token_ids=Z((2,), dtype=torch.int64),
        )
    assert seen == [True]

    w = NS(
        draft_model=NS(mask_embedding=Z(16)),
        server_args=None,
        corrector=None,
        selector=sel,
        _selector_sampling_enabled=True,
        _lilicorr_sampling_enabled=False,
        _acceptance_estimator=None,
        _verify_planner=None,
    )
    DFlashWorkerV2._maybe_merge_trained_mask_embedding(w)
    g, s = NS(facts=NS(all_greedy=True)), NS(facts=NS(all_greedy=False))
    r1 = NS(sampling_params=NS(max_new_tokens=5), output_ids=[1, 2, 3, 4])
    r2 = NS(sampling_params=NS(max_new_tokens=5), output_ids=[1, 2])
    skip = DFlashWorkerV2._should_skip_draft_forward
    assert skip(w, NS(reqs=[r1], sampling_info=g)) is True
    assert skip(w, NS(reqs=[r1, r2], sampling_info=g)) is False
    assert skip(w, NS(reqs=[], sampling_info=g)) is False
    m = "sglang.srt.speculative.dflash_worker_v2"
    d_sp = NS(
        speculative_accept_threshold_single=1.0, speculative_accept_threshold_acc=1.0
    )
    r_sp = NS(
        speculative_accept_threshold_single=0.1, speculative_accept_threshold_acc=1.0
    )
    for avail in (True, False):
        with (
            patch(f"{m}.is_dflash_sampling_verify_available", return_value=avail),
            patch(f"{m}.get_spec", return_value=d_sp),
        ):
            assert skip(w, NS(reqs=[r1], sampling_info=s)) is avail
    with (
        patch(f"{m}.is_dflash_sampling_verify_available", return_value=True),
        patch(f"{m}.get_spec", return_value=r_sp),
    ):
        assert skip(w, NS(reqs=[r1], sampling_info=s)) is False
    # Remaining-token check short-circuits before reading speculative thresholds.
    with patch(f"{m}.get_spec", side_effect=AssertionError("must not read spec")):
        assert skip(w, NS(reqs=[r2], sampling_info=s)) is False
    # Greedy-only backend (plain DFlash, no selector) keeps 1-token skip under relaxed thresholds.
    w_plain = NS(**{**vars(w), "selector": None})
    with (
        patch(f"{m}.is_dflash_sampling_verify_available", return_value=False),
        patch(f"{m}.get_spec", return_value=r_sp),
    ):
        assert skip(w_plain, NS(reqs=[r1], sampling_info=s)) is True


def _make_dflash2_cfg(**extra):
    dc = {
        "block_size": 4,
        "mask_token_id": 60,
        "selector_rank": 8,
        "selector_top_k": 4,
        "target_layer_ids": [0, 1],
    }
    dc.update(extra.pop("dflash_config", {}))
    cfg = NS(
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
        dflash_config=dc,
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

    def _nv(p, o, i):
        return [
            (f"{p}.packed_weight", Z((o, i // 2), dtype=torch.uint8)),
            (f"{p}.block_scale", Z((o, i // 16), dtype=torch.uint8)),
            (f"{p}.input_quant", T([2.0])),
            (f"{p}.weight_quant", T([4.0])),
        ]

    with published_topology():
        model = DFlash2DraftModel(draft_cfg, quant_config=None)
        assert model.mask_embedding is not None and tuple(
            model.mask_embedding.shape
        ) == (32,)
        with pytest.raises(ValueError, match="mask_embedding"):
            model.load_weights([])
        fc_d = torch.randn(32, 64, dtype=torch.float32)
        fc_s = fc_d.abs().amax(dim=1).clamp_min(1e-6) / 448.0
        fc_fp8 = (fc_d / fc_s[:, None]).to(torch.float8_e4m3fn)
        mask_vec = torch.arange(32, dtype=torch.bfloat16)
        model.load_weights(
            [
                ("mask_embedding", mask_vec),
                ("fc.weight", fc_fp8),
                ("fc.row_scale", fc_s),
                *_nv("layers.0.mlp.gate_up_proj", 128, 32),
                *_nv("layers.0.mlp.down_proj", 32, 64),
            ]
        )
    assert torch.equal(model.mask_embedding, mask_vec)
    ref_fc = (fc_fp8.float() * fc_s[:, None].float()).to(torch.bfloat16).float()
    assert torch.allclose(model.fc.weight.float(), ref_fc)
    assert isinstance(model.layers[0].mlp.gate_up_proj, PrepackedNvFp4Linear)
    assert isinstance(model.layers[0].mlp.down_proj, PrepackedNvFp4Linear)


def test_row_fp8_streaming_releases_each_projection_before_next_shard(tmp_path):
    from safetensors.torch import save_file

    from sglang.srt.layers.quantization.row_fp8_weights import (
        read_safetensors_tensor_names,
        row_fp8_safetensors_weights_iterator,
    )
    from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM
    from sglang.srt.runtime_context import get_parallel

    s, p = T([0.5, 0.25]), torch.ones((2, 4), dtype=torch.float8_e4m3fn)
    ci, cv = T([0]), T([0x40], dtype=torch.uint8)  # 0x40 (2.0) != 0x38 (1.0) in E4M3
    s0, s1 = str(tmp_path / "s0.safetensors"), str(tmp_path / "s1.safetensors")
    d0 = {"p0.weight": p.clone(), "p1.weight": p.clone()}
    d1 = {
        "p0.row_scale": s.clone(),
        "p0.w8a8_indices": ci,
        "p0.w8a8_values": cv,
        "p1.row_scale": s.clone(),
    }
    save_file(d0, s0)
    save_file(d1, s1)
    assert read_safetensors_tensor_names([s0, s1]) == set(d0) | set(d1)
    stopped = []
    pf = NS(stop=lambda: stopped.append(True))
    _it = row_fp8_safetensors_weights_iterator
    out = dict(
        _it(
            [s0, s1],
            apply_w8a8_corrections=True,
            disable_mmap=True,
            prefetch_fn=lambda: pf,
        )
    )
    assert stopped == [True] and set(out) == {"p0.weight", "p1.weight"}
    exp0 = expand_row_scale_weight(
        p, s, w8a8_indices=ci, w8a8_values=cv, apply_w8a8_corrections=True
    )
    exp1 = expand_row_scale_weight(p, s)
    assert not torch.equal(exp0, exp1)
    assert torch.equal(out["p0.weight"], exp0) and torch.equal(out["p1.weight"], exp1)
    w8_ok = should_apply_row_fp8_w8a8_corrections("fp8", "w8a8_fp8")
    assert torch.equal(
        dict(_it([s0, s1], apply_w8a8_corrections=w8_ok, disable_mmap=True))[
            "p0.weight"
        ],
        exp0,
    )
    assert torch.equal(
        dict(_it([s0, s1], apply_w8a8_corrections=False, disable_mmap=True))[
            "p0.weight"
        ],
        exp1,
    )

    st = [
        ("p0.row_scale", s),
        ("p0.weight", p),
        ("p1.row_scale", s),
        ("p1.weight", p),
        ("p0.w8a8_indices", ci),
        ("p0.w8a8_values", cv),
    ]
    exp = dict(
        expand_row_scale_weights(
            st, apply_w8a8_corrections=True, known_tensor_names=[n for n, _ in st]
        )
    )
    assert torch.equal(exp["p0.weight"], exp0) and torch.equal(exp["p1.weight"], exp1)
    sp = [
        ("p0.w8a8_indices", ci),
        ("p0.weight", p),
        ("p0.row_scale", s),
        ("p0.w8a8_values", cv),
    ]
    assert torch.equal(
        dict(expand_row_scale_weights(sp, apply_w8a8_corrections=False))["p0.weight"],
        exp1,
    )

    tcfg = NS(
        model_type="qwen3_5_text",
        hidden_size=16,
        vocab_size=32,
        num_hidden_layers=0,
        layers_block_type=[],
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        num_experts=0,
    )
    pp = NS(is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1)
    mp = patch(
        "sglang.srt.models.qwen3_5.make_pp_layers",
        return_value=(torch.nn.ModuleList(), 0, 0),
    )
    with published_topology(), get_parallel().override(pp_group=pp), mp:
        for cls in (Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM):
            body = cls(tcfg)
            assert body._ora_precision is None and body.load_weights([]) == set()


def test_dflash2_bf16_draft_keeps_tp_fc_split_when_fc_is_unquantized():
    from sglang.srt.environ import envs

    fp4 = _fp4_cfg(
        ["*fc*", "*self_attn*", "*mlp*", "*candidate_selector*"], algo="NVFP4"
    )
    with (
        published_topology(tp_size=2, ranks={"world_rank": 1}),
        envs.SGLANG_OPT_DFLASH_TP_AUX_FC.override(True),
        patch("sglang.srt.models.dflash._is_cuda", False),
    ):
        model = DFlash2DraftModel(_make_dflash2_cfg(), quant_config=fp4)
        assert model._fc_is_quantized is False and model.fc_tp_columns == (16, 32)
        assert isinstance(model.fc, torch.nn.Linear) and model.fc.out_features == 16
        assert model.target_hidden_width == 64
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model = model.to(device=dev, dtype=torch.bfloat16)
        g = lambda x: torch.cat([x, x], dim=-1)
        with patch.object(model, "_gather_fc_columns", side_effect=g):
            proj = model.project_target_hidden(
                torch.randn(2, 64, device=dev, dtype=torch.bfloat16)
            )
        assert tuple(proj.shape) == (2, 32)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
