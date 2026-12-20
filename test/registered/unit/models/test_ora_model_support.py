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
    row_scale = raw.abs().amax(dim=1) / 448.0
    packed = (raw / row_scale[:, None]).to(torch.float8_e4m3fn)
    expected = (packed.float() * row_scale[:, None].float()).to(torch.bfloat16)
    assert torch.equal(
        expand_row_scale_weight(packed, row_scale, name="proj.weight"), expected
    )

    target_byte = int(packed.view(torch.uint8).view(-1)[1].item()) ^ 0x01
    indices, values = torch.tensor([1]), torch.tensor([target_byte], dtype=torch.uint8)
    assert torch.equal(
        expand_row_scale_weight(
            packed,
            row_scale,
            w8a8_indices=indices,
            w8a8_values=values,
            apply_w8a8_corrections=False,
        ),
        expected,
    )
    dense_patched = expand_row_scale_weight(
        packed,
        row_scale,
        w8a8_indices=indices,
        w8a8_values=values,
        apply_w8a8_corrections=True,
    )
    expected_packed = packed.clone()
    expected_packed.view(torch.uint8).view(-1)[1] = target_byte
    assert torch.equal(
        dense_patched,
        (expected_packed.float() * row_scale[:, None].float()).to(torch.bfloat16),
    )

    bf16_norm = torch.ones(4, dtype=torch.bfloat16)
    streamed = list(
        expand_row_scale_weights(
            [
                ("norm.weight", bf16_norm),
                ("proj.row_scale", row_scale),
                ("proj.weight", packed),
                ("proj.w8a8_indices", indices),
                ("proj.w8a8_values", values),
            ],
            apply_w8a8_corrections=True,
        )
    )
    assert streamed[0] == ("norm.weight", bf16_norm)
    assert streamed[1][0] == "proj.weight" and torch.equal(
        streamed[1][1], dense_patched
    )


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
    for suffix in (
        ".row_scale",
        ".w8a8_indices",
        ".w8a8_values",
        ".packed_weight",
        ".block_scale",
        ".input_quant",
        ".weight_quant",
    ):
        with pytest.raises(ValueError, match="refusing to silently skip"):
            reject_unexpanded_row_fp8_weight(f"layers.0.self_attn.q_proj{suffix}")
    reject_unexpanded_row_fp8_weight("model.layers.0.self_attn.rotary_emb.inv_freq")


def test_model_config_auto_detects_ora_precision():
    def _cfg(ora_precision):
        return SimpleNamespace(
            architectures=["Qwen3_5ForConditionalGeneration"],
            ora_precision=ora_precision,
        )

    assert resolve_row_fp8_quantization(_cfg("fp8"), None) == "fp8"
    assert resolve_row_fp8_quantization(_cfg("bf16"), None) is None
    # draft checkpoint precision overrides inherited target quantization unless explicit
    for prec, inherited, explicit, expected in [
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
                inherited,
                is_draft_model=True,
                is_draft_quantization_explicit=explicit,
            )
            == expected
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


def test_odd_vocab_candidate_projection_parity():
    torch.manual_seed(0)
    num_org, padded_vocab = 173, 192  # odd vocab mirroring 252175 % 16 == 15
    hidden = torch.randn(4, 32, dtype=torch.bfloat16)
    weight_padded = torch.randn(padded_vocab, 32, dtype=torch.bfloat16)
    ref = torch.matmul(hidden, weight_padded[:num_org].T)

    out_padded = _project_candidate_logits(
        hidden,
        SimpleNamespace(weight=weight_padded),
        num_org=num_org,
        use_quant_head=False,
    )
    assert out_padded.shape == (4, padded_vocab)
    assert torch.allclose(out_padded[:, :num_org], ref, atol=1e-2, rtol=1e-2)
    assert torch.isneginf(out_padded[:, num_org:]).all()

    out_unpadded = _project_candidate_logits(
        hidden,
        SimpleNamespace(weight=weight_padded[:num_org]),
        num_org=num_org,
        use_quant_head=False,
    )
    assert out_unpadded.shape == (4, num_org) and torch.allclose(
        out_unpadded, ref, atol=1e-2, rtol=1e-2
    )


def test_dflash2_selector_quant_and_mask_embedding_and_skip_hook():
    # CandidateSelector uses ReplicatedLinear when quant_config is provided
    fp8_cfg = Fp8Config(is_checkpoint_fp8_serialized=False)
    sel_fp8 = CandidateSelector(
        hidden_size=16,
        vocab_size=32,
        state_rank=8,
        top_k=4,
        quant_config=fp8_cfg,
        prefix="candidate_selector",
    )
    assert isinstance(sel_fp8.hidden_projection, ReplicatedLinear)
    assert DFlash2DraftModel.own_quant_config(SimpleNamespace(), fp8_cfg) is fp8_cfg

    # quantized CandidateSelector.build_lattice passes a contiguous slice to FP8 linear
    seen_contiguous = []

    def _check_contig(x):
        seen_contiguous.append(x.is_contiguous())
        return torch.zeros((*x.shape[:-1], 8), dtype=x.dtype), None

    with patch.object(sel_fp8.hidden_projection, "forward", side_effect=_check_contig):
        non_contig = torch.randn(2, 4, 16)[:, 1:, :]
        assert not non_contig.is_contiguous()
        sel_fp8.build_lattice(
            candidate_ids=torch.zeros((2, 3, 4), dtype=torch.int64),
            unary_logits=torch.zeros((2, 3, 4)),
            hidden_states=non_contig,
            anchor_token_ids=torch.zeros((2,), dtype=torch.int64),
        )
    assert seen_contiguous == [True]

    # worker skips merging mask_embedding.pt when draft owns standalone mask_embedding
    worker = SimpleNamespace(
        draft_model=SimpleNamespace(mask_embedding=torch.zeros(16)),
        server_args=None,
        corrector=None,
        selector=sel_fp8,
        _selector_sampling_enabled=True,
        _lilicorr_sampling_enabled=False,
        _acceptance_estimator=None,
    )
    DFlashWorkerV2._maybe_merge_trained_mask_embedding(worker)

    # _should_skip_draft_forward skips greedy 1-token tails but keeps sampled selector batches
    greedy_info = SimpleNamespace(facts=SimpleNamespace(all_greedy=True))
    sampled_info = SimpleNamespace(facts=SimpleNamespace(all_greedy=False))
    r_done = SimpleNamespace(
        sampling_params=SimpleNamespace(max_new_tokens=5), output_ids=[1, 2, 3, 4]
    )
    r_more = SimpleNamespace(
        sampling_params=SimpleNamespace(max_new_tokens=5), output_ids=[1, 2]
    )
    assert (
        DFlashWorkerV2._should_skip_draft_forward(
            worker, SimpleNamespace(reqs=[r_done], sampling_info=greedy_info)
        )
        is True
    )
    assert (
        DFlashWorkerV2._should_skip_draft_forward(
            worker, SimpleNamespace(reqs=[r_done], sampling_info=sampled_info)
        )
        is False
    )
    assert (
        DFlashWorkerV2._should_skip_draft_forward(
            worker, SimpleNamespace(reqs=[r_done, r_more], sampling_info=greedy_info)
        )
        is False
    )
    assert (
        DFlashWorkerV2._should_skip_draft_forward(
            worker, SimpleNamespace(reqs=[], sampling_info=greedy_info)
        )
        is False
    )


def test_dflash2_load_weights_ora_nvfp4_and_mask_embedding():
    draft_cfg = SimpleNamespace(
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
        ora_precision="nvfp4",
        ora={"mask_embedding": True, "positions": "kept_row_index"},
        dflash_config={
            "block_size": 4,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "mask_token_id": 60,
            "selector_rank": 8,
            "selector_top_k": 4,
            "target_layer_ids": [0, 1],
        },
        get_text_config=lambda: draft_cfg,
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

        weights = [
            ("mask_embedding", mask_vec),
            ("fc.weight", fc_fp8),
            ("fc.row_scale", fc_scale),
            *_nvfp4_entries("layers.0.mlp.gate_up_proj", 128, 32),
            *_nvfp4_entries("layers.0.mlp.down_proj", 32, 64),
        ]
        model.load_weights(weights)

    assert torch.equal(model.mask_embedding, mask_vec)
    assert torch.allclose(
        model.fc.weight.float(),
        (fc_fp8.float() * fc_scale[:, None].float()).to(torch.bfloat16).float(),
    )
    assert isinstance(model.layers[0].mlp.gate_up_proj, PrepackedNvFp4Linear)
    assert isinstance(model.layers[0].mlp.down_proj, PrepackedNvFp4Linear)


def test_row_fp8_streaming_releases_each_projection_before_next_shard():
    scale = torch.tensor([0.5, 0.25], dtype=torch.float32)
    packed = torch.ones((2, 4), dtype=torch.float8_e4m3fn)
    read_log: list[str] = []

    def _source():
        for name, tensor in [
            ("p0.row_scale", scale),
            ("p0.weight", packed),
            ("p1.row_scale", scale),
            ("p1.w8a8_indices", torch.tensor([0])),
            ("p1.w8a8_values", torch.tensor([0x38], dtype=torch.uint8)),
            ("p1.weight", packed),
            ("p2.row_scale", scale),
            ("p2.weight", packed),
        ]:
            read_log.append(name)
            yield name, tensor

    it = expand_row_scale_weights(_source(), apply_w8a8_corrections=True)
    name0, _ = next(it)
    assert name0 == "p0.weight"
    # p0 must be expanded and released on prefix transition before p2 is ever read
    assert "p2.row_scale" not in read_log
    name1, _ = next(it)
    assert name1 == "p1.weight"
    assert "p2.row_scale" not in read_log
    name2, _ = next(it)
    assert name2 == "p2.weight"


def test_dflash2_bf16_draft_keeps_tp_fc_split_when_fc_is_unquantized():
    from sglang.srt.environ import envs

    draft_cfg = SimpleNamespace(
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
        dflash_config={
            "block_size": 4,
            "mask_token_id": 60,
            "selector_rank": 8,
            "selector_top_k": 4,
            "target_layer_ids": [0, 1],
        },
        get_text_config=lambda: draft_cfg,
    )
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
        assert model._fc_is_quantized is False
        assert model.fc_tp_columns == (16, 32)
        assert isinstance(model.fc, torch.nn.Linear)
        assert model.fc.out_features == 16


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
