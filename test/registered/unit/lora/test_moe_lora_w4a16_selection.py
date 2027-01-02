"""Opt-in W4A16 selection and weight formats for lora_cutedsl."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.lora.moe.families import default_vendor, resolve_vendor
from sglang.srt.lora.moe.quant_info import (
    MoeLoraMxfp4A16QuantInfo,
    MoeLoraMxfp4QuantInfo,
    MoeLoraNvFp4A16QuantInfo,
    MoeLoraNvFp4QuantInfo,
    bind_swizzled_blockscales_on_receiver,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_E, _H, _I, _TOPK = 2, 128, 64, 4


def _layer(*, is_w4a16=False, w13_global=None, inter=_I, gated=True):
    slices = 2 if gated else 1
    if w13_global is None:
        w13_global = torch.tensor([[0.5, 0.5], [2.0, 2.0]])[:, :slices]

    def scale(rows, k):
        # Bytes that do not repeat across experts or rows: a mix-up must show.
        gen = torch.Generator().manual_seed(rows * 1000 + k)
        return torch.randint(
            0, 256, (_E, rows, k // 16), generator=gen, dtype=torch.uint8
        )

    return SimpleNamespace(
        quant_method=SimpleNamespace(
            quant_config=SimpleNamespace(
                is_w4a16=is_w4a16, use_per_token_activation=False
            )
        ),
        moe_runner_config=SimpleNamespace(top_k=_TOPK, is_gated=gated),
        num_local_experts=_E,
        intermediate_size_per_partition=inter,
        hidden_size=_H,
        w13_weight=torch.zeros(_E, slices * inter, _H // 2, dtype=torch.int8),
        w13_weight_scale=scale(slices * inter, _H),
        w13_weight_scale_2=w13_global,
        w13_input_scale=torch.tensor([0.25]),
        w2_weight=torch.zeros(_E, _H, inter // 2, dtype=torch.int8),
        w2_weight_scale=scale(_H, inter),
        w2_weight_scale_2=torch.tensor([1.0, 4.0]),
        w2_input_scale=torch.tensor([0.5]),
    )


def test_w4a16_is_opt_in_under_lora_cutedsl_only():
    from sglang.srt.lora.moe.base_gemm_provider import select_provider_cls

    w4a4, w4a16 = _layer(), _layer(is_w4a16=True)
    assert default_vendor("nvfp4") == default_vendor("mxfp4") == "marlin"
    nv = envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16
    moe = envs.SGLANG_LORA_MOE_W4A16
    assert nv.default is moe.default is False
    with nv.override(False), moe.override(False):
        assert resolve_vendor("mxfp4", "cutedsl", w4a4) == "cutedsl"
        assert resolve_vendor("nvfp4", "cutedsl", w4a4) == "cutedsl"
        assert resolve_vendor("nvfp4", "cutedsl", w4a16) == "cutedsl_w4a16"
        assert resolve_vendor("nvfp4", "marlin", w4a16) == "marlin"
        assert resolve_vendor("bf16", "marlin", w4a4) == "cutedsl"
        with pytest.raises(NotImplementedError, match="lora_marlin or lora_cutedsl"):
            resolve_vendor("nvfp4", "triton", w4a16)
    with nv.override(True), moe.override(False):
        assert resolve_vendor("nvfp4", "cutedsl", w4a4) == "cutedsl_w4a16"
        assert resolve_vendor("mxfp4", "cutedsl", w4a4) == "cutedsl"
    with nv.override(False), moe.override(True):
        assert resolve_vendor("mxfp8", "cutedsl", w4a4) == "cutedsl"
        assert resolve_vendor("bf16", "cutedsl", w4a4) == "cutedsl"
        for family, info in (
            ("mxfp4", MoeLoraMxfp4A16QuantInfo),
            ("nvfp4", MoeLoraNvFp4A16QuantInfo),
        ):
            assert resolve_vendor(family, "marlin", w4a4) == "marlin"
            vendor = resolve_vendor(family, "cutedsl", w4a4)
            for rows in ("route_major", "expert_major"):
                provider = select_provider_cls(rows, family, vendor)
                assert provider.contract.quant_info_cls is info


def test_mxfp4_group_alignment_is_specific_to_w4a16():
    layer = _layer(inter=576)
    layer.w13_weight_scale_inv = torch.full((_E, 1152, 4), 127, dtype=torch.uint8)
    layer.w2_weight_scale_inv = torch.full((_E, _H, 18), 127, dtype=torch.uint8)
    assert MoeLoraMxfp4A16QuantInfo.from_layer(layer).intermediate_size == 576
    with pytest.raises(NotImplementedError, match="intermediate_size % 128"):
        MoeLoraMxfp4QuantInfo.from_layer(layer)
    layer.intermediate_size_per_partition = 560
    with pytest.raises(NotImplementedError, match="intermediate_size % 32"):
        MoeLoraMxfp4A16QuantInfo.from_layer(layer)


def test_mxfp4_w4a16_exact_conversion():
    from sglang.kernels.ops.lora.moe.quant_blockscaled import pack_scale_atoms

    layer = _layer(inter=128)
    convert = MoeLoraMxfp4A16QuantInfo.from_layer
    w13 = torch.full((_E, 256, 4), 127, dtype=torch.uint8)
    # Gate and up span all 17 exponent steps. Vary K to check the split order.
    w13[0, 0, 0], w13[0, -1, 0] = 117, 134
    w2 = torch.full((_E, 128, 4), 119, dtype=torch.uint8)
    layer.w13_weight_scale_inv = w13.view(torch.float8_e8m0fnu)
    layer.w2_weight_scale_inv = w2.view(torch.float8_e8m0fnu)
    layer.w13_weight.fill_(0x55)
    info = convert(layer)
    assert info.w13_weight is layer.w13_weight and info.w2_weight is layer.w2_weight
    for packed, raw, alpha in zip(
        info.packed_scales, (w13, w2), (info.w13_global_scale, info.w2_global_scale)
    ):
        expected = pack_scale_atoms(raw.repeat_interleave(2, -1))
        local = packed.view(torch.float8_e4m3fn).float().view(_E, -1)
        assert torch.equal(
            local * alpha[:, None], torch.exp2(expected.float() - 127).view(_E, -1)
        )

    w13[0, -1, -1] = 135  # Out of range unless the entire block is zero.
    block = layer.w13_weight[0, -1, -16:]
    block.fill_(-120)  # signed zeros, 0x88
    convert(layer)
    assert w13[0, -1, -1] == 135
    for byte in (1, 0x10):
        block[-1] = byte
        with pytest.raises(ValueError, match="w13.*lora_marlin"):
            convert(layer)
    for value, error in ((254, "non-finite BF16"), (255, "invalid E8M0")):
        w13.fill_(value)
        with pytest.raises(ValueError, match=error):
            convert(layer)
    layer.w2_blockscale_swizzled = w2
    with pytest.raises(ValueError, match="raw E8M0"):
        convert(layer)


def test_model_overrides_accept_lora_runners_for_mixed_w4a16_checkpoints():
    from sglang.srt.arg_groups.model_overrides.nemotron_h import _nemotron_h_overrides
    from sglang.srt.arg_groups.model_overrides.qwen3_moe import (
        _qwen3_moe_family_overrides,
    )
    from sglang.srt.runtime_context import override_platform

    quant_cfg = {
        "quant_method": "modelopt_mixed",
        "quantized_layers": {
            "model.layers.0.mlp.experts.0": {"quant_algo": "W4A16_NVFP4"}
        },
    }
    qwen_hf = SimpleNamespace(
        architectures=["Qwen3_5MoeForConditionalGeneration"],
        quantization_config=quant_cfg,
    )
    nemo_hf = SimpleNamespace(
        architectures=["NemotronHForCausalLM"],
        mlp_hidden_act="relu2",
        quantization_config=quant_cfg,
    )

    def qwen(backend, a2a="none"):
        args = SimpleNamespace(
            quantization="modelopt_mixed",
            _quantization_explicitly_unset=False,
            moe_runner_backend=backend,
            moe_a2a_backend=a2a,
        )
        return _qwen3_moe_family_overrides(args, qwen_hf)

    def nemo(backend):
        args = SimpleNamespace(
            quantization="modelopt_mixed",
            moe_runner_backend=backend,
            moe_a2a_backend="none",
            attention_backend="flashinfer",
            prefill_attention_backend=None,
            decode_attention_backend=None,
            speculative_algorithm=None,
            enable_eplb=False,
            ep_num_redundant_experts=0,
            init_expert_location="trivial",
            _model_config=SimpleNamespace(
                quantization="modelopt_mixed", hf_config=nemo_hf
            ),
        )
        return _nemotron_h_overrides(args, nemo_hf)

    with override_platform(is_sm100=True, is_blackwell=True):
        for backend in ("lora_marlin", "lora_cutedsl"):
            assert qwen(backend) == {}
            assert "moe_runner_backend" not in nemo(backend)
        for overrides in (qwen, nemo):
            with pytest.raises(ValueError, match="W4A16_NVFP4 MoE layers require"):
                overrides("lora_triton")
        with pytest.raises(ValueError, match="W4A16_NVFP4 MoE layers require"):
            qwen("lora_cutedsl", a2a="deepep")
    # lora_marlin also serves these checkpoints off SM100.
    with override_platform(is_sm100=False, is_blackwell=False):
        assert "moe_runner_backend" not in nemo("lora_marlin")


def test_quant_info_takes_one_global_scale_per_expert_and_refuses_untied():
    info = MoeLoraNvFp4A16QuantInfo.from_layer(_layer())
    assert info.top_k == _TOPK
    assert torch.equal(info.w13_global_scale, torch.tensor([0.5, 2.0]))
    assert torch.equal(info.w2_global_scale, torch.tensor([1.0, 4.0]))
    relu2 = MoeLoraNvFp4A16QuantInfo.from_layer(
        _layer(gated=False, w13_global=torch.tensor([0.25, 0.75]))
    )
    assert torch.equal(relu2.w13_global_scale, torch.tensor([0.25, 0.75]))
    # One alpha per expert cannot carry two scales: the up half would be wrong.
    untied = torch.tensor([[0.5, 0.5], [2.0, 2.5]])
    with pytest.raises(NotImplementedError, match="1 of 2 local experts") as exc:
        MoeLoraNvFp4A16QuantInfo.from_layer(_layer(w13_global=untied))
    assert "lora_marlin" not in str(exc.value)


def _cutedsl_nvfp4_layer(*, scale_stride=1, **layer_kwargs):
    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptNvFp4FusedMoEMethod,
    )

    src = _layer(**layer_kwargs)
    method = ModelOptNvFp4FusedMoEMethod.__new__(ModelOptNvFp4FusedMoEMethod)
    method._implicit_cutlass = False
    method._moe_runner_backend = MoeRunnerBackend.LORA_CUTEDSL
    method.quant_config = src.quant_method.quant_config

    layer = torch.nn.Module()
    for attr, val in vars(src).items():
        if attr.endswith("_weight_scale"):
            val = torch.nn.Parameter(
                val[:, :, ::scale_stride].view(torch.float8_e4m3fn).contiguous(),
                requires_grad=False,
            )
        setattr(layer, attr, val)
    layer.quant_method = method
    layer.w13_blockscale_swizzled = None
    layer.w2_blockscale_swizzled = None
    return layer, method


def test_lora_cutedsl_swizzles_nvfp4_scales_in_place(monkeypatch):
    import ctypes

    from sglang.kernels.ops.lora.moe.quant_blockscaled import pack_scale_atoms
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.model_loader import loader as loader_mod
    from sglang.srt.model_loader.loader import RemoteInstanceModelLoader

    te = SimpleNamespace(
        batch_transfer_sync_read=lambda _s, dsts, srcs, lens: (
            [ctypes.memmove(d, s, n) for d, s, n in zip(dsts, srcs, lens)],
            0,
        )[1]
    )
    te_loader = RemoteInstanceModelLoader(
        LoadConfig(
            load_format="remote_instance",
            remote_instance_weight_loader_backend="transfer_engine",
        )
    )

    # Aligned 128-row scales overwrite w*_weight_scale in place and alias
    # w*_blockscale_swizzled; 64 gate-free rows bind the padded derived buffer.
    for kwargs, in_place, quant_infos in (
        (dict(inter=128), True, (MoeLoraNvFp4A16QuantInfo, MoeLoraNvFp4QuantInfo)),
        (dict(gated=False), False, (MoeLoraNvFp4A16QuantInfo,)),
    ):
        layer, method = _cutedsl_nvfp4_layer(**kwargs)
        names = ("w13", "w2")
        expected = [
            pack_scale_atoms(
                getattr(layer, f"{name}_weight_scale").data.view(torch.uint8).clone()
            )
            for name in names
        ]
        loaded = [getattr(layer, f"{name}_weight_scale").data_ptr() for name in names]

        method.process_weights_after_loading(layer)

        # Remote-instance transfer_engine receiver must keep the same scales and params.
        seed_info = {
            k: (p.data_ptr(), p.numel(), p.element_size())
            for k, p in layer.named_parameters()
        }
        monkeypatch.setattr(
            loader_mod,
            "get_remote_instance_transfer_engine_info_per_rank",
            lambda *_, info=seed_info: ("sess", info),
        )
        recv, _ = _cutedsl_nvfp4_layer(**kwargs)
        for name in names:
            getattr(recv, f"{name}_weight_scale").data.zero_()
        bind_swizzled_blockscales_on_receiver(recv)
        assert te_loader.load_model_from_remote_instance_by_transfer_engine(
            recv, te, "http://seed:30000", tp_rank=0
        )
        assert [k for k, _ in recv.named_parameters()] == list(seed_info)

        if in_place:
            assert [
                getattr(layer, f"{name}_blockscale_swizzled").data_ptr()
                for name in names
            ] == loaded
        for candidate in (layer, recv):
            swizzled = [
                getattr(candidate, f"{name}_blockscale_swizzled") for name in names
            ]
            for quant_info in quant_infos:
                for atoms, param, want in zip(
                    quant_info.from_layer(candidate).packed_scales, swizzled, expected
                ):
                    assert atoms.data_ptr() == param.data_ptr()
                    assert torch.equal(atoms, want)


def test_presharded_cache_key_versions_lora_cutedsl_swizzled_scales(monkeypatch):
    from sglang.srt.layers.moe import utils as moe_utils
    from sglang.srt.model_loader.loader import PreshardedModelLoader
    from sglang.srt.runtime_context import get_context

    loader = object.__new__(PreshardedModelLoader)
    monkeypatch.setattr(loader, "_compute_structural_signature", lambda _: "sig")
    model_cfg = SimpleNamespace(quantization="modelopt_fp4", dtype=torch.bfloat16)
    with get_context().override_server_args():
        monkeypatch.setattr(
            moe_utils, "get_moe_runner_backend", lambda: MoeRunnerBackend.LORA_MARLIN
        )
        other_cfg = loader._collect_shard_config(model_cfg)
        monkeypatch.setattr(
            moe_utils, "get_moe_runner_backend", lambda: MoeRunnerBackend.LORA_CUTEDSL
        )
        cutedsl_cfg = loader._collect_shard_config(model_cfg)
    assert "lora_cutedsl_swizzled_blockscale" not in other_cfg
    assert cutedsl_cfg["lora_cutedsl_swizzled_blockscale"] == "nvfp4"
    assert loader._build_subfolder_name(cutedsl_cfg) != loader._build_subfolder_name(
        other_cfg
    )


def test_group_size_32_scales_rejected_after_postload():
    # Aligned group_size=32 scales pass postload swizzling and must be rejected
    # by both NVFP4 quant infos instead of silently passing half-sized scales.
    layer, method = _cutedsl_nvfp4_layer(inter=128, scale_stride=2)
    method.process_weights_after_loading(layer)
    for quant_info_cls in (MoeLoraNvFp4A16QuantInfo, MoeLoraNvFp4QuantInfo):
        with pytest.raises(ValueError, match="w13_scale must be scale bytes"):
            quant_info_cls.from_layer(layer)

    # Small-K padding collision: with K=64, group_size=32 gives 2 K-scales that
    # swizzle_blockscale pads to 4 (matching K=64, group_size=16). Validating
    # the raw source shape still catches it on W4A16 (which admits K=64).
    small_k, method = _cutedsl_nvfp4_layer(inter=64)
    small_k.w2_weight_scale = torch.nn.Parameter(
        small_k.w2_weight_scale.data[:, :, ::2].contiguous(), requires_grad=False
    )
    method.process_weights_after_loading(small_k)
    assert small_k.w2_blockscale_swizzled.shape == (_E, _H, 4)
    with pytest.raises(ValueError, match="w2_scale must be scale bytes"):
        MoeLoraNvFp4A16QuantInfo.from_layer(small_k)


@pytest.mark.parametrize(
    "experts,first_16", [(48, 9), (96, 16), (192, 32), (384, 64), (128, 22)]
)
def test_w4a16_tactic(experts, first_16):
    from sglang.srt.lora.moe.base_gemm_provider.cutedsl_w4a16 import (
        CuteDslMxfp4W4A16Provider,
        CuteDslNvFp4W4A16Provider,
    )

    for cls in (CuteDslMxfp4W4A16Provider, CuteDslNvFp4W4A16Provider):
        p = cls.__new__(cls)
        p.quant_info = SimpleNamespace(num_local_experts=experts)
        # FlashInfer get_max_num_tiles. Graph sizing requires monotone rows.
        p._get_max_num_tiles = lambda n, k, e, t: min(n * k, (n * k + (t - 1) * e) // t)
        rows = [p.stage_rows(n, 6)[0] for n in range(1, 257)]
        assert rows == sorted(rows)
        assert p._tiling(first_16 - 1, 6)[0][0][1] == 8
        assert p._tiling(first_16, 6)[0][0][1] == 16
        assert p._tiling(4 * experts // 6 + 1, 6)[0][0][1] == 32


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
