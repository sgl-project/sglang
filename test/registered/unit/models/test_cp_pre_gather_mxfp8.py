"""Unit tests for DeepseekV2MoE MXFP8 CP boundary eligibility (CPU-only)."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

import sglang.kernels.ops.gemm.mxfp8_quant_dual as mxfp8_quant_dual_mod
import sglang.srt.layers.cp.interleave as cp_interleave_mod
import sglang.srt.models.deepseek_v2 as deepseek_v2
from sglang.kernels.ops.moe import fp8_block_decode_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput

_HIDDEN = 256
_TOP_K = 8
_MAX_TOK = 32768


def _make_moe(max_tok: int = _MAX_TOK, quant_method=None):
    backend = SimpleNamespace(is_flashinfer_trtllm_mxfp8_decode=lambda: True)
    if quant_method is None:
        quant_method = SimpleNamespace(use_mxfp8=True)
    return SimpleNamespace(
        experts=SimpleNamespace(
            moe_runner_config=SimpleNamespace(inplace=False),
            runner_backend=backend,
            quant_method=quant_method,
            supports_routed_deferred_finalize=True,
        ),
        shared_experts=SimpleNamespace(gate_up_proj=object()),
        num_fused_shared_experts=0,
        _shared_expert_tp1=False,
        cp_local_shared=False,
        _fuse_shared_experts_inside_sbo=False,
        _enable_a2a_moe=False,
        gate=SimpleNamespace(e_score_correction_bias_vl=None),
        _effective_deferred_finalize_max_tokens=lambda **kw: max_tok,
        gate_and_topk=lambda x, *a: StandardTopKOutput(
            topk_weights=torch.zeros((x.shape[0], _TOP_K), dtype=torch.float32),
            topk_ids=torch.zeros((x.shape[0], _TOP_K), dtype=torch.int32),
            router_logits=None,
        ),
    )


def _install_stubs(monkeypatch, cp_size: int):
    calls = {"quant": 0, "gather": 0}

    def fake_quant(x: torch.Tensor):
        calls["quant"] += 1
        m, k = x.shape
        return (
            torch.empty((m, k), dtype=torch.float8_e4m3fn),
            torch.empty((m, k // 32), dtype=torch.uint8),
            torch.empty((m * (k // 32),), dtype=torch.uint8),
        )

    def fake_gather(x: torch.Tensor):
        calls["gather"] += 1
        return torch.empty((x.shape[0] * cp_size, *x.shape[1:]), dtype=x.dtype)

    monkeypatch.setattr(deepseek_v2, "_is_cuda", True)
    monkeypatch.setattr(deepseek_v2, "get_is_capture_mode", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        deepseek_v2, "get_parallel", lambda: SimpleNamespace(attn_cp_size=cp_size)
    )
    monkeypatch.setattr(
        deepseek_v2, "get_forward", lambda: SimpleNamespace(defer_moe_finalize=False)
    )
    monkeypatch.setattr(deepseek_v2, "accepts_mxfp8_swizzled_input", lambda _: True)
    monkeypatch.setattr(
        mxfp8_quant_dual_mod, "can_use_mxfp8_quant_dual", lambda _: True
    )
    monkeypatch.setattr(mxfp8_quant_dual_mod, "mxfp8_quant_dual", fake_quant)
    monkeypatch.setattr(cp_interleave_mod, "attn_cp_interleave_gather", fake_gather)
    return calls


@pytest.mark.parametrize(
    "cp_size,m_local",
    [
        (2, fp8_block_decode_moe.MAX_TOKENS // 2),
        (1, 512),
        (8, _MAX_TOK // 8 + 128),
        (4, 0),
        (4, 64),
        (4, 192),
    ],
    ids=[
        "cp2_total_eq_decode_max_tokens",
        "cp1_disabled",
        "cp8_exceeds_max_tokens",
        "m_local_zero",
        "m_local_64_unaligned",
        "m_local_192_unaligned",
    ],
)
def test_cp_pre_gather_mxfp8_rejects_ineligible_boundaries(
    monkeypatch, cp_size, m_local
):
    calls = _install_stubs(monkeypatch, cp_size)
    moe = _make_moe()
    x = torch.empty((m_local, _HIDDEN), dtype=torch.bfloat16)

    out = deepseek_v2.DeepseekV2MoE.cp_pre_gather_mxfp8(
        moe, x, SimpleNamespace(mm_inputs=None)
    )

    assert out is None
    assert calls["quant"] == 0
    assert calls["gather"] == 0


@pytest.mark.parametrize(
    "quant_method",
    [
        SimpleNamespace(use_mxfp8=False),
        object(),
    ],
    ids=[
        "mixed_precision_block_fp8_routed",
        "quant_method_missing_use_mxfp8",
    ],
)
def test_cp_pre_gather_mxfp8_rejects_non_mxfp8_routed_experts(
    monkeypatch, quant_method
):
    calls = _install_stubs(monkeypatch, cp_size=2)
    moe = _make_moe(quant_method=quant_method)
    x = torch.empty((256, _HIDDEN), dtype=torch.bfloat16)

    out = deepseek_v2.DeepseekV2MoE.cp_pre_gather_mxfp8(
        moe, x, SimpleNamespace(mm_inputs=None)
    )

    assert out is None
    assert calls["quant"] == 0
    assert calls["gather"] == 0


@pytest.mark.parametrize(
    "cp_size,m_local,max_tok,expected_total",
    [
        (2, 256, _MAX_TOK, 512),
        (4, 128, _MAX_TOK, 512),
        (8, 128, _MAX_TOK, 1024),
        (8, _MAX_TOK // 8, _MAX_TOK, _MAX_TOK),
        (8, _MAX_TOK // 8 + 128, 0, _MAX_TOK + 1024),
        (8, _MAX_TOK // 8 + 128, -1, _MAX_TOK + 1024),
    ],
    ids=[
        "cp2_m256",
        "cp4_m128",
        "cp8_m128",
        "cp8_m4096_eq_cap",
        "cp8_m4224_cap_zero",
        "cp8_m4224_cap_negative",
    ],
)
def test_cp_pre_gather_mxfp8_admits_above_decode_max_tokens(
    monkeypatch, cp_size, m_local, max_tok, expected_total
):
    assert expected_total > fp8_block_decode_moe.MAX_TOKENS
    calls = _install_stubs(monkeypatch, cp_size)
    moe = _make_moe(max_tok=max_tok)
    x = torch.empty((m_local, _HIDDEN), dtype=torch.bfloat16)

    out = deepseek_v2.DeepseekV2MoE.cp_pre_gather_mxfp8(
        moe, x, SimpleNamespace(mm_inputs=None)
    )

    assert out is not None
    assert out.shape == (expected_total, _HIDDEN)
    assert out.dtype == torch.bfloat16
    assert not out.is_contiguous()
    assert calls["quant"] == 1
    assert calls["gather"] == 5

    (full_q, full_sf_lin), shared_swz, full_topk = out._mxfp8_cp_pre
    assert full_q.shape == (expected_total, _HIDDEN)
    assert full_q.dtype == torch.float8_e4m3fn
    assert full_sf_lin.shape == (expected_total, _HIDDEN // 32)
    assert shared_swz.data is full_q
    assert shared_swz.scales.shape == (expected_total * (_HIDDEN // 32),)
    assert full_topk.topk_weights.shape == (expected_total, _TOP_K)
    assert full_topk.topk_ids.shape == (expected_total, _TOP_K)


class _MetaFakeTensor:
    """Zero-allocation fake CUDA tensor for testing huge CP gathered row limits."""

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = torch.device("cuda:0")
        self.is_cuda = True

    def is_contiguous(self) -> bool:
        return True

    def data_ptr(self) -> int:
        return 1024

    def view(self, *args):
        if len(args) == 1 and isinstance(args[0], torch.dtype):
            return _MetaFakeTensor(self.shape, args[0])
        shape = args[0] if len(args) == 1 and isinstance(args[0], tuple) else args
        if -1 in shape:
            known = 1
            for d in shape:
                if d != -1:
                    known *= d
            total = 1
            for d in self.shape:
                total *= d
            shape = tuple(total // known if d == -1 else d for d in shape)
        return _MetaFakeTensor(shape, self.dtype)

    def reshape(self, *args):
        return self.view(*args)


@pytest.mark.parametrize(
    "m_local,cp_size,expect_packed",
    [
        (128, 8, True),
        (1_048_448, 8, True),  # 8 * 8191 * 128 = 65528 * 128 <= 65535 * 128
        (1_048_576, 8, False),  # 8 * 8192 * 128 = 65536 * 128 > 65535 * 128
    ],
    ids=[
        "normal_cp8_uses_packed_meta",
        "max_legal_cp8_uses_packed_meta",
        "local_valid_global_over_cp8_falls_back",
    ],
)
def test_cp_pre_gather_mxfp8_checks_total_rows_for_packed_meta(
    monkeypatch, m_local, cp_size, expect_packed
):
    import sglang.kernels.ops.gemm.mxfp8_cp_meta as mxfp8_cp_meta_mod

    calls = {"gather": 0, "pack": 0, "unpack": 0}

    def fake_quant(x):
        m, k = x.shape
        return (
            _MetaFakeTensor((m, k), torch.float8_e4m3fn),
            _MetaFakeTensor((m, k // 32), torch.uint8),
            _MetaFakeTensor((m * (k // 32),), torch.uint8),
        )

    def fake_gather(x):
        calls["gather"] += 1
        return _MetaFakeTensor((x.shape[0] * cp_size, *x.shape[1:]), x.dtype)

    def fake_pack(sf_lin, tw, ti, pk=None):
        calls["pack"] += 1
        row_bytes = (
            sf_lin.shape[1]
            + tw.shape[1] * tw.dtype.itemsize
            + ti.shape[1] * ti.dtype.itemsize
            + (pk.shape[1] * pk.dtype.itemsize if pk is not None else 0)
        )
        return _MetaFakeTensor((sf_lin.shape[0], row_bytes), torch.uint8)

    def fake_unpack(packed, sf_cols, topk, tw_dtype, ti_dtype, pk_dtype=None):
        calls["unpack"] += 1
        m = packed.shape[0]
        assert m <= 65535 * 128
        return (
            _MetaFakeTensor((m, sf_cols), torch.uint8),
            _MetaFakeTensor((m * sf_cols,), torch.uint8),
            _MetaFakeTensor((m, topk), tw_dtype),
            _MetaFakeTensor((m, topk), ti_dtype),
            _MetaFakeTensor((m, topk), pk_dtype) if pk_dtype is not None else None,
        )

    monkeypatch.setattr(deepseek_v2, "_is_cuda", True)
    monkeypatch.setattr(deepseek_v2, "get_is_capture_mode", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        deepseek_v2, "get_parallel", lambda: SimpleNamespace(attn_cp_size=cp_size)
    )
    monkeypatch.setattr(
        deepseek_v2, "get_forward", lambda: SimpleNamespace(defer_moe_finalize=False)
    )
    monkeypatch.setattr(deepseek_v2, "accepts_mxfp8_swizzled_input", lambda _: True)
    monkeypatch.setattr(
        mxfp8_quant_dual_mod, "can_use_mxfp8_quant_dual", lambda _: True
    )
    monkeypatch.setattr(mxfp8_quant_dual_mod, "mxfp8_quant_dual", fake_quant)
    monkeypatch.setattr(cp_interleave_mod, "attn_cp_interleave_gather", fake_gather)
    monkeypatch.setattr(mxfp8_cp_meta_mod, "is_supported_arch", lambda: True)
    monkeypatch.setattr(mxfp8_cp_meta_mod, "pack_cp_mxfp8_meta", fake_pack)
    monkeypatch.setattr(mxfp8_cp_meta_mod, "unpack_cp_mxfp8_meta_swizzle", fake_unpack)
    real_empty = torch.empty
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, **kwargs: real_empty(shape, dtype=kwargs.get("dtype")),
    )

    moe = _make_moe(max_tok=0)
    moe.gate_and_topk = lambda x, *a: StandardTopKOutput(
        topk_weights=_MetaFakeTensor((x.shape[0], _TOP_K), torch.float32),
        topk_ids=_MetaFakeTensor((x.shape[0], _TOP_K), torch.int32),
        router_logits=None,
    )
    x = _MetaFakeTensor((m_local, _HIDDEN), torch.bfloat16)

    out = deepseek_v2.DeepseekV2MoE.cp_pre_gather_mxfp8(
        moe, x, SimpleNamespace(mm_inputs=None)
    )

    assert out is not None
    assert out.shape == (m_local * cp_size, _HIDDEN)
    if expect_packed:
        assert calls["pack"] == 1
        assert calls["unpack"] == 1
        assert calls["gather"] == 2
    else:
        assert calls["pack"] == 0
        assert calls["unpack"] == 0
        assert calls["gather"] == 5


@pytest.mark.parametrize(
    "in_bcg,is_cp_extend,expected",
    [
        (True, True, True),
        (False, True, False),
        (True, False, False),
        (True, None, False),
    ],
    ids=[
        "breakable_cp_extend_admitted",
        "non_breakable_capture_rejected",
        "breakable_non_cp_extend_rejected",
        "breakable_missing_mode_rejected",
    ],
)
def test_cp_pre_gather_mxfp8_breakable_capture_admission(
    monkeypatch, in_bcg, is_cp_extend, expected
):
    calls = _install_stubs(monkeypatch, cp_size=8)
    monkeypatch.setattr(deepseek_v2, "get_is_capture_mode", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(deepseek_v2, "is_in_breakable_cuda_graph", lambda: in_bcg)
    moe = _make_moe(max_tok=_MAX_TOK)
    x = torch.empty((128, _HIDDEN), dtype=torch.bfloat16)
    forward_mode = (
        None
        if is_cp_extend is None
        else SimpleNamespace(is_context_parallel_extend=lambda: is_cp_extend)
    )

    out = deepseek_v2.DeepseekV2MoE.cp_pre_gather_mxfp8(
        moe, x, SimpleNamespace(mm_inputs=None, forward_mode=forward_mode)
    )

    assert (out is not None) is expected
    assert calls["quant"] == (1 if expected else 0)


@pytest.mark.parametrize(
    "rows,converted,target,explicit_limit,fused",
    [
        (16384, True, True, None, True),
        (32768, True, True, None, True),
        (32776, True, True, None, False),
        (16384, True, True, 192, False),
        (16384, True, False, None, False),
        (16384, False, True, None, False),
    ],
)
def test_block_mxfp8_cp_finalize(
    monkeypatch, rows, converted, target, explicit_limit, fused
):
    _install_stubs(monkeypatch, cp_size=8)
    monkeypatch.setattr(deepseek_v2, "accepts_mxfp8_swizzled_input", lambda _: False)
    moe = _make_moe()
    cls = deepseek_v2.DeepseekV2MoE
    x = torch.ones((rows, 8), dtype=torch.bfloat16)
    moe.experts = Mock(**vars(moe.experts), return_value=x.clone())
    moe.experts.runner_backend = deepseek_v2.MoeRunnerBackend.FLASHINFER_TRTLLM
    moe.experts.quant_method = Mock(
        spec=deepseek_v2.Fp8MoEMethod, block_fp8_as_mxfp8=converted, use_mxfp8=converted
    )
    moe.reduce_results = moe._rounded_prefill_finalize = False
    moe._deferred_finalize_max_tokens = explicit_limit or 192
    moe._deferred_finalize_max_tokens_explicit = explicit_limit is not None
    moe._effective_deferred_finalize_max_tokens = (
        cls._effective_deferred_finalize_max_tokens.__get__(moe)
    )
    moe._maybe_quant_moe_input_once = lambda x: None
    moe._can_overlap_deferred_shared = lambda x: False
    moe._forward_shared_experts = lambda *args, **kwargs: x
    moe._finalize_normal_output = cls._finalize_normal_output.__get__(moe)
    moe.routed_scaling_factor = 2.5
    scatter = Mock()
    scatter.finalize.return_value = x[: rows // 8]
    out = cls.forward_normal(moe, x, cp_finalize_target=scatter if target else None)
    if fused:
        assert out is scatter.finalize.return_value
        scatter.finalize.assert_called_once_with(
            moe.experts.forward_deferred_finalize.return_value, x, round_routed=True
        )
    else:
        assert torch.equal(out, x + x)


@pytest.mark.parametrize(
    "tp,cp,ep", [(8, 8, 8), (4, 4, 4), (4, 4, 1), (2, 1, 2), (8, 1, 8)]
)
def test_loop_cp_shared_weights(monkeypatch, tp, cp, ep):
    from sglang.srt.configs.glm_loop import GlmLoopTextConfig
    from sglang.srt.configs.shared_experts import SharedExpertsConfig
    from sglang.srt.layers.moe import topk
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    from sglang.srt.models.glm_loop import (
        alias_module_parameters,
        serve_block_fp8_experts_as_mxfp8,
    )
    from sglang.srt.runtime_context import get_context, get_model, get_parallel

    config = GlmLoopTextConfig(hidden_size=256, moe_intermediate_size=1024)
    experts = SimpleNamespace(
        should_fuse_routed_scaling_factor_in_topk=True,
        runner_backend=deepseek_v2.MoeRunnerBackend.FLASHINFER_TRTLLM,
        routing_method_type=deepseek_v2.RoutingMethodType.DeepSeekV3,
        supports_routed_deferred_finalize=True,
        quant_method=Mock(spec=deepseek_v2.Fp8MoEMethod, use_mxfp8=False),
    )
    monkeypatch.setattr(
        deepseek_v2, "get_moe_impl_class", lambda _: lambda **kw: experts
    )
    monkeypatch.setattr(topk, "_is_cuda", True)
    with (
        get_context().override_server_args(device="cpu", tp_size=tp, ep_size=ep),
        get_parallel().override(
            attn_cp_size=cp,
            attn_tp_size=tp // cp,
            enable_prefill_cp=True,
            tp_rank=tp - 1,
            attn_cp_rank=cp - 1,
            attn_tp_rank=tp // cp - 1,
        ),
        get_model().override(
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=0)
        ),
    ):
        quant = Fp8Config(
            is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
        )
        serve_block_fp8_experts_as_mxfp8(quant)
        experts.quant_method.block_fp8_as_mxfp8 = quant.block_fp8_moe_as_mxfp8
        moe = deepseek_v2.DeepseekV2MoE(
            config, 26, quant_config=quant, reduce_results=False
        )
        if cp > 1:
            alias = deepseek_v2.DeepseekV2MoE(
                config, 54, quant_config=quant, reduce_results=False
            )
            alias_module_parameters(alias, moe)
            assert alias.layer_id == 54 and moe.layer_id == 26
            assert (
                alias.shared_experts.gate_up_proj.weight
                is moe.shared_experts.gate_up_proj.weight
            )
            assert (
                alias.shared_experts.down_proj.weight_scale_inv
                is moe.shared_experts.down_proj.weight_scale_inv
            )
        mlp = moe.shared_experts
        replicated = cp > 1 and ep > 1
        assert moe.cp_local_shared == moe._shared_expert_tp1 == replicated
        width = 1024 if replicated else 1024 // tp
        assert mlp.gate_up_proj.weight.shape == (2 * width, 256)
        assert mlp.down_proj.weight.shape == (256, width)
        for i in range(2):
            for name, shape in [("weight", (1024, 256)), ("weight_scale_inv", (8, 2))]:
                p = getattr(mlp.gate_up_proj, name)
                values = torch.full(shape, i + 1, dtype=p.dtype)
                p.weight_loader(p, values, i)
                assert (p.chunk(2)[i].float() == i + 1).all()
        for name, shape in [("weight", (256, 1024)), ("weight_scale_inv", (2, 8))]:
            p = getattr(mlp.down_proj, name)
            values = (
                torch.arange(8)
                .repeat_interleave(shape[1] // 8)
                .expand(shape)
                .to(p.dtype)
                .contiguous()
            )
            p.weight_loader(p, values)
            expected = values if replicated else values.chunk(tp, dim=1)[-1]
            assert torch.equal(p.float(), expected.float())


@pytest.mark.parametrize("cp,rows", [(4, 4096), (8, 2048), (8, 128)])
def test_loop_gather_records_global_physical_routes(monkeypatch, cp, rows):
    from sglang.kernels.ops.gemm import mxfp8_cp_meta
    from sglang.kernels.ops.moe import eplb_map_record
    from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
    from sglang.srt.layers.moe import topk
    from sglang.srt.layers.quantization import fp8_utils
    from sglang.srt.runtime_context import get_context

    _install_stubs(monkeypatch, cp)
    monkeypatch.setattr(deepseek_v2, "get_is_capture_mode", lambda: True)
    monkeypatch.setattr(deepseek_v2, "is_in_breakable_cuda_graph", lambda: True)
    monkeypatch.setattr(topk, "_is_cuda", True)
    x = (
        torch.arange(cp, dtype=torch.bfloat16)
        .repeat_interleave(rows)[:, None]
        .expand(-1, _HIDDEN)
        .contiguous()
    )
    logical = x[:, :1].int() * _TOP_K + torch.arange(_TOP_K, dtype=torch.int32)
    weights = logical.float() / 128
    scales = x[:, : _HIDDEN // 32].byte()

    def pack(sf, tw, ti):
        return torch.cat([sf, tw.view(torch.uint8), ti.view(torch.uint8)], dim=1)

    shard = slice(-rows, None)
    full_q = x.to(torch.float8_e4m3fn).view(torch.uint8)
    payloads = iter([full_q, pack(scales, weights, logical)])

    def gather(local):
        full = next(payloads)
        assert torch.equal(local, full[shard])
        return full

    monkeypatch.setattr(cp_interleave_mod, "attn_cp_interleave_gather", gather)
    monkeypatch.setattr(mxfp8_cp_meta, "pack_cp_mxfp8_meta", pack)
    monkeypatch.setattr(
        fp8_utils,
        "flashinfer_mxfp8_quantize",
        lambda local, swz: (
            local.to(torch.float8_e4m3fn),
            local[:, : _HIDDEN // 32].byte().flatten(),
        ),
        raising=False,
    )
    monkeypatch.setattr(
        deepseek_v2,
        "biased_topk_aot_gate_numerics",
        lambda gating_output, **kw: (
            weights[-len(gating_output) :],
            logical[-len(gating_output) :],
        ),
    )
    counts = []
    buffer = torch.zeros(256, dtype=torch.int32) if cp == 8 else None

    def map_record(ids, load, *, dispatch, output, num_token_non_padded):
        assert torch.equal(ids, logical)
        assert num_token_non_padded is bound
        output.copy_(dispatch[ids])
        load.add_(torch.bincount(output[:bound].flatten(), minlength=256))
        counts.append(load.clone())

    monkeypatch.setattr(eplb_map_record, "_launch_map_record_hist", map_record)
    recorder = SimpleNamespace(
        get_current_pass_count_buffer=lambda: buffer,
        on_select_experts=lambda topk_ids: counts.append(
            torch.bincount(topk_ids[topk_ids >= 0].long(), minlength=256)
        ),
    )
    monkeypatch.setattr(
        topk, "get_global_expert_distribution_recorder", lambda: recorder
    )
    placement = torch.arange(255, -1, -1)
    dispatch = ExpertLocationDispatchInfo(
        "dynamic" if cp == 8 else "static",
        placement,
        placement[:, None],
        torch.ones_like(placement),
        256,
        rank_invariant=True,
    )
    # A gathered interleave batch has no prefix bound. Also exercise the
    # ordinary device-scalar bound and require masking after remapping.
    bound = torch.tensor(cp * rows - 5) if rows == 128 else None
    moe = _make_moe()
    cls = deepseek_v2.DeepseekV2MoE
    moe.cp_local_shared = moe._shared_expert_tp1 = True
    moe.experts.runner_backend = deepseek_v2.MoeRunnerBackend.FLASHINFER_TRTLLM
    moe.layer_id = 54
    moe.gate = Mock(e_score_correction_bias_vl=None, side_effect=lambda local: local)
    moe._forward_shared_experts = lambda local: local + 1
    moe._gather_cp_routed_mxfp8 = cls._gather_cp_routed_mxfp8.__get__(moe)
    moe.topk = SimpleNamespace(
        topk_config=topk.TopKConfig(
            top_k=8, num_expert_group=1, allow_routed_experts_capture=False
        ),
        routing_inputs=lambda: (bound, dispatch),
    )
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_context_parallel_extend=lambda: True),
        can_run_tbo=False,
    )
    with get_context().override_server_args(device="cpu"):
        result = cls.cp_pre_gather_mxfp8(moe, x[shard], batch)
    assert torch.equal(result.routed.view(torch.uint8), full_q)
    assert torch.equal(result.scale, scales)
    assert torch.equal(result.local_shared, x[shard] + 1)
    assert torch.equal(result.topk.topk_weights, weights)
    expected = 255 - logical
    if bound is not None:
        expected[bound:] = -1
    assert torch.equal(result.topk.topk_ids, expected)
    assert len(counts) == 1
    if buffer is not None:
        assert torch.equal(counts[0], buffer)
    assert torch.equal(
        counts[0], torch.bincount(expected[expected >= 0].long(), minlength=256)
    )


@pytest.mark.parametrize(
    "cp,local_rows", [(8, None), (4, 16), (8, 32), (8, 64), (4, 192)]
)
def test_loop_replicated_add_after_sum(monkeypatch, cp, local_rows):
    from sglang.srt.layers.layer_boundary import exit as boundary
    from sglang.srt.layers.layer_boundary import ops
    from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD
    from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
    from sglang.srt.models.glm5_next import Glm5NextDecoderLayer

    _install_stubs(monkeypatch, cp)
    parallel = SimpleNamespace(attn_cp_rank=cp - 1, attn_cp_size=cp)
    monkeypatch.setattr(boundary, "get_parallel", lambda: parallel)
    monkeypatch.setattr(ops, "get_parallel", lambda: parallel)
    rows = cp * local_rows if local_rows else 512
    shared = torch.arange(rows, dtype=torch.bfloat16).view(-1, 1)
    routed = torch.full_like(shared, 65536)
    # A rank-zero add before cancellation would lose the low bits.
    monkeypatch.setattr(boundary, "sum_output", lambda x, *a, **kw: x - 65536)
    monkeypatch.setattr(
        ops, "attn_cp_reduce_scatter_tensor", lambda out, full: out.sub_(65536)
    )
    steps = SimpleNamespace(
        output=SimpleNamespace(
            update=PLAIN_ADD, group=object(), sum_impl=None, transform=None
        ),
        output_move=ops.attn_cp_reduce_scatter_output
        if local_rows
        else ops.keep_output,
        output_move_completes_sum=local_rows is not None,
        returns_over_dp=False,
        writes_at_handoff=False,
    )
    ffn = boundary.FfnExit.__new__(boundary.FfnExit)
    ffn._stream = ResidualStream()
    ffn.boundary = boundary.ExitPolicy(SimpleNamespace(path_for=lambda batch: steps))
    moe = _make_moe()
    moe.cp_local_shared = moe._shared_expert_tp1 = True
    moe.experts = Mock(
        **vars(moe.experts),
        return_value=routed,
        should_fuse_routed_scaling_factor_in_topk=True,
    )
    moe.experts.runner_backend = deepseek_v2.MoeRunnerBackend.FLASHINFER_TRTLLM
    moe._rounded_prefill_finalize = False
    moe._maybe_quant_moe_input_once = lambda x: None
    moe._can_overlap_deferred_shared = lambda x: False
    moe._forward_shared_experts = lambda *a, **kw: shared
    moe.routed_scaling_factor = 2.5
    cls = deepseek_v2.DeepseekV2MoE
    if local_rows:
        local = torch.empty((local_rows, _HIDDEN), dtype=torch.bfloat16)
        assert cls.cp_pre_gather_mxfp8(moe, local, SimpleNamespace()) is None

    def forward(x, batch, allocator, **kwargs):
        return cls.forward_normal(moe, x, **kwargs)

    out = Glm5NextDecoderLayer._forward_cp_moe(
        SimpleNamespace(mlp=forward), routed, None, None, ffn
    )
    assert torch.equal(out, shared[-local_rows:] if local_rows else shared)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
