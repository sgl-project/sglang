"""Numerical tests for the HPC-Ops SM120 MoE path (hpc.fuse_moe_mxfp8).

Covers 128-block FP8 (requantized to UE8M0 at load), MXFP8, DSV4 FP4 experts
via Fp8MoEMethod, and Mxfp4MoEMethod, both through the weight preparation
helpers and through a full FusedMoE load + forward. Compares against an fp32
reference with MXFP8-quantized activations. Manual because CI has no SM120
runner. Skipped
unless the GPU is SM120 and HPC-Ops exposes fuse_moe_mxfp8.
"""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.hpc_ops import (
    HpcOpsMoeQuantInfo,
    fused_experts_none_to_hpc_ops,
    has_hpc_ops_sm120_moe,
    requant_fp8_block_weight_ue8m0,
    to_hpc_sm120_scale_layout,
)
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import TopKConfig, select_experts
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.fp8_utils import mxfp8_group_quantize
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config, Mxfp4MoEMethod
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.layer_ut_utils import init_single_process_dist
from sglang.test.test_utils import CustomTestCase

E_LOCAL, HIDDEN, INTER, TOPK = 8, 1024, 512, 4
DEV = "cuda"
_OUT_REL_ERR = {
    "fp8_block": 0.04,
    "mxfp8": 0.03,
    "fp4_expert": 0.03,
    "mxfp4_method": 0.03,
}
_W13_DTYPE = {
    "fp8_block": torch.float8_e4m3fn,
    "mxfp8": torch.float8_e4m3fn,
    "fp4_expert": torch.uint8,
    "mxfp4_method": torch.uint8,
}


def _sm120_hpc_ops_moe() -> bool:
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability() != (12, 0):
        return False
    return has_hpc_ops_sm120_moe()


def _fp4_grid(device):
    # Lazy so importing this module allocates nothing on CUDA.
    return torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device)


def _ue8m0_to_float(s):
    return torch.exp2(s.to(torch.float32) - 127)


# ---------------------------------------------------------------- quantizers
def _quant_block_fp8(w):
    E, N, K = w.shape
    t = w.float().view(E, N // 128, 128, K // 128, 128)
    scale = t.abs().amax(dim=(2, 4)) / 448.0
    q = (t / scale[:, :, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    deq = q.float() * scale[:, :, None, :, None]
    return q.view(E, N, K), scale.contiguous(), deq.view(E, N, K)


def _quant_mxfp8(w):
    E, N, K = w.shape
    q, s = mxfp8_group_quantize(w.reshape(E * N, K).contiguous())
    q, s = q.view(E, N, K), s.view(torch.uint8).view(E, N, K // 32)
    deq = q.float().view(E, N, K // 32, 32) * _ue8m0_to_float(s)[..., None]
    return q, s, deq.view(E, N, K)


def _quant_mxfp4(w):
    E, N, K = w.shape
    grid = _fp4_grid(w.device)
    g = w.float().view(E, N, K // 32, 32)
    amax = g.abs().amax(-1).clamp(min=2.0**-120)
    exp = torch.ceil(torch.log2(amax / 6.0))
    v = g / torch.exp2(exp)[..., None]
    code = (v.abs()[..., None] - grid).abs().argmin(-1)
    code = code | ((v < 0).to(torch.int64) << 3)
    deq = (grid[code & 7] * torch.where(code >= 8, -1.0, 1.0)) * torch.exp2(exp)[
        ..., None
    ]
    code = code.view(E, N, K).to(torch.uint8)
    packed = code[..., 0::2] | (code[..., 1::2] << 4)
    scale = (exp + 127).to(torch.uint8)
    return packed.contiguous(), scale.contiguous(), deq.view(E, N, K)


# ---------------------------------------------------------------- reference
def _reference(x, w13, w2, topk_ids, topk_w, ep_rank, limit=None):
    xq, xs = mxfp8_group_quantize(x)
    xr = (
        xq.float().view(x.shape[0], -1, 32)
        * _ue8m0_to_float(xs.view(torch.uint8))[..., None]
    )
    xr = xr.view_as(x)
    out = torch.zeros(x.shape, dtype=torch.float32, device=DEV)
    for t in range(x.shape[0]):
        for k in range(topk_ids.shape[1]):
            local = int(topk_ids[t, k]) - ep_rank * E_LOCAL
            if not 0 <= local < E_LOCAL:
                continue
            h = w13[local] @ xr[t]
            gate, up = h[:INTER], h[INTER:]
            if limit is not None:
                gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
            out[t] += topk_w[t, k] * (w2[local] @ (F.silu(gate) * up))
    return out


def _run(quant_info, x, topk_ids, topk_w, ep_rank, num_experts, limit=None):
    cfg = MoeRunnerConfig(
        num_experts=num_experts,
        num_local_experts=E_LOCAL,
        hidden_size=HIDDEN,
        intermediate_size_per_partition=INTER,
        top_k=TOPK,
        num_fused_shared_experts=0,
        swiglu_limit=limit,
        layer=SimpleNamespace(moe_ep_rank=ep_rank, moe_ep_size=2),
    )
    topk_output = (topk_w, topk_ids, None)
    dispatch = StandardDispatchOutput(
        hidden_states=x, hidden_states_scale=None, topk_output=topk_output
    )
    return fused_experts_none_to_hpc_ops(dispatch, quant_info, cfg).hidden_states


def _rel_err(a, b):
    return ((a.float() - b).norm() / b.norm()).item()


# ---------------------------------------------------------------- layer setup
def _make_layer(w13, w2, s13, s2, scale_name, num_experts):
    layer = torch.nn.Module()
    layer.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
    setattr(layer, f"w13_{scale_name}", torch.nn.Parameter(s13, requires_grad=False))
    setattr(layer, f"w2_{scale_name}", torch.nn.Parameter(s2, requires_grad=False))
    layer.num_local_experts = E_LOCAL
    layer.num_experts = num_experts
    return layer


def _fp8_method(use_mxfp8=False, is_fp4_expert=False):
    return SimpleNamespace(
        block_quant=True,
        use_mxfp8=use_mxfp8,
        is_fp4_expert=is_fp4_expert,
        quant_config=SimpleNamespace(weight_block_size=[128, 128]),
    )


def _prepare_fp8_path(kind, w13_bf16, w2_bf16, num_experts):
    if kind == "fp8_block":
        q13, s13, d13 = _quant_block_fp8(w13_bf16)
        q2, s2, d2 = _quant_block_fp8(w2_bf16)
        method = _fp8_method()
    elif kind == "mxfp8":
        q13, s13, d13 = _quant_mxfp8(w13_bf16)
        q2, s2, d2 = _quant_mxfp8(w2_bf16)
        method = _fp8_method(use_mxfp8=True)
    elif kind == "fp4_expert":
        q13, s13, d13 = _quant_mxfp4(w13_bf16)
        q2, s2, d2 = _quant_mxfp4(w2_bf16)
        # Fp8MoEMethod stores DSV4 FP4 experts as int8 with e8m0 scales.
        q13, q2 = q13.view(torch.int8), q2.view(torch.int8)
        s13, s2 = s13.view(torch.float8_e8m0fnu), s2.view(torch.float8_e8m0fnu)
        method = _fp8_method(is_fp4_expert=True)
    layer = _make_layer(q13, q2, s13, s2, "weight_scale_inv", num_experts)
    Fp8MoEMethod._prepare_hpc_ops_sm120_weights(method, layer)
    info = Fp8MoEMethod._get_hpc_ops_quant_info(method, layer)
    if kind == "fp8_block":
        # q / s were requantized in place onto power-of-two block scales.
        layer.requant_ref = (_deq_block(q13, s13), _deq_block(q2, s2))
    return info, d13, d2, layer


def _deq_block(q, s):
    E, N, K = q.shape
    t = q.float().view(E, N // 128, 128, K // 128, 128)
    return (t * s[:, :, None, :, None]).view(E, N, K)


def _layer_quant_configs():
    dsv4 = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        weight_block_size=[128, 128],
        scale_fmt="ue8m0",
    )
    dsv4.is_fp4_experts = dsv4.is_dsv4_fp4_experts = True
    return {
        "fp8_block": Fp8Config(
            is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
        ),
        "mxfp8": Fp8Config(
            is_checkpoint_fp8_serialized=True, weight_block_size=[1, 32], use_mxfp8=True
        ),
        "fp4_expert": dsv4,
        "mxfp4_method": Mxfp4Config(is_checkpoint_mxfp4_serialized=True),
    }


def _prepare_mxfp4_method(w13_bf16, w2_bf16, num_experts):
    q13, s13, d13 = _quant_mxfp4(w13_bf16)
    q2, s2, d2 = _quant_mxfp4(w2_bf16)
    layer = _make_layer(q13, q2, s13, s2, "weight_scale", num_experts)
    method = SimpleNamespace(with_bias=False)
    Mxfp4MoEMethod._process_weights_for_hpc_ops_sm120(method, layer)
    info = HpcOpsMoeQuantInfo(
        w13_weight=layer.w13_weight,
        w2_weight=layer.w2_weight,
        block_quant=True,
        global_num_experts=num_experts,
        w13_weight_scale_inv=layer.w13_weight_scale,
        w2_weight_scale_inv=layer.w2_weight_scale,
        sm120_mx=True,
    )
    return info, d13, d2, layer


def _expert_weights():
    w13 = torch.randn(E_LOCAL, 2 * INTER, HIDDEN, device=DEV) * 0.05
    w2 = torch.randn(E_LOCAL, HIDDEN, INTER, device=DEV) * 0.05
    return w13.bfloat16(), w2.bfloat16()


def _sample_tokens(tokens, num_experts):
    x = (torch.randn(tokens, HIDDEN, device=DEV) * 2).bfloat16()
    topk_ids = torch.stack(
        [torch.randperm(num_experts, device=DEV)[:TOPK] for _ in range(tokens)]
    ).to(torch.int32)
    topk_w = torch.softmax(torch.randn(tokens, TOPK, device=DEV), -1)
    return x, topk_ids, topk_w


@unittest.skipUnless(
    _sm120_hpc_ops_moe(),
    "requires HPC-Ops fuse_moe_mxfp8 "
    "(install from source: https://github.com/Tencent/hpc-ops) and an SM120 GPU",
)
class TestHpcOpsSm120Moe(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        init_single_process_dist(master_port=29634)

    def _assert_kind(self, kind):
        threshold = _OUT_REL_ERR[kind]
        for ep_rank, num_experts in ((0, E_LOCAL), (1, 2 * E_LOCAL)):
            w13, w2 = _expert_weights()
            if kind == "mxfp4_method":
                info, d13, d2, layer = _prepare_mxfp4_method(w13, w2, num_experts)
            else:
                info, d13, d2, layer = _prepare_fp8_path(kind, w13, w2, num_experts)
            self.assertIs(
                info.w13_weight.dtype,
                _W13_DTYPE[kind],
                msg=(
                    f"ep_rank={ep_rank} kind={kind} w13 dtype is "
                    f"{info.w13_weight.dtype}, expected {_W13_DTYPE[kind]}"
                ),
            )
            if kind == "fp8_block":
                r13, r2 = layer.requant_ref
                for name, requant, original in (("w13", r13, d13), ("w2", r2, d2)):
                    weight_err = _rel_err(requant, original)
                    self.assertLess(
                        weight_err,
                        0.05,
                        msg=(
                            f"ep_rank={ep_rank} requant {name} rel_err="
                            f"{weight_err:.4f} vs original dequant exceeds 0.05"
                        ),
                    )
                ref_w13, ref_w2 = r13, r2
                err_name = "requantized-weight rel_err"
            else:
                ref_w13, ref_w2 = d13, d2
                err_name = "rel_err"
            for tokens in (1, 7, 129, 1024):
                for limit in (None, 0.5):
                    with self.subTest(ep_rank=ep_rank, tokens=tokens, limit=limit):
                        x, topk_ids, topk_w = _sample_tokens(tokens, num_experts)
                        out = _run(
                            info, x, topk_ids, topk_w, ep_rank, num_experts, limit
                        )
                        ref = _reference(
                            x, ref_w13, ref_w2, topk_ids, topk_w, ep_rank, limit
                        )
                        err = _rel_err(out, ref)
                        self.assertLess(
                            err,
                            threshold,
                            msg=(
                                f"ep_rank={ep_rank} kind={kind} tokens={tokens} "
                                f"limit={limit} {err_name}={err:.4f} exceeds "
                                f"{threshold}"
                            ),
                        )

    def test_fp8_block(self):
        torch.manual_seed(0)
        self._assert_kind("fp8_block")

    def test_mxfp8(self):
        torch.manual_seed(0)
        self._assert_kind("mxfp8")

    def test_fp4_expert(self):
        torch.manual_seed(0)
        self._assert_kind("fp4_expert")

    def test_mxfp4_method(self):
        torch.manual_seed(0)
        self._assert_kind("mxfp4_method")

    def test_fused_moe_layer(self):
        # Full load path: FusedMoE create_weights -> checkpoint copy ->
        # process_weights_after_loading -> layer.forward.
        quantizers = {
            "fp8_block": _quant_block_fp8,
            "mxfp8": _quant_mxfp8,
            "fp4_expert": _quant_mxfp4,
            "mxfp4_method": _quant_mxfp4,
        }
        for kind, quant_config in _layer_quant_configs().items():
            with self.subTest(kind=kind):
                torch.manual_seed(0)
                w13, w2 = _expert_weights()
                q13, s13, d13 = quantizers[kind](w13)
                q2, s2, d2 = quantizers[kind](w2)
                if kind == "fp8_block":
                    d13, d2 = (q13.clone(), s13.clone()), (q2.clone(), s2.clone())
                    for q, s in (d13, d2):
                        requant_fp8_block_weight_ue8m0(q, s)
                    d13, d2 = _deq_block(*d13), _deq_block(*d2)
                with (
                    get_context().override_server_args(model_path="dummy"),
                    get_flags().moe.override(runner_backend=MoeRunnerBackend.HPC_OPS),
                    get_parallel().override(
                        moe_ep_size=1,
                        moe_ep_rank=0,
                        moe_tp_size=1,
                        moe_tp_rank=0,
                        tp_size=1,
                        tp_rank=0,
                    ),
                ):
                    out, ref = self._run_fused_moe_layer(
                        quant_config, kind, (q13, q2, s13, s2), d13, d2
                    )
                err = _rel_err(out, ref)
                self.assertLess(
                    err,
                    _OUT_REL_ERR[kind],
                    msg=f"FusedMoE kind={kind} rel_err={err:.4f}",
                )

    def _run_fused_moe_layer(self, quant_config, kind, checkpoint, d13, d2):
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        limit = 0.5
        layer = FusedMoE(
            num_experts=E_LOCAL,
            hidden_size=HIDDEN,
            intermediate_size=INTER,
            layer_id=0,
            top_k=TOPK,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            swiglu_limit=limit,
            prefix="model.layers.0.mlp.experts",
        ).to(DEV)
        scale = "weight_scale" if kind == "mxfp4_method" else "weight_scale_inv"
        names = ("w13_weight", "w2_weight", f"w13_{scale}", f"w2_{scale}")
        for name, src in zip(names, checkpoint):
            dst = getattr(layer, name).data
            dst.copy_(src.view(dst.dtype))
        for name, param in layer.named_parameters():
            if "bias" in name:
                param.data.zero_()
        layer.quant_method.process_weights_after_loading(layer)
        self.assertIs(layer.w13_weight.dtype, _W13_DTYPE[kind])

        x = (torch.randn(129, HIDDEN, device=DEV) * 2).bfloat16()
        topk_output = select_experts(
            hidden_states=x,
            router_logits=torch.randn(129, E_LOCAL, device=DEV),
            topk_config=TopKConfig(top_k=TOPK, renormalize=True),
        )
        out = layer.forward(x, topk_output)
        ref = _reference(
            x, d13, d2, topk_output.topk_ids, topk_output.topk_weights, 0, limit
        )
        return out, ref

    def test_negative_control_missing_interleave(self):
        # Skip the gate/up interleave; the numeric check must catch it.
        torch.manual_seed(0)
        w13 = (torch.randn(E_LOCAL, 2 * INTER, HIDDEN, device=DEV) * 0.05).bfloat16()
        w2 = (torch.randn(E_LOCAL, HIDDEN, INTER, device=DEV) * 0.05).bfloat16()
        q13, s13, d13 = _quant_mxfp8(w13)
        q2, s2, d2 = _quant_mxfp8(w2)
        bad = HpcOpsMoeQuantInfo(
            w13_weight=q13,
            w2_weight=q2,
            block_quant=True,
            global_num_experts=E_LOCAL,
            w13_weight_scale_inv=to_hpc_sm120_scale_layout(s13),
            w2_weight_scale_inv=to_hpc_sm120_scale_layout(s2),
            sm120_mx=True,
        )
        x = (torch.randn(64, HIDDEN, device=DEV) * 2).bfloat16()
        topk_ids = torch.stack(
            [torch.randperm(E_LOCAL, device=DEV)[:TOPK] for _ in range(64)]
        ).to(torch.int32)
        topk_w = torch.softmax(torch.randn(64, TOPK, device=DEV), -1)
        err = _rel_err(
            _run(bad, x, topk_ids, topk_w, 0, E_LOCAL),
            _reference(x, d13, d2, topk_ids, topk_w, 0),
        )
        self.assertGreater(
            err,
            0.3,
            msg=(
                "negative control (no gate/up interleave) "
                f"rel_err={err:.4f} expected > 0.3"
            ),
        )


if __name__ == "__main__":
    unittest.main()
