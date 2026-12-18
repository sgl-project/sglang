"""AMD Quark ``real_quantized`` exports of Inkling-2 on ROCm gfx950: the layout read from
config.json, the FP8 attention glue, and the routed experts (MXFP4 on aiter, UINT4 on
the split-K expert GEMM) on the packed tensors in checkpoint layout."""

import logging
import re
from functools import partialmethod

import torch
from torch import nn

from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90
from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
from sglang.srt.layers import linear
from sglang.srt.layers.quantization.inkling2 import Inkling2QuantConfig
from sglang.srt.layers.quantization.quark.quark import QuarkLinearMethod
from sglang.srt.layers.quantization.quark.schemes import QuarkW8A8Fp8
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.models.inkling_common.inkling2_moe import Inkling2Experts, RoutedOutput
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import assert_pkg_version, is_gfx95_supported

logger = logging.getLogger(__name__)

# Shard order follows the merged qkvr rows: k, v, q, r, gate, sinks. AttnFP8 splits the
# module: q, k, v, gate in FP8, r and sinks in BF16.
FP8_QKVR_PROJECTIONS = ("wk_dv", "wv_dv", "wq_du", "gate_attn")
BF16_QKVR_PROJECTIONS = ("wr_du", "attn_sink_proj")


class Inkling2Fp8Qkvr(torch.nn.ModuleDict):
    """AttnFP8 qkvr: an FP8 linear for q, k, v and gate and a BF16 one for r and sinks.
    The outputs are joined back in merged order: the prologue kernels read q, k, v and r
    with one row stride.
    Called like MergedColumnParallelLinear: forward(x) -> (out, None)."""

    # Inkling2Attention reads qkvr.bias; Inkling-2-Mini has none.
    bias = None

    def __init__(self, input_size, output_sizes, *, quant_config, prefix, **kwargs):
        super().__init__(
            {
                "fp8": linear.MergedColumnParallelLinear(
                    input_size,
                    [*output_sizes[:3], output_sizes[4]],
                    quant_config=quant_config,
                    prefix=f"{prefix}.fp8",
                    **kwargs,
                ),
                "bf16": linear.MergedColumnParallelLinear(
                    input_size,
                    [output_sizes[3], *output_sizes[5:]],
                    prefix=f"{prefix}.bf16",
                    **kwargs,
                ),
            }
        )
        self.qkv = sum(self["fp8"].output_partition_sizes[:3])
        self.r = self["bf16"].output_partition_sizes[0]

    def forward(self, x):
        fp8, bf16 = self["fp8"](x)[0], self["bf16"](x)[0]
        qkv, r = self.qkv, self.r
        out = torch.cat([fp8[:, :qkv], bf16[:, :r], fp8[:, qkv:], bf16[:, r:]], -1)
        return out, None


def _is_mx(quark_config, weight, activation, dtypes):
    """Quark's MXFP4 check (1x32 blocks, E8M0 scales, static weights, dynamic
    activations) for MX specs of other element dtypes, ``dtypes`` = (weight, input)."""
    if ((weight or {}).get("dtype"), (activation or {}).get("dtype")) != dtypes:
        return False
    return quark_config._is_mx_fp4(
        {**weight, "dtype": "fp4"}, {**activation, "dtype": "fp4"}
    )


class Inkling2QuarkLayout(Inkling2QuantConfig):
    """Expert format and FP8 attention of a Quark export, read from config.json; not a
    registered method."""

    def __init__(self, quark_config):
        # No parameter groups: the MXFP8 experts of some layers are named below.
        super().__init__({"model": {"parameter_groups": []}})
        # FP32 logits like the native release; the base class default is BF16.
        self.unembed_output_dtype = torch.float32
        config = quark_config.quant_config
        weight = config["global_quant_config"]["weight"]
        activation = config["global_quant_config"].get("input_tensors")
        dtype = weight["dtype"]
        if (
            not quark_config.is_prequantized
            or dtype not in ("uint4", "fp4")
            or (dtype == "uint4" and quark_config.pack_method != "reorder")
        ):
            raise ValueError(
                "Inkling2 serves prequantized Quark exports with uint4 (pack_method "
                f"reorder) or fp4 experts, got {dtype!r} (online requantization is "
                "not supported)"
            )
        # the kernels fix the activation side: aiter runs MXFP4 (1x32, E8M0) activations,
        # or MXFP8 E4M3 ones in the same blocks (W4A8); the UINT4 GEMM takes BF16 ones
        a8 = dtype == "fp4" and _is_mx(
            quark_config, weight, activation, ("fp4", "fp8_e4m3")
        )
        if dtype == "fp4" and not (a8 or quark_config._is_mx_fp4(weight, activation)):
            raise ValueError(
                "Inkling2 fp4 experts are served as W4A4 MXFP4 or W4A8 MXFP4-MXFP8 (fp4 "
                "per_group 32 E8M0 weights, dynamic fp4 or fp8_e4m3 per_group 32 E8M0 "
                f"activations); the export has weight={weight!r}, "
                f"input_tensors={activation!r}"
            )
        if dtype == "uint4" and activation is not None:
            raise ValueError(
                "Inkling2 uint4 experts are served as W4A16 (no activation "
                f"quantization); the export has input_tensors={activation!r}"
            )
        self.expert_format = (
            "uint4_awq" if dtype == "uint4" else "mxfp4_a8" if a8 else "mxfp4"
        )
        # all five FP8 attention linears carry the same spec
        self.attention_fp8 = config["layer_quant_config"].get(
            "model.llm.layers.*.attn.wq_du"
        )
        # an fp4 export may keep the native release's MXFP8 experts in some layers, one
        # layer_quant_config entry each; Inkling2MoE builds Inkling2Experts for them
        mxfp8_layers = []
        for name, spec in config["layer_quant_config"].items():
            if not name.endswith(".mlp.experts"):
                continue
            layer = re.fullmatch(r"model\.llm\.layers\.(\d+)\.mlp\.experts", name)
            mxfp8 = ("fp8_e4m3", "fp8_e4m3")
            if not (
                layer
                and dtype == "fp4"
                and _is_mx(
                    quark_config, spec.get("weight"), spec.get("input_tensors"), mxfp8
                )
            ):
                raise ValueError(
                    "Inkling2 Quark exports may give the experts of a layer the MXFP8 "
                    "spec (fp8_e4m3 per_group 32 E8M0 weights and dynamic activations) "
                    f"next to fp4 experts only; the export has {name}: {spec!r}"
                )
            mxfp8_layers.append(int(layer[1]))
            self.mxfp8_weights |= {f"{name}.w13_weight", f"{name}.w2_weight"}
        logger.info(
            "Inkling2 Quark experts: format=%s kernel=%s attention=%s",
            self.expert_format,
            {
                "mxfp4": "aiter.fused_moe",
                "mxfp4_a8": "aiter.fused_moe(quant_dtype_a=fp8,gate_mode=interleave)",
            }.get(self.expert_format, experts_hip.__name__),
            "fp8" if self.attention_fp8 else "bf16",
        )
        if mxfp8_layers:
            logger.info(
                "Inkling2 Quark experts: format=mxfp8 layers=%s kernel=%s",
                ",".join(map(str, sorted(mxfp8_layers))),
                experts_hip.__name__,
            )

    def experts_class(self, config, num_experts, checkpoint_prefix, quant_config):
        """Called by Inkling2MoE in place of a class: the native Inkling2Experts for the
        MXFP8 experts of a layer, Inkling2QuarkExperts for the others."""
        native = checkpoint_prefix + "w13_weight" in self.mxfp8_weights
        cls = Inkling2Experts if native else Inkling2QuarkExperts
        return cls(config, num_experts, checkpoint_prefix, quant_config)

    def attention_slot(self, name, projection, index):
        """(name, shard id) of a qkvr projection. With AttnFP8, q, k, v and gate go to
        the FP8 module and r and sinks to the BF16 one, each numbered from 0."""
        if self.attention_fp8 is None:
            return name, index
        fp8 = projection in FP8_QKVR_PROJECTIONS
        order = FP8_QKVR_PROJECTIONS if fp8 else BF16_QKVR_PROJECTIONS
        module = ".kvqr.fp8." if fp8 else ".kvqr.bf16."
        return name.replace(".kvqr.", module), order.index(projection)

    def expected_shards(self, param_name, default):
        """The shards ``load_weights`` must have seen for a packed parameter."""
        if ".kvqr.fp8." in param_name:
            return set(range(len(FP8_QKVR_PROJECTIONS)))
        if param_name.endswith(".kvqr.bf16.weight"):
            return set(range(len(BF16_QKVR_PROJECTIONS)))
        return default

    def get_quant_method(self, layer, prefix):
        """AttnFP8: Quark's W8A8 FP8 method of the q/k/v/gate module and wo_ud."""
        layer.scheme = QuarkW8A8Fp8(
            self.attention_fp8["weight"], self.attention_fp8["input_tensors"]
        )
        return QuarkLinearMethod(self)


class Inkling2QuarkExperts(nn.Module):
    """Routed experts on the packed tensors of a Quark export, in checkpoint layout. A
    sibling of Inkling2Experts, not a subclass, so native code that takes uint8 weights
    for NVFP4 never sees the MXFP4 ones."""

    def __init__(self, config, num_experts, checkpoint_prefix, quant_config):
        super().__init__()
        parallel = get_parallel()
        if parallel.moe_tp_size != 1:
            raise ValueError(
                "Quark MXFP4/UINT4 experts need expert parallelism: omit --ep-size "
                "(Inkling defaults EP to TP), pass --ep-size equal to --tp, or use "
                "--tp 1"
            )
        if (
            quant_config.expert_format != "uint4_awq"
            and get_exec().deterministic.enable_deterministic_inference
        ):
            # aiter's fused_moe accumulates the expert outputs with atomic adds, so the
            # order, and the rounding, differ from run to run
            raise ValueError(
                "--enable-deterministic-inference is not supported with MXFP4 Inkling-2 "
                "Quark experts (aiter accumulates them with atomic adds); serve the "
                "UINT4-AWQ export or drop the flag"
            )
        self.ep_rank, self.ep_size = parallel.moe_ep_rank, parallel.moe_ep_size
        self.expert_format = quant_config.expert_format
        self.num_global_experts = num_experts
        self.num_local_experts = e = num_experts // self.ep_size
        h, i, group = (
            config.hidden_size,
            config.intermediate_size,
            experts_hip.UINT4_GROUP,
        )
        # name -> (shape, dtype) in checkpoint layout; zero points keep their checkpoint
        # names, load_weights renames only *_weight_scale
        if self.expert_format != "uint4_awq":
            specs = {
                "w13_weight": ((e, 2 * i, h // 2), torch.uint8),
                "w13_scale": ((e, 2 * i, h // 32), torch.uint8),
                "w2_weight": ((e, h, i // 2), torch.uint8),
                "w2_scale": ((e, h, i // 32), torch.uint8),
            }
        else:
            specs = {
                "w13_weight": ((e, h, 2 * i // 8), torch.int32),
                "w13_scale": ((e, h // group, 2 * i), torch.float32),
                "w13_weight_zero_point": ((e, h // group, 2 * i // 8), torch.int32),
                "w2_weight": ((e, i, h // 8), torch.int32),
                "w2_scale": ((e, i // group, h), torch.float32),
                "w2_weight_zero_point": ((e, i // group, h // 8), torch.int32),
            }
        for name, (shape, dtype) in specs.items():
            param = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
            self.register_parameter(name, param)
            set_weight_attrs(param, {"weight_loader": self._load_shard})
        self.gate_cap, self.up_cap = config.mlp_gate_softcap, config.mlp_up_softcap
        self.output_sizes = {"w13": 2 * i, "w2": h}
        # Inkling2MoE's SM120 low-M route is for the native NVFP4/MXFP8 experts
        self.native_sm120 = False
        # identity src2dst of the decode epilogue (decode rows are far below 1 << 17)
        self.register_buffer(
            "_identity", torch.arange(1 << 17, dtype=torch.int32), persistent=False
        )

    # The native loader without a TP dimension: copies this rank's experts in place, as
    # CUDA graphs hold the parameter addresses.
    _load_shard = partialmethod(Inkling2Experts._load_shard, dim=None)

    def finalize_load(self) -> None:
        """MXFP4: checkpoint layout -> aiter's A4W4 layout, in place: gate/up
        de-interleaved (the export has even rows = gate, odd = up), E8M0 scales and
        weights shuffled. CPU/meta weights, used by tests, are left alone. W4A8: the
        layout of aiter's A8W4 kernels, gate and up interleaved again in tiles."""
        if self.expert_format == "uint4_awq" or not self.w13_weight.is_cuda:
            return
        if not is_gfx95_supported():
            raise ValueError(
                "Inkling2 MXFP4 experts need the FP4 matrix instructions of gfx950 "
                "(MI350X/MI355X); on this GPU serve the UINT4-AWQ export"
            )
        if self.expert_format == "mxfp4_a8":
            assert_pkg_version(
                "amd-aiter",
                "0.1.31",
                "MXFP4-MXFP8 (W4A8) Inkling-2 experts need it: in older aiter the first "
                "GEMM of the FP8 x FP4 MoE corrupts some rows at 256-1024 tokens "
                "(ROCm/aiter#8550)",
            )
        from aiter.ops.shuffle import (
            shuffle_scale_a16w4,
            shuffle_weight,
            shuffle_weight_a16w4,
        )
        from aiter.utility.fp4_utils import e8m0_shuffle

        rows = torch.arange(self.w13_weight.shape[1], device=self.w13_weight.device)
        rows = torch.cat((rows[0::2], rows[1::2]))
        for name, weight, scale in (
            ("w13", self.w13_weight.data[:, rows], self.w13_scale.data[:, rows]),
            ("w2", self.w2_weight.data, self.w2_scale.data),
        ):
            experts_count, n, k = scale.shape
            if self.expert_format == "mxfp4_a8":
                # aiter's FP8 x FP4 MoE kernels read w13 with gate and up interleaved
                scale = shuffle_scale_a16w4(
                    scale.reshape(experts_count * n, k), experts_count, name == "w13"
                )
                getattr(self, f"{name}_scale").data = scale.view(experts_count, n, -1)
                getattr(self, f"{name}_weight").data = shuffle_weight_a16w4(
                    weight, 16, name == "w13"
                )
                continue
            scale = e8m0_shuffle(scale.reshape(experts_count * n, k).contiguous())
            getattr(self, f"{name}_scale").data = scale.view(experts_count, n, -1)
            getattr(self, f"{name}_weight").data = shuffle_weight(
                weight.contiguous(), (16, 16)
            )
        if self.ep_size > 1:
            # aiter takes a global-sized mask of the experts this rank owns
            start = self.ep_rank * self.num_local_experts
            self.expert_mask = torch.zeros(
                self.num_global_experts, dtype=torch.int32, device=rows.device
            )
            self.expert_mask[start : start + self.num_local_experts] = 1

    def finish_forward(self, sums, combine, out_dtype):
        """All-reduces the FP32 per-token sums over the EP group. Returns the combined
        output, or for combine=False a RoutedOutput for the decode epilogue."""
        if self.ep_size > 1:
            # In FP32; the native HIP path reduces BF16 partials at prefill.
            sums = get_parallel().moe_ep_group.all_reduce(sums)
        if combine:
            return sums.to(out_dtype)
        return RoutedOutput(sums, self._identity[: sums.shape[0]], 1)

    def uses_hip_path(self) -> bool:
        return False

    def mega_local_input_rows(self, tokens: int) -> None:
        return None

    def forward(self, x, weights, ids, combine=True):
        """``weights, ids`` were routed from the unquantized ``x`` by ``Inkling2MoE``."""
        if self.expert_format != "uint4_awq":
            return self._forward_mxfp4(x, weights, ids, combine)
        return self._forward_uint4(x, weights, ids, combine)

    def _forward_mxfp4(self, x, weights, ids, combine):
        """aiter's fused_moe: SiTU v2 with the Inkling softcaps, MXFP4 activations (per
        1x32, E8M0) for both GEMMs, route weights applied after w2, as in Quark's order.
        W4A8: MXFP8 E4M3 activations in the same blocks, on the gate/up-interleaved
        layout."""
        from aiter import ActivationType, QuantType, dtypes
        from aiter.fused_moe import fused_moe
        from aiter.ops.flydsl.moe_common import GateMode

        a8 = self.expert_format == "mxfp4_a8"

        # the shuffle flag selects aiter's preshuffled kernel family; .view drops attributes
        w13 = self.w13_weight.view(dtypes.fp4x2)
        w2 = self.w2_weight.view(dtypes.fp4x2)
        w13.is_shuffled = w2.is_shuffled = True
        out = fused_moe(
            x,
            w13,
            w2,
            weights,
            ids,
            expert_mask=getattr(self, "expert_mask", None),
            activation=ActivationType.Situv2,
            quant_type=QuantType.per_1x32,
            w1_scale=self.w13_scale,
            w2_scale=self.w2_scale,
            dtype=x.dtype,
            beta=self.gate_cap,
            linear_beta=self.up_cap,
            quant_dtype_a=dtypes.fp8 if a8 else dtypes.fp4x2,
            gate_mode=(GateMode.INTERLEAVE if a8 else GateMode.SEPARATED).value,
        )
        return self.finish_forward(out.float(), combine, x.dtype)

    def _forward_uint4(self, x, weights, ids, combine):
        """The split-K expert GEMM with zero points on the AutoAWQ tensors, with the
        rounding points of the BF16 expert path: GEMM1's partials are summed in split
        order and rounded to BF16, the capped SwiGLU times the route weight is formed in
        FP32 and rounded once, GEMM2's partials are rounded to BF16 the same way and each
        token sums its rows in FP32 in top-k order."""
        top_k = ids.shape[1]
        num_local, num_global = self.num_local_experts, self.num_global_experts
        start = self.ep_rank * num_local
        flat, gammas = ids.flatten(), weights.flatten()
        rows = flat.numel()
        # both GEMMs take the same block height: the config table keys on rows
        block_m = experts_hip.uint4_config(rows, num_global).bm
        route = experts_hip.route(
            flat, start, num_local, num_global, gammas, block_m=block_m
        )
        acc = experts_hip.expert_gemm(
            x.contiguous(),
            self.w13_weight,
            self.w13_scale,
            route,
            self.output_sizes["w13"],
            top_k,
            torch.bfloat16,
            rows,
            num_experts=num_global,
            zero_point=self.w13_weight_zero_point,
        )
        hidden = experts_hip.swiglu_bf16(
            acc, flat, gammas, start, num_local, (self.gate_cap, self.up_cap)
        )
        down = experts_hip.expert_gemm(
            hidden,
            self.w2_weight,
            self.w2_scale,
            route,
            self.output_sizes["w2"],
            1,
            torch.bfloat16,
            rows,
            num_experts=num_global,
            zero_point=self.w2_weight_zero_point,
        )
        sums = marlin_sm90.source_partial(
            down, flat, (None, None, None), start, num_local, top_k, round_bf16=True
        )
        return self.finish_forward(sums, combine, x.dtype)
