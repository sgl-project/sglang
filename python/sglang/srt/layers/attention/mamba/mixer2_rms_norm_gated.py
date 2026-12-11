import os
from typing import Union

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.ops.attention.fla.layernorm_gated import rms_norm_gated
from sglang.srt.distributed.communication_op import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from sglang.srt.layers.dp_attention import (
    attn_tp_all_reduce,
    is_dp_attention_enabled,
)
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.model_loader.weight_utils import sharded_weight_loader
from sglang.srt.runtime_context import get_parallel

_npu_num_vectorcore = None


def _get_npu_num_vectorcore() -> int:
    # Cached at module level so NPUGraph capture never queries device properties.
    global _npu_num_vectorcore
    if _npu_num_vectorcore is None:
        try:
            from sgl_kernel_npu.utils.triton_utils import get_device_properties

            _npu_num_vectorcore = get_device_properties()[1]
        except Exception:
            _npu_num_vectorcore = 40
    return _npu_num_vectorcore


if triton is not None:

    @triton.jit
    def _mamba_sharded_gated_sq_sum_simd_kernel(
        X,
        Z,
        GatedOut,
        SqSums,
        stride_x_row,
        stride_z_row,
        M,
        D,
        GROUP_IDX: tl.constexpr,
        N_GROUPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        core = tl.program_id(0)
        for row in tl.range(core, M, tl.num_programs(0)):
            cols = tl.arange(0, BLOCK_D)
            mask = cols < D
            x_f = tl.load(X + row * stride_x_row + cols, mask=mask, other=0.0).to(
                tl.float32
            )
            z_f = tl.load(Z + row * stride_z_row + cols, mask=mask, other=0.0).to(
                tl.float32
            )
            gx = tl.where(mask, x_f * (z_f * tl.sigmoid(z_f)), 0.0)
            tl.store(GatedOut + row * D + cols, gx, mask=mask)
            sq = tl.sum(gx * gx, axis=0)
            tl.store(SqSums + row * N_GROUPS + GROUP_IDX, sq)

    @triton.jit
    def _mamba_sharded_rms_scale_simd_kernel(
        GatedIn,
        W,
        SqSums,
        Y,
        stride_y_row,
        M,
        D,
        inv_group_size,
        eps,
        GROUP_IDX: tl.constexpr,
        N_GROUPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        core = tl.program_id(0)
        for row in tl.range(core, M, tl.num_programs(0)):
            cols = tl.arange(0, BLOCK_D)
            mask = cols < D
            sq = tl.load(SqSums + row * N_GROUPS + GROUP_IDX)
            rstd = 1.0 / tl.sqrt(sq * inv_group_size + eps)
            gx = tl.load(GatedIn + row * D + cols, mask=mask, other=0.0)
            w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(Y + row * stride_y_row + cols, gx * rstd * w, mask=mask)


class Mixer2RMSNormGated(BaseFusedOp):
    def __init__(
        self,
        full_hidden_size: int,
        full_n_groups: int,
        use_rms_norm: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.use_attn_tp_group = is_dp_attention_enabled()
        if self.use_attn_tp_group:
            self.tp_size = get_parallel().attn_tp_size
            self.tp_rank = get_parallel().attn_tp_rank
        else:
            self.tp_size = get_parallel().tp_size
            self.tp_rank = get_parallel().tp_rank
        self.full_hidden_size = full_hidden_size
        self.group_size = full_hidden_size // full_n_groups
        self.per_rank_hidden_size = full_hidden_size // self.tp_size
        self.n_groups = full_hidden_size // self.group_size

        self.variance_epsilon = eps
        self.use_rms_norm = use_rms_norm
        if self.use_rms_norm:
            # Register norm weight only if we're actually applying RMSNorm
            self.weight = torch.nn.Parameter(torch.ones(self.per_rank_hidden_size))
            set_weight_attrs(
                self.weight,
                {
                    "weight_loader": sharded_weight_loader(
                        0, parallel_group="attn_tp" if self.use_attn_tp_group else "tp"
                    )
                },
            )
        else:
            # Avoid checkpoint mismatch by skipping unused parameter
            self.register_parameter("weight", None)
        assert self.full_hidden_size % self.tp_size == 0, (
            "Tensor parallel world size must divide hidden size."
        )

    def forward_native(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
    ):
        # Three tensor-parallel cases:
        #   1. n_groups is 1
        #      In this case we parallelize along the reduction dim.
        #      Each rank computes a local sum of squares followed by AllReduce
        #   2. tp_size divides n_groups
        #      Each rank only reduces within its local group(s).
        #      No collective ops necessary.
        #   3. The general case can be pretty complicated so we AllGather
        #      the input and then redundantly compute the RMSNorm.
        input_dtype = x.dtype
        x = x * torch.nn.functional.silu(gate.to(torch.float32))
        if not self.use_rms_norm:
            return x.to(input_dtype)

        if self.n_groups == 1:
            if self.tp_size > 1:
                # Compute local sum and then reduce to obtain global sum
                local_sums = x.pow(2).sum(dim=-1, keepdim=True)
                if self.use_attn_tp_group:
                    global_sums = attn_tp_all_reduce(local_sums)
                else:
                    global_sums = tensor_model_parallel_all_reduce(local_sums)
                # Calculate the variance
                count = self.tp_size * x.shape[-1]
                variance = global_sums / count

            else:
                variance = x.pow(2).mean(-1, keepdim=True)
            x = x * torch.rsqrt(variance + self.variance_epsilon)
        else:
            if self.tp_size > self.n_groups and self.tp_size % self.n_groups == 0:
                # Each original group is replicated across multiple TP ranks.
                rep_factor = self.tp_size // self.n_groups
                group_idx = self.tp_rank // rep_factor
                *prefix_dims, _ = x.shape
                sq_sums = x.new_zeros((*prefix_dims, self.n_groups), dtype=torch.float32)
                sq_sums[..., group_idx] = x.pow(2).sum(dim=-1)
                if self.use_attn_tp_group:
                    sq_sums = attn_tp_all_reduce(sq_sums)
                else:
                    sq_sums = tensor_model_parallel_all_reduce(sq_sums)
                variance = sq_sums[..., group_idx : group_idx + 1] / self.group_size
                x = x * torch.rsqrt(variance + self.variance_epsilon)
                return self.weight * x.to(input_dtype)

            redundant_tp: bool = self.n_groups % self.tp_size != 0
            if redundant_tp:
                # To handle the general case, redundantly apply the variance
                if self.use_attn_tp_group:
                    parts = [torch.empty_like(x) for _ in range(self.tp_size)]
                    get_parallel().attn_tp_group.all_gather(x, output_tensor_list=parts)
                    x = torch.cat(parts, dim=-1)
                else:
                    x = tensor_model_parallel_all_gather(x, -1)

            *prefix_dims, hidden_dim = x.shape
            group_count = hidden_dim // self.group_size
            x_grouped = x.view(*prefix_dims, group_count, self.group_size)
            variance = x_grouped.pow(2).mean(-1, keepdim=True)
            x_grouped = x_grouped * torch.rsqrt(variance + self.variance_epsilon)
            x = x_grouped.view(*prefix_dims, hidden_dim)

            if redundant_tp:
                start = self.per_rank_hidden_size * self.tp_rank
                end = start + self.per_rank_hidden_size
                x = x[..., start:end]

        return self.weight * x.to(input_dtype)

    def forward_cuda(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        input_dtype = x.dtype
        if not self.use_rms_norm:
            # Keep gate in float32 for numerical stability during silu
            return x * torch.nn.functional.silu(gate.to(torch.float32)).to(input_dtype)

        if (self.n_groups % self.tp_size) != 0:
            return self.forward_native(x, gate)

        return rms_norm_gated(
            x=x,
            weight=self.weight.data,
            bias=None,
            z=gate,
            eps=self.variance_epsilon,
            group_size=self.group_size,
            norm_before_gate=False,
            is_rms_norm=True,
        )

    def forward_npu(self, x: torch.Tensor, gate: torch.Tensor):
        if (
            os.environ.get("SGLANG_NPU_FUSED_MAMBA_NORM", "1") != "1"
            or not self.use_rms_norm
        ):
            return self.forward_native(x, gate)

        orig_shape = x.shape
        hidden_dim = orig_shape[-1]
        M = x.numel() // hidden_dim
        if M == 0:
            return self.forward_native(x, gate)

        if self.n_groups % self.tp_size == 0 and self.group_size <= 8192:
            # layer_norm_fwd_npu hardcodes BLOCK_M=48, which overflows the
            # 910B3 UB for group_size >= 1024; the SIMD variant must be used.
            try:
                from sgl_kernel_npu.fla.layernorm_gated import layer_norm_fwd_npu_simd
            except ImportError:
                return self.forward_native(x, gate)
            x_2d = x.contiguous().view(M, hidden_dim)
            gate_2d = gate.contiguous().view(M, hidden_dim)
            w = (
                self.weight
                if self.weight.is_contiguous()
                else self.weight.contiguous()
            )
            res = layer_norm_fwd_npu_simd(
                x_2d,
                w,
                None,
                self.variance_epsilon,
                z=gate_2d,
                group_size=self.group_size,
                norm_before_gate=False,
                is_rms_norm=True,
            )
            out = res[0] if isinstance(res, tuple) else res
            return out.view(orig_shape)

        if (
            self.tp_size > self.n_groups
            and self.tp_size % self.n_groups == 0
            and hidden_dim <= 8192
            and triton is not None
            and x.device.type == "npu"
        ):
            rep_factor = self.tp_size // self.n_groups
            group_idx = self.tp_rank // rep_factor
            x_2d = x.contiguous().view(M, hidden_dim)
            gate_2d = gate.contiguous().view(M, hidden_dim)
            w = (
                self.weight
                if self.weight.is_contiguous()
                else self.weight.contiguous()
            )
            gated_buf = torch.empty(
                (M, hidden_dim), dtype=torch.float32, device=x.device
            )
            sq_sums = x.new_zeros(
                (*orig_shape[:-1], self.n_groups), dtype=torch.float32
            )
            sq_sums_2d = sq_sums.view(M, self.n_groups)
            block_d = triton.next_power_of_2(hidden_dim)
            grid = (max(1, min(M, _get_npu_num_vectorcore())),)
            _mamba_sharded_gated_sq_sum_simd_kernel[grid](
                x_2d,
                gate_2d,
                gated_buf,
                sq_sums_2d,
                x_2d.stride(0),
                gate_2d.stride(0),
                M,
                hidden_dim,
                GROUP_IDX=group_idx,
                N_GROUPS=self.n_groups,
                BLOCK_D=block_d,
            )
            if self.use_attn_tp_group:
                sq_sums = attn_tp_all_reduce(sq_sums)
            else:
                sq_sums = tensor_model_parallel_all_reduce(sq_sums)
            sq_sums_2d = sq_sums.contiguous().view(M, self.n_groups)
            out_2d = torch.empty_like(x_2d)
            _mamba_sharded_rms_scale_simd_kernel[grid](
                gated_buf,
                w,
                sq_sums_2d,
                out_2d,
                out_2d.stride(0),
                M,
                hidden_dim,
                1.0 / self.group_size,
                self.variance_epsilon,
                GROUP_IDX=group_idx,
                N_GROUPS=self.n_groups,
                BLOCK_D=block_d,
            )
            return out_2d.view(orig_shape)

        return self.forward_native(x, gate)
