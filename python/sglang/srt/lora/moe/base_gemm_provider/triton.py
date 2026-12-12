"""Triton BF16 and FP8 GEMMs over raw pair rows."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from sglang.srt.lora.moe.base_gemm_provider.base import (
    MoeBaseProviderContract,
    admit_weight_layout,
    stage_buffers,
)
from sglang.srt.lora.moe.base_gemm_provider.pair_row_domain import (
    PairRowDomainProvider,
    PairRowState,
)
from sglang.srt.lora.moe.quant_info import (
    MoeLoraBf16QuantInfo,
    MoeLoraFp8ChannelQuantInfo,
    MoeLoraFp8QuantInfo,
    MoeLoraFp8TensorQuantInfo,
    StandardLayoutQuantInfo,
)
from sglang.srt.lora.workspace import MoeStageGroup, MoeStageSpec

if TYPE_CHECKING:
    from sglang.srt.lora.workspace import LoraWorkspace


_QUANT_GROUP = 128


class TritonRowState(PairRowState, kw_only=True):
    topk_ids: torch.Tensor  # [num_tokens, top_k] borrowed
    config: dict
    down_config: dict
    workspace: LoraWorkspace | None  # borrowed
    # FP8 down-GEMM input and group scales, and whether the activation wrote them.
    act_quant: tuple[torch.Tensor, torch.Tensor] | None = None
    act_quant_ready: bool = False


class _TritonPairProvider(PairRowDomainProvider):
    _config_dtype_tag: str | None = None
    _config_block_shape: list[int] | None = None
    _config_per_channel_quant: bool = False

    def __init__(self, quant_info: StandardLayoutQuantInfo):
        super().__init__(
            quant_info,
            gate_up_slices=admit_weight_layout(quant_info),
            device=quant_info.w2_weight.device,
        )
        self._configs: dict[int, tuple[dict, dict]] = {}

    def _config_for(self, num_tokens: int, top_k: int) -> tuple[dict, dict]:
        cached = self._configs.get(num_tokens)
        if cached is not None:
            return cached
        from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import (
            try_get_optimal_moe_config,
        )

        config, (down_config, _max_block_m) = try_get_optimal_moe_config(
            tuple(self.quant_info.w13_weight.shape),
            tuple(self.quant_info.w2_weight.shape),
            top_k,
            self._config_dtype_tag,
            num_tokens,
            return_down_config=True,
            block_shape=self._config_block_shape,
            per_channel_quant=self._config_per_channel_quant,
        )
        # Both GEMMs share a sort; upstream makes their BLOCK_SIZE_M equal.
        resolved = (dict(config), dict(down_config or config))
        for stage_config in resolved:
            # Classic Triton kernels do not accept the TMA launcher's flag.
            stage_config.pop("USE_TMA", None)
            if self._config_block_shape is not None:
                # One dot tile must not span independently scaled K groups.
                stage_config["BLOCK_SIZE_K"] = min(
                    stage_config["BLOCK_SIZE_K"], self._config_block_shape[1]
                )
        self._configs[num_tokens] = resolved
        return resolved

    def prepare(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        top_k: int,
        workspace=None,
    ) -> TritonRowState:
        config, down_config = self._config_for(hidden_states.shape[0], top_k)
        return TritonRowState(
            **self._sorted_rows(
                hidden_states, topk_ids, top_k, int(config["BLOCK_SIZE_M"]), workspace
            ),
            topk_ids=topk_ids,
            config=config,
            down_config=down_config,
            workspace=workspace,
        )

    def _invoke(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        out: torch.Tensor,
        row_state: TritonRowState,
        *,
        top_k: int,
        config: dict,
        b_scale: torch.Tensor | None = None,
        a_scale: torch.Tensor | None = None,
    ) -> None:
        import triton.language as tl

        from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
            invoke_fused_moe_kernel,
        )

        invoke_fused_moe_kernel(
            a,
            b,
            None,
            out,
            a_scale,
            b_scale,
            None,
            self._unused_topk_weights,
            row_state.topk_ids,
            row_state.sorted_token_ids,
            row_state.expert_ids,
            row_state.num_tokens_post_padded,
            False,
            top_k,
            config,
            compute_type=tl.bfloat16,
            use_fp8_w8a8=b_scale is not None,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=self._config_per_channel_quant,
            block_shape=self._config_block_shape,
        )


class TritonBf16PairProvider(_TritonPairProvider):
    contract = MoeBaseProviderContract(
        key="triton_bf16_contiguous", quant_info_cls=MoeLoraBf16QuantInfo
    )

    def gateup(self, row_state: TritonRowState, out: torch.Tensor) -> None:
        # GEMM1 gathers token row pair_id // top_k.
        self._invoke(
            row_state.hidden_states,
            self.quant_info.w13_weight,
            out,
            row_state,
            top_k=row_state.top_k,
            config=row_state.config,
        )

    def down(
        self,
        row_state: TritonRowState,
        act_out: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        self._invoke(
            act_out,
            self.quant_info.w2_weight,
            out,
            row_state,
            top_k=1,
            config=row_state.down_config,
        )


class _TritonFp8Provider(_TritonPairProvider):
    _config_dtype_tag = "fp8_w8a8"

    def gateup(self, row_state: TritonRowState, out: torch.Tensor) -> None:
        self._invoke(
            row_state.hidden_states,
            self.quant_info.w13_weight,
            out,
            row_state,
            top_k=row_state.top_k,
            config=row_state.config,
            b_scale=self.quant_info.w13_scale,
        )

    def down(
        self,
        row_state: TritonRowState,
        act_out: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        a, a_scale = act_out, None
        if row_state.act_quant_ready:
            a, a_scale = row_state.act_quant
        self._invoke(
            a,
            self.quant_info.w2_weight,
            out,
            row_state,
            top_k=1,
            config=row_state.down_config,
            b_scale=self.quant_info.w2_scale,
            a_scale=a_scale,
        )


class TritonFp8PairProvider(_TritonFp8Provider):
    contract = MoeBaseProviderContract(
        key="triton_fp8_contiguous", quant_info_cls=MoeLoraFp8QuantInfo
    )
    routes_beside_base = True

    # The quant info admits only 128 x 128 blocks.
    _config_block_shape = [128, 128]

    def stage_specs(
        self, lead: tuple[int, ...], *, fused_act: bool
    ) -> tuple[MoeStageSpec, ...]:
        """The FP8 down input and its group scales, which only the unfused
        activation writes."""
        if fused_act:
            return ()
        width = self.intermediate_size
        return (
            MoeStageSpec(
                group=MoeStageGroup.ACT,
                name="act:quant_rows",
                shape=(*lead, width),
                dtype=torch.float8_e4m3fn,
            ),
            MoeStageSpec(
                group=MoeStageGroup.ACT,
                name="act:quant_scales",
                shape=(*lead, width // _QUANT_GROUP),
                dtype=torch.float32,
            ),
        )

    def _act_quant_target(
        self,
        row_state: TritonRowState,
        *,
        fused_config: Mapping[str, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int] | None:
        if fused_config is not None:
            return None
        row_state.act_quant = tuple(
            stage_buffers(
                row_state.workspace,
                self.stage_specs(self.act_out_shape(row_state)[:-1], fused_act=False),
                row_state.pair_to_row.device,
            )
        )
        return (*row_state.act_quant, _QUANT_GROUP)


class TritonFp8ChannelPairProvider(_TritonFp8Provider):
    contract = MoeBaseProviderContract(
        key="triton_fp8_channel_contiguous", quant_info_cls=MoeLoraFp8ChannelQuantInfo
    )

    _config_per_channel_quant = True


def _routed_rows_scale(rows: torch.Tensor, pair_to_row: torch.Tensor) -> torch.Tensor:
    """Exclude unwritten rows (pair_to_row == -1) from the dynamic FP8 scale."""
    row_amax = torch.linalg.vector_norm(rows, float("inf"), dim=1, dtype=torch.float32)
    amax = torch.where(pair_to_row >= 0, row_amax, 0.0).amax()
    return (amax.clamp(min=1e-12) / torch.finfo(torch.float8_e4m3fn).max).reshape(1)


class TritonFp8TensorPairProvider(_TritonFp8Provider):
    contract = MoeBaseProviderContract(
        key="triton_fp8_tensor_contiguous", quant_info_cls=MoeLoraFp8TensorQuantInfo
    )

    def gateup(self, row_state: TritonRowState, out: torch.Tensor) -> None:
        self._invoke(
            row_state.hidden_states,
            self.quant_info.w13_weight,
            out,
            row_state,
            top_k=row_state.top_k,
            config=row_state.config,
            b_scale=self.quant_info.w13_scale,
            a_scale=self.quant_info.w13_input_scale,
        )

    def down(
        self,
        row_state: TritonRowState,
        act_out: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        a_scale = self.quant_info.w2_input_scale
        if a_scale is None:
            a_scale = _routed_rows_scale(act_out, row_state.pair_to_row)
        self._invoke(
            act_out,
            self.quant_info.w2_weight,
            out,
            row_state,
            top_k=1,
            config=row_state.down_config,
            b_scale=self.quant_info.w2_scale,
            a_scale=a_scale,
        )
