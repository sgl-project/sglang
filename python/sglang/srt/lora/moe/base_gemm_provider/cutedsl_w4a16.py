"""NVFP4 weights with BF16 activations (W4A16) on FlashInfer's SM100 CuTe DSL grouped
GEMM: one launch per stage, with its fused activation and finalize switched off."""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.srt.lora.moe.base_gemm_provider.base import (
    MoeBaseProvider,
    MoeBaseProviderContract,
    admit_weight_layout,
    expected_rows_per_expert,
    prepare_buffer,
)
from sglang.srt.lora.moe.quant_info import MoeLoraNvFp4A16QuantInfo

if TYPE_CHECKING:
    from sglang.srt.lora.workspace import LoraWorkspace

# FlashInfer's GEMM tactic: ((output tile, row tile, K tile), cluster shape, raster).
GemmTactic = tuple[tuple[int, int, int], tuple[int, int], bool]

_K_TILE = 256
# Rungs of (expected rows per expert up to, row tile, output tile, cluster shape); the
# last rung takes the rest. Both stages of a forward share the row tile. GB300 sweeps
# on FlashInfer 0.7.8 (256 experts, 3072 x {1024,512,256} and 128 experts, 2048 x 768)
# favor 32-row tiles through 12 expected rows/expert and 64-row tiles through 56 under
# both skewed and uniform routing; 192-row tiles remain slower and are omitted.
_TILE_LADDER: tuple[tuple[int | None, int, int, tuple[int, int]], ...] = (
    (1, 8, 128, (1, 1)),
    (4, 16, 128, (1, 1)),
    (12, 32, 256, (2, 1)),
    (56, 64, 256, (2, 1)),
    (None, 128, 256, (2, 1)),
)


def tactic_for(expected_m: int) -> GemmTactic:
    for max_rows, row_tile, out_tile, cluster in _TILE_LADDER:
        if max_rows is None or expected_m <= max_rows:
            return (out_tile, row_tile, _K_TILE), cluster, True
    raise AssertionError("the tile ladder ends with an unbounded rung")


class W4A16RowState(msgspec.Struct, kw_only=True):
    hidden_states: torch.Tensor  # [tokens, hidden] bf16, borrowed for the gather
    pair_to_row: torch.Tensor  # [num_pairs] int32 row of each pair, -1 when dropped
    row_to_pair: torch.Tensor  # [rows] int32, written for live rows only
    tile_expert: torch.Tensor  # [rows / row tile] int32 expert of each live tile
    tile_row_end: torch.Tensor  # [rows / row tile] int32 end of each tile's live rows
    num_tiles: torch.Tensor  # [1] int32 live tiles; the GEMMs read it on device
    rows: int  # capacity for any routing of the pairs; 0 skips the launches
    top_k: int
    tactic: GemmTactic


class CuteDslNvFp4W4A16Provider(MoeBaseProvider):
    """Rows follow FlashInfer's moe_sort: sorted by expert, padded to the row tile."""

    contract = MoeBaseProviderContract(
        key="cutedsl_w4a16_nvfp4", quant_info_cls=MoeLoraNvFp4A16QuantInfo
    )
    derived_base_weights = "packed block-scale atoms"

    def __init__(self, quant_info: MoeLoraNvFp4A16QuantInfo):
        device = quant_info.w13_weight.device
        capability = torch.cuda.get_device_capability(device)
        if capability[0] != 10:
            raise NotImplementedError(
                "the W4A16 CuTe DSL grouped GEMM runs on SM100; this device is "
                f"sm{capability[0]}{capability[1]}. Use --moe-runner-backend lora_marlin."
            )
        from flashinfer.cute_dsl.utils import get_max_active_clusters
        from flashinfer.fused_moe.cute_dsl.blackwell.moe_w4a16 import (
            _run_grouped_gemm,
            _uses_dynamic_scheduler,
        )
        from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_tiles, moe_sort
        from flashinfer.tllm_enums import (
            DEFAULT_SWIGLU_ALPHA,
            DEFAULT_SWIGLU_BETA,
            DEFAULT_SWIGLU_LIMIT,
        )

        self.quant_info = quant_info
        self._gate_up_slices = admit_weight_layout(quant_info)
        self._get_max_num_tiles = get_max_num_tiles
        self._moe_sort = moe_sort
        self._run_grouped_gemm = _run_grouped_gemm
        self._uses_dynamic_scheduler = _uses_dynamic_scheduler
        self._max_active_clusters = {
            cluster: get_max_active_clusters(cluster[0] * cluster[1], device)
            for _, _, _, cluster in _TILE_LADDER
        }
        self._stage_kwargs = dict(
            num_local_experts=quant_info.num_local_experts,
            activation_type=None,
            swiglu_alpha=DEFAULT_SWIGLU_ALPHA,
            swiglu_beta=DEFAULT_SWIGLU_BETA,
            swiglu_limit=DEFAULT_SWIGLU_LIMIT,
            situ_beta=None,
            situ_linear_beta=None,
            use_fused_finalize=False,
            token_final_scales=None,
            # The neighbouring launches are Triton kernels that do not wait on PDL.
            enable_pdl=False,
            # Only names the gate/up row interleave of the fused activation.
            swap_ab=False,
        )
        # FP4 pairs may load as int8; the kernel takes packed uint8 storage.
        self._w13 = quant_info.w13_weight.view(torch.uint8)
        self._w2 = quant_info.w2_weight.view(torch.uint8)
        self._sf_w13, self._sf_w2 = quant_info.packed_scales
        self._alpha13 = quant_info.w13_global_scale.to(device, torch.float32)
        self._alpha2 = quant_info.w2_global_scale.to(device, torch.float32)
        self._admit_tactics()
        # The gate/up input gather is compiled for quant_info.top_k; pre-compile
        # every ladder tactic here so graph capture never hits JIT compilation.
        for _, row_tile, out_tile, cluster in _TILE_LADDER:
            self._warm(((out_tile, row_tile, _K_TILE), cluster, True))

    def _admit_tactics(self) -> None:
        import cutlass
        from flashinfer.fused_moe.cute_dsl.blackwell.moe_w4a16_kernel import (
            Sm100W4A16GroupedGemmKernel,
        )

        experts = self.quant_info.num_local_experts
        for stage, weight in (("gate/up", self._w13), ("down", self._w2)):
            for _, row_tile, out_tile, cluster in _TILE_LADDER:
                if not Sm100W4A16GroupedGemmKernel.can_implement(
                    mnkl=(weight.shape[1], row_tile, weight.shape[2] * 2, experts),
                    a_dtype=cutlass.Float4E2M1FN,
                    b_dtype=cutlass.BFloat16,
                    c_dtype=cutlass.BFloat16,
                    a_major="k",
                    b_major="k",
                    c_major="m",
                    mma_tiler=(out_tile, row_tile, _K_TILE),
                    cluster_shape_mn=cluster,
                    use_2cta_instrs=out_tile == 256,
                ):
                    raise NotImplementedError(
                        f"the W4A16 CuTe DSL grouped GEMM cannot run the {stage} "
                        f"stage [{weight.shape[1]}, {weight.shape[2] * 2}] with "
                        f"{row_tile}-row tiles. Use --moe-runner-backend lora_marlin."
                    )

    def _warm(self, tactic: GemmTactic) -> None:
        """Compile both stages and load their modules with zero-tile launches. FlashInfer
        runs multi-wave launches on its dynamic tile scheduler, a separate kernel, so each
        stage also compiles that one where this tactic can reach it."""
        device = self._w13.device
        row_tile = tactic[0][1]
        zeros = torch.zeros((row_tile,), dtype=torch.int32, device=device)
        state = W4A16RowState(
            hidden_states=torch.zeros(
                (1, self.hidden_size), dtype=torch.bfloat16, device=device
            ),
            pair_to_row=zeros,
            row_to_pair=zeros,
            tile_expert=zeros[:1],
            tile_row_end=zeros[:1],
            num_tiles=zeros[:1],
            rows=row_tile,
            top_k=self.quant_info.top_k,
            tactic=tactic,
        )
        gateup = torch.empty(
            self.gateup_out_shape(state), dtype=torch.bfloat16, device=device
        )
        act = torch.zeros(
            self.act_out_shape(state), dtype=torch.bfloat16, device=device
        )
        down = torch.empty(
            self.down_out_shape(state), dtype=torch.bfloat16, device=device
        )
        stages = (
            (self._w13, self._sf_w13, self._alpha13, state.hidden_states, gateup, True),
            (self._w2, self._sf_w2, self._alpha2, act, down, False),
        )
        for weight, scales, alpha, rows_in, out, gather in stages:
            for dynamic in (False, True):
                if dynamic and not self._reaches_dynamic_scheduler(weight, tactic):
                    continue
                self._launch(
                    state,
                    weight,
                    scales,
                    alpha,
                    rows_in,
                    out,
                    gather=gather,
                    use_dynamic_scheduler=dynamic,
                )
        torch.cuda.synchronize(device)

    def _use_dynamic_scheduler(
        self,
        weight: torch.Tensor,
        rows: int,
        num_tokens: int,
        tactic: GemmTactic,
    ) -> bool:
        """Match FlashInfer's launch_w4a16_moe policy, including num_tokens <= 4 for down."""
        return self._uses_dynamic_scheduler(
            m=int(weight.shape[1]),
            n=rows,
            k=int(weight.shape[2]) * 2,
            num_tokens=num_tokens,
            tactic=tactic,
            max_active_clusters=self._max_active_clusters[tactic[1]],
        )

    def _reaches_dynamic_scheduler(
        self, weight: torch.Tensor, tactic: GemmTactic
    ) -> bool:
        """Whether FlashInfer picks its dynamic scheduler for this stage at the largest
        batch the tactic serves; the choice only turns on as batches grow."""
        local_experts, top_k = (
            self.quant_info.num_local_experts,
            self.quant_info.top_k,
        )
        row_tile = tactic[0][1]
        max_rows = next(rung[0] for rung in _TILE_LADDER if rung[1] == row_tile)
        # The most global tokens whose expected rows per expert stay on this rung;
        # capacity still bounds worst-case routing onto the local shard.
        tokens = (
            max_rows * self.quant_info.num_experts // top_k
            if max_rows is not None
            else 1 << 20
        )
        tiles = self._get_max_num_tiles(tokens, top_k, local_experts, row_tile)
        return self._use_dynamic_scheduler(weight, tiles * row_tile, tokens, tactic)

    def _tiling(self, num_tokens: int, top_k: int) -> tuple[GemmTactic, int]:
        """The tactic and its tile capacity for any routing of the pairs."""
        local_experts = self.quant_info.num_local_experts
        # StandardDispatcher masks remote EP experts to -1 while keeping global
        # num_tokens, so each local expert expects num_tokens * top_k / E_global rows.
        # Capacity still uses local_experts for worst-case local routing.
        tactic = tactic_for(
            expected_rows_per_expert(num_tokens * top_k, self.quant_info.num_experts)
        )
        return tactic, self._get_max_num_tiles(
            num_tokens, top_k, local_experts, tactic[0][1]
        )

    def stage_rows(self, num_tokens: int, top_k: int) -> tuple[int, ...]:
        tactic, tiles = self._tiling(num_tokens, top_k)
        return (tiles * tactic[0][1],)

    def prepare(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        top_k: int,
        workspace: LoraWorkspace | None = None,
    ) -> W4A16RowState:
        num_tokens = int(hidden_states.shape[0])
        num_pairs = topk_ids.numel()
        experts = self.quant_info.num_local_experts
        tactic, tiles = self._tiling(num_tokens, top_k)
        row_tile = tactic[0][1]
        rows = tiles * row_tile
        device = hidden_states.device

        def buffer(name: str, shape: tuple[int, ...], **kwargs) -> torch.Tensor:
            return prepare_buffer(
                workspace,
                f"w4a16:t{row_tile}:{name}",
                shape,
                dtype=kwargs.pop("dtype", torch.int32),
                device=device,
                **kwargs,
            )

        state = W4A16RowState(
            hidden_states=hidden_states,
            pair_to_row=buffer("pair_to_row", (num_pairs,)),
            row_to_pair=buffer("row_to_pair", (rows,)),
            tile_expert=buffer("tile_expert", (tiles,)),
            tile_row_end=buffer("tile_row_end", (tiles,)),
            num_tiles=buffer("num_tiles", (1,)),
            rows=rows,
            top_k=top_k,
            tactic=tactic,
        )
        if rows == 0:
            return state
        if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous():
            raise ValueError("the W4A16 gate/up GEMM gathers contiguous BF16 rows")
        self._moe_sort(
            topk_ids,
            # The sort reads its weights argument and uses none of the values.
            buffer(
                "unread_weights",
                (num_tokens, top_k),
                dtype=torch.float32,
                zero_on_first_allocation=True,
            ),
            num_experts=experts,
            top_k=top_k,
            local_expert_offset=0,
            num_local_experts=experts,
            tile_tokens_dim=row_tile,
            enable_pdl=False,
            out_tile_idx_to_expert_idx=state.tile_expert,
            out_tile_idx_to_mn_limit=state.tile_row_end,
            out_expanded_idx_to_permuted_idx=state.pair_to_row.view(num_tokens, top_k),
            out_permuted_idx_to_expanded_idx=state.row_to_pair,
            out_total_num_padded_tokens=buffer("padded_rows", (1,)),
            out_num_non_exiting_tiles=state.num_tiles,
        )
        return state

    def _launch(
        self,
        row_state: W4A16RowState,
        weight: torch.Tensor,
        scales: torch.Tensor,
        alpha: torch.Tensor,
        rows_in: torch.Tensor,
        out: torch.Tensor,
        *,
        gather: bool,
        use_dynamic_scheduler: bool | None = None,
    ) -> None:
        if row_state.rows == 0:
            return
        if use_dynamic_scheduler is None:
            use_dynamic_scheduler = self._use_dynamic_scheduler(
                weight,
                row_state.rows,
                int(row_state.hidden_states.shape[0]),
                row_state.tactic,
            )
        self._run_grouped_gemm(
            weight=weight,
            weight_sf=scales,
            activations=rows_in,
            tile_idx_to_expert_idx=row_state.tile_expert,
            tile_idx_to_mn_limit=row_state.tile_row_end,
            num_non_exiting_tiles=row_state.num_tiles,
            alpha=alpha,
            output=out,
            permuted_idx_to_expanded_idx=row_state.row_to_pair if gather else None,
            tactic=row_state.tactic,
            gather_input=gather,
            gather_top_k=row_state.top_k if gather else 1,
            use_dynamic_scheduler=use_dynamic_scheduler,
            max_active_clusters=self._max_active_clusters[row_state.tactic[1]],
            **self._stage_kwargs,
        )

    def gateup(self, row_state: W4A16RowState, out: torch.Tensor) -> None:
        """The kernel gathers each row's token itself: no row fill, no input copy."""
        self._launch(
            row_state,
            self._w13,
            self._sf_w13,
            self._alpha13,
            row_state.hidden_states,
            out,
            gather=True,
        )

    def down(
        self, row_state: W4A16RowState, act_out: torch.Tensor, out: torch.Tensor
    ) -> None:
        self._launch(
            row_state,
            self._w2,
            self._sf_w2,
            self._alpha2,
            act_out,
            out,
            gather=False,
        )

    def gateup_out_shape(self, row_state: W4A16RowState) -> tuple[int, ...]:
        return (row_state.rows, self.gate_up_slices * self.intermediate_size)

    def act_out_shape(self, row_state: W4A16RowState) -> tuple[int, ...]:
        return (row_state.rows, self.intermediate_size)

    def down_out_shape(self, row_state: W4A16RowState) -> tuple[int, ...]:
        return (row_state.rows, self.hidden_size)
