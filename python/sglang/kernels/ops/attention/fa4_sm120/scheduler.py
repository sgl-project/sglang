# Copyright (c) 2026, SGLang Team.
"""Schedulers owned by the SGLang SM120 FA4 implementation."""

from dataclasses import dataclass
from typing import Tuple

import cutlass
import cutlass.cute as cute
from cutlass import Int32
from quack.cute_dsl_utils import ParamsBase

from sglang.kernels.ops.attention.flash_attn.cute_legacy.tile_scheduler import (
    SchedulingMode,
    TileSchedulerArguments,
    WorkTileInfo,
)


class Sm120UniformBatchScheduler:
    """Map uniform varlen batches without the generic prefix-sum walk.

    SM120 paged decode uses one equally sized query segment per request. Its
    compile-time dispatch proves that invariant before selecting this scheduler,
    so each CTA can recover ``(block, head, batch)`` arithmetically.
    """

    @dataclass
    class Params(ParamsBase):
        num_head: Int32
        num_batch: Int32
        total_q: Int32
        num_splits: Int32
        tile_shape_mn: cutlass.Constexpr[Tuple[int, int]]
        is_split_kv: cutlass.Constexpr[bool] = False

        @staticmethod
        @cute.jit
        def create(
            args: TileSchedulerArguments, *, loc=None, ip=None
        ) -> "Sm120UniformBatchScheduler.Params":
            assert args.cluster_shape_mn == (
                1,
                1,
            ), "SM120 uniform-batch scheduling requires a 1x1 cluster"
            return Sm120UniformBatchScheduler.Params(
                num_head=args.num_head,
                num_batch=args.num_batch,
                total_q=args.total_q,
                num_splits=args.num_splits,
                tile_shape_mn=args.tile_shape_mn,
                is_split_kv=args.is_split_kv,
            )

    def __init__(
        self,
        params: Params,
        tile_idx: Int32,
        split_idx: Int32,
        *,
        loc=None,
        ip=None,
    ):
        self.params = params
        self._tile_idx = tile_idx
        self._split_idx = split_idx
        self._is_first_block = True
        self._loc = loc
        self._ip = ip

    @staticmethod
    def to_underlying_arguments(
        args: TileSchedulerArguments,
        *,
        scheduling_mode: SchedulingMode = SchedulingMode.STATIC,
        loc=None,
        ip=None,
    ) -> Params:
        assert scheduling_mode == SchedulingMode.STATIC, (
            f"SM120 uniform-batch scheduler only supports STATIC, got {scheduling_mode!r}"
        )
        return Sm120UniformBatchScheduler.Params.create(args, loc=loc, ip=ip)

    @staticmethod
    @cute.jit
    def create(
        params: Params, clc=None, *, loc=None, ip=None
    ) -> "Sm120UniformBatchScheduler":
        tile_idx, split_idx, _ = cute.arch.block_idx()
        return Sm120UniformBatchScheduler(params, tile_idx, split_idx, loc=loc, ip=ip)

    @staticmethod
    @cute.jit
    def get_grid_shape(
        params: Params, *, loc=None, ip=None
    ) -> Tuple[Int32, Int32, Int32]:
        rows_per_batch = params.total_q // params.num_batch
        num_m_blocks = cute.ceil_div(rows_per_batch, params.tile_shape_mn[0])
        return (
            num_m_blocks * params.num_head * params.num_batch,
            params.num_splits,
            Int32(1),
        )

    @cute.jit
    def get_current_work(self, *, loc=None, ip=None) -> WorkTileInfo:
        params = self.params
        rows_per_batch = params.total_q // params.num_batch
        num_m_blocks = cute.ceil_div(rows_per_batch, params.tile_shape_mn[0])
        mh_blocks_per_batch = num_m_blocks * params.num_head
        batch_idx = self._tile_idx // mh_blocks_per_batch
        mh_block = self._tile_idx - batch_idx * mh_blocks_per_batch
        block = mh_block // params.num_head
        head_idx = mh_block - block * params.num_head
        split_idx = (
            self._split_idx if cutlass.const_expr(params.is_split_kv) else Int32(0)
        )
        return WorkTileInfo(
            (Int32(block), Int32(head_idx), Int32(batch_idx), split_idx),
            self._is_first_block,
        )

    def initial_work_tile_info(self, *, loc=None, ip=None) -> WorkTileInfo:
        return self.get_current_work(loc=loc, ip=ip)

    def prefetch_next_work(self, *, loc=None, ip=None):
        pass

    def advance_to_next_work(self, *, loc=None, ip=None) -> WorkTileInfo:
        self._is_first_block = False
        return self.get_current_work(loc=loc, ip=ip)

    def producer_tail(self, *, loc=None, ip=None):
        pass

    def __extract_mlir_values__(self):
        values, self._values_pos = [], []
        for obj in (self.params, self._tile_idx, self._split_idx):
            obj_values = cutlass.extract_mlir_values(obj)
            values += obj_values
            self._values_pos.append(len(obj_values))
        return values

    def __new_from_mlir_values__(self, values):
        objects = []
        for obj, n_items in zip(
            (self.params, self._tile_idx, self._split_idx), self._values_pos
        ):
            objects.append(cutlass.new_from_mlir_values(obj, values[:n_items]))
            values = values[n_items:]
        return Sm120UniformBatchScheduler(*objects, loc=self._loc)


@dataclass
class CompactTileScheduler(ParamsBase):
    """Consume one pre-planned (row, head, split, begin, end) tile per CTA."""

    row: Int32
    head: Int32
    split: Int32
    begin: Int32
    end: Int32
    valid: cutlass.Boolean

    @staticmethod
    @cute.jit
    def create(tasks: cute.Tensor, total: cute.Tensor):
        t, _, _ = cute.arch.block_idx()
        valid = t < total[0]
        row, head, split = Int32(0), Int32(0), Int32(0)
        begin, end = Int32(0), Int32(0)
        if valid:
            row, head, split = tasks[t, 0], tasks[t, 1], tasks[t, 2]
            begin, end = tasks[t, 4], tasks[t, 5]
        return CompactTileScheduler(row, head, split, begin, end, valid)

    def initial_work_tile_info(self):
        return WorkTileInfo((Int32(0), self.head, self.row, self.split), self.valid)

    def advance_to_next_work(self):
        pass

    def get_current_work(self):
        # One planned tile per CTA for both the loader and the MMA group.
        return WorkTileInfo(
            (Int32(0), self.head, self.row, self.split), cutlass.Boolean(False)
        )

    def prefetch_next_work(self):
        pass
