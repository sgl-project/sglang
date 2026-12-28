"""FlashInfer's CuTe DSL TGV BF16 GEMM with an epilogue that pushes each output row into
its owner rank's reduce-scatter slot, instead of storing the output.

The slots are the Lamport push plane of ``sgl_kernel/distributed/communicator.cuh``: a
zero 32-bit word marks an empty slot, so the push sends 0x00008000 (BF16 -0.0, +0.0) in
its place, and bit 0 of the epoch word's high half picks the phase. FlashInfer's own
``peer_store`` epilogue follows the same protocol but stores every row to every rank.

Only ``epilog_warp`` is replaced, and it runs FlashInfer's epilogue for everything up to
the store, so the pushed rows are the GEMM's output bit for bit. ``epilog_warp`` and the
operands ``kernel`` hands it are FlashInfer internals, so a FlashInfer bump must recompile
this kernel; test/registered/unit/kernels/test_cutedsl_bf16_gemm_push_args.py does, without
a GPU.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from flashinfer.gemm.kernels.tgv_gemm_cute_ext import TgvGemmCuteExtKernel

_EPILOG_THREADS = 128


def _asm(ret, args, text, cons):
    return llvm.inline_asm(
        ret,
        args,
        text,
        cons,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _load_phase(epoch_addr, *, loc=None, ip=None):
    # Bit 0 of the high 32-bit half of the int64 epoch word.
    return cutlass.Int32(
        _asm(
            cutlass.Int32.mlir_type,
            [epoch_addr.ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 e; ld.volatile.global.u32 e, [$1+4]; and.b32 $0, e, 1; }",
            "=r,l",
        )
    )


@dsl_user_op
def _push_pack(saddr, gaddr, *, loc=None, ip=None):
    # 16 B from shared memory to an owner rank's slot, each word of 0 as 0x00008000.
    _asm(
        None,
        [saddr.ir_value(loc=loc, ip=ip), gaddr.ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 a, b, c, d; .reg .pred p;"
        " ld.shared.v4.b32 {a, b, c, d}, [$0];"
        " setp.eq.b32 p, a, 0; selp.b32 a, 0x00008000, a, p;"
        " setp.eq.b32 p, b, 0; selp.b32 b, 0x00008000, b, p;"
        " setp.eq.b32 p, c, 0; selp.b32 c, 0x00008000, c, p;"
        " setp.eq.b32 p, d, 0; selp.b32 d, 0x00008000, d, p;"
        " st.relaxed.sys.global.v4.b32 [$1], {a, b, c, d}; }",
        "r,l",
    )


class TgvRowPushKernel(TgvGemmCuteExtKernel):
    """Launched like the stock kernel, with ``peer_args``:

    - ``owner_bases``: int64 [world], this rank's phase-0 slot in each owner's workspace;
    - ``epoch_addr``: the int64 epoch word;
    - ``phase_stride``: bytes between a slot's phase 0 and phase 1;
    - ``shard_rows``: output rows per owner.

    The kernel's axes are swapped: its N is the output's rows and its M the features. Row
    ``r`` goes to owner ``r // shard_rows`` at ``owner_bases[owner] + phase * phase_stride +
    (r % shard_rows) * features * 2``. ``c`` only gives the output's shape; it is not
    written. The kernel never commits the phase or clears a slot; the receive does.
    """

    def __init__(self, *, cta_m: int, cta_n: int, **config):
        if config.get("has_bias"):
            raise ValueError("the row push takes no bias")
        if cta_m % 8:
            raise ValueError(f"the row push sends 8-feature packs; cta_m={cta_m}")
        # With a peer_store, FlashInfer's kernel() hands the epilogue its operands and the
        # B loader releases the dependents only after its own grid-dependency wait. Only
        # the replaced epilogue would read the value.
        super().__init__(cta_m=cta_m, cta_n=cta_n, peer_store="row_push", **config)
        if cta_n > self.cta_k:
            raise ValueError(f"the tile must fit one A stage; cta_n={cta_n}")
        self._stock = TgvGemmCuteExtKernel(cta_m=cta_m, cta_n=cta_n, **config)

    def __repr__(self) -> str:
        return f"{super().__repr__()}_row_push"

    @cute.experimental.jit
    def epilog_warp(
        self,
        bar_tma_epilog,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        gBias_tile: cute.Tensor,
        epi_tid: cutlass.Int32,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        peer_store_operands=None,
    ):
        sA, mC, m_idx, n_idx, peer_args = peer_store_operands
        owner_bases, epoch_addr, phase_stride, shard_rows = peer_args
        # The stock epilogue stores the BF16 tile to shared memory, [row][feature], in A's
        # first stage: the epilogue starts after the last MMA has read A.
        tile = cute.make_tensor(
            cute.recast_ptr(sA.iterator, dtype=c_dtype),
            cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
        )
        self._stock.epilog_warp(
            bar_tma_epilog,
            bar_mma_epilog,
            bar_tmem_alloc,
            tmem_base_ptr,
            acc_layout,
            tile,
            gBias_tile,
            epi_tid,
            c_dtype,
            d_layout,
        )
        cute.arch.barrier(barrier_id=1, number_of_threads=_EPILOG_THREADS)
        # The MMA barrier orders this load after the B loader's grid-dependency wait, so
        # after every earlier commit of the phase.
        phase_base = cutlass.Int64(_load_phase(epoch_addr)) * phase_stride

        row_packs = cute.size(mC, mode=[0]) // 8
        rows = cute.size(mC, mode=[1])
        row_bytes = cutlass.Int64(row_packs) * cutlass.Int64(16)
        tile_addr = tile.iterator.toint()
        tile_packs = self.cta_m // 8
        n_packs = self.cta_n * tile_packs
        for it in cutlass.range_constexpr(
            (n_packs + _EPILOG_THREADS - 1) // _EPILOG_THREADS
        ):
            pack = it * _EPILOG_THREADS + epi_tid
            tile_row = pack // tile_packs
            tile_pack = pack % tile_packs
            row = n_idx * self.cta_n + tile_row
            row_pack = m_idx * tile_packs + tile_pack
            # A cluster can round the grid up past the output on both axes.
            if pack < n_packs:
                if row < rows:
                    if row_pack < row_packs:
                        owner = row // shard_rows
                        _push_pack(
                            tile_addr + pack * 16,
                            owner_bases[owner]
                            + phase_base
                            + cutlass.Int64(row - owner * shard_rows) * row_bytes
                            + cutlass.Int64(row_pack) * cutlass.Int64(16),
                        )
