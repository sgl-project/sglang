"""FlashInfer v0.7.2's SM100 CP T precompute (``CPDeltaRuleTPrecomputeSm100``) with its math barrier on named
barrier 1 instead of 6 (part of SGLANG_GDN_CP_K9). The stock kernel's CTA (128 threads, 64 registers, 25 KB smem)
uses barrier ids up to 6, so each CTA reserves 7 of the SM's hardware barriers and only 2 CTAs fit per SM (ncu on
VR200: "Block Limit Barriers 2", 25% theoretical occupancy, issue slots 27% busy); on barrier 1 the register / smem /
warp limit (8 CTAs) applies. Only the barrier id changes: outputs are bitwise the stock kernel's. Measured (16K
single sequence, 48 heads): 85.9 -> 56.6 us.

Generated from the v0.7.2 tag by k9/bench/mk_t_occ.py; regenerate rather than edit.
"""

import functools
import hashlib as _hashlib
import math

import cutlass
import cutlass.cute as cute
import torch

from flashinfer.gdn_kernels.blackwell import gdn_cp_prefill as _fi_cp_launch
from flashinfer.gdn_kernels.delta_rule_dsl import delta_rule_cp_sm120 as _fi_cp120

FI_CP120_SHA256 = "76f00777b51a7676bda53cefb4bdd543ace5c40d6cd85587b10d09fd6a9576d9"


def _file_sha256(path: str) -> str:
    with open(path, "rb") as fh:
        return _hashlib.sha256(fh.read()).hexdigest()


if _file_sha256(_fi_cp120.__file__) != FI_CP120_SHA256:
    raise ImportError(f"{_fi_cp120.__file__} is not FlashInfer v0.7.2's")

# The copied kernel resolves delta_rule_cp_sm120's globals.
globals().update({k: v for k, v in vars(_fi_cp120).items() if not (k.startswith("__") and k.endswith("__"))})


class CPDeltaRuleTPrecomputeSm100Occ(_fi_cp_launch.CPDeltaRuleTPrecomputeSm100):
    """``CPDeltaRuleTPrecomputeSm100`` (v0.7.2) with the math barrier on named barrier 1."""

    def __init__(self, dtype=cutlass.Float16, acc_dtype=cutlass.Float32, cu_seqlens_dtype=cutlass.Int64):
        super().__init__(dtype, acc_dtype, cu_seqlens_dtype)
        self.math_barrier_id = 1
        self.manual_cache_key(
            "dtype", "acc_dtype", "cu_seqlens_dtype", "inverse_dtype", "BLK", "D", "math_barrier_id"
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_k: cute.CopyAtom,
        tma_tensor_k: cute.Tensor,
        g_beta: cute.Tensor,
        g_t: cute.Tensor,
        cu_seqlens: cute.Tensor,
        num_k_heads: cutlass.Int32,
        num_sab_heads: cutlass.Int32,
        total_t_blocks: cutlass.Int32,
        num_seqs: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bx, seq_idx, _ = cute.arch.block_idx()
        sab_head_idx = bx % num_sab_heads
        k_head_idx = sab_head_idx * num_k_heads // num_sab_heads
        block_idx_in_seq = bx // num_sab_heads
        seq_start = cu_seqlens[seq_idx]
        seq_len = cutlass.Int32(cu_seqlens[seq_idx + 1] - seq_start)
        num_blocks = chunks_for_len(seq_len, self.BLK)
        if block_idx_in_seq < num_blocks:
            tok_offset = seq_start + block_idx_in_seq * self.BLK
            t_block_idx = varlen_chunk_idx(
                seq_idx, seq_start, block_idx_in_seq, self.BLK
            )
            valid_len = varlen_chunk_valid_len(seq_len, block_idx_in_seq, self.BLK)
            mT = cute.make_tensor(
                g_t.iterator,
                cute.make_ordered_layout(
                    (self.BLK, self.BLK, num_sab_heads, total_t_blocks),
                    order=(0, 1, 2, 3),
                ),
            )
            gT = mT[None, None, sab_head_idx, t_block_idx]

            qkv_smem_layout_atom = warpgroup.make_smem_layout_atom(
                warpgroup.SmemLayoutAtomKind.K_SW128,
                self.dtype,
            )
            k_storage_layout_sd = cute.tile_to_shape(
                qkv_smem_layout_atom, (self.BLK, self.D), order=(0, 1)
            )
            k_storage_layout_ds = cute.select(k_storage_layout_sd, [1, 0])
            kk_layout_atom = cute.make_layout((8, 8), stride=(8, 1))
            kk_layout = cute.tile_to_shape(
                kk_layout_atom, (self.BLK, self.BLK), order=(0, 1)
            )
            beta_layout = cute.make_layout(self.BLK)

            allocator = cutlass.utils.SmemAllocator()
            storage = allocator.allocate(self.shared_storage)
            sK_DS = storage.smem_k.get_tensor(
                k_storage_layout_ds.outer, swizzle=k_storage_layout_ds.inner
            )
            sK_SD = select_tensor_10(sK_DS)
            sKK_inv = storage.smem_kk.get_tensor(kk_layout)
            sBeta = storage.smem_beta.get_tensor(beta_layout)

            load_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
            tma_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 4)
            vector_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32)
            vector_consumer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 128
            )
            k_pipeline = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.k_mbar_ptr.data_ptr(),
                num_stages=1,
                producer_group=load_producer_group,
                consumer_group=tma_consumer_group,
                tx_count=self.tma_load_k_bytes,
                cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            )
            beta_pipeline = pipeline.PipelineAsync.create(
                barrier_storage=storage.beta_mbar_ptr.data_ptr(),
                num_stages=1,
                producer_group=vector_producer_group,
                consumer_group=vector_consumer_group,
            )
            k_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, 1
            )
            beta_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, 1
            )
            k_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, 1
            )
            beta_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, 1
            )
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()

            if warp_idx == 1:
                cpasync.prefetch_descriptor(tma_atom_k)
                self.load_k_tile_tma(
                    tma_atom_k,
                    tma_tensor_k,
                    sK_DS,
                    k_pipeline,
                    k_producer_state,
                    tok_offset,
                    k_head_idx,
                )
            elif warp_idx == 2:
                self.load_beta_tile(
                    g_beta,
                    sBeta,
                    beta_pipeline,
                    beta_producer_state,
                    tok_offset,
                    sab_head_idx,
                    valid_len,
                    num_sab_heads,
                    tidx,
                )

            k_pipeline.consumer_wait(k_consumer_state)
            beta_pipeline.consumer_wait(beta_consumer_state)
            cute.arch.fence_view_async_shared()
            cute.arch.sync_threads()

            kk_tiled_mma = cute.make_tiled_mma(
                warp.MmaF16BF16Op(self.dtype, self.acc_dtype, (16, 8, 16)),
                cute.make_layout((4, 1, 1)),
                permutation_mnk=(self.BLK, self.BLK, self.D),
            )
            kk_thr_mma = kk_tiled_mma.get_slice(tidx)
            ldsm_atom = cute.make_copy_atom(
                warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), self.dtype
            )
            kk_tiled_copy_A = cute.make_tiled_copy_A(ldsm_atom, kk_tiled_mma)
            kk_tiled_copy_B = cute.make_tiled_copy_B(ldsm_atom, kk_tiled_mma)
            kk_thr_copy_A = kk_tiled_copy_A.get_slice(tidx)
            kk_thr_copy_B = kk_tiled_copy_B.get_slice(tidx)
            tKKrA = kk_thr_mma.make_fragment_A(kk_thr_mma.partition_A(sK_SD))
            tKKrB = kk_thr_mma.make_fragment_B(kk_thr_mma.partition_B(sK_SD))
            tKKrA_cv = kk_thr_copy_A.retile(tKKrA)
            tKKrB_cv = kk_thr_copy_B.retile(tKKrB)
            tKKsA = kk_thr_copy_A.partition_S(sK_SD)
            tKKsB = kk_thr_copy_B.partition_S(sK_SD)
            tKKrKK = kk_thr_mma.make_fragment_C(
                kk_thr_mma.partition_shape_C((self.BLK, self.BLK))
            )
            cMkk = cute.make_identity_tensor((self.BLK, self.BLK))
            tKKcMkk = kk_thr_mma.partition_C(cMkk)

            cute.copy(kk_tiled_copy_A, tKKsA, tKKrA_cv)
            cute.copy(kk_tiled_copy_B, tKKsB, tKKrB_cv)
            tKKrKK.fill(self.acc_dtype(0.0))
            cute.gemm(kk_tiled_mma, tKKrKK, tKKrA, tKKrB, tKKrKK)
            k_pipeline.consumer_release(k_consumer_state)

            self.kk_epi(tKKrKK, tKKcMkk, sBeta)
            self.store_ikk_to_smem(tKKrKK, kk_tiled_mma, tidx, sKK_inv, tKKcMkk)
            cute.arch.barrier(barrier_id=self.math_barrier_id, number_of_threads=128)
            CollectiveInverse().run(sKK_inv, self.math_barrier_id)
            cute.arch.barrier(barrier_id=self.math_barrier_id, number_of_threads=128)
            self.store_t_to_gmem(
                sKK_inv,
                sBeta,
                gT,
                valid_len,
                kk_tiled_mma,
                tidx,
            )
            beta_pipeline.consumer_release(beta_consumer_state)


@functools.cache
def _get_t_precompute_kernel_occ(kernel_dtype, cu_seqlens_dtype):
    return CPDeltaRuleTPrecomputeSm100Occ(kernel_dtype, cu_seqlens_dtype=cu_seqlens_dtype)


_installed = False


def install() -> bool:
    """Make FlashInfer's CP launcher build the T precompute kernel above (idempotent)."""
    global _installed
    if not _installed:
        _fi_cp_launch._get_t_precompute_kernel = _get_t_precompute_kernel_occ
        _installed = True
    return True


def t_precompute(k, beta, cu_seqlens, total_seqlen, max_seqlen=None, *, _skip_check=False, _device=None,
                 _stream=None):
    """FlashInfer's cp_delta_rule_t_precompute_dsl_sm100 with the kernel above (for side-by-side benches)."""
    saved = _fi_cp_launch._get_t_precompute_kernel
    _fi_cp_launch._get_t_precompute_kernel = _get_t_precompute_kernel_occ
    try:
        return _fi_cp_launch.cp_delta_rule_t_precompute_dsl_sm100(
            k, beta, cu_seqlens, total_seqlen, max_seqlen=max_seqlen, _skip_check=_skip_check,
            _device=_device, _stream=_stream)
    finally:
        _fi_cp_launch._get_t_precompute_kernel = saved
