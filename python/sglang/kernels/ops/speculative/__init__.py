"""Speculative-decoding kernels.

The kernels live in this package (``sglang.kernels.ops.speculative.<module>``);
import them from there. Their ``KernelSpec`` metadata is registered below for
inventory.
"""

from sglang.kernels.registry import register_kernel
from sglang.kernels.spec import (
    CUDA_ONLY,
    CapabilityRequirement,
    KernelBackend,
    KernelSpec,
)

# (module, public_fn) migrated from speculative/triton_ops.
_TRITON_KERNELS = [
    ("cache_locs", "assign_draft_cache_locs_contiguous_func"),
    ("cache_locs", "assign_extend_cache_locs_func"),
    ("cache_locs", "assign_extend_cache_locs_uniform_func"),
    ("cache_locs", "fill_front_out_cache_loc_func"),
    ("cache_locs", "generate_draft_decode_kv_indices"),
    ("cache_locs", "generate_draft_decode_window_kv_indices"),
    ("dflash", "compute_dflash_correct_drafts_and_bonus"),
    ("dflash", "dflash_commit_block"),
    ("dflash", "dflash_chain_accept_indices"),
    ("dflash_sparse_verify", "pack_shard_topk"),
    ("dflash_sparse_verify", "merge_shard_topk"),
    ("dflash_sparse_verify", "sparse_chain_speculative_sampling"),
    ("eagle", "fill_bonus_tokens"),
    ("eagle", "fill_accept_out_cache_loc"),
    ("gather_spec_extras", "gather_spec_extras"),
    ("multi_layer_eagle", "rotate_input_ids"),
    ("spec_tree", "sgl_build_tree_kernel_efficient_triton"),
    ("spec_tree", "verify_tree_greedy_kernel_triton"),
    ("spec_tree", "build_tree_kernel_efficient_func"),
    ("spec_tree", "verify_tree_greedy_func"),
    ("topk1", "draft_topk1_postprocess"),
    ("uno_tree", "build_uno_tree_proposal"),
    ("ragged_verify_kernels", "pad_verify_lens_to_bucket"),
    ("ragged_verify_kernels", "build_qo_indptr"),
    ("lilicorr", "lilicorr_topk_lse"),
    ("lilicorr", "lilicorr_sample_path"),
    ("reject_sampling", "chain_speculative_sampling_triton"),
    ("target_only_sampling", "tree_speculative_sampling_target_only_triton"),
    ("acceptance_estimator", "predict_acceptance"),
    ("acceptance_estimator", "accumulate_acceptance_counts"),
    ("acceptance_estimator", "refit_acceptance"),
    ("reconstruct_tree", "reconstruct_indices_from_tree_mask_triton"),
    ("reconstruct_tree", "reconstruct_indices_from_tree_mask_func"),
]
for _mod, _fn in _TRITON_KERNELS:
    register_kernel(
        KernelSpec(
            op=f"speculative.{_fn}",
            backend=KernelBackend.TRITON,
            target=f"sglang.kernels.ops.speculative.{_mod}:{_fn}",
        )
    )
del _mod, _fn

register_kernel(
    KernelSpec(
        op="speculative.simulated_accept",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.speculative.simulated_accept:simulated_accept",
        capabilities=CUDA_ONLY,
    )
)
register_kernel(
    KernelSpec(
        op="speculative.dflash_simulated_accept",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.speculative.dflash_simulated_accept:dflash_simulated_accept",
        capabilities=CUDA_ONLY,
    )
)

register_kernel(
    KernelSpec(
        op="speculative.div_argmax",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.speculative.row_argmax:div_argmax",
    )
)
register_kernel(
    KernelSpec(
        op="speculative.pack_verify_mask_into",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.speculative.pack_verify_mask:pack_verify_mask_into",
    )
)
register_kernel(
    KernelSpec(
        op="speculative.top_p_for_top_k_support",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.speculative.top_p_mass:top_p_for_top_k_support",
    )
)

for _fn in (
    "corrector_history_attention",
    "corrector_context_attention",
    "corrector_draw",
):
    register_kernel(
        KernelSpec(
            op=f"speculative.{_fn}",
            backend=KernelBackend.TRITON,
            target=f"sglang.kernels.ops.speculative.domino_corrector:{_fn}",
            capabilities=CUDA_ONLY,
        )
    )
for _fn in (
    "corrector_norm_gemm",
    "corrector_residual",
    "corrector_head_correction",
):
    register_kernel(
        KernelSpec(
            op=f"speculative.{_fn}",
            backend=KernelBackend.TRITON,
            target=f"sglang.kernels.ops.speculative.domino_rollout_fused:{_fn}",
            capabilities=frozenset(
                {CapabilityRequirement.CUDA, CapabilityRequirement.HIP}
            ),
        )
    )
del _fn

# Checked bitwise against the stock tree sampler on SM 10.x only.
register_kernel(
    KernelSpec(
        op="speculative.multi_cta_verify_sampling",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.speculative.multi_cta_verify_sampling:tree_speculative_sampling_target_only",
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(10, 0), max_sm=(10, 9))}
        ),
    )
)

# Exactly SM90: an int8 wgmma kernel launched as a cooperative grid, tuned on
# H100.
register_kernel(
    KernelSpec(
        op="speculative.dspark_markov_walk",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.speculative.dspark.markov_walk:markov_walk",
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(9, 0), max_sm=(9, 0))}
        ),
    )
)
register_kernel(
    KernelSpec(
        op="speculative.markov_fold_step",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.speculative.dspark.markov_sample:markov_fold_step",
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(12, 0), max_sm=(12, 9))}
        ),
    )
)
register_kernel(
    KernelSpec(
        op="speculative.resolve_draft_params_by_slot_triton",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.speculative.dspark.draft_params:resolve_draft_params_by_slot_triton",
    )
)

# SM100 only: multicast push-plane publish (K1), clusters and st.async (K2).
for _fn in ("dflash_local_topk", "dflash_select_walk"):
    register_kernel(
        KernelSpec(
            op=f"speculative.{_fn}",
            backend=KernelBackend.JIT,
            target=f"sglang.kernels.ops.speculative.dflash_select:{_fn}",
            capabilities=frozenset(
                {CapabilityRequirement.cuda(min_sm=(10, 0), max_sm=(10, 3))}
            ),
        )
    )

register_kernel(
    KernelSpec(
        op="speculative.chain_speculative_sampling_target_only_mlu",
        backend=KernelBackend.TORCH,
        target=(
            "sglang.srt.hardware_backend.mlu.speculative.sampling:"
            "chain_speculative_sampling_target_only"
        ),
        capabilities=frozenset({CapabilityRequirement.MLU}),
    )
)

__all__ = []
