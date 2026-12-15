"""Speculative-decoding kernels.

The kernels live in this package (``sglang.kernels.ops.speculative.<module>``);
import them from there. Their ``KernelSpec`` metadata is registered below for
inventory.
"""

from sglang.kernels.registry import _register_op, register_kernel
from sglang.kernels.spec import (
    CUDA_ONLY,
    CUDA_SM10X,
    CUDA_SM12X,
    CUDA_SM90_ONLY,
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
    _register_op(f"speculative.{_fn}", KernelBackend.TRITON, module=_mod)
del _mod, _fn

_register_op(
    "speculative.simulated_accept", KernelBackend.TRITON, capabilities=CUDA_ONLY
)
_register_op(
    "speculative.dflash_simulated_accept", KernelBackend.JIT, capabilities=CUDA_ONLY
)
_register_op("speculative.div_argmax", KernelBackend.TRITON, module="row_argmax")
_register_op(
    "speculative.pack_verify_mask_into", KernelBackend.TRITON, module="pack_verify_mask"
)
_register_op(
    "speculative.top_p_for_top_k_support", KernelBackend.TRITON, module="top_p_mass"
)

for _fn in (
    "corrector_history_attention",
    "corrector_context_attention",
    "corrector_draw",
):
    _register_op(
        f"speculative.{_fn}",
        KernelBackend.TRITON,
        module="domino_corrector",
        capabilities=CUDA_ONLY,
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
        capabilities=CUDA_SM10X,
    )
)

# Exactly SM90: an int8 wgmma kernel launched as a cooperative grid, tuned on
# H100.
register_kernel(
    KernelSpec(
        op="speculative.dspark_markov_walk",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.speculative.dspark.markov_walk:markov_walk",
        capabilities=CUDA_SM90_ONLY,
    )
)
_register_op(
    "speculative.markov_fold_step",
    KernelBackend.TRITON,
    module="dspark.markov_sample",
    capabilities=CUDA_SM12X,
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
    _register_op(
        f"speculative.{_fn}",
        KernelBackend.JIT,
        module="dflash_select",
        capabilities=frozenset(
            {CapabilityRequirement.cuda(min_sm=(10, 0), max_sm=(10, 3))}
        ),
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
