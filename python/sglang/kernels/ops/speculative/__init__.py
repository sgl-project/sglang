"""Speculative-decoding kernels.

The kernels live in this package (``sglang.kernels.ops.speculative.<module>``);
import them from there. Their ``KernelSpec`` metadata is registered below for
inventory.
"""

from sglang.kernels import spec
from sglang.kernels.registry import register_op
from sglang.kernels.spec import KernelBackend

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
    ("gather_spec_extras", "gather_seq_lens_and_bonus"),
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
    register_op(f"speculative.{_fn}", KernelBackend.TRITON, module=_mod)
del _mod, _fn

register_op("speculative.simulated_accept", KernelBackend.TRITON, spec.CUDA_ONLY)
register_op("speculative.dflash_simulated_accept", KernelBackend.JIT, spec.CUDA_ONLY)
register_op("speculative.div_argmax", KernelBackend.TRITON, module="row_argmax")
register_op(
    "speculative.pack_verify_mask_into", KernelBackend.TRITON, module="pack_verify_mask"
)
register_op(
    "speculative.top_p_for_top_k_support", KernelBackend.TRITON, module="top_p_mass"
)

for _mod, _fn, _caps in (
    ("dmtp", "dmtp_sample_scatter", spec.CUDA_ONLY),
    ("dmtp", "dmtp_fill_tokens", spec.CUDA_ONLY),
    ("dmtp", "dmtp_prepare_embeds", spec.CUDA_ONLY),
    ("domino_corrector", "corrector_history_attention", spec.CUDA_ONLY),
    ("domino_corrector", "corrector_context_attention", spec.CUDA_ONLY),
    ("domino_corrector", "corrector_draw", spec.CUDA_ONLY),
    ("domino_rollout_fused", "corrector_norm_gemm", spec.CUDA_OR_HIP),
    ("domino_rollout_fused", "corrector_residual", spec.CUDA_OR_HIP),
    ("domino_rollout_fused", "corrector_head_correction", spec.CUDA_OR_HIP),
):
    register_op(f"speculative.{_fn}", KernelBackend.TRITON, _caps, module=_mod)
del _mod, _fn, _caps

# Checked bitwise against the stock tree sampler on SM 10.x only.
register_op(
    "speculative.multi_cta_verify_sampling",
    KernelBackend.JIT,
    spec.CUDA_SM10X,
    target="sglang.kernels.ops.speculative.multi_cta_verify_sampling:tree_speculative_sampling_target_only",
)

# Exactly SM90: an int8 wgmma kernel launched as a cooperative grid, tuned on
# H100.
register_op(
    "speculative.dspark_markov_walk",
    KernelBackend.JIT,
    spec.CUDA_SM90_ONLY,
    target="sglang.kernels.ops.speculative.dspark.markov_walk:markov_walk",
)
register_op(
    "speculative.markov_fold_step",
    KernelBackend.TRITON,
    spec.CUDA_SM12X,
    module="dspark.markov_sample",
)
register_op(
    "speculative.resolve_draft_params_by_slot_triton",
    KernelBackend.TRITON,
    module="dspark.draft_params",
)

# SM100 only: multicast push-plane publish (K1), clusters and st.async (K2).
for _fn in ("dflash_local_topk", "dflash_select_walk"):
    register_op(
        f"speculative.{_fn}",
        KernelBackend.JIT,
        module="dflash_select",
        capabilities=spec.CUDA_SM100_TO_SM103,
    )

# MLA DSpark draft attention: fused QKV RoPE, k_pe broadcast and V zero-pad.
for _fn in ("fused_dspark_mla_qkv_rope_pad", "fused_dspark_mla_context_kv"):
    register_op(
        f"speculative.{_fn}",
        KernelBackend.TRITON,
        spec.CUDA_ONLY,
        module="dspark_mla_qkv_rope_pad",
    )
del _fn

register_op(
    "speculative.plan_dfly_inputs",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="dfly",
)

for _fn in (
    "bispec_top2_logits_summary",
    "bispec_filter_tree_walk",
    "bispec_filter_tree_walk_stoch",
):
    register_op(
        f"speculative.{_fn}",
        KernelBackend.TRITON,
        spec.CUDA_ONLY,
        module="bispec_tree_walk",
    )
del _fn

for _fn in ("compute_prefix_mass", "prepend_pending_tree"):
    register_op(
        f"speculative.{_fn}",
        KernelBackend.TORCH,
        module="bispec_tree_walk",
    )
del _fn

_CUDA_SM80_PLUS = frozenset({spec.CapabilityRequirement.cuda(min_sm=(8, 0))})
for _op, _method in (
    ("bispec_spec_fp8_lmhead_top2", "SpecFP8LMHead.pack_top2_summary"),
    ("bispec_spec_fp8_lmhead_gumbel_lse", "SpecFP8LMHead.sample_gumbel_lse_summary"),
    (
        "bispec_spec_fp8_lmhead_single_row_logits",
        "SpecFP8LMHead.materialize_single_row_logits",
    ),
):
    register_op(
        f"speculative.{_op}",
        KernelBackend.TRITON,
        _CUDA_SM80_PLUS,
        target=f"sglang.kernels.ops.speculative.bispec_spec_lmhead:{_method}",
    )
del _op, _method, _CUDA_SM80_PLUS

register_op(
    "speculative.bispec_tree_verify_splitkv_fwd",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="bispec_tree_verify_attn",
)

register_op(
    "speculative.chain_speculative_sampling_target_only_mlu",
    KernelBackend.TORCH,
    frozenset({spec.CapabilityRequirement.MLU}),
    target=(
        "sglang.srt.hardware_backend.mlu.speculative.sampling:"
        "chain_speculative_sampling_target_only"
    ),
)

_LAZY_EXPORTS = {
    "SpecFP8LMHead": "bispec_spec_lmhead",
    "can_use_spec_fp8_lmhead": "bispec_spec_lmhead",
    "bispec_tree_verify_splitkv_fwd": "bispec_tree_verify_attn",
    "make_bispec_tree_verify_extend_fwd": "bispec_tree_verify_attn",
    "warmup_bispec_tree_verify_attn": "bispec_tree_verify_attn",
}


def __getattr__(name: str):
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(f"{__name__}.{mod_name}"), name)
    globals()[name] = value
    return value


__all__ = []
