"""Symmetric GLM native MTP handoff for CP layer split and attention DP.

Prefill sends draft KV/index/tail and existing proposal metadata. Decode uses
PREBUILT normally; no prompt hidden-state sidecar or draft bootstrap is used.
"""

from __future__ import annotations


def is_native_mtp_config(cfg, model):
    return (
        "Glm5NextForConditionalGeneration" in (model.hf_config.architectures or [])
        and cfg.disaggregation_mode in ("prefill", "decode")
        and cfg.disaggregation_transfer_backend in ("nixl", "mooncake")
        and (cfg.speculative_algorithm or "").upper() in ("EAGLE", "NEXTN")
        and cfg.speculative_draft_model_path in (None, cfg.model_path)
        and cfg.speculative_eagle_topk in (None, 1)
    )


def enabled():
    from sglang.srt.runtime_context import get_disagg

    return get_disagg().glm_native_mtp_pd


def validate_config(cfg):
    # Local control broadcast only changes request delivery. NIXL/Mooncake
    # poll within the attention group, and decode's MLP-sync rendezvous still
    # includes idle DP ranks before native MTP forwards. It does not change
    # the target/draft state layout or require a full-TP control broadcast.
    if cfg.pp_size != 1 or cfg.dcp_size != 1 or cfg.dp_size != 1:
        raise ValueError("GLM native MTP PD requires PP=1, DCP=1 and system DP=1")
    if cfg.attn_dp_size < 1 or cfg.tp_size % cfg.attn_dp_size:
        raise ValueError("GLM MTP attention DP must divide TP")
    if cfg.enable_multi_layer_eagle:
        raise ValueError("GLM native MTP PD requires a single native draft layer")
    if cfg.disaggregation_mode == "prefill" and cfg.enable_dsa_cache_layer_split:
        if not (
            cfg.enable_prefill_cp
            and cfg.cp_strategy == "interleave"
            and cfg.attn_cp_size == cfg.tp_size
        ):
            raise ValueError("GLM MTP layer-split prefill requires interleave CP=TP")
    if cfg.disaggregation_mode == "decode" and (
        cfg.enable_prefill_cp
        or cfg.enable_dsa_cache_layer_split
        or cfg.attn_cp_size != 1
    ):
        raise ValueError(
            "GLM MTP decode requires CP=1; use --attn-dp-size for attention DP"
        )
    if (
        cfg.disaggregation_enable_kv_checksum
        or cfg.disaggregation_decode_enable_offload_kvcache
    ):
        raise ValueError(
            "GLM MTP split/DP uses hierarchical radix cache, without legacy KV offload or layout-dependent checksum"
        )
    if (
        cfg.enable_pd_role_switch
        or cfg.enable_unified_memory
        or cfg.enable_hisparse
        or cfg.enable_unified_cache_external_linker
        or cfg.disaggregation_decode_host_receive_threshold < 1
        or cfg.enable_two_batch_overlap
        or cfg.enable_single_batch_overlap
        or cfg.speculative_draft_model_quantization is not None
        or cfg.dwdp_size != 1
        or cfg.enable_kv_cache_sharding
        or cfg.enable_lora
        or cfg.enable_session_radix_cache
        or (
            cfg.disaggregation_decode_allocation_policy != "early"
            and not (
                cfg.disaggregation_decode_allocation_policy == "prefill_complete"
                and cfg.disaggregation_transfer_backend == "nixl"
            )
        )
    ):
        raise ValueError(
            "GLM MTP split/DP requires static device KV with early allocation or NIXL prefill_complete, without role switching, host receive, TBO/SBO, DWDP, KV sharding, LoRA or a separately quantized draft"
        )


def pool_dtype_signature(pool):
    cache = pool.mamba_pool.mamba_cache
    return (
        "_".join(str(t.dtype) for t in (*cache.conv, cache.temporal))
        + f"_{pool.full_kv_pool.dtype}"
    )


def storage_namespace(
    model_name, *, role, tp_size, cp_size, tp_rank, cp_rank, layer_split, dtype
):
    return (
        f"{model_name or 'model'}-pd-symmetric-mtp-v2-{role}"
        f"-tp{tp_size}r{tp_rank}-cp{cp_size}r{cp_rank}-ls{int(layer_split)}-{dtype}"
    )


def configure_transfer(kv_args, pool, draft_pool):
    from sglang.srt.disaggregation import native_mtp

    if native_mtp.enabled():
        native_mtp.configure_transfer(kv_args, pool)
        return
    if not enabled():
        return
    from sglang.srt.runtime_context import get_spec

    if draft_pool is None:
        raise ValueError("GLM native MTP PD requires a draft worker on both P and D")
    spec = get_spec()
    if (pool.index_kpool, pool.tail_extra_slots) != (
        draft_pool.index_kpool,
        draft_pool.tail_extra_slots,
    ):
        raise ValueError("GLM native MTP target/draft must share DSA tail geometry")
    kv_args.glm_mtp_layer_split = getattr(
        pool.full_kv_pool, "layer_shard_enabled", False
    )
    kv_args.glm_mtp_target_layers = max(pool.full_attention_layer_id_mapping) + 1
    kv_args.glm_mtp_schema = {
        "version": 2,
        "mode": "symmetric-mtp",
        "types": [st.value for st in kv_args.state_types],
        "dtype": pool_dtype_signature(pool) + f"_{draft_pool.dtype}",
        "tail_size": pool.index_kpool + pool.tail_extra_slots,
        "outer": kv_args.state_slice_outer_counts,
        "spec": [
            spec.speculative_num_steps,
            spec.speculative_eagle_topk,
            spec.speculative_num_draft_tokens,
        ],
    }


def validate_kv_layout(local, peer):
    """Match every prefill-owned KV layer to its decode page before transfer."""
    from sglang.srt.disaggregation.utils import build_transfer_entry_pairs

    if len(local.kv_layer_ids) != len(local.kv_item_lens) or len(
        peer.dst_kv_layer_ids
    ) != len(peer.dst_kv_item_lens):
        raise ValueError("GLM native MTP requires complete KV layer IDs")
    kv_pairs = build_transfer_entry_pairs(
        local.kv_layer_ids,
        peer.dst_kv_layer_ids,
        len(local.kv_item_lens),
        len(peer.dst_kv_item_lens),
    )
    if any(local.kv_item_lens[i] != peer.dst_kv_item_lens[j] for i, j in kv_pairs):
        raise ValueError("GLM native MTP KV page layout mismatch")


def validate_peer_state(local, peer, src_tp):
    """Reject incomplete/ambiguous state envelopes before any RDMA write."""
    from sglang.srt.disaggregation.base.conn import StateType
    from sglang.srt.disaggregation.utils import build_transfer_entry_pairs

    schema = peer.dst_glm_mtp_schema
    types = [st.value for st in local.state_types]
    if (
        not isinstance(schema, dict)
        or schema.get("version") != 2
        or schema.get("mode") != "symmetric-mtp"
        or schema.get("types") != types
        or not local.glm_mtp_schema["dtype"]
        or schema.get("dtype") != local.glm_mtp_schema["dtype"]
        or not {StateType.MAMBA, StateType.DSA}.issubset(local.state_types)
    ):
        raise ValueError("Native MTP peer state schema/dtype mismatch")
    if schema.get("spec") != local.glm_mtp_schema["spec"]:
        raise ValueError("GLM native MTP settings differ between P and D")
    validate_kv_layout(local, peer)
    arrays = (
        peer.dst_state_data_ptrs,
        peer.dst_state_data_lens,
        peer.dst_state_item_lens,
        peer.dst_state_dim_per_tensor,
        peer.dst_state_layer_ids,
        schema.get("outer", []),
    )
    if any(len(a) != len(types) for a in arrays):
        raise ValueError("Native MTP peer state component count mismatch")
    if peer.decode_tp_size < 1 or src_tp % peer.decode_tp_size:
        raise ValueError("Native MTP decode attention TP must divide prefill CP")
    for i, st in enumerate(local.state_types):
        ptrs, sizes, strides, dims, lids, outer = (a[i] for a in arrays)
        if not (len(ptrs) == len(sizes) == len(strides)):
            raise ValueError("Native MTP peer state entry count mismatch")
        if any(
            not (n == s == 0 or (p > 0 and n > 0 and s > 0 and n % s == 0))
            for p, n, s in zip(ptrs, sizes, strides)
        ):
            raise ValueError("Native MTP peer registered invalid state storage")
        if len(local.state_layer_ids[i]) != len(local.state_data_ptrs[i]) or len(
            lids
        ) != len(ptrs):
            raise ValueError("GLM native MTP requires complete global layer IDs")
        pairs = build_transfer_entry_pairs(
            local.state_layer_ids[i],
            lids,
            len(local.state_data_ptrs[i]),
            len(ptrs),
        )
        if st == StateType.MAMBA and not (len(dims) == len(outer) == len(ptrs)):
            raise ValueError("Native MTP peer missing recurrent geometry")
        for si, di in pairs:
            src_len = local.state_item_lens[i][si]
            dst_len = strides[di]
            if st == StateType.MAMBA:
                src_dim = local.state_dim_per_tensor[i][si]
                dst_dim = dims[di]
                if local.state_slice_outer_counts[i][si] != outer[di]:
                    raise ValueError("Native MTP recurrent outer shape mismatch")
                if src_dim == 0:
                    compatible = dst_dim == 0 and src_len == dst_len
                else:
                    compatible = (
                        src_dim * src_tp == dst_dim * peer.decode_tp_size
                        and src_len * src_tp == dst_len * peer.decode_tp_size
                    )
            elif st == StateType.DSA_TAIL:
                src_tail = local.glm_mtp_schema["tail_size"]
                dst_tail = schema.get("tail_size", 0)
                compatible = (
                    src_tail > 0
                    and dst_tail > 0
                    and src_len % src_tail == 0
                    and dst_len % dst_tail == 0
                    and src_len // src_tail == dst_len // dst_tail
                )
            else:
                compatible = src_len == dst_len
            if not compatible:
                raise ValueError(f"Native MTP {st} layout mismatch at {si}->{di}")
