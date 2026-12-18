"""GLM native-MTP registration contract for the Mooncake transport.

The optional trailing wire field leaves older non-GLM peers unchanged. GLM's
hybrid DSA envelope requires both peers to advertise it: a target-only sender
cannot initialize an EAGLE receiver by copying only the common KV prefix.
"""

from __future__ import annotations


def build_metadata(kv_args):
    from sglang.srt.disaggregation.native_mtp import state_schema
    from sglang.srt.runtime_context import get_spec

    types = [st.value for st in getattr(kv_args, "state_types", ())]
    if not {"mamba", "dsa"}.issubset(types):
        return None
    spec = get_spec()
    algorithm = (spec.speculative_algorithm or "NONE").upper()
    if algorithm not in ("NONE", "EAGLE", "NEXTN"):
        return None
    if algorithm == "NEXTN":
        algorithm = "EAGLE"
    return {
        "version": 1,
        "algorithm": algorithm,
        "spec": [
            spec.speculative_num_steps,
            spec.speculative_eagle_topk,
            spec.speculative_num_draft_tokens,
        ]
        if algorithm == "EAGLE"
        else None,
        "aux_item_lens": list(kv_args.aux_item_lens),
        "state_types": types,
        "state_data_lens": kv_args.state_data_lens,
        "state_outer": kv_args.state_slice_outer_counts,
        "schema": (
            state_schema(kv_args)
            if getattr(kv_args, "native_mtp_dtype_signature", None)
            else getattr(kv_args, "glm_mtp_schema", None)
        ),
    }


def validate_peer_metadata(local, peer, src_tp):
    metadata = build_metadata(local)
    remote = getattr(peer, "dst_mtp_metadata", None)
    if metadata is None and remote is None:
        return
    if not isinstance(remote, dict) or metadata is None:
        raise ValueError("GLM Mooncake requires matching P/D images with MTP metadata")
    if remote.get("version") != 1:
        raise ValueError("Unsupported GLM Mooncake metadata version")
    if remote.get("schema") is not None and not isinstance(remote["schema"], dict):
        raise ValueError("Malformed GLM Mooncake MTP schema")
    if bool(remote.get("schema")) != bool(metadata["schema"]):
        raise ValueError(
            "This branch does not support the peer's MTP bootstrap/split protocol"
        )
    if metadata["schema"] is None and remote.get("algorithm") != metadata["algorithm"]:
        raise ValueError(
            "GLM Mooncake requires the same speculative algorithm on P/D; "
            "target-only P with EAGLE D requires the no-prefill-mtp branch "
            "and --disaggregation-native-mtp-bootstrap on both peers"
        )
    if metadata["schema"] is None and remote.get("spec") != metadata["spec"]:
        raise ValueError("GLM Mooncake native MTP steps/top-k/draft tokens differ")
    lengths = remote.get("aux_item_lens")
    if lengths != metadata["aux_item_lens"] or len(lengths) != len(peer.dst_aux_ptrs):
        raise ValueError("GLM Mooncake auxiliary metadata slot layout mismatch")
    if remote.get("state_types") != metadata["state_types"]:
        raise ValueError("GLM Mooncake target/draft state component mismatch")
    if metadata["schema"]:
        from types import SimpleNamespace

        from sglang.srt.disaggregation import glm_mtp_pd, native_mtp
        from sglang.srt.disaggregation.utils import build_transfer_entry_pairs

        mode = metadata["schema"]["mode"]
        if remote["schema"].get("mode") != mode:
            raise ValueError("Mooncake target-only/symmetric MTP protocol mismatch")
        if mode == "target-only-mtp":
            if (metadata["algorithm"], remote.get("algorithm")) != ("NONE", "EAGLE"):
                raise ValueError(
                    "Native MTP bootstrap requires target-only P and EAGLE D"
                )
            validate_peer_state = native_mtp.validate_peer_state
        else:
            if (
                remote.get("algorithm") != metadata["algorithm"]
                or remote.get("spec") != metadata["spec"]
            ):
                raise ValueError("GLM Mooncake symmetric MTP settings differ")
            validate_peer_state = glm_mtp_pd.validate_peer_state
        adapted = SimpleNamespace(
            dst_native_mtp_schema=remote["schema"],
            dst_glm_mtp_schema=remote["schema"],
            decode_tp_size=peer.dst_attn_tp_size,
            dst_kv_layer_ids=peer.dst_kv_layer_ids,
            dst_kv_item_lens=peer.dst_kv_item_lens,
            dst_state_data_ptrs=peer.dst_state_data_ptrs,
            dst_state_data_lens=remote.get("state_data_lens", []),
            dst_state_item_lens=peer.dst_state_item_lens,
            dst_state_dim_per_tensor=peer.dst_state_dim_per_tensor,
            dst_state_layer_ids=peer.dst_state_layer_ids,
        )
        validate_peer_state(local, adapted, src_tp)
        if len(local.kv_layer_ids) != len(local.kv_item_lens) or len(
            peer.dst_kv_layer_ids
        ) != len(peer.dst_kv_item_lens):
            raise ValueError("GLM Mooncake requires complete KV layer IDs")
        for si, di in build_transfer_entry_pairs(
            local.kv_layer_ids,
            peer.dst_kv_layer_ids,
            len(local.kv_item_lens),
            len(peer.dst_kv_item_lens),
        ):
            if local.kv_item_lens[si] != peer.dst_kv_item_lens[di]:
                raise ValueError("GLM Mooncake KV page layout mismatch")
        return
    # Legacy symmetric envelopes without a bootstrap schema require equal TP.
    if src_tp != peer.dst_attn_tp_size:
        raise ValueError("GLM Mooncake requires matching recurrent-state TP sizes")
    arrays = (
        peer.dst_state_data_ptrs,
        peer.dst_state_item_lens,
        peer.dst_state_dim_per_tensor,
        peer.dst_state_layer_ids,
        remote.get("state_data_lens", []),
        remote.get("state_outer", []),
    )
    if any(len(items) != len(local.state_types) for items in arrays):
        raise ValueError("GLM Mooncake state component metadata is incomplete")
    from sglang.srt.disaggregation.utils import build_transfer_entry_pairs

    if len(local.kv_layer_ids) != len(local.kv_item_lens) or len(
        peer.dst_kv_layer_ids
    ) != len(peer.dst_kv_item_lens):
        raise ValueError("GLM Mooncake requires complete KV layer IDs")
    if set(local.kv_layer_ids) != set(peer.dst_kv_layer_ids):
        raise ValueError("GLM Mooncake target/draft KV layers differ")
    for si, di in build_transfer_entry_pairs(
        local.kv_layer_ids,
        peer.dst_kv_layer_ids,
        len(local.kv_item_lens),
        len(peer.dst_kv_item_lens),
    ):
        if local.kv_item_lens[si] != peer.dst_kv_item_lens[di]:
            raise ValueError("GLM Mooncake KV page layout mismatch")
    for i, state_type in enumerate(local.state_types):
        ptrs, strides, dims, ids, sizes, outer = (items[i] for items in arrays)
        if not (len(ptrs) == len(strides) == len(ids) == len(sizes)):
            raise ValueError(
                "GLM Mooncake state entry metadata is incomplete: "
                f"component={state_type.value}, pointers={len(ptrs)}, "
                f"strides={len(strides)}, layer_ids={len(ids)}, sizes={len(sizes)}"
            )
        if set(local.state_layer_ids[i]) != set(ids):
            raise ValueError("GLM Mooncake target/draft state layers differ")
        for si, di in build_transfer_entry_pairs(
            local.state_layer_ids[i], ids, len(local.state_data_ptrs[i]), len(ptrs)
        ):
            if strides[di] != local.state_item_lens[i][si]:
                raise ValueError("GLM Mooncake state slot layout mismatch")
            if not (
                strides[di] == sizes[di] == 0
                or (
                    ptrs[di] > 0
                    and strides[di] > 0
                    and sizes[di] > 0
                    and sizes[di] % strides[di] == 0
                )
            ):
                raise ValueError("GLM Mooncake invalid registered state storage")
            if state_type.value == "mamba" and (
                len(dims) != len(ptrs)
                or len(outer) != len(ptrs)
                or local.state_dim_per_tensor[i][si] != dims[di]
                or local.state_slice_outer_counts[i][si] != outer[di]
            ):
                raise ValueError("GLM Mooncake recurrent state geometry mismatch")
