"""Target-only GLM prefill handoff to a native EAGLE decode worker.

The target hidden states and unshifted input embeddings are persistent token
state, not an auxiliary last-token seed. They follow target KV through prefix
caching, host/storage restore and NIXL/Mooncake transfer. Decode performs
draft-only prefill before publishing the request to its speculative decode batch.

The bootstrap flag selects this handoff protocol on both peers; it does not
enable speculative decoding or load a draft on prefill. Prefill may run the
local vision encoder; decode consumes its embeddings without encoding again.
"""

from __future__ import annotations

from dataclasses import dataclass

from sglang.srt.runtime_context import get_disagg, get_parallel

# v3 shards the packed [target_hidden, input_embedding] row over prefill CP.
# Decode receives all slices into a full row. v2 peers do not gather all CP
# senders without layer split, so accepting their envelope would lose slices.
STATE_VERSION = 3


@dataclass(frozen=True)
class HiddenLayout:
    hidden_size: int
    shard_size: int = 1
    shard_rank: int = 0

    def __post_init__(self):
        if (
            self.hidden_size < 1
            or self.shard_size < 1
            or not 0 <= self.shard_rank < self.shard_size
            or 2 * self.hidden_size % self.shard_size
        ):
            raise ValueError(
                "Native MTP packed hidden width must divide evenly over CP"
            )

    @property
    def local_width(self):
        return 2 * self.hidden_size // self.shard_size

    @property
    def start(self):
        return self.shard_rank * self.local_width


def hidden_pool_layout(hidden_size):
    """Share the exact per-rank geometry between budgeting and allocation."""
    parallel = get_parallel()
    if get_disagg().disaggregation_mode == "prefill":
        return HiddenLayout(hidden_size, parallel.attn_cp_size, parallel.attn_cp_rank)
    return HiddenLayout(hidden_size)


def state_schema(kv_args):
    return {
        "version": STATE_VERSION,
        "mode": "target-only-mtp",
        "types": [st.value for st in kv_args.state_types],
        "dtype": kv_args.native_mtp_dtype_signature,
        "tail_size": kv_args.native_mtp_tail_size,
        "outer": kv_args.state_slice_outer_counts,
        "hidden": {
            "row_bytes": kv_args.native_mtp_hidden_row_bytes,
            "shard_size": kv_args.native_mtp_hidden_shard_size,
            "page_size": kv_args.page_size,
        },
    }


def enabled() -> bool:
    return get_disagg().disaggregation_native_mtp_bootstrap


def storage_namespace(
    model_name, *, role, tp_size, cp_size, tp_rank, cp_rank, layer_split, dtype
):
    """Keep incompatible page/state envelopes apart in a shared Mooncake store.

    P owns a subset of target layers and no draft; D owns all target layers
    and a draft sidecar. Different attention TP widths also change KDA state
    objects. Sharing a store does not imply that those objects are reusable.
    """
    return (
        f"{model_name or 'model'}-pd-native-mtp-v{STATE_VERSION}-{role}"
        f"-tp{tp_size}r{tp_rank}-cp{cp_size}r{cp_rank}-ls{int(layer_split)}-{dtype}"
    )


def pool_dtype_signature(pool):
    """Read allocated dtypes, including recurrent state and target hidden."""
    cache = pool.mamba_pool.mamba_cache
    return (
        "_".join(
            str(t.dtype)
            for t in (
                *cache.conv,
                cache.temporal,
                pool.pd_mtp_hidden_pool.kv_buffer[0],
            )
        )
        + f"_{pool.full_kv_pool.dtype}"
    )


def validate_native_mtp_bootstrap(cfg, model) -> None:
    # Local control broadcast is orthogonal to the bootstrap protocol:
    # get_new_prebuilt_batch enters bootstrap_draft on every DP rank, even
    # with no arrivals, and bootstrap_draft synchronizes its own MLP work.
    architecture = model.hf_config.architectures or []
    if "Glm5NextForConditionalGeneration" not in architecture:
        raise ValueError("Native PD MTP bootstrap requires GLM-5.3-Flash")
    if cfg.disaggregation_mode not in ("prefill", "decode"):
        raise ValueError("Native PD MTP bootstrap requires a PD role")
    if cfg.disaggregation_transfer_backend not in ("nixl", "mooncake"):
        raise ValueError("Native PD MTP bootstrap requires NIXL or Mooncake")
    if cfg.pp_size != 1 or cfg.dcp_size != 1:
        raise ValueError("Native PD MTP bootstrap requires PP=1 and DCP=1")
    if cfg.disaggregation_mode == "decode" and (
        cfg.enable_prefill_cp
        or cfg.enable_dsa_cache_layer_split
        or cfg.attn_cp_size != 1
        or cfg.dp_size != 1
    ):
        raise ValueError(
            "Native PD MTP decode requires attention DP with CP=1 and system DP=1"
        )
    if cfg.disaggregation_mode == "prefill":
        prefill_cp = (
            cfg.enable_prefill_cp
            and cfg.cp_strategy == "interleave"
            and cfg.attn_cp_size == cfg.tp_size
            and cfg.attn_dp_size == 1
        )
        plain_tp = (
            cfg.disaggregation_transfer_backend == "mooncake"
            and not cfg.enable_prefill_cp
            and not cfg.enable_dsa_cache_layer_split
            and cfg.attn_cp_size == 1
            and cfg.attn_dp_size == 1
        )
        if cfg.dp_size != 1 or not (prefill_cp or plain_tp):
            raise ValueError(
                "Native PD MTP bootstrap prefill requires Mooncake plain TP or "
                "interleave CP=TP (with or without layer split), and system DP=1"
            )
    if cfg.encoder_only:
        raise ValueError("Native PD MTP bootstrap requires the target language model")
    if cfg.disaggregation_mode == "prefill":
        if cfg.speculative_algorithm is not None:
            raise ValueError(
                "Native PD MTP bootstrap prefill must not load a draft. "
                "Remove --speculative-algorithm, --speculative-num-steps, "
                "--speculative-eagle-topk and --speculative-num-draft-tokens "
                "from PREFILL only; keep native EAGLE top-k 1 on decode and "
                "--disaggregation-native-mtp-bootstrap on BOTH workers."
            )
    elif (
        (cfg.speculative_algorithm or "").upper() not in ("EAGLE", "NEXTN")
        or cfg.speculative_draft_model_path not in (None, cfg.model_path)
        or cfg.speculative_eagle_topk not in (None, 1)
        or cfg.enable_multi_layer_eagle
    ):
        raise ValueError("Native PD MTP bootstrap decode requires native EAGLE top-k 1")
    if cfg.disaggregation_enable_kv_checksum:
        # The legacy checksum applies one index vector to every state pool.
        # This envelope mixes token pages, request slots and head-sharded KDA
        # state, which needs a canonical checksum after layout conversion.
        raise ValueError(
            "Native PD MTP bootstrap does not support --disaggregation-enable-kv-checksum"
        )
    if cfg.disaggregation_decode_enable_offload_kvcache:
        raise ValueError(
            "Native PD MTP bootstrap uses hierarchical radix cache; "
            "--disaggregation-decode-enable-offload-kvcache is not supported"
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
        or cfg.disaggregation_decode_allocation_policy != "early"
    ):
        raise ValueError(
            "Native PD MTP bootstrap requires static device KV, without "
            "role switching, HiSparse, external linker, host receive, TBO/SBO, "
            "DWDP, KV sharding, LoRA, deferred "
            "allocation, streaming session cache or a separately quantized draft"
        )


def validate_peer_state(local, peer, src_tp):
    """Reject incomplete/ambiguous state envelopes before any RDMA write."""
    from sglang.srt.disaggregation.base.conn import StateType
    from sglang.srt.disaggregation.glm_mtp_pd import validate_kv_layout
    from sglang.srt.disaggregation.utils import build_transfer_entry_pairs

    schema = peer.dst_native_mtp_schema
    types = [st.value for st in local.state_types]
    if (
        not isinstance(schema, dict)
        or schema.get("version") != STATE_VERSION
        or schema.get("mode") != "target-only-mtp"
        or schema.get("types") != types
        or not local.native_mtp_dtype_signature
        or schema.get("dtype") != local.native_mtp_dtype_signature
        or not {StateType.PD_MTP_HIDDEN, StateType.MAMBA, StateType.DSA}.issubset(
            local.state_types
        )
    ):
        raise ValueError("Native MTP peer state schema/dtype mismatch")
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
    shard_size = local.native_mtp_hidden_shard_size
    shard_rank = local.native_mtp_hidden_shard_rank
    row_bytes = local.native_mtp_hidden_row_bytes
    if (
        shard_size not in (1, src_tp)
        or shard_rank != (local.engine_rank % src_tp if shard_size > 1 else 0)
        or row_bytes <= 0
        or row_bytes % shard_size
        or local.page_size <= 0
        or schema.get("hidden")
        != {"row_bytes": row_bytes, "shard_size": 1, "page_size": local.page_size}
    ):
        raise ValueError("Native MTP hidden shard geometry mismatch")
    for i, st in enumerate(local.state_types):
        ptrs, sizes, strides, dims, lids, outer = (a[i] for a in arrays)
        if not (len(ptrs) == len(sizes) == len(strides)):
            raise ValueError("Native MTP peer state entry count mismatch")
        if any(
            not (n == s == 0 or (p > 0 and n > 0 and s > 0 and n % s == 0))
            for p, n, s in zip(ptrs, sizes, strides)
        ):
            raise ValueError("Native MTP peer registered invalid state storage")
        pairs = build_transfer_entry_pairs(
            local.state_layer_ids[i],
            lids,
            len(local.state_data_ptrs[i]),
            len(ptrs),
        )
        if st == StateType.PD_MTP_HIDDEN and (
            local.state_layer_ids[i] != [0] or lids != [0] or pairs != [(0, 0)]
        ):
            raise ValueError("Native MTP hidden requires one packed row entry")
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
            elif st == StateType.PD_MTP_HIDDEN:
                compatible = (
                    src_len * shard_size == dst_len == row_bytes * local.page_size
                )
            elif st == StateType.DSA_TAIL:
                src_tail = local.native_mtp_tail_size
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


def make_hidden_pool(kvc, target_pool):
    from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

    if kvc.is_draft_worker or not enabled():
        return None
    if kvc.post_capture_kv_active:
        raise ValueError("Native PD MTP bootstrap requires fixed-capacity KV pools")
    layout = hidden_pool_layout(kvc.model_config.hidden_size)
    pool = MLATokenToKVPool(
        size=target_pool.size,
        page_size=target_pool.page_size,
        dtype=kvc.model_config.dtype,
        # Keep token/page indices unchanged for prefix cache, HiCache and
        # retraction. Only the packed row's columns are partitioned on P.
        kv_lora_rank=layout.local_width,
        qk_rope_head_dim=0,
        layer_num=1,
        device=kvc.device,
        enable_memory_saver=False,
    )
    pool.pd_mtp_layout = layout
    return pool


def hidden_transfer_blocks(
    src_ptrs,
    src_lens,
    dst_ptrs,
    dst_lens,
    src_pages,
    dst_pages,
    *,
    page_size,
    shard_size,
    shard_rank,
):
    """Scatter local packed columns into canonical D rows, using byte addresses.

    The registered item stride is a *page*, not a token. A sharded page is
    contiguous on P but strided on D; writing a whole page would overwrite
    other CP ranks. NumPy builds the per-token descriptors without a Python
    loop over tokens. Non-CP peers keep the ordinary whole-page fast path.
    """
    import numpy as np

    if (
        not (len(src_ptrs) == len(src_lens) == len(dst_ptrs) == len(dst_lens) == 1)
        or len(src_pages) != len(dst_pages)
        or page_size < 1
        or shard_size < 1
        or not 0 <= shard_rank < shard_size
        or src_lens[0] <= 0
        or src_lens[0] % page_size
        or src_lens[0] * shard_size != dst_lens[0]
    ):
        raise ValueError("Native MTP hidden transfer geometry mismatch")
    src = np.asarray(src_pages, dtype=np.int64)
    dst = np.asarray(dst_pages, dtype=np.int64)
    if src.ndim != 1 or dst.ndim != 1 or np.any(src < 0) or np.any(dst < 0):
        raise ValueError("Native MTP hidden transfer requires nonnegative page indices")
    if not len(src):
        return []
    # CP=1 needs only one descriptor per page. CP>1 needs one per token.
    rows = page_size if shard_size > 1 else 1
    src_width, dst_width = src_lens[0] // rows, dst_lens[0] // rows
    offsets = np.arange(rows, dtype=np.int64)
    blocks = np.empty((len(src), rows, 3), dtype=np.int64)
    blocks[:, :, 0] = src_ptrs[0] + src[:, None] * src_lens[0] + offsets * src_width
    blocks[:, :, 1] = (
        dst_ptrs[0]
        + dst[:, None] * dst_lens[0]
        + offsets * dst_width
        + shard_rank * src_width
    )
    blocks[:, :, 2] = src_width
    return blocks.reshape(-1, 3).tolist()


def iter_hidden_transfer_blocks(
    src_ptrs,
    src_lens,
    dst_ptrs,
    dst_lens,
    src_pages,
    dst_pages,
    *,
    page_size,
    shard_size,
    shard_rank,
):
    """Bound descriptor construction for long prompts (including 1M context)."""
    if len(src_pages) != len(dst_pages) or page_size < 1:
        raise ValueError("Native MTP hidden transfer geometry mismatch")
    pages_per_batch = max(1, 4096 // page_size)
    for start in range(0, len(src_pages), pages_per_batch):
        end = start + pages_per_batch
        yield hidden_transfer_blocks(
            src_ptrs,
            src_lens,
            dst_ptrs,
            dst_lens,
            src_pages[start:end],
            dst_pages[start:end],
            page_size=page_size,
            shard_size=shard_size,
            shard_rank=shard_rank,
        )


def _store_hidden_component(hidden_pool, locs, values, *, embedding):
    storage = hidden_pool.kv_buffer[0]
    layout = getattr(hidden_pool, "pd_mtp_layout", None)
    if layout is None:
        layout = HiddenLayout(storage.shape[-1] // 2)
    if values is None or values.shape != (locs.numel(), layout.hidden_size):
        raise RuntimeError("PD MTP bootstrap requires FULL unsharded hidden/embeddings")
    offset = layout.hidden_size if embedding else 0
    start = max(layout.start, offset)
    end = min(layout.start + layout.local_width, offset + layout.hidden_size)
    if start < end:
        storage[locs.long(), 0, start - layout.start : end - layout.start] = values[
            :, start - offset : end - offset
        ]


def capture_input_embeddings(forward_batch, input_embeds) -> None:
    """Persist full logical token order before CP sharding or in-place layers.

    Called by the target embedding path for text as well as images/videos.
    CUDA graph capture records this write against the same slots as target KV;
    padded rows use the runner's scratch slots, as ordinary KV writes do.
    """
    if not enabled() or forward_batch.forward_mode.is_idle():
        return
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    store_input_embeddings(
        get_token_to_kv_pool(), forward_batch.out_cache_loc, input_embeds
    )


def store_input_embeddings(pool, locs, input_embeds) -> None:
    """Also used by CP graph preparation, which bypasses the MM wrapper."""
    hidden_pool = getattr(pool, "pd_mtp_hidden_pool", None)
    if hidden_pool is None:
        return
    _store_hidden_component(hidden_pool, locs, input_embeds, embedding=True)


def capture_target_hidden(pool, forward_batch, logits_output) -> None:
    hidden_pool = getattr(pool, "pd_mtp_hidden_pool", None)
    if hidden_pool is None or forward_batch.forward_mode.is_idle():
        return
    _store_hidden_component(
        hidden_pool,
        forward_batch.out_cache_loc,
        logits_output.hidden_states,
        embedding=False,
    )


def shifted_input_embeddings(
    pool, req_to_token, req_index, start, end, length, tail_ids, embed_tokens
):
    """Pair h[t] with embed[t+1], including a visual token at a chunk boundary.

    Only the final sampled token lacks a stored embedding. Intermediate chunk
    tails must be read from the next target slot: their IDs may be MM sentinels
    outside the vocabulary. A gather returns private storage for draft layers.
    """
    import torch

    width = pool.kv_buffer[0].shape[-1] // 2
    slots = req_to_token[req_index, start + 1 : min(end + 1, length)].long()
    embeds = pool.kv_buffer[0][slots, 0, width:]
    if end == length:
        embeds = torch.cat((embeds, embed_tokens(tail_ids)), dim=0)
    return embeds


def register_hidden_hicache(tree_cache, pool) -> None:
    hidden = getattr(pool, "pd_mtp_hidden_pool", None)
    if hidden is None or getattr(tree_cache, "cache_controller", None) is None:
        return
    from sglang.srt.mem_cache.hicache_storage import PoolName, SidecarPoolSpec
    from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
        _build_mha_mla_host_pool,
        build_pool_entry,
    )
    from sglang.srt.mem_cache.pool_host.common import get_allocator_type
    from sglang.srt.runtime_context import get_memory

    controller = tree_cache.cache_controller
    anchor = controller.mem_pool_host
    host = _build_mha_mla_host_pool(
        pool=hidden,
        host_to_device_ratio=anchor.logical_size / hidden.size,
        page_size=controller.page_size,
        layout=get_memory().hicache_mem_layout,
        allocator_type=get_allocator_type(),
        pool_label=PoolName.PD_MTP_HIDDEN.value,
        host_token_capacity=anchor.logical_size,
    )
    # Every restore completes before the target's final transfer stage. A
    # cached prefix is usable only if this ALL_PAGES sidecar is present too.
    tree_cache.register_sidecar_pool(
        SidecarPoolSpec(PoolName.PD_MTP_HIDDEN, PoolName.KV),
        build_pool_entry(
            name=PoolName.PD_MTP_HIDDEN,
            host_pool=host,
            device_pool=hidden,
            layer_mapping={controller.transfer_layer_id_max - 1: 0},
            transfer_layer_id_max=controller.transfer_layer_id_max,
        ),
    )


def _draft_prefill_chunk(scheduler, req, start, end):
    """Describe existing target slots without allocating or forwarding target."""
    import torch

    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.utils.device import async_h2d

    batch = ScheduleBatch.init_new(
        [req],
        scheduler.req_to_token_pool,
        scheduler.token_to_kv_pool_allocator,
        scheduler.tree_cache,
        scheduler.model_config,
        scheduler.enable_overlap,
        scheduler.spec_algorithm,
    )
    prompt = list(req.origin_input_ids) + list(req.output_ids[:-1])
    if not 0 <= start < end <= len(prompt):
        raise ValueError("Invalid native MTP bootstrap chunk")
    batch.forward_mode = ForwardMode.EXTEND
    batch.input_ids = async_h2d(
        prompt[start:end], dtype=torch.int64, device=batch.device
    )
    batch.req_pool_indices_cpu = torch.tensor([req.kv.req_pool_idx], dtype=torch.int64)
    batch.req_pool_indices = batch.req_pool_indices_cpu.to(batch.device)
    batch.seq_lens_cpu = torch.tensor([end], dtype=torch.int64)
    batch.seq_lens = batch.seq_lens_cpu.to(batch.device)
    batch.orig_seq_lens = batch.seq_lens.to(torch.int32)
    batch.seq_lens_sum = end
    batch.prefix_lens, batch.extend_lens = [start], [end - start]
    batch.extend_num_tokens = end - start
    batch.extend_logprob_start_lens = [end - start - 1]
    batch.out_cache_loc = scheduler.req_to_token_pool.req_to_token[
        req.kv.req_pool_idx, start:end
    ].to(torch.int64)
    batch.return_logprob = False
    batch.has_grammar = False
    batch.multimodal_inputs = [None]
    batch.sampling_info = SamplingBatchInfo.from_schedule_batch(
        batch, scheduler.model_config.vocab_size
    )
    tail = prompt[end] if end < len(prompt) else req.output_ids[-1]
    return batch, tail


def bootstrap_draft(scheduler, prebuilt):
    """Fill draft-only suffixes before checkpoint/publish, including idle DP ranks.

    Every scheduler calls this phase, even with no local arrivals. The regular
    DP rendezvous decides whether another rank still has draft-prefill work.
    No target model forward is issued here. Cached prefixes already contain
    the decode-owned draft sidecar; incoming P state never overwrites it.
    """
    import torch

    from sglang.srt.layers.moe.utils import (
        speculative_moe_a2a_backend_context,
        speculative_moe_backend_context,
    )
    from sglang.srt.runtime_context import get_schedule
    from sglang.srt.speculative.spec_utils import draft_tp_context

    draft = scheduler.model_worker.draft_worker
    pool = scheduler.token_to_kv_pool_allocator.get_kvcache().pd_mtp_hidden_pool
    width = pool.kv_buffer[0].shape[-1] // 2
    requests = prebuilt.reqs if prebuilt is not None else []
    configured_chunk_size = get_schedule().chunked_prefill_size
    chunk_size = (
        configured_chunk_size
        if configured_chunk_size and configured_chunk_size > 0
        else 8192
    )
    pending = []
    for req in requests:
        length = len(req.origin_input_ids) + len(req.output_ids) - 1
        if length <= 0:
            raise ValueError("Native MTP bootstrap requires a non-empty prompt")
        # Retraction resumes allocate a private row from scratch (prefix_len=0).
        # Rebuild the entire draft, including its per-request open KPool tail;
        # only the target KV/state/hidden are required in the CPU backup.
        start = req.prefix_len
        if not 0 <= start < length:
            raise RuntimeError("Native MTP bootstrap requires a private prompt suffix")
        pending.extend(
            (req, offset, min(offset + chunk_size, length), length)
            for offset in range(start, length, chunk_size)
        )
    result = None
    # Finish the previous overlapping forward before touching shared draft
    # metadata. Keep all bootstrap tensors on the forward stream until done.
    scheduler.forward_stream.wait_stream(scheduler.schedule_stream)
    with torch.inference_mode(), scheduler.forward_stream_ctx:
        index = 0
        while True:
            local = None
            if index < len(pending):
                req, start, end, length = pending[index]
                local, tail = _draft_prefill_chunk(scheduler, req, start, end)
            batch = scheduler.dp_attn_adapter.maybe_prepare_mlp_sync_batch(
                local, need_sync=True
            )
            if batch is None:
                break
            if batch.forward_mode.is_idle():
                hidden = pool.kv_buffer[0][:0, 0, :width]
                tail_ids = torch.empty(0, dtype=torch.int64, device=batch.device)
            else:
                hidden = pool.kv_buffer[0][batch.out_cache_loc.long(), 0, :width]
                tail_ids = torch.tensor([tail], dtype=torch.int64, device=batch.device)
            if batch.draft_global_num_tokens is not None:
                batch.global_num_tokens = batch.draft_global_num_tokens
                batch.global_num_tokens_for_logprob = (
                    batch.draft_global_num_tokens_for_logprob
                )
            batch.can_run_dp_prefill_cuda_graph = False
            with (
                draft_tp_context(draft.parallel_layout),
                speculative_moe_backend_context(),
                speculative_moe_a2a_backend_context(),
            ):
                embeds = (
                    None
                    if batch.forward_mode.is_idle()
                    else shifted_input_embeddings(
                        pool,
                        scheduler.req_to_token_pool.req_to_token,
                        req.kv.req_pool_idx,
                        start,
                        end,
                        length,
                        tail_ids,
                        draft.draft_runner.model.model.embed_tokens,
                    )
                )
                next_input = draft._draft_extend_for_prefill(
                    batch, hidden, tail_ids, shifted_input_embeds=embeds
                )
            if local is not None:
                if end == length:
                    # The runner can reuse output buffers on the next chunk.
                    for name in (
                        "topk_p",
                        "topk_index",
                        "draft_probs",
                        "hidden_states",
                        "bonus_tokens",
                        "dsa_topk_indices",
                    ):
                        value = getattr(next_input, name)
                        if value is not None:
                            setattr(next_input, name, value.clone())
                    if result is None:
                        result = next_input
                    else:
                        result.merge_batch(next_input)
                index += 1
    scheduler.schedule_stream.wait_stream(scheduler.forward_stream)
    if result is not None:
        for name in (
            "topk_p",
            "topk_index",
            "draft_probs",
            "hidden_states",
            "bonus_tokens",
            "dsa_topk_indices",
        ):
            value = getattr(result, name)
            if value is not None:
                value.record_stream(scheduler.schedule_stream)
    if requests and result is None:
        raise RuntimeError("Native MTP bootstrap did not produce a draft seed")
    return result


def configure_transfer(kv_args, token_to_kv_pool):
    hidden = getattr(token_to_kv_pool, "pd_mtp_hidden_pool", None)
    if hidden is not None:
        from sglang.srt.disaggregation.native_mtp import pool_dtype_signature

        kv_args.native_mtp_dtype_signature = pool_dtype_signature(token_to_kv_pool)
        layout = hidden.pd_mtp_layout
        kv_args.native_mtp_hidden_row_bytes = (
            2 * layout.hidden_size * hidden.kv_buffer[0].element_size()
        )
        kv_args.native_mtp_hidden_shard_size = layout.shard_size
        kv_args.native_mtp_hidden_shard_rank = layout.shard_rank
        full_pool = token_to_kv_pool.full_kv_pool
        kv_args.native_mtp_layer_split = getattr(
            full_pool, "layer_shard_enabled", False
        )
        kv_args.native_mtp_tail_size = (
            full_pool.index_kpool + full_pool.tail_extra_slots
            if full_pool.kpool_use_compress
            else 0
        )
