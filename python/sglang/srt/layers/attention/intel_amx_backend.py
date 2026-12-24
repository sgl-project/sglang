from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule, get_spec

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner


class IntelAMXAttnBackend(AttentionBackend):
    def __init__(self, model_runner: ModelRunner):
        import sgl_kernel  # noqa: F401

        super().__init__()
        self.forward_metadata = None
        self.extend_metadata = None
        self.draft_decode_metadata = None
        self.device = model_runner.device
        # Pool refs — captured at construction so they survive deletion of the
        # corresponding ForwardBatch fields.
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.max_kv_len = self.req_to_token_pool.row_width
        self.max_context_len = model_runner.model_config.context_len
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.runner_ids = model_runner.runner_ids
        self.use_mla = model_runner.use_mla_backend

        # full->SWA translated out_cache_loc, computed once per forward (the only
        # set_kv_buffer is in eager forward_extend; decode writes KV in-kernel).
        self.use_sliding_window_kv_pool = self.token_to_kv_pool.layer_router.routes_to(
            IdSpaceKind.SLIDING_WINDOW
        )
        self.swa_out_cache_loc = None
        self._cpu_graph_swa_out_cache_loc = None

        self.num_head = (
            model_runner.model_config.num_attention_heads // get_parallel().attn_tp_size
        )

        # The first layer that holds KV: not every layer does (a hybrid
        # linear-attention model's recurrent layers keep state elsewhere).
        layer_id = model_runner.token_to_kv_pool.layer_router.layer_ids()[0]
        self.v_head_dim = model_runner.token_to_kv_pool.get_value_buffer(
            layer_id
        ).shape[-1]
        self.decode_attention_fwd = torch.ops.sgl_kernel.decode_attention_cpu
        self.extend_attention_fwd = torch.ops.sgl_kernel.extend_attention_cpu

        # Number of KV splits used by decode_attention_cpu; attn_logits is
        # sized [bs, num_head, num_kv_splits, v_head_dim + 1] to match.
        self.num_kv_splits = 8

        self._attn_logits_buffers: dict[tuple[int, int], torch.Tensor] = {}

        # speculative decoding params
        self.num_draft_tokens = get_spec().speculative_num_draft_tokens

    def _build_extend_metadata(self, forward_batch: ForwardBatch):
        """Resolve (seq_lens, extend_seq_lens, extend_start_loc, tree_mask) for
        forward_extend, once per forward pass.

        In TARGET_VERIFY mode the batch carries no extend_* fields, so they are
        derived from spec_info (mirrors the CUDA unified path in
        triton_backend.py); each request extends by exactly num_draft_tokens
        tokens. Outside spec decoding the fields are passed through.
        """
        bs = forward_batch.batch_size
        seq_lens = forward_batch.seq_lens
        tree_mask = None

        if forward_batch.forward_mode.is_target_verify():
            spec_info = forward_batch.spec_info
            if spec_info is None:
                raise RuntimeError(
                    "spec_info is unset in TARGET_VERIFY mode; the extend_* "
                    "metadata can only be derived from spec_info for "
                    "speculative verify batches."
                )
            num_draft_tokens = spec_info.draft_token_num
            extend_seq_lens = torch.full(
                (bs,), num_draft_tokens, dtype=torch.int32, device=self.device
            )
            # Uniform extend lengths: start locations form a plain range.
            extend_start_loc = torch.arange(
                0,
                bs * num_draft_tokens,
                num_draft_tokens,
                dtype=torch.int32,
                device=self.device,
            )
            seq_lens = forward_batch.seq_lens + num_draft_tokens
            # Speculative verify with a token tree: each draft token may only
            # attend to its ancestors among the draft tokens (the committed
            # prefix stays fully visible).
            #
            # NOTE: unlike triton_backend.py, which forwards spec_info.custom_mask
            # unconditionally, the mask is gated on tree_topk here. tree_topk == 1
            # means the draft tokens form a simple chain whose visibility is
            # exactly the kernel's built-in causal masking, and skipping the explicit
            # mask lets extend_attention_cpu take its faster mask-free path. EAGLE
            # has tree_topk == topk (> 1 for real trees); NGRAM has tree_topk == -1
            # (irregular tree); both need the mask.
            if spec_info.tree_topk != 1:
                custom_mask = spec_info.custom_mask
                if custom_mask is not None and custom_mask.numel() > 0:
                    tree_mask = custom_mask
        else:
            extend_seq_lens = forward_batch.extend_seq_lens
            extend_start_loc = forward_batch.extend_start_loc

        return seq_lens, extend_seq_lens, extend_start_loc, tree_mask

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        self._init_forward_metadata(forward_batch, use_cpu_graph_buffer=False)

    def init_forward_metadata_replay_cpu_graph(self, forward_batch: ForwardBatch):
        self._init_forward_metadata(forward_batch, use_cpu_graph_buffer=True)

    def _init_forward_metadata(
        self, forward_batch: ForwardBatch, *, use_cpu_graph_buffer: bool
    ):
        """Init the metadata for a forward pass."""

        bs = forward_batch.batch_size
        attn_logits = torch.zeros(
            (
                bs,
                self.num_head,
                self.num_kv_splits,
                self.v_head_dim + 1,
            ),
            dtype=torch.float32,
            device=self.device,
        )
        if forward_batch.forward_mode.is_decode_or_idle():
            max_extend_len = None
            self.extend_metadata = None
        elif forward_batch.forward_mode.is_target_verify():
            max_extend_len = self.num_draft_tokens
            self.extend_metadata = self._build_extend_metadata(forward_batch)
        else:
            # Pass -1 to let C++ kernel compute max_len_extend dynamically on C++ side.
            # Avoids calling Python .item() which triggers torch.compile recompile guards.
            max_extend_len = -1
            self.extend_metadata = self._build_extend_metadata(forward_batch)
        self.forward_metadata = (attn_logits, max_extend_len)

        self._init_swa_forward_metadata(
            forward_batch.out_cache_loc,
            use_cpu_graph_buffer=use_cpu_graph_buffer,
        )

    def _init_swa_forward_metadata(
        self,
        out_cache_loc: torch.Tensor | None,
        *,
        use_cpu_graph_buffer: bool = False,
    ) -> None:
        if self.use_sliding_window_kv_pool and out_cache_loc is not None:
            translated = self.runner_ids.ids_in(
                IdSpaceKind.SLIDING_WINDOW, out_cache_loc
            )
            if not use_cpu_graph_buffer:
                self.swa_out_cache_loc = translated
                return
            self._ensure_cpu_graph_swa_out_cache_loc(translated.numel())
            buffer = self._cpu_graph_swa_out_cache_loc
            assert buffer is not None
            buffer[: translated.numel()].copy_(translated)
            self.swa_out_cache_loc = buffer[: translated.numel()]
        else:
            self.swa_out_cache_loc = None

    def _is_swa_layer(self, layer_id: int) -> bool:
        return (
            self.use_sliding_window_kv_pool
            and self.token_to_kv_pool.layer_router.plays(
                layer_id, IdSpaceKind.SLIDING_WINDOW
            )
        )

    @property
    def full_to_swa_index_mapping(self) -> torch.Tensor | None:
        mapping = getattr(self.token_to_kv_pool, "full_to_swa_index_mapping", None)
        if mapping is None:
            space = self.runner_ids.space(IdSpaceKind.SLIDING_WINDOW)
            if space is not None and space.table is not None:
                mapping = space.table
        return mapping

    def get_cpu_graph_seq_len_fill_value(self):
        return 1

    def init_forward_metadata_capture_cpu_graph(
        self,
        bs: int,
        num_tokens: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        out_cache_loc: torch.Tensor,
        encoder_lens,
        forward_mode,
        spec_info,
    ):
        attn_logits = torch.zeros(
            (
                bs,
                self.num_head,
                self.num_kv_splits,
                self.v_head_dim + 1,
            ),
            dtype=torch.float32,
            device=self.device,
        )
        # Pass -1 to let C++ kernel compute max_len_extend dynamically on C++ side.
        max_extend_len = -1
        self.forward_metadata = (attn_logits, max_extend_len)
        self.extend_metadata = None
        self._init_swa_forward_metadata(out_cache_loc, use_cpu_graph_buffer=True)

    def init_cpu_graph_state(self, max_bs: int, max_num_tokens: int):
        if not self.use_sliding_window_kv_pool:
            return
        self._ensure_cpu_graph_swa_out_cache_loc(max_num_tokens)

    def _ensure_cpu_graph_swa_out_cache_loc(self, required_num_tokens: int) -> None:
        if not self.use_sliding_window_kv_pool:
            return
        if self._cpu_graph_swa_out_cache_loc is not None:
            if required_num_tokens > self._cpu_graph_swa_out_cache_loc.numel():
                raise RuntimeError(
                    "SWA CPU graph write-location buffer is too small: "
                    f"required={required_num_tokens}, "
                    f"capacity={self._cpu_graph_swa_out_cache_loc.numel()}"
                )
            return
        # Decode and prefill graphs share this buffer. Keep one allocation
        # alive before either graph is captured so replay never changes the
        # pointer used by the compiled attention call.
        max_prefill_tokens = int(get_schedule().max_prefill_tokens or 0)
        prefill_buckets = get_exec().graph.cuda_graph_config.prefill.bs or []
        decode_buckets = get_exec().graph.cuda_graph_config.decode.bs or []
        max_prefill_bucket = max(prefill_buckets, default=0)
        max_decode_bucket = max(decode_buckets, default=0)
        max_reqs = int(getattr(self.req_to_token_pool, "size", 0))
        capacity = max(
            required_num_tokens,
            self.max_context_len,
            max_prefill_tokens,
            max_prefill_bucket,
            max_decode_bucket,
            max_reqs,
        )
        self._cpu_graph_swa_out_cache_loc = torch.empty(
            capacity, dtype=torch.int64, device=self.device
        )

    def forward_extend(
        self,
        q,
        k,
        v,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        sinks=None,
    ):
        if layer.qk_head_dim != layer.v_head_dim:
            o = q.new_empty((q.shape[0], layer.tp_q_head_num * layer.v_head_dim))
        else:
            o = torch.empty_like(q)
        cache_loc = (
            forward_batch.out_cache_loc
            if not layer.is_cross_attention
            else forward_batch.encoder_out_cache_loc
        )
        key_buffer = self.kv_layers.read(layer.layer_id).key()
        value_buffer = self.kv_layers.read(layer.layer_id).value()
        if save_kv_cache and k is not None and v is not None:
            # Cross-attention never writes to the SWA pool, so only thread the
            # full->SWA location for non-cross-attention layers.
            swa_loc = None if layer.is_cross_attention else self.swa_out_cache_loc
            write_loc = KVWriteLoc(
                cache_loc, window_locs=window_write_locs(self.runner_ids, swa_loc)
            )
            if not self.use_mla and key_buffer.dtype == torch.float8_e4m3fn:
                self.kv_layers.layer(layer.layer_id).store(
                    layer,
                    write_loc,
                    k,
                    v,
                    k_scale=layer.k_scale_float,
                    v_scale=layer.v_scale_float,
                )
            else:
                self.kv_layers.layer(layer.layer_id).store(layer, write_loc, k, v)

        # Precomputed once per forward pass in init_forward_metadata (spec
        # verify batches carry no extend_* fields; see _build_extend_metadata).
        seq_lens, extend_seq_lens, extend_start_loc, tree_mask = self.extend_metadata

        _, max_extend_len = self.forward_metadata
        if seq_lens.dtype != torch.int64:
            seq_lens = seq_lens.to(torch.int64)

        key_scale = layer.k_scale_float or 1.0
        value_scale = layer.v_scale_float or 1.0
        is_causal = True
        if layer.is_cross_attention or layer.attn_type == AttentionType.ENCODER_ONLY:
            is_causal = False

        # Gemma4's KV-shared layers pass k=v=None - the layer they share with
        # already wrote their extend K/V to the cache
        req_to_token = self.req_to_token_pool.req_to_token
        req_pool_indices = forward_batch.req_pool_indices
        if self._is_swa_layer(layer.layer_id) and not layer.is_cross_attention:
            full_to_swa_mapping = self.full_to_swa_index_mapping
            assert full_to_swa_mapping is not None, (
                f"Layer {layer.layer_id} is an SWA layer, but full_to_swa_index_mapping is None."
            )
        else:
            full_to_swa_mapping = None
        extend_args = (
            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
            k,
            v,
            o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
            key_buffer,
            value_buffer,
            key_scale,
            value_scale,
            req_to_token,
            req_pool_indices,
            seq_lens,
            extend_seq_lens,
            extend_start_loc,
            max_extend_len,
            layer.scaling,
            layer.logit_cap,
            layer.is_cross_attention,
            layer.sliding_window_size + 1,
            forward_batch.encoder_lens,
            sinks,
            tree_mask,
            is_causal,
        )
        if full_to_swa_mapping is None:
            self.extend_attention_fwd(*extend_args)
        else:
            self.extend_attention_fwd(*extend_args, full_to_swa_mapping)
        return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        sinks=None,
    ):
        if self.draft_decode_metadata is not None:
            req_to_token, seq_lens, req_pool_indices = self.draft_decode_metadata
        else:
            req_to_token = self.req_to_token_pool.req_to_token
            req_pool_indices = forward_batch.req_pool_indices
            seq_lens = forward_batch.seq_lens

        q = q.reshape(-1, layer.tp_q_head_num * layer.qk_head_dim)
        if seq_lens.dtype != torch.int64:
            seq_lens = seq_lens.to(torch.int64)

        if layer.v_head_dim == self.v_head_dim and layer.tp_q_head_num == self.num_head:
            attn_logits, _ = self.forward_metadata
        else:
            # This layer's shape differs from the model-wide metadata buffer -
            # size from the same seq_lens the kernel derives num_seqs from
            attn_logits = self._get_attn_logits_buffer(
                seq_lens.shape[0], layer.tp_q_head_num, layer.v_head_dim
            )

        if layer.qk_head_dim != layer.v_head_dim:
            o = q.new_empty((q.shape[0], layer.tp_q_head_num * layer.v_head_dim))
        else:
            o = torch.empty_like(q)
        key_buffer = self.kv_layers.read(layer.layer_id).key()
        value_buffer = self.kv_layers.read(layer.layer_id).value()
        key_scale = layer.k_scale_float or 1.0
        value_scale = layer.v_scale_float or 1.0
        cache_loc = (
            forward_batch.out_cache_loc
            if not layer.is_cross_attention
            else forward_batch.encoder_out_cache_loc
        )
        if (
            save_kv_cache
            and k is not None
            and v is not None
            and key_buffer.dtype == torch.float8_e4m3fn
        ):
            swa_loc = None if layer.is_cross_attention else self.swa_out_cache_loc
            self.kv_layers.layer(layer.layer_id).store(
                layer,
                KVWriteLoc(
                    cache_loc, window_locs=window_write_locs(self.runner_ids, swa_loc)
                ),
                k,
                v,
                k_scale=layer.k_scale_float,
                v_scale=layer.v_scale_float,
            )
            k = None
            v = None
        if self._is_swa_layer(layer.layer_id) and not layer.is_cross_attention:
            # When k/v survive the block above the kernel writes them itself, so
            # the write location needs the same translation set_kv_buffer got.
            cache_loc = self.swa_out_cache_loc
            full_to_swa_mapping = self.full_to_swa_index_mapping
            assert full_to_swa_mapping is not None, (
                f"Layer {layer.layer_id} is an SWA layer, but full_to_swa_index_mapping is None."
            )
        else:
            full_to_swa_mapping = None
        decode_args = (
            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
            key_buffer,
            value_buffer,
            key_scale,
            value_scale,
            o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
            k,
            v,
            cache_loc,
            attn_logits,
            req_to_token,
            req_pool_indices,
            seq_lens,
            layer.scaling,
            layer.logit_cap,
            layer.is_cross_attention,
            layer.sliding_window_size + 1,
            forward_batch.encoder_lens,
            sinks,
        )
        if full_to_swa_mapping is None:
            self.decode_attention_fwd(*decode_args)
        else:
            self.decode_attention_fwd(*decode_args, full_to_swa_mapping)
        return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)

    def _get_attn_logits_buffer(
        self, num_seqs: int, num_heads: int, v_head_dim: int
    ) -> torch.Tensor:
        key = (num_heads, v_head_dim)
        buffer = self._attn_logits_buffers.get(key)
        if buffer is None or buffer.shape[0] < num_seqs:
            # decode_attention_cpu writes every element it later reads, so the
            # buffer needs no initialization and can be reused; it only grows.
            buffer = torch.empty(
                (num_seqs, num_heads, self.num_kv_splits, v_head_dim + 1),
                dtype=torch.float32,
                device=self.device,
            )
            self._attn_logits_buffers[key] = buffer
        return buffer[:num_seqs]


class IntelAMXMultiStepDraftBackend:
    """
    Wrap multiple intel amx attention backends as one for multiple consecutive
    draft decoding steps.
    """

    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
    ):
        from sgl_kernel import build_draft_decode_metadata_cpu

        self.build_draft_decode_metadata = build_draft_decode_metadata_cpu
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.attn_backends: list[IntelAMXAttnBackend] = []
        for _ in range(self.speculative_num_steps - 1):
            self.attn_backends.append(IntelAMXAttnBackend(model_runner))
        self.device = model_runner.device

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        num_seqs = forward_batch.batch_size
        topk = self.topk
        bs = num_seqs * topk
        num_steps = self.speculative_num_steps
        req_to_token = self.attn_backends[0].req_to_token_pool.req_to_token
        seq_lens = forward_batch.seq_lens
        num_head = self.attn_backends[0].num_head
        v_head_dim = self.attn_backends[0].v_head_dim
        device = self.device

        # Build expanded req_to_token via C++ kernel
        req_to_token_draft = self.build_draft_decode_metadata(
            req_to_token,
            forward_batch.req_pool_indices,
            seq_lens,
            topk,
            num_steps,
            self.attn_backends[0].max_kv_len,
        )

        req_pool_indices_expanded = torch.arange(bs, dtype=torch.int64, device=device)

        num_kv_splits = self.attn_backends[0].num_kv_splits
        for step in range(num_steps - 1):
            # Each candidate sees prefix + (step + 1) draft tokens.
            seq_lens_expanded = seq_lens.repeat_interleave(topk) + step + 1
            attn_logits = torch.zeros(
                (bs, num_head, num_kv_splits, v_head_dim + 1),
                dtype=torch.float32,
                device=device,
            )
            self.attn_backends[step].forward_metadata = (attn_logits, None)
            self.attn_backends[step].draft_decode_metadata = (
                req_to_token_draft,
                seq_lens_expanded,
                req_pool_indices_expanded,
            )
