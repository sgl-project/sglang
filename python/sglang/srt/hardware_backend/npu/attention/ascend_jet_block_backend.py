from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
import torch_npu

from sglang.kernels.ops.mamba.jet_recurrent import jet_recurrent_update
from sglang.kernels.ops.mamba.jet_short_conv import store_jet_state
from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
    FULL_ATTENTION_WINDOW,
    AscendAttnBackend,
    _cp_allgather_and_save_kv_npu,
)
from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (
    AscendMambaAttnBackendBase,
)
from sglang.srt.layers.logprob_processor import InputLogprobProcessor
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.models.jet_nemotron import DynamicShortConvolution, JetBlock


class AscendJetBlockAttnBackend(AscendMambaAttnBackendBase):
    """Ascend state and linear attention for JetBlock layers."""

    def __init__(self, model_runner: "ModelRunner"):
        super().__init__(model_runner)
        conv_shape = self.req_to_token_pool.mamba_pool.mamba_cache.conv[0].shape
        self.conv_states_shape = torch.Size(
            (*conv_shape[:-2], conv_shape[-1], conv_shape[-2])
        )
        self.graph_mode = False

    def init_forward_metadata(self, forward_batch: "ForwardBatch"):
        if forward_batch.forward_mode.is_draft_extend_v2():
            return
        super().init_forward_metadata(forward_batch)
        metadata = self.forward_metadata
        if metadata.track_conv_indices is not None:
            rows = metadata.mamba_track_mask_indices
            if rows is None:
                rows = forward_batch.mamba_track_mask.nonzero(as_tuple=True)[0]
            metadata.conv_states_mask_indices = metadata.mamba_track_indices[rows]
        self.graph_mode = False

    def init_forward_metadata_out_graph(
        self, forward_batch: "ForwardBatch", in_capture: bool = False
    ):
        if forward_batch.forward_mode.is_draft_extend_v2():
            return
        super().init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)
        self.graph_mode = True

    @staticmethod
    def _eager_convolution(
        convolution: "DynamicShortConvolution",
        x,
        *,
        conv_state,
        generator_input,
        seq_lens,
    ):
        num_tokens = x.shape[0]
        if num_tokens == 0:
            return x, conv_state

        # Ragged windows stay on device: Python slices with device scalars
        # synchronize the forward stream and stall overlapped scheduling.
        seq_lens = seq_lens.to(device=x.device, dtype=torch.long)
        batch_size = seq_lens.numel()
        window = convolution.kernel_size - 1
        starts = seq_lens.cumsum(0) - seq_lens
        seq_ids = torch.repeat_interleave(
            torch.arange(batch_size, device=x.device),
            seq_lens,
            output_size=num_tokens,
        )
        history = conv_state.transpose(1, 2).reshape(-1, convolution.hidden_size)
        values = torch.cat((history, x), dim=0)
        history_size = batch_size * window
        token_offsets = torch.arange(num_tokens, device=x.device) - starts[seq_ids]
        positions = token_offsets[:, None] + torch.arange(-window, 1, device=x.device)
        indices = torch.where(
            positions < 0,
            seq_ids[:, None] * window + positions + window,
            history_size + starts[seq_ids, None] + positions,
        )
        inputs = values[indices].transpose(1, 2)
        kernels = convolution.kernel_generator(generator_input).reshape(
            num_tokens, convolution.hidden_size, convolution.kernel_size
        )
        out = F.silu((inputs * kernels).sum(dim=-1))

        positions = seq_lens[:, None] + torch.arange(-window, 0, device=x.device)
        indices = torch.where(
            positions < 0,
            torch.arange(batch_size, device=x.device)[:, None] * window
            + positions
            + window,
            history_size + starts[:, None] + positions,
        )
        return out, values[indices].transpose(1, 2)

    @staticmethod
    def _decode_graph_convolution(
        convolution: "DynamicShortConvolution", x, generator_input, conv_cache, slots
    ):
        # Slot zero is scratch storage for padded rows and must never be written.
        history = conv_cache.index_select(0, slots.clamp_min(0).long())
        values = torch.cat((history, x.unsqueeze(-1)), dim=-1)
        kernels = convolution.kernel_generator(generator_input).reshape(
            x.shape[0], convolution.hidden_size, convolution.kernel_size
        )
        output = F.silu((values * kernels).sum(dim=-1))
        store_jet_state(conv_cache, values[..., 1:], slots)
        return output

    @staticmethod
    def _gated_rms_norm(norm, x: torch.Tensor, z: torch.Tensor | None = None):
        # The Triton gated-norm tile for Jet's heads exceeds the 910B4 UB.
        out = torch_npu.npu_rms_norm(x.float(), norm.weight.float(), norm.eps)[0]
        if z is not None:
            out = out * F.silu(z.float())
        return out.to(x.dtype)

    def forward_decode(
        self, layer, forward_batch, mixed_qkv, a, b, *, hidden_states, z, **kwargs
    ):
        return self._forward_jet_block(
            layer,
            forward_batch,
            mixed_qkv,
            a,
            b,
            hidden_states=hidden_states,
            z=z,
            is_decode=True,
        )

    def forward_extend(
        self, layer, forward_batch, mixed_qkv, a, b, *, hidden_states, z, **kwargs
    ):
        return self._forward_jet_block(
            layer,
            forward_batch,
            mixed_qkv,
            a,
            b,
            hidden_states=hidden_states,
            z=z,
            is_decode=False,
        )

    def _forward_jet_block(
        self,
        layer: "JetBlock",
        forward_batch: "ForwardBatch",
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        hidden_states: torch.Tensor,
        z: torch.Tensor,
        is_decode: bool,
    ) -> torch.Tensor:
        q, k, v = mixed_qkv.split(
            (layer.total_k_dim, layer.total_k_dim, layer.total_v_dim), dim=-1
        )
        q = F.silu(q).unflatten(-1, (layer.num_heads, layer.head_k_dim))
        k = F.silu(k).unflatten(-1, (layer.num_heads, layer.head_k_dim))
        g = -layer.A_log.float().exp() * F.softplus(a.float() + layer.dt_bias)
        beta = b.sigmoid()
        z = z.unflatten(-1, (layer.num_heads, layer.head_v_dim))

        metadata = self.forward_metadata
        layer_cache = self.state_layer_cache(layer.layer_id)
        conv_cache = layer_cache.conv[0]
        assert isinstance(conv_cache, torch.Tensor)
        if conv_cache.shape[-2] == layer.conv_size - 1:
            conv_cache = conv_cache.transpose(1, 2)
        conv_cache = conv_cache[:, -layer.total_v_dim :, :]
        ssm_states = layer_cache.temporal
        cache_indices = metadata.mamba_cache_indices
        graph_decode = self.graph_mode and is_decode
        if graph_decode:
            cache_indices = torch.where(cache_indices > 0, cache_indices, -1)
            v = self._decode_graph_convolution(
                layer.dynamic_conv1d, v, hidden_states, conv_cache, cache_indices
            )
        else:
            seq_lens = forward_batch.extend_seq_lens
            if seq_lens is None:
                seq_lens = torch.ones(
                    forward_batch.batch_size, dtype=torch.long, device=v.device
                )
            conv_v, new_state = self._eager_convolution(
                layer.dynamic_conv1d,
                v,
                conv_state=conv_cache[cache_indices],
                generator_input=hidden_states,
                seq_lens=seq_lens,
            )
            conv_cache[cache_indices] = new_state
            if metadata.track_conv_indices is not None:
                conv_cache[metadata.conv_states_mask_indices] = v[
                    metadata.track_conv_indices
                ].transpose(1, 2)
            v = conv_v

        h_track_buf = None
        if metadata.track_ssm_h_src is not None and metadata.track_ssm_h_src.numel():
            h_track_buf = ssm_states.new_empty(
                (cache_indices.numel(), *ssm_states.shape[1:])
            )

        # Independent one-token sequences give padded graph rows defined outputs.
        token_dim = 1 if graph_decode else 0
        output = jet_recurrent_update(
            q=q.unsqueeze(token_dim),
            k=k.unsqueeze(token_dim),
            v=v.unflatten(-1, (layer.num_heads, layer.head_v_dim)).unsqueeze(token_dim),
            g=g.unsqueeze(token_dim),
            beta=beta.unsqueeze(token_dim),
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=None if graph_decode else metadata.query_start_loc,
            use_qk_l2norm_in_kernel=True,
            h_track_buf=h_track_buf,
            track_chunk_idx=metadata.track_chunk_idx
            if h_track_buf is not None
            else None,
            track_chunk_size=self.mamba_chunk_size,
        ).squeeze(token_dim)
        if is_decode:
            self._track_mamba_state_decode(
                forward_batch,
                layer_cache.conv[0],
                ssm_states,
                cache_indices,
                layer_id=layer.layer_id,
            )
        elif metadata.track_ssm_final_src is not None:
            self._track_mamba_state_extend(
                forward_batch, None, ssm_states, metadata, h_track_buf=h_track_buf
            )
        return self._gated_rms_norm(layer.o_norm, output, z)


class _JetInputLogprobProcessor(InputLogprobProcessor):
    def __init__(self, vocab_size):
        super().__init__(vocab_size)
        # Ascend aliases is_cuda. Use the native log_softmax path.
        self.enable_fast_input_logprobs = False

    def _can_borrow_logprob_memory(self, chunk_size, borrow_logits):
        return False


class _AscendJetBlockFullAttnBackend(AscendAttnBackend):
    """FIA for Jet's full and sliding-window layers in a shared KV pool."""

    def __init__(self, model_runner: "ModelRunner"):
        super().__init__(model_runner)
        self.use_fia = True
        self.needs_cpu_seq_lens = True
        model = getattr(model_runner, "model", None)
        logits = getattr(getattr(model, "llm", model), "logits_processor", None)
        if logits is not None:
            logits.input_logprob_processor = _JetInputLogprobProcessor(
                logits.vocab_size
            )

    def _save_jet_kv(self, layer, batch, k, v):
        window_locs = window_write_locs(
            self.runner_ids, self.forward_metadata.swa_out_cache_loc
        )
        if (
            batch.forward_mode.is_context_parallel_extend()
            and batch.attn_cp_metadata is not None
            and self.attn_cp_size > 1
        ):
            _cp_allgather_and_save_kv_npu(
                batch,
                layer,
                k,
                v,
                self.attn_cp_size,
                self.token_to_kv_pool,
                window_locs=window_locs,
            )
        else:
            self.token_to_kv_pool.set_kv_buffer(
                layer, KVWriteLoc(batch.out_cache_loc, window_locs=window_locs), k, v
            )

    def _jet_paged_kv(self, layer):
        key = self.token_to_kv_pool.get_key_buffer(layer.layer_id).view(
            -1, self.page_size, layer.tp_k_head_num * layer.qk_head_dim
        )
        value = self.token_to_kv_pool.get_value_buffer(layer.layer_id).view(
            -1, self.page_size, layer.tp_v_head_num * layer.v_head_dim
        )
        return key, value

    def _jet_paged_fia(
        self,
        query,
        layer,
        q_lens,
        kv_lens,
        *,
        mask,
        input_layout="TND",
        block_table=None,
        sparse_mode=None,
        sinks=None,
        paged_kv=None,
    ):
        key, value = self._jet_paged_kv(layer) if paged_kv is None else paged_kv
        sliding = layer.sliding_window_size > -1
        if block_table is None:
            block_table = self.forward_metadata.block_tables
        if sparse_mode is None:
            sparse_mode = 4 if sliding else 3
        output, _ = torch_npu.npu_fused_infer_attention_score_v2(
            query=query,
            key=key,
            value=value,
            num_query_heads=layer.tp_q_head_num,
            num_key_value_heads=layer.tp_k_head_num,
            input_layout=input_layout,
            block_table=block_table,
            block_size=self.page_size,
            atten_mask=mask,
            actual_seq_qlen=q_lens,
            actual_seq_kvlen=kv_lens,
            sparse_mode=sparse_mode,
            pre_tokens=layer.sliding_window_size if sliding else FULL_ATTENTION_WINDOW,
            next_tokens=0,
            softmax_scale=layer.scaling,
            learnable_sink=sinks,
        )
        return output

    def forward_extend(
        self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs
    ):
        if (
            layer.sliding_window_size < 0
            or layer.is_cross_attention
            or forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
            or kwargs.get("topk_indices") is not None
            or kwargs.get("q_descale") is not None
        ):
            return super().forward_extend(
                q, k, v, layer, forward_batch, save_kv_cache, **kwargs
            )
        if save_kv_cache and k is not None and v is not None:
            self._save_jet_kv(layer, forward_batch, k, v)

        metadata = self.forward_metadata
        query = q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim)
        if self._can_use_tnd(layer):
            live_tokens = min(forward_batch.global_num_token_non_padded_cpu, len(query))
            out = self._jet_paged_fia(
                query[:live_tokens],
                layer,
                metadata.seq_lens_list_cumsum,
                metadata.seq_lens_cpu_int,
                mask=self.fia_mask,
                sinks=kwargs.get("sinks"),
            )
            if live_tokens < len(query):
                out = torch.cat(
                    (out, out.new_zeros((len(query) - live_tokens, *out.shape[1:]))),
                    dim=0,
                )
        else:
            kv_lens = forward_batch.seq_lens_cpu.tolist()
            out = q.new_empty((len(query), layer.tp_q_head_num, layer.v_head_dim))
            paged_kv = self._jet_paged_kv(layer)
            start = 0
            for row, length in enumerate(forward_batch.extend_seq_lens_cpu):
                if length:
                    stop = start + length
                    out[start:stop] = self._jet_paged_fia(
                        query[None, start:stop],
                        layer,
                        [length],
                        [kv_lens[row]],
                        input_layout="BSND",
                        block_table=metadata.block_tables[row : row + 1],
                        mask=self.fia_mask.unsqueeze(0),
                        paged_kv=paged_kv,
                    )[0]
                    start = stop
        return out.view(-1, layer.tp_q_head_num * layer.v_head_dim)

    def forward_decode(
        self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs
    ):
        if (
            layer.sliding_window_size < 0
            or (self.graph_mode and not self.enable_torch_compile)
            or getattr(layer, "is_cross_attention", False)
            or kwargs.get("sinks") is not None
            or kwargs.get("topk_indices") is not None
            or kwargs.get("q_descale") is not None
        ):
            return super().forward_decode(
                q, k, v, layer, forward_batch, save_kv_cache, **kwargs
            )
        if save_kv_cache and k is not None and v is not None:
            self._save_jet_kv(layer, forward_batch, k, v)
        metadata = self.forward_metadata
        # The mask span includes the query's own position.
        mask = self.ascend_attn_mask_builder.get_swa_mask(
            metadata.seq_lens,
            metadata.block_tables.shape[-1] * self.page_size,
            layer.sliding_window_size + 1,
        )
        out = self._jet_paged_fia(
            q.view(
                forward_batch.batch_size, -1, layer.tp_q_head_num, layer.qk_head_dim
            ),
            layer,
            [1] * len(metadata.seq_lens),
            self._jet_decode_kv_lens(),
            input_layout="BSND",
            mask=mask,
            sparse_mode=0,
        )
        return out.view(-1, layer.tp_q_head_num * layer.v_head_dim)

    def _jet_decode_kv_lens(self):
        metadata = self.forward_metadata
        if metadata.seq_lens_cpu_int is None:
            return metadata.seq_lens_cpu_list
        return metadata.seq_lens_cpu_int.cpu().int().tolist()

    def forward_decode_graph(
        self,
        q,
        k,
        v,
        layer,
        forward_batch,
        save_kv_cache=True,
        q_rope=None,
        k_rope=None,
        sinks=None,
        q_descale=None,
    ):
        if q_descale is not None:
            return super().forward_decode_graph(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache,
                q_rope=q_rope,
                k_rope=k_rope,
                sinks=sinks,
                q_descale=q_descale,
            )
        if save_kv_cache:
            self._save_jet_kv(layer, forward_batch, k, v)
        kv_lens = self._jet_decode_kv_lens()
        key, value = self._jet_paged_kv(layer)
        out = self._jet_paged_fia(
            q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim).contiguous(),
            layer,
            list(range(1, len(kv_lens) + 1)),
            kv_lens,
            mask=self.fia_mask.to(torch.int8),
            sinks=sinks,
            paged_kv=(key.contiguous(), value.contiguous()),
        )
        return out.view(-1, layer.tp_q_head_num * layer.v_head_dim)
