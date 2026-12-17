"""FP8 KV offload with quantized LIM and CopySFA on arch35."""

from __future__ import annotations

import torch
from sgl_kernel_npu.sparsity_driven_kv_offload import unidex_copy_inplace

from sglang.kernels.ops.attention.npu_copy_sfa import load_fp8_copy_sfa_operator
from sglang.kernels.ops.attention.npu_lim import load_fp8_lim_operator
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_budget import (
    FP8_KV_STORAGE_DTYPE,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_lim import (
    LIMDecodeAdapter,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_manager import (
    FusedSparseKVCacheManager,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.host_pool import (
    HostKVPool,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.prefill_kv_plan import (
    FP8PrefillPlan,
)
from sglang.srt.runtime_context import get_parallel


def copy_fp8_kv_rows(
    source, destination, src, dst, valid, *, src_ptr=None, dst_ptr=None
):
    """Copy packed FP8 KV rows without interpreting their fields."""
    unidex_copy_inplace(
        source.view(-1, source.shape[-1]),
        destination.view(-1, destination.shape[-1]),
        src.reshape(-1).long(),
        dst.reshape(-1).long(),
        valid.reshape(-1),
        1,
        1,
        block_dim=48,
        src_ptr=src_ptr,
        dst_ptr=dst_ptr,
    )


class FP8DecodeAdapter(LIMDecodeAdapter):
    _load_operator = staticmethod(load_fp8_lim_operator)

    def _run_operator(
        self,
        batch,
        width,
        *,
        query,
        weights,
        key,
        slot_pool,
        query_scale,
        key_scale,
    ):
        rows = batch * width
        self.operator(
            query=query[:rows].contiguous(),
            weights=weights[:rows].contiguous(),
            key=key,
            query_scale=query_scale[:rows].contiguous(),
            key_scale=key_scale,
            block_table=self.block_table[:batch],
            query_ends=self.query_ends[width - 1, :batch],
            lengths=self._pre_lengths[:batch],
            cache_tokens=self._pre_cache_sizes[:batch],
            request_state=self._pre_states[:batch],
            pool_entries=self.resident_safe_slots[:batch],
            slot_pool=slot_pool,
            topk_sources=self.source_ids[:rows],
            topk_slots=self.device_slots[:rows],
            topk_miss_counts=self.topk_misses[:rows],
            miss_sources=self.miss_sources[:batch],
            miss_slots=self.miss_slots[:batch],
            miss_counts=self.miss_counts[:batch],
        )


class FP8SparseKVCacheManager(FusedSparseKVCacheManager):
    uses_fp8_kv = True
    prefill_packed: torch.Tensor | None = None
    _decode_adapter_cls = FP8DecodeAdapter
    _load_copy_sfa_operator = staticmethod(load_fp8_copy_sfa_operator)

    def _init_host_pool(self) -> None:
        self.host_pool = HostKVPool(
            tokens=self.host_token_capacity,
            layers=self.layer_num,
            page_size=self.page_size,
            head_num=1,
            widths=(self.budget.kv_bytes_per_token,),
            dtype=FP8_KV_STORAGE_DTYPE,
            device=self.device,
            group=get_parallel().attn_tp_group,
        )
        (self.host_kv_buffer,) = self.host_pool.buffers
        self.dev_ptr_list = [
            self.host_pool.device_address(buf) for buf in self.host_kv_buffer
        ]

    def offload_v2(self, k, k_rope, layer, forward_batch, *, offload_rows=None):
        from sglang.srt.hardware_backend.npu.kv_capability import (
            DSA_KV_QUANT_BLOCK_SIZE,
        )
        from sglang.srt.hardware_backend.npu.memory_pool_npu import (
            pack_dsa_quant_kv_cache,
        )

        layer_index = layer.layer_id - self.start_layer
        packed = pack_dsa_quant_kv_cache(
            k,
            k_rope,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            quant_block_size=DSA_KV_QUANT_BLOCK_SIZE,
            dtype=torch.float8_e4m3fn,
        )
        current = packed.view(FP8_KV_STORAGE_DTYPE)
        if offload_rows is None:
            offload_rows = self.prepare_offload_rows(k.shape[0], forward_batch)
        src, dst, positions, valid = offload_rows
        if self.host_pool.rank == 0:
            copy_fp8_kv_rows(
                current,
                self.host_kv_buffer[layer_index],
                src,
                dst,
                valid,
                dst_ptr=self.dev_ptr_list[layer_index],
            )
        self.host_pool.publish()

        if forward_batch.forward_mode.is_extend_without_speculative():
            requests = forward_batch.req_pool_indices[: forward_batch.batch_size].to(
                torch.long
            )
            self.resident_pool.short_resident_end[layer_index].index_fill_(
                0, requests, -1
            )
        return current, positions, valid

    def get_packed_prefill_kv(
        self, layer_id: int, plan: FP8PrefillPlan, *, cacheable: bool, first_use: bool
    ) -> torch.Tensor:
        """Gather one layer's Host KV into the paged input for quantized SFA."""
        host_kv = self.host_kv_buffer[layer_id - self.start_layer]
        workspace = self.prefill_packed if cacheable else None
        if workspace is not None and 0 < plan.total_pages <= workspace.shape[0]:
            packed = workspace[: plan.total_pages]
            # Every layer overwrites the same valid rows, so clear padding only once.
            if first_use:
                packed.zero_()
        else:
            packed = host_kv.new_zeros(
                (
                    max(1, plan.total_pages),
                    self.page_size,
                    1,
                    self.budget.kv_bytes_per_token,
                ),
                device=self.device,
            )
        if plan.total_pages:
            copy_fp8_kv_rows(
                host_kv,
                packed,
                plan.source,
                plan.destination,
                plan.valid,
                src_ptr=self.dev_ptr_list[layer_id - self.start_layer],
            )
        return packed.view(torch.float8_e4m3fn)

    def _run_copy_sfa(
        self, layer, query_nope, query_rope, plan, current_inputs, *, batch, output
    ) -> None:
        layer_index = layer.layer_id - self.start_layer
        rows = output.shape[0]
        current, positions, valid = current_inputs
        resident_pool = self.resident_pool
        self._copy_sfa_operator(
            query_nope,
            query_rope,
            resident_pool.device_k_buffer[layer_index].view(
                -1, self.page_size, 1, self.budget.kv_bytes_per_token
            ),
            self.host_kv_buffer[layer_index],
            self.dev_ptr_list[layer_index],
            self.planner_hbm_block_table[:batch],
            self.lim_adapter.block_table[:batch],
            plan.device_slots.unsqueeze(1),
            plan.source_ids.unsqueeze(1),
            plan.topk_misses,
            self.lim_adapter.query_ends[plan.query_width - 1, :batch],
            self.lim_adapter.actual_seq_lengths_kv[:batch],
            self.lim_adapter._pre_cache_sizes[:batch],
            plan.miss_sources,
            plan.miss_slots,
            plan.miss_counts,
            layer.scaling,
            output,
            current=current[:rows],
            positions=positions[:rows],
            current_valid=valid[:rows],
            request_slots=plan.request_safe_slots,
            req_to_token=self.req_to_token_pool.req_to_token,
            resident_end=resident_pool.short_resident_end[
                layer_index, : self.actual_request_rows
            ],
            native_lim_plan=True,
        )
