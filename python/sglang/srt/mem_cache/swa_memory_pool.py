import logging
from typing import Dict, List, Optional, Tuple

import torch

from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.memory.views import LabeledCpuCopy
from sglang.srt.mem_cache.kv.router import KVLayerRouter
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    KVCache,
    MHATokenToKVPool,
    MLATokenToKVPool,
    unwrap_write_loc,
)
from sglang.srt.mem_cache.utils import maybe_init_custom_mem_pool

logger = logging.getLogger(__name__)
GB = 1024 * 1024 * 1024


def filter_window_cpu_copy(window_pool, *, swa_kv_cpu, row_mask: torch.Tensor):
    """The rows of a window sub-pool's CPU copy that ``row_mask`` keeps, rechunked
    as the sub-pool chunks its copies."""
    if swa_kv_cpu is None:
        return None
    if row_mask is None or bool(torch.all(row_mask).item()):
        return swa_kv_cpu

    chunk_size = getattr(window_pool, "cpu_offloading_chunk_size", len(row_mask))
    if isinstance(swa_kv_cpu, LabeledCpuCopy):
        layers = filter_window_cpu_copy(
            window_pool, swa_kv_cpu=swa_kv_cpu.layers, row_mask=row_mask
        )
        labels = torch.cat(swa_kv_cpu.labels)[row_mask]
        return LabeledCpuCopy(layers, list(labels.split(chunk_size)))

    filtered = []
    for layer_chunks in swa_kv_cpu:
        if len(layer_chunks) == 0:
            filtered.append([])
            continue

        # A chunk is whatever the sub-pool produced: k/v, plus the block
        # scales for a quantized pool. Filter every tensor it carries.
        num_tensors = len(layer_chunks[0])
        tensors = [
            torch.cat([chunk[t] for chunk in layer_chunks], dim=0)[row_mask]
            for t in range(num_tensors)
        ]

        filtered_layer = []
        for i in range(0, len(tensors[0]), chunk_size):
            filtered_layer.append([t[i : i + chunk_size] for t in tensors])
        filtered.append(filtered_layer)
    return filtered


class SWAKVPool(BaseSWAKVPool):
    """Hybrid full/SWA cache composed from independently configurable pools.

    The default remains two MHA pools. Supplying ``full_kv_pool_class`` and
    ``swa_kv_pool_class`` enables other KV cache families, including MLA/DSA,
    without adding model-specific behavior to the pool selector.
    """

    kv_label_routing = "full_and_window"

    def __init__(
        self,
        size: int,
        size_swa: int,
        page_size: int,
        dtype: torch.dtype,
        head_num: int,
        head_dim: int,
        swa_attention_layer_ids: List[int],
        full_attention_layer_ids: List[int],
        device: str,
        token_to_kv_pool_class: KVCache = MHATokenToKVPool,
        full_kv_pool_class: Optional[type] = None,
        swa_kv_pool_class: Optional[type] = None,
        full_kv_pool_kwargs: Optional[dict] = None,
        swa_kv_pool_kwargs: Optional[dict] = None,
        enable_memory_saver: bool = False,
        swa_dtype: Optional[torch.dtype] = None,
        **kwargs,
    ):
        self.size = size
        self.size_swa = size_swa
        # ``dtype`` is the full-attention sub-pool's; ``swa_dtype`` overrides it
        # for the sliding-window sub-pool (--kv-cache-dtype-skip-layers).
        self.dtype = dtype
        self.swa_dtype = swa_dtype if swa_dtype is not None else dtype
        self.head_num = head_num
        self.head_dim = head_dim
        self.device = device
        self.swa_layer_nums = len(swa_attention_layer_ids)
        self.full_layer_nums = len(full_attention_layer_ids)
        self.layer_num = self.full_layer_nums + self.swa_layer_nums
        # Layer ids are global under pipeline parallelism; start at this stage's first.
        self.start_layer = min(
            [*swa_attention_layer_ids, *full_attention_layer_ids], default=0
        )
        self.page_size = page_size
        self.layer_transfer_counter = None

        # for disagg with nvlink
        self.enable_custom_mem_pool, self.custom_mem_pool, _ = (
            maybe_init_custom_mem_pool(device=self.device)
        )

        full_kv_pool_class = full_kv_pool_class or token_to_kv_pool_class
        swa_kv_pool_class = swa_kv_pool_class or token_to_kv_pool_class
        # Both sub-pools must allocate inside the torch_memory_saver region, otherwise
        # release_memory_occupation(kv_cache) cannot unmap the KV cache of SWA models
        # and a colocated trainer never gets that memory back.
        common_kwargs = {
            "page_size": page_size,
            "enable_memory_saver": enable_memory_saver,
            "device": device,
        }
        if full_kv_pool_kwargs is None:
            full_kv_pool_kwargs = {
                **common_kwargs,
                "head_num": head_num,
                "head_dim": head_dim,
                "allocation_label": "Full",
                **kwargs,
            }
            full_kv_pool_kwargs.pop("swa_head_num", None)
            full_kv_pool_kwargs.pop("swa_head_dim", None)
            full_kv_pool_kwargs.pop("swa_v_head_dim", None)
        if swa_kv_pool_kwargs is None:
            swa_kv_pool_kwargs = {
                **common_kwargs,
                "head_num": head_num,
                "head_dim": head_dim,
                "allocation_label": "SWA",
                **kwargs,
            }

        self.full_kv_pool = full_kv_pool_class(
            size=size,
            dtype=dtype,
            layer_num=self.full_layer_nums,
            **full_kv_pool_kwargs,
        )
        self.swa_kv_pool = swa_kv_pool_class(
            size=size_swa,
            dtype=swa_dtype if swa_dtype is not None else dtype,
            layer_num=self.swa_layer_nums,
            **swa_kv_pool_kwargs,
        )
        for pool, layer_ids in (
            (self.full_kv_pool, full_attention_layer_ids),
            (self.swa_kv_pool, swa_attention_layer_ids),
        ):
            if isinstance(pool, MHATokenToKVPool):
                pool.model_layer_ids = tuple(layer_ids)
        self.dsa_kv_cache_store_fp8 = False
        self.kv_scale_ue8m0 = False
        self.kv_cache_dim = None
        self.index_head_dim = None
        if isinstance(self.full_kv_pool, MLATokenToKVPool):
            self.dsa_kv_cache_store_fp8 = self.full_kv_pool.dsa_kv_cache_store_fp8
            self.kv_scale_ue8m0 = self.full_kv_pool.kv_scale_ue8m0
            self.kv_cache_dim = self.full_kv_pool.kv_cache_dim
        if isinstance(self.full_kv_pool, DSATokenToKVPool):
            self.index_head_dim = self.full_kv_pool.index_head_dim
        # {layer_id: (index, is_swa_layer)}
        self.layers_mapping: Dict[int, Tuple[int, bool]] = {}
        for full_attn_layer_id, global_layer_id in enumerate(full_attention_layer_ids):
            self.layers_mapping[global_layer_id] = (full_attn_layer_id, False)
        for swa_layer_id, global_layer_id in enumerate(swa_attention_layer_ids):
            self.layers_mapping[global_layer_id] = (swa_layer_id, True)
        self.full_to_swa_index_mapping: Optional[torch.Tensor] = None

        k_size, v_size = self.get_kv_size_bytes()
        self.mem_usage = (k_size + v_size) / GB
        logger.info(
            f"SWAKVPool {'VA upper bound' if self.post_capture_active else 'mem usage'}: {self.mem_usage:.2f} GB, swa size: {self.size_swa}, full size: {self.size}"
        )

    @property
    def post_capture_active(self) -> bool:
        """True iff the sub-pools took the post-capture VA-backed path (both share the flag)."""
        return self.full_kv_pool.post_capture_active

    @property
    def post_capture_backed_bytes(self) -> int:
        """Physically-backed KV bytes across both sub-pools (post-capture only)."""
        return (
            self.full_kv_pool.post_capture_backed_bytes
            + self.swa_kv_pool.post_capture_backed_bytes
        )

    def ensure_backed_tokens(self, num_tokens: int) -> None:
        self.full_kv_pool.ensure_backed_tokens(num_tokens)
        self.swa_kv_pool.ensure_backed_tokens(num_tokens)

    def finalize_backing(self, config) -> None:
        """Back both sub-pools to their post-capture final sizes and record them."""
        self.full_kv_pool._finalize_backing_tokens(config.full_max_total_num_tokens)
        self.swa_kv_pool._finalize_backing_tokens(config.swa_max_total_num_tokens)
        self.size = int(config.full_max_total_num_tokens)
        self.size_swa = int(config.swa_max_total_num_tokens)

    def register_mapping(self, full_to_swa_index_mapping: torch.Tensor):
        self.full_to_swa_index_mapping = full_to_swa_index_mapping

    def register_layer_transfer_counter(self, layer_transfer_counter):
        # Wait happens at this wrapper. Inner pools must not wait again.
        self.layer_transfer_counter = layer_transfer_counter
        self.full_kv_pool.register_layer_transfer_counter(None)
        self.swa_kv_pool.register_layer_transfer_counter(None)

    def _wait_for_layer(self, layer_id: int):
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)

    def _build_layer_router(self) -> KVLayerRouter:
        # Each side is indexed 0..n-1 in its own layer order, the index this
        # pool's forwarding passes the side (`layers_mapping`).
        full, swa = {}, {}
        for layer_id, (index, is_swa_layer) in self.layers_mapping.items():
            (swa if is_swa_layer else full)[layer_id] = index
        return KVLayerRouter.from_layer_maps(
            self,
            [
                (IdSpaceKind.FULL, self.full_kv_pool, full),
                (IdSpaceKind.SLIDING_WINDOW, self.swa_kv_pool, swa),
            ],
        )

    def get_kv_size_bytes(self):
        def split_size(pool):
            size = pool.get_kv_size_bytes()
            return size if isinstance(size, tuple) else (size, 0)

        k_size, v_size = split_size(self.full_kv_pool)
        k_size_swa, v_size_swa = split_size(self.swa_kv_pool)
        return k_size + k_size_swa, v_size + v_size_swa

    def is_mla(self) -> bool:
        return isinstance(self.full_kv_pool, MLATokenToKVPool) and isinstance(
            self.swa_kv_pool, MLATokenToKVPool
        )

    def get_contiguous_buf_infos(self):
        full_kv_data_ptrs, full_kv_data_lens, full_kv_item_lens = (
            self.full_kv_pool.get_contiguous_buf_infos()
        )
        return (
            full_kv_data_ptrs,
            full_kv_data_lens,
            full_kv_item_lens,
        )

    def get_kv_scale_buf_infos(self):
        return self.full_kv_pool.get_kv_scale_buf_infos()

    def get_state_buf_infos(self):
        swa_kv_data_ptrs, swa_kv_data_lens, swa_kv_item_lens = (
            self.swa_kv_pool.get_contiguous_buf_infos()
        )

        return swa_kv_data_ptrs, swa_kv_data_lens, swa_kv_item_lens

    def get_key_buffer(self, layer_id: int):
        self._wait_for_layer(layer_id)
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        if is_swa_layer:
            return self.swa_kv_pool.get_key_buffer(layer_id_pool)
        else:
            return self.full_kv_pool.get_key_buffer(layer_id_pool)

    def get_value_buffer(self, layer_id: int):
        self._wait_for_layer(layer_id)
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        if is_swa_layer:
            return self.swa_kv_pool.get_value_buffer(layer_id_pool)
        else:
            return self.full_kv_pool.get_value_buffer(layer_id_pool)

    def get_v_head_dim(self):
        # The FULL side's dim, as HybridLinearKVPool.get_v_head_dim(): a caller
        # asking a pool for "the" v_head_dim wants the full-attention geometry.
        # A window-only pool (a sliding-window MTP depth) has no full side;
        # its swa side is the only geometry there is.
        # `start_layer`, not 0, so pipeline parallelism (start_layer > 0) works,
        # and because layer 0 need not be a full-attention layer.
        lead = self.full_kv_pool if self.full_layer_nums > 0 else self.swa_kv_pool
        return lead.get_value_buffer(lead.start_layer).shape[-1]

    def get_kv_buffer(self, layer_id: int):
        self._wait_for_layer(layer_id)
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        if is_swa_layer:
            return self.swa_kv_pool.get_kv_buffer(layer_id_pool)
        else:
            return self.full_kv_pool.get_kv_buffer(layer_id_pool)

    def get_kv_scale_buffer(self, layer_id: int):
        self._wait_for_layer(layer_id)
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        if is_swa_layer:
            return self.swa_kv_pool.get_kv_scale_buffer(layer_id_pool)
        else:
            return self.full_kv_pool.get_kv_scale_buffer(layer_id_pool)

    def get_raw_kv_buffer(
        self, layer_id: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self._wait_for_layer(layer_id)
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        pool = self.swa_kv_pool if is_swa_layer else self.full_kv_pool
        return pool.get_raw_kv_buffer(layer_id_pool)

    def get_dequant_workspace(self):
        # Return the dequant workspace of the pool the next layer will use.
        # FlashInfer's prefill path asks the pool for a view immediately before
        # calling get_flashinfer_dequant_workspace_kv_buffer with the same
        # layer; route by kind is done inside that method.  Callers that need
        # "the" workspace ask the full side (as the full attention does).
        return self.full_kv_pool.get_dequant_workspace()

    def get_flashinfer_dequant_workspace_kv_buffer(
        self,
        layer,
        req_to_token,
        req_pool_indices_cpu,
        extend_prefix_lens_cpu,
        extend_seq_lens_cpu,
        page_size,
        **kwargs,
    ):
        self._wait_for_layer(layer.layer_id)
        layer_id_pool, is_swa_layer = self.layers_mapping[layer.layer_id]
        if is_swa_layer:
            # A sliding-window sub-pool stores its tokens in SWA ids and a
            # window layer only reads the prefix's last window tokens (plus
            # the current chunk when not ragged): dequantize exactly that
            # tail, translated into the sub-pool's own ids.
            return self.swa_kv_pool.get_flashinfer_dequant_workspace_kv_buffer(
                layer,
                req_to_token,
                req_pool_indices_cpu,
                extend_prefix_lens_cpu,
                extend_seq_lens_cpu,
                page_size,
                layer_id_override=layer_id_pool,
                window=layer.sliding_window_size,
                index_map=self.full_to_swa_index_mapping,
                **kwargs,
            )
        return self.full_kv_pool.get_flashinfer_dequant_workspace_kv_buffer(
            layer,
            req_to_token,
            req_pool_indices_cpu,
            extend_prefix_lens_cpu,
            extend_seq_lens_cpu,
            page_size,
            layer_id_override=layer_id_pool,
            **kwargs,
        )

    def get_flashinfer_decode_dequant_workspace_kv_buffer(self, layer, *args, **kwargs):
        self._wait_for_layer(layer.layer_id)
        layer_id_pool, is_swa_layer = self.layers_mapping[layer.layer_id]
        sub_pool = self.swa_kv_pool if is_swa_layer else self.full_kv_pool
        return sub_pool.get_flashinfer_decode_dequant_workspace_kv_buffer(
            layer, *args, layer_id_override=layer_id_pool, **kwargs
        )

    def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor) -> torch.Tensor:
        assert self.full_to_swa_index_mapping is not None
        # -1 in kv_indices maps to -1 via the sentinel appended to the mapping.
        return self.full_to_swa_index_mapping[kv_indices]

    def _window_loc(self, window_locs):
        assert window_locs is not None and self.WINDOW_SUB_POOL in window_locs, (
            f"a sliding-window layer's write loc carries no ids for "
            f"{self.WINDOW_SUB_POOL!r} (it carries {sorted(window_locs or ())})"
        )
        return window_locs[self.WINDOW_SUB_POOL]

    def set_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
    ):
        # loc_info bundles the full loc and the pre-translated window locs.
        loc, window_locs, _ = unwrap_write_loc(loc_info)
        layer_id = layer.layer_id
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        pool = self.swa_kv_pool if is_swa_layer else self.full_kv_pool
        if is_swa_layer:
            # The window's write ids are the full->SWA translation, computed
            # once per forward by the attention backend; set_kv_buffer never
            # translates internally.
            loc = self._window_loc(window_locs)
        if isinstance(pool, MLATokenToKVPool):
            pool.set_kv_buffer(
                None,
                loc,
                cache_k,
                cache_v,
                layer_id_override=layer_id_pool,
            )
        else:
            pool.set_kv_buffer(
                None,
                loc,
                cache_k,
                cache_v,
                k_scale,
                v_scale,
                layer_id_override=layer_id_pool,
            )

    def set_mla_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info,
        cache_k_nope: torch.Tensor,
        cache_k_rope: torch.Tensor,
    ):
        loc, window_locs, _ = unwrap_write_loc(loc_info)
        layer_id_pool, is_swa_layer = self.layers_mapping[layer.layer_id]
        pool = self.swa_kv_pool if is_swa_layer else self.full_kv_pool
        if is_swa_layer:
            loc = self._window_loc(window_locs)
        if not isinstance(pool, MLATokenToKVPool):
            raise TypeError(f"Layer {layer.layer_id} is not backed by an MLA KV pool")
        pool.set_mla_kv_buffer(
            None,
            loc,
            cache_k_nope,
            cache_k_rope,
            layer_id_override=layer_id_pool,
        )

    def get_index_k_with_scale_buffer(self, layer_id: int) -> torch.Tensor:
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        assert not is_swa_layer
        return self.full_kv_pool.get_index_k_with_scale_buffer(layer_id_pool)

    def get_index_k_scale_buffer(self, layer_id: int, *args, **kwargs):
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        assert not is_swa_layer
        return self.full_kv_pool.get_index_k_scale_buffer(
            layer_id_pool, *args, **kwargs
        )

    def set_index_k_scale_buffer(self, layer_id: int, *args, **kwargs):
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        assert not is_swa_layer
        return self.full_kv_pool.set_index_k_scale_buffer(
            layer_id_pool, *args, **kwargs
        )

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        self.full_kv_pool.move_kv_cache(tgt_loc, src_loc)
        tgt_loc_swa = self.translate_loc_from_full_to_swa(tgt_loc)
        src_loc_swa = self.translate_loc_from_full_to_swa(src_loc)
        self.swa_kv_pool.move_kv_cache(tgt_loc_swa, src_loc_swa)

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        # For SWA, we need to copy KV cache from both full and SWA pools
        # The indices are for the full pool, and we use mapping to get SWA indices
        full_kv_cpu = self.full_kv_pool.get_cpu_copy(
            indices, req_pool_index=req_pool_index
        )

        swa_mask = None
        if self.full_to_swa_index_mapping is not None:
            swa_indices = self.full_to_swa_index_mapping[indices]
            # Slot 0 is reserved as a dummy slot. Tail-only SWA allocations leave
            # the out-of-window full KV indices unmapped, so only copy mapped SWA
            # tokens and keep their positions for load_cpu_copy().
            swa_mask = swa_indices > 0
            if torch.any(swa_mask):
                swa_kv_cpu = self.swa_kv_pool.get_cpu_copy(swa_indices[swa_mask])
                swa_mask = swa_mask.cpu()
            else:
                swa_kv_cpu = None
        else:
            swa_kv_cpu = None

        return {"full": full_kv_cpu, "swa": swa_kv_cpu, "swa_mask": swa_mask}

    def load_cpu_copy(
        self, kv_cache_cpu, indices, mamba_indices=None, req_pool_index=None
    ):
        # Load KV cache back from CPU to both full and SWA pools
        # Note: indices here are NEW indices (newly allocated), different from get_cpu_copy indices
        full_kv_cpu = kv_cache_cpu["full"]
        swa_kv_cpu = kv_cache_cpu["swa"]

        # Load full KV cache to the new indices
        self.full_kv_pool.load_cpu_copy(
            full_kv_cpu, indices, req_pool_index=req_pool_index
        )

        # Load SWA KV cache if it exists
        if swa_kv_cpu is not None and self.full_to_swa_index_mapping is not None:
            swa_indices = self.full_to_swa_index_mapping[indices]
            new_swa_mask = swa_indices > 0
            old_swa_mask = kv_cache_cpu.get("swa_mask")
            if old_swa_mask is not None:
                old_swa_mask = old_swa_mask.to(indices.device)
                row_mask = new_swa_mask[old_swa_mask].cpu()
                swa_indices = swa_indices[old_swa_mask][row_mask.to(indices.device)]
            else:
                row_mask = new_swa_mask.cpu()
                swa_indices = swa_indices[new_swa_mask]

            if swa_indices.numel() == 0:
                return

            swa_kv_cpu = filter_window_cpu_copy(
                self.swa_kv_pool, swa_kv_cpu=swa_kv_cpu, row_mask=row_mask
            )
            self.swa_kv_pool.load_cpu_copy(swa_kv_cpu, swa_indices)
