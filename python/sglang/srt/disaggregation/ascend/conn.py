import concurrent.futures
import logging
from functools import cached_property
from typing import List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from sglang.srt.disaggregation.ascend.transfer_engine import AscendTransferEngine
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.negotiation import LEGACY_VERSIONS
from sglang.srt.disaggregation.common.utils import group_concurrent_contiguous
from sglang.srt.disaggregation.mooncake.buffers import group_units
from sglang.srt.disaggregation.mooncake.conn import (
    KVArgsRegisterInfo,
    MooncakeKVBootstrapServer,
    MooncakeKVManager,
    MooncakeKVReceiver,
    MooncakeKVSender,
)
from sglang.srt.disaggregation.transport.base import Copy
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.network import get_local_ip_auto

logger = logging.getLogger(__name__)


_DSV4_KVCACHE_STATE_TYPES = (StateType.DSV4_C128,)


class AscendKVManager(MooncakeKVManager):
    # Reuses Mooncake's messages but has no export codec of its own yet.
    supported_versions = LEGACY_VERSIONS
    # PP1 keeps the legacy bootstrap layout; registration carries the layer IDs.
    legacy_dsv41_spec_layer_ids = True

    def _requires_exact_state_index_match(self, st: StateType) -> bool:
        return (
            super()._requires_exact_state_index_match(st)
            or st in _DSV4_KVCACHE_STATE_TYPES
        )

    def init_engine(self):
        # TransferEngine initialized on ascend.
        local_ip = get_local_ip_auto()
        self.engine = AscendTransferEngine(
            hostname=local_ip,
            npu_id=self.kv_args.gpu_id,
            disaggregation_mode=self.disaggregation_mode,
        )

    def get_mla_kv_ptrs_with_pp(
        self, src_kv_ptrs: List[int], dst_kv_ptrs: List[int], state_type=None
    ) -> Tuple[List[int], List[int], int]:
        mla_ratios = getattr(self.kv_args, "mla_compression_ratios", None)
        if mla_ratios:
            if len(src_kv_ptrs) == len(dst_kv_ptrs):
                return src_kv_ptrs, dst_kv_ptrs, len(src_kv_ptrs)

            start_layer = self.kv_args.prefill_start_layer
            end_layer = self.kv_args.prefill_end_layer
            c4_full = sum(ratio == 4 for ratio in mla_ratios)
            c4_start = sum(ratio == 4 for ratio in mla_ratios[:start_layer])
            c4_end = sum(ratio == 4 for ratio in mla_ratios[:end_layer])
            c128_start = sum(ratio == 128 for ratio in mla_ratios[:start_layer])
            c128_end = sum(ratio == 128 for ratio in mla_ratios[:end_layer])

            if state_type == StateType.DSV4_C128:
                dst = dst_kv_ptrs[c128_start:c128_end]
                return src_kv_ptrs, dst, len(src_kv_ptrs)

            # NPU main KV layout: [C4 KV, index K, index scale].
            if state_type is None and len(dst_kv_ptrs) == 3 * c4_full:
                dst = []
                for offset in (0, c4_full, 2 * c4_full):
                    dst.extend(dst_kv_ptrs[offset + c4_start : offset + c4_end])
                return src_kv_ptrs, dst, len(src_kv_ptrs)

            return super().get_mla_kv_ptrs_with_pp(src_kv_ptrs, dst_kv_ptrs, state_type)

        # src_kv_ptrs: k_data, v_data, index_k_data(optional)
        # dst_kv_ptrs: k_data, v_data, index_k_data(optional)
        # state_type is accepted for parity with the common disaggregation path;
        # the NPU kv_buf_groups slicing below is state-type agnostic.
        kv_buf_groups = getattr(self.kv_args, "kv_buf_groups", 1)
        hidden_kv_layers = getattr(self.kv_args, "hidden_kv_layers", 0)
        draft_kv_layers = getattr(self.kv_args, "draft_kv_layers", 0)
        src_layers = len(src_kv_ptrs) // kv_buf_groups
        dst_layers = len(dst_kv_ptrs) // kv_buf_groups
        if src_layers == dst_layers:
            sliced_dst_kv_ptrs = dst_kv_ptrs
        else:
            sliced_dst_kv_ptrs = []
            start_layer = self.kv_args.prefill_start_layer
            transfer_draft_kv = get_parallel().pp_group.is_last_rank and draft_kv_layers
            if transfer_draft_kv:
                end_layer = start_layer + src_layers - draft_kv_layers
            else:
                end_layer = start_layer + src_layers

            # target kv
            for i in range(kv_buf_groups):
                layer_offset = i * hidden_kv_layers
                sliced_dst_kv_ptrs.extend(
                    dst_kv_ptrs[layer_offset + start_layer : layer_offset + end_layer]
                )
            # draft kv
            if transfer_draft_kv:
                for i in range(kv_buf_groups):
                    layer_offset = (
                        i * draft_kv_layers + kv_buf_groups * hidden_kv_layers
                    )
                    sliced_dst_kv_ptrs.extend(
                        dst_kv_ptrs[layer_offset : layer_offset + draft_kv_layers]
                    )
        layers_current_pp_stage = len(src_kv_ptrs)
        return src_kv_ptrs, sliced_dst_kv_ptrs, layers_current_pp_stage

    @cached_property
    def _uses_dsv41_pp_kv(self) -> bool:
        return self.pp_size > 1 and any(
            ratio in (1, 2)
            for ratio in (getattr(self.kv_args, "mla_compression_ratios", None) or ())
        )

    def _kv_layout_mismatch(self, info: KVArgsRegisterInfo) -> Optional[str]:
        if not self._uses_dsv41_pp_kv:
            return super()._kv_layout_mismatch(info)
        args = self.kv_args
        n_src, n_dst = len(args.kv_data_ptrs), len(info.dst_kv_ptrs)
        if not n_src:
            return None
        if (
            len(args.kv_layer_ids) != n_src
            or len(info.dst_kv_layer_ids or ()) != n_dst
            or len(args.kv_item_lens) != n_src
            or len(info.dst_kv_item_lens or ()) != n_dst
        ):
            return "DeepSeek-V4.1 PP requires a layer ID and item length for each KV entry"
        if info.requires_dcp_relayout:
            return None
        try:
            return self._state_stride_mismatch(
                num_src_entries=n_src,
                num_dst_entries=n_dst,
                item_lens=args.kv_item_lens,
                dst_item_lens=info.dst_kv_item_lens,
                src_layer_ids=args.kv_layer_ids,
                dst_layer_ids=info.dst_kv_layer_ids,
            )
        except RuntimeError as exc:
            return f"DeepSeek-V4.1 PP KV layout could not be paired: {exc}"

    def send_kvcache(
        self,
        mooncake_session_id: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_ptrs: list[int],
        dst_kv_indices: npt.NDArray[np.int32],
        executor: concurrent.futures.ThreadPoolExecutor,
        dst_layer_ids: Optional[List[int]] = None,
        dst_device_kv_indices: Optional[npt.NDArray[np.int32]] = None,
        dst_kv_item_len: Optional[int] = None,
        dst_attn_tp_size: Optional[int] = None,
        dst_num_draft_entries: Optional[int] = None,
    ):
        if dst_device_kv_indices is not None:
            raise NotImplementedError(
                "Ascend PD transfer does not support HiSparse "
                "destination device KV indices"
            )
        self._validate_envelope_kv_layout(
            dst_kv_ptrs, dst_kv_item_len, dst_attn_tp_size
        )
        if self._uses_dsv41_pp_kv:
            if not self.kv_args.kv_data_ptrs:
                return 0
            if not self.kv_args.kv_layer_ids or not dst_layer_ids:
                raise RuntimeError("DeepSeek-V4.1 PP KV transfer requires layer IDs")
        if self._uses_dsv41_pp_kv or (
            self.is_hybrid_mla_backend
            and (self.pp_size > 1 or get_parallel().enable_dsa_cache_layer_split)
        ):
            return self._send_kvcache_generic(
                mooncake_session_id=mooncake_session_id,
                item_lens=self.kv_args.kv_item_lens,
                prefill_data_indices=prefill_kv_indices,
                dst_data_indices=dst_kv_indices,
                executor=executor,
                src_layer_ids=self.kv_args.kv_layer_ids,
                dst_layer_ids=dst_layer_ids,
                src_keys=self._local_keys.kv,
                dst_keys=self._peers[mooncake_session_id].keys.kv,
            )

        # Group by indices
        prefill_kv_blocks, dst_kv_blocks = group_concurrent_contiguous(
            prefill_kv_indices, dst_kv_indices
        )

        src_entries = list(range(len(self.kv_args.kv_data_ptrs)))
        dst_entries = list(range(len(dst_kv_ptrs)))
        # Layer-split prefill reports owned-only entries while
        # a non-split decode peer registers every layer; the entry-count
        # mismatch routes into the group-aware dst remap below, same slicing
        # as the PP path.
        if self.pp_size > 1 or (
            self.is_mla_backend and len(src_entries) != len(dst_entries)
        ):
            if self.is_mla_backend:
                src_layers, dst_layers, layers_current_pp_stage = (
                    self.get_mla_kv_ptrs_with_pp(src_entries, dst_entries)
                )
                layers_params = [
                    (
                        src_layers[layer_id],
                        dst_layers[layer_id],
                        self.kv_args.kv_item_lens[layer_id],
                    )
                    for layer_id in range(layers_current_pp_stage)
                ]
            else:
                (
                    src_k,
                    src_v,
                    dst_k,
                    dst_v,
                    layers_current_pp_stage,
                ) = self.get_mha_kv_ptrs_with_pp(src_entries, dst_entries)

                layers_params = [
                    (
                        src_k[layer_id],
                        dst_k[layer_id],
                        self.kv_args.kv_item_lens[layer_id],
                    )
                    for layer_id in range(layers_current_pp_stage)
                ] + [
                    (
                        src_v[layer_id],
                        dst_v[layer_id],
                        self.kv_args.kv_item_lens[layers_current_pp_stage + layer_id],
                    )
                    for layer_id in range(layers_current_pp_stage)
                ]
        else:
            layers_params = [
                (layer_id, layer_id, self.kv_args.kv_item_lens[layer_id])
                for layer_id in src_entries
            ]

        kv_units = group_units(prefill_kv_blocks, dst_kv_blocks)
        local_kv_keys = self._local_keys.kv
        peer_kv_keys = self._peers[mooncake_session_id].keys.kv

        def make_layer_copy(src_entry: int, dst_entry: int, item_len: int) -> Copy:
            return Copy(
                src=local_kv_keys[src_entry],
                dst=peer_kv_keys[dst_entry],
                ranges=kv_units * item_len,
            )

        # Worker function for processing a single layer
        def process_layer(src_entry: int, dst_entry: int, item_len: int) -> int:
            return self._transfer_copies(
                mooncake_session_id, [make_layer_copy(src_entry, dst_entry, item_len)]
            )

        # Worker function for processing all layers in a batch
        def process_layers(layers_params: List[Tuple[int, int, int]]) -> int:
            return self._transfer_copies(
                mooncake_session_id,
                [make_layer_copy(*params) for params in layers_params],
            )

        if self.enable_custom_mem_pool:
            futures = [
                executor.submit(process_layer, *params) for params in layers_params
            ]
            for future in concurrent.futures.as_completed(futures):
                status = future.result()
                if status != 0:
                    for f in futures:
                        f.cancel()
                    return status
        else:
            # Combining all layers' params in one batch transfer is more efficient
            # compared to using multiple threads
            return process_layers(layers_params)

        return 0

    def _is_generic_kvcache_state_type(self, st) -> bool:
        # DSV4 per-pool components also use the page-indexed send path.
        return (
            super()._is_generic_kvcache_state_type(st)
            or st in _DSV4_KVCACHE_STATE_TYPES
        )


class AscendKVSender(MooncakeKVSender):
    pass


class AscendKVReceiver(MooncakeKVReceiver):
    pass


class AscendKVBootstrapServer(MooncakeKVBootstrapServer):
    pass
