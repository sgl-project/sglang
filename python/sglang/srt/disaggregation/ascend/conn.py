import concurrent.futures
import logging
from functools import cached_property
from typing import List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from sglang.srt.disaggregation.ascend.transfer_engine import AscendTransferEngine
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.utils import group_concurrent_contiguous
from sglang.srt.disaggregation.mooncake.buffers import group_units
from sglang.srt.disaggregation.mooncake.conn import (
    KVArgsRegisterInfo,
    MooncakeKVBootstrapServer,
    MooncakeKVManager,
    MooncakeKVReceiver,
    MooncakeKVSender,
    _DcpIndexK,
)
from sglang.srt.disaggregation.transport.base import Copy
from sglang.srt.disaggregation.utils import resolve_dcp_dst_entry_indices
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.network import get_local_ip_auto

logger = logging.getLogger(__name__)


_DSV4_KVCACHE_STATE_TYPES = (StateType.DSV4_C128,)


def _build_page_interleaved_dcp_plan(
    src_page_indices: npt.NDArray[np.int32],
    dst_page_indices: npt.NDArray[np.int32],
    *,
    page_size: int,
    dcp_size: int,
    dcp_rank: int,
    src_page_offset: int,
    decode_prefix_len: int,
    num_kv_tokens: int,
) -> Tuple[npt.NDArray[np.int64], ...]:
    """Map physical prefill pages to local/global decode page slots."""
    if not 0 <= dcp_rank < dcp_size:
        raise ValueError(f"Invalid DCP rank {dcp_rank} for size {dcp_size}")
    virtual_page_size = page_size * dcp_size
    if decode_prefix_len % virtual_page_size:
        raise ValueError(
            "Ascend PD DCP requires decode_prefix_len to align to the virtual "
            f"page size ({virtual_page_size}), got {decode_prefix_len}"
        )
    if src_page_offset < 0 or num_kv_tokens < 0:
        raise ValueError(
            "Ascend PD DCP page offset and token count must be nonnegative"
        )

    src_pages = np.asarray(src_page_indices, dtype=np.int64)
    dst_pages = np.asarray(dst_page_indices, dtype=np.int64)
    max_src_pages = (num_kv_tokens + page_size - 1) // page_size
    if src_pages.size > max_src_pages:
        raise ValueError(
            "Ascend PD DCP source page count exceeds the token count: "
            f"pages={src_pages.size}, tokens={num_kv_tokens}, page_size={page_size}"
        )
    if src_pages.size == 0:
        empty = np.empty((0,), dtype=np.int64)
        return empty, empty.copy(), empty.copy(), empty.copy()

    # CP may assign this sender only a contiguous subset of the chunk pages;
    # index_slice.start still carries that subset's suffix-relative offset.
    relative_pages = src_page_offset + np.arange(src_pages.size, dtype=np.int64)
    dst_positions = relative_pages // dcp_size
    if dst_positions[-1] >= dst_pages.size:
        raise ValueError(
            "Ascend PD DCP destination does not contain enough virtual pages: "
            f"required={dst_positions[-1] + 1}, available={dst_pages.size}"
        )
    dst_super_pages = dst_pages[dst_positions]
    owners = (decode_prefix_len // page_size + relative_pages) % dcp_size
    local = owners == dcp_rank

    return (
        src_pages[local],
        dst_super_pages[local],
        src_pages,
        dst_super_pages * dcp_size + owners,
    )


class AscendKVManager(MooncakeKVManager):
    # PP1 keeps the legacy bootstrap layout; registration carries the layer IDs.
    legacy_dsv41_spec_layer_ids = True

    def __init__(
        self,
        args,
        disaggregation_mode,
        server_args,
        is_mla_backend: Optional[bool] = False,
        dcp_remote_decode_layout=None,
    ):
        self._dcp_remote_decode_layout = (
            None if dcp_remote_decode_layout is None else list(dcp_remote_decode_layout)
        )
        super().__init__(args, disaggregation_mode, server_args, is_mla_backend)

    def _uses_page_interleaved_dcp(self) -> bool:
        return (
            getattr(self.kv_args, "kv_buf_groups", 1) in (2, 3)
            or self.is_hybrid_mla_backend
        )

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

    def requires_dcp_relayout(self, dst_dcp_size: int, dst_dcp_rank: int) -> bool:
        if self._uses_page_interleaved_dcp() and self.dcp_size != dst_dcp_size:
            if self.dcp_size == 1 and dst_dcp_size > 1:
                return True
            raise RuntimeError(
                "NPU DSA/MLA PD supports prefill DCP 1 -> decode DCP N only, got "
                f"prefill={self.dcp_size}, decode={dst_dcp_size}"
            )
        return super().requires_dcp_relayout(dst_dcp_size, dst_dcp_rank)

    def _get_dcp_remote_decode_layout(self) -> List[bool]:
        layout = self._dcp_remote_decode_layout
        if layout is None or len(layout) != len(self.kv_args.kv_data_ptrs):
            raise RuntimeError(
                "Ascend PD DCP layout does not match its source KV entries"
            )
        num_draft = self.kv_args.num_draft_entries
        if num_draft:
            # Remote decode draft KV uses global slots regardless of the local
            # prefill pool's worker role.
            return layout[:-num_draft] + [True] * num_draft
        return layout

    def prepare_dcp_token_item_lens(
        self,
        dst_page_item_lens: List[Optional[int]],
        dst_dcp_size: int,
        draft_rows_collapsed: bool = False,
    ) -> List[int]:
        if not self._uses_page_interleaved_dcp():
            return super().prepare_dcp_token_item_lens(
                dst_page_item_lens,
                dst_dcp_size,
                draft_rows_collapsed=draft_rows_collapsed,
            )
        if not self.is_hybrid_mla_backend or StateType.DSA in self.kv_args.state_types:
            self._get_dcp_remote_decode_layout()
        page_size = self.kv_args.page_size
        token_item_lens = []
        for entry, item_len in enumerate(self.kv_args.kv_item_lens):
            token_item_len, remainder = divmod(item_len, page_size)
            if remainder:
                raise RuntimeError(
                    f"Ascend PD DCP source entry {entry} is not page aligned"
                )
            token_item_lens.append(token_item_len)
        return token_item_lens

    def _init_dcp_pack_buffers_once(
        self, dcp_size: int, *, include_draft: bool = False
    ) -> None:
        # Page-interleaved NPU DCP transfers whole pages directly.
        self._dcp_pack_buffers = []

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

    def send_kvcache_dcp(
        self,
        mooncake_session_id: str,
        prefill_kv_indices: npt.NDArray[np.int32],
        dst_kv_ptrs: list[int],
        dst_kv_indices: npt.NDArray[np.int32],
        *,
        dcp_token_item_lens: List[int],
        dst_dcp_size: int,
        dst_dcp_rank: int,
        src_page_offset: int,
        decode_prefix_len: int,
        num_kv_tokens: int,
        executor: concurrent.futures.ThreadPoolExecutor,
        dst_layer_ids: List[int],
        pack_buffer=None,
        dst_kv_item_lens: Optional[List[int]] = None,
        dst_tp_rank: int = 0,
        dst_attn_tp_size: Optional[int] = None,
        draft_rows_collapsed: bool = False,
        dsa_index_k: Optional[_DcpIndexK] = None,
    ) -> int:
        if not self._uses_page_interleaved_dcp():
            return super().send_kvcache_dcp(
                mooncake_session_id,
                prefill_kv_indices,
                dst_kv_ptrs,
                dst_kv_indices,
                dcp_token_item_lens=dcp_token_item_lens,
                dst_dcp_size=dst_dcp_size,
                dst_dcp_rank=dst_dcp_rank,
                src_page_offset=src_page_offset,
                decode_prefix_len=decode_prefix_len,
                num_kv_tokens=num_kv_tokens,
                executor=executor,
                dst_layer_ids=dst_layer_ids,
                pack_buffer=pack_buffer,
                dst_kv_item_lens=dst_kv_item_lens,
                dst_tp_rank=dst_tp_rank,
                dst_attn_tp_size=dst_attn_tp_size,
                draft_rows_collapsed=draft_rows_collapsed,
                dsa_index_k=dsa_index_k,
            )

        src_kv_ptrs = self.kv_args.kv_data_ptrs
        if self.is_hybrid_mla_backend:
            dst_entries = resolve_dcp_dst_entry_indices(
                self.kv_args.kv_layer_ids,
                dst_layer_ids,
                len(src_kv_ptrs),
                len(dst_kv_ptrs),
            )
            if dst_kv_item_lens:
                dst_kv_item_lens = [dst_kv_item_lens[j] for j in dst_entries]
        else:
            _, dst_entries, _ = self.get_mla_kv_ptrs_with_pp(
                list(range(len(src_kv_ptrs))), list(range(len(dst_kv_ptrs)))
            )
            if dst_kv_item_lens:
                _, dst_kv_item_lens, _ = self.get_mla_kv_ptrs_with_pp(
                    self.kv_args.kv_item_lens, dst_kv_item_lens
                )

        num_entries = len(src_kv_ptrs)
        num_target = num_entries - self.kv_args.num_draft_entries
        is_dense_hybrid_mla = (
            self.is_hybrid_mla_backend and StateType.DSA not in self.kv_args.state_types
        )
        layout = None if is_dense_hybrid_mla else self._get_dcp_remote_decode_layout()
        if (
            not (
                len(dst_entries)
                == len(self.kv_args.kv_item_lens)
                == len(dcp_token_item_lens)
                == num_entries
            )
            or not 0 <= num_target <= num_entries
        ):
            raise RuntimeError("Ascend PD DCP KV entry metadata is inconsistent")
        if dst_kv_item_lens and len(dst_kv_item_lens) != num_entries:
            raise RuntimeError("Ascend PD DCP destination KV metadata is inconsistent")

        local_src, local_dst, global_src, global_dst = _build_page_interleaved_dcp_plan(
            prefill_kv_indices,
            dst_kv_indices,
            page_size=self.kv_args.page_size,
            dcp_size=dst_dcp_size,
            dcp_rank=dst_dcp_rank,
            src_page_offset=src_page_offset,
            decode_prefix_len=decode_prefix_len,
            num_kv_tokens=num_kv_tokens,
        )

        peer_kv_keys = self._peers[mooncake_session_id].keys.kv
        copies: List[Copy] = []
        for entry in range(num_entries):
            # Dense MLA uses the target/draft boundary directly, as Mooncake does.
            # DSA keeps its per-buffer index-cache layout.
            uses_global_slots = entry >= num_target if layout is None else layout[entry]
            page_bytes = self.kv_args.kv_item_lens[entry]
            if page_bytes != dcp_token_item_lens[entry] * self.kv_args.page_size:
                raise RuntimeError(
                    f"Ascend PD DCP source geometry differs at entry {entry}"
                )
            if dst_kv_item_lens:
                expected_dst_bytes = page_bytes * (
                    dst_dcp_size if uses_global_slots else 1
                )
                if dst_kv_item_lens[entry] != expected_dst_bytes:
                    raise RuntimeError(
                        "Ascend PD DCP destination geometry differs at entry "
                        f"{entry}: expected={expected_dst_bytes}, "
                        f"actual={dst_kv_item_lens[entry]}"
                    )

            src_pages = global_src if uses_global_slots else local_src
            dst_pages = global_dst if uses_global_slots else local_dst
            units = group_units(*group_concurrent_contiguous(src_pages, dst_pages))
            copies.append(
                Copy(
                    src=self._local_keys.kv[entry],
                    dst=peer_kv_keys[dst_entries[entry]],
                    ranges=units * page_bytes,
                )
            )

        return self._transfer_copies(mooncake_session_id, copies)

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
