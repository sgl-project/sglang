from __future__ import annotations

from abc import ABC
from enum import Enum
from typing import TYPE_CHECKING, Callable, Iterable, Optional

import torch

from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.srt.environ import envs
from sglang.srt.layers.attention.mis_swa_guard import aggregate_min_positive_swa_window
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils.device import is_npu

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import (
        BaseIndexerMetadata,
    )
    from sglang.srt.layers.attention.graph_variants import AttentionGraphVariants
    from sglang.srt.layers.attention.verify_mask import VerifyMask
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.mem_cache.kv.router import KVLayerRouter
    from sglang.srt.mem_cache.memory_pool import KVCache
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.spec_info import SpecInput


def resolve_window_kv_pool(model_runner: ModelRunner) -> Optional[KVCache]:
    """The pool whose window sub-pool this runner's window layers address, or
    None when there is none.

    A draft runner that owns a separate non-window KV pool shares the target's
    allocator for token bookkeeping, so it does not fall back to the allocator's
    pool. A draft runner that borrows the target's KV pool already holds that
    pool as ``model_runner.token_to_kv_pool`` and resolves on the first check.
    """
    active_pool = model_runner.token_to_kv_pool
    if active_pool.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None:
        return active_pool
    if model_runner.is_draft_worker:
        return None
    kvcache = model_runner.token_to_kv_pool_allocator.get_kvcache()
    if kvcache.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None:
        return kvcache
    return None


def resolve_window_id_space(
    model_runner: ModelRunner, window_pool: Optional[KVCache]
) -> Optional[IdSpace]:
    """How ``window_pool``'s window sub-pool names the iteration's slots: by
    its allocator's tables when the allocator hands out virtual ids and the
    pool's writes take physical ones (the unified pool, and a draft fused into
    it, view the sub-pools whose tables are the allocator's), else as the pool
    maps them itself."""
    if window_pool is None:
        return None
    allocator = model_runner.token_to_kv_pool_allocator
    if allocator.hands_out_virtual_ids and window_pool.requires_physical_write_loc:
        # The runner's ids resolve the sliding-window role to the storage its
        # window layers live in: the target's window for the target, and for
        # a fused draft its host, which is a band of its own when the draft's
        # window differs from every target window.
        return model_runner.runner_ids.space(IdSpaceKind.SLIDING_WINDOW)
    return window_pool.id_spaces().get(IdSpaceKind.SLIDING_WINDOW)


class SharedReadEnds(Enum):
    """Where an attention backend finishes reading the shared data"""

    PRE_REPLAY = 1  # After the init_forward_metadata_out_graph
    IN_REPLAY = 2  # After the init_forward_metadata_in_graph
    POST_REPLAY = 3  # Metadata snapshot not implemented
    UNKNOWN = 4  # not audited -> coarse whole-forward fence

    @staticmethod
    def max_of(items: Iterable[SharedReadEnds]) -> SharedReadEnds:
        # Ordered by lateness: the latest end covers every child.
        return max(items, key=lambda x: x.value)


class AttentionBackend(ABC):
    """The base class of attention backends.

    Forward-data init contract (3 methods):

      - ``init_forward_metadata(fb)`` — eager entry point. Default is a wrapper
        that calls ``_out_graph(fb)`` then ``_in_graph(fb)``. Backends may
        override to keep an independent eager body.
      - ``init_forward_metadata_out_graph(fb, in_capture=False)`` — per-iter
        metadata prep, runs outside ``with graph.capture():``. Capture
        sites pass ``in_capture=True``; replay/eager use the default
        ``False``. Backends read ``in_capture`` only when capture / replay
        bodies diverge.
      - ``init_forward_metadata_in_graph(fb)`` — graph-recordable static-shape
        GPU op, runs inside ``with graph.capture():`` at capture time and
        is auto-replayed by ``graph.replay()``. Default is no-op.

    The legacy ``init_forward_metadata_capture_cuda_graph`` and
    ``init_forward_metadata_replay_cuda_graph`` overrides are fully
    deprecated and removed from the ABC: out-of-tree backends overriding
    those must migrate to ``init_forward_metadata_out_graph(fb, in_capture)``.
    """

    # Whether extend metadata covers the rows MLP sync pads the batch to, so
    # attention takes the padded queries rather than only the real rows.
    plans_padded_extend_rows: bool = False

    # Resolved per-mode backend names, stamped by ModelRunner.init_attention_backend
    prefill_attention_backend_str: Optional[str] = None
    decode_attention_backend_str: Optional[str] = None

    supports_ragged_verify_graph: bool = False
    supports_retained_recurrent_state: bool = False
    # Whether decode runs faster when the scheduler orders rows longest KV first.
    prefers_longest_kv_first: bool = False
    # Bind-time cap on the window sub-pools one runner's layers attend through.
    max_window_sub_pools: int = 1

    def window_capacity_children(self) -> list:
        """The backends a wrapper runs its layers' attention through, whose
        window capacity binds in its place; none for a leaf."""
        return []

    def resolve(self, forward_mode: ForwardMode) -> AttentionBackend:
        """The full-attention backend that serves a forward in this mode."""
        return self

    min_positive_swa_window: Optional[int] = None

    def resolve_min_positive_swa_window(self) -> Optional[int]:
        """Return the strictest active sliding window (window_left >= 0) across layers."""
        children = self.window_capacity_children()
        if children:
            return aggregate_min_positive_swa_window(
                windows=(
                    child.resolve_min_positive_swa_window()
                    for child in children
                    if child is not None
                )
            )
        return self.min_positive_swa_window

    # Optional device-side state commit for the resolved target-verify backend.
    # Called after acceptance with req_pool_indices, prefix_lens and commit_lens.
    commit_verify_state: Callable[..., None] | None = None

    # Whether target verify runs correctly under decode context parallelism:
    # each rank reads its shard of the DCP-widened pages with the global causal
    # bound and returns its LSE for the cross-rank merge.
    supports_dcp_target_verify: bool = False
    # DeepSeek-V4.1 encoder SWA replay: True if the backend floors the window and
    # skips cached-row compression for replay rows folded into the extend.
    folds_encoder_swa_replay: bool = False
    # Compute / KV-cache dtype. Only backends that need them (MLA/MHA fp8
    # fuse-rope checks) set these in __init__; declared here as None so callers
    # can read them off ANY backend — including hybrid wrappers that don't set
    # them — without defensive getattr. See trtllm_mla fuse-rope path.
    data_type: Optional[torch.dtype] = None
    kv_cache_dtype: Optional[torch.dtype] = None

    # Wrapper backends (e.g. HybridLinearAttnBackend) set this to their child
    # backends; leaves keep None. Lets generic code (metadata glue graph)
    # enumerate every backend whose python-side forward_metadata must be
    # snapshotted/restored around a captured metadata-prep replay.
    attn_backend_list: Optional[list] = None

    # Per-iter metadata produced by init_forward_metadata*; backends that use
    # it assign their own type. Declared here so generic snapshot/restore code
    # (metadata glue graph) can read it off any backend without hasattr.
    forward_metadata: Optional[object] = None

    # The runner's RunnerIds; backends that read through it set the
    # instance attribute in __init__. None means "no translate" -- a backend
    # that never set it cannot serve the unified pool, which the server-args
    # allow-list enforces.
    runner_ids = None

    @property
    def kv_layers(self) -> KVLayerRouter:
        """Per-layer KV router of ``token_to_kv_pool``."""
        return self.token_to_kv_pool.layer_router

    def get_fused_kv_write_buffers(
        self, layer: RadixAttention, forward_batch: ForwardBatch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Return token-major K/V buffers and physical slots for a fused writer."""
        return None

    def physical_rows(self, batch, *, sub_pool: str = IdSpaceKind.FULL):
        """Borrow the named pool’s rows through the last reader, or return None.

        IDs must index the persistent pool, even if a kernel uses scratch. Never
        return scheduler storage or infer the layout from the model name.
        """
        return None

    def canary_physical_rows_refusal(
        self,
        forward_mode: ForwardMode,
        *,
        sub_pool: str = IdSpaceKind.FULL,
    ) -> Optional[str]:
        """Return why ``physical_rows`` cannot cover every reachable execution
        of ``forward_mode`` for ``sub_pool`` on this backend, or None."""
        return None

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        """Eager entry point. Default = ``_out_graph(fb) + _in_graph(fb)``.

        Backends may override to keep an independent eager body.
        """
        self.init_forward_metadata_out_graph(forward_batch)
        self.init_forward_metadata_in_graph(forward_batch)

    @property
    def requires_eager_metadata(self) -> bool:
        """Whether metadata preparation has host work required on every replay."""
        return False

    def requires_eager_metadata_for(self, forward_mode: ForwardMode) -> bool:
        return self.requires_eager_metadata

    def can_run_metadata_preparation_under_graph(self) -> tuple[bool, str]:
        """(success, fail_reason): whether the target verify replay prep may be captured
        into the metadata glue graph (it reads only runner slots and backend buffers).
        Decided from the startup configuration."""
        return False, "the attention backend declares no host-free target verify prep"

    def supports_padded_metadata_preparation_under_graph(self) -> bool:
        """Whether a captured metadata-prep graph for bucket ``bs`` may also serve
        padded replays (``0 < raw_bs < bs``) without freezing ``num_padding``."""
        return False

    def use_verify_metadata_prepared_ahead(self) -> None:
        """Called once, before capture, by a target verify runner whose metadata is
        prepared beside the draft graph (verify_metadata_runner.py). A backend whose
        verify metadata is all built out of the graph has nothing to change."""

    def glue_draft_metadata(self) -> str:
        """Empty if the draft prep may be captured into the metadata glue graph (host
        inputs constant per replay key), else the reason it may not."""
        return "the attention backend declares no host-free draft prep"

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        """Per-iter metadata prep — runs outside ``with graph.capture():``.

        Called at:
          * capture: before ``with graph.capture():`` (caller passes
            ``in_capture=True``).
          * replay: before ``graph.replay()`` (``in_capture=False``).
          * eager: via :py:meth:`init_forward_metadata` default wrapper
            (``in_capture=False``).

        Backends read ``in_capture`` only when capture / replay bodies
        diverge (e.g., snapshot metadata, swap buffer pointers, install
        temp workspace). Host op / dynamic-shape / non-graph-recordable
        logic lives here.

        Default: no-op.
        """

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        """Graph-recordable static-shape GPU op.

        Runs inside ``with graph.capture():`` at capture time; recorded
        ops auto-execute at replay via ``graph.replay()``.

        Lint contract for overrides: body must NOT call ``.item()`` /
        ``.cpu()`` / ``.tolist()`` / dynamic-shape ``torch.empty()``.
        Such ops belong in :py:meth:`init_forward_metadata_out_graph`; they
        cannot be recorded into a cuda graph.

        Default: no-op.
        """

    def init_prefill_cuda_graph_state(
        self, *, max_num_tokens: int, max_req_slots: int
    ) -> None:
        """Allocate backend-owned stable buffers before prefill capture."""

    supports_draft_extend_metadata_staging: bool = False

    def stage_draft_extend_metadata(self, forward_batch: ForwardBatch):
        """Fill the DRAFT_EXTEND_V2 metadata a draft chain's captured steps read,
        once before the chain's first replay. Called only when
        ``supports_draft_extend_metadata_staging`` holds."""
        raise NotImplementedError(
            f"{type(self).__name__} does not stage draft-extend metadata"
        )

    def draft_extend_metadata_captured_in_graph(self) -> bool:
        """True when :py:meth:`init_forward_metadata_in_graph` fully rebuilds
        this backend's DRAFT_EXTEND_V2 replay metadata inside the captured
        graph, so a replaying runner may skip the eager
        :py:meth:`init_forward_metadata_out_graph` call."""
        return False

    # Opt out only when this backend never reads seq_lens_cpu / seq_lens_sum.
    needs_cpu_seq_lens: bool = True

    # True for backends that preallocate per-seq extend metadata at req-pool
    # size (e.g. triton's kv_indptr): dummy extend batches must then keep
    # batch_size <= req_to_token_pool.size.
    extend_dummy_seqs_capped_by_req_pool: bool = False

    # Most attention backends can rebuild and replace forward metadata before
    # every forward. BCG capture is different: some backends expose metadata
    # tensors to kernels across graph breaks, so the captured graph depends on
    # those tensor addresses. Such backends opt in here, create the metadata
    # object during capture, and refresh its dynamic fields before each replay.
    use_captured_forward_metadata_for_breakable_cuda_graph: bool = False
    # Most requests one replay of that captured metadata can carry (None: no
    # bound). Fixed at init: the dp-attention replay vote checks it too.
    prefill_cuda_graph_max_batch_size: Optional[int] = None
    # Maximum aggregate query tokens per prefill capture, including padding
    # (None: no backend-specific limit).
    prefill_cuda_graph_max_tokens: Optional[int] = None

    # Backends may keep MIXED prefill eager under DP attention when replaying
    # the EXTEND graph is a known serving-performance regression.
    prefer_eager_mixed_prefill_under_dp_attention: bool = False

    # An idle DP rank replays the padded prefill graph without attention
    # metadata; only backends whose replay reads none on such a rank opt in.
    skips_prefill_metadata_on_idle_dp_rank: bool = False

    # True when prefill graph metadata can use ForwardBatch.max_seq_len_override.
    supports_prefill_cuda_graph_max_context_size: bool = False
    # Replayed context limit when the user sets none; None when nothing the backend
    # captures depends on the context length.
    prefill_cuda_graph_default_max_seq_len: Optional[int] = None
    dllm_attention = None

    def get_decode_graph_variants(
        self, capture_forward_mode: ForwardMode, captured_req_width: int
    ) -> Optional[AttentionGraphVariants]:
        """Decode graph variants to capture, or None for one graph per batch size."""
        return None

    def shared_read_ends(self, fm: ForwardMode) -> SharedReadEnds:
        """Declare where this backend's scheduler-shared reads end per mode.
        Override only for audited deviations from this conservative default."""
        if fm.is_decode() or fm.is_target_verify():
            return SharedReadEnds.IN_REPLAY
        return SharedReadEnds.UNKNOWN

    def resolve_prefill_shared_read_ends(
        self,
        forward_batch: ForwardBatch,
        *,
        build_snapshot: bool = True,
    ) -> SharedReadEnds:
        """Return this batch's prefill read end, building a snapshot when asked.

        Spec algorithms with a later draft reader are gated at publish time.
        """
        if (
            envs.SGLANG_FORCE_COARSE_WAR_BARRIER.get()
            or not envs.SGLANG_ENABLE_PREFILL_WAR_READ_DONE.get()
        ):
            return SharedReadEnds.UNKNOWN
        if forward_batch.forward_mode != ForwardMode.EXTEND:
            return SharedReadEnds.UNKNOWN
        if build_snapshot:
            return self._snapshot_prefill_shared_reads(forward_batch)
        return self.shared_read_ends(forward_batch.forward_mode)

    def _snapshot_prefill_shared_reads(
        self, forward_batch: ForwardBatch
    ) -> SharedReadEnds:
        """Snapshot late shared reads; return PRE_REPLAY only if none remain.

        Hook-skipping paths read ``shared_read_ends(EXTEND)``; keep it conservative.
        """
        return self.shared_read_ends(forward_batch.forward_mode)

    # Chunked-prefix FullCG capture has a second model topology and stable
    # prefix buffers. Backends must opt in explicitly so the runner does not
    # assume that generic ForwardBatch metadata is sufficient for every
    # attention implementation.
    supports_full_cuda_graph_chunked_prefix: bool = False

    def prepare_full_cuda_graph_chunked_prefix(
        self,
        forward_batch: ForwardBatch,
        *,
        in_capture: bool,
    ) -> None:
        """Prepare backend-private metadata for chunked-prefix FullCG.

        Only called for backends that set
        ``supports_full_cuda_graph_chunked_prefix``; the runner validates the
        flag up front. The runner owns and refreshes the shared ForwardBatch
        prefix buffers. Backends that need wrappers or other derived metadata
        should override this hook for both capture and replay.
        """

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        """Init the global shared states for cuda graph."""
        raise NotImplementedError()

    def validate_elastic_cuda_graph_recapture(self) -> None:
        return

    def init_forward_metadata_for_breakable_cuda_graph_capture(
        self,
        forward_batch: ForwardBatch,
    ):
        """Create forward metadata whose tensor addresses will be graph-captured."""
        raise NotImplementedError()

    def prepare_forward_metadata_for_breakable_cuda_graph_replay(
        self,
        capture_metadata,
        forward_batch: ForwardBatch,
        *,
        static_forward_batch: Optional[ForwardBatch] = None,
    ) -> None:
        """Refresh captured metadata for the current batch before BCG replay.

        Implementations should update ``capture_metadata`` in place where graph
        address stability is required, assign any safe per-replay objects, and
        make the backend's active ``forward_metadata`` point to the captured
        metadata object.
        """
        raise NotImplementedError()

    def get_cuda_graph_seq_len_fill_value(self):
        """Get the fill value for padded seq lens. Typically, it is 0 or 1."""
        raise NotImplementedError()

    def late_layer_num_tokens(self, forward_batch: ForwardBatch) -> Optional[int]:
        """Rows this rank runs from a late-layer row switch on (DeepSeek-V4.1
        decoder SWA bounded replay); None for backends without one."""
        return None

    def on_after_cuda_graph_warmup(self):
        """Hook between cuda graph warmup pass and the actual capture.

        Override to undo state that warmup mutated or eagerly advanced
        (e.g. dirty metadata buffers, raw->full upgrades) before capture
        freezes the kernel pointers.
        """
        pass

    @property
    def verify_mask(self) -> Optional[VerifyMask]:
        """The mask the draft stage fills in place, if this backend has one."""
        return None

    def update_verify_buffers_to_fill_after_draft(
        self, spec_info: SpecInput, cuda_graph_bs: Optional[int]
    ):
        """
        Update the buffers returned by get_verify_fill_after_draft_buffers if needed.

        Here, we need to redo the computation of all metadata of the attention backend
        that depends on tree mask and position buffers.
        """
        raise NotImplementedError()

    @debug_kernel_api
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        **kwargs,
    ):
        """Run forward on an attention layer."""
        if forward_batch.forward_mode.is_idle():
            return q.new_empty(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
        elif forward_batch.forward_mode.is_decode():
            return self.forward_decode(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache=save_kv_cache,
                **kwargs,
            )
        elif forward_batch.forward_mode.is_mixed() and is_npu():
            return self.forward_mixed(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache=save_kv_cache,
                **kwargs,
            )
        else:
            return self.forward_extend(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache=save_kv_cache,
                **kwargs,
            )

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        **kwargs,
    ):
        """Run a forward for decode."""
        raise NotImplementedError()

    def fp8_query_dtype(
        self, layer: RadixAttention, forward_batch: ForwardBatch
    ) -> Optional[torch.dtype]:
        """The fp8 dtype this backend casts ``layer``'s query to for this batch,
        or None. A model may then hand attention a query already in that dtype
        (e.g. written by the RoPE kernel) and skip the cast."""
        return None

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        **kwargs,
    ):
        """Run a forward for extend."""
        raise NotImplementedError()

    def forward_mixed(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
    ):
        """Run a forward for mix."""
        raise NotImplementedError()

    def low_ratio_decode_index_positions(
        self, *, layer, positions: torch.Tensor, forward_batch: ForwardBatch
    ) -> Optional[torch.Tensor]:
        """The positions whose indexer queries this backend wants projected ahead of
        its low-ratio scoring, passed back as ``index_q`` of
        ``forward_low_ratio_sources``. None means the backend scores its own queries,
        which is the default and what every backend without a DeepGEMM decode path
        does, ROCm among them."""
        return None

    def get_indexer_metadata(
        self,
        layer_id: int,
        forward_batch: ForwardBatch,
    ) -> Optional[BaseIndexerMetadata]:
        """Get the indexer metadata. None means don't support indexer."""
        return None
