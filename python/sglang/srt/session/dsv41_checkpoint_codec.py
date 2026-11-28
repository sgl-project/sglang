"""Physical snapshot of the live tail at a native DSV4.1 target boundary."""

from __future__ import annotations

import hashlib
from array import array
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Mapping

import torch

from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.runtime_context import get_parallel
from sglang.srt.session.artifact_catalog import FileBoundaryArtifacts, prefix_identity
from sglang.srt.session.checkpoint_codec import CheckpointSpan
from sglang.srt.session.durable_types import (
    BoundaryCheckpoint,
    BranchCommit,
    ResumeMode,
    canonical_json,
)
from sglang.srt.utils.device import is_hip

if TYPE_CHECKING:
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorage
    from sglang.srt.mem_cache.kv.storage import ResumeUnits


def _page_keys(
    commit: BranchCommit, tokens: tuple[int, ...], boundary: int, page_size: int
):
    # Append replay uses the tenant salt, contiguous positions, and
    # the native non-speculative, single-token page hash chain.
    return get_storage_hash_str(
        RadixKey(array("q", tokens[:boundary]), cache_salt=commit.key.tenant_id),
        page_size=page_size,
    )


@dataclass(frozen=True)
class Dsv41StateLayout:
    span: CheckpointSpan
    page_size: int
    swa_start: int
    fingerprint: str
    component_sizes: tuple[tuple[str, int], ...]
    tp_rank: int
    tp_size: int


@dataclass(frozen=True)
class FrozenDsv41State:
    layout: Dsv41StateLayout
    prefix_identity: str
    source_read: torch.cuda.Event
    ready: torch.cuda.Event
    _valid: torch.Tensor
    _payloads: tuple[torch.Tensor, ...]

    def has_complete_state(self) -> bool:
        """Whether D2H finished with a valid private SWA mapping."""
        return self.ready.query() and bool(self._valid.item())

    def export(self) -> dict[str, bytes] | None:
        """Read independent staging after D2H. A reclaimed SWA page is a miss."""
        if not self.ready.query():
            raise RuntimeError("DSV4.1 snapshot D2H is still in flight")
        if not self._valid.item():
            return None
        return {
            name: page.numpy().tobytes()
            for (name, _), page in zip(
                self.layout.component_sizes, self._payloads, strict=True
            )
        }

    def prepare_artifacts(
        self,
        commit: BranchCommit,
        committed_tokens: tuple[int, ...],
        prefix_backend: HiCacheStorage,
        state_backend: FileBoundaryArtifacts,
    ) -> tuple[BoundaryCheckpoint, dict[str, bytes]] | None:
        """Describe the complete prefix and private bytes before uploading them."""
        span = self.layout.span
        boundary = span.checkpoint_boundary
        if (
            not span.logical_committed_len
            == commit.logical_committed_len
            == len(committed_tokens)
        ):
            return None
        prefix = prefix_identity(
            tenant_id=commit.key.tenant_id,
            model_identity=commit.request.model_identity,
            tokens=committed_tokens,
            checkpoint_boundary=boundary,
        )
        if prefix != self.prefix_identity or not self.has_complete_state():
            return None
        page_size = self.layout.page_size
        keys = _page_keys(commit, committed_tokens, boundary, page_size)
        pages = prefix_backend.describe_persistent_prefix(keys)
        if pages is None:
            return None
        payloads = self.export()
        assert payloads is not None
        fingerprint = self.layout.fingerprint
        refs = tuple(
            state_backend.reference(prefix, fingerprint, name, data)
            for name, data in payloads.items()
        )
        checkpoint_id = hashlib.sha256(
            canonical_json(
                [
                    "dsv41-boundary-checkpoint-v2",
                    commit.commit_id,
                    prefix,
                    boundary,
                    self.layout.tp_rank,
                    self.layout.tp_size,
                    [asdict(page) for page in pages],
                    [asdict(ref) for ref in refs],
                ]
            ).encode()
        ).hexdigest()
        descriptor = BoundaryCheckpoint(
            checkpoint_id=checkpoint_id,
            commit_id=commit.commit_id,
            prefix_identity=prefix,
            checkpoint_boundary=boundary,
            logical_committed_len=span.logical_committed_len,
            materialized_len=span.materialized_len,
            compatibility_fingerprint=fingerprint,
            required_components=tuple(payloads),
            component_refs=refs,
            resume_mode=ResumeMode.BOUNDARY_RESTORE,
            page_size=page_size,
            prefix_pages=pages,
            state_start=self.layout.swa_start,
            tp_rank=self.layout.tp_rank,
            tp_size=self.layout.tp_size,
        )
        return descriptor, payloads


@dataclass(frozen=True)
class Dsv41StateRestore:
    ready: torch.cuda.Event
    _staging: tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class StagedDsv41Checkpoint:
    layout: Dsv41StateLayout
    state: tuple[tuple[str, bytes], ...]


class Dsv41CheckpointCodec:
    """Target SWA for the full-page, complete-C2-pair restore profile.

    The caller supplies the completed step's exact sequence span and a
    completion fence when using a different stream. Speculative boundaries
    need their own target-state proof before using this profile.
    """

    def __init__(self, pool: DeepSeekV4TokenToKVPool, retained_window: int):
        self.pool = pool
        self.retained_window = retained_window
        self.swa = next(
            info
            for info in pool.get_device_pool_infos()
            if info.pool_name == PoolName.SWA
        )
        region = self.swa.buffer_info
        self.pages_per_unit = pool.page_size // region.page_slots
        self.buffers = tuple(
            buffer.view(torch.uint8).reshape(buffer.shape[0], region.page_bytes)
            for buffer in region.buffers
        )
        parallel = get_parallel()
        self.tp_rank = parallel.attn_tp_rank
        self.tp_size = parallel.attn_tp_size
        self.fingerprint = hashlib.sha256(
            canonical_json(
                {
                    "schema": "dsv41-target-swa-v1",
                    "attention_tp_size": parallel.attn_tp_size,
                    "attention_tp_rank": parallel.attn_tp_rank,
                    "layout": region.layout,
                    "layer_ids": self.swa.layer_ids,
                    "page_slots": region.page_slots,
                    "unit_slots": pool.page_size,
                    "page_bytes": region.page_bytes,
                    "buffers": [
                        (str(buffer.dtype), tuple(buffer.shape[1:]), buffer.stride())
                        for buffer in region.buffers
                    ],
                }
            ).encode()
        ).hexdigest()

    @classmethod
    def for_pool(cls, pool, *, retained_window: int, speculative: bool):
        parallel = get_parallel()
        if (
            type(pool) is not DeepSeekV4TokenToKVPool
            or not any(ratio in (1, 2) for ratio in pool.compression_ratios)
            or bool(set(pool.compression_ratios) - {0, 1, 2})
            or torch.device(pool.device).type != "cuda"
            or is_hip()
            or speculative
            or pool._unified_kv
            or pool.request_window is not None
            or pool.swa_req_ring_size is not None
            or pool.swa_kv_pool is None
            or retained_window <= 0
            or retained_window < pool.sliding_window
            or parallel.attn_cp_size != 1
            or parallel.pp_size != 1
            or parallel.attn_dp_size != 1
            or parallel.dcp_enabled
        ):
            return None
        c2_states = {
            layer
            for layer, state in enumerate(pool.compress_state_pools)
            if state is not None
            and state.ratio == 2
            and state.request_scoped
            and not state.online
        }
        if (
            c2_states != set(pool.sources_by_ratio.get(2, ()))
            or any(pool.indexer_compress_state_pools)
            or sum(state is not None for state in pool.compress_state_pools)
            != len(c2_states)
        ):
            return None
        slots = pool.swa_kv_pool.page_size
        if not slots or pool.page_size % slots:
            return None
        return cls(pool, retained_window)

    def layout(
        self, span: CheckpointSpan, tail: ResumeUnits
    ) -> Dsv41StateLayout | None:
        page_size = self.pool.page_size
        boundary = span.checkpoint_boundary
        start = self._window_start(boundary)
        # At an even C2 boundary the next token starts a new pair. Odd
        # boundaries require their pending target row plus partial-page proof.
        if (
            not span.is_current_page_boundary(page_size)
            or (2 in self.pool.compression_ratios and boundary % 2 != 0)
            or tail.token_boundary != boundary
            or tail.token_start != start
            or tail.unit_ids.ndim != 1
            or tail.unit_ids.dtype not in (torch.int32, torch.int64)
            or len(tail.unit_ids) != (boundary - tail.token_start) // page_size
        ):
            return None
        return Dsv41StateLayout(
            span=span,
            page_size=page_size,
            swa_start=tail.token_start,
            fingerprint=self.fingerprint,
            component_sizes=self._component_sizes(start, boundary),
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
        )

    def _window_start(self, boundary: int) -> int:
        page_size = self.pool.page_size
        return max(0, boundary - self.retained_window) // page_size * page_size

    def _component_sizes(self, start: int, boundary: int):
        info = self.swa.buffer_info
        size = (boundary - start) // info.page_slots * info.page_bytes
        return tuple((f"swa:{layer}", size) for layer in self.swa.layer_ids)

    def _physical_rows(self, units):
        offsets = torch.arange(self.pages_per_unit, device=units.device)
        return (
            units.to(torch.int64)[:, None] * self.pages_per_unit + offsets
        ).flatten()

    def stage_state(
        self,
        checkpoint: BoundaryCheckpoint,
        commit: BranchCommit,
        committed_tokens: tuple[int, ...],
        state_backend: FileBoundaryArtifacts,
    ) -> StagedDsv41Checkpoint | None:
        """Verify the immutable content and model-derived state set on the IO worker."""
        boundary = checkpoint.checkpoint_boundary
        if (
            checkpoint.resume_mode is not ResumeMode.BOUNDARY_RESTORE
            or checkpoint.commit_id != commit.commit_id
            or checkpoint.logical_committed_len != commit.logical_committed_len
            or len(committed_tokens) != commit.logical_committed_len
            or checkpoint.page_size != self.pool.page_size
            or checkpoint.compatibility_fingerprint != self.fingerprint
            or (
                checkpoint.tp_size is not None
                and (checkpoint.tp_rank, checkpoint.tp_size)
                != (self.tp_rank, self.tp_size)
            )
            or checkpoint.materialized_len != boundary
            or (2 in self.pool.compression_ratios and boundary % 2 != 0)
        ):
            return None
        start = self._window_start(boundary)
        sizes = self._component_sizes(start, boundary)
        if checkpoint.state_start != start or {
            ref.component: ref.size_bytes for ref in checkpoint.component_refs
        } != dict(sizes):
            return None
        result = []
        # Detect missing or corrupt private state before hashing the token prefix.
        with state_backend.read_lease() as acquired:
            if not acquired:
                return None
            for ref in checkpoint.component_refs:
                data = state_backend.read(
                    checkpoint.prefix_identity, self.fingerprint, ref
                )
                if data is None:
                    return None
                result.append((ref.component, data))
        keys = _page_keys(commit, committed_tokens, boundary, checkpoint.page_size)
        if keys != [page.logical_key for page in checkpoint.prefix_pages]:
            return None
        if checkpoint.prefix_identity != prefix_identity(
            tenant_id=commit.key.tenant_id,
            model_identity=commit.request.model_identity,
            tokens=committed_tokens,
            checkpoint_boundary=boundary,
        ):
            return None
        return StagedDsv41Checkpoint(
            layout=Dsv41StateLayout(
                span=CheckpointSpan(
                    checkpoint.logical_committed_len,
                    checkpoint.materialized_len,
                    boundary,
                ),
                page_size=checkpoint.page_size,
                swa_start=start,
                fingerprint=self.fingerprint,
                component_sizes=sizes,
                tp_rank=self.tp_rank,
                tp_size=self.tp_size,
            ),
            state=tuple(result),
        )

    def stage_restore(
        self,
        checkpoint: BoundaryCheckpoint,
        commit: BranchCommit,
        committed_tokens: tuple[int, ...],
        *,
        prefix_backend: HiCacheStorage,
        prefix_staging: list[PoolTransfer],
        state_backend: FileBoundaryArtifacts,
    ) -> StagedDsv41Checkpoint | None:
        """Read all dependencies into staging before the caller can start H2D.

        The caller owns the staging allocations through the synchronous IO
        acknowledgement and must reduce this result across participating ranks.
        """
        state = self.stage_state(checkpoint, commit, committed_tokens, state_backend)
        return (
            state
            if state is not None
            and self.stage_prefix(checkpoint, prefix_backend, prefix_staging)
            else None
        )

    @staticmethod
    def stage_prefix(
        checkpoint: BoundaryCheckpoint,
        prefix_backend: HiCacheStorage,
        prefix_staging: list[PoolTransfer],
    ) -> bool:
        refs = checkpoint.prefix_pages
        expected = {obj.pool for obj in refs[0].objects}
        if not expected or {transfer.name for transfer in prefix_staging} != expected:
            return False
        if any({obj.pool for obj in page.objects} != expected for page in refs):
            return False
        results = prefix_backend.read_persistent_pages(refs, prefix_staging)
        return set(results) == expected and all(
            len(hits) == len(refs) and all(hits) for hits in results.values()
        )

    def freeze(
        self,
        span: CheckpointSpan,
        tail: ResumeUnits,
        *,
        completed: torch.cuda.Event,
        tenant_id: str,
        model_identity: str,
        materialized_tokens: tuple[int, ...],
    ) -> FrozenDsv41State | None:
        """Stage the source while its request still owns the SWA mapping.

        Keep source slots leased until `source_read`. Keep the returned
        staging until `ready` even when publishing the snapshot is cancelled.
        """
        layout = self.layout(span, tail)
        if layout is None or len(materialized_tokens) != span.materialized_len:
            return None
        prefix = prefix_identity(
            tenant_id=tenant_id,
            model_identity=model_identity,
            tokens=materialized_tokens,
            checkpoint_boundary=span.checkpoint_boundary,
        )
        device = self.buffers[0].device
        stream = torch.cuda.current_stream(device)
        valid_host = torch.empty((), dtype=torch.bool, pin_memory=True)
        payloads = tuple(
            torch.empty(size, dtype=torch.uint8, pin_memory=True)
            for _, size in layout.component_sizes
        )
        source_read, ready = torch.cuda.Event(), torch.cuda.Event()
        stream.wait_event(completed)
        try:
            units = tail.unit_ids.to(device)
            valid = (units > 0) & (
                units
                < min(buffer.shape[0] for buffer in self.buffers) // self.pages_per_unit
            )
            sorted_units = units.sort().values
            unique = (sorted_units[1:] != sorted_units[:-1]).all()
            safe_rows = self._physical_rows(torch.where(valid, units, 0))
            gathered = tuple(
                buffer.index_select(0, safe_rows) for buffer in self.buffers
            )
            source_read.record(stream)
            valid_host.copy_(valid.all() & unique, non_blocking=True)
            for output, data in zip(payloads, gathered, strict=True):
                output.copy_(data.flatten(), non_blocking=True)
            ready.record(stream)
        except Exception:
            # Leave no enqueued source read behind if setup fails mid-copy.
            stream.synchronize()
            raise
        return FrozenDsv41State(
            layout, prefix, source_read, ready, valid_host, payloads
        )

    def restore(
        self, layout: Dsv41StateLayout, tail: ResumeUnits, payloads: Mapping[str, bytes]
    ) -> Dsv41StateRestore | None:
        """Import verified bytes into a newly allocated private destination.

        Destination IDs are supplied on CPU by the restore reservation. Keep
        staged bytes and the private destination until `ready`.
        """
        if (
            self.layout(layout.span, tail) != layout
            or tail.unit_ids.device.type != "cpu"
        ):
            return None
        if payloads.keys() != {name for name, _ in layout.component_sizes} or any(
            len(payloads[name]) != size for name, size in layout.component_sizes
        ):
            return None
        rows = self._physical_rows(tail.unit_ids)
        if (
            rows.min().item() < self.pages_per_unit
            or rows.max().item() >= min(buffer.shape[0] for buffer in self.buffers)
            or rows.unique().numel() != rows.numel()
        ):
            return None
        rows = rows.pin_memory()
        staging = tuple(
            torch.frombuffer(bytearray(payloads[name]), dtype=torch.uint8).pin_memory()
            for name, _ in layout.component_sizes
        )
        device = self.buffers[0].device
        stream = torch.cuda.current_stream(device)
        ready = torch.cuda.Event()
        try:
            device_rows = rows.to(device, non_blocking=True)
            for buffer, cpu in zip(self.buffers, staging, strict=True):
                data = cpu.to(device, non_blocking=True).view(len(rows), -1)
                buffer.index_copy_(0, device_rows, data)
            ready.record(stream)
        except Exception:
            stream.synchronize()
            raise
        return Dsv41StateRestore(ready, (rows, *staging))
