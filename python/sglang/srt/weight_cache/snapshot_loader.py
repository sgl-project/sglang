# SPDX-License-Identifier: Apache-2.0
"""Snapshot loading: the order every snapshot source follows (sgl-project/sglang#50943).

Engine code calls only ``load_model()``, inside the runner's normal
``_load_format_scope()`` and ``model_context()``. Each rank builds its LoadSpec,
checks snapshot eligibility and tries sources in order. Ranks install and
validate the first collective hit or fall back to the configured raw loader.
An owner can publish either a raw export or the validated storages from
another source with ``publish_snapshot()`` (after dropping the model if the
transport consumes storages).
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import logging
import time
import uuid
from abc import ABC, abstractmethod
from bisect import bisect_left
from collections.abc import Sequence
from contextlib import ExitStack
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    NamedTuple,
    Optional,
    TypeVar,
    Union,
    cast,
)

import msgspec
import torch
from torch import nn

from sglang.srt.configs.load_config import LoadFormat
from sglang.srt.live_update.lifecycle import Stage, mark_stage
from sglang.srt.model_loader.loader import (
    BaseModelLoader,
    DefaultModelLoader,
    _initialize_model,
    get_model_loader,
)
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.platforms import current_platform
from sglang.srt.weight_cache import load_diff, validator
from sglang.srt.weight_cache.config import (
    build_load_spec,
    check_export_placement,
    path_checkpoint_id,
    require_checkpoint_loader,
    snapshot_support,
)
from sglang.srt.weight_cache.coordinator import (
    RankMessage,
    decode_payloads,
    sync_ranks,
)
from sglang.srt.weight_cache.legacy_ipc import LegacyIpcReader
from sglang.srt.weight_cache.schema import LoadSpec, SnapshotManifest, StorageMeta
from sglang.srt.weight_cache.transport import VmmWeightStorage, WeightTransport
from sglang.srt.weight_cache.utils import (
    MetaDeviceGuard,
    load_format_identity,
    resolve_load_group,
)

if TYPE_CHECKING:
    from sglang.srt.configs.device_config import DeviceConfig
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.distributed.parallel_state import GroupCoordinator

logger = logging.getLogger(__name__)

T = TypeVar("T")
P = TypeVar("P", bound=msgspec.Struct)

# An installed tensor or view can outlive the model, including on an install or
# validation failure. Keep the backing tensors and their mapping owners alive
# until the process exits. Also retain published transports whose post-commit
# rollback could not revoke or drain active readers.
_LOADED_SNAPSHOT_MAPPINGS: list[tuple[VmmWeightStorage, tuple[torch.Tensor, ...]]] = []
_RETAINED_PUBLISHED_TRANSPORTS: list[WeightTransport] = []


class SnapshotLookupResult(NamedTuple):
    """One rank's manifest and reader transport for the selected snapshot."""

    manifest: SnapshotManifest
    transport: WeightTransport


@dataclasses.dataclass(frozen=True)
class Pending:
    """The owner is still publishing; ask again after ``retry_after`` seconds."""

    retry_after: float


class WeightsOrigin(enum.Enum):
    """Where one rank's weights came from. Whether a snapshot's storages were
    copied or mapped is the transport's concern; see shares_weights."""

    LEGACY_IPC = "legacy_ipc"
    RAW = "raw"  # loaded from the checkpoint
    SNAPSHOT = "snapshot"  # installed from a snapshot


class PreLoadAgree(
    msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True
):
    """Values every rank of a snapshot load must agree on before lookup."""

    group_spec_digest: str
    eligible: bool
    publisher_id: Optional[str]
    fallback_format: tuple[str, str]
    # The same order and same-destination shortcut must apply on every rank.
    sources: tuple[tuple[str, bool], ...]
    discovery_key: Optional[bytes] = b""


class SelectedVersion(
    msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True
):
    """Payload of the pre-load sync: the leader's selected snapshot version."""

    version: Optional[str] = None


class LookupStatus(
    msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True
):
    """Whether this rank found its shard of the leader's version."""

    found: bool


class LoadStatus(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Whether this rank maps shared weights after loading."""

    maps_shared: bool


class PublishPlan(
    msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True
):
    """Payload of the first publish sync."""

    shares_memory: bool
    attestation_sha256: bytes
    nonce: bytes = b""


class Exported(msgspec.Struct, frozen=True, kw_only=True):
    """What one owner rank prepared to publish; it holds no reference to the model."""

    storages: dict[str, torch.Tensor]
    shared: frozenset[str] = frozenset()  # parameter storages without buffers
    load_diff: bytes = b""
    attestation: bytes = b""
    error: Optional[str] = None  # synced in publish_snapshot


@dataclasses.dataclass(frozen=True)
class _PendingPublish:
    spec: LoadSpec
    group: Optional[GroupCoordinator]
    exported: Exported


def _shareable_storages(
    model: nn.Module,
    storages: dict[str, torch.Tensor],
    *,
    manifest: Optional[SnapshotManifest] = None,
    zero_copy: bool = False,
) -> frozenset[str]:
    """Allow read-only sharing only for parameter storage free of registered buffers."""

    def start(tensor: torch.Tensor) -> tuple[str, int]:
        storage = tensor.untyped_storage()
        return str(storage.device), storage.data_ptr()

    params = {start(p) for p in model.parameters() if not p.is_meta}
    # Load-diff folds nested storage spans into their outer allocation. A
    # buffer can start inside that span even if it never overlaps a parameter
    # view. Keep the whole allocation writable without splitting aliases.
    buffers = sorted(start(b) for b in model.buffers() if not b.is_meta)
    shared = set()
    for name, tensor in storages.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Expected a tensor for snapshot storage {name}")
        if tensor.is_meta or not tensor.nbytes:
            continue
        meta = manifest.storages[name] if manifest is not None else None
        if meta is not None and meta.sharing != "shared_ro":
            continue
        device, ptr = start(tensor)
        i = bisect_left(buffers, (device, ptr))
        if i < len(buffers) and buffers[i] < (device, ptr + tensor.nbytes):
            # A zero-copy transfer can still include writable host copies.
            if zero_copy and meta is not None and meta.device != "cpu":
                raise ValueError(f"Read-only snapshot storage {name} backs a buffer")
        elif (device, ptr) in params:
            shared.add(name)
    return frozenset(shared)


def _shares_marker(group: Optional[GroupCoordinator]) -> bool:
    """Whether the shards of a load share one commit marker: only a load that syncs
    in a group of several ranks. A load without a group, or with a group of one,
    keeps a marker per shard, so that ranks publishing alone do not overwrite
    each other's, and a one-rank load finds its marker whichever way it syncs."""
    return group is not None and group.world_size > 1


def _group_tag(spec: LoadSpec, *, shared: bool) -> str:
    """The key of a publication's commit marker (see _shares_marker)."""
    return spec.digest(include_rank=False) if shared else spec.digest()


def _local_device_uuid(device_config: DeviceConfig) -> Optional[str]:
    """UUID of the local accelerator device, or None on CPU."""
    if device_config.device is None or device_config.device.type == "cpu":
        return None
    gpu_id = device_config.gpu_id
    if gpu_id is not None and gpu_id >= 0:
        return current_platform.get_device_uuid(int(gpu_id))
    if device_config.device.index is not None:
        return current_platform.get_device_uuid(device_config.device.index)
    return current_platform.get_device_uuid()


class _SnapshotBackend(ABC):
    """Identity shared by snapshot readers and publishers."""

    # Override for multiple providers of the same type. Must match across ranks.
    backend_id: Optional[str] = None

    def checkpoint_id(self, model_config: ModelConfig) -> str:
        """Return the same canonical ID for every reader and writer of this checkpoint.

        Derive it from the request without contacting the backend. Even a
        lower-priority source must agree before the first lookup.
        """
        return path_checkpoint_id()


class SnapshotSource(_SnapshotBackend):
    """Rank-local reads. Each backend must enforce its own I/O timeouts.

    WeightSnapshotLoader owns all collectives and budgets retries on Pending.
    It cannot interrupt an in-flight marker read or manifest lookup.
    """

    def discover_publication(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
        get_spec: Callable[[], LoadSpec],
        collective: bool,
    ) -> bytes | LegacyIpcReader | None:
        """Optional rank-local discovery before reading a shared marker.

        Return a discovery key shared by all ranks, or None for local absence.
        Local daemons may serve named tensors instead of a snapshot. No rank
        may request handles before agreement on a collective load.
        """
        return b""

    def on_loaded(self, *, manifest: SnapshotManifest) -> None:
        """Observe successful installation, e.g. to monitor a local owner."""

    @abstractmethod
    def get_committed_version(self, *, group_tag: str) -> Optional[Union[str, Pending]]:
        """Leader: read once per attempt. None is a miss, Pending requests a retry.

        Each attempt must be bounded. Raise to abort the entire load.
        """

    @abstractmethod
    def lookup(
        self, *, tag: str, version: str, device_config: DeviceConfig
    ) -> Optional[Union[SnapshotLookupResult, Pending]]:
        """Look up exactly this rank's shard of the leader's version, without fetching.

        Return None on a clean miss, Pending to retry, or raise to stop all
        ranks. The manifest and reader transport stay local to this rank.
        """

    def validate_fallback(
        self, *, spec: Optional[LoadSpec], device_config: DeviceConfig
    ) -> None:
        """Veto a lower-priority source or raw load if a second copy may not fit."""

    def validate_manifest(self, *, spec: LoadSpec, manifest: SnapshotManifest) -> None:
        """Verify that ``manifest`` matches ``spec``; subclasses supporting
        verified cross-replica reuse (e.g. pure-replica DP) may override."""
        if manifest.spec_digest != spec.digest():
            raise ValueError(
                f"Snapshot was published for LoadSpec {manifest.spec_digest}, "
                f"expected {spec.digest()}"
            )


class SnapshotPublisher(_SnapshotBackend):
    """Stage, expose and revoke one owner's publication."""

    @abstractmethod
    def stage(self, *, tag: str, manifest: SnapshotManifest) -> None:
        """Owner: store this rank's manifest privately under tag and version."""

    @abstractmethod
    def commit(self, *, group_tag: str, version: str) -> None:
        """Atomically expose the staged version, retaining its predecessor for rollback.

        Reject a late commit of a version already revoked by discard().
        """

    @abstractmethod
    def discard(self, *, tag: str, group_tag: str, version: str) -> None:
        """Owner: idempotently revoke ``version`` under ``group_tag`` (if committed)
        and remove this rank's staged manifest under ``tag`` and ``version``.

        Any rank can discard first. All ranks must share the marker's
        predecessor and revocation history with the committing leader.
        If this is still the visible version, restore the previous non-revoked
        version or clear the marker if none remains. Never overwrite a newer
        commit. Raise if revocation failed.
        """

    @abstractmethod
    def get_export_transport(self) -> WeightTransport:
        """Provide a dedicated export transport for this publication attempt.

        It may be preallocated, but must not serve any previous version.
        Rollback can close it even when staging fails before commit.
        """


class SnapshotSelection(msgspec.Struct, frozen=True, kw_only=True):
    """One load decision. A missing daemon can skip checkpoint fingerprinting."""

    spec: Optional[LoadSpec] = None
    raw_only_reason: Optional[str] = None
    source: Optional[SnapshotSource] = None
    manifest: Optional[SnapshotManifest] = None
    legacy_reader: Optional[LegacyIpcReader] = None


def _backend_id(backend: _SnapshotBackend) -> str:
    """Stable across ranks, independent of rank-local endpoints."""
    return (
        backend.backend_id or f"{type(backend).__module__}.{type(backend).__qualname__}"
    )


class WeightSnapshotLoader(BaseModelLoader):
    """Coordinate a snapshot read, checkpoint load and optional publication.

    Sources are tried in order until all ranks find the same version. A
    publisher can also start directly from a checkpoint without a source.

    A snapshot is installed without post-processing. After a miss, ``load_model``
    uses the configured fallback loader. An eligible owner constructs, records,
    loads, and exports inside ``load_model`` so the caller can drop the model
    before calling ``publish_snapshot()``.

    An engine with a draft model makes two loads, each with its own loader, spec
    (``LoadSpec.role``) and snapshot: the target first, then the draft. Each
    validates against its own raw load, before any wiring, and publishes on its
    own. After the draft's load the worker wires what the draft borrows as it
    does after a raw load, before graph capture: a STANDALONE draft borrows
    nothing, an EAGLE draft may take the target's LM head and a token map.
    Wiring is never published, and a wiring failure must stop the whole
    startup, not only the draft's ranks. Drafts stay on raw loads for now: the
    launcher refuses the weight cache with speculative decoding, and LoadSpec
    records the target's MoE backends, not the draft's.
    """

    def __init__(
        self,
        load_config: LoadConfig,
        *,
        sources: Sequence[SnapshotSource] = (),
        publisher: Optional[SnapshotPublisher] = None,
        spec: Optional[LoadSpec] = None,
        max_pending_wait: float = 300.0,
    ):
        super().__init__(load_config)
        self.sources = tuple(sources)
        if not self.sources and publisher is None:
            raise ValueError("A snapshot load needs a source or a publisher")
        # A daemon identifies the checkpoint before choosing its publisher.
        if spec is not None and self.sources:
            raise ValueError("Only a publisher-only load may supply a LoadSpec")
        self._owner_spec = spec
        self.publisher = publisher
        self._max_pending_wait = max_pending_wait
        self._transport: Optional[WeightTransport] = None
        self._pending_publish: Optional[_PendingPublish] = None
        self._loaded_manifest: Optional[SnapshotManifest] = None
        # Set by load_model; WeightsOrigin of this rank's weights.
        self.origin: Optional[WeightsOrigin] = None
        # Set by load_model (some rank of the load maps an owner's memory) and by
        # publish_snapshot (some owner rank shared a storage; conservative, as a
        # transport may copy). See shares_weights.
        self.has_shared_weights = False
        self.preloaded_weights_bytes = 0

    def download_model(self, model_config: ModelConfig) -> None:
        """The configured checkpoint loader handles downloads on a raw load."""

    def close(self) -> None:
        """Release resources held for a rejected or unfinished snapshot load."""
        self._pending_publish = None
        self._loaded_manifest = None
        if self._transport is not None:
            self._transport.close()
            self._transport = None

    def _sync(
        self,
        *,
        group: Optional[GroupCoordinator],
        message: RankMessage,
        close_on_error: bool = True,
    ) -> list[RankMessage]:
        try:
            return sync_ranks(group=group, message=message)
        except BaseException:
            if close_on_error:
                try:
                    self.close()
                except Exception:
                    logger.exception("Failed to close a rejected snapshot load")
            raise

    def _sync_call(
        self,
        *,
        group: Optional[GroupCoordinator],
        fn: Callable[[], T],
        what: str,
        close_on_error: bool = True,
    ) -> T:
        """Run ``fn()`` locally, propagate any error across ``group``, and return its result."""
        result: Optional[T] = None
        error: Optional[str] = None
        try:
            result = fn()
        except Exception as e:
            logger.exception(what)
            error = repr(e)
        self._sync(
            group=group,
            message=RankMessage(error=error),
            close_on_error=close_on_error,
        )
        return cast(T, result)

    def _sync_payload(
        self,
        *,
        group: Optional[GroupCoordinator],
        payload_type: type[P],
        error: Optional[str] = None,
        agree: Union[bytes, msgspec.Struct] = b"",
        payload: Optional[msgspec.Struct] = None,
        leader_only: bool = False,
        close_on_error: bool = True,
    ) -> tuple[list[RankMessage], list[P]]:
        """Encode ``agree``/``payload``, sync across ``group``, and decode typed payloads."""
        # A malformed provider result must still join the error vote.
        message = RankMessage(error=error)
        if error is None:
            try:
                message = RankMessage(
                    agree=agree
                    if isinstance(agree, bytes)
                    else msgspec.msgpack.encode(agree),
                    payload=b"" if payload is None else msgspec.msgpack.encode(payload),
                )
            except Exception as exc:
                message = RankMessage(error=repr(exc))
        messages = self._sync(
            group=group,
            message=message,
            close_on_error=close_on_error,
        )
        try:
            target = messages[:1] if leader_only else messages
            decoded = decode_payloads(target, payload_type)
        except Exception:
            if close_on_error:
                self.close()
            raise
        return messages, decoded

    def _retry_while_pending(self, attempt):
        """Budget retries per operation. An in-flight attempt may finish later."""
        deadline = time.monotonic() + self._max_pending_wait
        found = attempt()
        while isinstance(found, Pending):
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(found.retry_after, remaining))
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"The owner did not publish within {self._max_pending_wait:g} s"
                )
            found = attempt()
        return found

    def _read_committed_version(
        self, *, source: SnapshotSource, spec: LoadSpec, shared_marker: bool = True
    ) -> Optional[str]:
        """Leader: the version the commit marker selects for this load, None if none."""
        group_tag = _group_tag(spec, shared=shared_marker)
        version = self._retry_while_pending(
            lambda: source.get_committed_version(group_tag=group_tag)
        )
        if version is not None and (not isinstance(version, str) or not version):
            raise ValueError("Snapshot version must be a non-empty string")
        return version

    def _lookup_manifest(
        self,
        *,
        source: SnapshotSource,
        spec: LoadSpec,
        version: str,
        device_config: DeviceConfig,
        group: Optional[GroupCoordinator],
    ) -> Optional[SnapshotManifest]:
        """Agree on a hit before any rank enters model construction or fetch."""
        manifest, error = None, None
        try:
            tag = spec.digest()
            found = self._retry_while_pending(
                lambda: source.lookup(
                    tag=tag, version=version, device_config=device_config
                )
            )
            if found is not None:
                manifest, self._transport = found
                if manifest.version != version:
                    raise RuntimeError(
                        f"The source returned snapshot version {manifest.version}, "
                        f"expected {version}"
                    )
                source.validate_manifest(spec=spec, manifest=manifest)
                # Validate the attestation format BEFORE the lookup sync so an
                # unknown/corrupt format stops every rank together before any rank
                # enters _build_skeleton() (which may run constructor collectives).
                validator.check_format(attestation=manifest.attestation)
        except Exception as e:
            logger.exception("Snapshot lookup failed")
            error = repr(e)
        _, statuses = self._sync_payload(
            group=group,
            payload_type=LookupStatus,
            error=error,
            agree=version.encode(),
            payload=LookupStatus(found=manifest is not None),
        )
        if not all(status.found for status in statuses):
            return None  # The collective fallback check releases any local hit.
        return manifest

    def _reset_load_state(self) -> None:
        self.close()
        self.origin = None
        self.has_shared_weights = False
        self.preloaded_weights_bytes = 0

    def _build_spec(
        self, model_config: ModelConfig, device_config: DeviceConfig
    ) -> LoadSpec:
        checkpoint_ids = {
            source.checkpoint_id(model_config)
            for source in self.sources
            if source is not self.publisher
        }
        if self.publisher is not None:
            checkpoint_ids.add(self.publisher.checkpoint_id(model_config))
        if len(checkpoint_ids) != 1:
            raise ValueError("Snapshot backends disagree on checkpoint identity")
        return build_load_spec(
            model_config,
            checkpoint_id=checkpoint_ids.pop(),
            device=device_config.device,
            draft_model_idx=self.load_config.draft_model_idx,
        )

    def _preload_agreement(
        self, *, selection: SnapshotSelection, discovery_key: Optional[bytes]
    ) -> PreLoadAgree:
        spec = selection.spec
        source_ids = tuple(_backend_id(s) for s in self.sources)
        if len(set(source_ids)) != len(source_ids):
            raise ValueError("Snapshot sources need distinct backend_id values")
        return PreLoadAgree(
            group_spec_digest=spec.digest(include_rank=False)
            if spec is not None
            else "",
            eligible=selection.raw_only_reason is None,
            publisher_id=_backend_id(self.publisher)
            if self.publisher is not None
            else None,
            fallback_format=load_format_identity(self.load_config.fallback_load_format),
            sources=tuple(
                (key, s is self.publisher) for key, s in zip(source_ids, self.sources)
            ),
            discovery_key=discovery_key,
        )

    def _checkpoint_selection(
        self, model_config: ModelConfig, device_config: DeviceConfig
    ) -> SnapshotSelection:
        spec = self._owner_spec or self._build_spec(model_config, device_config)
        reason = snapshot_support(spec)
        # ModelOpt requests can share an unquantized checkpoint's spec.
        if reason is None and (
            getattr(model_config, "modelopt_quant", None)
            or getattr(self.load_config.modelopt_config, "quant", None)
        ):
            reason = "ModelOpt quantization requires a raw load"
        return SnapshotSelection(spec=spec, raw_only_reason=reason)

    def _discover_and_agree(
        self,
        *,
        source: Optional[SnapshotSource],
        selection: SnapshotSelection,
        model_config: ModelConfig,
        device_config: DeviceConfig,
        group: Optional[GroupCoordinator],
    ) -> tuple[SnapshotSelection, Optional[str]]:
        """Agree on one source and the leader's version before looking up shards."""

        def get_spec() -> LoadSpec:
            nonlocal selection
            if selection.spec is None:
                selection = self._checkpoint_selection(model_config, device_config)
            return selection.spec

        with ExitStack() as rejected:
            try:
                discovered = b""
                if source is not None:
                    discovered = source.discover_publication(
                        model_config=model_config,
                        device_config=device_config,
                        get_spec=get_spec,
                        collective=_shares_marker(group),
                    )
                reader = None
                if isinstance(discovered, LegacyIpcReader):
                    reader = discovered
                    # A protocol-v2 single-rank reply can already own handles.
                    rejected.callback(reader.close)
                    if self.publisher is not None:
                        raise ValueError(
                            "Named tensors cannot be republished as a validated snapshot"
                        )
                    discovery_key = reader.discovery_key
                else:
                    discovery_key = discovered
                if discovery_key is not None or self.publisher is not None:
                    get_spec()
                has_marker = reader is None and discovery_key is not None
                agree = self._preload_agreement(
                    selection=selection, discovery_key=discovery_key
                )
                version = None
                leader = group is None or group.rank_in_group == 0
                if leader and source is not None and has_marker and agree.eligible:
                    version = self._read_committed_version(
                        source=source,
                        spec=selection.spec,
                        shared_marker=_shares_marker(group),
                    )
            except Exception as exc:
                if _shares_marker(group):
                    self._sync(group=group, message=RankMessage(error=repr(exc)))
                raise

            _, versions = self._sync_payload(
                group=group,
                payload_type=SelectedVersion,
                agree=agree,
                payload=SelectedVersion(version=version),
                leader_only=True,
            )
            if reader is not None:
                rejected.pop_all()
                return SnapshotSelection(
                    spec=selection.spec, legacy_reader=reader
                ), None
        return selection, versions[0].version

    def _prepare_fallback(
        self,
        *,
        source: Optional[SnapshotSource],
        spec: Optional[LoadSpec],
        device_config: DeviceConfig,
        group: Optional[GroupCoordinator],
    ) -> None:
        def release_and_validate() -> None:
            self.close()
            if source is not None:
                source.validate_fallback(spec=spec, device_config=device_config)

        self._sync_call(
            group=group, fn=release_and_validate, what="Snapshot fallback check failed"
        )

    def _select_snapshot(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
        group: Optional[GroupCoordinator],
    ) -> SnapshotSelection:
        """Try sources in caller order. Only a collective miss permits fallback."""
        selection = SnapshotSelection()
        # A publisher with no sources must also vote before entering the raw loader.
        for source in self.sources or (None,):
            selection, version = self._discover_and_agree(
                source=source,
                selection=selection,
                model_config=model_config,
                device_config=device_config,
                group=group,
            )
            if selection.legacy_reader is not None:
                return selection
            if source is not None and version is not None:
                manifest = self._lookup_manifest(
                    source=source,
                    spec=selection.spec,
                    version=version,
                    device_config=device_config,
                    group=group,
                )
                if manifest is not None:
                    return SnapshotSelection(
                        spec=selection.spec, source=source, manifest=manifest
                    )
            self._prepare_fallback(
                source=source,
                spec=selection.spec,
                device_config=device_config,
                group=group,
            )
        return selection

    def _prepare_skeleton(
        self,
        *,
        model_config: ModelConfig,
        manifest: SnapshotManifest,
        spec: LoadSpec,
        group: Optional[GroupCoordinator],
    ) -> nn.Module:
        """Build and check the meta skeleton before any rank fetches bytes."""

        # Every rank agrees on the lookup before any rank builds the reader's
        # skeleton: a model's constructor may run collectives, which a rank that
        # missed would never join.
        def prepare() -> nn.Module:
            with MetaDeviceGuard():
                skeleton = self._build_skeleton(model_config)
                load_diff.check_install(skeleton=skeleton, manifest=manifest, spec=spec)
                return skeleton

        return self._sync_call(
            group=group, fn=prepare, what="Snapshot skeleton preparation failed"
        )

    def _execute_load(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
        selection: SnapshotSelection,
        skeleton: Optional[nn.Module],
        group: Optional[GroupCoordinator],
    ) -> nn.Module:
        """Install the snapshot hit or run the fallback raw load, sync the
        outcome across ranks, and record the loader's post-load state."""
        spec = selection.spec
        manifest = selection.manifest
        source = selection.source
        error: Optional[str] = None
        model: Optional[nn.Module] = None
        origin: Optional[WeightsOrigin] = None
        maps = False
        preloaded_bytes = 0
        exported: Optional[Exported] = None
        if manifest is None:
            # A raw loader may run its own collectives. On failure, exit
            # immediately so peers blocked inside the loader can unwind.
            model, exported = self._load_raw(
                model_config=model_config,
                device_config=device_config,
                spec=spec,
                raw_only=selection.raw_only_reason,
            )
            origin = WeightsOrigin.RAW
        else:
            try:
                assert skeleton is not None and source is not None and spec is not None
                model, maps, preloaded_bytes, storages = self._load_snapshot(
                    manifest=manifest,
                    spec=spec,
                    skeleton=skeleton,
                    device_config=device_config,
                )
                write_back = self.publisher is not None and source is not self.publisher
                if maps or write_back:
                    shared = _shareable_storages(
                        model, storages, manifest=manifest, zero_copy=maps
                    )
                    if write_back:
                        # The destination supplies a fresh version and transport
                        # descriptors for the validated bytes and view metadata.
                        exported = Exported(
                            storages=storages,
                            shared=shared,
                            load_diff=manifest.load_diff,
                            attestation=manifest.attestation,
                        )
                source.on_loaded(manifest=manifest)
                origin = WeightsOrigin.SNAPSHOT
            except Exception as e:
                logger.exception("Snapshot load failed")
                error = repr(e)

        _, statuses = self._sync_payload(
            group=group,
            payload_type=LoadStatus,
            error=error,
            payload=LoadStatus(maps_shared=maps),
        )
        assert model is not None
        assert origin is not None
        self.origin = origin
        # Writers run on every rank, so one rank's mapping makes the load's shared.
        self.has_shared_weights = any(status.maps_shared for status in statuses)
        self.preloaded_weights_bytes = preloaded_bytes
        if self.publisher is not None:
            if exported is not None:
                self._pending_publish = _PendingPublish(
                    spec=spec, group=group, exported=exported
                )
            else:
                assert source is self.publisher
                self._loaded_manifest = manifest
        return model

    @mark_stage(Stage.WEIGHTS)
    def load_model(
        self, *, model_config: ModelConfig, device_config: DeviceConfig
    ) -> nn.Module:
        """Collective over resolve_load_group(self.load_config.load_group).

        Snapshot errors are reported on every rank. Raw loader exceptions
        propagate immediately because peers may be in loader collectives.

        Agree on the spec and try each source in order. After the first
        collective hit, construct, fetch, install and validate without fallback.
        Only a complete miss or an ineligible spec uses the checkpoint loader.
        """
        self._reset_load_state()
        group = resolve_load_group(self.load_config.load_group)
        selection = self._select_snapshot(
            model_config=model_config, device_config=device_config, group=group
        )
        if selection.legacy_reader is not None:
            model, self.preloaded_weights_bytes = selection.legacy_reader.install(
                model_config=model_config, group=group
            )
            self.origin = WeightsOrigin.LEGACY_IPC
            self.has_shared_weights = True
            return model

        skeleton = None
        if selection.manifest is not None:
            skeleton = self._prepare_skeleton(
                model_config=model_config,
                manifest=selection.manifest,
                spec=selection.spec,
                group=group,
            )
        return self._execute_load(
            model_config=model_config,
            device_config=device_config,
            selection=selection,
            skeleton=skeleton,
            group=group,
        )

    def _take_pending_publish(self) -> Union[SnapshotManifest, _PendingPublish]:
        if self.publisher is None:
            raise RuntimeError("Only an owner loader can publish a snapshot")
        if self._loaded_manifest is not None:
            manifest, self._loaded_manifest = self._loaded_manifest, None
            return manifest
        pending, self._pending_publish = self._pending_publish, None
        if pending is None:
            raise RuntimeError("Run load_model before publish_snapshot")
        return pending

    @staticmethod
    def _build_storages_meta(exported: Exported) -> dict[str, StorageMeta]:
        return {
            name: StorageMeta(
                nbytes=t.nbytes,
                device=t.device.type,
                device_uuid=(
                    None
                    if t.device.type == "cpu"
                    else current_platform.get_device_uuid(t.device.index)
                ),
                sharing="shared_ro" if name in exported.shared else "private",
            )
            for name, t in exported.storages.items()
        }

    def _prepare_publish(
        self, *, spec: LoadSpec, exported: Exported, leader: bool
    ) -> tuple[
        Optional[WeightTransport],
        dict[str, StorageMeta],
        dict[str, Any],
        Optional[PublishPlan],
        Optional[str],
    ]:
        """Prepare the destination's storage descriptors and publish plan."""
        if exported.error is not None:
            return None, {}, {}, None, exported.error
        transport: Optional[WeightTransport] = None
        storages_meta: dict[str, StorageMeta] = {}
        try:
            check_export_placement(spec)
            # A transport may consume these storages even if it fails partway.
            storages_meta = self._build_storages_meta(exported)
            transport = self.publisher.get_export_transport()
            source = transport.publish(
                storages=exported.storages, storages_meta=storages_meta
            )
            plan = PublishPlan(
                # Only mark the owner's live memory shared when the transport
                # actually shares owner memory (e.g. vmm_fd), not when it
                # copied bytes out (e.g. object store).
                shares_memory=bool(exported.shared) and bool(transport.owner_shares),
                # What mints the version; the leader's nonce isolates concurrent
                # publications of identical weights.
                attestation_sha256=hashlib.sha256(exported.attestation).digest(),
                nonce=uuid.uuid4().bytes if leader else b"",
            )
            return transport, storages_meta, source, plan, None
        except Exception as e:
            logger.exception("Snapshot publication preparation failed")
            return transport, storages_meta, {}, None, repr(e)

    def _mint_publish_version(
        self,
        *,
        group: Optional[GroupCoordinator],
        group_tag: str,
        plan: Optional[PublishPlan],
        error: Optional[str],
    ) -> str:
        """Sync publish plans across ranks, mark shared memory read-only, and
        mint the publication's shared version string."""
        messages, values = self._sync_payload(
            group=group,
            payload_type=PublishPlan,
            error=error,
            agree=group_tag.encode() if error is None else b"",
            payload=plan,
            close_on_error=False,
        )
        # The leader's nonce (rank 0) keeps two publications of the same bytes
        # apart, so the version must not be minted without it.
        if (
            any(len(v.attestation_sha256) != 32 for v in values)
            or len(values[0].nonce) != 16
        ):
            raise RuntimeError("A publish message has a malformed version input")
        # Read-only on every owner rank before any version can be visible, and
        # for good, even if publication fails: readers may already map it.
        self.has_shared_weights |= any(v.shares_memory for v in values)
        return hashlib.sha256(b"".join(peer.payload for peer in messages)).hexdigest()

    def _stage_manifest(
        self,
        *,
        tag: str,
        version: str,
        storages_meta: dict[str, StorageMeta],
        exported: Exported,
        source: dict[str, Any],
        group: Optional[GroupCoordinator],
    ) -> SnapshotManifest:
        """Build and privately stage this rank's manifest, then sync all ranks."""

        def stage() -> SnapshotManifest:
            manifest = SnapshotManifest(
                version=version,
                spec_digest=tag,
                storages=storages_meta,
                load_diff=exported.load_diff,
                attestation=exported.attestation,
                source=source,
            )
            self.publisher.stage(tag=tag, manifest=manifest)
            return manifest

        return self._sync_call(
            group=group,
            fn=stage,
            what="Snapshot staging failed",
            close_on_error=False,
        )

    def publish_snapshot(self) -> SnapshotManifest:
        """Owner only, collective. Call after dropping the model if the
        transport consumes storages (vmm_fd).

        A hit from the publisher itself is already committed. A hit from
        another source is published from its validated storages. Call before
        any mutation of the loaded model or its private buffers.
        """
        pending = self._take_pending_publish()
        if isinstance(pending, SnapshotManifest):
            return pending

        spec, group, exported = pending.spec, pending.group, pending.exported
        leader = group is None or group.rank_in_group == 0
        group_tag = _group_tag(spec, shared=_shares_marker(group))
        tag = spec.digest()
        transport, storages_meta, source, plan, error = self._prepare_publish(
            spec=spec, exported=exported, leader=leader
        )

        version: Optional[str] = None
        commit_started = False
        try:
            version = self._mint_publish_version(
                group=group, group_tag=group_tag, plan=plan, error=error
            )
            manifest = self._stage_manifest(
                tag=tag,
                version=version,
                storages_meta=storages_meta,
                exported=exported,
                source=source,
                group=group,
            )
            commit_started = True
            self._sync_call(
                group=group,
                fn=lambda: (
                    self.publisher.commit(group_tag=group_tag, version=manifest.version)
                    if leader
                    else None
                ),
                what="Snapshot commit failed",
                close_on_error=False,
            )
        except BaseException:
            if transport is not None:
                self._discard_publication(
                    transport=transport,
                    tag=tag,
                    group_tag=group_tag,
                    version=version,
                    commit_started=commit_started,
                )
            raise
        return manifest

    def _discard_publication(
        self,
        *,
        transport: WeightTransport,
        tag: str,
        group_tag: str,
        version: Optional[str],
        commit_started: bool,
    ) -> None:
        if version is not None:
            # Hide the version and remove staged metadata before draining or closing.
            try:
                self.publisher.discard(tag=tag, group_tag=group_tag, version=version)
            except BaseException as exc:
                if commit_started:
                    _RETAINED_PUBLISHED_TRANSPORTS.append(transport)
                if not isinstance(exc, Exception):
                    raise
                logger.exception("Could not discard snapshot version %s", version)
                if commit_started:
                    return
            if commit_started:
                try:
                    drained = bool(transport.drain())
                except BaseException as exc:
                    _RETAINED_PUBLISHED_TRANSPORTS.append(transport)
                    if not isinstance(exc, Exception):
                        raise
                    logger.exception("Could not drain readers for snapshot %s", version)
                    return
                if not drained:
                    logger.warning(
                        "Readers remain active for snapshot %s; retaining transport",
                        version,
                    )
                    _RETAINED_PUBLISHED_TRANSPORTS.append(transport)
                    return
        try:
            transport.close()
        except Exception:
            logger.exception(
                "Could not close transport for rejected snapshot publication"
            )

    def _preloaded_weights_bytes(
        self,
        *,
        manifest: SnapshotManifest,
        transport: WeightTransport,
        device_config: DeviceConfig,
    ) -> int:
        if not transport.zero_copy:
            return 0
        reported = transport.preloaded_weights_bytes
        if reported is not None:
            if (
                isinstance(reported, bool)
                or not isinstance(reported, int)
                or reported < 0
            ):
                raise RuntimeError(
                    f"Transport reported invalid preloaded_weights_bytes={reported!r}"
                )
            return reported
        local_uuid = _local_device_uuid(device_config)
        if local_uuid is None:
            return 0
        return sum(
            meta.nbytes
            for meta in manifest.storages.values()
            if meta.device != "cpu"
            and meta.sharing == "shared_ro"
            and meta.device_uuid == local_uuid
        )

    def _load_snapshot(
        self,
        *,
        manifest: SnapshotManifest,
        spec: LoadSpec,
        skeleton: nn.Module,
        device_config: DeviceConfig,
    ) -> tuple[nn.Module, bool, int, dict[str, torch.Tensor]]:
        """Install one reader's storages and retain their owner independently of the session."""
        transport = self._transport
        if transport is None:
            raise RuntimeError("Snapshot load has no active transport")
        storage = VmmWeightStorage()
        try:
            storages = transport.fetch(
                manifest=manifest, device=device_config.device, storage=storage
            )
            zero_copy = bool(transport.zero_copy)
            preloaded_bytes = self._preloaded_weights_bytes(
                manifest=manifest, transport=transport, device_config=device_config
            )
        except BaseException:
            storage.close()
            raise

        # Pin before installation: even a failed install may leave live views.
        if zero_copy or storage.num_allocations:
            _LOADED_SNAPSHOT_MAPPINGS.append((storage, tuple(storages.values())))
        else:
            storage.close()
        try:
            model = load_diff.install(
                skeleton=skeleton, manifest=manifest, storages=storages, spec=spec
            ).eval()
            validator.validate(
                model=model,
                storages=storages,
                attestation=manifest.attestation,
                spec=spec,
            )
        finally:
            # Even a shared mapping can include asynchronous copies of private buffers.
            # Retain the session if the fence fails, otherwise retry a failed
            # close during collective cleanup.
            if device_config.device.type != "cpu":
                try:
                    if device_config.device.type == "mps":
                        torch.mps.synchronize()
                    else:
                        torch.get_device_module(device_config.device).current_stream(
                            device_config.device
                        ).synchronize()
                except BaseException:
                    _RETAINED_PUBLISHED_TRANSPORTS.append(transport)
                    self._transport = None
                    raise
            transport.close()
            self._transport = None
        return model, zero_copy, preloaded_bytes, storages

    def _build_skeleton(self, model_config: ModelConfig) -> nn.Module:
        quant_config = self.model_quant_config(model_config)
        with set_default_torch_dtype(model_config.dtype), torch.device("meta"):
            return _initialize_model(model_config, self.load_config, quant_config)

    def _export_model(
        self, *, model: nn.Module, constructed: Any, spec: LoadSpec
    ) -> Exported:
        """Owner: export and attest ``model`` right after its raw load."""
        try:
            # Freeze the reference before export can mutate the raw model.
            reference = validator.observe(model=model, spec=spec)
            storages, payload = load_diff.export(
                model=model, constructed=constructed, spec=spec
            )
            reference.check_storages(storages)
            return Exported(
                storages=storages,
                shared=_shareable_storages(model, storages),
                load_diff=payload,
                attestation=reference.attestation,
            )
        except Exception as e:  # synced in publish_snapshot, so no rank waits
            logger.exception("Snapshot export failed")
            return Exported(storages={}, error=repr(e))

    def _load_raw(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
        spec: Optional[LoadSpec],
        raw_only: Optional[str],
    ) -> tuple[nn.Module, Optional[Exported]]:
        raw_config = dataclasses.replace(
            self.load_config,
            load_format=self.load_config.fallback_load_format,
            fallback_load_format=LoadFormat.AUTO,
        )
        loader = get_model_loader(raw_config, model_config)
        if isinstance(loader, WeightSnapshotLoader):
            raise ValueError(f"{raw_config.load_format} is not a raw load format")
        if self.publisher is None:
            return (
                loader.load_model(
                    model_config=model_config, device_config=device_config
                ).eval(),
                None,
            )
        assert spec is not None
        publish_rejection = raw_only
        if publish_rejection is None:
            try:
                require_checkpoint_loader(loader, model_config)
            except ValueError as e:
                publish_rejection = str(e)
        if publish_rejection is not None:
            model = loader.load_model(
                model_config=model_config, device_config=device_config
            ).eval()
            return model, Exported(storages={}, error=publish_rejection)

        assert isinstance(loader, DefaultModelLoader)
        model = loader.construct_model(
            model_config=model_config, device_config=device_config
        )
        constructed = load_diff.record_construction(model)
        model = loader.load_weights(
            model=model, model_config=model_config, device_config=device_config
        )
        exported = self._export_model(model=model, constructed=constructed, spec=spec)
        return model, exported
