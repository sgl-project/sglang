# SPDX-License-Identifier: Apache-2.0
"""Snapshot loading: the order every snapshot source follows (sgl-project/sglang#50943).

Owners and readers first call pre_load_check to identify the load, check that it
may use a snapshot, look up a snapshot, preflight any hit and vote. A reader with
a hit fetches, installs and validates it. Every prepared load votes on its
result. An owner that loaded from a checkpoint can then export and publish it
under the prepared identity.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import logging
import time
import uuid
import weakref
from abc import abstractmethod
from typing import TYPE_CHECKING, Any, NamedTuple, Optional, Union

import msgspec
import torch
from torch import nn

from sglang.srt.configs.load_config import LoadFormat
from sglang.srt.model_loader.loader import (
    BaseModelLoader,
    _initialize_model,
    get_model_loader,
)
from sglang.srt.model_loader.utils import on_model_constructed, set_default_torch_dtype
from sglang.srt.platforms import current_platform
from sglang.srt.weight_cache import load_diff, validator
from sglang.srt.weight_cache.config import (
    SNAPSHOT_POLICY_DIGEST,
    SnapshotSettings,
    build_load_spec,
    require_checkpoint_loader,
    snapshot_settings,
    snapshot_support,
)
from sglang.srt.weight_cache.coordinator import (
    BALLOT_REVISION,
    Ballot,
    ballot_values,
    vote,
)
from sglang.srt.weight_cache.schema import LoadSpec, SnapshotManifest, StorageMeta
from sglang.srt.weight_cache.transport import WeightTransport
from sglang.srt.weight_cache.utils import PreflightDeviceGuard

if TYPE_CHECKING:
    from sglang.srt.configs.device_config import DeviceConfig
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.distributed.parallel_state import GroupCoordinator

logger = logging.getLogger(__name__)

# An installed tensor or view can outlive the model, including on an install or
# validation failure. Keep the backing tensors and their mapping owners alive
# until the process exits. Also retain published transports whose post-commit
# rollback could not revoke or drain active readers.
_LOADED_SNAPSHOT_MAPPINGS: list[tuple[WeightTransport, tuple[torch.Tensor, ...]]] = []
_RETAINED_PUBLISHED_TRANSPORTS: list[WeightTransport] = []


class Found(NamedTuple):
    """The source has this rank's snapshot."""

    manifest: SnapshotManifest
    transport: WeightTransport


@dataclasses.dataclass(frozen=True)
class Pending:
    """The owner is still publishing; ask again after ``retry_after`` seconds."""

    retry_after: float


class WeightsOrigin(enum.Enum):
    """Where one rank's weights came from. Whether a snapshot's storages were
    copied or mapped is the transport's concern; see shares_weights."""

    RAW = "raw"  # loaded from the checkpoint
    SNAPSHOT = "snapshot"  # installed from a snapshot


def _shares_marker(group: Optional[GroupCoordinator]) -> bool:
    """Whether the shards of a load share one commit marker: only a load that votes
    in a group of several ranks. A load without a group, or with a group of one,
    keeps a marker per shard, so that ranks publishing alone do not overwrite
    each other's, and a one-rank load finds its marker whichever way it votes."""
    return group is not None and group.world_size > 1


def _format_identity(fmt: Any) -> tuple[str, str]:
    """Canonical (kind, value) identity for a LoadFormat enum, string, or loader class."""
    if isinstance(fmt, LoadFormat):
        return ("format", fmt.value)
    if isinstance(fmt, str):
        return ("format", LoadFormat(fmt.lower()).value)
    if isinstance(fmt, type):
        return ("class", f"{fmt.__module__}.{fmt.__qualname__}")
    raise ValueError(f"Unsupported load format {fmt!r}")


def _group_tag(spec: LoadSpec, *, shared: bool) -> str:
    """The key of a publication's commit marker (see _shares_marker)."""
    return spec.digest(include_rank=False) if shared else spec.digest()


def _vote_or_close(
    *, loader: BaseModelLoader, group: Optional[GroupCoordinator], ballot: Ballot
) -> list[Ballot]:
    try:
        return vote(group=group, ballot=ballot)
    except BaseException:
        try:
            loader.close()
        except Exception:
            logger.exception("Failed to close a rejected snapshot load")
        raise


def pre_load_check(
    *,
    loader: BaseModelLoader,
    model_config: ModelConfig,
    checkpoint_id: str,
    device_config: DeviceConfig,
    group: Optional[GroupCoordinator],
    settings: Optional[SnapshotSettings] = None,
) -> Optional[SnapshotManifest]:
    """Pick a version and vote, look it up and vote, then preflight a hit and
    vote, before fetching or loading raw.

    After it returns, every rank loads the same snapshot version, or every rank
    loads raw. Only the leader (the group's first rank) reads the commit marker,
    so an owner that announces or retracts while the ranks look up cannot split
    them: every rank looks up the leader's version, and if any rank no longer
    finds it, every rank loads raw. An owner publishes under the identity built
    here. ``group`` is every rank that loads this model, and only those
    (utils.resolve_load_group), the same on every one of them: a vote cannot
    repair a group the ranks disagree on. None is a load that each rank decides
    alone. A load that snapshot_support refuses skips the lookup and loads raw,
    after the source's _check_raw_fallback. ``settings`` defaults to
    snapshot_settings(), read here so that an error reading them reaches the
    vote.
    """
    manifest, error = None, None
    agree = payload = b""
    leader = group is None or group.rank_in_group == 0
    is_snapshot_loader = isinstance(loader, SnapshotLoader)
    try:
        spec = build_load_spec(
            model_config,
            checkpoint_id=checkpoint_id,
            device=device_config.device,
            draft_model_idx=loader.load_config.draft_model_idx,
            any_transport=True,
        )
        if settings is None:
            settings = snapshot_settings()
        raw_only = snapshot_support(spec, settings=settings)
        loader.close()  # drop any earlier lookup
        version = None
        if raw_only is not None:
            if is_snapshot_loader:
                loader._check_raw_fallback(spec=spec, device_config=device_config)
        elif is_snapshot_loader and leader:
            version = loader.committed_version(
                spec=spec, shared_marker=_shares_marker(group)
            )
        # Ranks that differ in ballot revision, policy or decision (a refused
        # rank next to an eligible miss would publish where its peer does not)
        # all stop.
        decision = "eligible" if raw_only is None else "raw_only"
        loader_role = (
            (
                "snapshot",
                bool(loader._owner),
                _format_identity(loader.load_config.fallback_load_format),
            )
            if is_snapshot_loader
            else ("raw", False, _format_identity(loader.load_config.load_format))
        )
        agree = msgspec.msgpack.encode(
            (
                spec.digest(include_rank=False),
                BALLOT_REVISION,
                SNAPSHOT_POLICY_DIGEST,
                decision,
                loader_role,
            )
        )
        payload = msgspec.msgpack.encode((BALLOT_REVISION, version or ""))
    except Exception as e:  # every rank must learn it before any rank moves on
        error = repr(e)
    ballots = _vote_or_close(
        loader=loader,
        group=group,
        ballot=Ballot(error=error, agree=agree, payload=payload),
    )
    try:
        (version,) = ballot_values(ballots[:1], str)[0]  # the leader's choice
    except Exception:
        loader.close()
        raise
    if version:  # only a snapshot loader's leader reads a version
        manifest = _lookup_version(
            loader=loader,
            spec=spec,
            version=version,
            device_config=device_config,
            group=group,
        )
    # Every rank agrees on the lookup before any rank builds the reader's
    # skeleton: a model's constructor may run collectives, which a rank that
    # missed would never join.
    if manifest is not None:
        try:
            loader._preflight(model_config=model_config, manifest=manifest, spec=spec)
        except Exception as e:
            error = repr(e)
        _vote_or_close(loader=loader, group=group, ballot=Ballot(error=error))
    if error is None and is_snapshot_loader:
        loader._prepared_spec = spec
        loader._publish_rejection = raw_only  # a raw-only owner cannot publish
        loader._prepared_group = group
        loader._ready_for_load = True
    return manifest


def _lookup_version(
    *,
    loader: SnapshotLoader,
    spec: LoadSpec,
    version: str,
    device_config: DeviceConfig,
    group: Optional[GroupCoordinator],
) -> Optional[SnapshotManifest]:
    """Every rank looks up the leader's ``version`` and votes. A rank that no
    longer finds it (retracted or withdrawn since the leader read the marker)
    makes every rank load raw; an error on any rank stops every rank."""
    manifest, error, extra = None, None, b""
    try:
        manifest = loader.lookup(
            spec=spec, device_config=device_config, version=version
        )
        if manifest is not None:
            loader._check_manifest_spec(spec=spec, manifest=manifest)
            if manifest.policy_digest != SNAPSHOT_POLICY_DIGEST:
                raise ValueError("Snapshot was published under another snapshot policy")
            # Validate the attestation format BEFORE the lookup vote so an
            # unknown/corrupt format stops every rank together before any rank
            # enters _build_skeleton() (which may run constructor collectives).
            validator.preflight(attestation=manifest.attestation)
            extra = loader._lookup_agree_extra(spec=spec, manifest=manifest)
            if type(extra) is not bytes:
                raise TypeError(
                    "_lookup_agree_extra must return canonical bytes, "
                    f"got {type(extra).__name__}"
                )
    except Exception as e:
        error = repr(e)
    ballots = _vote_or_close(
        loader=loader,
        group=group,
        ballot=Ballot(
            error=error,
            agree=msgspec.msgpack.encode((version, BALLOT_REVISION)),
            payload=msgspec.msgpack.encode(
                (BALLOT_REVISION, manifest is not None, extra)
            ),
        ),
    )
    try:
        found = ballot_values(ballots, bool, bytes)
        if not all(hit for hit, _ in found):
            loader.close()  # the version left before every rank found it
            return None
        if len({extra for _, extra in found}) > 1:
            raise RuntimeError("Ranks found the snapshot with different source details")
    except Exception:
        loader.close()
        raise
    return manifest


class Exported(msgspec.Struct, frozen=True, kw_only=True):
    """What one owner rank prepared to publish; it holds no reference to the model."""

    storages: dict[str, torch.Tensor]
    shared: frozenset[str] = frozenset()  # storages that back an nn.Parameter
    spec: Optional[LoadSpec] = None
    load_diff: bytes = b""
    attestation: bytes = b""
    error: Optional[str] = None  # voted on by publish_snapshot


class SnapshotLoader(BaseModelLoader):
    """Base of the loaders that can read a snapshot: cache daemon, store, peer.

    Sources implement _find_committed, _find_once, private staging, and the
    shared commit marker.
    A snapshot is installed without post-processing. After a miss, load_model
    uses the configured fallback loader. An owner records construction when
    loading from a supported checkpoint format. One object serves one load.

    An engine with a draft model makes two loads, each with its own object, spec
    (LoadSpec.role) and snapshot: the target first (pre_load_check, load_model,
    and on an owner export_snapshot and publish_snapshot), then the draft. Each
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
        owner: bool = False,
        max_pending_wait: float = 300.0,
    ):
        super().__init__(load_config)
        self._owner = owner
        self._max_pending_wait = max_pending_wait  # seconds lookup waits on Pending
        self._prepared_spec: Optional[LoadSpec] = None
        self._prepared_group: Optional[GroupCoordinator] = None
        self._ready_for_load = False
        self._manifest: Optional[SnapshotManifest] = None
        self._transport: Optional[WeightTransport] = None
        self._prepared_snapshot: Optional[tuple[nn.Module, Any]] = None
        self._constructed: Optional[
            tuple[weakref.ReferenceType[nn.Module], tuple[Any, Any]]
        ] = None
        self._publish_rejection: Optional[str] = None
        # Set by load_model; WeightsOrigin of this rank's weights.
        self.origin: Optional[WeightsOrigin] = None
        # Set by load_model (some rank of the load maps an owner's memory) and by
        # publish_snapshot (some owner rank shared a storage; conservative, as a
        # transport may copy). See shares_weights.
        self.has_shared_weights = False

    @abstractmethod
    def _find_committed(self, *, group_tag: str) -> Optional[Union[str, Pending]]:
        """Leader: one read of the shared commit marker under ``group_tag``;
        committed_version retries it while the owner is pending.

        Return the version the marker selects, None if there is none (every
        rank loads raw), Pending while the owner is still publishing, and raise
        if the source cannot serve this load (every rank stops; none loads raw).
        Only the leader calls it, once per load; every rank then looks up that
        version with _find_once. This is read-only and must finish within a
        bounded time.
        """

    @abstractmethod
    def _find_once(
        self, *, tag: str, version: str, device_config: DeviceConfig
    ) -> Optional[Union[Found, Pending]]:
        """One attempt to find this rank's manifest and transport under ``tag``
        at exactly ``version``; lookup retries it while the owner is pending.

        Return None if that version is gone, for example retracted or withdrawn
        since the leader read the marker (every rank loads raw), Pending while
        the owner is still publishing, and raise if the source cannot serve this
        load (every rank stops; none loads raw). Never return another version.
        This is read-only and must finish within a bounded time. A source that
        asks another process checks that process's protocol version before it
        accepts any handle, and no source returns a snapshot of another
        SNAPSHOT_POLICY_DIGEST to a reader that cannot check it (a versioned
        handshake, or a namespace per policy).
        """

    def _check_raw_fallback(
        self, *, spec: LoadSpec, device_config: DeviceConfig
    ) -> None:
        """Before a refused load goes raw: raise if this source already holds this
        GPU's weights for the load, as an external daemon may; a second, raw copy
        may not fit. A source that cannot hold them has nothing to check."""

    def _check_manifest_spec(
        self, *, spec: LoadSpec, manifest: SnapshotManifest
    ) -> None:
        """Verify that ``manifest`` matches ``spec``; subclasses supporting
        verified cross-replica reuse (e.g. pure-replica DP) may override."""
        if manifest.spec_digest != spec.digest():
            raise ValueError(
                f"Snapshot was published for LoadSpec {manifest.spec_digest}, "
                f"expected {spec.digest()}"
            )

    def _lookup_agree_extra(
        self, *, spec: LoadSpec, manifest: Optional[SnapshotManifest]
    ) -> bytes:
        """Optional source-specific canonical bytes for a found ``manifest``
        (e.g. transfer mode or Tier 1 source versions). Once every rank found
        the version, ranks that return different bytes all stop."""
        return b""

    @abstractmethod
    def _stage(self, *, tag: str, manifest: SnapshotManifest) -> None:
        """Owner: store this rank's manifest privately under tag and version."""

    @abstractmethod
    def _announce(self, *, tag: str, version: str) -> None:
        """Owner leader: atomically mark the staged version visible under the group tag."""

    @abstractmethod
    def _retract(self, *, tag: str, version: str) -> None:
        """Owner: atomically revoke this version under the group tag.

        Idempotent across ranks. A revoked version cannot be announced later.
        Any other committed version under the same tag stays visible.
        """

    @abstractmethod
    def _withdraw(self, *, tag: str, manifest: SnapshotManifest) -> None:
        """Owner: discard this rank's private staging. Idempotent."""

    def committed_version(
        self, *, spec: LoadSpec, shared_marker: bool = True
    ) -> Optional[str]:
        """Leader: the version the commit marker selects for this load, None if
        none; ``shared_marker`` as from _shares_marker."""
        group_tag = _group_tag(spec, shared=shared_marker)
        return self._until_published(lambda: self._find_committed(group_tag=group_tag))

    def lookup(
        self, *, spec: LoadSpec, device_config: DeviceConfig, version: str
    ) -> Optional[SnapshotManifest]:
        """Find this rank's snapshot at the leader's ``version``."""
        self.close()
        tag = spec.digest()
        found = self._until_published(
            lambda: self._find_once(
                tag=tag, version=version, device_config=device_config
            )
        )
        if found is not None:
            self._manifest, self._transport = found
            if self._manifest.version != version:
                raise RuntimeError(
                    f"The source returned snapshot version {self._manifest.version}, "
                    f"expected {version}"
                )
        return self._manifest

    def _until_published(self, find):
        """``find()``, retried while it returns Pending, up to max_pending_wait."""
        deadline = time.monotonic() + self._max_pending_wait
        while isinstance(found := find(), Pending):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(
                    f"The owner did not publish within {self._max_pending_wait:g} s"
                )
            time.sleep(min(found.retry_after, remaining))
        return found

    def load_model(
        self, *, model_config: ModelConfig, device_config: DeviceConfig
    ) -> nn.Module:
        if not self._ready_for_load:
            raise RuntimeError("Run a fresh pre_load_check before load_model")
        self._ready_for_load = False
        self.origin, self.has_shared_weights = None, False

        group = self._prepared_group
        error, model, origin, maps = None, None, None, False
        try:
            if self._manifest is None:
                model = self._load_raw(
                    model_config=model_config, device_config=device_config
                )
                origin = WeightsOrigin.RAW
            else:
                model, maps = self._load_snapshot(device_config=device_config)
                origin = WeightsOrigin.SNAPSHOT
        except Exception as e:
            error = repr(e)
        ballots = _vote_or_close(
            loader=self,
            group=group,
            ballot=Ballot(
                error=error, payload=msgspec.msgpack.encode((BALLOT_REVISION, maps))
            ),
        )
        assert model is not None
        try:
            results = ballot_values(ballots, bool)
        except Exception:
            self.close()  # nothing exports or publishes a load not agreed on
            raise
        self.origin = origin
        # Writers run on every rank, so one rank's mapping makes the load's shared.
        self.has_shared_weights = any(maps for (maps,) in results)
        return model

    def close(self) -> None:
        self._prepared_spec = None
        self._prepared_group = None
        self._prepared_snapshot = None
        self._ready_for_load = False
        self._constructed = None
        self._publish_rejection = None
        self._manifest = None
        if self._transport is not None:
            self._transport.close()
            self._transport = None

    def export_snapshot(self, *, model: nn.Module) -> Exported:
        """Owner: export and attest ``model``, which this loader loaded raw.

        Run pre_load_check before the raw load. Every rank exports before any
        forward pass and before the engine's post-load steps. With a transport
        that consumes the storages (vmm_fd), the caller then drops ``model``
        and the caches holding its tensors, and calls publish_snapshot.
        """
        constructed, self._constructed = self._constructed, None
        try:
            if self._prepared_spec is None:
                raise RuntimeError("Run pre_load_check before the owner's raw load")
            if self._publish_rejection is not None:
                raise ValueError(self._publish_rejection)
            if constructed is None or constructed[0]() is not model:
                raise RuntimeError(
                    "Only a model that this owner loaded directly from a checkpoint can publish"
                )
            diff_record, check_record = constructed[1]
            storages, payload = load_diff.export(
                model=model, constructed=diff_record, spec=self._prepared_spec
            )
            attestation = validator.attest(
                model=model,
                storages=storages,
                constructed=check_record,
                spec=self._prepared_spec,
            )
            params = {p.untyped_storage().data_ptr() for p in model.parameters()}
            return Exported(
                storages=storages,
                shared=frozenset(
                    name
                    for name, t in storages.items()
                    if t.untyped_storage().data_ptr() in params
                ),
                spec=self._prepared_spec,
                load_diff=payload,
                attestation=attestation,
            )
        except Exception as e:  # voted on in publish_snapshot, so no rank waits
            return Exported(storages={}, error=repr(e))

    def publish_snapshot(
        self,
        *,
        exported: Exported,
        transport: WeightTransport,
        group: Optional[GroupCoordinator],
    ) -> SnapshotManifest:
        """Stage the shards and commit one shared version after all ranks are ready."""
        spec, self._prepared_spec = self._prepared_spec, None
        group_matches = group is self._prepared_group
        if spec is not None:
            group = self._prepared_group
        self._prepared_group = None
        leader = group is None or group.rank_in_group == 0
        agree = b""
        payload = b""
        tag = group_tag = ""
        storages_meta = {}
        error, source = exported.error, {}
        if error is None:
            try:
                if spec is None:
                    raise RuntimeError("Run pre_load_check before the owner's raw load")
                if not group_matches:
                    raise RuntimeError("Snapshot publication must use the load group")
                if exported.spec is not spec:
                    raise RuntimeError(
                        "The export belongs to a different prepared load"
                    )
                group_tag = _group_tag(spec, shared=_shares_marker(group))
                tag = spec.digest()
                agree = msgspec.msgpack.encode(
                    (group_tag, BALLOT_REVISION, SNAPSHOT_POLICY_DIGEST)
                )
                # A transport may consume these storages even if it fails partway.
                storages_meta = {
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
                source = transport.publish(
                    storages=exported.storages, storages_meta=storages_meta
                )
                payload = msgspec.msgpack.encode(
                    (
                        BALLOT_REVISION,
                        # Only mark the owner's live memory shared when the
                        # transport actually shares owner memory (e.g. vmm_fd),
                        # not when it copied bytes out (e.g. object store).
                        bool(exported.shared) and bool(transport.owner_shares),
                        # What mints the version; the leader's nonce isolates
                        # concurrent publications of identical weights.
                        hashlib.sha256(exported.attestation).digest(),
                        uuid.uuid4().bytes if leader else b"",
                    )
                )
            except Exception as e:
                error = repr(e)
        manifest = None
        commit_started = False
        try:
            ballots = vote(
                group=group, ballot=Ballot(error=error, agree=agree, payload=payload)
            )
            # Read-only on every owner rank before any version can be visible, and
            # for good, even if publication fails: readers may already map it.
            values = ballot_values(ballots, bool, bytes, bytes)
            # The leader's nonce (rank 0) keeps two publications of the same
            # bytes apart, so the version must not be minted without it.
            if any(len(h) != 32 for _, h, _ in values) or len(values[0][2]) != 16:
                raise RuntimeError("A publish ballot has a malformed version input")
            shared = [s for s, _, _ in values]
            self.has_shared_weights = any(shared)
            error = None
            try:
                assert spec is not None
                manifest = SnapshotManifest(
                    version=hashlib.sha256(
                        b"".join(peer.payload for peer in ballots)
                    ).hexdigest(),
                    spec_digest=tag,
                    storages=storages_meta,
                    load_diff=exported.load_diff,
                    policy_digest=SNAPSHOT_POLICY_DIGEST,
                    attestation=exported.attestation,
                    source=source,
                )
                self._stage(tag=tag, manifest=manifest)
            except Exception as e:
                error = repr(e)
            vote(group=group, ballot=Ballot(error=error))

            assert manifest is not None
            commit_started = True
            error = None
            try:
                if leader:
                    self._announce(tag=group_tag, version=manifest.version)
            except Exception as e:
                error = repr(e)
            vote(group=group, ballot=Ballot(error=error))
        except BaseException:
            self._discard_publication(
                transport=transport,
                tag=tag,
                manifest=manifest,
                committed_tag=group_tag if commit_started else None,
            )
            raise
        return manifest

    def _discard_publication(
        self,
        *,
        transport: WeightTransport,
        tag: str,
        manifest: Optional[SnapshotManifest],
        committed_tag: Optional[str],
    ) -> None:
        if manifest is not None:
            if committed_tag is not None:
                # All ranks hide the version before draining readers or removing data.
                try:
                    retracted = self._retract(
                        tag=committed_tag, version=manifest.version
                    )
                except BaseException as exc:
                    _RETAINED_PUBLISHED_TRANSPORTS.append(transport)
                    if not isinstance(exc, Exception):
                        raise
                    logger.exception(
                        "Could not revoke snapshot version %s", manifest.version
                    )
                    return
                if retracted is False:
                    logger.warning(
                        "Revocation of snapshot version %s returned False; retaining transport",
                        manifest.version,
                    )
                    _RETAINED_PUBLISHED_TRANSPORTS.append(transport)
                    return
                try:
                    drained = bool(transport.drain())
                except BaseException as exc:
                    _RETAINED_PUBLISHED_TRANSPORTS.append(transport)
                    if not isinstance(exc, Exception):
                        raise
                    logger.exception(
                        "Could not drain readers for snapshot %s", manifest.version
                    )
                    return
                if not drained:
                    logger.warning(
                        "Readers remain active for snapshot %s; retaining transport",
                        manifest.version,
                    )
                    _RETAINED_PUBLISHED_TRANSPORTS.append(transport)
                    return
            try:
                self._withdraw(tag=tag, manifest=manifest)
            except Exception:
                logger.exception(
                    "Could not remove staged snapshot %s", manifest.version
                )
        try:
            transport.close()
        except Exception:
            logger.exception(
                "Could not close transport for rejected snapshot publication"
            )

    def _preflight(
        self,
        *,
        model_config: ModelConfig,
        manifest: SnapshotManifest,
        spec: LoadSpec,
    ) -> None:
        with PreflightDeviceGuard():
            skeleton = self._build_skeleton(model_config)
            load_diff.preflight(skeleton=skeleton, manifest=manifest, spec=spec)
            constructed = validator.record_construction(skeleton)
        self._prepared_snapshot = (skeleton, constructed)

    def _load_snapshot(self, *, device_config: DeviceConfig) -> tuple[nn.Module, bool]:
        """The installed model, and whether any storage maps an owner's memory."""
        manifest, transport = self._manifest, self._transport
        spec = self._prepared_spec
        prepared, self._prepared_snapshot = self._prepared_snapshot, None
        if manifest is None or transport is None or prepared is None or spec is None:
            raise RuntimeError("A snapshot load requires a fresh pre_load_check")
        skeleton, constructed = prepared
        storages = transport.fetch(manifest=manifest, device=device_config.device)
        zero_copy = bool(transport.zero_copy)
        if zero_copy:
            _LOADED_SNAPSHOT_MAPPINGS.append((transport, tuple(storages.values())))
            self._transport = None  # pinned for the process lifetime from here on
        try:
            model = load_diff.install(
                skeleton=skeleton, manifest=manifest, storages=storages, spec=spec
            ).eval()
            validator.validate(
                model=model,
                storages=storages,
                attestation=manifest.attestation,
                constructed=constructed,
                spec=spec,
            )
        finally:
            if not zero_copy:
                # Copy-only loads own their copied tensors on ``model``: do not
                # pin backing storages globally. Synchronize the device stream
                # (CUDA/XPU/NPU) so any async copy from a temporary mapping
                # finishes reading before close() releases it. If the fence
                # itself fails, retain the transport without closing so active
                # readers cannot fault; otherwise clear self._transport only
                # after close() succeeds so _vote_or_close() can retry on error.
                if device_config.device.type != "cpu":
                    try:
                        if device_config.device.type == "mps":
                            torch.mps.synchronize()
                        else:
                            torch.get_device_module(
                                device_config.device
                            ).current_stream(device_config.device).synchronize()
                    except BaseException:
                        _RETAINED_PUBLISHED_TRANSPORTS.append(transport)
                        self._transport = None
                        raise
                transport.close()
                self._transport = None
        return model, zero_copy

    def _build_skeleton(self, model_config: ModelConfig) -> nn.Module:
        quant_config = self.model_quant_config(model_config)
        with set_default_torch_dtype(model_config.dtype), torch.device("meta"):
            return _initialize_model(model_config, self.load_config, quant_config)

    def _load_raw(
        self, *, model_config: ModelConfig, device_config: DeviceConfig
    ) -> nn.Module:
        self._constructed = None
        raw_config = dataclasses.replace(
            self.load_config,
            load_format=self.load_config.fallback_load_format,
            fallback_load_format=LoadFormat.AUTO,
        )
        loader = get_model_loader(raw_config, model_config)
        if isinstance(loader, SnapshotLoader):
            raise ValueError(f"{raw_config.load_format} is not a raw load format")
        if self._owner and self._publish_rejection is None:
            try:
                require_checkpoint_loader(loader)
            except ValueError as e:
                self._publish_rejection = str(e)
        if not self._owner or self._publish_rejection is not None:
            return loader.load_model(
                model_config=model_config, device_config=device_config
            ).eval()
        records = {}

        def record(model: nn.Module) -> None:
            records[id(model)] = (weakref.ref(model), self._record_construction(model))

        with on_model_constructed(record):
            model = loader.load_model(
                model_config=model_config, device_config=device_config
            ).eval()
        self._constructed = records.get(id(model))
        return model

    @staticmethod
    def _record_construction(model: nn.Module) -> tuple[Any, Any]:
        return (
            load_diff.record_construction(model),
            validator.record_construction(model),
        )
