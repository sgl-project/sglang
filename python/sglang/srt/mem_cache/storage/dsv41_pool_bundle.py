"""Immutable page generations for the actual native DSV4 C1/C2 pool plan.

A manifest is the sole commit point. Bare legacy pool keys never establish a
bundle, and readers keep the selected generation for the entire logical page.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

from sglang.srt.mem_cache.persistent_artifact import Dsv41PageBundleRef, Dsv41PageObject


@dataclass(frozen=True)
class Dsv41PoolBundle:
    names: tuple[str, ...]
    fingerprint: str

    schema = "dsv41-pool-bundle-v1"

    @classmethod
    def from_plan(cls, plan):
        names = tuple(sorted(str(name) for name in plan.pool_names))
        fingerprint = plan.fingerprint
        if not names or len(names) != len(set(names)):
            raise ValueError("A persistent bundle requires unique physical pools")
        if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
            raise ValueError("A persistent bundle requires a SHA256 pool plan")
        return cls(names, fingerprint)

    def _key(self, *parts):
        descriptor = [self.schema, self.fingerprint, *parts]
        return hashlib.sha256(
            json.dumps(descriptor, separators=(",", ":")).encode()
        ).hexdigest()

    def manifest_key(self, logical_key, namespace):
        return "dsv41b1m_" + self._key(logical_key, namespace)

    def object_key(self, logical_key, namespace, generation, pool):
        if pool not in self.names or not re.fullmatch(r"[0-9a-f]{32}", generation):
            raise ValueError("Invalid persistent bundle generation or pool")
        return "dsv41b1o_" + self._key(logical_key, namespace, generation, pool)

    def describe(self, backend, compatibility, namespace, manifest, *, suffix=""):
        return Dsv41PageBundleRef(
            backend=backend,
            compatibility=compatibility,
            namespace=namespace,
            fingerprint=self.fingerprint,
            logical_key=manifest["key"],
            generation=manifest["generation"],
            objects=tuple(
                Dsv41PageObject(
                    pool=pool,
                    key=self.object_key(
                        manifest["key"], namespace, manifest["generation"], pool
                    )
                    + suffix,
                    size=manifest["objects"][pool]["size"],
                    sha256=manifest["objects"][pool]["sha256"],
                )
                for pool in self.names
            ),
        )

    def resolve_ref(self, ref, backend, compatibility, namespace, sizes, *, suffix=""):
        """Validate exact object identities without consulting the latest manifest."""
        if (
            not compatibility
            or ref.backend != backend
            or ref.compatibility != compatibility
            or ref.fingerprint != self.fingerprint
            or ref.namespace != namespace
            or ref.schema != "dsv41-page-bundle-ref-v1"
            or tuple(obj.pool for obj in ref.objects) != self.names
        ):
            return None
        objects = {
            obj.pool: dict(size=obj.size, sha256=obj.sha256) for obj in ref.objects
        }
        manifest = dict(
            schema=self.schema,
            fingerprint=ref.fingerprint,
            key=ref.logical_key,
            generation=ref.generation,
            objects=objects,
        )
        if not self._valid_manifest(manifest, ref.logical_key):
            return None
        try:
            if any(obj.size != sizes[obj.pool] for obj in ref.objects):
                return None
            if (
                self.describe(
                    backend, compatibility, namespace, manifest, suffix=suffix
                )
                != ref
            ):
                return None
        except (ValueError, TypeError, KeyError):
            return None
        return manifest

    def validate_ref_transfers(self, refs, transfers):
        keys = [ref.logical_key for ref in refs]
        if (
            not keys
            or tuple(sorted(str(transfer.name) for transfer in transfers)) != self.names
            or any(
                transfer.keys != keys or transfer.block_pages or transfer.group_pages
                for transfer in transfers
            )
        ):
            raise ValueError(
                "Pinned bundle reads require every pool and the exact page order"
            )

    def encode_manifest(self, logical_key, generation, objects):
        manifest = dict(
            schema=self.schema,
            fingerprint=self.fingerprint,
            key=logical_key,
            generation=generation,
            objects=objects,
        )
        payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        if self.decode_manifest(payload, logical_key) is None:
            raise ValueError("Invalid persistent bundle manifest")
        return payload

    def decode_manifest(self, payload, logical_key):
        try:
            manifest = json.loads(payload)
        except (ValueError, TypeError):
            return None
        return manifest if self._valid_manifest(manifest, logical_key) else None

    def _valid_manifest(self, manifest, logical_key):
        try:
            if (
                set(manifest)
                != {"schema", "fingerprint", "key", "generation", "objects"}
                or manifest["schema"] != self.schema
                or manifest["fingerprint"] != self.fingerprint
                or manifest["key"] != logical_key
                or not re.fullmatch(r"[0-9a-f]{32}", manifest["generation"])
                or set(manifest["objects"]) != set(self.names)
            ):
                return False
            for obj in manifest["objects"].values():
                if (
                    set(obj) != {"size", "sha256"}
                    or type(obj["size"]) is not int
                    or obj["size"] <= 0
                    or not re.fullmatch(r"[0-9a-f]{64}", obj["sha256"])
                ):
                    return False
            return True
        except (ValueError, TypeError, KeyError, AttributeError):
            return False
