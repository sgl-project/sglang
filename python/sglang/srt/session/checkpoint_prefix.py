"""Persistent, content-addressed page chains for boundary checkpoints."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from sqlite3 import Connection

from sglang.srt.mem_cache.persistent_artifact import Dsv41PageBundleRef
from sglang.srt.session.durable_types import canonical_json
from sglang.srt.session.retention_gc import prefix_page_objects


def create_schema(conn: Connection) -> None:
    conn.execute(
        """CREATE TABLE checkpoint_page_bundles (
               bundle_ref BLOB PRIMARY KEY, descriptor_json TEXT NOT NULL
           ) WITHOUT ROWID"""
    )
    conn.execute(
        """CREATE TABLE checkpoint_prefix_nodes (
               node_ref BLOB PRIMARY KEY,
               parent_ref BLOB REFERENCES checkpoint_prefix_nodes(node_ref),
               bundle_ref BLOB NOT NULL REFERENCES checkpoint_page_bundles(bundle_ref)
           ) WITHOUT ROWID"""
    )
    conn.execute(
        "CREATE INDEX checkpoint_nodes_by_bundle ON checkpoint_prefix_nodes(bundle_ref)"
    )
    conn.execute(
        "CREATE INDEX checkpoint_nodes_by_parent ON checkpoint_prefix_nodes(parent_ref)"
    )
    conn.execute(
        """ALTER TABLE boundary_checkpoints ADD COLUMN prefix_ref BLOB
           REFERENCES checkpoint_prefix_nodes(node_ref)"""
    )
    conn.execute(
        "CREATE INDEX checkpoint_prefix_roots ON boundary_checkpoints(prefix_ref)"
    )
    conn.execute(
        """CREATE TABLE checkpoint_bundle_objects (
               bundle_ref BLOB NOT NULL
                   REFERENCES checkpoint_page_bundles(bundle_ref) ON DELETE CASCADE,
               kind TEXT NOT NULL CHECK (kind='prefix'), object_key TEXT NOT NULL,
               PRIMARY KEY(bundle_ref, object_key),
               FOREIGN KEY(kind, object_key) REFERENCES checkpoint_objects(kind, object_key)
           ) WITHOUT ROWID"""
    )
    conn.execute(
        "CREATE INDEX bundle_objects_by_object ON checkpoint_bundle_objects(kind, object_key)"
    )
    conn.execute(
        """CREATE TRIGGER release_checkpoint_bundle_object AFTER DELETE ON checkpoint_bundle_objects
           WHEN NOT EXISTS (
               SELECT 1 FROM checkpoint_bundle_objects
               WHERE kind=old.kind AND object_key=old.object_key
           ) BEGIN
               DELETE FROM checkpoint_objects WHERE kind=old.kind AND object_key=old.object_key;
           END"""
    )


def _bundle_ref(tenant_id: str, payload: str) -> bytes:
    return hashlib.sha256(canonical_json([tenant_id, payload]).encode()).digest()


def _node_ref(parent: bytes | None, bundle: bytes) -> bytes:
    return hashlib.sha256(b"checkpoint-prefix-v1\0" + (parent or b"") + bundle).digest()


def _matches_node(tenant_id, ref, parent, bundle, payload) -> bool:
    return bundle == _bundle_ref(tenant_id, payload) and ref == _node_ref(
        parent, bundle
    )


@dataclass(frozen=True)
class _PageNode:
    ref: bytes
    parent: bytes | None
    bundle: bytes
    payload: str
    page: Dsv41PageBundleRef


def plan_prefix(
    conn: Connection, tenant_id: str, pages: tuple[Dsv41PageBundleRef, ...]
) -> tuple[bytes, list[_PageNode]]:
    """Find the suffix whose exact ordered references still need to be stored."""
    nodes = []
    parent = None
    for page in pages:
        payload = canonical_json(asdict(page))
        bundle = _bundle_ref(tenant_id, payload)
        ref = _node_ref(parent, bundle)
        nodes.append(_PageNode(ref, parent, bundle, payload, page))
        parent = ref

    root = nodes[-1].ref
    # If a node exists, foreign keys guarantee that its ancestry is present.
    # Ordinary appends check only the newly introduced suffix plus one node.
    for index in range(len(nodes) - 1, -1, -1):
        if conn.execute(
            "SELECT 1 FROM checkpoint_prefix_nodes WHERE node_ref=?",
            (nodes[index].ref,),
        ).fetchone():
            return root, nodes[index + 1 :]
    return root, nodes


def store_suffix(conn: Connection, nodes: list[_PageNode]) -> None:
    for node in nodes:
        inserted = conn.execute(
            "INSERT OR IGNORE INTO checkpoint_page_bundles VALUES (?, ?)",
            (node.bundle, node.payload),
        )
        if inserted.rowcount:
            for (kind, key), size in prefix_page_objects(node.page).items():
                conn.execute(
                    "INSERT OR IGNORE INTO checkpoint_objects VALUES (?, ?, ?)",
                    (kind, key, size),
                )
                conn.execute(
                    "INSERT INTO checkpoint_bundle_objects VALUES (?, ?, ?)",
                    (node.bundle, kind, key),
                )
        conn.execute(
            "INSERT INTO checkpoint_prefix_nodes VALUES (?, ?, ?)",
            (node.ref, node.parent, node.bundle),
        )


def load_prefix(
    conn: Connection, tenant_id: str, root: bytes, expected_pages: int
) -> tuple[Dsv41PageBundleRef, ...] | None:
    """Verify an entire prefix's order and hash chain before exposing any page."""
    pages = []
    end = root
    for ref, parent, bundle, payload in conn.execute(
        """WITH RECURSIVE chain(node_ref, parent_ref, bundle_ref, depth) AS (
               SELECT node_ref, parent_ref, bundle_ref, 1 FROM checkpoint_prefix_nodes
               WHERE node_ref=?
               UNION ALL
               SELECT n.node_ref, n.parent_ref, n.bundle_ref, c.depth+1
               FROM chain c JOIN checkpoint_prefix_nodes n ON n.node_ref=c.parent_ref
               WHERE c.depth<?
           )
           SELECT c.node_ref, c.parent_ref, c.bundle_ref, b.descriptor_json
           FROM chain c JOIN checkpoint_page_bundles b USING(bundle_ref)
           ORDER BY c.depth""",
        (root, expected_pages),
    ):
        if ref != end or not _matches_node(tenant_id, ref, parent, bundle, payload):
            return None
        pages.append(Dsv41PageBundleRef.from_dict(json.loads(payload)))
        end = parent
    if end is not None or len(pages) != expected_pages:
        return None
    return tuple(reversed(pages))


def verify_prefix_depth(
    conn: Connection,
    tenant_id: str,
    root: bytes,
    expected_pages: int,
    depth_cache: dict[tuple[str, bytes], int],
) -> bool:
    """Check each shared link once per retention pass."""
    suffix = []
    depth = 0
    node = root
    while node is not None:
        known_depth = depth_cache.get((tenant_id, node))
        if known_depth is not None:
            depth = known_depth
            break
        if len(suffix) == expected_pages:
            return False
        row = conn.execute(
            """SELECT n.parent_ref, n.bundle_ref, b.descriptor_json
               FROM checkpoint_prefix_nodes n JOIN checkpoint_page_bundles b USING(bundle_ref)
               WHERE n.node_ref=?""",
            (node,),
        ).fetchone()
        if row is None or not _matches_node(tenant_id, node, *row):
            return False
        suffix.append(node)
        node = row[0]
    if depth + len(suffix) != expected_pages:
        return False
    for node in reversed(suffix):
        depth += 1
        depth_cache[tenant_id, node] = depth
    return True


def collect_prefix_pages(conn: Connection) -> None:
    conn.execute(
        """WITH RECURSIVE reachable(node_ref) AS (
               SELECT DISTINCT prefix_ref FROM boundary_checkpoints WHERE prefix_ref IS NOT NULL
               UNION
               SELECT n.parent_ref FROM checkpoint_prefix_nodes n JOIN reachable r USING(node_ref)
               WHERE n.parent_ref IS NOT NULL
           )
           DELETE FROM checkpoint_prefix_nodes
           WHERE node_ref NOT IN (SELECT node_ref FROM reachable)"""
    )
    conn.execute(
        """DELETE FROM checkpoint_page_bundles AS b WHERE NOT EXISTS (
               SELECT 1 FROM checkpoint_prefix_nodes n WHERE n.bundle_ref=b.bundle_ref
           )"""
    )
