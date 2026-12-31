# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Physical MHA block documents, checked against the engine before a rank joins.

Member head intervals are engine facts supplied by the caller, never inferred from a member count. A pool reports
only its local head count today; startup describes whole-head, single-process pools and refuses slices without intervals.
Draft buffers are outside these documents; grouped page ownership remains a separate prerequisite for window pools.
"""
from collections import Counter

from atrium.blocks import LayerKV, Layout, MemberSpec, Pool

__all__ = ["hello_layouts", "mha_layout", "member_layouts_from_facts"]


def member_layouts_from_facts(layouts, partitions, *, kv_logical: dict) -> dict:
    """The startup exchange carries only pool descriptions and immutable loader facts, never model weights."""
    if not layouts or len(layouts) != len(partitions):
        raise ValueError("head-sliced layouts need every member's loader facts")
    first = layouts[0]
    for layout in layouts:
        if layout.nstages != 1 or layout.draft or not layout.groups:
            raise ValueError("head-sliced documents require target MHA groups without pipeline stages or draft KV")
        if (layout.model, layout.tpb, layout.fingerprint()) != (first.model, first.tpb, first.fingerprint()):
            raise ValueError("head-sliced members disagree on their content fingerprint")
        if [g.lg for g in layout.groups] != [g.lg for g in first.groups]:
            raise ValueError("head-sliced members disagree on their layer groups")
    out = {}
    for i, group in enumerate(first.groups):
        groups, facts = [], []
        for member, (layout, local_facts) in enumerate(zip(layouts, partitions)):
            local = layout.groups[i]
            if local.tpb != layout.tpb:
                raise ValueError("a head-sliced pool's page tokens disagree with its layer group")
            part = {layer: local_facts[layer] for layer in local.geometry["layers"]}
            if any(f.rank != member or f.members != len(layouts) for f in part.values()):
                raise ValueError("head-sliced members are not in their KV loader's retained-group order")
            groups.append(local)
            facts.append(part)
        for layer in group.geometry["layers"]:
            counts = Counter(part[layer].interval for part in facts)
            if any(counts[part[layer].interval] != part[layer].replicas for part in facts):
                raise ValueError("head-sliced Layout replicas disagree with the KV loader")
        ranges = [{layer: fact.interval for layer, fact in part.items()} for part in facts]
        out[str(group.lg)] = mha_layout(groups, ranges, kv_logical=kv_logical[group.lg]).to_doc()
    return out


def mha_layout(groups, head_ranges, *, kv_logical: int) -> Layout:
    """One group's document from each member's pool description and explicit per-layer head intervals.

    ``head_ranges[m]`` maps model layer IDs to the half-open interval member ``m`` actually holds. Identical intervals
    describe replicas. Check logical bytes as well as every member's individual registration buffers.
    """
    first = groups[0]
    geometry = first.geometry
    key_bytes, value_bytes = first.row_bytes
    layers = tuple(LayerKV(layer, geometry["heads"], key_bytes,
                           role_bytes=(("V", value_bytes),) if value_bytes != key_bytes else ())
                   for layer in geometry["layers"])
    if len(groups) != len(head_ranges):
        raise ValueError("MHA members and head intervals disagree")
    members = []
    for group, ranges in zip(groups, head_ranges):
        if (group.lg != first.lg or group.kind != first.kind or group.geometry != geometry
                or group.tpb != first.tpb or group.row_bytes != first.row_bytes):
            raise ValueError("MHA members disagree on their logical block")
        heads = tuple((layer, *interval) for layer, interval in sorted(ranges.items()))
        pools = tuple(Pool((span.layer,), "LRTH", (span.role,), span.key) for span in group.spans)
        members.append(MemberSpec(heads, pools))
    result = Layout(first.tpb, layers, tuple(members)).validate(kv_logical=kv_logical)
    for member, group in enumerate(groups):
        for pool, span in enumerate(group.spans):
            if result.pool_bytes(member, pool) != span.slot_bytes:
                raise ValueError(f"MHA member {member} buffer {span.key}: layout bytes "
                                 f"{result.pool_bytes(member, pool)} != engine page bytes {span.slot_bytes}")
        if (result.member_bytes(member) != group.page_bytes
                or any(hi - lo != group.head_num for lo, hi in head_ranges[member].values())):
            raise ValueError(f"MHA member {member}: layout and engine head geometry disagree")
    return result


def hello_layouts(layout, kv_logical: dict) -> dict:
    """Documents for supported startup pools; an exception is logged by connector.rank_for before opening a mover.

    Sliced pools need the engine's actual head intervals and instance membership before they may join. Describing
    their slices with a guessed interval could pass a byte-count check while naming the wrong contents.
    """
    if not layout.groups:
        return {}
    if layout.nstages > 1:
        raise ValueError("MHA pipeline stages require a layout document for the whole server")
    if layout.draft:
        raise ValueError("MHA draft buffers need a separate lifecycle before joining the service")
    out = {}
    for group in layout.groups:
        if group.tpb != layout.tpb:
            raise ValueError(f"MHA group {group.lg}: pool page tokens {group.tpb} != group tpb {layout.tpb}")
        if group.head_num != group.geometry["heads"]:
            raise ValueError(f"MHA group {group.lg}: the engine pool does not report its global head interval")
        ranges = {layer: (0, group.geometry["heads"]) for layer in group.geometry["layers"]}
        document = mha_layout((group,), (ranges,), kv_logical=kv_logical[group.lg])
        out[str(group.lg)] = document.to_doc()
    return out
