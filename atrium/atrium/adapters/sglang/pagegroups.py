# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Request pages in the engine's physical sub-pool spaces, read on the scheduler's safe stream.

These descriptions borrow the engine's units; they neither pin nor release them. A snapshot must protect or copy
its pages before the scheduler can retire them, and order the copy against the engine's page moves.
"""
import dataclasses

__all__ = ["GroupBinding", "RequestPages", "bind_groups", "request_pages"]


@dataclasses.dataclass(frozen=True)
class GroupBinding:
    lg: int
    sub_pool: str
    layers: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class RequestPages:
    group: GroupBinding
    unit_ids: object
    token_start: int
    token_boundary: int


def bind_groups(layout, storage) -> tuple[GroupBinding, ...]:
    """Bind physical layout groups to the engine's named tree sub-pools once at startup.

    One full-attention group and at most one window group are supported. Pool lengths, names and page IDs do not
    decide which is which; the layout and the engine's tree families do.
    """
    families = {}
    for slot in storage.tree_slots():
        families.setdefault(slot.family, []).append(slot)
    out = []
    for group in layout.groups:
        family = {"kv": "token", "swa": "window"}[group.kind]
        slots = families.get(family, ())
        if len(slots) != 1:
            raise ValueError(f"layer group {group.lg}: expected one {family} tree sub-pool, got {len(slots)}")
        slot = slots[0]
        name = storage.tree_sub_pool(slot.component, family=slot.family)
        out.append(GroupBinding(group.lg, name, tuple(group.geometry["layers"])))
    return tuple(out)


def request_pages(storage, req, bindings, *, token_start: int, token_boundary: int) -> tuple[RequestPages, ...]:
    """Physical units and exact coverage returned by the engine, separately for every bound group.

    The engine chooses a window's retained, page-aligned start and translates virtual IDs; a full-attention page
    number must never be reused as a window page number. No device-to-host copy or ownership change occurs here.
    """
    out = []
    for group in bindings:
        units = storage.resume_units(group.sub_pool, req, token_start=token_start, token_boundary=token_boundary)
        out.append(RequestPages(group, units.unit_ids, units.token_start, units.token_boundary))
    return tuple(out)
