"""Unsharded direct PD transfer accounting from registration and native indices.

Only one-to-one, non-staged sends are supported. An item length is bytes per
entry of the corresponding index vector. A request row and the auxiliary
metadata travel once on the final segment, even when no main pages remain.
"""

from typing import Optional

import msgspec


def _sizes(items):
    items = tuple(items)
    if not items or any(type(v) is not int or v <= 0 for v in items):
        raise ValueError("Expected positive per-buffer registration sizes")
    return items


class StateEntry(msgspec.Struct, frozen=True):
    item_bytes: int
    index: Optional[int]


class DirectLayout(msgspec.Struct, frozen=True):
    page_bytes: int
    aux_bytes: int
    entries: tuple[StateEntry, ...]
    native_count: int

    @classmethod
    def from_registration(cls, args, parallel, target):
        if (parallel.pp_size, parallel.attn_cp_size, parallel.attn_tp_size) != (
            1,
            1,
            1,
        ):
            raise ValueError(
                "Direct accounting requires one-to-one PP, CP and attention TP"
            )
        if (
            target.get("one_to_one") is not True
            or target.get("staging_buffer") is not False
        ):
            raise ValueError("Require a verified one-to-one direct sender")
        pages = _sizes(target["kv_item_lens"])
        if pages != tuple(args.kv_item_lens):
            raise ValueError("Target and simulated main KV page layouts differ")
        native = [
            (kind, _sizes(rows))
            for kind, rows in zip(args.state_types, args.state_item_lens, strict=True)
        ]
        # Indices name native collections. A packed sidecar may reuse a
        # coordinate system only with an explicit mapping in the profile.
        bound = set()
        entries = []
        for item in target["states"]:
            kind, widths, index = item["type"], _sizes(item["widths"]), item["index"]
            if kind not in {"swa", "c128_state", "request_row"}:
                raise ValueError(f"Unaudited transfer descriptor {kind}")
            if kind == "request_row":
                if index is not None:
                    raise ValueError("A request row cannot have an index")
            elif type(index) is not int or not 0 <= index < len(native):
                raise ValueError("Missing native state index")
            elif native[index][0] != kind:
                raise ValueError("Native and projected index types differ")
            elif index not in bound:
                if native[index][1] != widths:
                    raise ValueError(
                        "Target state row size differs from native registration"
                    )
                bound.add(index)
            elif not (
                kind == "swa"
                and item.get("same_window") is True
                and len(set(widths + native[index][1])) == 1
            ):
                raise ValueError("Duplicated index source without equivalent SWA rows")
            entries.append(StateEntry(sum(widths), index))
        if bound != set(range(len(native))) or not bound:
            raise ValueError("Missing native states in the target projection")
        return cls(
            sum(pages),
            sum(_sizes(target["aux_item_lens"])),
            tuple(entries),
            len(native),
        )

    def calls(self, page_count, state_indices, *, send_aux=True):
        """Bytes per native call. Never dereference a device tensor."""
        result = [self.page_bytes * page_count] if page_count else []
        if state_indices is None:
            return tuple(result)
        if len(state_indices) != self.native_count:
            raise ValueError("Incomplete last-segment index list")
        for entry in self.entries:
            if entry.index is None:
                count = 1
            else:
                indices = state_indices[entry.index]
                count = 0 if indices is None else len(indices)
            if count:
                result.append(count * entry.item_bytes)
        if send_aux:
            result.append(self.aux_bytes)
        return tuple(result)
