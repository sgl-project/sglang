from sglang.srt.runtime_context import get_context, get_serving

_OWNER_TAG = "am1_"
_RESERVED_PREFIXES = (_OWNER_TAG, f"chatcmpl-{_OWNER_TAG}", f"cmpl-{_OWNER_TAG}")
_UNSET = object()


def _score_owner():
    if get_context().is_config_namespace_published("serving"):
        return get_serving().activation_monitor_score_owner
    return None


def _resolve_owner(owner):
    return _score_owner() if owner is _UNSET else owner


def tag_generated_rid(rid: str, owner: str | None) -> str:
    if owner:
        return f"{_OWNER_TAG}{owner}_{rid}"
    return rid


def tag_generated_rids(obj, owner=_UNSET):
    owner = _resolve_owner(owner)
    if not owner:
        return obj.rid
    if isinstance(obj.rid, list):
        obj.rid = [tag_generated_rid(r, owner) for r in obj.rid]
    elif isinstance(obj.rid, str):
        obj.rid = tag_generated_rid(obj.rid, owner)
    return obj.rid


def is_reserved_rid(rid: str | None) -> bool:
    return isinstance(rid, str) and any(
        rid.startswith(prefix) or prefix.startswith(rid)
        for prefix in _RESERVED_PREFIXES
    )


def reject_reserved_caller_rids(obj, owner=_UNSET):
    if not _resolve_owner(owner):
        return
    for rid in obj.rid if isinstance(obj.rid, list) else [obj.rid]:
        # Aborts match rids by prefix, so a prefix of any reserved tag would
        # abort server-generated requests on this replica.
        if is_reserved_rid(rid):
            raise ValueError(
                f"rid {rid!r} is reserved for server-generated request IDs"
            )
