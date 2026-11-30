"""Use the scorer owner resolved by the launcher for server-generated IDs."""

from uuid import uuid4

from sglang.srt.runtime_context import get_context, get_serving

_OWNER_TAG = "am1_"
_RESERVED_PREFIXES = (_OWNER_TAG, f"chatcmpl-{_OWNER_TAG}", f"cmpl-{_OWNER_TAG}")


def _score_owner():
    if get_context().is_config_namespace_published("serving"):
        return get_serving().activation_monitor_score_owner
    return None


def new_generation_id():
    nonce = uuid4().hex
    owner = _score_owner()
    if owner:
        return f"{_OWNER_TAG}{owner}_{nonce}"
    return nonce


def reject_reserved_caller_rids(obj):
    """Reject caller rids that would prefix-match or impersonate owner-tagged rids."""
    if not _score_owner():
        return
    for rid in obj.rid if isinstance(obj.rid, list) else [obj.rid]:
        # Aborts match rids by prefix, so a prefix of the tag would abort every
        # generated request on this replica.
        if isinstance(rid, str) and (
            rid.startswith(_RESERVED_PREFIXES) or _OWNER_TAG.startswith(rid)
        ):
            raise ValueError(
                f"rid {rid!r} is reserved for server-generated request IDs"
            )
