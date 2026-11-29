"""Use the scorer owner resolved by the launcher for server-generated IDs."""

from uuid import uuid4

from sglang.srt.runtime_context import get_context, get_serving


def new_generation_id():
    nonce = uuid4().hex
    if get_context().is_config_namespace_published("serving"):
        owner = get_serving().activation_monitor_score_owner
        if owner:
            return f"am1_{owner}_{nonce}"
    return nonce
