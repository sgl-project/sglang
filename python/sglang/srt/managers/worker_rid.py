"""Per-tokenizer-worker rid namespacing.

Each tokenizer worker rejects a duplicate rid only among its own requests, so with
several workers one client rid can be in flight on two of them at once. The scheduler
and the detokenizer key per-request state by rid, so two such requests would share it
and one could receive the other's output. A worker therefore appends its own suffix to
every rid it sends on, and strips it from every rid it returns to a client.

With a single worker the suffix is empty and rids pass through unchanged. A session
turn also keeps the client's rid, as on the Rust server: the scheduler keys a session's
turns by rid and a later turn names one through session_params["rid"], which may reach
another worker. A rid this server minted itself is already unique and keeps its form,
because the code that minted it goes on to look the request up by it.
"""

import re
import uuid
from typing import Any, Dict, List, Optional, Union

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX

# Same separator as the Rust server's uniquified rids (rust/sglang-server/src/message/ids.rs).
WORKER_RID_SEP = "#"

_WORKER_RID_SUFFIX = re.compile(re.escape(WORKER_RID_SEP) + r"[0-9a-f]{8}\Z")

# Health probes, and the windows a split Unlimited-OCR document is served as.
_SERVER_MINTED_RID = re.compile(
    re.escape(HEALTH_CHECK_RID_PREFIX)
    + r"_[0-9a-f]{32}|uocr-doc-(?:[0-9a-f]{32}-)?w\d+-[0-9a-f]{8}"
)


def make_worker_rid_suffix(*, multi_worker: bool) -> str:
    return f"{WORKER_RID_SEP}{uuid.uuid4().hex[:8]}" if multi_worker else ""


def add_worker_rid_suffix(
    rid: Union[str, List[str]], suffix: str
) -> Union[str, List[str]]:
    if isinstance(rid, list):
        return [add_worker_rid_suffix(r, suffix) for r in rid]
    if _SERVER_MINTED_RID.fullmatch(rid):
        return rid
    return rid + suffix


def strip_worker_rid_suffix(rid: str, suffix: str) -> str:
    return rid.removesuffix(suffix)


def strip_any_worker_rid_suffix(rid: str) -> str:
    """The rid the client sent, for the router, which serves every worker."""
    return _WORKER_RID_SUFFIX.sub("", rid)


def is_session_turn(session_params: Optional[Dict[str, Any]]) -> bool:
    return bool(session_params) and session_params.get("id") is not None
