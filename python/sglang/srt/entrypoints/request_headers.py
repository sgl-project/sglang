"""Override object fields based on _HEADER_OVERRIDES from header values.

This mechanism allows upstream callers to leave the body opaque
(no parse/merge/re-serialize).
"""

import math
from typing import Optional

from fastapi import HTTPException

# request header -> (target attribute, value type)
_HEADER_OVERRIDES = {
    "x-override-rid": ("rid", str),
    "x-override-bootstrap-host": ("bootstrap_host", str),
    "x-override-bootstrap-port": ("bootstrap_port", int),
    "x-override-bootstrap-room": ("bootstrap_room", int),
    "x-override-conversation-id": ("conversation_id", str),
    "x-override-routed-dp-rank": ("routed_dp_rank", int),
    "x-override-disagg-prefill-dp-rank": ("disagg_prefill_dp_rank", int),
    "x-override-priority": ("priority", int),
}


# Same header the vLLM OpenAI server accepts, and the one sgl-router already
# uses for sticky session routing.
SESSION_ID_HEADER = "x-session-id"


def apply_session_id_header(obj, headers) -> None:
    """Fall back to ``X-Session-ID`` when the body carries no session identity.

    The body always wins: this only fills a missing ``session_id``, so a caller
    that sets the field explicitly is unaffected. ``session_params`` describes a
    scheduler-managed session and is mutually exclusive with ``session_id``, so
    the header is ignored when ``session_params`` is present.

    Callers apply this to the request object before dispatch, not to the
    ``GenerateReqInput`` built from it, so the identity is visible to anything
    that inspects the request early: ``GenerateReqInput`` validation rejects
    ``session_id`` together with ``session_params``, and the Unlimited-OCR v2
    document splitter refuses to split a request that carries a session.
    """
    if not hasattr(obj, "session_id"):
        return
    if getattr(obj, "session_id", None) is not None:
        return
    if getattr(obj, "session_params", None) is not None:
        return
    value = headers.get(SESSION_ID_HEADER)
    # Only a real string fills the field: a test double standing in for the request
    # must not turn this into a Mock assignment.
    if isinstance(value, str) and value:
        obj.session_id = value


def apply_header_overrides(obj, headers) -> None:
    """Override request based on header values. Fail the request when any override has issues."""
    for header, (attr, cast) in _HEADER_OVERRIDES.items():
        value = headers.get(header)
        if value is None:
            continue
        try:
            setattr(obj, attr, cast(value))
        except ValueError as e:
            raise HTTPException(
                status_code=400, detail=f"invalid {header} header {value!r}: {e}"
            ) from e
    try:
        prefill_received_ts(headers)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


def prefill_received_ts(headers) -> Optional[float]:
    """`x-override-pd-prefill-received-ts`: when a P/D decode's prefill received
    the request, in epoch seconds (the prefill's `request_received_ts`). A router
    that sends the decode only after its prefill sends it, so the decode's time to
    first token covers the prefill. It sets no request field: the tokenizer
    manager reads it; apply_header_overrides refuses an unparsable or non-finite
    value with a 400 before the response starts."""
    header = "x-override-pd-prefill-received-ts"
    value = headers.get(header)
    if value is None:
        return None
    try:
        ts = float(value)
        if not math.isfinite(ts):
            raise ValueError("not finite")
    except ValueError as e:
        raise ValueError(f"invalid {header} header {value!r}: {e}") from e
    return ts
