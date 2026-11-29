"""PD control-plane version negotiation.

Each prefill rank advertises on ``PUT /route`` its transfer backend and, as two
parallel lists, the header layout versions (``Header Ver``) it speaks and
the inclusive ``[min, max]`` transport payload versions (``Transport Ver``) it
speaks under each. Decode reads them from ``GET /route`` and picks the highest
common ``Header Ver`` whose transport ranges overlap, then the highest common
``Transport Ver`` within it, before sending any ZMQ message. ``Header Ver`` 0 is each
backend's legacy headerless frame format, and only ``Transport Ver`` 0 goes with it.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

VersionRange = Tuple[int, int]
# Header Ver -> inclusive (min, max) Transport Ver spoken under it.
SupportedVersions = Dict[int, VersionRange]

# Also what a prefill that predates negotiation speaks.
LEGACY_VERSIONS: SupportedVersions = {0: (0, 0)}


def encode_route_versions(
    versions: SupportedVersions,
) -> Tuple[List[int], List[List[int]]]:
    """The ``(wire_versions, transport_versions)`` lists sent on ``/route``."""
    wire_versions = sorted(versions)
    return wire_versions, [list(versions[header_ver]) for header_ver in wire_versions]


def decode_route_versions(
    wire_versions: Optional[List[int]], transport_versions: Optional[List[List[int]]]
) -> Optional[SupportedVersions]:
    """None when the prefill predates negotiation and sent neither list."""
    if wire_versions is None:
        return None
    return {
        int(header_ver): (int(lowest), int(highest))
        for header_ver, (lowest, highest) in zip(
            wire_versions, transport_versions, strict=True
        )
    }


def negotiate_versions(
    *, local: SupportedVersions, remote: Optional[SupportedVersions]
) -> Tuple[int, int]:
    """The ``(Header Ver, Transport Ver)`` pair to speak with the remote."""
    if remote is None:
        remote = LEGACY_VERSIONS
    for header_ver in sorted(local.keys() & remote.keys(), reverse=True):
        lowest = max(local[header_ver][0], remote[header_ver][0])
        highest = min(local[header_ver][1], remote[header_ver][1])
        if lowest <= highest:
            return header_ver, highest
    raise RuntimeError(
        f"No common PD wire version: prefill speaks {remote}, decode speaks "
        f"{local} (Header Ver -> Transport Ver range). Upgrade the older server."
    )
