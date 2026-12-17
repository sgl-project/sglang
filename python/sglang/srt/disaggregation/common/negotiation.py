"""PD control-plane version negotiation on the bootstrap ``/route``.

Each prefill rank advertises on ``PUT /route`` its transfer backend and, as two
parallel lists, the header layout versions (``Header Ver``) it speaks and
the inclusive ``[min, max]`` transport payload versions (``Transport Ver``) it
speaks under each. Decode reads them from ``GET /route`` and picks the highest
common ``Header Ver`` whose transport ranges overlap, then the highest common
``Transport Ver`` within it, before sending any ZMQ message. ``Header Ver`` 0 is each
backend's legacy headerless frame format, and only ``Transport Ver`` 0 goes with it.
"""

from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Tuple


class WireVersion(NamedTuple):
    """A (Header Ver, Transport Ver) pair; (0, 0) is a backend's legacy format."""

    header_ver: int
    transport_ver: int


LEGACY_WIRE = WireVersion(header_ver=0, transport_ver=0)

VersionRange = Tuple[int, int]
# Header Ver -> inclusive (min, max) Transport Ver spoken under it.
SupportedVersions = Dict[int, VersionRange]

# Also what a prefill that predates negotiation speaks.
LEGACY_VERSIONS: SupportedVersions = {0: (0, 0)}


def encode_route_versions(
    versions: SupportedVersions,
) -> Tuple[List[int], List[List[int]]]:
    """The ``(header_vers, transport_vers)`` lists sent on ``/route``."""
    header_vers = sorted(versions)
    return header_vers, [list(versions[header_ver]) for header_ver in header_vers]


def decode_route_versions(
    *, header_vers: Optional[List[int]], transport_vers: Optional[List[List[int]]]
) -> Optional[SupportedVersions]:
    """None when the prefill predates negotiation and sent neither list."""
    if header_vers is None:
        return None
    return {
        int(header_ver): (int(lowest), int(highest))
        for header_ver, (lowest, highest) in zip(
            header_vers, transport_vers, strict=True
        )
    }


def negotiate_versions(
    *, local: SupportedVersions, remote: Optional[SupportedVersions]
) -> Optional[WireVersion]:
    """The ``(Header Ver, Transport Ver)`` pair to speak with the remote, or
    None when the two sides share none."""
    if remote is None:
        remote = LEGACY_VERSIONS
    for header_ver in sorted(local.keys() & remote.keys(), reverse=True):
        lowest = max(local[header_ver][0], remote[header_ver][0])
        highest = min(local[header_ver][1], remote[header_ver][1])
        if lowest <= highest:
            return WireVersion(header_ver=header_ver, transport_ver=highest)
    return None


def cap_versions(
    versions: SupportedVersions, max_header_ver: Optional[int]
) -> SupportedVersions:
    """Drop the Header Vers above ``max_header_ver`` (None keeps them all)."""
    if max_header_ver is None:
        return versions
    capped = {
        header_ver: span
        for header_ver, span in versions.items()
        if header_ver <= max_header_ver
    }
    if not capped:
        raise ValueError(
            f"SGLANG_DISAGGREGATION_MAX_HEADER_VER={max_header_ver} leaves "
            f"no PD wire version of {versions}"
        )
    return capped
