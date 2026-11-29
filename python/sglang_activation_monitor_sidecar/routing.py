"""Resolve generation owners against the deployment's trusted scorer list."""

import asyncio
import logging
import os
import re
from hashlib import blake2s
from ipaddress import ip_address
from pathlib import Path

DEFAULT_REPLICA_FILE = Path("/etc/sglang/monitor-replicas")
_OWNER = re.compile(r"^(?:chatcmpl-|cmpl-)?am1_([0-9a-f]{32})_(?=.)")


def request_owner(rid):
    match = _OWNER.match(rid)
    return match[1] if match is not None else None


def _owner_id(host, port):
    ip = ip_address(host)
    if ip.is_unspecified or not 0 < port <= 65535:
        raise ValueError("Score routing requires a concrete scorer IP and port")
    return blake2s(ip.packed + port.to_bytes(2, "big"), digest_size=16).hexdigest()


def _read_members(lines):
    from sglang.srt.utils.network import NetworkAddress

    members = {}
    for line in lines:
        address = line.strip()
        if address:
            addr = NetworkAddress.parse(address)
            members[_owner_id(addr.host, addr.port)] = addr.to_bind_tuple()
    return members


class ScoreRoute:
    def __init__(self, host, port, replica_file):
        from sglang.srt.utils.network import NetworkAddress

        self.address = NetworkAddress(host, port)
        self.owner = _owner_id(host, port)
        self.wildcard_host = "0.0.0.0" if ip_address(host).version == 4 else "::"
        self.replica_file = replica_file
        self._snapshot = (None, {})

    def _lookup(self, owner):
        with self.replica_file.open() as source:
            # An atomic replacement can happen during a read. Version the open file.
            stat = os.fstat(source.fileno())
            revision = (stat.st_dev, stat.st_ino, stat.st_ctime_ns, stat.st_size)
            previous, members = self._snapshot
            if revision != previous:
                members = _read_members(source)
                self._snapshot = (revision, members)
            return members.get(owner)

    def check_local_membership(self):
        logger = logging.getLogger(__name__)
        try:
            listed = self._lookup(self.owner)
        except (OSError, ValueError) as error:
            logger.warning(
                "Cannot read scorer membership %s: %s", self.replica_file, error
            )
            return
        if listed is None:
            logger.warning(
                "Advertised scorer %s is missing from %s; other replicas cannot route score reads here",
                self.address,
                self.replica_file,
            )

    async def remote_address(self, rid):
        owner = request_owner(rid)
        if owner is None or owner == self.owner:
            return None
        return await asyncio.to_thread(self._lookup, owner)

    @classmethod
    def from_listener(cls, host, port, replica_file, advertise_address=None):
        if replica_file is None:
            if not DEFAULT_REPLICA_FILE.is_file():
                return None
            replica_file = DEFAULT_REPLICA_FILE
        if advertise_address is not None:
            from sglang.srt.utils.network import NetworkAddress

            addr = NetworkAddress.parse(advertise_address)
            return cls(addr.host, addr.port, replica_file)
        if host in (None, "0.0.0.0", "::"):
            from sglang.srt.utils.network import get_local_ip_auto

            host = get_local_ip_auto()
        return cls(host, port, replica_file)
