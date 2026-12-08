# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Loading, decoding, and encoding image, video, and audio inputs."""

from __future__ import annotations

import errno
import ipaddress
import json
import logging
import math
import os
import socket
import stat
import struct
import threading
import time
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Dict, Optional, Sequence, Union
from urllib.parse import unquote, urljoin, urlparse

import numpy as np
import pybase64
import requests
import torch
import urllib3
from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError
from typing_extensions import Literal
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import ConnectTimeoutError, NewConnectionError

from sglang.srt.multimodal.media_budget import (
    MAX_DECODED_BYTES,
    MediaBudgetExceeded,
    charge_base64,
    charge_media_buffer,
    charge_media_bytes,
    check_decoded_bytes,
)
from sglang.srt.utils.device import is_cuda, is_npu
from sglang.srt.utils.video_decoder import _BACKEND, VideoDecoderWrapper

logger = logging.getLogger(__name__)

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass


_mm_http_session = threading.local()


_DEFAULT_MEDIA_URL_MAX_FILE_SIZE_MB = 64


_MAX_MEDIA_URL_REDIRECTS = 5


_MEDIA_URL_REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}


_allowed_media_domains: frozenset[str] = frozenset()


_media_url_max_file_size_bytes = _DEFAULT_MEDIA_URL_MAX_FILE_SIZE_MB * 1024 * 1024


_media_url_timeout: Optional[float] = None


_allow_local_media_files = True
_allowed_local_media_paths: Optional[frozenset[str]] = None


# Client-supplied media URLs that resolve to private, loopback, link-local,
# or otherwise non-public addresses are rejected by default: an unauthenticated
# client must not be able to make the server fetch internal services or cloud
# metadata endpoints (SSRF). Operators whose servers intentionally fetch media
# from a private network can opt back in with
# ``configure_media_url_security(allow_private_media_hosts=True)`` or
# ``--allow-private-media-hosts``.
_allow_private_media_hosts = False


def _normalize_media_domain(domain: str) -> str:
    if not isinstance(domain, str):
        raise ValueError("allowed media domains must be strings")

    domain = domain.strip().rstrip(".")
    if not domain:
        raise ValueError("allowed media domains cannot be empty")
    if "://" in domain or any(char in domain for char in "/?#@"):
        raise ValueError(
            f"Invalid allowed media domain {domain!r}: provide a hostname only"
        )

    # Brackets are URL syntax, not part of an IPv6 hostname.
    if domain.startswith("[") and domain.endswith("]"):
        domain = domain[1:-1]
    try:
        return str(ipaddress.ip_address(domain))
    except ValueError:
        if ":" in domain:
            raise ValueError(
                f"Invalid allowed media domain {domain!r}: ports are not supported"
            )

    try:
        normalized = domain.encode("idna").decode("ascii").lower()
    except UnicodeError as e:
        raise ValueError(f"Invalid allowed media domain {domain!r}") from e
    if not normalized:
        raise ValueError("allowed media domains cannot be empty")
    return normalized


def configure_media_url_security(
    allowed_media_domains: Optional[Sequence[str]] = None,
    max_file_size_mb: int = _DEFAULT_MEDIA_URL_MAX_FILE_SIZE_MB,
    timeout: Optional[float] = None,
    allow_local_files: bool = True,
    allow_private_media_hosts: bool = False,
    allowed_local_media_paths: Optional[Sequence[str]] = None,
) -> list[str]:
    """Configure process-wide safeguards for client-supplied media URLs.

    A serving worker hosts one engine configuration, while media loading fans
    out to worker threads. Keeping the immutable policy here makes the same
    checks apply to image, video, audio, cache, and model-specific loaders.

    ``allow_private_media_hosts`` opts back in to fetching media URLs that
    resolve to private, loopback, link-local, or reserved addresses. It is
    off by default; an explicitly allowlisted domain is also exempt, since
    allowlisting a host is an operator opt-in to fetch from that host.
    """

    if max_file_size_mb < 0:
        raise ValueError("media_url_max_file_size_mb must be non-negative")
    if timeout is not None and timeout <= 0:
        raise ValueError("media_url_timeout must be positive")

    if allowed_local_media_paths is not None and any(
        not isinstance(path, str) or not path.strip()
        for path in allowed_local_media_paths
    ):
        raise ValueError("allowed_local_media_paths entries must be non-empty paths")

    normalized_domains = sorted(
        {_normalize_media_domain(domain) for domain in allowed_media_domains or []}
    )
    global _allowed_media_domains, _media_url_max_file_size_bytes
    global _media_url_timeout, _allow_local_media_files
    global _allow_private_media_hosts, _allowed_local_media_paths
    _allowed_media_domains = frozenset(normalized_domains)
    _media_url_max_file_size_bytes = max_file_size_mb * 1024 * 1024
    _media_url_timeout = timeout
    _allow_local_media_files = allow_local_files
    _allow_private_media_hosts = allow_private_media_hosts
    _allowed_local_media_paths = (
        None
        if allowed_local_media_paths is None
        else frozenset(
            os.path.realpath(os.path.expanduser(path))
            for path in allowed_local_media_paths
        )
    )
    return normalized_domains


def configure_worker_media_policy(config):
    return configure_media_url_security(
        config.allowed_media_domains,
        config.media_url_max_file_size_mb,
        config.media_url_timeout,
        config.allow_local_media_files,
        config.allow_private_media_hosts,
        allowed_local_media_paths=config.allowed_local_media_paths,
    )


def media_url_security_config() -> tuple:
    """The configured policy, as ``configure_media_url_security`` arguments."""
    config = (
        sorted(_allowed_media_domains),
        _media_url_max_file_size_bytes // (1024 * 1024),
        _media_url_timeout,
        _allow_local_media_files,
        _allow_private_media_hosts,
    )
    if _allowed_local_media_paths is None:
        return config
    return (*config, sorted(_allowed_local_media_paths))


def _resolve_host_ips(
    hostname: str,
) -> list[Union[ipaddress.IPv4Address, ipaddress.IPv6Address]]:
    """Resolve ``hostname`` to the IP addresses a fetch would connect to.

    Resolution (rather than a literal-IP check) also covers hostnames that
    resolve to private addresses (DNS rebinding) and non-canonical IP
    spellings the system resolver accepts, such as ``0x7f.0.0.1`` or
    ``2130706433``. An unresolvable host fails closed: the fetch could not
    succeed anyway.
    """
    if "%" in hostname:
        # A zone id only makes sense for link-local addresses.
        raise ValueError(f"Invalid media URL host: {hostname!r}")
    try:
        infos = socket.getaddrinfo(hostname, None, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError) as e:
        raise ValueError(f"Could not resolve media URL host {hostname!r}") from e
    ips: list[Union[ipaddress.IPv4Address, ipaddress.IPv6Address]] = []
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        try:
            ips.append(ipaddress.ip_address(sockaddr[0]))
        except ValueError:
            continue
    if not ips:
        raise ValueError(f"Could not resolve media URL host {hostname!r}")
    return ips


# One versioned address policy for native and Python loaders on every Python version.
# IPv4-mapped IPv6 uses the IPv4 rules. Named origins may be explicitly trusted.
with Path(__file__).with_name("media_networks.json").open() as _policy_file:
    _MEDIA_NETWORKS = {
        name: tuple(map(ipaddress.ip_network, ranges))
        for name, ranges in json.load(_policy_file).items()
    }


def _ip_is_public(ip):
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if any(ip in net for net in _MEDIA_NETWORKS["exceptions"]):
        return True
    return any(ip in net for net in _MEDIA_NETWORKS["unicast"]) and not any(
        ip in net for net in _MEDIA_NETWORKS["excluded"]
    )


def approved_media_addresses(hostname: str):
    hostname = _normalize_media_domain(hostname)
    if _allowed_media_domains and hostname not in _allowed_media_domains:
        raise ValueError(f"Media URL domain is not allowed: {hostname}")
    addresses = _resolve_host_ips(hostname)
    if not (_allow_private_media_hosts or hostname in _allowed_media_domains):
        if any(not _ip_is_public(address) for address in addresses):
            raise ValueError("Media URL host resolves to a non-public IP address")
    return addresses


class _MediaConnection:
    def _new_conn(self):
        # only the socket dial uses a numeric address; TLS and Host retain the origin
        origin = self.host
        addresses = approved_media_addresses(origin)
        try:
            for index, address in enumerate(addresses):
                self.host = str(address)
                try:
                    return super()._new_conn()
                except (ConnectTimeoutError, NewConnectionError):
                    if index + 1 == len(addresses):
                        raise
        finally:
            self.host = origin

    def getresponse(self, *args, **kwargs):
        # http.client drops self.sock once the response owns the socket; keep it
        # so the body read can bound each socket read by the download deadline.
        sock = self.sock
        response = super().getresponse(*args, **kwargs)
        response.media_sock = sock
        return response


class _MediaHTTPConnection(_MediaConnection, HTTPConnection):
    pass


class _MediaHTTPSConnection(_MediaConnection, HTTPSConnection):
    pass


class _MediaPool:
    def _get_conn(self, timeout=None):
        connection = super()._get_conn(timeout)
        if connection.sock is not None:
            # Reuse only while this peer is still an approved address for this origin.
            try:
                peer = ipaddress.ip_address(connection.sock.getpeername()[0])
                if peer not in approved_media_addresses(self.host):
                    connection.close()
            except OSError:
                connection.close()
            except BaseException:
                # urlopen returns the pool slot when _get_conn raises.
                connection.close()
                raise
        return connection


class _MediaHTTPPool(_MediaPool, HTTPConnectionPool):
    ConnectionCls = _MediaHTTPConnection


class _MediaHTTPSPool(_MediaPool, HTTPSConnectionPool):
    ConnectionCls = _MediaHTTPSConnection


class _MediaAdapter(requests.adapters.HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {
            "http": _MediaHTTPPool,
            "https": _MediaHTTPSPool,
        }

    def proxy_manager_for(self, proxy, **kwargs):
        raise ValueError(
            "Pinned media connections require a direct route; configure NO_PROXY for the media origin"
        )


def check_remote_media_url(url: str) -> str:
    """Check a client-supplied media URL without DNS; return its normalized form.

    Raises ValueError when the URL is not an http(s) URL, its host is not in
    the configured domain allowlist, or it is a non-public IP literal (unless
    private hosts are explicitly allowed). Safe to call on an event loop; the
    addresses a hostname resolves to are checked by ``validate_remote_media_url``
    and again when the fetch connects. The returned URL is the same normalized
    representation ``requests`` sends, so callers that fetch it validate
    exactly what is fetched.
    """
    try:
        prepared_url = requests.Request("GET", url).prepare().url
    except requests.exceptions.RequestException as e:
        raise ValueError(f"Invalid media URL: {url!r}") from e
    if prepared_url is None:
        raise ValueError(f"Invalid media URL: {url!r}")
    parsed = urlparse(prepared_url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname is None:
        raise ValueError("Expected an HTTP(S) media URL")
    host = _normalize_media_domain(parsed.hostname)
    if _allowed_media_domains and host not in _allowed_media_domains:
        raise ValueError(f"Media URL domain is not allowed: {host}")
    if _allow_private_media_hosts or host in _allowed_media_domains:
        return prepared_url
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return prepared_url
    if not _ip_is_public(ip):
        raise ValueError("Media URL host resolves to a non-public IP address")
    return prepared_url


def validate_remote_media_url(url: str) -> str:
    """``check_remote_media_url`` plus a DNS check of every address the host resolves to."""
    prepared_url = check_remote_media_url(url)
    approved_media_addresses(urlparse(prepared_url).hostname)
    return prepared_url


def media_url_timeout(default: float) -> float:
    if _media_url_timeout is not None:
        return _media_url_timeout
    return float(os.getenv("REQUEST_TIMEOUT", default))


def media_url_max_file_size_bytes() -> int:
    """The configured per-download size cap in bytes; 0 means no cap."""
    return _media_url_max_file_size_bytes


@contextmanager
def open_remote_media(url: str, timeout: float):
    """Yield response headers and a size- and deadline-bounded body iterator."""
    if timeout <= 0:
        raise ValueError("media URL timeout must be positive")

    session = get_mm_http_session()
    deadline = time.monotonic() + timeout
    current_url = url

    for redirect_count in range(_MAX_MEDIA_URL_REDIRECTS + 1):
        # Validate the same normalized URL representation that requests sends
        # to urllib3. This avoids parser disagreements around backslashes and
        # userinfo separators.
        prepared_url = validate_remote_media_url(current_url)

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise requests.exceptions.Timeout(
                f"Timed out while downloading media URL: {url}"
            )

        with session.get(
            prepared_url,
            allow_redirects=False,
            stream=True,
            timeout=remaining,
            headers={"Accept-Encoding": "identity"},
        ) as response:
            location = response.headers.get("Location")
            if response.status_code in _MEDIA_URL_REDIRECT_STATUS_CODES and location:
                if redirect_count == _MAX_MEDIA_URL_REDIRECTS:
                    raise requests.exceptions.TooManyRedirects(
                        f"Media URL exceeded {_MAX_MEDIA_URL_REDIRECTS} redirects: {url}"
                    )
                current_url = urljoin(response.url, location)
                continue

            response.raise_for_status()
            max_bytes = _media_url_max_file_size_bytes
            content_length = response.headers.get("Content-Length")
            if max_bytes and content_length is not None:
                try:
                    declared_size = int(content_length)
                except ValueError:
                    declared_size = None
                if declared_size is not None and declared_size > max_bytes:
                    raise ValueError(
                        f"Remote media exceeds the {max_bytes} byte download limit"
                    )

            def chunks():
                total = 0
                for chunk in _read_body_until(response, deadline):
                    total += len(chunk)
                    if max_bytes and total > max_bytes:
                        raise ValueError(
                            f"Remote media exceeds the {max_bytes} byte download limit"
                        )
                    charge_media_bytes(len(chunk))
                    yield chunk

            yield response.headers, chunks()
            return


_MEDIA_READ_CHUNK_BYTES = 64 * 1024


def _body_decoder(content_encoding: Optional[str]):
    """Return a ``decode(data) -> iterator of bytes`` for a Content-Encoding.

    Media requests send ``Accept-Encoding: identity``; this only handles a server
    that compresses anyway. Output is produced in bounded pieces, so a
    compression bomb cannot be expanded in one step.
    """
    encoding = (content_encoding or "identity").strip().lower()
    if encoding in ("", "identity"):

        def decode_identity(data):
            return iter((data,)) if data else iter(())

        decode_identity.finish = lambda: iter(())
        return decode_identity
    if encoding not in ("gzip", "x-gzip", "deflate"):
        raise requests.exceptions.ContentDecodingError(
            f"Unsupported Content-Encoding for media: {content_encoding}"
        )

    if encoding == "deflate":
        # servers send either zlib-wrapped or raw deflate; decide on the first bytes
        decompressors = [zlib.decompressobj(), zlib.decompressobj(-zlib.MAX_WBITS)]
    else:
        decompressors = [zlib.decompressobj(16 + zlib.MAX_WBITS)]
    state = {"first": True, "held": b""}

    def decode(data, final=False):
        if state["first"] and data:
            data = state["held"] + data
            if len(decompressors) == 2 and len(data) < 2 and not final:
                # too short to tell zlib from raw deflate; wait for more bytes
                state["held"] = data
                return
            state["held"] = b""
            state["first"] = False
            if len(decompressors) == 2:
                # a zlib header is (CMF * 256 + FLG) % 31 == 0 with CM == 8
                zlib_wrapped = len(data) >= 2 and (
                    data[0] & 0x0F == 8 and (data[0] * 256 + data[1]) % 31 == 0
                )
                decompressors[:] = (
                    decompressors[:1] if zlib_wrapped else decompressors[1:]
                )
        decompressor = decompressors[0]
        try:
            while data:
                piece = decompressor.decompress(data, _MEDIA_READ_CHUNK_BYTES)
                if piece:
                    yield piece
                data = decompressor.unconsumed_tail
                # output held back by max_length is drained with empty input
                while not data and len(piece) == _MEDIA_READ_CHUNK_BYTES:
                    piece = decompressor.decompress(b"", _MEDIA_READ_CHUNK_BYTES)
                    if piece:
                        yield piece
        except zlib.error as e:
            raise requests.exceptions.ContentDecodingError(e) from e

    def finish():
        """Called once the raw stream ends; a truncated body is an error."""
        if state["held"]:
            held, state["held"] = state["held"], b""
            yield from decode(held, final=True)
        if not decompressors[0].eof:
            raise requests.exceptions.ContentDecodingError(
                "Truncated compressed media body"
            )

    decode.finish = finish
    return decode


def _read_body_until(response: requests.Response, deadline: float):
    """Yield the decoded body, failing once the total deadline passes.

    Each raw socket read is preceded by re-arming the socket timeout to the time
    left, and ``read1`` returns what one read brings, so a server that trickles
    bytes cannot outlast the deadline. The body is read undecoded and decoded
    here, since urllib3 may loop on several raw reads inside one decoded read.
    urllib3 errors are raised as the requests errors ``iter_content`` raises.
    """
    raw = response.raw
    sock = getattr(raw, "media_sock", None)
    decode = _body_decoder(response.headers.get("Content-Encoding"))
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise requests.exceptions.Timeout("Media download timed out")
            if sock is not None and not raw.isclosed():
                # http.client closes the socket once the whole body is read
                sock.settimeout(remaining)
            data = raw.read1(_MEDIA_READ_CHUNK_BYTES, decode_content=False)
            if not data:
                yield from decode.finish()
                return
            yield from decode(data)
    except urllib3.exceptions.ReadTimeoutError as e:
        raise requests.exceptions.Timeout("Media download timed out") from e
    except urllib3.exceptions.SSLError as e:
        raise requests.exceptions.SSLError(e) from e
    except urllib3.exceptions.DecodeError as e:
        raise requests.exceptions.ContentDecodingError(e) from e
    except urllib3.exceptions.ProtocolError as e:
        raise requests.exceptions.ChunkedEncodingError(e) from e


def download_remote_media(url: str, timeout: float) -> bytes:
    with open_remote_media(url, timeout) as (_, chunks):
        return b"".join(chunks)


def get_mm_http_session() -> requests.Session:
    """Per-thread HTTP session for multimodal downloads, to pool/reuse TCP
    connections. Pid-checked so a forked worker rebuilds its own, not the parent's.
    """
    pid = os.getpid()
    session = getattr(_mm_http_session, "session", None)
    if session is None or getattr(_mm_http_session, "pid", None) != pid:
        session = requests.Session()
        adapter = _MediaAdapter()
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        _mm_http_session.session = session
        _mm_http_session.pid = pid
    return session


# Raised by the loaders below when client-supplied media cannot be fetched or
# decoded. ValueError is in the set because invalid base64 raises binascii.Error.
# Pillow raises DecompressionBombError from Image.open, before any decode, for an
# image above twice Image.MAX_IMAGE_PIXELS; it subclasses Exception, not OSError.
CLIENT_MEDIA_EXCEPTIONS = (
    ValueError,
    UnidentifiedImageError,
    Image.DecompressionBombError,
    requests.exceptions.RequestException,
)


# The client named a path that cannot exist as a file. Anything else (EMFILE,
# ENOSPC, EACCES, ...) is a server-side fault and propagates.
_CLIENT_PATH_ERRNOS = frozenset(
    {
        errno.ENOENT,
        errno.ENOTDIR,
        errno.EISDIR,
        errno.ENAMETOOLONG,
        errno.ELOOP,
        errno.ENXIO,
    }
)


def shorten_media_source(value: str) -> str:
    return value if len(value) <= 100 else value[:100] + "..."


def _open_allowlisted_path(path: str, flags: int) -> int:
    # Walk the already-authorized canonical path relative to open directories.
    # A replaced component must never redirect the read to a different tree.
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parts = path.split(os.sep)[1:]
    parent = os.open(os.sep, directory_flags)
    try:
        for part in parts[:-1]:
            child = os.open(part, directory_flags, dir_fd=parent)
            os.close(parent)
            parent = child
        return os.open(
            parts[-1] or ".", flags | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent
        )
    finally:
        os.close(parent)


def _open_local_media_file(path: str) -> BinaryIO:
    if not _allow_local_media_files:
        raise ValueError("Local media files are not allowed")
    if _allowed_local_media_paths is not None:
        real_path = os.path.realpath(os.path.expanduser(path))
        if not any(
            real_path == allowed or os.path.commonpath([real_path, allowed]) == allowed
            for allowed in _allowed_local_media_paths
        ):
            raise ValueError(f"Local media path is not within allowed paths: {path!r}")
        path = real_path
    elif _allowed_media_domains:
        raise ValueError(
            "Local media access is disabled when allowed_media_domains is configured"
        )
    try:
        # A FIFO opens at once instead of waiting for a writer; fstat rejects it.
        if _allowed_local_media_paths is not None:
            f = open(path, "rb", opener=_open_allowlisted_path)
        else:
            f = open(
                path, "rb", opener=lambda p, flags: os.open(p, flags | os.O_NONBLOCK)
            )
    except OSError as e:
        if e.errno not in _CLIENT_PATH_ERRNOS:
            raise
        # str(e) repeats the full path; e.strerror does not.
        raise ValueError(
            f"Could not read media from path {shorten_media_source(path)}: {e.strerror}"
        ) from e
    st = os.fstat(f.fileno())
    max_bytes = _media_url_max_file_size_bytes
    if not stat.S_ISREG(st.st_mode):
        f.close()
        raise ValueError(
            f"Media path is not a regular file: {shorten_media_source(path)}"
        )
    if max_bytes and st.st_size > max_bytes:
        f.close()
        raise ValueError(
            f"Media file exceeds the {max_bytes} byte limit: {shorten_media_source(path)}"
        )
    return f


def check_local_media_file(path: str) -> str:
    """Raise ValueError unless ``path`` is an allowed, in-cap regular file."""
    with _open_local_media_file(path) as f:
        charge_media_bytes(os.fstat(f.fileno()).st_size)
    return path


def local_media_decoder_source(path: str) -> Union[str, bytes]:
    """Give codecs a snapshot of an allowlisted file, or a vetted ordinary path."""
    if _allowed_local_media_paths is not None:
        return read_local_media_file(path)
    return check_local_media_file(path)


def read_local_media_file(path: str) -> bytes:
    max_bytes = _media_url_max_file_size_bytes
    with _open_local_media_file(path) as f:
        # Bounded even when st_size understates the content (e.g. /proc files).
        blocks = bytearray()
        while chunk := f.read(64 * 1024):
            if max_bytes and len(blocks) + len(chunk) > max_bytes:
                raise ValueError("Local media exceeds the byte limit")
            charge_media_bytes(len(chunk))
            blocks.extend(chunk)
        return bytes(blocks)


def is_local_media_path(value: str) -> bool:
    """Probes the filesystem only when local files are allowed, so a disallowed
    path never reveals whether it exists."""
    return _allow_local_media_files and os.path.exists(value)


def _decode_bare_base64(value: str) -> bytes:
    charge_base64(value)
    try:
        return pybase64.b64decode(value, validate=True)
    except ValueError as e:
        if not value.startswith("/"):
            raise
        # Neither base64 nor an existing local file: say both.
        hint = (
            "no such file exists"
            if _allow_local_media_files
            else "local media files are not allowed"
        )
        raise ValueError(
            f"Media is not valid base64 ({e}) and {hint}: {shorten_media_source(value)}"
        ) from e


def load_audio(
    audio_file: Union[str, bytes], sr: Optional[int] = None, mono: bool = True
) -> np.ndarray:
    if sr is None:
        sr = 16000

    # Normalize input: resolve URL / base64 / file:// to bytes or path
    if isinstance(audio_file, bytes):
        charge_media_buffer(audio_file)
        source = audio_file
    elif isinstance(audio_file, str) and audio_file.startswith("data:"):
        source = _decode_bare_base64(audio_file.split(",", 1)[1])
    elif isinstance(audio_file, str) and (
        audio_file.startswith("http://") or audio_file.startswith("https://")
    ):
        timeout = media_url_timeout(5)
        source = download_remote_media(audio_file, timeout=timeout)
    elif isinstance(audio_file, str) and audio_file.startswith("file://"):
        source = local_media_decoder_source(unquote(urlparse(audio_file).path))
    elif isinstance(audio_file, str):
        source = local_media_decoder_source(audio_file)
    else:
        raise ValueError(f"Invalid audio format: {audio_file}")

    from sglang.srt.multimodal.audio_from_video import (
        decode_audio_container,
        is_audio_container,
    )

    if isinstance(source, bytes):
        header = source[:16]
    else:
        with open(source, "rb") as audio_stream:
            header = audio_stream.read(16)

    if is_audio_container(header):
        return decode_audio_container(
            source,
            target_sr=sr,
            mono=mono,
        )

    if _BACKEND == "torchcodec":
        from torchcodec.decoders import AudioDecoder

        try:
            decoder = AudioDecoder(
                source,
                sample_rate=sr,
                num_channels=1 if mono else None,
            )
            channels = 1 if mono else decoder.metadata.num_channels
            if not channels or channels < 1:
                raise ValueError("Audio channel count is unavailable")
            start = decoder.metadata.begin_stream_seconds or 0.0
            max_frames = MAX_DECODED_BYTES // (channels * 4)
            samples = decoder.get_samples_played_in_range(
                start_seconds=start, stop_seconds=start + (max_frames + 1) / sr
            )
            check_decoded_bytes(samples.data.nbytes)
            if mono:
                return samples.data.squeeze(0).numpy()
            return samples.data.T.numpy()
        except MediaBudgetExceeded:
            raise
        except Exception as e:
            # torchcodec's bytes-buffer IO can fail on WAV files that carry
            # large trailing metadata chunks. Fall back to soundfile, which reads the PCM payload directly.
            logger.warning(
                f"torchcodec AudioDecoder failed ({e}); falling back to soundfile + torchaudio."
            )

    # Fallback: soundfile + torchaudio (ARM / no FFmpeg / torchcodec failure)
    import soundfile as sf
    import torch
    import torchaudio

    try:
        with sf.SoundFile(
            BytesIO(source) if isinstance(source, bytes) else source
        ) as stream:
            original_sr = stream.samplerate
            check_decoded_bytes(stream.frames * stream.channels * 8)
            resampled_frames = (stream.frames * sr + original_sr - 1) // original_sr
            check_decoded_bytes(resampled_frames * (1 if mono else stream.channels) * 4)
            audio = stream.read(frames=stream.frames)
    except sf.LibsndfileError as e:
        raise ValueError(f"Could not decode audio: {e}") from e

    if mono and len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)

    if original_sr != sr:
        audio_tensor = torch.from_numpy(audio).float()
        if audio_tensor.dim() == 1:
            audio_tensor = audio_tensor.unsqueeze(0)
        else:
            audio_tensor = audio_tensor.T
        audio_tensor = torchaudio.functional.resample(
            audio_tensor, orig_freq=original_sr, new_freq=sr
        )
        if audio_tensor.shape[0] == 1:
            audio = audio_tensor.squeeze(0).numpy()
        else:
            audio = audio_tensor.T.numpy()

    return audio


@dataclass
class ImageData:
    url: str
    detail: Optional[Literal["auto", "low", "high"]] = "auto"
    max_dynamic_patch: Optional[int] = None
    preprocess_kwargs: Optional[Dict] = None
    content_hash: Optional[str] = None
    max_long_side_pixel: Optional[int] = None


GLM_MEDIA_CONFIG_KEYS = (
    "fps",
    "max_frames",
    "max_tokens_per_frame",
    "max_image_tokens",
)


@dataclass
class VideoData:
    url: str
    preprocess_kwargs: Optional[Dict] = None
    max_long_side_pixel: Optional[int] = None


image_extension_names = (
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".bmp",
    ".tif",
    ".tiff",
    ".heic",
    ".heif",
)


GPUImageDecodeMode = Union[bool, Literal["nvjpeg_fancy"]]
ImageDecodeBackend = Literal["pil", "torchcodec"]

# The images torchcodec decodes to the same pixels as Pillow. It differs on
# alpha (dropped rather than composited onto a background), CMYK, 16-bit
# samples and animated images, so those are left to Pillow.
_TORCHCODEC_IMAGE_FORMATS = frozenset({"JPEG", "PNG", "WEBP", "AVIF"})
_TORCHCODEC_IMAGE_MODES = frozenset({"RGB", "L"})


def smart_to_rgb(
    image: Union[torch.Tensor, Image.Image],
) -> Union[torch.Tensor, Image.Image]:
    if not isinstance(image, Image.Image):
        return image

    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        image = image.convert("RGBA")
        width, height = image.size
        edge_pixels = []

        for x in range(0, width, max(1, width // 20)):
            for y in (0, height - 1):
                pixel = image.getpixel((x, y))
                if pixel[3] > 128:
                    edge_pixels.append(pixel[:3])

        for y in range(0, height, max(1, height // 20)):
            for x in (0, width - 1):
                pixel = image.getpixel((x, y))
                if pixel[3] > 128:
                    edge_pixels.append(pixel[:3])

        if edge_pixels:
            avg_brightness = sum(sum(pixel) for pixel in edge_pixels) / (
                len(edge_pixels) * 3
            )
            background_color = (32, 32, 32) if avg_brightness > 128 else (240, 240, 240)
        else:
            background_color = (255, 255, 255)

        background = Image.new("RGB", image.size, background_color)
        background.paste(image, mask=image.getchannel("A"))
        return background

    return image.convert("RGB")


def is_jpeg_with_cuda(
    image_bytes: bytes = b"", gpu_image_decode: GPUImageDecodeMode = True
) -> bool:
    """
    Check three conditions:
    1. whether CUDA is available.
    2. whether input is recognized as JPEG.
    3. whether GPU image decode is enabled (some models such as CPM forcibly disable this).
    """
    if not is_cuda() or not gpu_image_decode:
        return False
    if image_bytes != b"":
        return image_bytes.startswith(b"\xff\xd8") and image_bytes.endswith(b"\xff\xd9")
    return False


@lru_cache(maxsize=16)
def _warn_fancy_jpeg_fallback(error: str) -> None:
    logger.warning(
        "High-fidelity GPU JPEG decode is unavailable; falling back to PIL. "
        "Install the Kimi-K3 serving image or NVIDIA nvImageCodec. Error: %s",
        error,
    )


@lru_cache(maxsize=16)
def _warn_gpu_jpeg_fallback(error: str) -> None:
    logger.warning(
        "Failed to decode JPEG on GPU with torchcodec, falling back to PIL. Error: %s",
        error,
    )


@lru_cache(maxsize=16)
def _warn_torchcodec_image_fallback(error: str) -> None:
    logger.warning(
        "Failed to decode an image with torchcodec, falling back to PIL. Error: %s",
        error,
    )


def _is_16_bit_png(image: Image.Image, data: bytes) -> bool:
    # Pillow reports 16-bit RGB PNGs as "RGB" but reduces them to 8 bits
    # differently from torchcodec. The bit depth is byte 24 of the file, in the
    # IHDR chunk which the PNG spec requires to come first.
    return image.format == "PNG" and len(data) > 24 and data[24] == 16


def _orientation_visible_to_torchcodec(image: Image.Image, data: bytes) -> bool:
    # torchcodec only reads the EXIF orientation from the first APP1 segment of
    # JPEGs and from eXIf chunks before the pixel data of PNGs. Pillow also
    # finds it in a later APP1 segment (e.g. after XMP), in XMP
    # tiff:Orientation, in "Raw profile type exif" PNG text chunks and in
    # chunks after the pixel data.
    if image.format == "JPEG":
        app1 = next((s for m, s in image.applist if m == "APP1"), None)
        if app1 is not None and not app1.startswith(b"Exif\0\0"):
            return False
    if b"tiff:Orientation" in image.info.get("xmp", b""):
        return False
    if image.format == "PNG":
        if "tiff:Orientation" in image.info.get("XML:com.adobe.xmp", ""):
            return False
        if "Raw profile type exif" in image.info:
            return False
        # Pillow only parses the chunks after IDAT when loading the image, so
        # they are not in `image.info` yet. Text chunks may hold XMP or EXIF.
        pos, seen_idat = 8, False
        while pos + 8 <= len(data):
            length, kind = struct.unpack_from(">I4s", data, pos)
            if kind == b"IDAT":
                seen_idat = True
            elif seen_idat and kind in (b"eXIf", b"tEXt", b"zTXt", b"iTXt"):
                return False
            pos += length + 12
    return True


def _torchcodec_decodes_like_pil(
    image: Image.Image, data: bytes, apply_exif_orientation: bool
) -> bool:
    """Whether torchcodec decodes ``data``, opened by Pillow as ``image``, to
    the same RGB pixels as the Pillow path of ``_load_image``."""
    if (
        image.format not in _TORCHCODEC_IMAGE_FORMATS
        or image.mode not in _TORCHCODEC_IMAGE_MODES
        or "transparency" in image.info
        # Only the plugins of multi-frame formats define is_animated.
        or getattr(image, "is_animated", False)
        or _is_16_bit_png(image, data)
        or not _orientation_visible_to_torchcodec(image, data)
    ):
        return False
    if image.format == "PNG" and "exif" not in image.info:
        # Pillow's PNG getexif() decodes the whole image to look for an eXIf
        # chunk after the pixel data, which the check above already rules out.
        return True
    try:
        orientation = image.getexif().get(ExifTags.Base.Orientation, 1)
    except Exception:
        # The Pillow path ignores malformed EXIF; torchcodec may not.
        return False
    # torchcodec always applies the orientation.
    return apply_exif_orientation or orientation not in (2, 3, 4, 5, 6, 7, 8)


def _decode_image_with_torchcodec(
    image: Image.Image, data: bytes, apply_exif_orientation: bool
) -> Optional[torch.Tensor]:
    """Decode to a CPU CHW uint8 RGB tensor, or None to decode with Pillow."""
    if not _torchcodec_decodes_like_pil(image, data, apply_exif_orientation):
        return None
    try:
        from torchcodec.decoders import decode_image

        return decode_image(data, mode="RGB")
    except Exception as e:
        _warn_torchcodec_image_fallback(f"{type(e).__name__}: {e}")
        return None


def _load_image(
    image_bytes: bytes = b"",
    image_file: str = "",
    gpu_image_decode: GPUImageDecodeMode = True,
    apply_exif_orientation: bool = True,
    decode_backend: ImageDecodeBackend = "pil",
) -> Union[torch.Tensor, Image.Image]:
    """
    Try device JPEG decoding and return a torch device tensor, then, with the
    torchcodec backend, a CPU tensor; otherwise decode with PIL and return a PIL Image.
    Keep the fallback path since nvJPEG may fail on some JPEG images that are not strictly compliant with the standard, while PIL is more tolerant.
    """
    if image_file != "":
        image_bytes = get_image_bytes(image_file)
    if is_jpeg_with_cuda(image_bytes, gpu_image_decode):
        try:
            if gpu_image_decode == "nvjpeg_fancy":
                from sglang.srt.utils.nvjpeg_decoder import (
                    decode_jpeg_with_fancy_upsampling,
                )

                return decode_jpeg_with_fancy_upsampling(image_bytes)
            # torchcodec always applies the EXIF orientation, so opting out of
            # it means decoding with PIL.
            if apply_exif_orientation:
                from torchcodec.decoders import decode_jpeg

                return decode_jpeg(image_bytes, mode="RGB", device="cuda")
        except Exception as e:
            if gpu_image_decode == "nvjpeg_fancy":
                _warn_fancy_jpeg_fallback(f"{type(e).__name__}: {e}")
            else:
                _warn_gpu_jpeg_fallback(f"{type(e).__name__}: {e}")
    elif is_npu() and gpu_image_decode is True:
        # DVPP supports ordinary decoding; models requesting "nvjpeg_fancy" use PIL.
        from sglang.srt.hardware_backend.npu.jpeg import (
            decode_jpeg as decode_jpeg_with_dvpp,
        )

        image_tensor = decode_jpeg_with_dvpp(image_bytes)
        if image_tensor is not None:
            return image_tensor
    try:
        # Only parses the header, so Pillow's pixel limit applies to both decoders.
        image = Image.open(BytesIO(image_bytes))
    except (OSError, SyntaxError) as e:
        raise ImageDecodeError(f"Could not decode image: {e}") from e
    # False marks processors that need Pillow images, and "nvjpeg_fancy" ones
    # only take tensors from that decoder.
    if decode_backend == "torchcodec" and gpu_image_decode is True:
        tensor = _decode_image_with_torchcodec(
            image, image_bytes, apply_exif_orientation
        )
        if tensor is not None:
            return tensor
    image = _fully_load_pil_image(image)
    return _apply_exif_orientation(image) if apply_exif_orientation else image


class ImageDecodeError(ValueError):
    """Pillow could not decode the supplied image."""


def _fully_load_pil_image(image: Image.Image) -> Image.Image:
    """Force PIL's lazy decode while malformed input is still request-local."""
    try:
        image.load()
    except (OSError, SyntaxError) as e:
        raise ImageDecodeError(f"Could not decode image: {e}") from e
    return image


def _apply_exif_orientation(image: Image.Image) -> Image.Image:
    """Return ``image`` rotated/flipped upright per its EXIF Orientation tag.

    Returns ``image`` itself when no transform is needed. Malformed EXIF is
    treated as no rotation rather than failing an otherwise decodable image.
    """
    try:
        orientation = image.getexif().get(ExifTags.Base.Orientation, 1)
        if orientation not in (2, 3, 4, 5, 6, 7, 8):
            return image
        return ImageOps.exif_transpose(image)
    except Exception:
        return image


def load_image(
    image_file: Union[Image.Image, str, ImageData, bytes],
    gpu_image_decode: GPUImageDecodeMode = True,
    apply_exif_orientation: bool = True,
    decode_backend: ImageDecodeBackend = "pil",
) -> tuple[Union[torch.Tensor, Image.Image], Optional[tuple[int, int]]]:
    """
    Load image from multiple input formats, including:
    ImageData, PIL Image, bytes, URL, file path, or base64 string.
    With ``apply_exif_orientation=False``, images keep their stored orientation
    and the EXIF Orientation tag is ignored.
    """
    if isinstance(image_file, ImageData):
        image_file = image_file.url

    image = None
    image_size: Optional[tuple[int, int]] = None
    if isinstance(image_file, Image.Image):
        image = _fully_load_pil_image(image_file)
        if apply_exif_orientation:
            image = _apply_exif_orientation(image)
        image_size = (image.width, image.height)
    elif isinstance(image_file, bytes):
        charge_media_buffer(image_file)
        image = _load_image(
            image_bytes=image_file,
            gpu_image_decode=gpu_image_decode,
            apply_exif_orientation=apply_exif_orientation,
            decode_backend=decode_backend,
        )
    elif isinstance(image_file, str) and image_file.startswith(("http://", "https://")):
        image = _load_image(
            image_file=image_file,
            gpu_image_decode=gpu_image_decode,
            apply_exif_orientation=apply_exif_orientation,
            decode_backend=decode_backend,
        )
    elif isinstance(image_file, str) and image_file.startswith("file://"):
        image = _load_image(
            image_file=unquote(urlparse(image_file).path),
            gpu_image_decode=gpu_image_decode,
            apply_exif_orientation=apply_exif_orientation,
            decode_backend=decode_backend,
        )
    elif isinstance(image_file, str) and image_file.lower().endswith(
        image_extension_names
    ):
        image = _load_image(
            image_file=image_file,
            gpu_image_decode=gpu_image_decode,
            apply_exif_orientation=apply_exif_orientation,
            decode_backend=decode_backend,
        )
    elif isinstance(image_file, str) and image_file.startswith("data:"):
        image = _load_image(
            image_file=image_file,
            gpu_image_decode=gpu_image_decode,
            apply_exif_orientation=apply_exif_orientation,
            decode_backend=decode_backend,
        )
    elif isinstance(
        image_file, str
    ):  # Other formats, try to decode as base64 by default
        image = _load_image(
            image_file=image_file,
            gpu_image_decode=gpu_image_decode,
            apply_exif_orientation=apply_exif_orientation,
            decode_backend=decode_backend,
        )
    else:
        raise ValueError(f"Invalid image: {image_file}")
    if image_size is not None and isinstance(image, Image.Image):
        image_size = (image.width, image.height)
    return image, image_size


def get_image_bytes(image_file: Union[str, bytes]) -> bytes:
    """Normalize various image inputs into raw bytes."""
    if isinstance(image_file, bytes):
        charge_media_buffer(image_file)
        return image_file
    if image_file.startswith(("http://", "https://")):
        timeout = media_url_timeout(3)
        return download_remote_media(image_file, timeout=timeout)
    if image_file.startswith("file://"):
        return read_local_media_file(unquote(urlparse(image_file).path))
    # Raw base64 JPEG also starts with "/" ("/9j/..."), so only existing paths
    # take the path branch.
    if image_file.startswith("/") and is_local_media_path(image_file):
        return read_local_media_file(image_file)
    if isinstance(image_file, str) and image_file.startswith("data:"):
        _, encoded = image_file.split(",", 1)
        return _decode_bare_base64(encoded)
    if isinstance(image_file, str):
        return _decode_bare_base64(image_file)
    raise NotImplementedError(f"Invalid image: {image_file}")


def _normalize_video_input(
    video_file: Union[str, bytes], *, read_local_bytes: bool = False
) -> Union[str, bytes, None]:
    """Normalize video input (URL, base64, file://, etc.) to a file path or bytes.

    Returns a file path or bytes suitable for a decoder, or None on failure.
    URLs and base64 are returned as bytes (no temp files needed since both
    torchcodec and VideoDecoderWrapper accept bytes natively).
    """
    if isinstance(video_file, bytes):
        charge_media_buffer(video_file)
        return video_file
    elif isinstance(video_file, str):
        if video_file.startswith(("http://", "https://")):
            timeout = media_url_timeout(10)
            return download_remote_media(video_file, timeout=timeout)
        elif video_file.startswith("data:"):
            _, encoded = video_file.split(",", 1)
            return _decode_bare_base64(encoded)
        elif video_file.startswith("file://"):
            path = unquote(urlparse(video_file).path)
        elif is_local_media_path(video_file):
            path = video_file
        else:
            return _decode_bare_base64(video_file)
        return (
            read_local_media_file(path)
            if read_local_bytes
            else local_media_decoder_source(path)
        )
    else:
        return None


def get_video_bytes(video_file: Union[str, bytes, VideoData]) -> bytes:
    """Normalize a video input and return its encoded bytes."""
    if isinstance(video_file, VideoData):
        video_file = video_file.url

    source = _normalize_video_input(video_file, read_local_bytes=True)
    if isinstance(source, bytes):
        return source
    raise ValueError(f"Unsupported video input type: {type(video_file)}")


def load_video(video_file: Union[str, bytes, VideoData], use_gpu: bool = True):
    if isinstance(video_file, VideoData):
        # preprocess_kwargs is consumed by the multimodal processor, not here.
        video_file = video_file.url

    if isinstance(video_file, (list, tuple, torch.Tensor, np.ndarray)):
        return video_file

    source = _normalize_video_input(video_file)
    if source is None:
        raise ValueError(f"Unsupported video input type: {type(video_file)}")

    device = "cuda" if use_gpu else "cpu"
    try:
        return VideoDecoderWrapper(source, device=device)
    except (ImportError, MemoryError):
        raise  # missing backend / OOM is not a bad payload
    except Exception as e:
        # Broad on purpose: torchcodec raises RuntimeError, decord its own type.
        raise ValueError(f"Could not decode video: {e}") from e


def sample_video_frames(video, *, desired_fps: int, max_frames: int) -> list[int]:
    total_frames = len(video)
    assert total_frames > 0, "Video must have at least one frame"

    avg_fps = video.avg_fps
    duration = total_frames / avg_fps if avg_fps > 0 else 0
    fps = min(desired_fps, avg_fps)

    num_frames = math.floor(duration * fps)
    num_frames = min(max_frames, num_frames, total_frames)
    num_frames = max(1, num_frames)  # At least one frame
    if num_frames == total_frames:
        return list(range(total_frames))
    else:
        return np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()


def encode_video(video_path, frame_count_limit=None):
    if not os.path.exists(video_path):
        logger.error(f"Video {video_path} does not exist")
        return []

    if frame_count_limit == 0:
        return []

    def uniform_sample(l, n):
        gap = len(l) / n
        idxs = [int(i * gap + gap / 2) for i in range(n)]
        return [l[i] for i in idxs]

    decoder = VideoDecoderWrapper(video_path)
    avg_fps = decoder.avg_fps
    total_frames = len(decoder)

    sample_fps = round(avg_fps / 1)
    if sample_fps == 0:
        sample_fps = 1
    frame_indices = [i for i in range(0, total_frames, sample_fps)]
    if frame_count_limit is not None and len(frame_indices) > frame_count_limit:
        frame_indices = uniform_sample(frame_indices, frame_count_limit)

    if not frame_indices:
        return []

    frames_data = decoder.get_frames_at(frame_indices)
    frames = [Image.fromarray(v.astype("uint8")) for v in frames_data]

    return frames
