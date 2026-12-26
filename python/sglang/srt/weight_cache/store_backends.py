# SPDX-License-Identifier: Apache-2.0
"""Object-store backends for snapshot stores (#50943 A4): S3, GCS, Azure Blob
and Redis. Each implements FsStore's operations with atomic object visibility
and conditional exclusive writes."""

from __future__ import annotations

import logging
import os
import re
import time
import uuid
from typing import Any, Dict, Iterable, Iterator, List, Optional
from urllib.parse import urlparse

import msgspec

logger = logging.getLogger(__name__)

_CHUNK = 64 << 20
_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
# The keys a store writes, under its policy's namespace.
_OWN_KEY = re.compile(
    r"(objects/blake3/[0-9a-f]{2}/[0-9a-f]{64}|versions/[0-9a-f]{64}/[0-9a-f]{64}"
    r"|groups/[0-9a-f]{64}/(commits/[0-9]{8}|revoked/[0-9a-f]{64}|publishing/[A-Za-z0-9._-]+))\Z"
)

# An S3 upload sends parts of this size (S3 wants at least 5 MiB but for the last).
_S3_PART_BYTES = 64 << 20
# Marks an object as reused: copying a large object onto itself to renew its
# time costs as much as the object, and fails above 5 GB on S3.
_S3_USED = ".used"

# Azure and Redis keep a block or a value apart from the object it belongs to
# until the object is committed: an upload that fails leaves nothing visible.
_AZURE_BLOCK_BYTES = 64 << 20
_REDIS_CHUNK_BYTES = 64 << 20
# How long the chunks of a Redis write in progress live if its writer dies.
_REDIS_PENDING_TTL_S = 24 * 3600
# How long the chunks of a replaced or deleted Redis object stay for readers
# that already read its head.
_REDIS_RETIRED_TTL_S = 3600

# A GCS object up to this size goes up in one request; a larger one streams
# through a resumable upload of parts this large (a multiple of 256 KiB).
_GCS_SINGLE_BYTES = 8 << 20
_GCS_PART_BYTES = 64 << 20


def _parse_location(location: str, schemes: tuple) -> Any:
    """``location`` parsed, if it is one of ``schemes`` and carries no query,
    fragment or credentials: those go in the environment, not in a location
    that is logged. Errors do not repeat the location."""
    parsed = urlparse(str(location))
    if parsed.scheme not in schemes:
        raise ValueError(f"not a {'/'.join(schemes)} store location")
    if parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise ValueError(
            f"a {parsed.scheme} store location carries no credentials, query or "
            f"fragment: give them through the environment"
        )
    return parsed


# ---------------------------------------------------------------------------
# S3
# ---------------------------------------------------------------------------


def _s3_client() -> Any:
    """An S3 client from boto3's own configuration: credentials from the
    environment, a profile or a role; another endpoint (MinIO, Ceph) from
    AWS_ENDPOINT_URL."""
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        config=Config(
            retries={"max_attempts": 10, "mode": "adaptive"},
            max_pool_connections=64,
        ),
    )


def _s3_error(error: BaseException) -> str:
    response = getattr(error, "response", None) or {}
    return str((response.get("Error") or {}).get("Code", ""))


def _s3_absent(error: BaseException) -> bool:
    return _s3_error(error) in ("404", "NoSuchKey", "NotFound", "NoSuchUpload")


def _s3_taken(error: BaseException) -> bool:
    """A conditional write that found the object there."""
    return _s3_error(error) in ("412", "PreconditionFailed")


class S3Store:
    """FsStore's operations on an S3 bucket under one prefix. An object appears
    whole when its upload completes; an exclusive write is a conditional put
    (If-None-Match: *), so that of two owners that commit at once one wins.
    Keys are FsStore's: no other object under the prefix is opened or listed.

    Trust: whoever can write the prefix can publish, as with a directory."""

    def __init__(self, location: str, *, client: Any = None):
        parsed = _parse_location(location, ("s3",))
        if not parsed.netloc:
            raise ValueError("an S3 store location names a bucket: s3://bucket/prefix")
        prefix = parsed.path.strip("/")
        if prefix and not all(_PART.match(part) for part in prefix.split("/")):
            raise ValueError(f"not an S3 prefix this store uses: {prefix!r}")
        endpoint = urlparse(
            os.environ.get("AWS_ENDPOINT_URL_S3")
            or os.environ.get("AWS_ENDPOINT_URL")
            or ""
        )
        if (endpoint.hostname or "").endswith("storage.googleapis.com"):
            raise ValueError(
                "A snapshot store on GCS through its S3 interface is not "
                "supported: it has no create-only upload to decide a commit; "
                "use gs://bucket/prefix"
            )
        self.root = f"s3://{parsed.netloc}/{prefix}".rstrip("/")
        self._bucket = parsed.netloc
        self._prefix = prefix
        self._client = _s3_client() if client is None else client
        # The endpoint the client resolved, which a profile can set as well.
        resolved = getattr(getattr(self._client, "meta", None), "endpoint_url", None)
        if (urlparse(str(resolved or "")).hostname or "").endswith(
            "storage.googleapis.com"
        ):
            raise ValueError(
                "A snapshot store on GCS through its S3 interface is not "
                "supported: it has no create-only upload to decide a commit; "
                "use gs://bucket/prefix"
            )

    def _key(self, key: str) -> str:
        parts = key.split("/")
        if not key or not all(_PART.match(part) for part in parts):
            raise ValueError(f"not a store key: {key!r}")
        return f"{self._prefix}/{key}" if self._prefix else key

    def _folder(self, prefix: str) -> str:
        if prefix:
            return self._key(prefix) + "/"
        return f"{self._prefix}/" if self._prefix else ""

    def _head(self, key: str) -> Optional[Dict[str, Any]]:
        try:
            return self._client.head_object(Bucket=self._bucket, Key=self._key(key))
        except Exception as e:
            if _s3_absent(e):
                return None
            raise

    def read(self, key: str, *, limit: int) -> Optional[bytes]:
        """The bytes at ``key``, or None if it is absent; raises if there are
        more than ``limit``."""
        try:
            got = self._client.get_object(Bucket=self._bucket, Key=self._key(key))
        except Exception as e:
            if _s3_absent(e):
                return None
            raise
        body = got["Body"]
        advertised = got.get("ContentLength")
        try:
            if advertised is not None and int(advertised) > limit:
                raise ValueError(
                    f"store key {key!r} has {advertised} bytes, over {limit}"
                )
            # To its end, so that the client checks the transfer: a response cut
            # short must not pass for the object (a commit hashes what it reads).
            data = body.read() if advertised is not None else body.read(limit + 1)
        finally:
            body.close()
        if len(data) > limit:
            raise ValueError(f"store key {key!r} grew over {limit} bytes")
        if advertised is not None and len(data) != int(advertised):
            raise RuntimeError(
                f"store key {key!r}: {len(data)} of its {advertised} bytes arrived"
            )
        return data

    def size(self, key: str) -> Optional[int]:
        head = self._head(key)
        return None if head is None else int(head["ContentLength"])

    def age(self, key: str) -> Optional[float]:
        """Seconds since ``key`` was written or reused, or None if it is absent."""
        head = self._head(key)
        if head is None:
            return None
        written = head["LastModified"].timestamp()
        used = self._head(key + _S3_USED)
        if used is not None:
            written = max(written, used["LastModified"].timestamp())
        return max(time.time() - written, 0.0)

    def touch(self, key: str) -> None:
        """Mark ``key`` as in use now: garbage collection spares young objects."""
        self._client.put_object(
            Bucket=self._bucket, Key=self._key(key + _S3_USED), Body=b""
        )

    def list(self, prefix: str, *, directories: bool = False) -> List[str]:
        """The objects (or the folders) directly under ``prefix``; marks of
        reuse are not listed."""
        folder = self._folder(prefix)
        names = []
        pages = self._client.get_paginator("list_objects_v2").paginate(
            Bucket=self._bucket, Prefix=folder, Delimiter="/"
        )
        for page in pages:
            if directories:
                names += [
                    item["Prefix"][len(folder) :].rstrip("/")
                    for item in page.get("CommonPrefixes", ())
                ]
            else:
                names += [
                    item["Key"][len(folder) :] for item in page.get("Contents", ())
                ]
        return sorted(
            name
            for name in names
            if name
            and _PART.match(name)
            and ".tmp." not in name
            and not name.endswith(_S3_USED)
        )

    def reap_temporaries(
        self, prefix: str, *, older_than_s: float, dry_run: bool
    ) -> int:
        """Abort the uploads that writers which died left under ``prefix``: S3
        keeps their parts, and bills them, until then."""
        folder = self._folder(prefix)
        reaped = 0
        pages = self._client.get_paginator("list_multipart_uploads").paginate(
            Bucket=self._bucket, Prefix=folder
        )
        own = f"{self._prefix}/" if self._prefix else ""
        for page in pages:
            for upload in page.get("Uploads", ()):
                key = upload["Key"]
                if not key.startswith(own) or not _OWN_KEY.match(key[len(own) :]):
                    continue
                if time.time() - upload["Initiated"].timestamp() <= older_than_s:
                    continue
                reaped += 1
                if not dry_run:
                    try:
                        self._client.abort_multipart_upload(
                            Bucket=self._bucket,
                            Key=upload["Key"],
                            UploadId=upload["UploadId"],
                        )
                    except Exception as e:
                        if not _s3_absent(e):
                            raise
        return reaped

    def delete(self, key: str) -> None:
        for name in (key, key + _S3_USED):
            self._client.delete_object(Bucket=self._bucket, Key=self._key(name))

    def write(self, key: str, data: bytes, *, exclusive: bool = False) -> bool:
        """Put ``data`` at ``key``, whole. ``exclusive``: only if nothing is
        there, and return whether this call put it."""
        return self.write_stream(key, [data], exclusive=exclusive)

    def write_stream(
        self, key: str, chunks: Iterable[Any], *, exclusive: bool = False
    ) -> bool:
        name = self._key(key)
        condition = {"IfNoneMatch": "*"} if exclusive else {}
        pending = bytearray()
        parts: List[Dict[str, Any]] = []
        upload_id: Optional[str] = None
        try:
            for chunk in chunks:
                pending += memoryview(chunk).cast("B")
                while len(pending) >= _S3_PART_BYTES:
                    if upload_id is None:
                        upload_id = self._client.create_multipart_upload(
                            Bucket=self._bucket, Key=name
                        )["UploadId"]
                    self._upload_part(name, upload_id, parts, pending[:_S3_PART_BYTES])
                    del pending[:_S3_PART_BYTES]
            if upload_id is None:  # one request: the object appears whole
                body = bytes(pending)
                for attempt in range(3):
                    try:
                        self._client.put_object(
                            Bucket=self._bucket, Key=name, Body=body, **condition
                        )
                        return True
                    except Exception as e:
                        # Another conditional write of the key in flight: S3
                        # asks to try again, and only then says who won.
                        if (
                            not exclusive
                            or _s3_error(e) not in ("409", "ConditionalRequestConflict")
                            or attempt == 2
                        ):
                            raise
                        time.sleep(0.5 * (attempt + 1))
            if pending:
                self._upload_part(name, upload_id, parts, pending)
            self._client.complete_multipart_upload(
                Bucket=self._bucket,
                Key=name,
                UploadId=upload_id,
                MultipartUpload={"Parts": parts},
                **condition,
            )
            upload_id = None
            return True
        except Exception as e:
            if exclusive and _s3_taken(e):
                return False
            raise
        finally:
            if upload_id is not None:
                try:
                    self._client.abort_multipart_upload(
                        Bucket=self._bucket, Key=name, UploadId=upload_id
                    )
                except Exception:
                    logger.warning(
                        "[weight_cache] store: could not abort an upload of %s", key
                    )

    def _upload_part(
        self, name: str, upload_id: str, parts: List[Dict[str, Any]], data: Any
    ) -> None:
        number = len(parts) + 1
        etag = self._client.upload_part(
            Bucket=self._bucket,
            Key=name,
            UploadId=upload_id,
            PartNumber=number,
            Body=bytes(data),
        )["ETag"]
        parts.append({"PartNumber": number, "ETag": etag})

    def read_into(self, key: str, nbytes: int) -> Iterator[memoryview]:
        """The ``nbytes`` bytes of ``key``, a piece at a time; raises if the
        object has another size."""
        got = self._client.get_object(Bucket=self._bucket, Key=self._key(key))
        body = got["Body"]
        try:
            size = int(got.get("ContentLength", -1))
            if size != nbytes:
                raise RuntimeError(
                    f"store object {key} has {size} bytes, expected {nbytes}"
                )
            left = nbytes
            while left:
                data = body.read(min(_CHUNK, left))
                if not data:
                    raise RuntimeError(f"store object {key} ended early")
                left -= len(data)
                yield memoryview(data)
        finally:
            body.close()


# ---------------------------------------------------------------------------
# Azure Blob
# ---------------------------------------------------------------------------


def _azure_endpoint(account: str) -> str:
    """The endpoint of ``account``: AZURE_STORAGE_ENDPOINT if set, else the
    account's standard Blob URL. A standard *.blob.core.windows.net override
    must match ``account``; custom internal/proxy endpoints are accepted as is."""
    endpoint = os.environ.get("AZURE_STORAGE_ENDPOINT")
    if not endpoint:
        return f"https://{account}.blob.core.windows.net"
    host = urlparse(endpoint).hostname or ""
    if host.endswith(".blob.core.windows.net"):
        named = host.split(".", 1)[0]
        if named.lower() != account.lower():
            raise ValueError(
                "AZURE_STORAGE_ENDPOINT reaches another account than the store "
                "location names"
            )
    return endpoint


def _azure_container(account: str, container: str) -> Any:
    """A container client from the environment: AZURE_STORAGE_CONNECTION_STRING,
    or the account's endpoint (_azure_endpoint) with azure-identity's default
    credential."""
    connection = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    endpoint = None if connection else _azure_endpoint(account)
    from azure.storage.blob import BlobServiceClient

    if connection:
        service = BlobServiceClient.from_connection_string(connection)
        if (service.account_name or "").lower() != account.lower():
            raise ValueError(
                "AZURE_STORAGE_CONNECTION_STRING is for another account than the "
                "store location names"
            )
    else:
        from azure.identity import DefaultAzureCredential

        service = BlobServiceClient(
            account_url=endpoint, credential=DefaultAzureCredential()
        )
    return service.get_container_client(container)


def _azure_status(error: BaseException) -> int:
    return int(getattr(error, "status_code", 0) or 0)


def _is_azure(location: str) -> bool:
    parsed = urlparse(location)
    return parsed.scheme == "az" or (
        parsed.scheme == "https" and parsed.netloc.endswith(".blob.core.windows.net")
    )


class AzureStore:
    """FsStore's operations on an Azure Blob container under one prefix. A
    blob appears whole when it is uploaded, or when its block list is
    committed; an exclusive write is conditional (If-None-Match: *). Blocks of
    an upload that failed are never committed, and Azure drops them."""

    def __init__(self, location: str, *, client: Any = None):
        parsed = _parse_location(location, ("az", "https"))
        parts = parsed.path.strip("/").split("/") if parsed.path.strip("/") else []
        host = parsed.hostname or ""
        if parsed.scheme == "az" and host:
            account = host
        elif parsed.scheme == "https" and host.endswith(".blob.core.windows.net"):
            account = host.split(".", 1)[0]
        else:
            raise ValueError("not an Azure Blob store location")
        if not parts or not all(_PART.match(part) for part in parts):
            raise ValueError(
                "an Azure Blob store location names a container and a prefix: "
                "az://account/container/prefix"
            )
        container, prefix = parts[0], "/".join(parts[1:])
        self.root = f"az://{account}/{container}/{prefix}".rstrip("/")
        self._prefix = prefix
        self._container = (
            _azure_container(account, container) if client is None else client
        )

    def _key(self, key: str) -> str:
        parts = key.split("/")
        if not key or not all(_PART.match(part) for part in parts):
            raise ValueError(f"not a store key: {key!r}")
        return f"{self._prefix}/{key}" if self._prefix else key

    def _folder(self, prefix: str) -> str:
        if prefix:
            return self._key(prefix) + "/"
        return f"{self._prefix}/" if self._prefix else ""

    def _properties(self, key: str) -> Any:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            return self._container.get_blob_client(self._key(key)).get_blob_properties()
        except ResourceNotFoundError:
            return None

    def read(self, key: str, *, limit: int) -> Optional[bytes]:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            download = self._container.get_blob_client(self._key(key)).download_blob()
        except ResourceNotFoundError:
            return None
        if int(download.size) > limit:
            raise ValueError(
                f"store key {key!r} has {download.size} bytes, over {limit}"
            )
        data = download.readall()
        if len(data) > limit:
            raise ValueError(f"store key {key!r} grew over {limit} bytes")
        return data

    def size(self, key: str) -> Optional[int]:
        properties = self._properties(key)
        return None if properties is None else int(properties.size)

    def age(self, key: str) -> Optional[float]:
        properties = self._properties(key)
        if properties is None:
            return None
        written = properties.last_modified.timestamp()
        used = self._properties(key + _S3_USED)
        if used is not None:
            written = max(written, used.last_modified.timestamp())
        return max(time.time() - written, 0.0)

    def touch(self, key: str) -> None:
        self._container.get_blob_client(self._key(key + _S3_USED)).upload_blob(
            b"", overwrite=True
        )

    def list(self, prefix: str, *, directories: bool = False) -> List[str]:
        folder = self._folder(prefix)
        names = []
        for item in self._container.walk_blobs(name_starts_with=folder, delimiter="/"):
            name = item.name[len(folder) :]
            is_folder = name.endswith("/")
            if is_folder == directories:
                names.append(name.rstrip("/"))
        return sorted(
            name
            for name in names
            if name
            and _PART.match(name)
            and ".tmp." not in name
            and not name.endswith(_S3_USED)
        )

    def reap_temporaries(
        self, prefix: str, *, older_than_s: float, dry_run: bool
    ) -> int:
        return 0  # Azure drops the uncommitted blocks of a failed upload itself

    def delete(self, key: str) -> None:
        from azure.core.exceptions import ResourceNotFoundError

        for name in (key, key + _S3_USED):
            try:
                self._container.delete_blob(self._key(name))
            except ResourceNotFoundError:
                pass

    def write(self, key: str, data: bytes, *, exclusive: bool = False) -> bool:
        return self.write_stream(key, [data], exclusive=exclusive)

    def write_stream(
        self, key: str, chunks: Iterable[Any], *, exclusive: bool = False
    ) -> bool:
        from azure.core import MatchConditions
        from azure.core.exceptions import ResourceExistsError, ResourceModifiedError

        blob = self._container.get_blob_client(self._key(key))
        pending = bytearray()
        blocks: List[str] = []
        try:
            for chunk in chunks:
                pending += memoryview(chunk).cast("B")
                while len(pending) >= _AZURE_BLOCK_BYTES:
                    blocks.append(
                        self._stage(blob, len(blocks), pending[:_AZURE_BLOCK_BYTES])
                    )
                    del pending[:_AZURE_BLOCK_BYTES]
            if not blocks:  # one request: the blob appears whole
                blob.upload_blob(bytes(pending), overwrite=not exclusive)
                return True
            if pending:
                blocks.append(self._stage(blob, len(blocks), pending))
            condition = (
                {"match_condition": MatchConditions.IfMissing} if exclusive else {}
            )
            blob.commit_block_list(blocks, **condition)
            return True
        except (ResourceExistsError, ResourceModifiedError):
            if exclusive and self.size(key) is not None:
                return False
            raise
        except Exception as e:
            # Another writer committed the blob first, which drops the blocks
            # this one staged on it (400 InvalidBlockList): its blob is there.
            if (
                exclusive
                and _azure_status(e) in (400, 409, 412)
                and self.size(key) is not None
            ):
                return False
            raise

    @staticmethod
    def _stage(blob: Any, index: int, data: Any) -> str:
        import base64

        block = base64.b64encode(f"{uuid.uuid4().hex}{index:08d}".encode()).decode()
        blob.stage_block(block, bytes(data))
        return block

    def read_into(self, key: str, nbytes: int) -> Iterator[memoryview]:
        download = self._container.get_blob_client(self._key(key)).download_blob()
        if int(download.size) != nbytes:
            raise RuntimeError(
                f"store object {key} has {download.size} bytes, expected {nbytes}"
            )
        left = nbytes
        for data in download.chunks():
            left -= len(data)
            yield memoryview(data)
        if left:
            raise RuntimeError(f"store object {key} ended early")


# ---------------------------------------------------------------------------
# Redis
# ---------------------------------------------------------------------------


class _RedisHead(msgspec.Struct, frozen=True, kw_only=True):
    """A Redis object as its key holds it: where its chunks are."""

    size: int
    chunks: int
    id: str
    mtime: float


# Atomically verify all chunks exist, remove their temporary TTL, and commit
# the object head (NX for exclusive, GET for overwrite) in one Redis Lua call.
_REDIS_COMMIT_LUA = """
local head_key = KEYS[1]
local head_val = ARGV[1]
local exclusive = ARGV[2] == "1"
for i = 2, #KEYS do
    if redis.call("EXISTS", KEYS[i]) == 0 then
        for j = 2, #KEYS do redis.call("DEL", KEYS[j]) end
        return {"missing"}
    end
end
if exclusive then
    local existing = redis.call("GET", head_key)
    if existing then
        for j = 2, #KEYS do redis.call("DEL", KEYS[j]) end
        return {"taken", existing}
    end
    for i = 2, #KEYS do redis.call("PERSIST", KEYS[i]) end
    redis.call("SET", head_key, head_val)
    return {"ok", false}
end
local replaced = redis.call("GET", head_key)
for i = 2, #KEYS do redis.call("PERSIST", KEYS[i]) end
redis.call("SET", head_key, head_val)
return {"ok", replaced}
"""


class RedisStore:
    """FsStore's operations on a Redis server under one key prefix. An object's
    bytes are values of at most _REDIS_CHUNK_BYTES under keys of their own
    (Redis holds 512 MB per value); its key holds where they are (its head), set
    once they all are kept for good, so that it appears whole; an exclusive
    write sets it only if it is absent (SET NX), and a retry of a write whose
    answer was lost finds its own head. Chunks of a replaced or deleted object
    expire after _REDIS_RETIRED_TTL_S so readers that already read its head can
    finish. Credentials come from REDIS_USERNAME / REDIS_PASSWORD, not the
    location. Everything lives in the server's memory: size it for the
    snapshots it keeps."""

    def __init__(self, location: str, *, client: Any = None):
        parsed = _parse_location(location, ("redis", "rediss"))
        if not parsed.hostname:
            raise ValueError(
                "a Redis store location names a host: redis://host:port/db/prefix"
            )
        parts = [p for p in parsed.path.split("/") if p]
        db = 0
        if parts and parts[0].isdigit():
            db = int(parts.pop(0))
        if not all(_PART.match(part) for part in parts):
            raise ValueError("not a Redis key prefix this store uses")
        host = parsed.hostname + (f":{parsed.port}" if parsed.port else "")
        self.root = f"{parsed.scheme}://{host}/{db}/{'/'.join(parts)}".rstrip("/")
        self._prefix = "/".join(parts)
        if client is None:
            import redis

            client = redis.Redis(
                host=parsed.hostname,
                port=parsed.port or 6379,
                db=db,
                username=os.environ.get("REDIS_USERNAME") or None,
                password=os.environ.get("REDIS_PASSWORD") or None,
                ssl=parsed.scheme == "rediss",
                socket_timeout=300,
            )
        self._redis = client

    def _key(self, key: str) -> str:
        parts = key.split("/")
        if not key or not all(_PART.match(part) for part in parts):
            raise ValueError(f"not a store key: {key!r}")
        return f"{self._prefix}/{key}" if self._prefix else key

    @staticmethod
    def _index(folder: str, kind: str) -> str:
        """The set of the files ("f") or folders ("d") directly in ``folder``, a
        path of the whole key space: a store above this one reads it too."""
        return f"\x00{kind}:{folder}"

    def _folder(self, prefix: str) -> str:
        if prefix:
            return self._key(prefix)
        return self._prefix

    def _head(self, key: str) -> Optional[_RedisHead]:
        raw = self._redis.get(self._key(key))
        return None if raw is None else msgspec.msgpack.decode(raw, type=_RedisHead)

    def _chunk(self, key: str, head_id: str, index: int) -> str:
        return f"{self._key(key)}#{head_id}#{index}"

    def _retire(self, key: str, head: Optional[_RedisHead]) -> None:
        """Let the chunks of ``head`` expire, after the readers that started on them."""
        if head is None:
            return
        for index in range(head.chunks):
            self._redis.expire(self._chunk(key, head.id, index), _REDIS_RETIRED_TTL_S)

    def read(self, key: str, *, limit: int) -> Optional[bytes]:
        head = self._head(key)
        if head is None:
            return None
        if head.size > limit:
            raise ValueError(f"store key {key!r} has {head.size} bytes, over {limit}")
        out = bytearray()
        for view in self._read_chunks(key, head):
            out += view
        return bytes(out)

    def size(self, key: str) -> Optional[int]:
        head = self._head(key)
        return None if head is None else head.size

    def age(self, key: str) -> Optional[float]:
        head = self._head(key)
        if head is None:
            return None
        used = self._redis.get(self._key(key) + _S3_USED)
        written = max(head.mtime, float(used) if used is not None else 0.0)
        return max(time.time() - written, 0.0)

    def touch(self, key: str) -> None:
        self._redis.set(self._key(key) + _S3_USED, repr(time.time()))

    def list(self, prefix: str, *, directories: bool = False) -> List[str]:
        folder = self._folder(prefix)
        names = self._redis.smembers(self._index(folder, "d" if directories else "f"))
        decoded = [n.decode() if isinstance(n, bytes) else str(n) for n in names]
        if not directories:  # named only while its head is there
            decoded = [
                n
                for n in decoded
                if self._redis.exists(f"{folder}/{n}" if folder else n)
            ]
        return sorted(n for n in decoded if _PART.match(n) and ".tmp." not in n)

    def reap_temporaries(
        self, prefix: str, *, older_than_s: float, dry_run: bool
    ) -> int:
        return 0  # the chunks of an unfinished write expire by themselves

    def delete(self, key: str) -> None:
        name = self._key(key)
        raw = self._redis.getdel(name)
        self._redis.delete(name + _S3_USED)
        if raw is not None:
            self._retire(key, msgspec.msgpack.decode(raw, type=_RedisHead))
        folder, _, leaf = name.rpartition("/")
        self._redis.srem(self._index(folder, "f"), leaf)

    def write(self, key: str, data: bytes, *, exclusive: bool = False) -> bool:
        return self.write_stream(key, [data], exclusive=exclusive)

    def write_stream(
        self, key: str, chunks: Iterable[Any], *, exclusive: bool = False
    ) -> bool:
        name = self._key(key)
        head_id = uuid.uuid4().hex
        written, size, pending = 0, 0, bytearray()

        def put(data: Any) -> None:
            nonlocal written
            self._redis.set(
                self._chunk(key, head_id, written), bytes(data), ex=_REDIS_PENDING_TTL_S
            )
            written += 1

        try:
            for chunk in chunks:
                view = memoryview(chunk).cast("B")
                size += len(view)
                pending += view
                while len(pending) >= _REDIS_CHUNK_BYTES:
                    put(pending[:_REDIS_CHUNK_BYTES])
                    del pending[:_REDIS_CHUNK_BYTES]
            if pending or not written:
                put(pending)
        except BaseException:
            if written:
                self._redis.delete(
                    *[self._chunk(key, head_id, i) for i in range(written)]
                )
            raise
        # Listed from here, but named only once its head is there (list()).
        parts = name.split("/")
        self._redis.sadd(self._index("/".join(parts[:-1]), "f"), parts[-1])
        for depth in range(1, len(parts)):
            self._redis.sadd(
                self._index("/".join(parts[: depth - 1]), "d"), parts[depth - 1]
            )
        # Atomically verify all chunks exist, remove their temporary TTL, and
        # publish the head in a single Lua script so neither orphan non-expiring
        # chunks nor a visible head with expiring chunks can occur on disconnect.
        head = msgspec.msgpack.encode(
            _RedisHead(size=size, chunks=written, id=head_id, mtime=time.time())
        )
        chunk_keys = [self._chunk(key, head_id, i) for i in range(written)]
        res = self._redis.eval(
            _REDIS_COMMIT_LUA,
            1 + len(chunk_keys),
            name,
            *chunk_keys,
            head,
            "1" if exclusive else "0",
        )
        status = res[0].decode() if isinstance(res[0], bytes) else res[0]
        if status == "missing":
            raise RuntimeError(
                f"store object {key}: the server dropped a chunk being written"
            )
        if status == "taken":
            current = msgspec.msgpack.decode(res[1], type=_RedisHead)
            return current.id == head_id
        replaced = res[1]
        if replaced:
            old = msgspec.msgpack.decode(replaced, type=_RedisHead)
            if old.id != head_id:
                self._retire(key, old)
        return True

    def _read_chunks(self, key: str, head: _RedisHead) -> Iterator[memoryview]:
        left = head.size
        for index in range(head.chunks):
            data = self._redis.get(self._chunk(key, head.id, index))
            if data is None:
                raise RuntimeError(f"store object {key} lost a chunk")
            left -= len(data)
            if data:
                yield memoryview(data)
        if left:
            raise RuntimeError(f"store object {key} ended early")

    def read_into(self, key: str, nbytes: int) -> Iterator[memoryview]:
        head = self._head(key)
        if head is None:
            raise RuntimeError(f"store object {key} is absent")
        if head.size != nbytes:
            raise RuntimeError(
                f"store object {key} has {head.size} bytes, expected {nbytes}"
            )
        yield from self._read_chunks(key, head)


# ---------------------------------------------------------------------------
# Google Cloud Storage
# ---------------------------------------------------------------------------


def _gcs_bucket(name: str) -> Any:
    """A bucket of a client from the environment: Application Default
    Credentials, or an emulator at STORAGE_EMULATOR_HOST (no credentials)."""
    from google.cloud import storage

    if os.environ.get("STORAGE_EMULATOR_HOST"):
        from google.auth.credentials import AnonymousCredentials

        client = storage.Client(
            project=os.environ.get("GOOGLE_CLOUD_PROJECT", "local"),
            credentials=AnonymousCredentials(),
        )
    else:
        client = storage.Client()
    return client.bucket(name)


def _gcs_error(error: BaseException) -> int:
    """The HTTP status of a GCS error: an API error's code, or the response of
    a resumable upload's (InvalidResponse)."""
    code = getattr(error, "code", None)
    if isinstance(code, int):
        return code
    return int(getattr(getattr(error, "response", None), "status_code", 0) or 0)


class GcsStore:
    """FsStore's operations on a Google Cloud Storage bucket under one prefix,
    through its JSON API. An object appears whole when its upload completes; an
    exclusive write is a create-only upload (ifGenerationMatch=0), also for a
    resumable one; a read is pinned to the generation it started on."""

    def __init__(self, location: str, *, bucket: Any = None):
        parsed = _parse_location(location, ("gs",))
        if not parsed.hostname:
            raise ValueError("a GCS store location names a bucket: gs://bucket/prefix")
        prefix = parsed.path.strip("/")
        if prefix and not all(_PART.match(part) for part in prefix.split("/")):
            raise ValueError(f"not a GCS prefix this store uses: {prefix!r}")
        self.root = f"gs://{parsed.hostname}/{prefix}".rstrip("/")
        self._prefix = prefix
        self._bucket = _gcs_bucket(parsed.hostname) if bucket is None else bucket

    def _key(self, key: str) -> str:
        parts = key.split("/")
        if not key or not all(_PART.match(part) for part in parts):
            raise ValueError(f"not a store key: {key!r}")
        return f"{self._prefix}/{key}" if self._prefix else key

    def _folder(self, prefix: str) -> str:
        if prefix:
            return self._key(prefix) + "/"
        return f"{self._prefix}/" if self._prefix else ""

    def _get(self, key: str) -> Any:
        return self._bucket.get_blob(self._key(key))  # None if absent

    def read(self, key: str, *, limit: int) -> Optional[bytes]:
        blob = self._get(key)
        if blob is None:
            return None
        if int(blob.size) > limit:
            raise ValueError(f"store key {key!r} has {blob.size} bytes, over {limit}")
        data = blob.download_as_bytes(if_generation_match=blob.generation)
        if len(data) != int(blob.size):
            raise RuntimeError(
                f"store key {key!r}: {len(data)} of its {blob.size} bytes arrived"
            )
        return data

    def size(self, key: str) -> Optional[int]:
        blob = self._get(key)
        return None if blob is None else int(blob.size)

    def age(self, key: str) -> Optional[float]:
        blob = self._get(key)
        if blob is None:
            return None
        written = blob.updated.timestamp()
        used = self._get(key + _S3_USED)
        if used is not None:
            written = max(written, used.updated.timestamp())
        return max(time.time() - written, 0.0)

    def touch(self, key: str) -> None:
        self._bucket.blob(self._key(key + _S3_USED)).upload_from_string(b"")

    def list(self, prefix: str, *, directories: bool = False) -> List[str]:
        folder = self._folder(prefix)
        blobs = self._bucket.client.list_blobs(
            self._bucket, prefix=folder, delimiter="/"
        )
        files = [blob.name[len(folder) :] for blob in blobs]  # pages, then prefixes
        names = (
            [p[len(folder) :].rstrip("/") for p in blobs.prefixes]
            if directories
            else files
        )
        return sorted(
            name
            for name in names
            if name
            and _PART.match(name)
            and ".tmp." not in name
            and not name.endswith(_S3_USED)
        )

    def reap_temporaries(
        self, prefix: str, *, older_than_s: float, dry_run: bool
    ) -> int:
        return 0  # an unfinished resumable upload is never an object; GCS ends it

    def delete(self, key: str) -> None:
        for name in (key, key + _S3_USED):
            try:
                self._bucket.blob(self._key(name)).delete()
            except Exception as e:
                if _gcs_error(e) != 404:
                    raise

    def write(self, key: str, data: bytes, *, exclusive: bool = False) -> bool:
        return self.write_stream(key, [data], exclusive=exclusive)

    def write_stream(
        self, key: str, chunks: Iterable[Any], *, exclusive: bool = False
    ) -> bool:
        blob = self._bucket.blob(self._key(key), chunk_size=_GCS_PART_BYTES)
        condition = {"if_generation_match": 0} if exclusive else {}
        chunks = iter(chunks)
        pending = bytearray()
        try:
            for chunk in chunks:
                pending += memoryview(chunk).cast("B")
                if len(pending) > _GCS_SINGLE_BYTES:
                    break
            else:  # one request: the object appears whole
                blob.upload_from_string(bytes(pending), **condition)
                return True
            # A resumable upload: the object appears when it is finalized.
            total = len(pending)
            with blob.open("wb", ignore_flush=True, **condition) as out:
                out.write(bytes(pending))
                for chunk in chunks:
                    data = memoryview(chunk).cast("B").tobytes()
                    total += len(data)
                    out.write(data)
            # Confirm finalization: BlobWriter.close() may accept a 308 without finishing.
            final = self._get(key)
            if final is None or int(final.size) != total:
                raise RuntimeError(
                    f"GCS resumable upload of {key!r} did not finalize with {total} bytes"
                )
            return True
        except Exception as e:
            # Taken by another writer, if the object is there; a 412 for a
            # policy that refuses the write is raised.
            if exclusive and _gcs_error(e) == 412 and self.size(key) is not None:
                return False
            raise

    def read_into(self, key: str, nbytes: int) -> Iterator[memoryview]:
        blob = self._get(key)
        if blob is None:
            raise RuntimeError(f"store object {key} is absent")
        if int(blob.size) != nbytes:
            raise RuntimeError(
                f"store object {key} has {blob.size} bytes, expected {nbytes}"
            )
        for start in range(0, nbytes, _GCS_PART_BYTES):
            end = min(start + _GCS_PART_BYTES, nbytes) - 1
            data = blob.download_as_bytes(
                start=start, end=end, if_generation_match=blob.generation, checksum=None
            )
            if len(data) != end - start + 1:
                raise RuntimeError(f"store object {key} ended early")
            yield memoryview(data)
