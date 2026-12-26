import hashlib
import os
import platform
import socket
import sys
from array import array
from functools import lru_cache, singledispatch
from typing import Any, Optional


def _cpu_supports_avx2() -> bool:
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            return "avx2" in f.read().lower()
    except OSError:
        return False


@lru_cache(maxsize=1)
def _load_native_hash_module() -> Any:
    if sys.byteorder != "little" or not sys.platform.startswith("linux"):
        raise RuntimeError(
            "HiCache native hash is only supported on little-endian Linux"
        )

    try:
        from sglang.srt.utils.cpp_extension_loader import (
            load_extension_with_recovery,
        )

        abs_path = os.path.dirname(os.path.abspath(__file__))
        extra_cflags = ["-O3", "-std=c++17", "-DNDEBUG"]
        if _cpu_supports_avx2():
            extra_cflags.append("-mavx2")
        # On shared caches with node-local flock, recovery on one host can
        # remove a live torch lock or build directory on another. Scope the
        # extension name (and thus both paths) to the host, keeping the v2 ABI.
        host = hashlib.sha256(socket.gethostname().encode()).hexdigest()[:12]
        return load_extension_with_recovery(
            name=f"hicache_hash_cpp_v2_{host}",
            sources=[f"{abs_path}/hash_binding.cpp"],
            extra_cflags=extra_cflags,
            extra_ldflags=["-lcrypto"],
            with_cuda=False,
        )
    except Exception as exc:
        raise RuntimeError(
            "Failed to build or load the HiCache native hash extension; it needs "
            "OpenSSL headers and libcrypto (e.g. apt-get install libssl-dev)."
        ) from exc


def ensure_native_hash() -> None:
    _load_native_hash_module()


def _native_hash_input(token_ids: Any) -> tuple[array, int, int, bool]:
    raw_token_ids = getattr(token_ids, "raw_token_ids", None)
    raw = (
        raw_token_ids()
        if raw_token_ids is not None
        else getattr(token_ids, "token_ids", token_ids)
    )

    logical_len = len(token_ids)
    is_bigram = getattr(token_ids, "is_bigram", False)

    if isinstance(raw, array) and raw.typecode in ("I", "q", "Q", "L"):
        if is_bigram and logical_len > 0 and len(raw) < logical_len + 1:
            raise ValueError("bigram token buffer is shorter than logical length")
        return raw, logical_len, 2 if is_bigram else 1, is_bigram

    if is_bigram:
        return array("q", raw[: logical_len + 1]), logical_len, 2, is_bigram

    if logical_len == 0:
        return array("I"), logical_len, 1, is_bigram

    first_token = raw[0]
    if isinstance(first_token, tuple):
        unit_width = len(first_token)
        return (
            array("q", (elem for token in raw[:logical_len] for elem in token)),
            logical_len,
            unit_width,
            is_bigram,
        )

    return array("q", raw[:logical_len]), logical_len, 1, is_bigram


@singledispatch
def get_native_hash(
    token_ids: Any, prior_digest: Optional[bytes], page_size: Optional[int] = None
) -> str | list[str]:
    raw, logical_len, unit_width, is_bigram = _native_hash_input(token_ids)
    return _load_native_hash_module().get_hash(
        raw, logical_len, unit_width, is_bigram, prior_digest, page_size
    )


def get_native_media_hash(
    raw, logical_len, is_bigram, boundaries, prior_digest, page_size
):
    return _load_native_hash_module().get_media_hash(
        raw, logical_len, is_bigram, boundaries, prior_digest, page_size
    )
