from __future__ import annotations

import asyncio
import hashlib
import itertools
import logging
import time
import weakref
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

import aiohttp
import fastapi
import msgspec
import torch

from sglang.srt.disaggregation.encoder.effective_mode import (
    EPD_PULL_PROTOCOL_VERSION,
    EPD_SEG_CACHE_KEY,
    EPD_SEG_CACHE_REF_KEY,
    EPD_SEG_MC_CFG_KEY,
    EPD_SEG_OWNER_KEY,
    EPD_SEG_RELEASED_KEY,
    EPD_SEG_WEIGHT_VERSION_KEY,
    canonical_embedding_dtype,
    parse_canonical_embedding_dtype,
    processor_supports_epd_pull_cache,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchTokenizedGenerateReqInput,
    EPDPullStatusReq,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.req import Req
from sglang.srt.mem_cache.storage.mooncake_store.mm_cache_config import (
    resolve_mm_global_cache_reader_ib_device,
)
from sglang.srt.multimodal.cache.identity import parse_content_hash
from sglang.srt.multimodal.modality import Modality

try:
    from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
        get_shm_exchange,
    )
except ImportError:
    get_shm_exchange = None

if TYPE_CHECKING:
    from sglang.srt.disaggregation.encoder.receiver import MMReceiverBase

logger = logging.getLogger(__name__)


def format_mm_cache_key(namespace: str, item_hash: int) -> str:
    """Format a namespace-qualified multimodal embedding cache key."""
    return f"{namespace}:{int(item_hash)}"


# Expire idle client connections before uvicorn's 5s timeout_keep_alive.
ENCODER_HTTP_KEEPALIVE_S = 2.0
EPD_CACHE_WAIT_TIMEOUT_S = 15.0
EPD_PREFETCH_RETRY_INTERVAL_S = 0.015
EPD_MAX_PINNED_RATIO = 0.75
EPD_MAX_PREFETCH_SCAN_REQS = 256

_PULL_STATUS_PENDING = 0
_PULL_STATUS_READY = 1
_PULL_STATUS_TIMEOUT = 2
_PULL_STATUS_L2_MISS = 3
_PULL_STATUS_FAIL = 4
_ENCODE_POST_ATTEMPTS = 5
_MAX_L2_MISS_ATTEMPTS = 2
_SHM_STATUS_PER_WORD = 12
_SHM_EXCHANGE_WIDTH = 32
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


class EPDPullTicketError(ValueError):
    """Base error raised when an encoder pull-cache ticket fails validation."""

    http_status: int = int(HTTPStatus.BAD_GATEWAY)


class StaleWeightVersionTicketError(EPDPullTicketError):
    """Raised when an encoder ticket carries a stale or mismatched weight_version."""

    http_status: int = int(HTTPStatus.SERVICE_UNAVAILABLE)


class MixedWeightVersionTicketError(EPDPullTicketError):
    """Raised when multi-chunk encoder tickets carry mixed weight_version/namespace."""

    http_status: int = int(HTTPStatus.SERVICE_UNAVAILABLE)


class ValidatedEPDPullTicket(msgspec.Struct, frozen=True):
    protocol_version: int
    weight_version: str
    cache_namespace: str
    embedding_dim: int
    embedding_dtype: torch.dtype
    embedding_len: int
    embedding_size: int
    grids: List[List[int]]
    item_hashes: List[int]
    cache_keys: List[str]
    mooncake_store_config: Dict[str, Any]
    store_identity: Tuple[str, str, str, str]
    artifact_keys: Optional[List[Optional[str]]] = None


def normalize_mooncake_store_identity(mc_cfg: Any) -> Tuple[str, str, str, str]:
    """Extract canonical (master_server_address, protocol, metadata_server, tenant_id)."""
    if not isinstance(mc_cfg, dict):
        raise EPDPullTicketError(
            f"Encoder ticket mooncake_store_config must be a dict, got {type(mc_cfg).__name__}"
        )
    master = str(mc_cfg.get("master_server_address") or "").strip()
    if not master:
        raise EPDPullTicketError(
            "Encoder ticket mooncake_store_config missing non-empty master_server_address"
        )
    protocol = str(mc_cfg.get("protocol") or "rdma").strip().lower()
    if not protocol:
        protocol = "rdma"
    metadata_server = str(mc_cfg.get("metadata_server") or "").strip()
    tenant_id = str(mc_cfg.get("tenant_id") or "").strip()
    return (master, protocol, metadata_server, tenant_id)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def validate_epd_pull_ticket(
    ticket: Any,
    *,
    expected_item_count: int,
    spatial_merge_size: int,
    expected_dtype: torch.dtype,
    expected_embedding_dim: Optional[int] = None,
    expected_weight_version: Optional[str] = None,
    reference_weight_version: Optional[str] = None,
    reference_cache_namespace: Optional[str] = None,
    reference_store_identity: Optional[Tuple[str, str, str, str]] = None,
) -> ValidatedEPDPullTicket:
    """Validate an encoder cache_only /encode ticket against protocol, version,
    dtype, dim, grid/token/byte counts, item hex digests, and store identity."""
    if not isinstance(ticket, dict):
        raise EPDPullTicketError(
            f"Encoder /encode ticket must be a JSON object, got {type(ticket).__name__}"
        )

    proto = ticket.get("protocol_version")
    if not _is_strict_int(proto) or proto != EPD_PULL_PROTOCOL_VERSION:
        raise EPDPullTicketError(
            f"Unsupported EPD pull ticket protocol_version={proto!r}; "
            f"expected {EPD_PULL_PROTOCOL_VERSION}"
        )

    wv = ticket.get("weight_version")
    if not isinstance(wv, str) or not wv.strip():
        raise EPDPullTicketError(f"Encoder ticket missing valid weight_version: {wv!r}")
    ns = ticket.get("cache_namespace")
    if not isinstance(ns, str) or not ns.strip() or ":" in ns:
        raise EPDPullTicketError(f"Encoder ticket has invalid cache_namespace: {ns!r}")

    if expected_weight_version is not None and wv != str(expected_weight_version):
        raise StaleWeightVersionTicketError(
            f"Encoder ticket weight_version={wv!r} does not match expected "
            f"active weight_version={str(expected_weight_version)!r}"
        )
    if reference_weight_version is not None and wv != reference_weight_version:
        raise MixedWeightVersionTicketError(
            f"Mixed weight_version across encoder chunks: "
            f"{reference_weight_version!r} vs {wv!r}"
        )
    if reference_cache_namespace is not None and ns != reference_cache_namespace:
        raise MixedWeightVersionTicketError(
            f"Mixed cache_namespace across encoder chunks: "
            f"{reference_cache_namespace!r} vs {ns!r}"
        )

    raw_dtype_str = ticket.get("embedding_dtype")
    try:
        ticket_dtype = parse_canonical_embedding_dtype(raw_dtype_str)
    except ValueError as exc:
        raise EPDPullTicketError(str(exc)) from exc
    if ticket_dtype != expected_dtype:
        raise EPDPullTicketError(
            f"Encoder ticket embedding_dtype={raw_dtype_str!r} does not match "
            f"local pool dtype={canonical_embedding_dtype(expected_dtype)!r}"
        )

    dim = ticket.get("embedding_dim")
    if not _is_strict_int(dim) or dim <= 0:
        raise EPDPullTicketError(f"Encoder ticket has invalid embedding_dim={dim!r}")
    if expected_embedding_dim is not None and dim != int(expected_embedding_dim):
        raise EPDPullTicketError(
            f"Encoder ticket embedding_dim={dim} does not match local vision "
            f"embedding_dim={int(expected_embedding_dim)}"
        )

    if expected_item_count <= 0:
        raise EPDPullTicketError(
            f"expected_item_count must be positive, got {expected_item_count}"
        )
    raw_grids = ticket.get("grid_dim")
    raw_hex = ticket.get("item_hashes_hex")
    if not isinstance(raw_grids, list) or not isinstance(raw_hex, list):
        raise EPDPullTicketError(
            "Encoder ticket grid_dim and item_hashes_hex must be lists"
        )
    if len(raw_grids) != expected_item_count or len(raw_hex) != expected_item_count:
        raise EPDPullTicketError(
            f"Encoder ticket item count mismatch: got {len(raw_grids)} grids and "
            f"{len(raw_hex)} hashes, expected {expected_item_count}"
        )

    merge = int(spatial_merge_size)
    if merge <= 0:
        raise EPDPullTicketError(f"Invalid spatial_merge_size={spatial_merge_size!r}")
    merge_sq = merge * merge
    grids: List[List[int]] = []
    expected_tokens = 0
    for idx, g in enumerate(raw_grids):
        if not isinstance(g, (list, tuple)) or len(g) != 3:
            raise EPDPullTicketError(
                f"Encoder ticket grid_dim[{idx}] must have 3 dimensions, got {g!r}"
            )
        if not all(_is_strict_int(x) and x > 0 for x in g):
            raise EPDPullTicketError(
                f"Encoder ticket grid_dim[{idx}] must contain positive ints, got {g!r}"
            )
        t, h, w = int(g[0]), int(g[1]), int(g[2])
        prod = t * h * w
        if prod % merge_sq != 0 or prod // merge_sq <= 0:
            raise EPDPullTicketError(
                f"Encoder ticket grid_dim[{idx}]={g!r} is not divisible by "
                f"spatial_merge_size^2={merge_sq}"
            )
        grids.append([t, h, w])
        expected_tokens += prod // merge_sq

    elem_size = torch.empty((), dtype=ticket_dtype).element_size()
    expected_bytes = expected_tokens * dim * elem_size
    emb_len = ticket.get("embedding_len")
    emb_size = ticket.get("embedding_size")
    if not _is_strict_int(emb_len) or emb_len != expected_tokens:
        raise EPDPullTicketError(
            f"Encoder ticket embedding_len={emb_len!r} does not match "
            f"grid-derived token count {expected_tokens}"
        )
    if not _is_strict_int(emb_size) or emb_size != expected_bytes:
        raise EPDPullTicketError(
            f"Encoder ticket embedding_size={emb_size!r} does not match "
            f"expected byte count {expected_bytes} ({expected_tokens} * {dim} * {elem_size})"
        )

    item_hashes: List[int] = []
    cache_keys: List[str] = []
    for idx, h_hex in enumerate(raw_hex):
        if (
            not isinstance(h_hex, str)
            or not h_hex
            or any(c not in _HEX_DIGITS for c in h_hex)
        ):
            raise EPDPullTicketError(
                f"Encoder ticket item_hashes_hex[{idx}] is not a valid hex digest: {h_hex!r}"
            )
        h_int = int(h_hex, 16)
        item_hashes.append(h_int)
        cache_keys.append(format_mm_cache_key(ns, h_int))

    raw_ak = ticket.get("artifact_keys")
    validated_aks: Optional[List[Optional[str]]] = None
    if raw_ak is not None:
        if not isinstance(raw_ak, list) or len(raw_ak) != expected_item_count:
            raise EPDPullTicketError(
                "Encoder ticket artifact_keys must be a list aligned with grid_dim"
            )
        validated_aks = []
        for idx, ak in enumerate(raw_ak):
            if ak is None:
                validated_aks.append(None)
            elif isinstance(ak, str) and parse_content_hash(ak) is not None:
                validated_aks.append(parse_content_hash(ak))
            else:
                raise EPDPullTicketError(
                    f"Encoder ticket artifact_keys[{idx}] is invalid: {ak!r}"
                )

    raw_mc_cfg = ticket.get("mooncake_store_config")
    store_id = normalize_mooncake_store_identity(raw_mc_cfg)
    if reference_store_identity is not None and store_id != reference_store_identity:
        raise EPDPullTicketError(
            f"Inconsistent Mooncake store identity across encoder chunks: "
            f"{reference_store_identity} vs {store_id}"
        )

    return ValidatedEPDPullTicket(
        protocol_version=proto,
        weight_version=wv,
        cache_namespace=ns,
        embedding_dim=dim,
        embedding_dtype=ticket_dtype,
        embedding_len=emb_len,
        embedding_size=emb_size,
        grids=grids,
        item_hashes=item_hashes,
        cache_keys=cache_keys,
        mooncake_store_config=dict(raw_mc_cfg),
        store_identity=store_id,
        artifact_keys=validated_aks,
    )


def _epd_hash_mod(key: str, mod: int) -> int:
    if mod <= 1:
        return 0
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") % mod


def _assign_epd_segment_owners(cache_keys: List[str], seg_world: int) -> List[int]:
    """Assign deterministic TP segment owners from image cache_keys.

    Seeding by cache_keys[0] (instead of rid) gives single-image requests
    cross-request TP rank affinity and keeps historical image owners invariant
    across multi-turn prefixes, while balancing distinct images in a request
    evenly across [0, seg_world) and deduplicating repeated keys.
    """
    if not cache_keys or seg_world <= 1:
        return [0] * len(cache_keys)
    base_off = _epd_hash_mod(cache_keys[0], seg_world)
    key_to_owner: Dict[str, int] = {}
    owners: List[int] = []
    for ck in cache_keys:
        owner = key_to_owner.get(ck)
        if owner is None:
            owner = (base_off + len(key_to_owner)) % seg_world
            key_to_owner[ck] = owner
        owners.append(owner)
    return owners


async def _post_encode_with_retry(
    session, encoder_url: str, payload: dict, rid: str, who: str
):
    last_exc = None
    for attempt in range(_ENCODE_POST_ATTEMPTS):
        try:
            resp = await session.post(f"{encoder_url}/encode", json=payload)
        except (aiohttp.ClientConnectionError, asyncio.TimeoutError) as e:
            last_exc = e
            logger.warning(
                "%s /encode to %s failed for %s (attempt %d/%d): %r",
                who,
                encoder_url,
                rid,
                attempt + 1,
                _ENCODE_POST_ATTEMPTS,
                e,
            )
            if attempt + 1 < _ENCODE_POST_ATTEMPTS:
                await asyncio.sleep(0.2 * 2**attempt)
            continue
        if (
            resp.status == HTTPStatus.SERVICE_UNAVAILABLE
            and attempt + 1 < _ENCODE_POST_ATTEMPTS
        ):
            async with resp:
                body = await resp.text()
            logger.warning(
                "%s /encode to %s got 503 for %s (attempt %d/%d): %s",
                who,
                encoder_url,
                rid,
                attempt + 1,
                _ENCODE_POST_ATTEMPTS,
                body[:200],
            )
            await asyncio.sleep(0.2 * 2**attempt)
            continue
        return resp
    return last_exc


def _processor_supports_epd_pull_cache(mm_processor) -> bool:
    return processor_supports_epd_pull_cache(mm_processor)


def _infer_vision_embedding_dim(hf_config, model_config=None) -> int:
    thinker_cfg = getattr(hf_config, "thinker_config", None)
    vision_cfg = getattr(thinker_cfg, "vision_config", None) or getattr(
        hf_config, "vision_config", None
    )
    if vision_cfg is not None:
        out_hs = getattr(vision_cfg, "out_hidden_size", None)
        if out_hs is not None and int(out_hs) > 0:
            ds = getattr(vision_cfg, "deepstack_visual_indexes", None)
            return int(
                out_hs * (1 + len(ds))
                if isinstance(ds, (list, tuple)) and ds
                else out_hs
            )
        proj_dim = getattr(vision_cfg, "projection_dim", None)
        if proj_dim is not None and int(proj_dim) > 0:
            return int(proj_dim)

    if model_config is not None:
        mc_dim = getattr(model_config, "hidden_size", None)
        if mc_dim is not None and int(mc_dim) > 0:
            return int(mc_dim)

    text_cfg = getattr(hf_config, "text_config", None) or getattr(
        thinker_cfg, "text_config", None
    )
    default_dim = int(
        getattr(hf_config, "hidden_size", 0) or getattr(text_cfg, "hidden_size", 0) or 0
    )
    if default_dim <= 0 and hf_config is not None:
        try:
            from sglang.srt.utils.hf_transformers_utils import get_hf_text_config

            default_dim = int(
                getattr(get_hf_text_config(hf_config), "hidden_size", 0) or 0
            )
        except Exception:
            pass
    if default_dim <= 0:
        raise ValueError(
            f"Cannot infer positive vision embedding dim from {type(hf_config).__name__}"
        )
    return default_dim


def _try_infer_expected_embedding_dim(receiver: MMReceiverBase) -> Optional[int]:
    if receiver.expected_embedding_dim is not None:
        return int(receiver.expected_embedding_dim)
    hf_cfg = receiver.hf_config
    model_cfg = (
        receiver.scheduler.model_config if receiver.scheduler is not None else None
    )
    if hf_cfg is None and model_cfg is None:
        return None
    try:
        return _infer_vision_embedding_dim(hf_cfg, model_config=model_cfg)
    except ValueError:
        return None


def _fast_media_affinity_key(mm_entry: dict) -> bytes:
    """Extract an O(1) deterministic sample key for L1-affinity encoder routing."""
    ch = mm_entry.get("content_hash")
    if ch is not None:
        return f"ch:{ch}".encode("utf-8")
    raw = mm_entry.get("url")
    if isinstance(raw, str):
        n = len(raw)
        if n <= 384:
            return raw.encode("utf-8", errors="ignore")
        mid = n // 2
        return (
            f"{n}:".encode("ascii")
            + raw[:128].encode("utf-8", errors="ignore")
            + raw[mid - 64 : mid + 64].encode("utf-8", errors="ignore")
            + raw[-128:].encode("utf-8", errors="ignore")
        )
    if isinstance(raw, (bytes, bytearray, memoryview)):
        b = bytes(raw) if not isinstance(raw, (bytes, bytearray)) else raw
        n = len(b)
        if n <= 384:
            return bytes(b)
        mid = n // 2
        return (
            f"{n}:".encode("ascii")
            + bytes(b[:128])
            + bytes(b[mid - 64 : mid + 64])
            + bytes(b[-128:])
        )
    return repr(raw).encode("utf-8", errors="ignore")


def _affinity_encoder_index(mm_entry: dict, num_encoders: int) -> int:
    if num_encoders <= 1:
        return 0
    digest = hashlib.blake2b(_fast_media_affinity_key(mm_entry), digest_size=4).digest()
    return int.from_bytes(digest, "little") % num_encoders


def _split_preencode_blocks(
    num_imgs: int, num_encoders: int, chunk_images: int
) -> List[Tuple[int, int]]:
    """Slice images into fixed-size prefix blocks of `chunk_images`.

    Fixed prefix blocks [0:B], [B:2B], ... keep block boundaries stable as
    multi-turn conversations append new images and bound per-request HTTP fanout
    across encoders.
    """
    chunk_images = max(1, int(chunk_images))
    if num_encoders <= 1 or num_imgs <= chunk_images:
        return [(0, num_imgs)]
    if num_imgs <= chunk_images * num_encoders:
        return [
            (s, min(chunk_images, num_imgs - s))
            for s in range(0, num_imgs, chunk_images)
        ]
    base, rem = divmod(num_imgs, num_encoders)
    sizes = [base + (1 if p < rem else 0) for p in range(num_encoders)]
    starts = list(itertools.accumulate([0] + sizes[:-1]))
    return list(zip(starts, sizes))


class _EPDEncoderLoadRouter:
    """Least-inflight-images router with first-image hash tie-breaking when idle/tied."""

    def __init__(self, urls: Tuple[str, ...]):
        self.urls = urls
        self.inflight_imgs: List[int] = [0] * len(urls)

    def acquire(
        self,
        primary_idx: int,
        img_count: int,
        used_idxs: set[int],
    ) -> int:
        n = len(self.urls)
        candidates = [i for i in range(n) if i not in used_idxs] or list(range(n))
        chosen = min(
            candidates,
            key=lambda i: (self.inflight_imgs[i], (i - primary_idx) % n),
        )
        used_idxs.add(chosen)
        self.inflight_imgs[chosen] += img_count
        return chosen

    def release(self, idx: int, img_count: int) -> None:
        self.inflight_imgs[idx] = max(0, self.inflight_imgs[idx] - img_count)


def _get_or_create_encoder_router(
    receiver: MMReceiverBase, encode_urls: List[str]
) -> _EPDEncoderLoadRouter:
    url_tuple = tuple(encode_urls)
    router = receiver._epd_encoder_router
    if router is None or router.urls != url_tuple:
        router = _EPDEncoderLoadRouter(url_tuple)
        receiver._epd_encoder_router = router
    return router


async def preencode_pull_cache_mooncake(
    receiver: MMReceiverBase,
    obj,
    mm_processor,
    prompt,
    encoder_media_item_fn,
    *,
    mm_data_all: Optional[List[Dict]] = None,
    expected_weight_version: Optional[str] = None,
    max_req_input_len: Optional[int] = None,
):
    """Pre-encode image requests in TokenizerWorker via stateless /encode (cache_only)
    and build lightweight MultimodalProcessorOutput (embeddings=None) once."""
    if mm_data_all is None:
        mm_data_all = receiver._extract_url_data(obj)
    if not mm_data_all:
        return None
    if any(d.get("modality") != Modality.IMAGE for d in mm_data_all):
        raise fastapi.HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Mooncake EPD pull-cache currently supports image modality only.",
        )
    if not processor_supports_epd_pull_cache(mm_processor):
        raise fastapi.HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail=(
                f"Multimodal processor {type(mm_processor).__name__} does not "
                "support EPD pull-cache."
            ),
        )
    encode_urls = obj.encoder_urls or list(receiver.encode_urls)
    if not encode_urls:
        return None

    num_imgs = len(mm_data_all)
    num_encoders = len(encode_urls)
    chunk_images = max(1, int(envs.SGLANG_EPD_PREENCODE_CHUNK_IMAGES.get()))
    blocks = _split_preencode_blocks(num_imgs, num_encoders, chunk_images)
    num_enc_parts = len(blocks)
    enc_sizes = [cnt for _, cnt in blocks]
    router = _get_or_create_encoder_router(receiver, encode_urls)

    loop = asyncio.get_running_loop()
    sess = receiver._preencode_http_session
    sess_loop = receiver._preencode_http_loop
    if sess is None or sess.closed or sess_loop is not loop:
        sess = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=envs.SGLANG_ENCODER_HTTP_TIMEOUT.get()),
            connector=aiohttp.TCPConnector(
                limit=256, keepalive_timeout=ENCODER_HTTP_KEEPALIVE_S
            ),
        )
        receiver._preencode_http_session = sess
        receiver._preencode_http_loop = loop

    used_idxs: set[int] = set()
    part_specs: List[Tuple[int, int, int, int]] = [
        (p, start, count, _affinity_encoder_index(mm_data_all[start], num_encoders))
        for p, (start, count) in enumerate(blocks)
    ]

    async def _post_one_part(session, spec: Tuple[int, int, int, int]):
        p, start, count, primary_idx = spec
        enc_idx: Optional[int] = None
        try:
            enc_idx = router.acquire(primary_idx, count, used_idxs)
            encoder_url = encode_urls[enc_idx]
            part_req_id = f"{obj.rid}_local_part_{p}"
            payload = {
                "mm_items": [
                    encoder_media_item_fn(d) for d in mm_data_all[start : start + count]
                ],
                "num_parts": 1,
                "part_idx": 0,
                "req_id": part_req_id,
                "modality": Modality.IMAGE.name,
                "prefill_host": receiver.host,
                "embedding_port": 0,
                "receive_count": 1,
                "cache_only": True,
            }
            resp = await _post_encode_with_retry(
                session, encoder_url, payload, obj.rid, "Tokenizer"
            )
            if isinstance(resp, BaseException):
                raise fastapi.HTTPException(
                    status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                    detail=(
                        f"Encoder /encode unreachable at {encoder_url} "
                        f"for {obj.rid} (part {p}): {resp!r}"
                    ),
                )
            async with resp:
                if resp.status != 200:
                    try:
                        err = await resp.json()
                        msg = err.get("message", f"HTTP {resp.status}")
                    except Exception:
                        msg = await resp.text()
                    raise fastapi.HTTPException(
                        status_code=int(resp.status),
                        detail=(
                            f"Encoder /encode error {resp.status} "
                            f"for {obj.rid} (part {p}): {msg}"
                        ),
                    )
                rj = await resp.json()
            return p, rj
        finally:
            if enc_idx is not None:
                router.release(enc_idx, count)

    part_outs = await asyncio.gather(
        *(_post_one_part(sess, spec) for spec in part_specs)
    )
    by_p = {p: rj for p, rj in part_outs}

    expected_dtype = receiver.dtype or torch.bfloat16
    expected_dim = _try_infer_expected_embedding_dim(receiver)
    eff_expected_wv = (
        expected_weight_version
        if expected_weight_version is not None
        else receiver.expected_weight_version
    )
    merge_size = int(mm_processor.spatial_merge_size)

    grids: List[List[int]] = []
    item_hashes: List[int] = []
    cache_keys: List[str] = []
    artifact_keys: List[Optional[str]] = []
    hidden = 0
    mc_store_cfg: Optional[Dict[str, Any]] = None
    ref_wv: Optional[str] = None
    ref_ns: Optional[str] = None
    ref_store_id: Optional[Tuple[str, str, str, str]] = None

    for p in range(num_enc_parts):
        rj = by_p[p]
        count = enc_sizes[p]
        try:
            validated = validate_epd_pull_ticket(
                rj,
                expected_item_count=count,
                spatial_merge_size=merge_size,
                expected_dtype=expected_dtype,
                expected_embedding_dim=expected_dim,
                expected_weight_version=eff_expected_wv,
                reference_weight_version=ref_wv,
                reference_cache_namespace=ref_ns,
                reference_store_identity=ref_store_id,
            )
        except EPDPullTicketError as exc:
            raise fastapi.HTTPException(
                status_code=exc.http_status,
                detail=f"Invalid encoder /encode ticket for {obj.rid} (part {p}): {exc}",
            ) from exc

        if ref_wv is None:
            ref_wv = validated.weight_version
            ref_ns = validated.cache_namespace
            ref_store_id = validated.store_identity
            hidden = validated.embedding_dim
            mc_store_cfg = validated.mooncake_store_config
        elif validated.embedding_dim != hidden:
            raise fastapi.HTTPException(
                status_code=HTTPStatus.BAD_GATEWAY,
                detail=(
                    f"Inconsistent embedding_dim across encoder chunks for {obj.rid}: "
                    f"{hidden} vs {validated.embedding_dim}"
                ),
            )
        grids.extend(validated.grids)
        item_hashes.extend(validated.item_hashes)
        cache_keys.extend(validated.cache_keys)
        if validated.artifact_keys is not None:
            artifact_keys.extend(validated.artifact_keys)
        else:
            artifact_keys.extend([None] * count)

    seg_world = max(int(receiver.tp_size or 1), 1)
    owners = _assign_epd_segment_owners(cache_keys, seg_world)
    extra_build_kwargs: Dict[str, Any] = {}
    if any(ak is not None for ak in artifact_keys):
        extra_build_kwargs["artifact_keys"] = artifact_keys
    if max_req_input_len is not None:
        extra_build_kwargs["max_req_input_len"] = max_req_input_len

    return mm_processor.build_epd_image_output(
        prompt,
        torch.tensor(grids, dtype=torch.long).reshape(-1, 3),
        item_hashes,
        embeddings=None,
        owners=owners,
        hidden_size=hidden,
        dtype=expected_dtype,
        cache_keys=cache_keys,
        mooncake_store_config=mc_store_cfg,
        weight_version=ref_wv,
        as_array=True,
        build_padded_ids=False,
        **extra_build_kwargs,
    )


def _pack_pull_statuses(statuses: List[int]) -> List[int]:
    out: List[int] = []
    for base in range(0, len(statuses), _SHM_STATUS_PER_WORD):
        word = 0
        for shift, val in enumerate(statuses[base : base + _SHM_STATUS_PER_WORD]):
            word |= (int(val) & 0x7) << (shift * 3)
        out.append(word)
    return out


def _unpack_pull_statuses(words: List[int], count: int) -> List[int]:
    out: List[int] = []
    for word in words:
        w = int(word)
        for _ in range(min(_SHM_STATUS_PER_WORD, count - len(out))):
            out.append(w & 0x7)
            w >>= 3
        if len(out) >= count:
            break
    return out


def _merge_pull_status_col(col: List[int]) -> Tuple[int, bool]:
    """Associatively merge per-rank pull statuses across a shard group.

    Returns ``(merged_status, partial_fail)`` where ``partial_fail`` is True
    when at least one rank failed and at least one rank did not fail.
    Precedence: FAIL > L2_MISS > TIMEOUT > PENDING; READY requires all READY.
    """
    s_min, s_max = min(col), max(col)
    if s_max == _PULL_STATUS_FAIL:
        return _PULL_STATUS_FAIL, s_min != _PULL_STATUS_FAIL
    if s_max == _PULL_STATUS_L2_MISS:
        return _PULL_STATUS_L2_MISS, False
    if s_max == _PULL_STATUS_TIMEOUT:
        return _PULL_STATUS_TIMEOUT, False
    if s_min == _PULL_STATUS_READY and s_max == _PULL_STATUS_READY:
        return _PULL_STATUS_READY, False
    return _PULL_STATUS_PENDING, False


def _sync_pull_statuses_in_group(
    statuses: List[int],
    cpu_group,
    world: int,
    shm_kind: str,
) -> Tuple[List[int], List[bool]]:
    n_wreqs = len(statuses)
    if world <= 1 or cpu_group is None:
        return list(statuses), [False] * n_wreqs
    n_words = (n_wreqs + _SHM_STATUS_PER_WORD - 1) // _SHM_STATUS_PER_WORD
    exchange = (
        get_shm_exchange(cpu_group, shm_kind, width=_SHM_EXCHANGE_WIDTH)
        if get_shm_exchange is not None and n_words <= _SHM_EXCHANGE_WIDTH
        else None
    )
    if exchange is not None:
        packed_rows = exchange.allgather(_pack_pull_statuses(statuses))
        rows = [_unpack_pull_statuses(prow, n_wreqs) for prow in packed_rows]
    else:
        buf = torch.tensor(statuses, dtype=torch.int64, device="cpu")
        outs = [torch.empty_like(buf) for _ in range(world)]
        torch.distributed.all_gather(outs, buf, group=cpu_group)
        rows = [o.tolist() for o in outs]
    merged: List[int] = []
    partial_fails: List[bool] = []
    for k in range(n_wreqs):
        st, pfail = _merge_pull_status_col([rows[r][k] for r in range(len(rows))])
        merged.append(st)
        partial_fails.append(pfail)
    return merged, partial_fails


class _UnpickledPinSentinel:
    __slots__ = ()


class _PagedCacheEmbeddingRef:
    """Zero-copy slice reader over CPU pinned EmbeddingCacheController pages."""

    __slots__ = ("cache", "cache_key")

    def __init__(self, cache, cache_key: str):
        self.cache = cache
        self.cache_key = cache_key

    def __reduce__(self):
        return (type(None), ())

    def copy_rows_to_gpu(
        self, row_lo: int, row_hi: int, dst: torch.Tensor, dst_pos: int
    ) -> None:
        self.cache.copy_entry_rows_to_gpu(
            self.cache_key, row_lo, row_hi, dst, dst_pos, modality=Modality.IMAGE
        )


class _CachePinHolder:
    __slots__ = ("last_use", "fin", "__weakref__")

    def __reduce__(self):
        return (_UnpickledPinSentinel, ())


def _release_cache_pins(pull_mgr, hashes: tuple, last_use: list) -> None:
    ev = last_use[0]
    if ev is None or bool(ev.query()):
        pull_mgr.unpin_hashes(hashes)
    else:
        pull_mgr.defer_unpin(ev, hashes)


class _EPDPullCacheManager:
    """Manages PP0 per-rank CPU pinned EmbeddingCacheController & L2 pulls."""

    def __init__(
        self,
        *,
        hf_config,
        dtype: torch.dtype,
        tp_rank: int,
        gpu_id: int,
        host: str,
        server_args=None,
        model_config=None,
        cache_controller=None,
    ):
        from sglang.srt.mem_cache.embedding_cache_controller import (
            EmbeddingCacheController,
        )

        self.tp_rank = tp_rank
        self.gpu_id = gpu_id
        self.host = host
        self.server_args = server_args
        self.max_pinned_ratio = EPD_MAX_PINNED_RATIO
        self._deferred_unpins: list = []
        self._pending_discard_joiner: Optional[Callable[[], None]] = None
        self._attached_store_identity: Optional[Tuple[str, str, str, str]] = None

        if cache_controller is not None:
            self.cache = cache_controller
            existing = cache_controller.embedding_store
            if existing is not None and hasattr(existing, "export_client_config"):
                exported = existing.export_client_config()
                if exported:
                    self._attached_store_identity = normalize_mooncake_store_identity(
                        exported
                    )
            return

        vis_dim = _infer_vision_embedding_dim(hf_config, model_config=model_config)
        pool_gb = float(envs.SGLANG_EPD_CPU_CACHE_POOL_SIZE_GB.get())
        self.cache = EmbeddingCacheController(
            tp_rank=tp_rank,
            tp_size=1,
            embedding_store=None,
            max_pool_size_gb=pool_gb,
            hidden_dims={Modality.IMAGE: vis_dim},
            all_rank_get=False,
            max_eviction_batch=100000,
            dtype=dtype,
        )

    @property
    def pinned_pages(self) -> int:
        return self.cache.pinned_pages

    @property
    def memory_released(self) -> bool:
        return bool(self.cache.memory_released)

    def _create_mooncake_store(self, ticket_mc_cfg: Optional[dict]):
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_embedding_store import (
            MooncakeEmbeddingStore,
        )

        cfg: Dict[str, object] = dict(ticket_mc_cfg or {})
        cfg["global_segment_size"] = 0
        cfg["enable_ssd_offload"] = False
        cfg["standalone_storage"] = False
        cfg["check_server"] = False
        proto = str(cfg.get("protocol") or "rdma").strip().lower()
        if proto != "rdma":
            cfg["device_name"] = ""
        else:
            dev = resolve_mm_global_cache_reader_ib_device(
                self.server_args, gpu_id=self.gpu_id
            )
            if dev:
                cfg["device_name"] = dev
        if self.host and self.host != "localhost":
            cfg.setdefault("local_hostname", self.host)
        return MooncakeEmbeddingStore(storage_config=cfg, require_memcpy_disabled=False)

    def ensure_store(self, ticket_mc_cfg: Optional[dict]) -> None:
        if self.memory_released:
            self.resume_memory_occupation()
        if not ticket_mc_cfg:
            raise RuntimeError(
                "PP0 EPD pull-cache requires encoder mooncake_store_config in request metadata"
            )
        incoming_identity = normalize_mooncake_store_identity(ticket_mc_cfg)
        existing_store = self.cache.embedding_store
        if existing_store is not None:
            attached_identity = self._attached_store_identity
            if attached_identity is None and hasattr(
                existing_store, "export_client_config"
            ):
                exported = existing_store.export_client_config()
                if exported:
                    attached_identity = normalize_mooncake_store_identity(exported)
                    self._attached_store_identity = attached_identity
            if attached_identity is not None and incoming_identity != attached_identity:
                raise RuntimeError(
                    "Encoder ticket Mooncake store identity "
                    f"{incoming_identity} does not match already-attached PP0 store "
                    f"{attached_identity}"
                )
            if attached_identity is None:
                self._attached_store_identity = incoming_identity
            return
        store = self._create_mooncake_store(ticket_mc_cfg)
        self.cache.attach_embedding_store(store)
        self._attached_store_identity = incoming_identity

    def defer_unpin(self, event, hashes: tuple) -> None:
        self._deferred_unpins.append((event, hashes))

    def drain_deferred_unpins(self) -> None:
        if not self._deferred_unpins:
            return
        still_pending = []
        for ev, hashes in self._deferred_unpins:
            if bool(ev.query()):
                self.unpin_hashes(hashes)
            else:
                still_pending.append((ev, hashes))
        self._deferred_unpins = still_pending

    def pool_budget_pages(self) -> int:
        return self.cache.pool_budget_pages(self.max_pinned_ratio, Modality.IMAGE)

    def step_active_prefetch(
        self,
        op_id: str,
        hashes: List[str],
        token_counts: List[int],
        now: float,
        last_ts: float,
        retry_interval_s: float,
        l2_miss_count: int = 0,
    ) -> Tuple[bool, float, int]:
        return self.cache.step_active_prefetch(
            op_id,
            hashes,
            token_counts,
            now,
            last_ts,
            retry_interval_s,
            _MAX_L2_MISS_ATTEMPTS,
            l2_miss_count=l2_miss_count,
            modality=Modality.IMAGE,
        )

    def unpin_hashes(self, hashes) -> None:
        self.cache.unpin_read_keys(hashes)

    def _drain_all_unpins(self) -> bool:
        if self._deferred_unpins:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.drain_deferred_unpins()
        return not self._deferred_unpins

    def is_idle(self) -> bool:
        """Non-blocking check whether all H2D unpins and cache IO/pins have drained."""
        self.drain_deferred_unpins()
        if self._deferred_unpins:
            return False
        return bool(self.cache.is_idle_for_memory_release())

    def drain(self, timeout_s: float = 5.0) -> bool:
        """Synchronize deferred H2D unpins and wait up to timeout_s for IO to settle."""
        if not self._drain_all_unpins():
            return False
        if self.cache.storage_io_pending() > 0:
            deadline = time.monotonic() + max(0.0, timeout_s)
            while self.cache.storage_io_pending() > 0 and time.monotonic() < deadline:
                time.sleep(0.002)
        return self.is_idle()

    def set_pending_discard_joiner(self, joiner: Optional[Callable[[], None]]) -> None:
        self._pending_discard_joiner = joiner

    def _join_pending_discard(self) -> None:
        joiner = self._pending_discard_joiner
        if joiner is not None:
            self._pending_discard_joiner = None
            joiner()

    def close(self) -> None:
        try:
            self._drain_all_unpins()
        except Exception:
            pass
        self._deferred_unpins.clear()
        self._join_pending_discard()
        self.cache.close()

    def release_memory_occupation(self, discard: bool = True) -> bool:
        if not self._drain_all_unpins():
            return False
        return bool(self.cache.release_memory_occupation(discard=discard))

    def discard_released_memory(self) -> bool:
        return bool(self.cache.discard_released_memory())

    def resume_memory_occupation(self) -> None:
        self._join_pending_discard()
        self.cache.resume_memory_occupation()


class _PullWaitingRequest:
    """Lightweight PP0 waiting state for in-queue segmented Mooncake L2 pull."""

    def __init__(
        self,
        req: Req,
        *,
        seg_rank: int,
        seg_world: int,
        pull_mgr: Optional[_EPDPullCacheManager],
        fail_status_val: int = 2,
        pending_status_val: int = 0,
        expected_weight_version: Optional[str] = None,
    ):
        self.rid = req.rid
        self.req = req
        self.start_time = time.monotonic()
        self.fetch_accum_s = 0.0
        self.fetch_resumed_at: Optional[float] = None
        self.l2_miss_count = 0
        self.status = pending_status_val
        self._fail_status_val = fail_status_val
        self.error_msg: Optional[str] = None
        self.error_code = None
        self.waiting_reserved = False
        self.last_prefetch_ts = -1e9
        self.prefetch_op_id = f"{req.rid}_pull"
        self.my_unique_cache_keys: List[str] = []
        self.my_unique_token_counts: List[int] = []
        self.mooncake_store_config: Optional[dict] = None
        self._seg_rank = seg_rank
        self._pull_mgr = pull_mgr

        try:
            mm_inputs = req.multimodal_inputs
            mm_items = mm_inputs.mm_items if mm_inputs is not None else None
            if not mm_items:
                raise ValueError(
                    f"EPD pull-cache expected pre-built multimodal_inputs on {self.rid}"
                )
            seen = {}
            active_item_seen = False
            seen_weight_version: Optional[str] = None
            for idx, item in enumerate(mm_items):
                msd = item.model_specific_data
                if not isinstance(msd, dict):
                    raise ValueError(
                        f"Missing EPD segment metadata on item {idx} of {self.rid}"
                    )
                if msd.get(EPD_SEG_RELEASED_KEY) or item.session_mm_released:
                    continue
                if EPD_SEG_OWNER_KEY not in msd:
                    raise ValueError(
                        f"Missing EPD segment owner on item {idx} of {self.rid}"
                    )
                active_item_seen = True
                if EPD_SEG_WEIGHT_VERSION_KEY in msd:
                    item_wv = str(msd[EPD_SEG_WEIGHT_VERSION_KEY])
                    if seen_weight_version is None:
                        seen_weight_version = item_wv
                    elif item_wv != seen_weight_version:
                        raise MixedWeightVersionTicketError(
                            f"Mixed EPD ticket weight_version across items on "
                            f"{self.rid}: {seen_weight_version!r} vs {item_wv!r}"
                        )
                    if expected_weight_version is not None and item_wv != str(
                        expected_weight_version
                    ):
                        raise StaleWeightVersionTicketError(
                            f"Stale EPD ticket weight_version={item_wv!r} on "
                            f"{self.rid}; expected {str(expected_weight_version)!r}"
                        )
                if self.mooncake_store_config is None and EPD_SEG_MC_CFG_KEY in msd:
                    self.mooncake_store_config = msd[EPD_SEG_MC_CFG_KEY]
                owner = int(msd[EPD_SEG_OWNER_KEY])
                if owner < 0 or owner >= seg_world:
                    raise ValueError(
                        f"EPD segment owner {owner} out of range [0, {seg_world}) for {self.rid}"
                    )
                if owner != seg_rank:
                    continue
                ckey = msd.get(EPD_SEG_CACHE_KEY)
                if not ckey:
                    raise ValueError(
                        f"Missing EPD cache key on item {idx} of {self.rid}"
                    )
                if ckey not in seen:
                    toks = sum(int(end) - int(start) + 1 for start, end in item.offsets)
                    seen[str(ckey)] = toks
            if not active_item_seen:
                raise ValueError(f"No unreleased EPD multimodal items on {self.rid}")
            self.my_unique_cache_keys = list(seen.keys())
            self.my_unique_token_counts = list(seen.values())
        except Exception as e:
            self.req_total_pages = 0
            self.local_ready = False
            status_code = (
                HTTPStatus(e.http_status)
                if isinstance(e, EPDPullTicketError)
                else (
                    HTTPStatus.BAD_REQUEST
                    if isinstance(e, ValueError)
                    else HTTPStatus.INTERNAL_SERVER_ERROR
                )
            )
            self._fail_and_release(str(e), status_code)
            return

        self.req_total_pages = (
            pull_mgr.cache.total_needed_pages(
                self.my_unique_token_counts, Modality.IMAGE
            )
            if pull_mgr is not None and self.my_unique_cache_keys
            else 0
        )
        self.local_ready = not self.my_unique_cache_keys

    def release_waiting_reservation(
        self, pull_mgr: Optional[_EPDPullCacheManager] = None
    ) -> None:
        mgr = pull_mgr or self._pull_mgr
        if self.waiting_reserved and mgr is not None:
            mgr.cache.release_waiting_keys(self.my_unique_cache_keys)
            self.waiting_reserved = False
            self.local_ready = False

    def release_resources(self) -> None:
        self.release_waiting_reservation(self._pull_mgr)
        if self._pull_mgr is not None:
            self._pull_mgr.cache.discard_prefetch(self.prefetch_op_id)

    def _fail_and_release(
        self, error_msg: str, error_code=HTTPStatus.INTERNAL_SERVER_ERROR
    ) -> None:
        self.error_msg = error_msg
        self.error_code = error_code
        self.status = self._fail_status_val
        self.local_ready = False
        self.release_resources()

    def admit_and_bind(self, pull_mgr: _EPDPullCacheManager) -> None:
        mm_inputs = self.req.multimodal_inputs
        mm_items = mm_inputs.mm_items if mm_inputs is not None else ()
        owned_items = []
        for item in mm_items:
            msd = item.model_specific_data
            if msd.get(EPD_SEG_RELEASED_KEY) or item.session_mm_released:
                continue
            if int(msd[EPD_SEG_OWNER_KEY]) == self._seg_rank:
                msd[EPD_SEG_CACHE_REF_KEY] = _PagedCacheEmbeddingRef(
                    pull_mgr.cache, str(msd[EPD_SEG_CACHE_KEY])
                )
                owned_items.append(item)

        if self.my_unique_cache_keys:
            pull_mgr.cache.promote_waiting_to_in_use(self.my_unique_cache_keys)
            self.waiting_reserved = False
            holder = _CachePinHolder()
            holder.last_use = [None]
            holder.fin = weakref.finalize(
                holder,
                _release_cache_pins,
                pull_mgr,
                tuple(self.my_unique_cache_keys),
                holder.last_use,
            )
            for item in owned_items:
                item._epd_slot_holder = holder
                item.keep_device_embedding = True

        pull_mgr.cache.discard_prefetch(self.prefetch_op_id)


def process_pull_cache_requests(
    receiver: MMReceiverBase,
    recv_reqs,
    *,
    fail_status_val: int,
    pending_status_val: int,
):
    pull_mgr = receiver.pull_cache_manager
    if pull_mgr is not None:
        pull_mgr.drain_deferred_unpins()

    if receiver._pull_states is None:
        receiver._pull_states = {}
    pull_states: Dict[str, _PullWaitingRequest] = receiver._pull_states

    sched = receiver.scheduler
    is_decode_role = (
        sched is not None
        and getattr(sched, "disaggregation_mode", None) == DisaggregationMode.DECODE
    )
    mark_pull_pending = not (pull_mgr is None and is_decode_role)

    aborted_in_batch: List[AbortReq] = []
    out_reqs = []
    has_new_mm_req = False
    for recv_req in recv_reqs:
        if isinstance(recv_req, TokenizedGenerateReqInput):
            if recv_req.need_wait_for_mm_inputs is True:
                if mark_pull_pending:
                    recv_req.epd_pull_pending = True
                    has_new_mm_req = True
                recv_req.need_wait_for_mm_inputs = False
        elif isinstance(recv_req, BatchTokenizedGenerateReqInput):
            for sub_req in recv_req.batch or ():
                if sub_req.need_wait_for_mm_inputs is True:
                    if mark_pull_pending:
                        sub_req.epd_pull_pending = True
                        has_new_mm_req = True
                    sub_req.need_wait_for_mm_inputs = False
        elif isinstance(recv_req, AbortReq):
            aborted_in_batch.append(recv_req)
            receiver.abort_waiting_requests(recv_req)
        out_reqs.append(recv_req)

    if pull_mgr is None:
        return out_reqs

    if pull_mgr.memory_released and has_new_mm_req:
        pull_mgr.resume_memory_occupation()

    if sched is None:
        return out_reqs

    waiting_q: List[Req] = sched.waiting_queue
    max_scan_reqs = EPD_MAX_PREFETCH_SCAN_REQS
    seg_world = max(int(receiver.tp_size or 1), 1)
    seg_rank = int(receiver.tp_rank or 0)

    def _is_aborted_now(rid: str) -> bool:
        return any(ab.matches(rid) for ab in aborted_in_batch)

    live_unready_rids: set[str] = set()
    candidate_reqs: List[Req] = []
    unready_seen = 0
    for req in waiting_q:
        if req.finished() or _is_aborted_now(req.rid):
            continue
        if not req.epd_mm_ready:
            live_unready_rids.add(req.rid)
            if unready_seen < max_scan_reqs:
                candidate_reqs.append(req)
            unready_seen += 1

    for stale_rid in list(pull_states.keys()):
        if stale_rid not in live_unready_rids:
            pull_states.pop(stale_rid).release_resources()

    if pull_mgr.memory_released and candidate_reqs:
        pull_mgr.resume_memory_occupation()

    expected_wv = receiver.expected_weight_version

    for req in candidate_reqs:
        if len(pull_states) >= max_scan_reqs:
            break
        if req.rid not in pull_states:
            pull_states[req.rid] = _PullWaitingRequest(
                req,
                seg_rank=seg_rank,
                seg_world=seg_world,
                pull_mgr=pull_mgr,
                fail_status_val=fail_status_val,
                pending_status_val=pending_status_val,
                expected_weight_version=expected_wv,
            )

    if not pull_states:
        return out_reqs

    now = time.monotonic()
    wait_timeout = EPD_CACHE_WAIT_TIMEOUT_S
    retry_interval_s = EPD_PREFETCH_RETRY_INTERVAL_S

    budget_pages = pull_mgr.pool_budget_pages()
    total_pool_pages = int(pull_mgr.cache.vision_pool.num_pages)
    stop_activating = False

    local_statuses: List[int] = []
    scan_wreqs: List[_PullWaitingRequest] = list(pull_states.values())
    for wreq in scan_wreqs:
        if wreq.status == fail_status_val:
            local_statuses.append(_PULL_STATUS_FAIL)
            continue
        if total_pool_pages > 0 and wreq.req_total_pages > total_pool_pages:
            wreq._fail_and_release(
                f"EPD pull-cache segment requires {wreq.req_total_pages} pages, "
                f"exceeding local CPU pool capacity ({total_pool_pages} pages)",
                HTTPStatus.BAD_REQUEST,
            )
            local_statuses.append(_PULL_STATUS_FAIL)
            continue

        if wreq.local_ready:
            local_statuses.append(_PULL_STATUS_READY)
            continue

        can_activate = wreq.waiting_reserved
        if not can_activate and not stop_activating:
            needed_pages = pull_mgr.cache.needed_empty_pages(
                wreq.my_unique_cache_keys,
                wreq.my_unique_token_counts,
                Modality.IMAGE,
            )
            if (
                needed_pages == 0
                or pull_mgr.pinned_pages == 0
                or (
                    budget_pages > 0
                    and (pull_mgr.pinned_pages + needed_pages) <= budget_pages
                )
            ):
                pull_mgr.cache.reserve_waiting_keys(
                    wreq.my_unique_cache_keys,
                    wreq.my_unique_token_counts,
                    Modality.IMAGE,
                )
                wreq.waiting_reserved = True
                can_activate = True
            else:
                stop_activating = True

        if not can_activate:
            local_statuses.append(_PULL_STATUS_PENDING)
            continue

        try:
            pull_mgr.ensure_store(wreq.mooncake_store_config)
            (
                waiting_on_mooncake,
                wreq.last_prefetch_ts,
                wreq.l2_miss_count,
            ) = pull_mgr.step_active_prefetch(
                wreq.prefetch_op_id,
                wreq.my_unique_cache_keys,
                wreq.my_unique_token_counts,
                now,
                wreq.last_prefetch_ts,
                retry_interval_s,
                wreq.l2_miss_count,
            )
        except Exception as e:
            logger.error("EPD pull setup failed for %s: %s", wreq.rid, e, exc_info=True)
            wreq._fail_and_release(str(e), HTTPStatus.INTERNAL_SERVER_ERROR)
            local_statuses.append(_PULL_STATUS_FAIL)
            continue

        if not waiting_on_mooncake:
            if wreq.fetch_resumed_at is not None:
                wreq.fetch_accum_s += now - wreq.fetch_resumed_at
                wreq.fetch_resumed_at = None
            wreq.local_ready = True
            local_statuses.append(_PULL_STATUS_READY)
            continue

        if wreq.fetch_resumed_at is None:
            wreq.fetch_resumed_at = now
        fetch_elapsed = wreq.fetch_accum_s + (now - wreq.fetch_resumed_at)

        if wreq.l2_miss_count >= _MAX_L2_MISS_ATTEMPTS:
            local_statuses.append(_PULL_STATUS_L2_MISS)
        elif fetch_elapsed >= wait_timeout:
            local_statuses.append(_PULL_STATUS_TIMEOUT)
        else:
            local_statuses.append(_PULL_STATUS_PENDING)

    primary_cpu_group = (
        receiver.tp_group.cpu_group if receiver.tp_group is not None else None
    )
    merged_statuses, partial_fails = _sync_pull_statuses_in_group(
        local_statuses, primary_cpu_group, seg_world, "epd_pull"
    )

    has_sync_group = seg_world > 1 and receiver.tp_group is not None
    ready_rids: List[str] = []
    abort_items: List[Tuple[str, str, int]] = []
    for k, wreq in enumerate(scan_wreqs):
        st = merged_statuses[k]
        if st == _PULL_STATUS_FAIL:
            wreq.release_resources()
            pull_states.pop(wreq.rid, None)
            if has_sync_group and partial_fails[k]:
                receiver._sync_fail_info_across_tp(wreq)
            code = wreq.error_code or HTTPStatus.INTERNAL_SERVER_ERROR
            abort_items.append(
                (
                    wreq.rid,
                    wreq.error_msg or "EPD cache pull failed",
                    int(code),
                )
            )
        elif st == _PULL_STATUS_READY:
            wreq.admit_and_bind(pull_mgr)
            pull_states.pop(wreq.rid, None)
            ready_rids.append(wreq.rid)
        elif st in (_PULL_STATUS_TIMEOUT, _PULL_STATUS_L2_MISS):
            wreq.release_resources()
            pull_states.pop(wreq.rid, None)
            reason_detail = (
                "Mooncake L2 miss"
                if st == _PULL_STATUS_L2_MISS
                else f"timed out after {wait_timeout:.2f}s"
            )
            logger.error(
                "[%s] EPD cache pull %s; failing with 503",
                wreq.rid,
                reason_detail,
            )
            abort_items.append(
                (
                    wreq.rid,
                    f"EPD cache pull {reason_detail}",
                    int(HTTPStatus.SERVICE_UNAVAILABLE),
                )
            )

    if ready_rids or abort_items:
        out_reqs.append(
            EPDPullStatusReq(
                ready_rids=ready_rids,
                abort_items=abort_items,
            )
        )
    return out_reqs
