# SPDX-License-Identifier: Apache-2.0

import enum
import hashlib
import logging
import time
from typing import List, Optional

import msgspec
import requests
from torch import nn

from sglang.srt.runtime_context import get_serving
from sglang.srt.utils.auth import bearer_auth_headers
from sglang.srt.utils.network import NetworkAddress

logger = logging.getLogger(__name__)

NCCL_PARAM_NAMES_DIGEST_KEY = "nccl_param_names_digest"
_WEIGHTS_CHECKER_TIMEOUT_S = 10
_UNSUPPORTED_DIGEST_ACTION_MSG = f"Unsupported action={NCCL_PARAM_NAMES_DIGEST_KEY!r}"
_MULTIMODAL_PROBE_PREFIXES = (
    "visual.",
    "vision.",
    "vision_tower.",
    "vision_model.",
    "vision_encoder.",
    "vision_embedder.",
    "embed_vision.",
    "audio.",
    "audio_tower.",
    "audio_encoder.",
    "audio_tokenizer.",
    "sound_encoder.",
    "embed_audio.",
)


def _seed_admin_headers() -> dict:
    # The seed instance's weight-send endpoints take its admin key; a deployment shares one.
    try:
        admin_api_key = get_serving().admin_api_key
    except ValueError:
        admin_api_key = None
    return bearer_auth_headers(admin_api_key)


class SeedParamDigestResult(msgspec.Struct, frozen=True):
    seed_digests: Optional[tuple[str, ...]] = None
    seed_tp_size: Optional[int] = None
    error: Optional[str] = None


def _is_plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_multi_pp(mapping: dict) -> bool:
    pp_size = mapping.get("pp_size")
    return _is_plain_int(pp_size) and pp_size > 1


def _is_multi_dp(mapping: dict) -> bool:
    dp_size = mapping.get("dp_size")
    dp_rank = mapping.get("dp_rank")
    return (_is_plain_int(dp_size) and dp_size > 1) or (
        _is_plain_int(dp_rank) and dp_rank != 0
    )


def select_vision_probe_param_name(model: nn.Module) -> Optional[str]:
    """Return one small multimodal parameter name if ``model`` built a tower."""
    cls_prefixes = getattr(type(model), "vision_weight_prefixes", None) or ()
    candidates = [
        (param.ndim > 1, param.numel(), name)
        for name, param in model.named_parameters()
        if param.numel() > 0
        and ".base_layer." not in name
        and not name.startswith("base_layer.")
        and (
            (cls_prefixes and name.startswith(cls_prefixes))
            or name.removeprefix("model.")
            .removeprefix("thinker.")
            .startswith(_MULTIMODAL_PROBE_PREFIXES)
        )
    ]
    if not candidates:
        return None
    return min(candidates)[2]


def compute_nccl_param_names_digest(model: nn.Module) -> str:
    """Deterministic SHA-256 over the ordered parameter names broadcast via NCCL."""
    has_kvqr_remap = (
        getattr(model, "post_remote_instance_nccl_recv_tensor", None) is not None
        or getattr(model, "prepare_remote_instance_nccl_send_tensor", None) is not None
    )
    hasher = hashlib.sha256()
    for name, _ in model.named_parameters():
        # BaseLayerWithLoRA wraps loaded layers after RemoteInstanceModelLoader runs,
        # inserting `.base_layer.` on unaliased parameters while broadcasting in place.
        canonical = name.replace(".base_layer.", ".").removeprefix("base_layer.")
        if (
            has_kvqr_remap
            and ".attn.kvqr." in canonical
            and canonical.endswith((".weight", ".bias"))
        ):
            canonical = canonical.replace(".attn.kvqr.", ".attn.qkvr.")
        encoded = canonical.encode("utf-8")
        hasher.update(f"{len(encoded)}:".encode("ascii"))
        hasher.update(encoded)
    return hasher.hexdigest()


def _parse_weights_checker_ranks(
    data: object,
    *,
    seed_url: str,
    endpoint: str,
    required_keys: tuple[str, ...],
    extract_digest: bool,
) -> SeedParamDigestResult:
    if not isinstance(data, dict) or data.get("success") is not True:
        return SeedParamDigestResult(error=f"Invalid JSON payload from {endpoint}")
    ranks = data.get("ranks")
    if (
        not isinstance(ranks, list)
        or not ranks
        or not all(isinstance(r, dict) for r in ranks)
    ):
        return SeedParamDigestResult(error=f"Missing ranks in {endpoint}")

    parsed_ranks: list[tuple[int, int, str]] = []
    for rank_entry in ranks:
        raw_p_infos = rank_entry.get("parallelism_info")
        p_infos = (
            [p for p in raw_p_infos if isinstance(p, dict)]
            if isinstance(raw_p_infos, list)
            else []
        )
        if not p_infos:
            return SeedParamDigestResult(
                error=f"Missing parallelism_info in {endpoint}"
            )
        if any(_is_multi_pp(p) for p in p_infos):
            return SeedParamDigestResult(
                error=(
                    f"seed {seed_url} uses pipeline parallelism (pp_size > 1), which "
                    "remote_instance NCCL weight loading does not support"
                )
            )
        if any(_is_multi_dp(p) for p in p_infos):
            return SeedParamDigestResult(
                error=(
                    f"seed {seed_url} uses data parallelism, which "
                    "remote_instance NCCL weight loading does not support"
                )
            )
        tp_rank = p_infos[0].get("tp_rank")
        tp_size = p_infos[0].get("tp_size")
        checksums = rank_entry.get("checksums")
        if (
            not _is_plain_int(tp_rank)
            or not _is_plain_int(tp_size)
            or tp_size < 1
            or not (0 <= tp_rank < tp_size)
            or not isinstance(checksums, dict)
            or any(
                not isinstance(checksums.get(k), str) or not checksums.get(k)
                for k in required_keys
            )
        ):
            return SeedParamDigestResult(
                error=f"Malformed rank digest entry from {endpoint}: {rank_entry!r}"
            )
        digest = checksums[NCCL_PARAM_NAMES_DIGEST_KEY] if extract_digest else ""
        parsed_ranks.append((tp_rank, tp_size, digest))

    expected_tp_size = parsed_ranks[0][1]
    if (
        any(tp_size != expected_tp_size for _, tp_size, _ in parsed_ranks)
        or len(parsed_ranks) != expected_tp_size
        or {tp_rank for tp_rank, _, _ in parsed_ranks} != set(range(expected_tp_size))
    ):
        return SeedParamDigestResult(
            error=(
                f"Expected {expected_tp_size} unique TP ranks from {endpoint}, got "
                f"{len(parsed_ranks)} entries (data parallelism is not supported)"
            )
        )
    parsed_ranks.sort(key=lambda item: item[0])
    return SeedParamDigestResult(
        seed_digests=(
            tuple(digest for _, _, digest in parsed_ranks) if extract_digest else None
        ),
        seed_tp_size=expected_tp_size,
    )


def get_remote_instance_nccl_param_names_digest(
    seed_ip: str,
    seed_port: int,
    *,
    client_skipped_vision: bool = False,
    vision_probe_name: Optional[str] = None,
) -> SeedParamDigestResult:
    seed_url = NetworkAddress(seed_ip, seed_port).to_url()
    endpoint = f"{seed_url}/weights_checker"
    headers = _seed_admin_headers()
    try:
        response = requests.post(
            endpoint,
            json={"action": NCCL_PARAM_NAMES_DIGEST_KEY, "selector": "target"},
            headers=headers,
            timeout=_WEIGHTS_CHECKER_TIMEOUT_S,
        )
        if response.status_code == 400:
            try:
                err_data = response.json()
            except Exception:
                err_data = None
            if (
                isinstance(err_data, dict)
                and err_data.get("success") is False
                and err_data.get("message") == _UNSUPPORTED_DIGEST_ACTION_MSG
            ):
                if client_skipped_vision:
                    return SeedParamDigestResult()
                probe_names = (
                    (vision_probe_name,) if vision_probe_name is not None else ()
                )
                fallback_resp = requests.post(
                    endpoint,
                    json={
                        "action": "raw_checksum",
                        "selector": "target",
                        "names": list(probe_names),
                    },
                    headers=headers,
                    timeout=_WEIGHTS_CHECKER_TIMEOUT_S,
                )
                if fallback_resp.status_code != 200:
                    try:
                        fb_err = fallback_resp.json()
                    except Exception:
                        fb_err = None
                    fb_detail = (
                        str(fb_err["message"])
                        if isinstance(fb_err, dict) and fb_err.get("message")
                        else f"HTTP {fallback_resp.status_code}"
                    )
                    if (
                        vision_probe_name is not None
                        and "raw_checksum names unavailable" in fb_detail
                    ):
                        return SeedParamDigestResult(
                            error=(
                                f"legacy seed {seed_url} is missing client multimodal "
                                f"parameter {vision_probe_name!r} ({fb_detail})"
                            )
                        )
                    return SeedParamDigestResult(error=f"{fb_detail} from {endpoint}")
                return _parse_weights_checker_ranks(
                    fallback_resp.json(),
                    seed_url=seed_url,
                    endpoint=endpoint,
                    required_keys=probe_names,
                    extract_digest=False,
                )
            detail = (
                err_data.get("message")
                if isinstance(err_data, dict) and err_data.get("message")
                else f"HTTP {response.status_code}"
            )
            return SeedParamDigestResult(error=f"{detail} from {endpoint}")
        if response.status_code != 200:
            return SeedParamDigestResult(
                error=f"HTTP {response.status_code} from {endpoint}"
            )
        data = response.json()
    except Exception as exc:
        return SeedParamDigestResult(error=str(exc))

    return _parse_weights_checker_ranks(
        data,
        seed_url=seed_url,
        endpoint=endpoint,
        required_keys=(NCCL_PARAM_NAMES_DIGEST_KEY,),
        extract_digest=True,
    )


def check_remote_instance_nccl_param_names_digest(
    *,
    client_digests: tuple[str, ...],
    seed_result: SeedParamDigestResult,
    client_skipped_vision: bool,
    seed_url: str,
    tp_rank: int,
) -> Optional[str]:
    if seed_result.error is not None:
        return (
            f"Failed to verify remote instance NCCL parameter layout against "
            f"{seed_url}/weights_checker on {tp_rank=}: {seed_result.error}"
        )
    seed_digests = seed_result.seed_digests
    if seed_digests is not None:
        if len(seed_digests) != len(client_digests):
            return (
                f"Remote instance NCCL TP size mismatch with seed {seed_url} "
                f"on {tp_rank=}: seed_tp_size={len(seed_digests)} != "
                f"client_tp_size={len(client_digests)}."
            )
        for rank_idx, (seed_digest, client_digest) in enumerate(
            zip(seed_digests, client_digests)
        ):
            if seed_digest != client_digest:
                return (
                    f"Remote instance NCCL parameter layout mismatch with seed "
                    f"{seed_url} at tp_rank={rank_idx} (local {tp_rank=}): "
                    f"{seed_digest=!r} != {client_digest=!r} ({client_skipped_vision=}). "
                    "Ensure seed and client share the same model, parallelism, and "
                    "vision-tower configuration, or use transfer_engine."
                )
        return None
    if client_skipped_vision:
        return (
            f"Cannot load vision-tower-skipped model via NCCL from seed {seed_url} "
            f"on {tp_rank=}: seed /weights_checker does not support "
            f"{NCCL_PARAM_NAMES_DIGEST_KEY!r} (pre-digest seeds carry the vision tower)."
        )
    if seed_result.seed_tp_size is None:
        return (
            f"Failed to verify legacy seed placement at {seed_url}/weights_checker "
            f"on {tp_rank=}."
        )
    if seed_result.seed_tp_size != len(client_digests):
        return (
            f"Remote instance NCCL TP size mismatch with seed {seed_url} "
            f"on {tp_rank=}: seed_tp_size={seed_result.seed_tp_size} != "
            f"client_tp_size={len(client_digests)}."
        )
    return None


class RemoteInstanceWeightLoaderBackend(str, enum.Enum):
    NCCL = "nccl"
    TRANSFER_ENGINE = "transfer_engine"
    MODELEXPRESS = "modelexpress"


def trigger_init_weights_send_group_for_remote_instance_request(
    remote_instance_weight_loader_seed_instance_ip: str,
    remote_instance_weight_loader_seed_instance_service_port: int,
    remote_instance_weight_loader_send_weights_group_ports: List[int],
    remote_instance_weight_loader_client_id: str,
):
    seed_instance_service_url = f"http://{remote_instance_weight_loader_seed_instance_ip}:{remote_instance_weight_loader_seed_instance_service_port}"
    # Only support loading weights from instance with same parallelism strategy.
    # Per TP rank pair between seed and dst instances will build a communication group for sending weights.
    # i.e. seed TP 0 <-> dst TP 0, seed TP 1 <-> dst TP 1, etc.
    # Each communication group will have a world size 2.
    try:
        requests.post(
            f"{seed_instance_service_url}/init_weights_send_group_for_remote_instance",
            json={
                "master_address": remote_instance_weight_loader_seed_instance_ip,
                "ports": (
                    ",".join(
                        str(p)
                        for p in remote_instance_weight_loader_send_weights_group_ports
                    )
                ),
                "group_rank": 0,
                "world_size": 2,
                "group_name": f"send_weights_{remote_instance_weight_loader_client_id}",
                "backend": "nccl",
            },
            headers=_seed_admin_headers(),
        ).raise_for_status()
    except Exception as e:
        logger.error(
            f"Failed to trigger init_weights_send_group_for_remote_instance_request to seed instance {seed_instance_service_url}: {e}."
        )
        raise


def trigger_transferring_weights_request(
    remote_instance_weight_loader_seed_instance_ip: str,
    remote_instance_weight_loader_seed_instance_service_port: int,
    remote_instance_weight_loader_send_weights_group_ports: List[int],
    remote_instance_weight_loader_client_id: str,
):
    seed_instance_service_url = f"http://{remote_instance_weight_loader_seed_instance_ip}:{remote_instance_weight_loader_seed_instance_service_port}"
    try:
        requests.post(
            f"{seed_instance_service_url}/send_weights_to_remote_instance",
            json={
                "master_address": remote_instance_weight_loader_seed_instance_ip,
                "ports": (
                    ",".join(
                        str(p)
                        for p in remote_instance_weight_loader_send_weights_group_ports
                    )
                ),
                "group_name": f"send_weights_{remote_instance_weight_loader_client_id}",
            },
            headers=_seed_admin_headers(),
        ).raise_for_status()
    except Exception as e:
        logger.error(f"Failed to trigger send weights to remote instance request: {e}")
        raise


def get_remote_instance_transfer_engine_info_per_rank(seed_url: str, rank: int):
    try:
        response = requests.get(
            f"{seed_url}/remote_instance_transfer_engine_info",
            params={
                "rank": rank,
            },
            headers=_seed_admin_headers(),
        )

        if response.status_code == 200:
            data = response.json()

            if "remote_instance_transfer_engine_info" in data:
                return data["remote_instance_transfer_engine_info"]
            else:
                logger.error(
                    "Failed to get `remote_instance_transfer_engine_info` in response."
                )
                return None, None
        else:
            logger.error(f"request.get failed: {response.status_code}")
            return None, None
    except Exception as e:
        logger.error(f"Exception: {e}")
        return None, None


def register_memory_region(model, transfer_engine):
    start_tic = time.time()

    weight_mr_dict = {}
    weight_addr_set = set()
    for name, weight in model.named_parameters():
        weight_mr_dict[name] = (
            weight.data_ptr(),
            weight.numel(),
            weight.element_size(),
        )
        weight_addr_set.add(weight.data_ptr())

    from sglang.srt.utils.device import get_device_module

    memory_snapshot = get_device_module().memory_snapshot()
    weight_blocks_for_reg_mr = []
    # Blocks in each segment have continuous physical addresses,
    # so they can be merged for memory registration.
    for segment in memory_snapshot:
        current_weight_block = None
        blocks = segment.get("blocks", [])
        for block in blocks:
            address = block.get("address", -1)
            size = block.get("size", -1)
            state = block.get("state", "")
            if address < 0 or size < 0 or state == "":
                continue
            # Only register active allocated memory blocks that hold weights.
            if state == "active_allocated":
                if address in weight_addr_set:
                    if current_weight_block is None:
                        current_weight_block = (address, size)
                    elif current_weight_block[0] + current_weight_block[1] == address:
                        current_weight_block = (
                            current_weight_block[0],
                            current_weight_block[1] + size,
                        )
                    else:
                        weight_blocks_for_reg_mr.append(current_weight_block)
                        current_weight_block = (address, size)
        if current_weight_block is not None:
            weight_blocks_for_reg_mr.append(current_weight_block)

    if weight_addr_set and not weight_blocks_for_reg_mr:
        raise RuntimeError(
            f"{get_device_module().__name__}.memory_snapshot() reported no "
            f"active_allocated block for any of the {len(weight_addr_set)} weight "
            "tensors, so no memory region can be registered."
        )

    # Register merged memory blocks that hold weights.
    for weight_block in weight_blocks_for_reg_mr:
        address, size = weight_block
        ret = transfer_engine.register_memory(address, size)
        if ret != 0:
            raise RuntimeError(
                f"register memory failed for weight block at address {address} with size {size}, error: {ret}"
            )

    end_tic = time.time()
    logger.debug(f"Register memory region v2 time: {(end_tic - start_tic):.4f}s")
    return weight_mr_dict
