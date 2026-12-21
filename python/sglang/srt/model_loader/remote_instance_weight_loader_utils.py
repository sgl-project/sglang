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
_SERVER_INFO_TIMEOUT_S = 10


def _seed_admin_headers() -> dict:
    # The seed instance's weight-send endpoints take its admin key; a deployment shares one.
    return bearer_auth_headers(get_serving().admin_api_key)


def _seed_normal_headers() -> dict:
    try:
        api_key = get_serving().api_key
    except ValueError:
        api_key = None
    return bearer_auth_headers(api_key)


class SeedParamDigestResult(msgspec.Struct, frozen=True):
    seed_digest: Optional[str] = None
    error: Optional[str] = None


def _is_multi_pp(mapping: dict) -> bool:
    pp_size = mapping.get("pp_size")
    return isinstance(pp_size, int) and not isinstance(pp_size, bool) and pp_size > 1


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


def get_remote_instance_nccl_param_names_digest(
    seed_ip: str, seed_port: int
) -> SeedParamDigestResult:
    seed_url = NetworkAddress(seed_ip, seed_port).to_url()
    try:
        response = requests.get(
            f"{seed_url}/server_info",
            headers=_seed_normal_headers(),
            timeout=_SERVER_INFO_TIMEOUT_S,
        )
        if response.status_code != 200:
            return SeedParamDigestResult(
                error=f"HTTP {response.status_code} from {seed_url}/server_info"
            )
        data = response.json()
    except Exception as exc:
        return SeedParamDigestResult(error=str(exc))

    if not isinstance(data, dict):
        return SeedParamDigestResult(
            error=f"Invalid JSON payload from {seed_url}/server_info"
        )
    internal_states = data.get("internal_states")
    state_dicts = (
        [s for s in internal_states if isinstance(s, dict)]
        if isinstance(internal_states, list)
        else []
    )
    if not state_dicts:
        return SeedParamDigestResult(
            error=f"Missing internal_states in {seed_url}/server_info"
        )
    if _is_multi_pp(data) or any(_is_multi_pp(s) for s in state_dicts):
        return SeedParamDigestResult(
            error=(
                f"seed {seed_url} uses pipeline parallelism (pp_size > 1), which "
                "remote_instance NCCL weight loading does not support"
            )
        )

    digests = [s.get(NCCL_PARAM_NAMES_DIGEST_KEY) for s in state_dicts]
    if all(d is None for d in digests):
        return SeedParamDigestResult()
    if not all(isinstance(d, str) and d and d == digests[0] for d in digests):
        return SeedParamDigestResult(
            error=(
                f"Inconsistent {NCCL_PARAM_NAMES_DIGEST_KEY!r} across seed "
                f"internal_states from {seed_url}: {digests!r}"
            )
        )
    return SeedParamDigestResult(seed_digest=digests[0])


def check_remote_instance_nccl_param_names_digest(
    *,
    client_digest: str,
    seed_result: SeedParamDigestResult,
    client_skipped_vision: bool,
    seed_url: str,
    tp_rank: int,
) -> Optional[str]:
    if seed_result.error is not None:
        return (
            f"Failed to verify remote instance NCCL parameter layout against "
            f"{seed_url}/server_info on {tp_rank=}: {seed_result.error}"
        )
    if seed_result.seed_digest is not None:
        if seed_result.seed_digest != client_digest:
            return (
                f"Remote instance NCCL parameter layout mismatch with seed {seed_url} "
                f"on {tp_rank=}: seed_digest={seed_result.seed_digest!r} != "
                f"{client_digest=} ({client_skipped_vision=}). Ensure seed and client "
                "share the same model and vision-tower configuration, or use transfer_engine."
            )
        return None
    if client_skipped_vision:
        return (
            f"Cannot load vision-tower-skipped model via NCCL from seed {seed_url} "
            f"on {tp_rank=}: seed /server_info does not publish "
            f"{NCCL_PARAM_NAMES_DIGEST_KEY!r} (pre-digest seeds carry the vision tower)."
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
