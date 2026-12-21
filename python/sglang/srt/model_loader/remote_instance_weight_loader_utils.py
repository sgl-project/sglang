# SPDX-License-Identifier: Apache-2.0

import enum
import hashlib
import json
import logging
import time
from typing import List

import requests

from sglang.srt.runtime_context import get_serving
from sglang.srt.utils.auth import bearer_auth_headers

logger = logging.getLogger(__name__)


def _seed_admin_headers() -> dict:
    # The seed instance's weight-send endpoints take its admin key; a deployment shares one.
    return bearer_auth_headers(get_serving().admin_api_key)


class RemoteInstanceWeightLoaderBackend(str, enum.Enum):
    NCCL = "nccl"
    TRANSFER_ENGINE = "transfer_engine"
    MODELEXPRESS = "modelexpress"


def ordered_weight_layout_digest(model) -> str:
    layout = [
        (name, tuple(weight.shape), str(weight.dtype))
        for name, weight in model.named_parameters()
    ]
    return hashlib.sha256(json.dumps(layout).encode()).hexdigest()


def _nccl_group_payload(seed_ip: str, ports: List[int], client_id: str) -> dict:
    return {
        "master_address": seed_ip,
        "ports": ",".join(str(port) for port in ports),
        "group_rank": 0,
        "world_size": 2,
        "group_name": f"send_weights_{client_id}",
        "backend": "nccl",
    }


def check_remote_nccl_weight_layout(
    seed_ip: str, seed_port: int, ports: List[int], client_id: str, layouts: List[str]
) -> None:
    # A legacy seed must not see the probe as a request to start a collective.
    url = f"http://{seed_ip}:{seed_port}/init_weights_send_group_for_remote_instance/preflight"
    try:
        response = requests.post(
            url,
            json={
                **_nccl_group_payload(seed_ip, ports, client_id),
                "weight_layouts": layouts,
            },
            headers=_seed_admin_headers(),
            timeout=10,
        )
        if response.status_code in (404, 405):
            raise RuntimeError(
                "NCCL seed cannot verify its weight layout. Upgrade it or use "
                "TransferEngine to load a legacy seed."
            )
        if response.status_code == 400:
            raise RuntimeError(
                f"NCCL weight layout preflight rejected: {response.text}"
            )
        response.raise_for_status()
        result = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise RuntimeError(f"NCCL weight layout preflight failed: {exc}") from exc
    if not isinstance(result, dict) or result.get("success") is not True:
        raise RuntimeError("NCCL seed did not confirm a matching weight layout.")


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
            json=_nccl_group_payload(
                remote_instance_weight_loader_seed_instance_ip,
                remote_instance_weight_loader_send_weights_group_ports,
                remote_instance_weight_loader_client_id,
            ),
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
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()
    except (requests.RequestException, ValueError) as exc:
        logger.error("Failed to get TransferEngine weight metadata: %s", exc)
        return None, None
    info = (
        data.get("remote_instance_transfer_engine_info")
        if isinstance(data, dict)
        else None
    )
    if not isinstance(info, (list, tuple)) or len(info) != 2:
        logger.error("Malformed TransferEngine weight metadata for rank %d.", rank)
        return None, None
    return info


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
