# SPDX-License-Identifier: Apache-2.0

import contextlib
import enum
import hashlib
import logging
import time
from typing import List, Optional

import requests
from torch import nn

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.runtime_context import get_serving
from sglang.srt.utils.auth import bearer_auth_headers
from sglang.srt.utils.network import NetworkAddress

logger = logging.getLogger(__name__)

NCCL_PARAM_NAMES_DIGEST_KEY = _KEY = "nccl_param_names_digest"
SeedDigestResult = tuple[Optional[tuple[str, ...]], Optional[str]]


def remote_instance_seed_url(config: LoadConfig) -> str:
    seed = NetworkAddress(
        config.remote_instance_weight_loader_seed_instance_ip,
        config.remote_instance_weight_loader_seed_instance_service_port,
    )
    serving = get_serving()
    tls = serving.ssl_certfile and serving.ssl_port is None
    if serving.admin_api_key or serving.api_key:
        tls = tls or seed.host not in ("127.0.0.1", "::1", "localhost")
    return seed.to_url("https" if tls else "http")


def read_seed_metadata(url: str, **params) -> bytes:
    serving = get_serving()
    response = requests.get(
        url,
        params=params,
        timeout=10,
        allow_redirects=False,
        # Loopback HTTP may carry a bearer token. Never forward it to a proxy.
        proxies={"http": ""},
        headers=bearer_auth_headers(serving.admin_api_key or serving.api_key),
    )
    if response.status_code != 200:
        raise requests.HTTPError(
            f"Unexpected peer response {response.status_code}", response=response
        )
    return response.content


def _seed_admin_headers() -> dict:
    # The seed instance's weight-send endpoints take its admin key; a deployment shares one.
    try:
        return bearer_auth_headers(get_serving().admin_api_key)
    except ValueError:
        return {}


def compute_nccl_param_names_digest(model: nn.Module) -> str:
    """Deterministic SHA-256 over ordered parameter names broadcast via NCCL."""
    kvqr = getattr(model, "post_remote_instance_nccl_recv_tensor", None) or getattr(
        model, "prepare_remote_instance_nccl_send_tensor", None
    )
    h = hashlib.sha256()
    for name, _ in model.named_parameters():
        # BaseLayerWithLoRA wraps loaded layers after RemoteInstanceModelLoader runs.
        c = name.replace(".base_layer.", ".").removeprefix("base_layer.")
        if kvqr and ".attn.kvqr." in c and c.endswith((".weight", ".bias")):
            c = c.replace(".attn.kvqr.", ".attn.qkvr.")
        b = c.encode("utf-8")
        h.update(f"{len(b)}:".encode("ascii") + b)
    return h.hexdigest()


def get_remote_instance_nccl_param_names_digest(
    seed_ip: str, seed_port: int
) -> SeedDigestResult:
    seed_url = NetworkAddress(seed_ip, seed_port).to_url()
    url = f"{seed_url}/weights_checker"
    req = {"action": _KEY, "selector": "target"}
    try:
        resp = requests.post(url, json=req, headers=_seed_admin_headers(), timeout=10)
        if resp.status_code != 200:
            err = None
            with contextlib.suppress(Exception):
                err = resp.json()
            msg = err.get("message") if isinstance(err, dict) else None
            msg = msg if isinstance(msg, str) else None
            if resp.status_code == 400 and msg == f"Unsupported action={_KEY!r}":
                return None, f"seed {seed_url} lacks {_KEY!r}; upgrade seed instance"
            return None, f"{msg or f'HTTP {resp.status_code}'} from {url}"
        data = resp.json()
    except Exception as exc:
        return None, str(exc)

    ok = isinstance(data, dict) and data.get("success") is True
    ranks = data.get("ranks") if ok else None
    if not isinstance(ranks, list) or not ranks:
        return None, f"Invalid or empty ranks payload from {url}"

    parsed: list[tuple[int, int, str]] = []
    for r in ranks:
        rp = r.get("parallelism_info") if isinstance(r, dict) else None
        p_infos = [p for p in rp if isinstance(p, dict)] if isinstance(rp, list) else []
        if not p_infos:
            return None, f"Missing parallelism_info in {url}"
        if any(type(p.get("pp_size")) is int and p["pp_size"] > 1 for p in p_infos):
            return None, f"seed {seed_url} uses pp_size > 1 (unsupported by NCCL)"
        if any(
            (type(p.get("dp_size")) is int and p["dp_size"] > 1)
            or (type(p.get("dp_rank")) is int and p["dp_rank"] != 0)
            for p in p_infos
        ):
            return None, f"seed {seed_url} uses data parallelism (unsupported by NCCL)"
        tr, ts = p_infos[0].get("tp_rank"), p_infos[0].get("tp_size")
        cs = r.get("checksums")
        d = cs.get(_KEY) if isinstance(cs, dict) else None
        valid_tp = type(tr) is int and type(ts) is int and 0 <= tr < ts
        if not (valid_tp and isinstance(d, str) and d):
            return None, f"Malformed rank digest entry from {url}: {r!r}"
        parsed.append((tr, ts, d))

    ts0 = parsed[0][1]
    expected = {(i, ts0) for i in range(ts0)}
    if len(parsed) != ts0 or {(tr, ts) for tr, ts, _ in parsed} != expected:
        return None, f"Expected {ts0} unique TP ranks from {url}, got {len(parsed)}"
    return tuple(d for _, _, d in sorted(parsed)), None


def verify_nccl_param_names_digest(cds, res, url: str, rank: int) -> None:
    sds, err = res or (None, "missing seed digests")
    if err is not None or sds is None:
        raise RuntimeError(f"{url}/weights_checker failed on {rank=}: {err or 'empty'}")
    if len(sds) != len(cds):
        raise RuntimeError(f"NCCL TP mismatch ({url}, {rank=}): {len(sds)}!={len(cds)}")
    for i, (sd, cd) in enumerate(zip(sds, cds)):
        if sd != cd:
            raise RuntimeError(
                f"NCCL layout mismatch ({url}, tp_rank={i}, local={rank}): "
                f"{sd!r} != {cd!r}; align config or use transfer_engine."
            )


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
