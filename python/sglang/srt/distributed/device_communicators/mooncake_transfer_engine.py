from __future__ import annotations

import json
import logging
import os
from typing import Dict, List, Optional, Union

import numpy as np

from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    KVTransferEngine,
    TransferIntent,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
)
from sglang.srt.utils.common import run_with_deadline
from sglang.srt.utils.device import get_device_module, is_npu
from sglang.srt.utils.network import NetworkAddress, get_free_port, get_local_ip_auto

logger = logging.getLogger(__name__)

# Mooncake's ERR_ADDRESS_OVERLAPPED: the region is already registered.
_ERR_ADDRESS_OVERLAPPED = -7

# Module-level shared engine instance, set by init_mooncake_transfer_engine().
_mooncake_transfer_engine: Optional[KVTransferEngine] = None


def parse_ib_device_config(
    ib_device_str: Optional[str],
) -> Optional[Union[str, Dict[int, str]]]:
    """Parse IB device config from a shared string, JSON mapping, or JSON file."""
    if ib_device_str is None or not ib_device_str.strip():
        return None

    normalized_input = ib_device_str.strip()
    if not normalized_input.endswith(".json") and not normalized_input.startswith("{"):
        return normalized_input

    if normalized_input.endswith(".json"):
        if not os.path.isfile(normalized_input):
            raise RuntimeError(f"File {normalized_input} does not exist.")
        try:
            with open(normalized_input, "r", encoding="utf-8") as file:
                mapping = json.load(file)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Failed to parse JSON content from file {normalized_input}"
            ) from exc
        except (IOError, OSError) as exc:
            raise RuntimeError(
                f"Failed to read JSON file {normalized_input}: {exc}"
            ) from exc
    else:
        try:
            mapping = json.loads(normalized_input)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON mapping: {normalized_input}") from exc

    if not isinstance(mapping, dict):
        raise ValueError(
            "Invalid format: expected a mapping from GPU id to IB device string"
        )

    normalized_mapping: Dict[int, str] = {}
    for gpu_key, ib_devices in mapping.items():
        normalized_key = int(gpu_key) if str(gpu_key).isdigit() else None
        if normalized_key is None or not isinstance(ib_devices, str):
            raise ValueError(
                "Invalid format: keys must be integers (or string "
                "representations of integers) and values must be strings"
            )
        normalized_mapping[normalized_key] = ib_devices.strip()

    if not normalized_mapping:
        raise ValueError("No valid GPU mappings found in JSON")

    return normalized_mapping


def get_ib_devices_for_gpu(ib_device_str: Optional[str], gpu_id: int) -> Optional[str]:
    """
    Parse IB device string and get IB devices for a specific GPU ID.

    Supports all the following formats:
    1. Old format: "ib0, ib1, ib2"
    2. New format: {0: "ib0, ib1", 1: "ib2, ib3", 2: "ib4"}
    3. JSON file: path to a JSON file containing the mapping

    Args:
        ib_device_str: The original IB device string or path to JSON file
        gpu_id: The GPU ID to get devices for

    Returns:
        IB devices string for the GPU, or None if not available
    """
    parsed_config = parse_ib_device_config(ib_device_str)
    if parsed_config is None:
        return None

    if isinstance(parsed_config, str):
        return parsed_config

    if gpu_id in parsed_config:
        return parsed_config[gpu_id]

    raise ValueError(
        f"No IB devices configured for GPU {gpu_id}. "
        f"Available GPUs: {list(parsed_config.keys())}"
    )


class MooncakeTransferEngine(KVTransferEngine):
    """Shared Mooncake transfer engine for RDMA/transfer operations."""

    def __init__(
        self,
        hostname: str,
        gpu_id: Optional[int] = None,
        ib_device: Optional[str] = None,
    ):
        try:
            from mooncake.engine import TransferEngine
        except ImportError as e:
            raise ImportError(
                "Please install mooncake by following the instructions at "
                "https://kvcache-ai.github.io/Mooncake/getting_started/build.html "
                "to run SGLang with MooncakeTransferEngine."
            ) from e

        self.engine = TransferEngine()
        self.supports_array_writes = hasattr(
            self.engine, "batch_transfer_sync_write_arrays"
        )
        self.hostname = hostname
        self.gpu_id = gpu_id if gpu_id is not None else 0
        # MC_FORCE_TCP=1 makes mooncake install TcpTransport instead of RDMA,
        # in which case RDMA HCA selection is irrelevant; pass empty device.
        if os.environ.get("MC_FORCE_TCP") == "1":
            self.ib_device = ""
        else:
            self.ib_device = get_ib_devices_for_gpu(ib_device, self.gpu_id)

        self.initialize(
            hostname=self.hostname,
            device_name=self.ib_device,
        )
        self.session_id = NetworkAddress(
            self.hostname, self.engine.get_rpc_port()
        ).to_host_port_str()

    def register(self, ptr, length) -> None:
        try:
            ret_value = self.engine.register_memory(ptr, length)
        except Exception as exc:
            raise RuntimeError("Mooncake memory registration failed") from exc

        if ret_value != 0:
            raise RuntimeError(f"Mooncake memory registration failed (ret={ret_value})")

    def deregister(self, ptr) -> None:
        try:
            ret_value = self.engine.unregister_memory(ptr)
        except Exception as exc:
            raise RuntimeError("Mooncake memory deregistration failed") from exc

        if ret_value != 0:
            raise RuntimeError(
                f"Mooncake memory deregistration failed (ret={ret_value})"
            )

    def batch_register(self, ptrs: List[int], lengths: List[int]) -> None:
        """Batch register multiple memory regions."""
        if not hasattr(self.engine, "batch_register_memory"):
            raise RuntimeError(
                "Mooncake's batch register requires a newer version of "
                "mooncake-transfer-engine. Please upgrade Mooncake."
            )

        start = min(ptrs)
        end = max(ptr + length for ptr, length in zip(ptrs, lengths))
        what = (
            f"{len(ptrs)} memory regions ({sum(lengths)} bytes in "
            f"[{start:#x}, {end:#x})) on device {self.ib_device!r}"
        )
        try:
            ret_value = self.engine.batch_register_memory(ptrs, lengths)
        except Exception as exc:
            raise RuntimeError(f"Mooncake failed to register {what}") from exc

        if ret_value == _ERR_ADDRESS_OVERLAPPED:
            # A resume after a failed deregister re-registers live regions; not fatal.
            logger.error(
                f"Mooncake reports {what} already registered (ret={ret_value})"
            )
        elif ret_value != 0:
            raise RuntimeError(
                f"Mooncake failed to register {what} (ret={ret_value}); "
                "see the Mooncake log above for the cause"
            )

    def batch_deregister(self, ptrs: List[int]) -> int:
        """Batch deregister multiple memory regions."""
        try:
            ret_value = self.engine.batch_unregister_memory(ptrs)
        except Exception:
            # Mark batch deregister as failed
            ret_value = -1

        if ret_value != 0:
            logger.debug("Mooncake batch memory deregistration failed.")
        return ret_value

    def initialize(
        self,
        hostname: str,
        device_name: Optional[str],
    ) -> None:
        """Initialize the mooncake instance."""
        use_ascend_transfer = envs.ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE.get()
        if use_ascend_transfer:
            npu_phy_id = envs.ASCEND_NPU_PHY_ID.get()
            suffix = self.gpu_id if npu_phy_id == -1 else npu_phy_id
            hostname += f":{get_free_port()}:npu_{suffix}"
            protocol = "ascend"
        else:
            # MOONCAKE_PROTOCOL selects the transport (rdma | efa | tcp | ...).
            # Default is "rdma"; set MOONCAKE_PROTOCOL=efa on AWS EFA hardware.
            protocol = envs.MOONCAKE_PROTOCOL.get()

        def initialize_engine():
            # Ascend Direct reads the device context of the deadline thread.
            if use_ascend_transfer and is_npu():
                get_device_module().set_device(self.gpu_id)
            return self.engine.initialize(
                hostname,
                "P2PHANDSHAKE",
                protocol,
                device_name if device_name is not None else "",
            )

        ret_value = run_with_deadline(
            initialize_engine,
            timeout_s=envs.SGLANG_DISAGGREGATION_ENGINE_INIT_TIMEOUT.get(),
            what=f"Mooncake TransferEngine.initialize({hostname!r}, {protocol!r}, {device_name!r})",
        )
        if ret_value != 0:
            logger.error("Mooncake Transfer Engine initialization failed.")
            raise RuntimeError("Mooncake Transfer Engine initialization failed.")

    def transfer_sync(
        self,
        session_id: str,
        buffer: int,
        peer_buffer_address: int,
        length: int,
        intent: Optional[TransferIntent] = None,
    ) -> int:
        """Synchronously transfer data to the specified address."""
        try:
            ret = self.engine.transfer_sync_write(
                session_id, buffer, peer_buffer_address, length
            )
        except Exception:
            ret = -1

        if ret < 0:
            logger.debug(
                "Failed to transfer data from %s to %s - %s.",
                buffer,
                session_id,
                peer_buffer_address,
            )

        return ret

    def write_array_batch(
        self,
        session_id: str,
        src: np.ndarray,
        dst: np.ndarray,
        lengths: np.ndarray,
    ) -> int:
        """Submit uint64 descriptor columns to the classic synchronous engine."""
        try:
            return self.engine.batch_transfer_sync_write_arrays(
                session_id, src, dst, lengths
            )
        except Exception:
            # A write may already be in flight. Never resubmit the batch.
            logger.debug(
                "Mooncake array write failed for %s", session_id, exc_info=True
            )
            return -1

    def batch_transfer_sync(
        self,
        session_id: str,
        buffers: List[int],
        peer_buffer_addresses: List[int],
        lengths: List[int],
        intent: Optional[TransferIntent] = None,
    ) -> int:
        """Synchronously transfer data to the specified addresses in batches.

        Classic TE has no QoS lanes, so `intent` is ignored.
        """
        try:
            ret = self.engine.batch_transfer_sync_write(
                session_id, buffers, peer_buffer_addresses, lengths
            )
        except Exception:
            ret = -1
            if not hasattr(self.engine, "batch_transfer_sync_write"):
                raise RuntimeError(
                    "Mooncake's batch transfer requires mooncake-transfer-engine "
                    ">= 0.3.4.post2. Please upgrade Mooncake by "
                    "'pip install mooncake-transfer-engine --upgrade'"
                )

        if ret < 0:
            logger.debug(
                "Failed to batch transfer data. Buffers: %s, Session: %s, "
                "Peer addresses: %s",
                buffers,
                session_id,
                peer_buffer_addresses,
            )
        return ret

    def get_session_id(self):
        return self.session_id

    def send_probe(self, peer_session_id: str) -> int:
        return self.engine.send_probe(peer_session_id)

    def get_engine(self):
        return self.engine.get_engine()

    def get_ib_device(self):
        return self.ib_device


class MatchedRailTransferEngine(KVTransferEngine):
    """PP4 prefill sends to each TP4 peer on its own isolated RDMA subnet.

    A multi-HCA engine may select a source HCA that cannot reach the peer.
    Both decode replicas use the same HCA for a given logical TP rank, but
    publish distinct sessions. Never change a process-wide current engine
    while transfers from different queues are in flight.
    """

    def __init__(self, hostname: str, gpu_id: int, ib_device: str):
        devices = [d.strip() for d in (ib_device or "").split(",")]
        if len(devices) != 4 or not all(devices) or len(set(devices)) != 4:
            raise ValueError("Expected four distinct RDMA devices in decode rank order")
        if (
            envs.MOONCAKE_PROTOCOL.get() != "rdma"
            or os.environ.get("MC_FORCE_TCP") == "1"
            or envs.ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE.get()
        ):
            raise ValueError("Matched PP rails require classic RDMA")
        self.ib_device = ib_device
        self._rails = tuple(
            MooncakeTransferEngine(hostname=hostname, gpu_id=gpu_id, ib_device=device)
            for device in devices
        )
        self.session_id = self._rails[0].get_session_id()
        self._peer_ranks: Dict[str, int] = {}
        logger.info("PP matched rails on GPU %s in TP rank order: %s", gpu_id, devices)
        if envs.SGLANG_M31_PD_DESCRIPTORS.get():
            logger.info(
                "PP descriptor planning enabled on GPU %s, native array writes=%s",
                gpu_id,
                self.supports_array_writes,
            )

    def bind_peer(self, session_id: str, dst_tp_rank: int, dst_attn_tp_size: int):
        if (
            not session_id
            or dst_attn_tp_size != len(self._rails)
            or not isinstance(dst_tp_rank, int)
            or not 0 <= dst_tp_rank < len(self._rails)
        ):
            raise ValueError(
                f"Expected TP4 decode peer, got rank {dst_tp_rank}/{dst_attn_tp_size}"
            )
        # The manager serializes registration before publishing peer metadata.
        previous = self._peer_ranks.setdefault(session_id, dst_tp_rank)
        if previous != dst_tp_rank:
            raise ValueError(f"Decode session {session_id} changed TP rank")
        logger.info(
            "PP matched decode session %s TP%s on %s",
            session_id,
            dst_tp_rank,
            self._rails[dst_tp_rank].get_ib_device(),
        )

    def _rail(self, session_id):
        try:
            return self._rails[self._peer_ranks[session_id]]
        except KeyError as exc:
            raise RuntimeError(f"Unregistered decode session {session_id}") from exc

    @property
    def supports_array_writes(self) -> bool:
        return all(
            getattr(rail, "supports_array_writes", False) is True
            for rail in self._rails
        )

    def write_array_batch(self, session_id, src, dst, lengths):
        return self._rail(session_id).write_array_batch(session_id, src, dst, lengths)

    def register(self, ptr, length):
        self.batch_register([ptr], [length])

    def deregister(self, ptr):
        if self.batch_deregister([ptr]) != 0:
            raise RuntimeError("Mooncake deregistration failed on a matched rail")

    def batch_register(self, ptrs, lengths):
        # The lazy draft packer also registers its scratch buffers here.
        registered = []
        try:
            for rail in self._rails:
                rail.batch_register(ptrs, lengths)
                registered.append(rail)
        except Exception:
            for rail in reversed(registered):
                rail.batch_deregister(ptrs)
            raise

    def batch_deregister(self, ptrs):
        results = [rail.batch_deregister(ptrs) for rail in self._rails]
        return next((result for result in results if result != 0), 0)

    def batch_transfer_sync(
        self, session_id, buffers, peer_buffer_addresses, lengths, intent=None
    ):
        return self._rail(session_id).batch_transfer_sync(
            session_id, buffers, peer_buffer_addresses, lengths, intent
        )

    def send_probe(self, peer_session_id):
        return self._rail(peer_session_id).send_probe(peer_session_id)


def init_mooncake_transfer_engine(
    hostname: str,
    gpu_id: Optional[int] = None,
    ib_device: Optional[str] = None,
) -> KVTransferEngine:
    """
    Initialize the shared transfer engine selected by
    SGLANG_MOONCAKE_TRANSFER_ENGINE. Note: if already initialized, returns the
    existing instance. Call from parallel_state when model parallel is set up
    and mooncake transfer is needed.
    """
    global _mooncake_transfer_engine
    if _mooncake_transfer_engine is not None:
        return _mooncake_transfer_engine
    backend = envs.SGLANG_MOONCAKE_TRANSFER_ENGINE.get()
    matched = envs.SGLANG_M31_PP_MATCHED_RAILS.get()
    separate = envs.SGLANG_M31_PD_SEND_PROCESS.get()
    if (matched or separate) and get_disagg().disaggregation_mode == "prefill":
        if (
            backend != "te"
            or get_disagg().disaggregation_transfer_backend != "mooncake"
            or get_parallel().pp_size != 4
            or get_parallel().tp_size != 1
            or get_exec().moe.elastic_ep_backend is not None
            or get_exec().moe.enable_elastic_expert_backup
        ):
            raise ValueError("Matched rails require PP4/TP1 Mooncake TE prefill")
        engine_cls = MatchedRailTransferEngine
        if separate:
            if (
                not matched
                or gpu_id is None
                or not envs.SGLANG_MOONCAKE_SEND_AUX_TCP.get()
                or envs.SGLANG_DISAGG_STAGING_BUFFER.get()
                or envs.SGLANG_HICACHE_MOONCAKE_REUSE_TE.get()
                or envs.SGLANG_MOONCAKE_CUSTOM_MEM_POOL.get()
            ):
                raise ValueError(
                    "M3.1 PD send process needs matched rails, TCP aux, GPU KV, "
                    "no PD landing buffers, no custom pool and no Store TE reuse"
                )
            from .pd_send_process import ProcessRailTransferEngine

            engine_cls = ProcessRailTransferEngine
        _mooncake_transfer_engine = engine_cls(
            hostname=hostname, gpu_id=gpu_id, ib_device=ib_device
        )
    elif backend == "te":
        _mooncake_transfer_engine = MooncakeTransferEngine(
            hostname=hostname, gpu_id=gpu_id, ib_device=ib_device
        )
    elif backend == "tent":
        from sglang.srt.distributed.device_communicators.tent_transfer_engine import (
            TentTransferEngine,
        )

        _mooncake_transfer_engine = TentTransferEngine(
            hostname=hostname,
            ib_device=get_ib_devices_for_gpu(
                ib_device, gpu_id if gpu_id is not None else 0
            ),
            gpu_id=gpu_id,
        )
    elif backend == "xgmi":
        from sglang.srt.distributed.device_communicators.xgmi_transfer_engine import (
            XgmiTransferEngine,
        )

        _mooncake_transfer_engine = XgmiTransferEngine(gpu_id=gpu_id)
    else:
        raise ValueError(
            f"SGLANG_MOONCAKE_TRANSFER_ENGINE must be 'te', 'tent', or 'xgmi', got {backend!r}"
        )
    return _mooncake_transfer_engine


def get_mooncake_transfer_engine() -> Optional[KVTransferEngine]:
    """Return the shared transfer engine if initialized, else None."""
    return _mooncake_transfer_engine


def _hicache_mooncake_store_uses_rdma() -> bool:
    """MooncakeStore reuses the shared engine only with protocol "rdma"; for any
    other protocol it builds its own, so creating the shared one is wasted."""
    try:
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            HybridCacheController,
        )
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            load_mooncake_store_config,
        )

        extra_config = HybridCacheController.parse_storage_backend_extra_config(
            get_memory().hicache_storage_backend_extra_config
        )[0]
        return load_mooncake_store_config(extra_config).protocol == "rdma"
    except Exception as e:
        # Keep the shared engine; the store reports a bad config when it starts.
        logger.debug("Could not resolve the HiCache Mooncake protocol: %s", e)
        return True


def maybe_init_shared_mooncake_transfer_engine(*, gpu_id: int) -> None:
    """
    Need MooncakeTransferEngine when:
    1) PD disaggregation uses mooncake for KV transfer (prefill/decode)
    2) HiCache uses mooncake storage backend
    3) Encoder disaggregation uses mooncake
    """
    use_mooncake_te = (
        (
            get_disagg().disaggregation_mode != "null"
            and get_disagg().disaggregation_transfer_backend == "mooncake"
        )
        or (
            get_memory().enable_hierarchical_cache
            and get_memory().hicache_storage_backend == "mooncake"
            and envs.SGLANG_HICACHE_MOONCAKE_REUSE_TE.get()
            and _hicache_mooncake_store_uses_rdma()
        )
        or (
            get_disagg().encoder_only
            and get_disagg().encoder_transfer_backend == "mooncake"
        )
        or (
            get_disagg().language_only
            and get_disagg().encoder_transfer_backend == "mooncake"
        )
        or (
            get_exec().moe.enable_elastic_expert_backup
            and get_exec().moe.elastic_ep_backend is not None
        )
        or get_exec().moe.elastic_ep_backend == "mooncake"
    )

    if use_mooncake_te:
        if envs.SGLANG_MOONCAKE_TRANSFER_ENGINE.get() == "tent" and (
            get_exec().moe.enable_elastic_expert_backup
            or get_exec().moe.elastic_ep_backend is not None
        ):
            raise ValueError(
                "SGLANG_MOONCAKE_TRANSFER_ENGINE=tent supports PD and encoder "
                "disaggregation only; elastic EP and expert backup drive the "
                "classic mooncake.engine object directly."
            )
        init_mooncake_transfer_engine(
            hostname=get_local_ip_auto(),
            gpu_id=gpu_id,
            ib_device=(
                get_disagg().disaggregation_ib_device
                or get_exec().moe.mooncake_ib_device
            ),
        )

        if get_exec().moe.elastic_ep_backend == "mooncake":
            try:
                from mooncake.pg import set_transfer_engine
            except ImportError as e:
                raise ImportError(
                    "Failed to import 'set_transfer_engine' from 'mooncake.pg'. "
                    "Please upgrade your 'mooncake-transfer-engine' "
                    "installation to 0.3.11 or above."
                ) from e
            set_transfer_engine(_mooncake_transfer_engine.engine)
