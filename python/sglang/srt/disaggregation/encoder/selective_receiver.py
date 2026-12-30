# SPDX-License-Identifier: Apache-2.0
"""Selective per-item multi-encoder embedding receiver for pre-expanded TEPD requests."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import weakref
from abc import ABC, abstractmethod
from http import HTTPStatus
from typing import Dict, List, Optional, Sequence, Tuple

import aiohttp
import torch
import zmq

from sglang.srt.disaggregation.encoder.handoff import EncoderHandoffItem
from sglang.srt.disaggregation.encoder.receiver import (
    EmbeddingData,
    EmbeddingPool,
    WaitingMMRequestStatus,
    _extract_encoder_error,
    _ReceiveRegistrationRunner,
)
from sglang.srt.environ import envs
from sglang.srt.utils.network import NetworkAddress, get_zmq_socket_on_host

logger = logging.getLogger(__name__)


class WaitingSelectiveRequestBase(ABC):
    """Receive per-item embeddings from one or more encoders and attach them
    directly onto existing metadata-only ``MultimodalDataItem`` entries without
    re-expanding ``input_ids``."""

    def __init__(
        self,
        *,
        req,
        handoff_items: Sequence[EncoderHandoffItem],
        host_name: str,
        receive_count: int,
        embedding_pool: Optional[EmbeddingPool] = None,
        zmq_context=None,
        embedding_port: Optional[int] = None,
        registration_runner: Optional[_ReceiveRegistrationRunner] = None,
    ) -> None:
        self.rid: str = req.rid
        self.req = req
        self.handoff_items: List[EncoderHandoffItem] = list(handoff_items)
        self.host_name = host_name
        self.receive_count = receive_count
        self.zmq_context = zmq_context or zmq.Context()
        if embedding_port is None:
            self.embedding_port, self.recv_socket = get_zmq_socket_on_host(
                self.zmq_context, zmq.PULL, host=host_name
            )
        else:
            self.embedding_port = embedding_port
            self.recv_socket = None

        self._slot_by_key: Dict[Tuple[str, int], int] = {
            (item.req_id, item.part_idx): slot
            for slot, item in enumerate(self.handoff_items)
        }
        if len(self._slot_by_key) != len(self.handoff_items):
            raise ValueError(
                "encoder_handoff.items must have distinct (req_id, part_idx) pairs"
            )
        num_slots = len(self.handoff_items)
        self._received_slots: List[bool] = [False] * num_slots
        self._slot_embeddings: List[Optional[torch.Tensor]] = [None] * num_slots
        self._slot_shapes: List[Optional[Tuple[int, int]]] = [None] * num_slots
        self._slot_dtypes: List[Optional[torch.dtype]] = [None] * num_slots

        self.status = WaitingMMRequestStatus.PENDING
        self.error_msg: Optional[str] = None
        self.error_code: Optional[int] = None
        self.start_time = time.time()

        self.embedding_pool = embedding_pool
        self.embeddings_buffer: Optional[torch.Tensor] = None
        self._pool_slot_id: Optional[int] = None
        self._mm_finalizer: Optional[weakref.finalize] = None
        self._pool_full_warned = False

        self.registration_runner = registration_runner
        self.registration_future = None
        self.registration_error: Optional[Tuple[str, Optional[int]]] = None
        self.registration_lock = threading.Lock()

    @property
    def part_keys(self) -> List[Tuple[str, int]]:
        return list(self._slot_by_key.keys())

    @property
    def all_parts_received(self) -> bool:
        return all(self._received_slots)

    @abstractmethod
    def start_receive(self) -> None:
        """Kick off transport-specific registration or RDMA pull."""

    def try_recv_mm_data(self) -> None:
        if self.status != WaitingMMRequestStatus.PENDING:
            return

        with self.registration_lock:
            registration_error, self.registration_error = (
                self.registration_error,
                None,
            )
        if registration_error is not None:
            self._fail_and_release(*registration_error)
            return

        if self.all_parts_received:
            if self._attach_selective_embeddings():
                self.close_recv_socket()
            return

        if self.recv_socket is None:
            return

        while not self.all_parts_received:
            try:
                parts = self.recv_socket.recv_multipart(flags=zmq.NOBLOCK, copy=False)
            except zmq.Again:
                return
            except zmq.ZMQError:
                return
            self.consume_parts(parts)
            if self.status != WaitingMMRequestStatus.PENDING:
                return

    def consume_parts(self, parts, *, recv_obj: Optional[EmbeddingData] = None) -> None:
        if self.status != WaitingMMRequestStatus.PENDING:
            return
        try:
            if recv_obj is None:
                recv_obj = EmbeddingData.decode_metadata(parts[0])
            slot = self._slot_by_key.get((recv_obj.req_id, recv_obj.part_idx))
            if slot is None:
                logger.warning(
                    "Dropping unexpected selective embedding part (%s, %s) for rid=%s",
                    recv_obj.req_id,
                    recv_obj.part_idx,
                    self.rid,
                )
                return
            if recv_obj.error_msg is not None:
                logger.warning(
                    "Received encoder error for selective rid=%s item=%s: %s (code=%s)",
                    self.rid,
                    self.handoff_items[slot].item_index,
                    recv_obj.error_msg,
                    recv_obj.error_code,
                )
                self._fail_and_release(recv_obj.error_msg, recv_obj.error_code)
                return
            if self._received_slots[slot]:
                raise ValueError(
                    f"duplicate selective embedding part ({recv_obj.req_id}, {recv_obj.part_idx})"
                )
            self._extract_slot_embedding(slot, recv_obj, parts)
            self._received_slots[slot] = True
        except Exception as e:
            logger.exception(
                "Failed to decode selective embedding message for rid=%s", self.rid
            )
            self._fail_and_release(f"Failed to decode embedding message: {e}")
            return

        if self.all_parts_received and self._attach_selective_embeddings():
            self.close_recv_socket()

    @abstractmethod
    def _extract_slot_embedding(
        self, slot: int, recv_obj: EmbeddingData, parts
    ) -> None:
        """Materialize or validate the received tensor for ``slot``."""

    @abstractmethod
    def _prepare_embedding_buffer(self) -> bool:
        """Ensure GPU landing buffer is ready; False retries next tick."""

    @abstractmethod
    def _build_slot_tensors(self) -> List[torch.Tensor]:
        """Return one 2D ``[num_tokens, hidden_dim]`` tensor per handoff slot."""

    def _attach_selective_embeddings(self) -> bool:
        if (
            callable(getattr(self.req, "finished", None)) and self.req.finished()
        ) or getattr(self.req, "finished_reason", None) is not None:
            self._fail_and_release(
                "Request already finished before selective embedding attach",
                int(HTTPStatus.BAD_REQUEST),
            )
            return True
        try:
            if not self._prepare_embedding_buffer():
                return False
            mm_inputs = self.req.multimodal_inputs
            if mm_inputs is None:
                raise ValueError(
                    f"Selective handoff request rid={self.rid} has no multimodal_inputs"
                )
            tensors = self._build_slot_tensors()
            mm_items = mm_inputs.mm_items
            updated_items = []
            for handoff_item, tensor in zip(self.handoff_items, tensors):
                if handoff_item.item_index >= len(mm_items):
                    raise ValueError(
                        f"encoder_handoff item_index {handoff_item.item_index} out of "
                        f"range for {len(mm_items)} multimodal item(s)"
                    )
                target = mm_items[handoff_item.item_index]
                if target.offsets is not None:
                    expected_rows = sum(
                        end - start + 1 for start, end in target.offsets
                    )
                    if tensor.shape[0] != expected_rows:
                        raise ValueError(
                            f"Selective embedding length mismatch for item_index="
                            f"{handoff_item.item_index}: expected {expected_rows} "
                            f"rows from offsets, got {tensor.shape[0]}"
                        )
                target.precomputed_embeddings = tensor
                if tensor.device.type != "cpu":
                    target.keep_device_embedding = True
                updated_items.append(target)

            self._bind_pool_slot(mm_inputs, updated_items)
            self._cleanup_gpu_buffer()
            self.status = WaitingMMRequestStatus.SUCCESS
        except Exception as e:
            logger.exception(
                "Failed to attach selective multimodal embeddings for rid=%s", self.rid
            )
            self._fail_and_release(f"Failed to attach multimodal embeddings: {e}")
        return True

    def _bind_pool_slot(self, mm_inputs, updated_items) -> bool:
        if (
            mm_inputs is None
            or self._pool_slot_id is None
            or self.embedding_pool is None
        ):
            return False
        lease = self.embedding_pool.acquire_lease(self._pool_slot_id)
        # Attach to items only (not MultimodalInputs) so release_features()
        # returns the pool slot immediately after prefill finishes.
        if updated_items:
            for item in updated_items:
                item.set_embedding_pool_lease(lease)
                item.keep_device_embedding = True
        else:
            mm_inputs.__dict__["_embedding_pool_lease"] = lease
        self._mm_finalizer = lease._finalizer
        self._pool_slot_id = None
        self.embeddings_buffer = None
        return True

    def close_recv_socket(self) -> None:
        if self.recv_socket is not None:
            self.recv_socket.close()
            self.recv_socket = None

    def _fail_and_release(
        self, error_msg: str, error_code: Optional[int] = None
    ) -> None:
        self.error_msg = error_msg
        self.error_code = error_code
        self.status = WaitingMMRequestStatus.FAIL
        self.release_resources()
        self.close_recv_socket()

    def _cleanup_gpu_buffer(self) -> None:
        if self._pool_slot_id is not None and self.embedding_pool is not None:
            self.embedding_pool.release(self._pool_slot_id)
            self._pool_slot_id = None
        self.embeddings_buffer = None

    def release_resources(self) -> None:
        registration_future, self.registration_future = self.registration_future, None
        if registration_future is not None and not registration_future.done():
            registration_future.cancel()
        self._cleanup_gpu_buffer()
        finalizer, self._mm_finalizer = self._mm_finalizer, None
        if finalizer is not None:
            finalizer()


class WaitingSelectiveZmqRequest(WaitingSelectiveRequestBase):
    """Receive per-item embeddings over ZMQ from one or more encoders."""

    def start_receive(self) -> None:
        if self.registration_runner is None:
            self._fail_and_release(
                "Encoder receive registration runner is unavailable",
                int(HTTPStatus.INTERNAL_SERVER_ERROR),
            )
            return

        async def _send_single(session, url: str, payload: dict) -> str:
            async with session.post(url, json=payload) as response:
                response.raise_for_status()
                return await response.text()

        async def _register_all() -> None:
            receive_url = NetworkAddress(
                self.host_name, self.embedding_port
            ).to_host_port_str()
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(
                    total=envs.SGLANG_ENCODER_HTTP_TIMEOUT.get()
                )
            ) as session:
                tasks = [
                    _send_single(
                        session,
                        f"{item.encoder_url}/scheduler_receive_url",
                        {
                            "req_id": item.req_id,
                            "receive_count": self.receive_count,
                            "receive_url": receive_url,
                            "modality": item.modality.upper(),
                        },
                    )
                    for item in self.handoff_items
                ]
                results = await asyncio.gather(*tasks, return_exceptions=True)
                failed = [r for r in results if isinstance(r, BaseException)]
                if failed:
                    raise failed[0]

        self.registration_future = self.registration_runner.submit(_register_all())
        self.registration_future.add_done_callback(self._on_registration_done)

    def _on_registration_done(self, future) -> None:
        if future.cancelled():
            return
        error = future.exception()
        if error is None:
            return
        logger.error(
            "Failed to register selective encoder receive URL for rid=%s: %s",
            self.rid,
            error,
            exc_info=error,
        )
        with self.registration_lock:
            self.registration_error = (
                f"Failed to register receive URL with encoder: {error}",
                int(HTTPStatus.BAD_GATEWAY),
            )

    def _extract_slot_embedding(
        self, slot: int, recv_obj: EmbeddingData, parts
    ) -> None:
        recv_obj.load_zmq_embedding(parts)
        tensor = recv_obj.get_embedding()
        if tensor.ndim != 2:
            tensor = tensor.reshape(-1, tensor.shape[-1])
        self._slot_embeddings[slot] = tensor
        self._slot_shapes[slot] = (int(tensor.shape[0]), int(tensor.shape[1]))
        self._slot_dtypes[slot] = tensor.dtype

    def _prepare_embedding_buffer(self) -> bool:
        if self.embedding_pool is None:
            return True
        nbytes = sum(t.numel() * t.element_size() for t in self._slot_embeddings)
        if nbytes == 0:
            return True
        if nbytes > self.embedding_pool.size_bytes:
            self._fail_and_release(
                f"Selective embedding size ({nbytes // (1024 * 1024)}MB) exceeds "
                f"EmbeddingPool capacity "
                f"({self.embedding_pool.size_bytes // (1024 * 1024)}MB)."
            )
            return False
        packed = torch.cat(
            [
                t.contiguous().view(torch.uint8).reshape(-1)
                for t in self._slot_embeddings
            ]
        )
        staged = self.embedding_pool.try_stage(packed)
        if staged is None:
            if not self._pool_full_warned:
                logger.warning(
                    "EmbeddingPool full, deferring selective rid=%s (%d bytes)",
                    self.rid,
                    nbytes,
                )
                self._pool_full_warned = True
            return False
        self.embeddings_buffer, self._pool_slot_id = staged
        return True

    def _build_slot_tensors(self) -> List[torch.Tensor]:
        if self.embeddings_buffer is None:
            return [t for t in self._slot_embeddings if t is not None]
        tensors: List[torch.Tensor] = []
        offset = 0
        for slot, src in enumerate(self._slot_embeddings):
            nbytes = src.numel() * src.element_size()
            shape = self._slot_shapes[slot]
            dtype = self._slot_dtypes[slot]
            if nbytes == 0:
                tensors.append(
                    torch.empty(
                        shape, dtype=dtype, device=self.embeddings_buffer.device
                    )
                )
            else:
                tensors.append(
                    self.embeddings_buffer[offset : offset + nbytes]
                    .view(dtype)
                    .reshape(shape)
                )
            offset += nbytes
        return tensors


class WaitingSelectiveRDMARequest(WaitingSelectiveRequestBase):
    """Receive per-item embeddings via Mooncake RDMA from one or more encoders."""

    def __init__(
        self,
        *,
        req,
        handoff_items: Sequence[EncoderHandoffItem],
        host_name: str,
        receive_count: int,
        zmq_context,
        embeddings_engine,
        dtype: torch.dtype,
        device_type: str,
        gpu_id: int = 0,
        embedding_pool: Optional[EmbeddingPool] = None,
        embedding_port: Optional[int] = None,
    ) -> None:
        super().__init__(
            req=req,
            handoff_items=handoff_items,
            host_name=host_name,
            receive_count=receive_count,
            embedding_pool=embedding_pool,
            zmq_context=zmq_context,
            embedding_port=embedding_port,
        )
        self.embeddings_engine = embeddings_engine
        self.dtype = dtype
        self.device_type = device_type
        self.gpu_id = gpu_id
        self._buffer_lock = threading.Lock()
        self._terminal = False
        self._receive_running = False
        self._receive_error: Optional[Tuple[str, Optional[int]]] = None
        self._receive_error_lock = threading.Lock()
        self._slot_layouts: List[Tuple[int, int, int]] = []
        self._slot_offsets: List[int] = []

    def start_receive(self) -> None:
        self._receive_running = True
        threading.Thread(target=self._run_receive_in_thread, daemon=True).start()

    def _run_receive_in_thread(self) -> None:
        try:
            asyncio.run(self._pull_meta_and_receive_embedding())
        except Exception as e:
            logger.error("Selective RDMA receive failed for rid=%s: %s", self.rid, e)
            self._record_receive_error(str(e))
        finally:
            with self._buffer_lock:
                self._receive_running = False
                if self._terminal:
                    self._release_buffer_locked()

    def _record_receive_error(
        self, error_msg: str, error_code: Optional[int] = None
    ) -> None:
        with self._receive_error_lock:
            self._receive_error = (error_msg, error_code)

    def try_recv_mm_data(self) -> None:
        with self._receive_error_lock:
            receive_error, self._receive_error = self._receive_error, None
        if receive_error is not None:
            self._fail_and_release(*receive_error)
            return
        super().try_recv_mm_data()

    async def _check_encoder_responses(self, responses, endpoint: str) -> bool:
        error = await _extract_encoder_error(responses, endpoint, f"rid={self.rid}")
        if error is None:
            return True
        self._record_receive_error(*error)
        return False

    async def _pull_meta_and_receive_embedding(self) -> None:
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=envs.SGLANG_ENCODER_HTTP_TIMEOUT.get())
        ) as session:
            meta_tasks = [
                session.post(
                    f"{item.encoder_url}/scheduler_receive_meta_data",
                    json={"req_id": item.req_id, "part_idx": item.part_idx},
                )
                for item in self.handoff_items
            ]
            meta_responses = await asyncio.gather(*meta_tasks, return_exceptions=True)
            if not await self._check_encoder_responses(
                meta_responses, "/scheduler_receive_meta_data"
            ):
                return
            meta_list = [await resp.json() for resp in meta_responses]

            layouts: List[Tuple[int, int, int]] = []
            offsets: List[int] = []
            total_bytes = 0
            for meta in meta_list:
                embedding_len = int(meta["embedding_len"])
                embedding_dim = int(meta["embedding_dim"])
                embedding_size = int(meta["embedding_size"])
                layouts.append((embedding_len, embedding_dim, embedding_size))
                offsets.append(total_bytes)
                total_bytes += embedding_size
            self._slot_layouts = layouts
            self._slot_offsets = offsets

            if total_bytes > 0:
                if self.embedding_pool is not None:
                    alloc_result = await asyncio.to_thread(
                        self.embedding_pool.alloc, total_bytes
                    )
                    if alloc_result is None:
                        self._record_receive_error(
                            f"EmbeddingPool could not allocate "
                            f"{total_bytes // (1024 * 1024)}MB (oversize or "
                            f"timeout). Raise SGLANG_EMBEDDING_POOL_SIZE_MB."
                        )
                        return
                    pool_view, buffer_address, slot_id = alloc_result
                    with self._buffer_lock:
                        self.embeddings_buffer = pool_view
                        self._pool_slot_id = slot_id
                else:
                    device = (
                        f"{self.device_type}:{self.gpu_id}"
                        if self.device_type != "cpu"
                        else "cpu"
                    )
                    gpu_buffer = torch.empty(
                        total_bytes, dtype=torch.uint8, device=device
                    )
                    self.embeddings_engine.register(
                        gpu_buffer.data_ptr(), gpu_buffer.nbytes
                    )
                    buffer_address = gpu_buffer.data_ptr()
                    with self._buffer_lock:
                        self.embeddings_buffer = gpu_buffer
            else:
                self.embeddings_buffer = None
                buffer_address = 0

            with self._buffer_lock:
                if self._terminal:
                    return

            send_tasks = []
            for slot, (item, meta) in enumerate(zip(self.handoff_items, meta_list)):
                send_payload = dict(meta)
                send_payload.update(
                    {
                        "req_id": item.req_id,
                        "part_idx": item.part_idx,
                        "prefill_host": self.host_name,
                        "embedding_port": self.embedding_port,
                        "session_id": self.embeddings_engine.session_id,
                        "buffer_address": buffer_address + offsets[slot],
                        "receive_count": self.receive_count,
                    }
                )
                send_tasks.append(
                    session.post(f"{item.encoder_url}/send", json=send_payload)
                )

            send_responses = await asyncio.gather(*send_tasks, return_exceptions=True)
            if not await self._check_encoder_responses(send_responses, "/send"):
                return
            logger.info(
                "Selective RDMA transfers completed for rid=%s (%d item(s))",
                self.rid,
                len(self.handoff_items),
            )

    def _extract_slot_embedding(
        self, slot: int, recv_obj: EmbeddingData, parts
    ) -> None:
        if len(parts) != 1 or slot >= len(self._slot_layouts):
            raise ValueError("Unexpected Mooncake selective embedding acknowledgement")
        expected = self._slot_layouts[slot]
        if (*recv_obj.shape, recv_obj.embedding_nbytes) != expected:
            raise ValueError(
                "Mooncake selective embedding layout changed after allocation"
            )
        self._slot_shapes[slot] = (int(recv_obj.shape[0]), int(recv_obj.shape[1]))
        self._slot_dtypes[slot] = (
            self.dtype if recv_obj.dtype is None else recv_obj.dtype
        )

    def _prepare_embedding_buffer(self) -> bool:
        return True

    def _build_slot_tensors(self) -> List[torch.Tensor]:
        tensors: List[torch.Tensor] = []
        fallback_device = (
            f"{self.device_type}:{self.gpu_id}" if self.device_type != "cpu" else "cpu"
        )
        for slot, (_, _, nbytes) in enumerate(self._slot_layouts):
            shape = self._slot_shapes[slot]
            dtype = self._slot_dtypes[slot] or self.dtype
            if nbytes == 0 or self.embeddings_buffer is None:
                tensors.append(torch.empty(shape, dtype=dtype, device=fallback_device))
            else:
                off = self._slot_offsets[slot]
                tensors.append(
                    self.embeddings_buffer[off : off + nbytes]
                    .view(dtype)
                    .reshape(shape)
                )
        return tensors

    def _cleanup_gpu_buffer(self) -> None:
        with self._buffer_lock:
            self._terminal = True
            if not self._receive_running:
                self._release_buffer_locked()

    def _release_buffer_locked(self) -> None:
        if self.embeddings_buffer is None:
            return
        if self._pool_slot_id is not None:
            self.embedding_pool.release(self._pool_slot_id)
            self._pool_slot_id = None
        else:
            try:
                self.embeddings_engine.deregister(self.embeddings_buffer.data_ptr())
            except Exception:
                logger.exception(
                    "Failed to deregister GPU buffer for selective rid=%s", self.rid
                )
        self.embeddings_buffer = None
