import logging
from enum import Enum, auto
from typing import Dict, Optional

import torch
from torch.cuda import Event as CudaEvent
from torch.cuda import Stream as CudaStream
from torch.cuda import StreamContext as CudaStreamContext

from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)


class LoRAOverlapLoadStatus(Enum):
    LOADED = auto()
    LOADING = auto()
    NOT_LOADED = auto()


class LoRAOverlapLoader:
    def __init__(self, lora_manager):
        self.lora_manager: LoRAManager = lora_manager
        parallel = get_parallel()
        self._multi_rank = parallel.tp_size > 1 or parallel.pp_size > 1
        self.device_module = torch.get_device_module(self.lora_manager.device)
        self.load_stream: CudaStream = self.device_module.Stream()
        self.load_stream_context: CudaStreamContext = self.device_module.stream(
            self.load_stream
        )
        self.lora_to_overlap_load_event: Dict[Optional[str], CudaEvent] = (
            self.lora_manager.pending_lora_load_events
        )

    def try_overlap_load_lora(
        self, lora_id: Optional[str], running_loras: set[Optional[str]]
    ) -> bool:
        """Check whether this adapter can be admitted in the current pass."""
        if self._multi_rank:
            # Local copy progress can differ across TP ranks and PP stages.
            # Check only capacity until the scheduler has selected the batch.
            return self.lora_manager.validate_lora_batch(running_loras | {lora_id})

        # Drain completed async loads before status/capacity checks so finished
        # adapters no longer count as in-flight.
        self._drain_completed_overlap_loads()

        lora_pipeline_load_status = self._check_overlap_load_status(lora_id)
        if lora_pipeline_load_status == LoRAOverlapLoadStatus.LOADING:
            return False
        elif lora_pipeline_load_status == LoRAOverlapLoadStatus.LOADED:
            return True

        assert lora_pipeline_load_status == LoRAOverlapLoadStatus.NOT_LOADED
        if not self._try_start_overlap_load(lora_id, running_loras):
            return False
        logger.debug(f"Loading LoRA adapter {lora_id} asynchronously")

        # Report an already-finished copy as LOADED, or a sibling's load could
        # evict it before it is ever scheduled. No-op while still in flight.
        self._drain_completed_overlap_loads()
        return self._check_overlap_load_status(lora_id) == LoRAOverlapLoadStatus.LOADED

    def _check_overlap_load_status(
        self, lora_id: Optional[str]
    ) -> LoRAOverlapLoadStatus:
        if lora_id in self.lora_to_overlap_load_event:
            return LoRAOverlapLoadStatus.LOADING

        # After completed events have been drained, a memory-pool entry with no
        # pending event is safe to use on the current stream.
        if lora_id in self.lora_manager.memory_pool.uid_to_buffer_id:
            return LoRAOverlapLoadStatus.LOADED

        return LoRAOverlapLoadStatus.NOT_LOADED

    def _drain_completed_overlap_loads(self) -> None:
        completed_loads = [
            (lora_id, event)
            for lora_id, event in self.lora_to_overlap_load_event.items()
            if event.query()
        ]
        for lora_id, event in completed_loads:
            self.device_module.current_stream().wait_event(event)
            del self.lora_to_overlap_load_event[lora_id]

    def _try_start_overlap_load(
        self, lora_id: Optional[str], running_loras: set[Optional[str]]
    ) -> bool:
        loras_to_be_loaded = running_loras | self.lora_to_overlap_load_event.keys()

        new_lora_set = {lora_id} | loras_to_be_loaded
        if not self.lora_manager.validate_lora_batch(new_lora_set):
            return False

        with self.load_stream_context:
            self.lora_manager.fetch_new_loras({lora_id}, loras_to_be_loaded)
            event = self.device_module.Event()
            event.record(self.load_stream)

        self.lora_to_overlap_load_event[lora_id] = event
        return True

    def load_admitted_loras(self, lora_ids: set[Optional[str]]) -> None:
        """Load the distributed batch once, without evicting for skipped requests."""
        if not self._multi_rank or lora_ids.issubset(
            self.lora_manager.memory_pool.uid_to_buffer_id
        ):
            return

        with self.load_stream_context:
            self.lora_manager.fetch_new_loras(lora_ids)
        # Forward runs on the scheduling stream or waits for it.
        self.device_module.current_stream().wait_stream(self.load_stream)
