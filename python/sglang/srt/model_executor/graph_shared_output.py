from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import (
    get_exec,
)
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner


class GraphSharedOutput:
    """Persistent ``(max_rows, vocab)`` output shared by graph runners.

    The producer need not be captured in a CUDA graph. A runner may capture only
    the transformer body and reuse this buffer for an eager logits tail.
    """

    _process_shared: Optional[GraphSharedOutput] = None
    _memory_saver_adapter = TorchMemorySaverAdapter.create(enable=False)

    def __init__(
        self,
        *,
        device: torch.device,
        max_rows: int,
    ) -> None:
        self.device = torch.device(device)
        self.max_rows = max_rows
        self._logits_buffers: Dict[int, torch.Tensor] = {}

    @classmethod
    def create_for_model_runner(
        cls, model_runner: ModelRunner
    ) -> Optional[GraphSharedOutput]:
        cuda_graph_config = get_exec().graph.cuda_graph_config
        if cuda_graph_config is None:
            return None

        max_rows = 0
        decode = cuda_graph_config.decode
        if decode.backend != Backend.DISABLED and decode.bs:
            max_rows = max(max_rows, model_runner.max_shared_logits_buffer_rows())

        if max_rows <= 0:
            return None

        device = torch.device(model_runner.device)
        shared = cls._process_shared
        if (
            shared is not None
            and shared.device == device
            and shared.max_rows >= max_rows
        ):
            return shared
        shared = cls(device=device, max_rows=max_rows)
        shared._memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=device.type == "npu"
            and get_exec().features.enable_memory_saver
            and envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get()
        )
        cls._process_shared = shared
        return cls._process_shared

    def get_logits_buffer(self, vocab_size: int, *, rows: int) -> torch.Tensor:
        assert rows <= self.max_rows, (
            f"shared logits buffer holds {self.max_rows} rows but caller "
            f"needs {rows} (vocab_size={vocab_size})"
        )
        buffer = self._logits_buffers.get(vocab_size)
        if buffer is None:
            with self._memory_saver_adapter.region(
                tag=GPU_MEMORY_TYPE_CUDA_GRAPH, enable_cpu_backup=True
            ):
                buffer = torch.zeros(
                    (self.max_rows, vocab_size), dtype=torch.float, device=self.device
                )
            self._logits_buffers[vocab_size] = buffer
        return buffer[:rows]

    def logits_buffer_if_present(
        self, vocab_size: int, *, rows: int
    ) -> Optional[torch.Tensor]:
        """``get_logits_buffer``'s first ``rows`` rows when that buffer exists and has them; never allocates."""
        buffer = self._logits_buffers.get(vocab_size)
        if buffer is None or rows > self.max_rows:
            return None
        return buffer[:rows]
