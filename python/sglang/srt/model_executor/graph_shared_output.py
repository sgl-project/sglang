from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_spec,
)
from sglang.srt.utils.device import is_cuda

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner


class GraphSharedOutput:
    """Persistent ``(max_rows, vocab)`` output shared by graph runners.

    The producer need not be captured in a CUDA graph. A runner may capture only
    the transformer body and reuse this buffer for an eager logits tail.
    """

    _process_shared: Optional[GraphSharedOutput] = None

    def __init__(
        self,
        *,
        device: torch.device,
        max_rows: int,
        dtype: torch.dtype = torch.float,
    ) -> None:
        self.device = torch.device(device)
        self.max_rows = max_rows
        self.dtype = dtype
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
        logits_dtype = _resolve_logits_dtype(model_runner, device)
        shared = cls._process_shared
        if (
            shared is not None
            and shared.device == device
            and shared.max_rows >= max_rows
            and shared.dtype == logits_dtype
        ):
            return shared
        cls._process_shared = cls(device=device, max_rows=max_rows, dtype=logits_dtype)
        return cls._process_shared

    def get_logits_buffer(self, vocab_size: int, *, rows: int) -> torch.Tensor:
        assert rows <= self.max_rows, (
            f"shared logits buffer holds {self.max_rows} rows but caller "
            f"needs {rows} (vocab_size={vocab_size})"
        )
        buffer = self._logits_buffers.get(vocab_size)
        if buffer is None:
            buffer = torch.zeros(
                (self.max_rows, vocab_size), dtype=self.dtype, device=self.device
            )
            self._logits_buffers[vocab_size] = buffer
        return buffer[:rows]


def _resolve_logits_dtype(
    model_runner: ModelRunner, device: torch.device
) -> torch.dtype:
    hf_config = model_runner.model_config.hf_config
    if (
        envs.SGLANG_OPT_BF16_GRAPH_LOGITS_BUFFER.get()
        and model_runner.dtype == torch.bfloat16
        and device.type == "cuda"
        and is_cuda()
        and get_parallel().tp_size == 1
        and get_parallel().attn_dp_size == 1
        and getattr(hf_config, "final_logit_softcapping", None) is None
        and not getattr(hf_config, "enable_lm_head_fp32", False)
        and not getattr(hf_config, "enable_lm_head_output_fp32", False)
        and get_exec().deterministic.rl_on_policy_target is None
        and not get_spec().speculative_use_rejection_sampling
        and not getattr(model_runner.server_args, "enable_fp32_lm_head", False)
    ):
        return torch.bfloat16
    return torch.float
