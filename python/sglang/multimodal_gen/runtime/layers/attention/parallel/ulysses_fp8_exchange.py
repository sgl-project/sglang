# SPDX-License-Identifier: Apache-2.0
"""Ulysses exchanges in FP8 for 16-bit attention (lossy, opt-in per request).

On PCIe and multi-node groups the two all-to-alls around dense Ulysses
attention take a large share of the layer. Carried as E4M3 with one FP32 scale
per (token, head) row, they move 52% of the 16-bit bytes at head_dim 128. The
attention kernel still sees 16-bit operands, rounded through E4M3. Requests opt
in with ``ulysses_comm_quantization="fp8"``.
"""

import torch

from sglang.kernels.ops.quantization import ulysses_fp8
from sglang.multimodal_gen.runtime.distributed.parallel_state import get_sp_group
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    UlyssesQKVFormat,
)
from sglang.multimodal_gen.runtime.layers.attention.parallel.usp import (
    _a2a_staging_buffer,
    _usp_all_to_all_single,
    group_agrees,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context_or_none,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


# Set by the denoising stage on high-precision steps; one request runs at a time.
_HIGH_PRECISION_COMM = False


def set_high_precision_comm(enabled: bool) -> None:
    global _HIGH_PRECISION_COMM
    _HIGH_PRECISION_COMM = enabled


def request_wants_fp8_exchange() -> bool:
    """Whether the request of this forward pass asked for FP8 Ulysses exchanges."""
    if _HIGH_PRECISION_COMM:
        return False
    context = get_forward_context_or_none()
    batch = None if context is None else context.forward_batch
    sampling_params = getattr(batch, "sampling_params", None)
    return getattr(sampling_params, "ulysses_comm_quantization", None) == "fp8"


class Fp8ExchangeFormat(UlyssesQKVFormat):
    """BF16/FP16 attention with both Ulysses exchanges carried in E4M3 (lossy).

    Every (token, head) row of Q, K, V and the output travels as E4M3 with one
    FP32 scale (amax / 448), about 52% of the 16-bit bytes; the attention
    itself runs on the dequantized 16-bit operands.
    """

    def __init__(self, attend, world: int, head_dim: int) -> None:
        logger.info_once("Ulysses exchanges carried in FP8 (ulysses_comm_quantization)")
        self._attend = attend
        self.world = world
        self.record_bytes = ulysses_fp8.record_bytes(3, head_dim)

    @staticmethod
    def supports(q, k, v, world: int) -> bool:
        """Whether these [B, S_local, H, D] shards can take this exchange."""
        if not (
            world > 1
            and q.is_cuda
            and torch.version.hip is None
            and q.dtype in (torch.bfloat16, torch.float16)
            and q.shape == k.shape == v.shape
            and q.dtype == k.dtype == v.dtype
            and q.stride() == k.stride() == v.stride()
            and q.stride(-1) == 1
            and q.shape[2] % world == 0
            and q.shape[3] % 4 == 0
            and q.shape[3] <= 256
            and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
        ):
            return False
        # Triton tl.float8e4nv requires SM89+; shard checks above agree across ranks,
        # while device capability may not, so vote once.
        if not group_agrees(
            "ulysses_fp8_exchange",
            torch.cuda.get_device_capability(q.device) >= (8, 9),
            get_sp_group().ulysses_group,
            q.device,
        ):
            logger.warning_once(
                "ulysses_comm_quantization='fp8' requires SM89+ CUDA GPUs on every "
                "Ulysses rank; keeping 16-bit exchanges."
            )
            return False
        return True

    def encode(self, q, k, v, out):
        self._dtype = q.dtype
        ulysses_fp8.quantize_records(
            (q, k, v), out, world=self.world, split=ulysses_fp8.SPLIT_HEADS
        )

    def attend(self, received):
        *shape, _ = received.shape
        head_dim = self.record_bytes // 3 - 4
        q, k, v = (
            torch.empty((*shape, head_dim), dtype=self._dtype, device=received.device)
            for _ in range(3)
        )
        ulysses_fp8.dequantize_records(received.reshape(-1), (q, k, v))
        return self._attend(q, k, v)

    def exchange_output(self, output):
        batch, tokens, heads, head_dim = output.shape
        rows = tokens // self.world
        send = _a2a_staging_buffer(
            "usp_fp8_output_src",
            (self.world, batch * rows, heads, ulysses_fp8.record_bytes(1, head_dim)),
            torch.uint8,
            output.device,
        )
        ulysses_fp8.quantize_records(
            (output.contiguous(),),
            send,
            world=self.world,
            split=ulysses_fp8.SPLIT_TOKENS,
        )
        received = _usp_all_to_all_single(send, role="usp_fp8_output_recv")
        result = output.new_empty((batch, rows, self.world * heads, head_dim))
        ulysses_fp8.dequantize_records(
            received.reshape(-1),
            (result,),
            world=self.world,
            split=ulysses_fp8.SPLIT_HEADS,
        )
        return result
