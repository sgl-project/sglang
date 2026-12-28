"""NPU helpers for PLE embedding offload and prefill short convolution."""

import logging
import mmap
import weakref
from typing import Callable

import torch
import torch.nn.functional as F

from sglang.srt.model_executor.forward_mode import ForwardMode

logger = logging.getLogger(__name__)


def _device_pointer(runtime, base):
    getter = getattr(runtime, "host_get_device_pointer", None)
    if getter is None:
        return 0
    pointer, result = getter(base, 0)
    return int(pointer) if result == 0 and pointer else 0


def _release_mapping(storage_owner, device, runtime, base, owned):
    # Raw addresses captured in graphs do not retain CPU storage. Callers must
    # retire those graphs before closing the table or unloading the model.
    try:
        with torch.npu.device(device):
            torch.npu.synchronize()
            if owned:
                result = runtime.host_unregister(base)
                if result:
                    logger.warning("PLE UVA unregister returned %s", result)
    except Exception as error:
        logger.warning("PLE UVA cleanup failed: %s", error)


class NpuUvaTable:
    """Keep the mapped host storage alive while Triton uses its device address."""

    def __init__(self, weight, pointer, device, runtime, base, owned):
        self.device_ptr = pointer
        self.device = device
        # The Parameter has a bound weight_loader; retain detached storage to
        # avoid keeping the embedding and this finalizer's target alive forever.
        self._cleanup = weakref.finalize(
            self, _release_mapping, weight.detach(), device, runtime, base, owned
        )

    def close(self):
        """Release after callers have retired every graph using this table."""
        self._cleanup()
        self.device_ptr = 0

    def get_device_pointer(self, device: torch.device) -> int:
        if not self.device_ptr:
            raise RuntimeError("PLE UVA table is closed")
        if device.type != "npu" or device.index != self.device:
            raise ValueError("PLE UVA table and IDs must use the same NPU device")
        return self.device_ptr


def create_ple_uva_table(weight: torch.Tensor, *, backend: str) -> NpuUvaTable:
    """Map existing pinned/file storage through CANN's public Python API."""
    if backend not in ("pinned", "file"):
        raise ValueError(f"Invalid NPU PLE backend: {backend}")
    if weight.device.type != "cpu" or not weight.is_contiguous() or not weight.numel():
        raise ValueError("NPU PLE UVA requires a nonempty contiguous CPU table")
    if backend == "pinned" and not weight.is_pinned():
        raise ValueError("NPU PLE pinned backend requires pinned CPU storage")

    owned = False
    try:
        import acl.rt as runtime

        device = torch.npu.current_device()
        storage = weight.untyped_storage()
        host_ptr = storage.data_ptr()
        base = host_ptr - host_ptr % mmap.PAGESIZE
        offset = host_ptr - base
        nbytes = (
            (offset + storage.nbytes() + mmap.PAGESIZE - 1) // mmap.PAGESIZE
        ) * mmap.PAGESIZE
        pointer = _device_pointer(runtime, base)
        if not pointer:
            # aclrtHostRegisterType MAPPED=0; this registers the existing range
            # without allocating or copying a replacement for the file mapping.
            pointer, result = runtime.host_register(base, nbytes, 0)
            if result or not pointer:
                # A different component may have registered it after the query.
                pointer = _device_pointer(runtime, base)
                if not pointer:
                    raise RuntimeError(f"host registration returned {result}")
            else:
                owned = True
        pointer = (
            int(pointer) + offset + weight.storage_offset() * weight.element_size()
        )
        return NpuUvaTable(weight, pointer, device, runtime, base, owned)
    except (ImportError, OSError, AttributeError, RuntimeError) as error:
        if owned:
            try:
                result = runtime.host_unregister(base)
                if result:
                    raise RuntimeError(f"host unregister returned {result}")
            except (
                ImportError,
                OSError,
                AttributeError,
                RuntimeError,
            ) as cleanup_error:
                raise RuntimeError(
                    f"PLE UVA rollback failed: {cleanup_error}"
                ) from error
        raise RuntimeError(
            f"NPU PLE backend={backend} requires UVA; mapping failed: {error}. "
            "Check the CANN acl.rt binding, driver, OS kernel, and host-memory "
            "mapping support. CPU staging is not supported."
        ) from error


# On small NPU prefill batches, the extra indexing can cost more than padding.
_PACK_PLE_CONV_MIN_PADDED_ROWS = 1024


def should_pack_ple_conv(batch, num_tokens: int, state_len: int) -> bool:
    """Pack long and short requests together only if it saves over half the rows."""
    if (
        batch.mode not in (ForwardMode.EXTEND, ForwardMode.MIXED)
        # Like GPU prefill, fall back if request start offsets are missing.
        or batch.query_start_loc is None
        # A kernel of size 1 only uses the current token.
        or state_len == 0
    ):
        return False

    num_reqs = batch.lengths.shape[0]
    # Upstream sets tokens_per_seq to max(lengths), or the batch total
    # if CPU lengths are unavailable.
    padded_rows = num_reqs * batch.tokens_per_seq
    # Packing adds space for state_len past tokens per request.
    packed_rows = num_tokens + num_reqs * state_len
    return (
        padded_rows >= _PACK_PLE_CONV_MIN_PADDED_ROWS and padded_rows > 2 * packed_rows
    )


def packed_ple_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    dilation: int,
    conv_state: torch.Tensor,
    batch,
    *,
    track: tuple[torch.Tensor, torch.Tensor] | None,
    conv1d: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor],
) -> torch.Tensor:
    """Put each request's history before its tokens in a single [rows, channels] input.

    The pool stores request i's history in conv_state[batch.state_indices[i]].

    Example with 9 history rows per request
        x      = [A0 A1 | B0]
        packed = [history A (9) | A0 A1 | history B (9) | B0]

    Per request [num_reqs], in order A, B
        batch.lengths              = [2, 1]   # number of new tokens
        batch.query_start_loc[:-1] = [0, 2]   # first token row in x
        batch.state_indices        = [7, 12]  # A -> conv_state[7], B -> conv_state[12]
        history_starts             = [0, 11]  # first history row in packed

    Per token [num_tokens], in order A0, A1, B0
        batch.req_indices   = [0, 0, 1]   # which request owns each token
        batch.token_offsets = [0, 1, 0]   # position among that request's new tokens
        window_starts       = [0, 1, 11]  # first row of each conv window in packed
    """
    num_tokens, channels = x.shape
    num_reqs = batch.lengths.shape[0]
    state_len = conv_state.shape[-1]
    history_starts = (
        batch.query_start_loc[:-1] + torch.arange(num_reqs, device=x.device) * state_len
    )
    # history_rows [num_reqs, state_len] gives rows 0..8 for A and 11..19 for B.
    history_rows = history_starts[:, None] + torch.arange(state_len, device=x.device)
    # Start from each token's own request, then add its offset within that request.
    # [0, 0, 11] + [0, 1, 0] = [0, 1, 11]
    window_starts = (
        history_starts.index_select(0, batch.req_indices) + batch.token_offsets
    )

    packed = x.new_empty((num_tokens + num_reqs * state_len, channels))
    # conv_state [num_slots, channels, state_len]
    history = conv_state.index_select(0, batch.state_indices).to(x.dtype)
    # [num_reqs, channels, state_len] -> [num_reqs * state_len, channels]
    # Copy A's history to packed[0:9] and B's history to packed[11:20].
    packed.index_copy_(0, history_rows.flatten(), history.transpose(1, 2).flatten(0, 1))
    # Copy A's new tokens to packed[9:11] and B's new token to packed[20:21].
    packed.index_copy_(0, window_starts + state_len, x)
    # Conv1d input  [packed_rows, channels] -> [1, channels, packed_rows]
    # Conv1d output [1, channels, packed_rows - state_len]
    conv_output = conv1d(
        packed.t().unsqueeze(0).contiguous(), weight.to(x.dtype), dilation
    )

    def state_at(offsets: torch.Tensor) -> torch.Tensor:
        """Return each request's state after offsets[i] new tokens.

        Use batch.lengths for the next step or track_offsets to cache a prefix.
        """
        state_rows = (history_rows + offsets[:, None]).flatten()
        return (
            packed.index_select(0, state_rows)
            .view(num_reqs, state_len, channels)
            # [num_reqs, state_len, channels] -> [num_reqs, channels, state_len]
            .transpose(1, 2)
            .to(conv_state.dtype)
        )

    conv_state[batch.state_indices] = state_at(batch.lengths)
    if track is not None:
        track_indices, track_offsets = track
        conv_state[track_indices] = state_at(track_offsets)
    # With stride 1 and no padding, window_starts also gives the output indices.
    return F.silu(conv_output[0].t().index_select(0, window_starts))
