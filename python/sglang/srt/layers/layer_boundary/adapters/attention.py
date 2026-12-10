# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""The attention's inputs: the attention-TP context, its cached inputs, and
the attention-TP gather and slice."""

import logging
from contextlib import contextmanager
from typing import Callable

import torch

from sglang.srt.layers.dp_attention import (
    attn_tp_all_gather_into_tensor,
    get_local_dp_buffer,
)
from sglang.srt.layers.layer_boundary.layout import (
    batches_are_unpadded,
    input_scattered_configured,
)
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_forward, get_parallel, get_spec
from sglang.srt.utils import is_cuda, is_npu

_is_cuda = is_cuda()
_is_npu = is_npu()


class AttentionInputs:
    def __init__(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        qkv_latent_func: Callable,
        *,
        is_pre_gathered: bool = False,
        on_attn_tp_slices: bool = False,
    ):
        self.hidden_states_local = hidden_states
        self.forward_batch = forward_batch
        self.qkv_latent_func = qkv_latent_func
        self.qkv_latent_ = None
        # When True, hidden_states_local is already attn_tp-gathered upstream
        # (e.g. by the input-scattered attention input step for DSA). fetch_* must NOT gather again.
        self.is_pre_gathered = is_pre_gathered
        # A covered megakernel step left the input on this rank's attention-TP slice.
        self.on_attn_tp_slices = on_attn_tp_slices

    def fetch_qkv_latent(self):
        if self.qkv_latent_ is not None:
            return self.qkv_latent_
        if self.on_attn_tp_slices:
            raise RuntimeError(
                _ON_SLICES_ERROR.format(reader="the QKV latent projection")
            )
        assert self.qkv_latent_func is not None
        self.qkv_latent_ = self.qkv_latent_func(
            self.hidden_states_local, self.forward_batch
        )
        if get_attn_tp_context().input_scattered and not self.is_pre_gathered:
            self.qkv_latent_ = tp_gather(self.qkv_latent_, self.forward_batch)
        return self.qkv_latent_


_ON_SLICES_ERROR = (
    "The attention input is on this rank's attention-TP slice "
    "(MegakernelSlots.attn_input_on_slices); {reader} needs the gathered rows."
)


class AttnTpContext:
    def __init__(self):
        self.allow_input_scattered = False
        self.is_dsa = False

    def init_context(self, q_lora_rank, is_dsa, is_mhc=False):
        # Only MHC pre-gathers hidden states before DSA attention, so non-MHC DSA
        # cannot use scattered inputs.
        self.is_dsa = is_dsa
        # Only narrows input_scattered_configured(), for which stages bind
        # the input-scattered variant.
        self.allow_input_scattered = (
            input_scattered_configured()
            and (_is_cuda or _is_npu)
            and q_lora_rank is not None
            and (is_mhc or not is_dsa)
            and not check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
            and get_spec().speculative_algorithm != "EAGLE3"
        )
        if get_parallel().enable_attn_tp_input_scattered:
            if not self.allow_input_scattered:
                logging.info(
                    "attn_tp_input_scattered is not enabled while other conditions are not met"
                )
            else:
                logging.info("attn_tp_input_scattered is enabled")

    def use_input_scattered(self, forward_batch: ForwardBatch):
        return (
            self.allow_input_scattered
            # Prefill graphs are captured unscattered.
            and not get_forward().prefill_graph_replay
            and forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_target_verify()
            and forward_batch.input_ids is not None
            and not forward_batch.can_run_tbo
        )

    @property
    def input_scattered(self):
        return get_forward().attn_input_scattered

    @property
    def attn_input_on_slices(self) -> bool:
        """Whether the running attention's input is on this rank's attention-TP
        slice, as a covered megakernel step's attn_input_on_slices leaves it."""
        attn_inputs = get_forward().attn_inputs
        return attn_inputs is not None and attn_inputs.on_attn_tp_slices

    def require_gathered_input(self, reader: str) -> None:
        """Raise when ``reader`` would read an attention input left on the slice."""
        if get_forward().megakernel_slots is not None and self.attn_input_on_slices:
            raise RuntimeError(_ON_SLICES_ERROR.format(reader=reader))

    def set_attn_inputs(self, attn_inputs: AttentionInputs):
        get_forward().set("attn_inputs", attn_inputs)

    def fetch_qkv_latent(self):
        attn_inputs = get_forward().attn_inputs
        assert attn_inputs is not None
        return attn_inputs.fetch_qkv_latent()

    def clear_attn_inputs(self) -> None:
        get_forward().set("attn_inputs", None)

    @contextmanager
    def maybe_input_scattered(self, forward_batch: ForwardBatch):
        flag = self.use_input_scattered(forward_batch)
        forward = get_forward()
        # scoped() also restores when the forward raises — the old in-place
        # swap leaked the flag on exceptions.
        with forward.scoped(attn_input_scattered=flag):
            try:
                yield
            finally:
                forward.set("attn_inputs", None)


ATTN_TP_CONTEXT = AttnTpContext()


def get_attn_tp_context():
    return ATTN_TP_CONTEXT


def attn_tp_gather(tensor: torch.Tensor, *, owned: bool = False) -> torch.Tensor:
    """Gather this rank's attention-TP slice of the rows into all of them: in
    the local DP buffer, or in a buffer of its own for an output that
    outlives the next use of that buffer (``owned``)."""
    parallel = get_parallel()
    if owned or batches_are_unpadded():
        # MLP sync, which sizes the local DP buffer for a batch, does not run
        # for an unpadded one.
        gathered = tensor.new_empty(
            (tensor.shape[0] * parallel.attn_tp_size, tensor.shape[-1])
        )
    else:
        gathered = get_local_dp_buffer(
            parallel.attn_tp_group, hidden_size=tensor.shape[-1]
        )
    collectives = megakernel_attn_tp_collectives()
    if collectives is None or collectives.all_gather(gathered, tensor) is None:
        attn_tp_all_gather_into_tensor(gathered, tensor)
    return gathered


def megakernel_attn_tp_collectives():
    """A covered megakernel step's attention-TP collectives, or None."""
    slots = get_forward().megakernel_slots
    return None if slots is None else slots.attn_tp_collectives


def tp_gather(hidden_states: torch.Tensor, forward_batch: ForwardBatch) -> torch.Tensor:
    # Input-scattered attention keeps the same number of tokens on every TP rank.
    total_tokens = forward_batch.input_ids.shape[0]
    output = hidden_states.new_empty((total_tokens, hidden_states.shape[-1]))
    get_parallel().tp_group.all_gather_into_tensor(output, hidden_states)
    return output


def attn_tp_slice(tensor: torch.Tensor) -> torch.Tensor:
    parallel = get_parallel()
    return tensor.tensor_split(parallel.attn_tp_size)[parallel.attn_tp_rank]
