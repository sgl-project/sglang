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
"""Hyper-connection residual streams."""

from dataclasses import dataclass
from typing import Callable, Optional

import torch

from sglang.kernels.ops.layernorm.mhc import hc_contract, hc_expand
from sglang.srt.layers.layer_boundary.contracts import ReadoutFusion
from sglang.srt.layers.layer_boundary.facts import ReadFacts, UpdateFacts
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.layer_boundary.output import UnreducedOutput
from sglang.srt.layers.layer_boundary.residual import LayerResidualOps
from sglang.srt.runtime_context import get_parallel


@dataclass
class MHCState:
    """A layer's residual as hyper-connection streams: the residual is hc_mult
    streams, a stage's output is written in with hc_post and the next stage's
    input read with hc_pre and the norm. A read produces the h_res / h_post the
    next write-back consumes; they move with the tokens. ``residual_ops()``
    gives the reads and updates the layer's two stages declare. Parameters
    belong to the owning layer; this state only holds scratch shared across
    communication stages."""

    hc_mult: int
    hc_attn_pre: Callable
    hc_ffn_pre: Callable
    hc_post: Callable
    hc_ffn_post_pre: Optional[Callable] = None
    # hc_ffn_post_pre for the attention read, after the write-back the previous
    # layer deferred to it.
    hc_attn_post_pre: Optional[Callable] = None
    # Fused all-reduce + hc_post + hc_pre + norm callbacks (return None to fall back).
    hc_ffn_ar_post_pre: Optional[Callable] = None
    hc_attn_ar_post_pre: Optional[Callable] = None
    # Leave the FFN output's write-back to the next layer's attention read.
    defers_ffn_update: bool = False
    # The last layer's write-back also contracts the streams into the hidden
    # states the layer stack hands on.
    is_last_layer: bool = False
    h_res: Optional[torch.Tensor] = None
    h_post: Optional[torch.Tensor] = None

    @staticmethod
    def _resolve_out_norm(out_norm):
        if out_norm is None:
            return None, None
        return out_norm.weight.data, out_norm.variance_epsilon

    def read_attn_input(
        self, hidden_states, out_norm: Optional[torch.nn.Module] = None
    ):
        residual = hidden_states
        out_norm_weight, out_norm_eps = self._resolve_out_norm(out_norm)
        hidden_states, self.h_res, self.h_post, norm_fused = self.hc_attn_pre(
            hidden_states, out_norm_weight, out_norm_eps
        )
        if out_norm is not None and not norm_fused and hidden_states.shape[0] != 0:
            hidden_states = out_norm(hidden_states)
        return hidden_states, residual

    def update_and_read_ffn_input(
        self, hidden_states, residual, out_norm: Optional[torch.nn.Module] = None
    ):
        return self._update_and_read(
            self.hc_ffn_post_pre, self.hc_ffn_pre, hidden_states, residual, out_norm
        )

    def update_and_read_attn_input(
        self,
        producer: "MHCState",
        hidden_states,
        residual,
        out_norm: Optional[torch.nn.Module] = None,
    ):
        """``producer`` is the state of the previous layer, which deferred its
        write-back: its coefficients move here with the streams."""
        self.h_res, self.h_post = producer.h_res, producer.h_post
        producer.clear_coefficients()
        return self._update_and_read(
            self.hc_attn_post_pre, self.hc_attn_pre, hidden_states, residual, out_norm
        )

    def _update_and_read(self, hc_post_pre, hc_pre, hidden_states, residual, out_norm):
        out_norm_weight, out_norm_eps = self._resolve_out_norm(out_norm)
        if hc_post_pre is not None and hidden_states.shape[0] != 0:
            # Returns None when it declines -- no fused kernel for this platform
            # or shape, or a shape the fusion is slower at -- and the chain runs.
            fused = hc_post_pre(
                hidden_states=hidden_states,
                residual=residual,
                h_res=self.h_res,
                h_post=self.h_post,
                out_norm_weight=out_norm_weight,
                out_norm_eps=out_norm_eps,
            )
            if fused is not None:
                hidden_states, residual, self.h_res, self.h_post, norm_fused = fused
                if out_norm is not None and not norm_fused:
                    hidden_states = out_norm(hidden_states)
                return hidden_states, residual

        hidden_states = self.hc_post(hidden_states, residual, self.h_res, self.h_post)
        residual = hidden_states
        hidden_states, self.h_res, self.h_post, norm_fused = hc_pre(
            hidden_states, out_norm_weight, out_norm_eps
        )
        if out_norm is not None and not norm_fused and hidden_states.shape[0] != 0:
            hidden_states = out_norm(hidden_states)
        return hidden_states, residual

    def _run_ar_post_pre(
        self,
        ar_fn: Optional[Callable],
        hidden_states,
        residual,
        out_norm: Optional[torch.nn.Module],
        *,
        h_res,
        h_post,
    ):
        if ar_fn is None or residual is None or h_res is None or h_post is None:
            return None
        if isinstance(hidden_states, UnreducedOutput):
            if (
                hidden_states.complete_sum is not None
                or hidden_states.reduce_to_dp_local is not None
            ):
                return None
            partial = hidden_states.partial
        elif isinstance(hidden_states, torch.Tensor):
            partial = hidden_states
        else:
            return None
        if partial.shape[0] == 0:
            return None
        out_norm_weight, out_norm_eps = self._resolve_out_norm(out_norm)
        fused = ar_fn(
            hidden_states=partial,
            residual=residual,
            h_res=h_res,
            h_post=h_post,
            out_norm_weight=out_norm_weight,
            out_norm_eps=out_norm_eps,
        )
        if fused is None:
            return None
        hidden_states, residual, self.h_res, self.h_post, norm_fused = fused
        if out_norm is not None and not norm_fused:
            hidden_states = out_norm(hidden_states)
        return hidden_states, residual

    def all_reduce_and_read_ffn_input(
        self, hidden_states, residual, forward_batch, norm, *, update
    ):
        return self._run_ar_post_pre(
            self.hc_ffn_ar_post_pre,
            hidden_states,
            residual,
            norm,
            h_res=self.h_res,
            h_post=self.h_post,
        )

    def all_reduce_and_read_attn_input(
        self, hidden_states, residual, forward_batch, norm, *, update
    ):
        producer = update.state
        res = self._run_ar_post_pre(
            self.hc_attn_ar_post_pre,
            hidden_states,
            residual,
            norm,
            h_res=producer.h_res,
            h_post=producer.h_post,
        )
        if res is not None:
            producer.clear_coefficients()
        return res

    def apply_post(self, hidden_states, residual):
        return self.hc_post(hidden_states, residual, self.h_res, self.h_post)

    def clear_coefficients(self):
        self.h_res = None
        self.h_post = None

    def slice_residual_attn_tp(self, residual):
        parallel = get_parallel()
        rank, size = parallel.attn_tp_rank, parallel.attn_tp_size
        self.h_res = self.h_res.tensor_split(size)[rank]
        self.h_post = self.h_post.tensor_split(size)[rank]
        return residual.tensor_split(size)[rank]

    def gather_residual_attn_tp(self, residual):
        raise NotImplementedError(
            "Unsupported: h_res/h_post allgather not implemented."
        )

    def residual_ops(self) -> LayerResidualOps:
        return LayerResidualOps(
            attn_readout=_AttnReadout(self),
            attn_update=_AttnUpdate(self),
            ffn_readout=_FfnReadout(self),
            ffn_update=(
                _DeferredFfnUpdate(self) if self.defers_ffn_update else _FfnUpdate(self)
            ),
        )

    @staticmethod
    def facts() -> LayerResidualOps:
        """What residual_ops() declares without ``defers_ffn_update`` (see
        facts_of): the class constants of its reads and updates, the same for
        every layer whatever parameters it holds, so the stages of a layer
        that is not built declare them too."""
        return LayerResidualOps(
            attn_readout=ReadFacts.of(_AttnReadout),
            attn_update=UpdateFacts.of(_AttnUpdate),
            ffn_readout=ReadFacts.of(_FfnReadout),
            ffn_update=UpdateFacts.of(_FfnUpdate),
        )


class _AttnReadout:
    """hc_pre and the input norm, from streams that already hold the previous
    layer's output, or after the write-back that layer deferred. A
    ``post_residual_addition`` is not applied."""

    bind = None

    is_plain_norm = False
    gathering_reads = ()
    reads_before_dp_gather = False
    reads_after_attn_tp_gather = False

    def __init__(self, state: MHCState):
        self.state = state

    @property
    def completing_fusions(self):
        if self.state.hc_attn_ar_post_pre is None:
            return ()
        return (
            ReadoutFusion(
                SumGroup.TP,
                self.state.all_reduce_and_read_attn_input,
                reads=True,
                accepts_update=lambda u: isinstance(u, _DeferredFfnUpdate),
                carried=True,
            ),
        )

    def init_residual(self, hidden_states):
        return hc_expand(hidden_states, self.state.hc_mult)

    def read(self, residual, norm, quant_format="", post_residual_addition=None):
        if quant_format:
            raise NotImplementedError(f"an MHC attention input in {quant_format=}")
        return self.state.read_attn_input(residual, out_norm=norm)

    def update_and_read(
        self, update, hidden_states, residual, norm, quant_format="", **kwargs
    ):
        if not isinstance(update, _DeferredFfnUpdate) or quant_format:
            raise NotImplementedError(
                f"an MHC attention input after {update=} in {quant_format=}"
            )
        return self.state.update_and_read_attn_input(
            update.state, hidden_states, residual, out_norm=norm
        )


class _AttnUpdate:
    """hc_post with the coefficients the attention's read produced. It is not a
    plain add, so it runs only once the sum it writes in is complete."""

    bind = None
    replay_update = None

    is_plain_add = False
    applied_at_exit = False
    outlives_layer = False
    writes_stream = False
    quantized_sum = False

    def __init__(self, state: MHCState):
        self.state = state

    def update(self, hidden_states, residual):
        return self.state.apply_post(hidden_states, residual)

    def slice_residual_attn_tp(self, residual):
        return self.state.slice_residual_attn_tp(residual)

    def gather_residual_attn_tp(self, residual):
        return self.state.gather_residual_attn_tp(residual)


class _FfnReadout:
    """The attention output's hc_post and the FFN input's hc_pre and norm, fused
    in hc_ffn_post_pre when it takes the batch."""

    bind = None

    is_plain_norm = False
    gathering_reads = ()
    reads_before_dp_gather = False
    reads_after_attn_tp_gather = False

    def __init__(self, state: MHCState):
        self.state = state

    @property
    def completing_fusions(self):
        if self.state.hc_ffn_ar_post_pre is None:
            return ()
        accepts = lambda u: isinstance(u, _AttnUpdate) and u.state is self.state
        return (
            ReadoutFusion(
                SumGroup.ATTN_TP,
                self.state.all_reduce_and_read_ffn_input,
                reads=True,
                accepts_update=accepts,
                carried=True,
            ),
            ReadoutFusion(
                SumGroup.TP,
                self.state.all_reduce_and_read_ffn_input,
                reads=True,
                accepts_update=accepts,
                carried=True,
            ),
        )

    def init_residual(self, hidden_states):
        return hc_expand(hidden_states, self.state.hc_mult)

    def read(self, residual, norm, quant_format="", post_residual_addition=None):
        raise NotImplementedError("an MHC FFN input read without its attention")

    def update_and_read(self, update, hidden_states, residual, norm, **kwargs):
        if not isinstance(update, _AttnUpdate) or update.state is not self.state:
            raise NotImplementedError(f"an MHC FFN input after {update=}")
        return self.state.update_and_read_ffn_input(
            hidden_states, residual, out_norm=norm
        )


class _FfnUpdate:
    """hc_post with the coefficients the FFN input's read produced, which this
    layer runs itself; the last layer also contracts the streams into the
    hidden states the layer stack hands on."""

    bind = None
    replay_update = None

    is_plain_add = False
    applied_at_exit = True
    outlives_layer = False
    writes_stream = False
    quantized_sum = False

    def __init__(self, state: MHCState):
        self.state = state

    def update(self, hidden_states, residual):
        hidden_states = self.state.apply_post(hidden_states, residual)
        self.state.clear_coefficients()
        if self.state.is_last_layer:
            hidden_states = hc_contract(hidden_states, self.state.hc_mult)
        return hidden_states

    def slice_residual_attn_tp(self, residual):
        return self.state.slice_residual_attn_tp(residual)

    def gather_residual_attn_tp(self, residual):
        return self.state.gather_residual_attn_tp(residual)


class _DeferredFfnUpdate(_FfnUpdate):
    """An _FfnUpdate the layer leaves pending for the next layer's attention read."""

    applied_at_exit = False
    outlives_layer = True
