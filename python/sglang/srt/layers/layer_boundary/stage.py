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
"""A stage's model-facing input and output boundary."""

from functools import partial
from typing import TYPE_CHECKING, Callable, Optional

import torch

from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateAccumulator
from sglang.srt.layers.layer_boundary.adapters import branch
from sglang.srt.layers.layer_boundary.adapters.lora import (
    publish_attn_lora_rows,
    publish_ffn_lora_rows,
)
from sglang.srt.layers.layer_boundary.contracts import (
    BatchVariant,
    EntryPath,
    StageKind,
    StagePath,
)
from sglang.srt.layers.layer_boundary.layout import SumGroup, TokenAxis
from sglang.srt.layers.layer_boundary.ops import GatheredInput, sum_output
from sglang.srt.layers.layer_boundary.prepare import (
    _attn_input_default,
    reads_quantized,
)
from sglang.srt.layers.layer_boundary.residual import bind_update
from sglang.srt.layers.layer_boundary.residual.access import buffer, from_pp
from sglang.srt.layers.layer_boundary.residual.add_norm import (
    PLAIN_ADD,
)
from sglang.srt.layers.layer_boundary.residual.batch import stream_of
from sglang.srt.layers.layer_boundary.residual.stream import DeclaredSum, ResidualStream
from sglang.srt.layers.layer_boundary.row_transport import (
    ComputeTransport,
    TransportExit,
    validate_invocation,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_forward

if TYPE_CHECKING:
    from sglang.srt.layers.layer_boundary.construction import StagePlan
    from sglang.srt.layers.layer_boundary.factories import StageDeclaration


def _megakernel_input_on_slices(entry: EntryPath, hidden_states, plan) -> bool:
    """Whether a covered megakernel step leaves this attention's input on this rank's
    attention-TP slice (MegakernelSlots.attn_input_on_slices) instead of gathering it."""
    if not entry.input_gathers_attn_tp:
        return False
    slots = get_forward().megakernel_slots
    if slots is None or not slots.attn_input_on_slices:
        return False
    # A read that gathered cannot be undone; another adapter or no QKV hook would
    # hand the attention's own projection the slice.
    if (
        isinstance(hidden_states, GatheredInput)
        or entry.attn_input_adapter is not _attn_input_default
        or plan.qkv_latent_func is None
    ):
        raise RuntimeError(
            "attn_input_on_slices needs an attention entry that reads the slice and "
            "hands it to the QKV latent hook"
        )
    return True


class StageBoundary:
    """Model-facing preparation and completion for one compute stage.

    Args:
        plan: Precomputed entry/exit paths, this stage's norm and input hooks.
        declaration: Immutable stage description used to construct related
            boundaries without exposing this object's execution plan.

    The boundary does not run attention or FFN computation. Per-forward residual
    state is read from forward_batch.residual_stream, not stored here.
    """

    def __init__(
        self,
        plan: "StagePlan",
        *,
        declaration: "StageDeclaration",
    ):
        self.plan = plan
        self.declaration = declaration

    @property
    def kind(self):
        return self.declaration.kind

    @property
    def norm(self):
        return self.plan.norm

    def entry(
        self, forward_batch: ForwardBatch, steps: Optional[StagePath] = None
    ) -> EntryPath:
        if steps is None:
            steps = self.plan.path_for(forward_batch)
        return steps.entry

    def reads_quantized(self, forward_batch: ForwardBatch) -> bool:
        """Whether this batch's read may take a non-empty ``quant_format``: it
        is the entry's last step, on the rows the stage computes."""
        return reads_quantized(self.entry(forward_batch))

    def _prepare(
        self,
        hidden_states,
        stream: ResidualStream,
        forward_batch: ForwardBatch,
        steps: Optional[StagePath] = None,
        **call,
    ):
        """The stage's input and the residual, from the previous stage's output
        (``call``: what the stage's read takes, e.g. the attention's
        ``quant_format``)."""
        entry = self.entry(forward_batch, steps)
        context = call.get("read_context")
        if (
            stream.pending is None
            and stream.residual is None
            and entry.declared_sum is not None
        ):
            hidden_states = stream.record(
                hidden_states, PLAIN_ADD, declared_sum=entry.declared_sum
            )
        if stream.pending is not None:
            call["update"] = stream.pending.update
            call["pending"] = stream.pending
        if stream.pending is None and stream.residual is not None:
            call["written"] = True
        hidden_states, residual = stream.input(hidden_states)
        hidden_states, residual = entry.prepare(
            hidden_states, residual, forward_batch, self.norm, **call
        )
        on_slices = (
            self.kind is StageKind.ATTENTION
            and entry.input_move is not None
            and _megakernel_input_on_slices(entry, hidden_states, self.plan)
        )
        if on_slices:
            hidden_states = _attn_input_default(
                hidden_states,
                forward_batch,
                self.plan.qkv_latent_func,
                on_attn_tp_slices=True,
            )
        else:
            if entry.input_move is not None:
                hidden_states = entry.input_move(
                    hidden_states=hidden_states,
                    forward_batch=forward_batch,
                )
            if entry.attn_input_adapter is not None:
                hidden_states = entry.attn_input_adapter(
                    hidden_states, forward_batch, self.plan.qkv_latent_func
                )
        stream.write(residual)
        if self.uses_row_transport(forward_batch):
            if stream.transport is not None:
                raise RuntimeError("cannot replace an unconsumed compute transport")
            transport = self.declaration.row_transport
            variant = self.plan.variant_for(forward_batch)
            ordinary = transport.rows[variant]
            overlapped = (
                transport.overlapped_rows.get(variant)
                if transport.overlapped_rows is not None
                else None
            )
            invocation = transport.bind(
                hidden_states, forward_batch, context, ordinary, overlapped
            )
            if not isinstance(invocation, ComputeTransport):
                raise TypeError("row transport must bind a ComputeTransport invocation")
            validate_invocation(invocation, ordinary, overlapped)
            stream.transport = (self, invocation)
            hidden_states = invocation.input
        return hidden_states, stream

    @property
    def fusions(self):
        return self.plan.fusions

    @property
    def incoming_residual_rows(self):
        return self.plan.incoming_residual_rows

    @property
    def input_on_attn_tp_slices(self):
        return self.plan.input_on_attn_tp_slices

    def prepare(self, hidden_states, forward_batch, *, cache=None, **call):
        """Finish the previous contribution and produce this stage's compute input.

        Args:
            hidden_states: Tensor or opaque owed-output handle belonging to this
                forward's residual stream. Do not unwrap or modify a partial sum.
            forward_batch: Batch owning the stream and selecting the prepared path.
            cache: FFN-only NPU weight cache prefetched on the FFN input path.
            **call: Read/adapter options: quant_format (attention, or an FFN
                declared with a quantizing read; non-empty only where
                reads_quantized holds for the batch, and only a request: a
                fusion that completes the sum with the read returns the bf16
                input, so the consumer must take either), and the attention-only
                post_residual_addition, capture_gathered and capture. capture is a callback on
                the producer's rows; capture_gathered is a collector on the
                attention's compute-input rows. A capture callback is
                called as capture(value, owned=bool): owned=True means
                value is fresh storage it may keep, and owned=False means it
                must copy before retaining.

        Returns:
            Compute input in the selected read's format (possibly quantized).
            Updates forward_batch.residual_stream with the resulting residual.
        """
        if cache is not None:
            call["cache"] = cache
        prepare = (
            self._prepare_attention
            if self.kind is StageKind.ATTENTION
            else self._prepare_input
        )
        hidden_states, forward_batch.residual_stream = prepare(
            hidden_states, stream_of(forward_batch), forward_batch, **call
        )
        return hidden_states

    def finish(self, hidden_states, forward_batch, *, update_context=None):
        """Hand this stage's output to the following stage: an attention's
        actual contribution, or an FFN's or a mixer's output with its sum
        completed or carried on. An FFN whose boundary has fusions (which may
        take a MoE finalize handoff) finishes through exit() instead."""
        if self.uses_row_transport(forward_batch):
            with self.exit(forward_batch, update_context=update_context) as output:
                return output.finish(hidden_states)
        if self.kind is StageKind.ATTENTION and self.plan.finishes_directly:
            produced = self.plan.path_for(forward_batch).output
            completion = (
                partial(produced.sum_impl.run, forward_batch=forward_batch)
                if produced.sum_impl is not None
                else None
            )
            if produced.always_partial:
                owed = DeclaredSum(produced.group, completion)
            else:
                owed = None
                if completion is not None:
                    hidden_states = completion(hidden_states)
            return stream_of(forward_batch).record(
                hidden_states,
                bind_update(produced.update, forward_batch, update_context),
                declared_sum=owed,
            )
        if self.kind is StageKind.FFN and self.plan.fusions is not None:
            raise RuntimeError(
                "an FFN whose boundary has fusions finishes through exit()"
            )
        return self.exit(forward_batch, update_context=update_context).finish(
            hidden_states
        )

    def outputs_on_cp_shards(self, forward_batch) -> bool:
        """Whether this batch's compute must return only this rank's CP rows,
        its sum complete (``StageDeclaration.output_on_cp_shards``)."""
        return self.declaration.output_on_cp_shards and self.plan.outputs_on_cp_shards(
            self.plan.variant_for(forward_batch)
        )

    def uses_row_transport(self, forward_batch) -> bool:
        """Whether this batch's compute runs through the declared row
        transport rather than the stage's own rows."""
        transport = self.declaration.row_transport
        return (
            transport is not None
            and transport.rows.get(self.plan.variant_for(forward_batch)) is not None
        )

    def transport_context(self, forward_batch):
        """Borrow this prepared compute's operand transport until finish()."""
        stream = stream_of(forward_batch)
        if stream.transport is None or stream.transport[0] is not self:
            raise RuntimeError("no prepared compute transport for this stage")
        return stream.transport[1]

    def exit(self, forward_batch, *, update_context=None):
        """Select and scope one FFN or single-stage mixer's output decision,
        for an FFN whose MoE may hand off its finalize (see finish()).

        Args:
            forward_batch: Active batch whose stream receives the compute result.

        Returns:
            A context manager publishing the producer's finalize choice during
            compute.
            Call its finish(output) exactly once after successful compute, including
            when compute is skipped for an empty input. It completes or carries work
            using the same decision rather than selecting a second path.
        """
        if self.uses_row_transport(forward_batch):
            return TransportExit(self, forward_batch, update_context=update_context)
        result = (
            self.plan.output.ffn_exit(
                forward_batch,
                stream=stream_of(forward_batch),
                update_context=update_context,
            )
            if self.kind is StageKind.FFN
            else self.plan.output.mixer_exit(
                forward_batch,
                stream=stream_of(forward_batch),
                update_context=update_context,
            )
        )
        return result

    def from_pp(self, tensors, forward_batch, *, allow_missing_residual: bool = False):
        """Restore the residual stream from a pipeline handoff.

        Args:
            tensors: PPProxyTensors containing hidden_states and, ordinarily, residual.
            forward_batch: Batch receiving a new stream.
            allow_missing_residual: Accept a handoff without the residual key for
                model paths that explicitly support it.

        Returns:
            The received output, complete: the sender completes every sum
            before transport (see residual_batch.to_pp), so where this stage's
            entry declares a sum its producer leaves, it takes the path for a
            sum already completed. A producer-written residual is
            reconstructed from the producer's declaration.
        """
        previous = self.declaration.previous
        hidden_states, residual = from_pp(
            tensors,
            # The producer's declaration says whether the stream arrives written.
            residual_in_hidden=previous is not None
            and (previous.update.applied_at_exit or previous.writes_at_handoff),
            allow_missing_residual=allow_missing_residual,
        )
        hidden_states, forward_batch.residual_stream = ResidualStream.from_handoff(
            hidden_states, residual, PLAIN_ADD
        )
        return hidden_states

    def capture_output(self, hidden_states, forward_batch, *, skip_empty=False):
        """Capture an output while preserving the caller's reduction timing.

        Args:
            hidden_states: Current stream output or opaque owed handle.
            forward_batch: Batch owning that stream.
            skip_empty: Return no snapshot for a known zero-row output buffer.

        Returns:
            (updated_handle, snapshot). Dynamic owed work is completed on the main
            contribution; a declared sum is reduced only on the snapshot copy.
            Always use updated_handle afterwards. Plain residual updates are required.
        """
        stream = stream_of(forward_batch)
        if skip_empty:
            storage = buffer(hidden_states)
            if storage is not None and storage.shape[0] == 0:
                return hidden_states, None
        if stream.pending is None or not isinstance(stream.pending.owed, DeclaredSum):
            hidden_states = stream.complete(hidden_states)
        return hidden_states, stream.snapshot(hidden_states)

    def complete_now(
        self,
        hidden_states,
        forward_batch,
        *,
        already_reduced=False,
        update_context=None,
    ):
        """Complete an FFN output outside exit(), including its residual update.

        already_reduced is for a producer kernel that fused the output sum.
        Row movement and residual write-back still belong to this boundary.
        """
        return self.plan.output.complete_now(
            hidden_states,
            stream_of(forward_batch),
            forward_batch,
            already_reduced=already_reduced,
            update_context=update_context,
        )

    def sum_part(self, hidden_states, forward_batch, group: SumGroup):
        """Complete the sum over ``group`` that one part of this FFN's output
        owes.

        For an FFN that builds the next stream itself (``writes_stream``) from
        several complete parts, normalizing each before combining them; the
        stream it hands to its exit is then complete.
        """
        if not self.declaration.update.writes_stream:
            raise RuntimeError(
                "only an FFN that writes the next stream itself sums its parts"
            )
        return sum_output(hidden_states, group, forward_batch, may_quantize=False)

    def branch_input(self, source, hidden_states, forward_batch):
        hidden_states, stream = branch.branch_input(
            self.plan,
            source.plan,
            hidden_states,
            stream_of(forward_batch),
            forward_batch,
        )
        forward_batch.residual_stream = stream
        return hidden_states

    def branch_output(self, hidden_states, forward_batch):
        return branch.branch_output(self.plan, hidden_states, forward_batch)

    def merge_branch(self, contribution, hidden_states, source, forward_batch):
        hidden_states, stream = branch.merge_branch(
            self.plan,
            contribution,
            hidden_states,
            stream_of(forward_batch),
            source.plan,
            forward_batch,
        )
        forward_batch.residual_stream = stream
        return hidden_states

    def _prepare_input(self, hidden_states, stream, forward_batch, **call):
        hidden_states, steps = self._select(hidden_states, forward_batch)
        return self._prepare(hidden_states, stream, forward_batch, steps, **call)

    def _select(self, hidden_states, forward_batch):
        """This call's path, looked up once the flags that select it are set:
        the stack's first stage starts a sequence-parallel batch. Publishes
        the rows LoRA reads for the stage's input."""
        plan = self.plan
        if self.kind is StageKind.ATTENTION:
            publish_attn_lora_rows(plan._publish_lora_layout)
            if (
                plan.paths.get(BatchVariant.SEQUENCE_PARALLEL) is not None
                and plan.enters_stack
            ):
                get_forward().set(
                    "sp_active",
                    layernorm_sp.runs_sp(
                        forward_batch.forward_mode, hidden_states.shape[0]
                    ),
                )
                if get_forward().sp_active:
                    hidden_states = layernorm_sp.sp_entry_scatter(hidden_states)
        steps = plan.path_for(forward_batch)
        if self.kind is StageKind.FFN:
            publish_ffn_lora_rows(plan._publish_lora_layout, steps.entry.input_rows)
            # Publish the MoE input layout for the Ascend allgather dispatcher:
            # a contiguous attention-TP slice vs. the gathered full DP shard.
            get_forward().set(
                "moe_input_attn_tp_sliced",
                TokenAxis.ATTN_TP in steps.entry.input_rows.sharded,
            )
        return hidden_states, steps

    def _prepare_attention(
        self,
        hidden_states: torch.Tensor,
        stream: ResidualStream,
        forward_batch: ForwardBatch,
        capture_gathered: Optional[AuxHiddenStateAccumulator] = None,
        post_residual_addition: Optional[torch.Tensor] = None,
        quant_format: str = "",
        capture: Optional[Callable] = None,
        read_context=None,
    ):
        # Aux consumers need a materialized output before the input norm.
        # Complete communication here, preserving the existing add+norm kernel
        # and its FP32 accumulation. Its residual result also supplies capture.
        capture_before_read = capture is not None and (
            (stream.residual is None and stream.pending is None)
            or post_residual_addition is not None
        )
        if capture is not None:
            hidden_states = stream.complete(hidden_states)
            if capture_before_read:
                # Embeddings precede enter; HF deepstack capture precedes the
                # extra addition. Neither is the residual returned by the read.
                value, previous = stream.export(hidden_states)
                if previous is None:
                    capture(value)
                else:
                    capture(value + previous, owned=True)
        hidden_states, steps = self._select(hidden_states, forward_batch)
        hidden_states, stream = self._prepare(
            hidden_states,
            stream,
            forward_batch,
            steps,
            quant_format=quant_format,
            post_residual_addition=post_residual_addition,
            read_context=read_context,
        )
        entry = steps.entry
        if capture is not None and not capture_before_read:
            value = stream.residual
            move = entry.capture_move
            if move is not None:
                value = move(value, forward_batch=forward_batch)
            keeps_input = entry.capture_preserves_residual
            capture(
                value,
                owned=entry.capture_move_allocates
                or (
                    move is None
                    and keeps_input is not None
                    and keeps_input(value, forward_batch)
                ),
            )
        if capture_gathered is not None:
            residual_value = stream.residual
            move = entry.input_move
            gathered_last_layer_output = (
                residual_value
                if move is None
                else move(
                    hidden_states=residual_value,
                    forward_batch=forward_batch,
                )
            )
            # Without a gather this is the mutable residual, so retention copies.
            capture_gathered.capture(
                gathered_last_layer_output,
                owned=entry.input_retainable
                or (
                    move is None
                    and entry.capture_preserves_residual is not None
                    and entry.capture_preserves_residual(residual_value, forward_batch)
                ),
            )
        return hidden_states, stream


def check_stage_producers(model: torch.nn.Module) -> None:
    """Reject a model whose stage producers complete their own output sums.

    In a layer built from stage boundaries, the boundary completes every sum a
    stage output owes. A submodule there constructed with
    ``reduce_results=True`` (a row-parallel projection, a MoE block) would
    have its output summed twice. Called once, after the model is built.
    """
    offenders = [
        f"{name}.{child_name}"
        for name, layer in model.named_modules()
        if any(isinstance(v, StageBoundary) for v in vars(layer).values())
        for child_name, child in layer.named_modules()
        if child_name and getattr(child, "reduce_results", False) is True
    ]
    if offenders:
        raise ValueError(
            "stage boundaries complete their producers' output sums, but these "
            f"submodules sum their own output: {', '.join(offenders[:8])}"
            + (f" (and {len(offenders) - 8} more)" if len(offenders) > 8 else "")
        )
