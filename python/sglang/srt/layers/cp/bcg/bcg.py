# Copyright 2023-2026 SGLang Team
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

"""Breakable CUDA graph helpers for context-parallel prefill."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Optional

import torch

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
    resolving_view,
)
from sglang.srt.layers.cp.base import (
    ContextParallelStrategyKind,
    CPAttentionBackendKind,
    get_cp_strategy_kind,
)
from sglang.srt.layers.cp.padding import get_cp_padding_align_size
from sglang.srt.layers.cp.utils import (
    cp_gather_after_forward,
    cp_shard_position_ids,
    cp_split_before_forward,
    prepare_cp_forward,
)
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.model_interfaces import (
    CPBoundedTailLogits,
    CPLogitsInputs,
)
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
        PrefillCudaGraphRunner,
    )
    from sglang.srt.server_args import ServerArgs


def filter_prefill_cp_bcg_capture_num_tokens(
    capture_num_tokens: list[int], server_args: ServerArgs
) -> list[int]:
    """Keep only token buckets where the selected CP strategy can run."""
    from sglang.srt.layers.cp.bcg import get_cp_bcg_input_type

    input_type = get_cp_bcg_input_type(
        ContextParallelStrategyKind.from_string(resolving_view(server_args).cp_strategy)
    )
    min_num_tokens = input_type.min_capture_tokens(
        resolved_view(server_args).attn_cp_size
    )
    filtered = [size for size in capture_num_tokens if size >= min_num_tokens]
    if not filtered:
        raise ValueError(
            "Prefill CP breakable CUDA graph requires at least one token bucket "
            f">= {min_num_tokens}, but got {capture_num_tokens}."
        )
    return filtered


def _slice_output_rows(output: Any, num_tokens: int) -> Any:
    if output is None:
        return None
    if torch.is_tensor(output) or isinstance(output, PPProxyTensors):
        return output[:num_tokens]
    if isinstance(output, tuple):
        return tuple(_slice_output_rows(item, num_tokens) for item in output)
    if isinstance(output, list):
        return [_slice_output_rows(item, num_tokens) for item in output]
    raise TypeError(f"Unsupported prefill CP BCG output: {type(output)}")


@dataclass
class PrefillCPBCGInput:
    """Fixed-address CP-local inputs and per-bucket replay state."""

    input_embeds: torch.Tensor
    positions: torch.Tensor
    bucket_local_tokens: Dict[int, int] = field(default_factory=dict)
    live_local_tokens: int = 0
    # CP-local rows an eager pipeline stage exchanges for the live batch.
    eager_local_tokens: int = 0
    supports_max_context_size = False

    @classmethod
    def create(cls, runner: PrefillCudaGraphRunner) -> PrefillCPBCGInput:
        if cls is PrefillCPBCGInput:
            from sglang.srt.layers.cp.bcg import get_cp_bcg_input_type

            backend, _ = attention_backends_of(
                resolved_view(runner.model_runner.server_args)
            )
            return get_cp_bcg_input_type(
                get_cp_strategy_kind(), CPAttentionBackendKind.from_string(backend)
            ).create(runner)
        with torch.device(runner.device):
            return cls(
                input_embeds=torch.zeros(
                    (
                        runner.max_num_tokens,
                        runner.model_runner.model_config.hidden_size,
                    ),
                    dtype=runner.model_runner.dtype,
                ),
                positions=torch.zeros(
                    (runner.max_num_tokens,),
                    dtype=torch.int64,
                ),
            )

    def allows_replay(self, batch_size, num_tokens, prefix_lens, contains_mm_inputs):
        return True

    def model_positions(self, forward_batch):
        # No override: retain the runner's existing model/mRoPE selection.
        return None

    def model_input_ids(self, forward_batch):
        return forward_batch.input_ids

    @staticmethod
    def supports(server_args: ServerArgs) -> bool:
        return True

    @staticmethod
    def min_capture_tokens(cp_size: int) -> int:
        return cp_size

    def _max_local_tokens(self, extend_seq_lens: Any) -> int:
        raise NotImplementedError

    def required_local_tokens(self, extend_seq_lens: Any) -> Optional[int]:
        """Return the largest aligned local shard, uniformly across CP ranks."""
        if extend_seq_lens is None or len(extend_seq_lens) == 0:
            return None
        max_local_tokens = self._max_local_tokens(extend_seq_lens)
        align_size = get_cp_padding_align_size()
        return (max_local_tokens + align_size - 1) // align_size * align_size

    def select_replay_bucket(
        self,
        *,
        num_tokens: int,
        required_local_tokens: int,
        capture_num_tokens: list[int],
        max_padding_factor: int,
    ) -> Optional[int]:
        """Return the smallest global capture whose CP-local rows fit."""
        max_num_tokens = num_tokens * max_padding_factor
        for bucket in capture_num_tokens:
            if bucket < num_tokens:
                continue
            if bucket > max_num_tokens:
                break
            captured_local_tokens = self.bucket_local_tokens.get(bucket)
            if (
                captured_local_tokens is not None
                and required_local_tokens <= captured_local_tokens
            ):
                return bucket
        return None

    def select_replay_bucket_for_batch(
        self,
        *,
        num_tokens: int,
        extend_seq_lens: Any,
        capture_num_tokens: list[int],
        max_padding_factor: int,
    ) -> Optional[int]:
        required_local_tokens = self.required_local_tokens(extend_seq_lens)
        if required_local_tokens is None:
            return None
        return self.select_replay_bucket(
            num_tokens=num_tokens,
            required_local_tokens=required_local_tokens,
            capture_num_tokens=capture_num_tokens,
            max_padding_factor=max_padding_factor,
        )

    def prepare(
        self,
        runner: PrefillCudaGraphRunner,
        forward_batch: ForwardBatch,
        *,
        static_num_tokens: int,
        capture: bool,
    ) -> None:
        """Shard global prefill inputs into fixed-address CP-local buffers."""
        # Replay batches may reuse a ForwardBatch object whose metadata was
        # built for a different request layout. Always rebuild before sharding.
        forward_batch.attn_cp_metadata = None
        prepare_cp_forward(forward_batch)
        metadata = forward_batch.attn_cp_metadata
        if hasattr(metadata, "per_rank_actual_token"):
            self.eager_local_tokens = int(
                metadata.per_rank_actual_token[get_parallel().attn_cp_rank]
            )

        captured_local_tokens = None
        if not capture:
            try:
                captured_local_tokens = self.bucket_local_tokens[static_num_tokens]
            except KeyError as exc:
                raise RuntimeError(
                    "Missing CP-local capture capacity for global prefill bucket "
                    f"{static_num_tokens}"
                ) from exc

            # Breakable graph segments retain their captured row geometry when
            # a smaller live batch reuses the same global token bucket.
            metadata = forward_batch.attn_cp_metadata
            if hasattr(metadata, "per_rank_actual_token"):
                live_physical_tokens = max(metadata.per_rank_actual_token)
                if live_physical_tokens > captured_local_tokens:
                    raise RuntimeError(
                        f"Live batch needs {live_physical_tokens} local CP rows, "
                        f"but global prefill bucket {static_num_tokens} has "
                        f"captured capacity {captured_local_tokens}"
                    )
                cp_size = len(metadata.per_rank_actual_token)
                metadata.per_rank_actual_token = [captured_local_tokens] * cp_size
                metadata.max_rank_len = [captured_local_tokens] * cp_size

        raw_tokens = int(forward_batch.extend_num_tokens)
        global_positions = forward_batch.positions[:raw_tokens]
        is_first_pp_rank = runner.model_runner.pp_group.is_first_rank
        model = runner.model_runner.model
        prepare_cp_inputs = getattr(model, "prepare_cp_inputs", None)
        if (
            not capture
            and forward_batch.contains_mm_inputs()
            and callable(prepare_cp_inputs)
        ):
            saved_input_ids = forward_batch.input_ids
            saved_positions = forward_batch.positions
            saved_input_embeds = forward_batch.input_embeds
            try:
                # Slice to live global tokens so multimodal embedding injection
                # and placeholder ID normalization operate on exact unpadded
                # extents while mutating static_forward_batch.input_ids[:raw_tokens]
                # in place for downstream interleave ID reads.
                forward_batch.input_ids = saved_input_ids[:raw_tokens]
                forward_batch.positions = global_positions
                forward_batch.input_embeds = None
                global_input_embeds, prepared_positions, _ = prepare_cp_inputs(
                    forward_batch
                )
            finally:
                forward_batch.input_ids = saved_input_ids
                forward_batch.positions = saved_positions
                forward_batch.input_embeds = saved_input_embeds
            if prepared_positions is not None:
                global_positions = prepared_positions[:raw_tokens]
            if global_input_embeds is not None:
                local_input_embeds, local_positions = cp_split_before_forward(
                    global_input_embeds,
                    global_positions,
                    forward_batch,
                )
            else:
                local_input_embeds = None
                local_positions = cp_shard_position_ids(global_positions, forward_batch)
        elif is_first_pp_rank:
            global_input_ids = forward_batch.input_ids[:raw_tokens]
            global_input_embeds = model.get_input_embeddings()(global_input_ids)
            local_input_embeds, local_positions = cp_split_before_forward(
                global_input_embeds,
                global_positions,
                forward_batch,
            )
        else:
            # Later pipeline stages take the previous stage's CP-local hidden
            # states (the PP proxy), so only the positions are sharded here.
            local_input_embeds = None
            local_positions = cp_shard_position_ids(global_positions, forward_batch)
        live_local_tokens = int(local_positions.shape[0])

        if capture:
            captured_local_tokens = live_local_tokens
            self.bucket_local_tokens[static_num_tokens] = captured_local_tokens
        else:
            assert captured_local_tokens is not None
            if live_local_tokens > captured_local_tokens:
                raise RuntimeError(
                    f"Live batch needs {live_local_tokens} local CP rows, but global "
                    f"prefill bucket {static_num_tokens} has captured capacity "
                    f"{captured_local_tokens}"
                )

        if captured_local_tokens > self.input_embeds.shape[0]:
            raise RuntimeError(
                f"CP-local capture needs {captured_local_tokens} rows, but the "
                f"fixed input buffer has capacity {self.input_embeds.shape[0]}"
            )

        positions = self.positions[:captured_local_tokens]
        positions.zero_()
        positions[:live_local_tokens].copy_(local_positions)
        if local_input_embeds is not None:
            input_embeds = self.input_embeds[:captured_local_tokens]
            input_embeds.zero_()
            input_embeds[:live_local_tokens].copy_(local_input_embeds)
            forward_batch.input_embeds = input_embeds
        else:
            forward_batch.input_embeds = None
        forward_batch.positions = positions
        self.live_local_tokens = live_local_tokens


def execute_prefill_cp_bcg(
    runner: PrefillCudaGraphRunner,
    forward_batch: ForwardBatch,
    static_forward_batch: ForwardBatch,
    static_num_tokens: int,
    raw_num_tokens: int,
    **kwargs,
):
    """Replay a CP-local body and run the global gather/logits tail eagerly."""
    # Importing a runner submodule while server arguments are being resolved
    # executes runner/__init__.py, which imports this module through the prefill
    # runner. Defer the runtime-only dependency until runner initialization has
    # completed to keep the server-argument compatibility check acyclic.
    from sglang.srt.model_executor.runner.shape_key import ShapeKey

    cp_input = runner.prefill_cp_bcg_input
    assert cp_input is not None
    model = runner.model_runner.model
    with runner._prefill_forward_context(
        static_forward_batch,
        num_tokens=static_num_tokens,
        raw_num_tokens=raw_num_tokens,
    ):
        local_output = runner.backend.replay(
            ShapeKey(size=static_num_tokens),
            static_forward_batch,
            **kwargs,
        )

        if not model.pp_group.is_last_rank:
            # A middle stage returns its PP proxy (aux hidden states, if any,
            # are packed inside it). Send the rows an eager stage would send,
            # so the next stage may replay or run eagerly on the same shard.
            return _slice_output_rows(local_output, cp_input.eager_local_tokens)

        local_output = _slice_output_rows(local_output, cp_input.live_local_tokens)
        capture_aux_hidden_states = getattr(model, "capture_aux_hidden_states", False)
        aux_hidden_states = None
        if capture_aux_hidden_states:
            hidden_states, aux_hidden_states = local_output
        else:
            hidden_states = local_output

        hidden_states = cp_gather_after_forward(
            hidden_states,
            static_forward_batch,
            torch.cuda.current_stream(),
        )
        hidden_states = _slice_output_rows(hidden_states, raw_num_tokens)
        if aux_hidden_states is not None:

            def gather_aux(aux):
                return _slice_output_rows(
                    cp_gather_after_forward(
                        aux, static_forward_batch, torch.cuda.current_stream()
                    ),
                    raw_num_tokens,
                )

            if torch.is_tensor(aux_hidden_states):
                aux_hidden_states = gather_aux(aux_hidden_states)
            else:
                aux_hidden_states = [gather_aux(aux) for aux in aux_hidden_states]

        # Mirror the DSV4 outer forward and the eager CP runner: the body
        # returns (normalized hidden states, pre-mHC-head hidden states).
        logits_kwargs = {}
        if isinstance(hidden_states, tuple):
            hidden_states, hidden_states_before_norm = hidden_states
            if aux_hidden_states is None:
                logits_kwargs["hidden_states_before_norm"] = hidden_states_before_norm
        if (
            static_forward_batch.mm_input_embeds is not None
            and forward_batch.mm_input_embeds is None
        ):
            forward_batch.mm_input_embeds = static_forward_batch.mm_input_embeds
        logits_input_ids = (
            static_forward_batch.input_ids[:raw_num_tokens]
            if forward_batch.contains_mm_inputs()
            else forward_batch.input_ids
        )
        logits_inputs = CPLogitsInputs(logits_input_ids, forward_batch)
        if isinstance(model, CPBoundedTailLogits):
            logits_inputs = model.prepare_cp_logits_inputs(
                logits_input_ids, forward_batch
            )

        output = model.logits_processor(
            logits_inputs.input_ids,
            hidden_states,
            model.lm_head,
            logits_inputs.logits_metadata,
            aux_hidden_states,
            **logits_kwargs,
        )
        if logits_inputs.hidden_states_token_indices is not None:
            output.hidden_states_token_indices = (
                logits_inputs.hidden_states_token_indices
            )
        return output
