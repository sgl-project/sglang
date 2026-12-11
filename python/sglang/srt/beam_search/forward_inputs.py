# Copyright 2026 SGLang Team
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
"""Beam-only inputs a ForwardBatch carries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.beam_search import shared_context_attention
from sglang.srt.beam_search.trie_config import get_beam_trie_config
from sglang.srt.beam_search.trie_output_head import build_trie_row_levels
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.device import is_cuda

if TYPE_CHECKING:
    from sglang.srt.beam_search.shared_context_attention import BeamAttentionMetadata
    from sglang.srt.beam_search.shared_context_attention_variable_width import (
        VariableWidthBeamAttentionMetadata,
    )
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


@dataclass
class BeamForwardInputs:
    # Per-row SID codebook depths for trie-conditioned decode batches.
    trie_levels: Optional[torch.Tensor] = None
    # Shared-context attention metadata for all-beam decode batches.
    attention_metadata: Optional[
        BeamAttentionMetadata | VariableWidthBeamAttentionMetadata
    ] = None
    # Ask for the logits as the LM head wrote them, without an fp32 copy; the
    # LogitsProcessor decides whether it can.
    logits_in_lm_head_dtype: bool = False
    # Emit local vocabulary shards for the beam coordinator's group exchange.
    vocab_shards: bool = False


def beam_vocab_shards_enabled(model_runner: ModelRunner) -> bool:
    return (
        envs.SGLANG_ENABLE_BEAM_DECODE_GRAPH.get()
        and get_parallel().tp_size > 1
        # Candidate exchange uses the TP group, not a separate LM-head group.
        and get_parallel().lm_head_vp_size == 1
        and model_runner.device == "cuda"
        and is_cuda()
        and model_runner.lora_manager is None
        and not shared_context_attention.enabled()
        and get_beam_trie_config(model_runner.model_config) is None
    )


def _batch_uses_vocab_shards(batch: ScheduleBatch, model_runner: ModelRunner) -> bool:
    tail = batch.beam_tail
    if tail is None or not batch.forward_mode.is_decode():
        return False
    entries = tail.entries
    if not entries or len(entries) != tail.num_base_rows:
        return False
    if not beam_vocab_shards_enabled(model_runner) or model_runner.forward_observer:
        return False
    tp = get_parallel().tp_size
    width = entries[0].group.beam_width
    return (
        len(entries) % tp == 0
        and all(entry.group.beam_width == width for entry in entries)
        and 4 * width * tp < model_runner.model_config.vocab_size
    )


def asks_logits_in_lm_head_dtype(
    model_config: ModelConfig, *, runs_shared_context_attention: bool
) -> bool:
    """Whether a beam forward asks for its logits in the LM head's dtype: only a
    batch of beam requests runs shared-context attention, so no sampler reads its
    logits, and the selection of a model without a trie reads them in any dtype."""
    return (
        runs_shared_context_attention
        and envs.SGLANG_USE_BEAM_FAST_VOCAB_SELECTION.get()
        and get_beam_trie_config(model_config) is None
    )


def build_beam_forward_inputs(
    batch: ScheduleBatch, model_runner: ModelRunner
) -> Optional[BeamForwardInputs]:
    trie_levels = build_trie_row_levels(batch, model_runner)
    attention_metadata = shared_context_attention.build_metadata(batch, model_runner)
    vocab_shards = _batch_uses_vocab_shards(batch, model_runner)
    if trie_levels is None and attention_metadata is None and not vocab_shards:
        return None
    return BeamForwardInputs(
        vocab_shards=vocab_shards,
        trie_levels=trie_levels,
        attention_metadata=attention_metadata,
        logits_in_lm_head_dtype=asks_logits_in_lm_head_dtype(
            model_runner.model_config,
            runs_shared_context_attention=attention_metadata is not None,
        ),
    )
