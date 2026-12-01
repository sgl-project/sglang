# Copyright 2023-2025 SGLang Team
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
"""Capture-only native MTP/NextN hidden states without speculative decoding.

Runs the target checkpoint's native MTP/NextN draft model once per prefill
(EXTEND) batch in eager mode and attaches shifted post-norm hidden states to
``LogitsProcessorOutput.mtp_hidden_states`` for in-process consumers such as
``ForwardObserver`` plugins.

Shifted capture contract (aligned with SGLang NextN/EAGLE prefill extend):
- Row ``0`` of each request is zero padding.
- Row ``a`` (``1 <= a < L``) is the post-final-norm native MTP state computed
  from ``(input_ids[a], target_last_hidden[a - 1])`` under causal attention at
  shifted positions ``0 .. L - 2``.
- Chunked prefill carries the boundary vector ``MTP(input_ids[c], last_hidden[c - 1])``
  across chunks via the shared MTP KV cache so chunked and unchunked prefill
  produce identical per-token outputs.
"""

from __future__ import annotations

import dataclasses
import logging
import weakref
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.utils import (
    draft_model_build_scope,
    speculative_moe_a2a_backend_context,
    speculative_moe_backend_context,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.model_loader.weight_utils import get_pp_stage_load_group
from sglang.srt.speculative.draft_parallel import (
    model_draft_parallel_spec,
    resolve_draft_parallel_layout,
)
from sglang.srt.speculative.eagle_info import EagleDraftExtendInput
from sglang.srt.speculative.pp_draft_embedding import resolve_draft_embed_and_head
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import draft_pp_context, draft_tp_context

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


def _first_architecture(model_config: Any) -> Optional[str]:
    archs = getattr(getattr(model_config, "hf_config", None), "architectures", None)
    if not archs:
        return None
    return archs[0]


def validate_native_mtp_draft_config(
    *,
    target_model_config: ModelConfig,
    draft_model_config: ModelConfig,
) -> int:
    """Validate that the target checkpoint resolves to a native MTP/NextN draft.

    Returns the number of draft KV layers (at least 1). Raises ``ValueError`` if
    the target architecture has no native MTP/NextN mapping or declares zero MTP
    layers.
    """
    target_arch = _first_architecture(target_model_config)
    draft_arch = _first_architecture(draft_model_config)
    if draft_arch is None or draft_arch == target_arch:
        raise ValueError(
            "--enable-return-mtp-hidden-states requires a target model with a "
            f"native MTP/NextN architecture; {target_arch!r} has no native MTP "
            "draft mapping."
        )

    for cfg in (
        getattr(target_model_config, "hf_text_config", None),
        getattr(target_model_config, "hf_config", None),
    ):
        if cfg is None:
            continue
        for attr in ("mtp_num_hidden_layers", "num_nextn_predict_layers"):
            val = getattr(cfg, attr, None)
            if val is not None and int(val) <= 0:
                raise ValueError(
                    "--enable-return-mtp-hidden-states requires at least 1 native "
                    f"MTP layer, but target config has {attr}={val}."
                )

    num_layers = getattr(draft_model_config, "num_nextn_predict_layers", None)
    if num_layers is None:
        num_layers = getattr(draft_model_config, "num_hidden_layers", None) or 1
    num_layers = int(num_layers)
    if num_layers <= 0:
        raise ValueError(
            "--enable-return-mtp-hidden-states resolved invalid MTP layer count "
            f"{num_layers} for draft architecture {draft_arch!r}."
        )
    return num_layers


@dataclasses.dataclass(frozen=True)
class ReqShiftPlan:
    """Per-request shift bookkeeping for one prefill/mixed forward batch."""

    rid: str
    start: int
    length: int
    prefix_len: int
    is_decode: bool
    has_more_chunks: bool


def build_shifted_mtp_inputs(
    *,
    input_ids: torch.Tensor,
    reqs: Sequence[Any],
    extend_lens: Sequence[int],
    prefix_lens: Sequence[int],
    decoding_req_ids: Set[int],
    mm_input_embeds: Optional[torch.Tensor] = None,
    chunked_req: Optional[Any] = None,
    chunked_req_next_prompt_token: Optional[int] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[ReqShiftPlan]]:
    """Build left-shifted draft inputs without mutating ``input_ids`` or ``batch``.

    For each prefill request chunk covering ``[prefix_len, prefix_len + L)``:
    - ``draft_ids[0 .. L - 2] = input_ids[1 .. L - 1]``
    - ``draft_ids[L - 1]`` is ``req.fill_ids[prefix_len + L]`` when more prefill
      chunks follow (so the boundary state for the next chunk's first token is
      computed and written to KV cache), or ``0`` on the final chunk.
    """
    if len(reqs) != len(extend_lens) or len(reqs) != len(prefix_lens):
        raise ValueError(
            "Mismatched request metadata lengths for MTP capture: "
            f"reqs={len(reqs)}, extend_lens={len(extend_lens)}, "
            f"prefix_lens={len(prefix_lens)}."
        )

    draft_input_ids = torch.empty_like(input_ids)
    rotated_mm = (
        torch.empty_like(mm_input_embeds) if mm_input_embeds is not None else None
    )
    plans: List[ReqShiftPlan] = []
    tail_tokens: List[int] = []
    tail_positions: List[int] = []

    cursor = 0
    for req, extend_len, prefix_len in zip(reqs, extend_lens, prefix_lens):
        length = int(extend_len)
        prefix = int(prefix_len)
        is_decode = id(req) in decoding_req_ids

        if length <= 0:
            raise ValueError(
                f"Expected positive extend_len for req {req.rid}, got {length}."
            )

        end = cursor + length
        if length > 1:
            draft_input_ids[cursor : end - 1].copy_(input_ids[cursor + 1 : end])
            if rotated_mm is not None:
                rotated_mm[cursor : end - 1].copy_(mm_input_embeds[cursor + 1 : end])

        next_pos = prefix + length
        if is_decode:
            has_more_chunks = False
            tail_token = 0
        elif req is chunked_req and chunked_req_next_prompt_token is not None:
            has_more_chunks = True
            tail_token = int(chunked_req_next_prompt_token)
        else:
            origin_ids = getattr(req, "origin_input_ids", None)
            has_more_chunks = origin_ids is not None and len(origin_ids) > next_pos
            tail_token = int(origin_ids[next_pos]) if has_more_chunks else 0
        tail_tokens.append(tail_token)
        tail_positions.append(end - 1)
        plans.append(
            ReqShiftPlan(
                rid=req.rid,
                start=cursor,
                length=length,
                prefix_len=prefix,
                is_decode=is_decode,
                has_more_chunks=has_more_chunks,
            )
        )
        cursor = end

    if cursor != input_ids.shape[0]:
        raise ValueError(
            f"Sum of extend_lens ({cursor}) does not match input_ids length "
            f"({input_ids.shape[0]})."
        )

    if tail_positions:
        tail_idx = torch.tensor(
            tail_positions, dtype=torch.long, device=input_ids.device
        )
        tail_val = torch.tensor(
            tail_tokens, dtype=input_ids.dtype, device=input_ids.device
        )
        draft_input_ids.index_copy_(0, tail_idx, tail_val)

    return draft_input_ids, rotated_mm, plans


def assemble_shifted_mtp_hidden_states(
    *,
    raw_mtp_hidden: torch.Tensor,
    plans: Sequence[ReqShiftPlan],
    pending_boundary_hidden: Dict[str, torch.Tensor],
    reqs: Sequence[Any],
) -> torch.Tensor:
    """Shift raw MTP outputs right by 1 per request into the DMTP contract layout."""
    out = torch.zeros_like(raw_mtp_hidden)
    for req, plan in zip(reqs, plans):
        if plan.is_decode:
            continue

        start = plan.start
        end = start + plan.length

        if plan.prefix_len == 0:
            # Row 0 stays zero-initialized.
            pending_boundary_hidden.pop(plan.rid, None)
        else:
            carry = pending_boundary_hidden.pop(plan.rid, None)
            if carry is None:
                raise RuntimeError(
                    f"Request {plan.rid} entered MTP capture with "
                    f"prefix_len={plan.prefix_len} without a prior chunk boundary "
                    "state. Ensure --disable-radix-cache is active."
                )
            out[start].copy_(carry)

        if plan.length > 1:
            out[start + 1 : end].copy_(raw_mtp_hidden[start : end - 1])

        if plan.has_more_chunks:
            # Clone so the full batch tensor can be freed between chunks.
            pending_boundary_hidden[plan.rid] = raw_mtp_hidden[end - 1].clone()
            try:
                weakref.finalize(req, pending_boundary_hidden.pop, plan.rid, None)
            except TypeError:
                pass

    return out


class MTPHiddenCapturer:
    """Owns a capture-only native MTP draft worker attached to a target worker."""

    def __init__(
        self,
        *,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ) -> None:
        from sglang.srt.managers.tp_worker import TpModelWorker

        self.server_args = server_args
        self.gpu_id = gpu_id
        self.target_worker = target_worker
        self.speculative_algorithm = SpeculativeAlgorithm.from_string("NEXTN")
        self._pending_boundary_hidden: Dict[str, torch.Tensor] = {}

        target_runner = target_worker.model_runner
        draft_model_config = target_runner.spec_aux_config.draft_model_config
        if draft_model_config is None:
            raise RuntimeError(
                "Target ModelRunner did not resolve a native MTP draft_model_config "
                "for --enable-return-mtp-hidden-states."
            )

        self.parallel_layout = resolve_draft_parallel_layout(
            model_draft_parallel_spec(
                draft_model_config,
                spec_algorithm=self.speculative_algorithm,
            )
        )

        load_group = get_pp_stage_load_group()
        with (
            draft_tp_context(self.parallel_layout),
            draft_pp_context(),
            speculative_moe_backend_context(),
            speculative_moe_a2a_backend_context(),
            draft_model_build_scope(),
        ):
            self.draft_worker = TpModelWorker(
                server_args=server_args,
                gpu_id=gpu_id,
                nccl_port=nccl_port,
                is_draft_worker=True,
                context_length=target_runner.model_config.context_len,
                random_seed=target_worker.random_seed,
                load_group=load_group,
                spec_algorithm_override="NEXTN",
            )

        self.draft_runner = self.draft_worker.model_runner
        self._configure_draft_logits_processor()

        self.target_embed_and_head_shared = False
        if envs.SGLANG_ENABLE_EMBED_REPLICATION.get():
            self._share_target_embed_and_head()

    def _configure_draft_logits_processor(self) -> None:
        """Configure the capture-only draft model and its LogitsProcessor."""
        # Multi-stream HC native MTP models (Qwen4Exp, DeepSeek-V4) default to
        # returning uncontracted HC streams (and slicing to last token) for live
        # EAGLE/NextN serving; capture-only DMTP needs the full-sequence
        # contracted post-final-norm hidden states [num_tokens, hidden_size].
        self.draft_runner.model._capture_contracted_mtp_hidden = True
        logits_processor = getattr(self.draft_runner.model, "logits_processor", None)
        if logits_processor is not None:
            logits_processor.expected_aux_hidden_states = None
            logits_processor.keep_last_hidden_states = False

    def _share_target_embed_and_head(self) -> None:
        from sglang.srt.lora.layers import unwrap_lora_layer

        target_runner = self.target_worker.model_runner
        draft_model = self.draft_runner.model
        embed, head = resolve_draft_embed_and_head(
            target_model=target_runner.model,
            draft_model=draft_model,
            model_path=target_runner.model_config.model_path,
            revision=target_runner.model_config.revision,
            load_config=target_runner.load_config,
        )
        if hasattr(draft_model, "set_embed_and_head"):
            draft_model.set_embed_and_head(embed, head)
        elif hasattr(draft_model, "set_embed") and embed is not None:
            draft_model.set_embed(embed)

        target_lm_head = unwrap_lora_layer(
            getattr(target_runner.model, "lm_head", None)
        )
        if target_lm_head is not None and hasattr(
            draft_model, "set_lm_head_from_target"
        ):
            draft_model.set_lm_head_from_target(target_lm_head)
        self.target_embed_and_head_shared = True

    @property
    def preloaded_weights_bytes(self) -> int:
        return self.draft_worker.preloaded_weights_bytes

    @property
    def draft_parallel_layout(self):
        return self.parallel_layout

    def alloc_memory_pool(
        self,
        *,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        sampling_params_pool=None,
    ) -> None:
        self.draft_worker.alloc_memory_pool(
            memory_pool_config=memory_pool_config,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            sampling_params_pool=sampling_params_pool,
        )
        if not self.target_embed_and_head_shared:
            self._share_target_embed_and_head()

    def init_attention_backends(self) -> None:
        with (
            draft_pp_context(),
            draft_tp_context(self.parallel_layout),
            speculative_moe_backend_context(),
            speculative_moe_a2a_backend_context(),
        ):
            self.draft_worker.init_attention_backends()

    def init_cuda_graphs(self) -> None:
        # Capture-only prefill path runs purely eager: bind an EagerRunner
        # directly without capturing CUDA graphs or allocating decode graph
        # shared output buffers.
        from sglang.srt.model_executor.runner import EagerRunner

        with (
            draft_pp_context(),
            draft_tp_context(self.parallel_layout),
            speculative_moe_backend_context(),
            speculative_moe_a2a_backend_context(),
        ):
            eager_runner = EagerRunner(self.draft_runner, run_warmup=False)
            self.draft_runner.eager_runner = eager_runner
            self.draft_runner.prefill_cuda_graph_runner = eager_runner
            self.draft_runner.decode_cuda_graph_runner = None
            self.draft_runner.decode_cuda_graph_captured = False
            self.draft_runner.decode_cuda_graph_capture_bs = []
            self.draft_runner.graph_memory_usage = {}
            self.draft_runner.graph_time_usage = {}

    @torch.no_grad()
    def capture(
        self,
        batch: ScheduleBatch,
        forward_batch: ForwardBatch,
        logits_output: LogitsProcessorOutput,
    ) -> None:
        """Compute shifted native MTP hidden states for prefill tokens in-place."""
        if (
            not forward_batch.forward_mode.is_extend()
            or forward_batch.forward_mode.is_idle()
        ):
            return

        if logits_output.mtp_target_hidden_states is not None:
            target_hidden_states = logits_output.mtp_target_hidden_states
        elif logits_output.last_hidden_states is not None:
            target_hidden_states = logits_output.last_hidden_states
        else:
            target_hidden_states = logits_output.hidden_states
        if target_hidden_states is None:
            raise RuntimeError(
                "--enable-return-mtp-hidden-states requires full target hidden "
                "states on prefill, but target forward produced none."
            )

        decoding_req_ids = {id(req) for req in (batch.decoding_reqs or ())}
        extend_lens = forward_batch.extend_seq_lens_cpu
        prefix_lens = forward_batch.extend_prefix_lens_cpu
        if extend_lens is None or prefix_lens is None:
            raise RuntimeError(
                "Missing extend_seq_lens_cpu or extend_prefix_lens_cpu during "
                "MTP hidden state capture."
            )

        mm_input_embeds = getattr(logits_output, "mm_input_embeds", None)
        draft_input_ids, rotated_mm, plans = build_shifted_mtp_inputs(
            input_ids=forward_batch.input_ids,
            reqs=batch.reqs,
            extend_lens=extend_lens,
            prefix_lens=prefix_lens,
            decoding_req_ids=decoding_req_ids,
            mm_input_embeds=mm_input_embeds,
            chunked_req=getattr(batch, "chunked_req", None),
            chunked_req_next_prompt_token=getattr(
                batch, "chunked_req_next_prompt_token", None
            ),
        )

        if target_hidden_states.shape[0] != draft_input_ids.shape[0]:
            raise RuntimeError(
                "Target hidden states row count "
                f"({target_hidden_states.shape[0]}) does not match prefill token "
                f"count ({draft_input_ids.shape[0]})."
            )

        with (
            draft_pp_context(),
            draft_tp_context(self.parallel_layout),
            speculative_moe_backend_context(),
            speculative_moe_a2a_backend_context(),
        ):
            draft_forward_batch = ForwardBatch.init_new(
                batch,
                self.draft_runner,
                capture_hidden_mode=CaptureHiddenMode.FULL,
                return_hidden_states_before_norm=False,
                iteration_ids=forward_batch.iteration_ids,
            )
            draft_forward_batch.input_ids = draft_input_ids
            draft_forward_batch.spec_algorithm = self.speculative_algorithm
            draft_forward_batch.spec_info = EagleDraftExtendInput(
                hidden_states=target_hidden_states,
                num_tokens_per_req=1,
                num_tokens_for_logprob_per_req=1,
            )
            draft_forward_batch.return_logprob = False
            draft_forward_batch.top_logprobs_nums = None
            draft_forward_batch.token_ids_logprobs = None
            draft_forward_batch.input_candidate_selectors = None
            draft_forward_batch.multi_item_delimiter_indices = None
            draft_forward_batch.token_indices_to_pool = None
            if rotated_mm is not None:
                draft_forward_batch.mm_input_embeds = rotated_mm

            draft_logits_output = self.draft_runner.forward(
                draft_forward_batch
            ).logits_output

        raw_mtp_hidden = draft_logits_output.hidden_states
        if raw_mtp_hidden is None:
            raise RuntimeError(
                "Native MTP draft forward did not return hidden_states under "
                "CaptureHiddenMode.FULL."
            )
        if raw_mtp_hidden.shape[0] != draft_input_ids.shape[0]:
            raise RuntimeError(
                f"Native MTP draft returned {raw_mtp_hidden.shape[0]} rows for "
                f"{draft_input_ids.shape[0]} tokens."
            )

        logits_output.mtp_hidden_states = assemble_shifted_mtp_hidden_states(
            raw_mtp_hidden=raw_mtp_hidden,
            plans=plans,
            pending_boundary_hidden=self._pending_boundary_hidden,
            reqs=batch.reqs,
        )
