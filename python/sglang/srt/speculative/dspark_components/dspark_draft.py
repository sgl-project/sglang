from __future__ import annotations

import bisect
import functools
from typing import TYPE_CHECKING, Callable, NamedTuple, Optional

import msgspec
import torch

from sglang.kernels.ops.speculative.dspark.dspark_draft_model import (
    MarkovGreedyStep,
)
from sglang.kernels.ops.speculative.dspark.markov_sample import (
    FOLD_STREAMED_MAX_ROWS,
    MarkovFold,
    MarkovSampleStep,
    markov_fold_step,
    use_fold,
)
from sglang.srt.configs.draft_parallel import DraftParallelSpec, DraftTPExecution
from sglang.srt.configs.model_execution import in_draft_model_scope
from sglang.srt.environ import envs
from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    enable_num_token_non_padded,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.sampling.sampling_params import _SAMPLING_EPS
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.draft_parallel import resolve_draft_parallel_layout
from sglang.srt.speculative.draft_worker_common import make_draft_input_v2
from sglang.srt.speculative.dspark_components.dspark_planner import VerifyWindow
from sglang.srt.speculative.online_acceptance_estimator import (
    OnlineAcceptanceEstimator,
)
from sglang.srt.speculative.spec_info import (
    SpeculativeAlgorithm,
    spec_scale_global_num_tokens,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.speculative.spec_utils import draft_tp_context
from sglang.srt.utils.device import async_h2d_tensor, is_pin_memory_available
from sglang.srt.utils.invariants import Bucket, Invariant, NotNaN, expect

if TYPE_CHECKING:
    from sglang.srt.models.dspark import BaseDSparkMarkovHead, VocabShard
    from sglang.srt.sampling.sampling_params_pool import SamplingParamsTable


# Draft step logits: NaN is a bug, but -inf is legitimate (masking).
_DRAFT_STEP_LOGITS = Invariant("dspark.draft.step_logits", Bucket.GUARD, NotNaN())


class DraftBlockResult(msgspec.Struct, frozen=True):
    draft_tokens: torch.Tensor
    corrected_logits: Optional[torch.Tensor]
    greedy_mask: torch.Tensor
    temperatures: torch.Tensor
    # Drafted by argmax: the sampling accept uses a one-hot draft distribution.
    greedy_draft: bool
    # Set when corrected_logits hold only this rank's padded vocab slice.
    vocab_shard: Optional[VocabShard] = None
    # The noise the block was drafted with; the sharded accept draws from it too.
    noise: Optional[DraftNoise] = None


class DraftForwardResult(msgspec.Struct, frozen=True):
    draft_block_ids: torch.Tensor
    raw_hidden: torch.Tensor
    draft_hidden_3d: torch.Tensor
    can_run_graph: bool


class DraftProposal(msgspec.Struct, frozen=True):
    draft_block_ids: torch.Tensor
    draft_block: DraftBlockResult
    # [bs, gamma]; None when the draft has no confidence head.
    confidence: Optional[torch.Tensor] = None
    confidence_raw: Optional[torch.Tensor] = None
    acceptance_features: Optional[torch.Tensor] = None
    folded: bool = False
    # [bs, gamma + 1] ``[anchor | draft tokens]`` from the draft graph tail; None
    # when the caller builds them.
    verify_ids: Optional[torch.Tensor] = None


def select_draft_hidden_without_anchor(
    hidden_states: torch.Tensor,
    *,
    bs: int,
    gamma: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    query_token_num = gamma + 1
    expected_rows = bs * query_token_num
    if hidden_states.shape[0] != expected_rows:
        raise RuntimeError(
            f"DSpark draft returned {hidden_states.shape[0]} hidden rows, "
            f"expected {expected_rows}."
        )
    hidden_by_query = hidden_states.view(bs, query_token_num, *hidden_states.shape[1:])
    selected = hidden_by_query[:, 1:].contiguous()
    return (
        selected.view(bs * gamma, *hidden_states.shape[1:]),
        selected.view(bs, gamma, -1),
    )


def make_next_draft_input(
    *,
    bonus_tokens: torch.Tensor,
    new_seq_lens: torch.Tensor,
    vocab_size: Optional[int] = None,
) -> DFlashDraftInputV2:
    # A NaN target row can yield an out-of-vocab bonus (the fused split-vocab argmax
    # does); the caller keeps the raw id so the request finishes as "NaN happened",
    # but the next draft step embeds this anchor before the host sees it.
    if vocab_size is not None:
        bonus_tokens = bonus_tokens.clamp(0, vocab_size - 1)
    return make_draft_input_v2(bonus_tokens=bonus_tokens, new_seq_lens=new_seq_lens)


def resolve_greedy_mask(
    *,
    bs: int,
    sampling_info,
    device: torch.device,
) -> torch.Tensor:
    if sampling_info is None:
        return torch.ones(bs, dtype=torch.bool, device=device)
    facts = getattr(sampling_info, "facts", None)
    if facts is not None:
        if facts.all_greedy:
            return torch.ones(bs, dtype=torch.bool, device=device)
        if not facts.any_greedy:
            return torch.zeros(bs, dtype=torch.bool, device=device)
    top_ks = getattr(sampling_info, "top_ks", None)
    temps = getattr(sampling_info, "temperatures", None)
    mask = torch.zeros(bs, dtype=torch.bool, device=device)
    if top_ks is not None:
        tk = top_ks.view(-1)[:bs].to(device=device)
        mask |= (tk == 0) | (tk == 1)
    if temps is not None:
        mask |= temps.view(-1)[:bs].to(device=device, dtype=torch.float32) < _SAMPLING_EPS
    return mask


class DraftParams(NamedTuple):
    temperatures: torch.Tensor
    greedy_mask: torch.Tensor
    # The temperature each step samples at: 0 on argmax rows.
    step_temperatures: torch.Tensor
    top_ps: Optional[torch.Tensor] = None
    top_ks: Optional[torch.Tensor] = None
    min_ps: Optional[torch.Tensor] = None
    # Unclamped target temperatures (1.0 on greedy/padded rows) so tiny valid
    # sampled requests (e.g. 2e-6) are never distorted by the 1e-5 draft clamp.
    target_temperatures: Optional[torch.Tensor] = None


@functools.cache
def _zero(device: torch.device) -> torch.Tensor:
    return torch.zeros((), dtype=torch.float32, device=device)


@functools.cache
def _one(device: torch.device) -> torch.Tensor:
    return torch.ones((), dtype=torch.float32, device=device)


def resolve_draft_params(
    *,
    sampling_info,
    bs: int,
    device: Optional[torch.device] = None,
    out: Optional[DraftParams] = None,
    reset_to_bs: Optional[int] = None,
) -> DraftParams:
    """Written into the ``[:bs]`` rows of ``out`` when given (the graph's
    static buffers), else into fresh tensors on ``device``. Rows ``[bs:clean_end]``
    are reset to neutral sampling defaults."""
    if out is not None:
        device = torch.device(out.temperatures.device)
        cap_bs = int(out.temperatures.shape[0])
        clean_end = cap_bs if reset_to_bs is None else min(int(reset_to_bs), cap_bs)
    else:
        device = torch.device(device)
        out = DraftParams(
            temperatures=torch.empty(bs, dtype=torch.float32, device=device),
            greedy_mask=torch.empty(bs, dtype=torch.bool, device=device),
            step_temperatures=torch.empty(bs, dtype=torch.float32, device=device),
            top_ps=torch.empty(bs, dtype=torch.float32, device=device),
            top_ks=torch.empty(bs, dtype=torch.int32, device=device),
            min_ps=torch.empty(bs, dtype=torch.float32, device=device),
            target_temperatures=torch.empty(bs, dtype=torch.float32, device=device),
        )
        cap_bs = clean_end = bs
    temperatures = out.temperatures[:bs]
    greedy_mask = out.greedy_mask[:bs]
    step_temperatures = out.step_temperatures[:bs]
    top_ps = None if out.top_ps is None else out.top_ps[:bs]
    top_ks = None if out.top_ks is None else out.top_ks[:bs]
    min_ps = None if out.min_ps is None else out.min_ps[:bs]
    target_temps = (
        None if out.target_temperatures is None else out.target_temperatures[:bs]
    )

    if sampling_info is None:
        if bs > 0:
            temperatures.fill_(1.0)
            greedy_mask.fill_(True)
            step_temperatures.zero_()
            if top_ps is not None:
                top_ps.fill_(1.0)
            if top_ks is not None:
                top_ks.fill_(-1)
            if min_ps is not None:
                min_ps.zero_()
            if target_temps is not None:
                target_temps.fill_(1.0)
    elif bs > 0:
        src_temps = sampling_info.temperatures.view(-1)[:bs]
        src_top_ps = getattr(sampling_info, "top_ps", None)
        src_top_ks = getattr(sampling_info, "top_ks", None)
        src_min_ps = getattr(sampling_info, "min_ps", None)
        if src_temps.is_cpu and device.type != "cpu":
            # Coalesce host-resident sampling params into a single pinned H2D transfer.
            packed_host = torch.empty(
                (4, bs),
                dtype=torch.int32,
                pin_memory=is_pin_memory_available(device),
            )
            packed_f32 = packed_host.view(torch.float32)
            packed_f32[0].copy_(src_temps.to(torch.float32))
            if src_top_ps is not None:
                packed_f32[1].copy_(src_top_ps.view(-1)[:bs].to(torch.float32))
            else:
                packed_f32[1].fill_(1.0)
            if src_top_ks is not None:
                packed_host[2].copy_(src_top_ks.view(-1)[:bs].to(torch.int32))
            else:
                packed_host[2].fill_(-1)
            if src_min_ps is not None:
                packed_f32[3].copy_(src_min_ps.view(-1)[:bs].to(torch.float32))
            else:
                packed_f32[3].zero_()
            staged_dev = async_h2d_tensor(packed_host, device)
            staged_f32 = staged_dev.view(torch.float32)
            raw_temps = staged_f32[0]
            dev_top_ps = staged_f32[1]
            dev_top_ks = staged_dev[2]
            dev_min_ps = staged_f32[3]
        else:
            raw_temps = src_temps.to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            dev_top_ps = (
                None
                if src_top_ps is None
                else src_top_ps.view(-1)[:bs].to(
                    device=device, dtype=torch.float32, non_blocking=True
                )
            )
            dev_top_ks = (
                None
                if src_top_ks is None
                else src_top_ks.view(-1)[:bs].to(
                    device=device, dtype=torch.int32, non_blocking=True
                )
            )
            dev_min_ps = (
                None
                if src_min_ps is None
                else src_min_ps.view(-1)[:bs].to(
                    device=device, dtype=torch.float32, non_blocking=True
                )
            )

        torch.clamp(raw_temps, min=1e-5, out=temperatures)
        facts = getattr(sampling_info, "facts", None)
        if facts is not None and facts.all_greedy:
            greedy_mask.fill_(True)
        elif facts is not None and not facts.any_greedy:
            greedy_mask.fill_(False)
        elif dev_top_ks is not None:
            greedy_mask.copy_(
                (dev_top_ks == 0) | (dev_top_ks == 1) | (raw_temps < _SAMPLING_EPS)
            )
        else:
            torch.lt(raw_temps, _SAMPLING_EPS, out=greedy_mask)
        torch.where(greedy_mask, _zero(device), temperatures, out=step_temperatures)
        if target_temps is not None:
            torch.where(
                greedy_mask,
                _one(device),
                raw_temps.clamp_min(1e-12),
                out=target_temps,
            )
        if top_ps is not None:
            if dev_top_ps is not None:
                top_ps.copy_(dev_top_ps)
            else:
                top_ps.fill_(1.0)
        if top_ks is not None:
            if dev_top_ks is not None:
                top_ks.copy_(dev_top_ks)
            else:
                top_ks.fill_(-1)
        if min_ps is not None:
            if dev_min_ps is not None:
                min_ps.copy_(dev_min_ps)
            else:
                min_ps.zero_()

    if bs < clean_end:
        out.temperatures[bs:clean_end].fill_(1.0)
        out.greedy_mask[bs:clean_end].fill_(False)
        out.step_temperatures[bs:clean_end].zero_()
        if out.top_ps is not None:
            out.top_ps[bs:clean_end].fill_(1.0)
        if out.top_ks is not None:
            out.top_ks[bs:clean_end].fill_(-1)
        if out.min_ps is not None:
            out.min_ps[bs:clean_end].zero_()
        if out.target_temperatures is not None:
            out.target_temperatures[bs:clean_end].fill_(1.0)

    return DraftParams(
        temperatures,
        greedy_mask,
        step_temperatures,
        top_ps,
        top_ks,
        min_ps,
        target_temps,
    )


def resolve_greedy_rows_by_slot(
    table: SamplingParamsTable,
    slots: torch.Tensor,
    *,
    force_greedy: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
) -> None:
    """The batch's clamped temperatures and greedy rows, read from its slots of the
    sampling table so a graph captures it; ``force_greedy`` ([1] bool) makes every
    row greedy at temperature 1. It is set for an all-greedy info: a greedy
    stand-in's rows are not in the table, and nothing reads a greedy row's
    temperature."""
    torch.clamp(table.temperatures(slots), min=1e-5, out=temperatures)
    temperatures.masked_fill_(force_greedy, 1.0)
    torch.le(table.top_ks(slots), 1, out=greedy_mask)
    greedy_mask.logical_or_(force_greedy)


def resolve_draft_params_by_slot(
    table: SamplingParamsTable,
    slots: torch.Tensor,
    *,
    force_greedy: torch.Tensor,
    out: DraftParams,
) -> None:
    """`resolve_draft_params` read from the batch's slots of the sampling table."""
    n = slots.shape[0]
    temperatures = out.temperatures[:n]
    greedy_mask = out.greedy_mask[:n]
    step_temperatures = out.step_temperatures[:n]
    raw_temps = table.temperatures(slots)
    raw_top_ks = table.top_ks(slots)
    torch.clamp(raw_temps, min=1e-5, out=temperatures)
    temperatures.masked_fill_(force_greedy, 1.0)
    torch.le(raw_top_ks, 1, out=greedy_mask)
    greedy_mask.logical_or_(force_greedy)
    torch.where(
        greedy_mask, _zero(temperatures.device), temperatures, out=step_temperatures
    )
    if out.target_temperatures is not None:
        torch.where(
            greedy_mask,
            _one(temperatures.device),
            raw_temps.clamp_min(1e-12),
            out=out.target_temperatures[:n],
        )
    if out.top_ps is not None:
        top_ps = out.top_ps[:n]
        top_ps.copy_(table.values[table.TOP_P].view(torch.float32)[slots])
        top_ps.masked_fill_(force_greedy, 1.0)
    if out.top_ks is not None:
        top_ks = out.top_ks[:n]
        top_ks.copy_(raw_top_ks)
        top_ks.masked_fill_(force_greedy, 1)
    if out.min_ps is not None:
        min_ps = out.min_ps[:n]
        min_ps.copy_(table.values[table.MIN_P].view(torch.float32)[slots])
        min_ps.masked_fill_(force_greedy, 0.0)


class ForceGreedy:
    """A draft graph's switch to draft every row greedily at temperature 1, set for
    an all-greedy sampling info; written only when it flips."""

    def __init__(self, device):
        self.flag = torch.zeros((1,), dtype=torch.bool, device=device)
        self._value = False

    def set(self, value: bool) -> None:
        if value != self._value:
            self.flag.fill_(value)
            self._value = value


# XORed into the server seed so the draft noise differs from other samplers'.
_DRAFT_NOISE_DOMAIN = 0x2D2A9C317E44B1F3


def draft_noise_key(random_seed: int) -> int:
    return (int(random_seed) ^ _DRAFT_NOISE_DOMAIN) & 0x7FFFFFFFFFFFFFFF


class DraftNoise(msgspec.Struct, frozen=True):
    """Philox key of the draft noise, and a GPU counter each block advances."""

    key: int
    offset: torch.Tensor


def step_logits_width(
    markov_head: BaseDSparkMarkovHead, base_width: int, sharded_accept: bool = False
) -> int:
    # Kept step logits are gathered whole over a sharded vocab, unless the
    # sharded accept reads them on the shards.
    if markov_head.vocab_shard is None or sharded_accept:
        return base_width
    return markov_head.vocab_size


def _draft_step(
    markov_head: BaseDSparkMarkovHead,
    prev_tokens: torch.Tensor,
    base_logits: torch.Tensor,
    *,
    hidden_states: Optional[torch.Tensor],
    state: Optional[torch.Tensor],
    temperatures: torch.Tensor,
    noise: DraftNoise,
    step: int,
    logits_out: Optional[torch.Tensor],
    sharded_accept: bool,
    sm120_fold: Optional[tuple[torch.Tensor, torch.Tensor]],
    last_step: bool,
    keep_local_logits: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    activation = markov_head.step_logits_activation
    # The fused kernel has no vocab mask, and softcap rounding can tie its argmax.
    if (
        activation is None
        and logits_out is None
        and len(prev_tokens) == 1
        and markov_head.step_vocab_limit is None
        and markov_head.step_softcap is None
    ):
        # One greedy row, no logits kept: one kernel does the GEMV, add and argmax.
        w2_weight = markov_head.greedy_w2_weight()
        # The kernel reads one w2 row per base-logit column.
        if w2_weight is not None and w2_weight.shape[0] == base_logits.shape[-1]:
            tokens = MarkovGreedyStep.execute(
                base_logits=base_logits,
                prev_embeds=markov_head.get_prev_embeddings(prev_tokens),
                w2_weight=w2_weight,
            )
            return tokens, state
    if sm120_fold is not None:
        latent, state = markov_head.step_latent(
            prev_tokens, hidden_states=hidden_states, state=state
        )
        tokens = markov_fold_step(
            base_logits=base_logits,
            fold=MarkovFold(latent=latent, weight=sm120_fold[0], bias=sm120_fold[1]),
            keep_in_l2=not last_step,
            temperatures=temperatures,
            key=noise.key,
            offset=noise.offset,
            step=step,
            step_dtype=markov_head.step_logits_dtype(base_logits.dtype),
            logits_out=logits_out,
            has_sampled_rows=None if logits_out is not None else False,
            softcap=markov_head.step_softcap,
            vocab_limit=markov_head.step_vocab_limit,
        )
        return tokens, state
    # A folded step passes its latents as bias; the sampling kernel computes the bias.
    folded = (
        markov_head.step_fold(prev_tokens, hidden_states=hidden_states, state=state)
        if sharded_accept and activation is None
        else None
    )
    if folded is None:
        fold = None
        bias, state = markov_head.step_bias(
            prev_tokens, hidden_states=hidden_states, state=state
        )
    else:
        bias, fold, state = folded
    step_dtype = markov_head.step_logits_dtype(base_logits.dtype)
    if activation is not None:
        # The sampler adds the bias itself; activate the sum, rounded to the step
        # dtype as the sampler would round it, and add nothing.
        refined = base_logits.to(torch.float32, copy=True)
        refined[:, : bias.shape[1]] += bias.float()
        base_logits = activation(refined.to(step_dtype))
        bias = torch.zeros_like(bias)
    shard = markov_head.vocab_shard
    sharded = (
        {}
        if shard is None
        else dict(
            vocab_start=shard.start,
            gather=shard.gather.gather_stacked,
            gather_logits=(
                None if sharded_accept or keep_local_logits else shard.gather
            ),
        )
    )
    tokens = MarkovSampleStep.execute(
        base_logits=base_logits,
        bias=bias,
        temperatures=temperatures,
        key=noise.key,
        offset=noise.offset,
        step=step,
        step_dtype=step_dtype,
        logits_out=logits_out,
        # Rows sample at their temperatures only when the step logits are kept.
        has_sampled_rows=None if logits_out is not None else False,
        softcap=markov_head.step_softcap,
        vocab_limit=markov_head.step_vocab_limit,
        **({} if fold is None else {"fold": fold}),
        **sharded,
    )
    return tokens, state


def draft_markov_block(
    *,
    markov_head,
    base_logits: torch.Tensor,
    anchor_tokens: torch.Tensor,
    draft_hidden: Optional[torch.Tensor],
    step_temperatures: torch.Tensor,
    noise: DraftNoise,
    tp_sync: SpecTpSync,
    logits_out: Optional[torch.Tensor] = None,
    greedy_draft: bool = False,
    sharded_accept: bool = False,
    keep_local_logits: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Returns the drafted tokens and the [bs, gamma, width] step logits, written
    to ``logits_out`` or allocated here; width is the vocab, or this rank's vocab
    shard with ``sharded_accept``. A greedy draft keeps no logits.
    ``keep_local_logits`` (a vocab-sharded head) writes this rank's
    [bs, gamma, partition] slice to ``logits_out`` instead of gathering it."""
    bs, gamma = base_logits.shape[:2]
    if not greedy_draft and logits_out is None:
        width = step_logits_width(markov_head, base_logits.shape[-1], sharded_accept)
        logits_out = torch.empty(
            (bs, gamma, width),
            dtype=markov_head.step_logits_dtype(base_logits.dtype),
            device=base_logits.device,
        )
    state = markov_head.init_state(draft_hidden)
    prev_tokens = anchor_tokens.long()
    draft_tokens = []
    sm120_fold = (
        markov_head.fold_gemv()
        if 0 < bs <= FOLD_STREAMED_MAX_ROWS
        and gamma > 0
        and markov_head.step_logits_activation is None
        and markov_head.vocab_shard is None
        and not sharded_accept
        else None
    )
    for step in range(gamma):
        step_base = base_logits[:, step]
        step_out = None if greedy_draft else logits_out[:, step]
        if (
            sm120_fold is not None
            and step == 0
            and not use_fold(
                base_logits=step_base,
                weight=sm120_fold[0],
                bias=sm120_fold[1],
                logits_out=step_out,
            )
        ):
            sm120_fold = None
        prev_tokens, state = _draft_step(
            markov_head,
            prev_tokens,
            step_base,
            hidden_states=None if draft_hidden is None else draft_hidden[:, step],
            state=state,
            temperatures=step_temperatures,
            noise=noise,
            step=step,
            logits_out=step_out,
            sharded_accept=sharded_accept,
            sm120_fold=sm120_fold,
            last_step=step == gamma - 1,
            keep_local_logits=keep_local_logits,
        )
        prev_tokens = tp_sync.sync(SpecTpSyncSite.DSPARK_DRAFT, prev_tokens)
        draft_tokens.append(prev_tokens)
    if greedy_draft:
        return torch.stack(draft_tokens, dim=1), None
    noise.offset.add_(1)
    return torch.stack(draft_tokens, dim=1), logits_out


def sample_draft_block(
    *,
    base_logits: torch.Tensor,
    anchor_tokens: torch.Tensor,
    draft_hidden: Optional[torch.Tensor],
    sampling_info,
    markov_head,
    noise: DraftNoise,
    device: torch.device,
    tp_sync: SpecTpSync,
    greedy_draft: bool,
    sharded_accept: bool = False,
) -> DraftBlockResult:
    params = resolve_draft_params(
        sampling_info=sampling_info, bs=base_logits.shape[0], device=device
    )
    draft_tokens, step_logits = draft_markov_block(
        markov_head=markov_head,
        base_logits=base_logits,
        anchor_tokens=anchor_tokens,
        draft_hidden=draft_hidden,
        step_temperatures=params.step_temperatures,
        noise=noise,
        tp_sync=tp_sync,
        greedy_draft=greedy_draft,
        sharded_accept=sharded_accept,
    )
    return DraftBlockResult(
        draft_tokens=draft_tokens,
        corrected_logits=(
            None if greedy_draft else expect(_DRAFT_STEP_LOGITS, step_logits)
        ),
        greedy_mask=params.greedy_mask,
        temperatures=params.temperatures,
        greedy_draft=greedy_draft,
        vocab_shard=markov_head.vocab_shard if sharded_accept else None,
        noise=noise if sharded_accept else None,
    )


class DraftBlockProposer:
    deferred_draft_kv = None

    def __init__(
        self,
        *,
        draft_model,
        draft_model_runner,
        gamma: int,
        mask_token_id: int,
        draft_block_spec_info,
        tp_sync: SpecTpSync,
        random_seed: int,
        greedy_draft: bool,
        sharded_accept: bool = False,
        dp_moe_sync: bool = False,
        acceptance_estimator: Optional[OnlineAcceptanceEstimator] = None,
    ) -> None:
        self.draft_model = draft_model
        self.draft_model_runner = draft_model_runner
        self._acceptance_estimator = acceptance_estimator
        self.gamma = gamma
        self.sample_from_anchor = bool(draft_model.sample_from_anchor)
        self.query_token_num = self.gamma if self.sample_from_anchor else self.gamma + 1
        self._mask_token_id = mask_token_id
        self._draft_block_spec_info = draft_block_spec_info
        self._tp_sync = tp_sync
        self._greedy_draft = greedy_draft
        self._sharded_accept = sharded_accept
        self._noise = DraftNoise(
            key=draft_noise_key(random_seed),
            offset=torch.zeros(
                1, dtype=torch.int64, device=self.draft_model_runner.device
            ),
        )
        self._draft_sampler = None
        self._dp_moe_sync = dp_moe_sync
        # A local logits subphase, separate from the MoE model's global layout.
        self._base_logits_layout = resolve_draft_parallel_layout(
            DraftParallelSpec(
                tp_execution=(
                    DraftTPExecution.SINGLE_GROUP
                    if dp_moe_sync
                    else DraftTPExecution.TARGET_LAYOUT
                )
            )
        )
        # SGLANG_DSPARK_DEFER_CONTEXT_KV's draft KV store, set by its attach_draft.
        self.deferred_draft_kv = None
        # Persistent (bs, gamma) mask-token buffer: only column 0 (the bonus
        # token) changes per step, so avoid a fresh torch.full every decode.
        self._draft_block_ids_buf: Optional[torch.Tensor] = None
        self._num_token_non_padded = (
            torch.empty((1,), dtype=torch.int32, device=self.draft_model_runner.device)
            if enable_num_token_non_padded()
            else None
        )
        # The count last written into _num_token_non_padded (written only here).
        self._num_token_non_padded_value: Optional[int] = None
        self._dp_meta_host: Optional[torch.Tensor] = None
        self._dp_meta_device: Optional[torch.Tensor] = None
        self._dp_meta_copied: list = []
        self._dp_meta_slot = 0

    @property
    def noise(self) -> DraftNoise:
        return self._noise

    def attach_draft_sampler(self, draft_sampler) -> None:
        self._draft_sampler = draft_sampler

    def _base_logits_context(self):
        return draft_tp_context(self._base_logits_layout)

    @in_draft_model_scope
    def propose(
        self,
        *,
        batch: ScheduleBatch,
        draft_input: DFlashDraftInputV2,
        verify_window: VerifyWindow,
        bs: int,
        device: str,
        target_model,
        sampling_info,
        anchor_prepared: bool = False,
        before_forward: Optional[Callable] = None,
    ) -> DraftProposal:
        embed_module = unwrap_lora_layer(
            self.draft_model.embed_tokens
            if (
                not self.sample_from_anchor
                or getattr(self.draft_model, "_glm_dspark_quarot_config", None)
                is not None
            )
            else target_model.get_input_embeddings()
        )
        draft_sampler = self._draft_sampler
        fwd = self._run_forward(
            batch=batch,
            draft_input=draft_input,
            verify_window=verify_window,
            bs=bs,
            embed_module=embed_module,
            draft_sampler=draft_sampler,
            sampling_info=sampling_info,
            anchor_prepared=anchor_prepared,
            before_forward=before_forward,
        )
        draft_block_ids = fwd.draft_block_ids

        confidence = confidence_raw = acceptance_features = verify_ids = None
        folded = False
        if (
            envs.SGLANG_DSPARK_FOLDED_PROPOSAL.get()
            and draft_sampler is not None
            and fwd.can_run_graph
        ):
            folded = True
            if sampling_info is not None and not sampling_info.facts.all_greedy:
                draft_sampler.gather_step_logits(bs)
            draft_block = DraftBlockResult(
                draft_tokens=draft_sampler.out[: bs * self.gamma].view(bs, self.gamma),
                corrected_logits=(
                    None if self._greedy_draft else draft_sampler.step_logits[:bs]
                ),
                greedy_mask=draft_sampler.params.greedy_mask[:bs],
                temperatures=draft_sampler.params.temperatures[:bs],
                greedy_draft=self._greedy_draft,
                vocab_shard=(
                    self.draft_model.markov_head.vocab_shard
                    if self._sharded_accept
                    else None
                ),
                noise=self._noise if self._sharded_accept else None,
            )
            if draft_sampler.acceptance_features_out is not None:
                confidence = draft_sampler.confidence_out[:bs]
                acceptance_features = draft_sampler.acceptance_features_out[:bs]
            elif draft_sampler.confidence_out is not None:
                confidence = draft_sampler.confidence_out[:bs]
                confidence_raw = draft_sampler.confidence_raw_out[:bs]
            if draft_sampler.verify_ids is not None:
                verify_ids = draft_sampler.verify_ids[:bs]
        else:
            with self._base_logits_context():
                base_logits, confidence_features = self.draft_model.compute_base_logits(
                    fwd.raw_hidden
                )
                base_logits = base_logits.view(bs, self.gamma, -1)
            draft_block = sample_draft_block(
                base_logits=base_logits,
                anchor_tokens=draft_block_ids[:, 0],
                draft_hidden=fwd.draft_hidden_3d,
                sampling_info=sampling_info,
                markov_head=self.draft_model.markov_head,
                noise=self._noise,
                device=device,
                tp_sync=self._tp_sync,
                greedy_draft=self._greedy_draft,
                sharded_accept=self._sharded_accept,
            )
            if self._acceptance_estimator is not None:
                acceptance_features, confidence = self._acceptance_estimator.predict(
                    logits=draft_block.corrected_logits,
                    temperatures=torch.where(
                        draft_block.greedy_mask, 0.0, draft_block.temperatures
                    ),
                )
            elif self.draft_model.confidence_head is not None:
                confidence, confidence_raw = self.draft_model.compute_confidence(
                    anchor_tokens=draft_block_ids[:, 0],
                    draft_tokens=draft_block.draft_tokens,
                    confidence_features=confidence_features,
                )
        proposal_block_ids = (
            draft_block_ids
            if self.sample_from_anchor
            else draft_block_ids[:, : self.gamma].contiguous()
        )
        return DraftProposal(
            draft_block_ids=proposal_block_ids,
            draft_block=draft_block,
            confidence=confidence,
            confidence_raw=confidence_raw,
            acceptance_features=acceptance_features,
            folded=folded,
            verify_ids=verify_ids,
        )

    def run_idle_participation(self, batch: ScheduleBatch) -> None:
        if not self._dp_moe_sync or batch.global_num_tokens is None:
            return
        device = self.draft_model_runner.device
        empty_long = torch.empty((0,), dtype=torch.int64, device=device)
        idle_batch = ForwardBatch(
            forward_mode=ForwardMode.IDLE,
            batch_size=0,
            input_ids=empty_long,
            req_pool_indices=empty_long,
            seq_lens=empty_long,
            out_cache_loc=empty_long,
            seq_lens_sum=0,
            seq_lens_cpu=torch.empty((0,), dtype=torch.int64),
            positions=empty_long,
            spec_algorithm=SpeculativeAlgorithm.DSPARK,
            spec_info=self._draft_block_spec_info,
            capture_hidden_mode=CaptureHiddenMode.NULL,
        )
        # Hand-built batch bypasses ForwardBatch.init_new: rebind the write
        # loc to the draft's kernel-facing ids (no-op on plain pools).
        self.draft_model_runner.runner_ids.bind_own_plan(idle_batch)
        self._fill_dp_moe_sync_metadata(idle_batch, batch)
        with torch.inference_mode():
            self.draft_model_runner.forward(idle_batch)

    def draft_block_ids_view(self, *, bs: int, device) -> torch.Tensor:
        """The ``[bs, query_token_num]`` draft input ids: mask tokens past column 0."""
        buf = self._draft_block_ids_buf
        if buf is None or buf.shape[0] < bs or buf.device != torch.device(device):
            buf = torch.full(
                (bs, self.query_token_num),
                int(self._mask_token_id),
                dtype=torch.long,
                device=device,
            )
            self._draft_block_ids_buf = buf
        return buf[:bs]

    def _run_forward(
        self,
        *,
        batch: ScheduleBatch,
        draft_input: DFlashDraftInputV2,
        verify_window: VerifyWindow,
        bs: int,
        embed_module,
        sampling_info,
        draft_sampler=None,
        anchor_prepared: bool = False,
        before_forward: Optional[Callable] = None,
    ) -> DraftForwardResult:
        gamma = self.gamma
        query_token_num = self.query_token_num
        prefix_lens = batch.seq_lens
        positions_2d = verify_window.positions_2d

        draft_block_ids = self.draft_block_ids_view(bs=bs, device=prefix_lens.device)
        if not anchor_prepared:
            draft_block_ids[:, 0].copy_(draft_input.bonus_tokens.view(-1))
        draft_positions = positions_2d[:, :query_token_num].reshape(-1)

        draft_owns_embed = envs.SGLANG_DSPARK_EMBED_IN_GRAPH.get() and hasattr(
            self.draft_model, "forward_embed"
        )
        draft_input_embeds: Optional[torch.Tensor] = None
        if not draft_owns_embed:
            noise_embedding = embed_module(draft_block_ids)
            draft_input_embeds = noise_embedding.view(-1, noise_embedding.shape[-1])

        if not self.draft_model_runner.attn_backend.needs_cpu_seq_lens:
            draft_seq_lens_cpu = None
            draft_seq_lens_sum = None
        elif batch.seq_lens_cpu is not None:
            draft_seq_lens_cpu = batch.seq_lens_cpu + query_token_num
            draft_seq_lens_sum = int(draft_seq_lens_cpu.sum())
        else:
            raise RuntimeError("DSpark decode expected batch.seq_lens_cpu, got None")

        draft_num_tokens = bs * query_token_num
        draft_forward_batch = ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=bs,
            input_ids=draft_block_ids.flatten(),
            req_pool_indices=batch.req_pool_indices,
            seq_lens=prefix_lens,
            out_cache_loc=None,
            seq_lens_sum=draft_seq_lens_sum,
            seq_lens_cpu=draft_seq_lens_cpu,
            # Hand-built batch bypasses init_new: carry the scheduler's host
            # length bound so mirrorless replay prep can narrow its copies.
            max_seq_len_host=getattr(batch, "max_seq_len_host", None),
            positions=draft_positions,
            input_embeds=draft_input_embeds,
            spec_algorithm=SpeculativeAlgorithm.DSPARK,
            spec_info=self._draft_block_spec_info,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            global_num_token_non_padded=self._num_token_non_padded,
            global_num_token_non_padded_cpu=draft_num_tokens,
        )
        verify_window.iteration_ids.bind(
            draft_forward_batch,
            self.draft_model_runner.runner_ids,
            cols=slice(0, query_token_num),
        )
        self._fill_dp_moe_sync_metadata(draft_forward_batch, batch)
        graph_runner = self.draft_model_runner.decode_cuda_graph_runner
        runs_graph = graph_runner is not None and graph_runner.can_run_graph(
            draft_forward_batch
        )
        if draft_sampler is not None:
            draft_sampler.prepare_step(bs=bs, sampling_info=sampling_info)
        # A megakernel runtime's round passes its own; the stock round's is the store's.
        if before_forward is None and self.deferred_draft_kv is not None:
            before_forward = self.deferred_draft_kv.before_draft_forward
        if before_forward is not None:
            before_forward(
                graph_bs=(
                    graph_runner.capture_bs[
                        bisect.bisect_left(graph_runner.capture_bs, bs)
                    ]
                    if runs_graph
                    else None
                ),
                reqs=batch.reqs,
            )
        with torch.inference_mode():
            draft_out = self.draft_model_runner.forward(draft_forward_batch)
        # before_draft_forward took runs_graph as whether the graph writes the staging.
        assert before_forward is None or draft_out.can_run_graph == runs_graph
        logits_output = draft_out.logits_output
        raw_hidden = logits_output.hidden_states
        if raw_hidden is None:
            raise RuntimeError("DSpark draft model returned no hidden states.")
        if self.sample_from_anchor:
            expected_rows = bs * gamma
            if raw_hidden.shape[0] != expected_rows:
                raise RuntimeError(
                    f"DSpark draft returned {raw_hidden.shape[0]} hidden rows, "
                    f"expected {expected_rows}."
                )
            model_hidden = raw_hidden
            draft_hidden_3d = raw_hidden.view(bs, gamma, -1)
        else:
            model_hidden, draft_hidden_3d = select_draft_hidden_without_anchor(
                raw_hidden,
                bs=bs,
                gamma=gamma,
            )
        return DraftForwardResult(
            draft_block_ids=draft_block_ids,
            raw_hidden=model_hidden,
            draft_hidden_3d=draft_hidden_3d,
            can_run_graph=draft_out.can_run_graph,
        )

    def _fill_dp_moe_sync_metadata(
        self, forward_batch: ForwardBatch, batch: ScheduleBatch
    ) -> None:
        # The dense DSpark draft still reuses the target batch's graph tier.
        # Set graph eligibility before the DP-MoE-only metadata early return.
        forward_batch.can_run_decode_cuda_graph = batch.can_run_decode_cuda_graph
        forward_batch.is_extend_in_batch = batch.is_extend_in_batch
        forward_batch.dp_spec_prefill_coordination_applied = (
            batch.dp_spec_prefill_coordination_applied
        )
        device = self.draft_model_runner.device
        num_tokens = forward_batch.input_ids.numel()
        if self._num_token_non_padded is not None:
            if self._num_token_non_padded_value != num_tokens:
                self._num_token_non_padded.fill_(num_tokens)
                self._num_token_non_padded_value = num_tokens
            forward_batch.num_token_non_padded = self._num_token_non_padded
        forward_batch.num_token_non_padded_cpu = num_tokens
        if not self._dp_moe_sync or batch.global_num_tokens is None:
            return
        # Graph bucket selection uses the raw per-rank request counts.  Keep
        # them separate from global_num_tokens_cpu below, which is scaled into
        # draft-token units for DP/MoE synchronization.
        forward_batch.original_global_num_tokens_cpu = batch.global_num_tokens
        if batch.dp_spec_prefill_coordination_applied:
            gnt = batch.global_num_tokens
            gnt_logprob = batch.global_num_tokens_for_logprob
        else:
            gnt, gnt_logprob = spec_scale_global_num_tokens(
                self._draft_block_spec_info,
                batch.global_num_tokens,
                batch.global_num_tokens_for_logprob,
            )
        num_tokens = forward_batch.input_ids.numel()
        forward_batch.global_num_token_non_padded_cpu = num_tokens
        forward_batch.global_num_tokens_cpu = gnt
        forward_batch.global_num_tokens_for_logprob_cpu = gnt_logprob
        if self._num_token_non_padded is not None:
            forward_batch.global_num_token_non_padded = self._num_token_non_padded
        (
            forward_batch.global_num_tokens_gpu,
            forward_batch.global_num_tokens_for_logprob_gpu,
        ) = self._stage_dp_meta(gnt, gnt_logprob, device)
        if (
            envs.SGLANG_OPT_DSV41_DRAFT_DP_LOCAL_ROUTER.get()
            and not batch.dp_spec_prefill_coordination_applied
        ):
            from sglang.srt.layers.dp_attention import dp_moe_pad_rows_enabled

            if dp_moe_pad_rows_enabled():
                forward_batch.dp_moe_live_rows = forward_batch.global_num_tokens_gpu.to(
                    torch.int32
                )

    def _stage_dp_meta(
        self, gnt: list, gnt_logprob: list, device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dp = len(gnt)
        if self._dp_meta_host is None or self._dp_meta_host.shape[2] != dp:
            self._dp_meta_host = torch.empty(
                (2, 2, dp),
                dtype=torch.int64,
                pin_memory=is_pin_memory_available(device),
            )
            self._dp_meta_device = torch.empty(
                (2, 2, dp), dtype=torch.int64, device=device
            )
            self._dp_meta_copied = [None, None]
        slot = self._dp_meta_slot
        self._dp_meta_slot ^= 1
        # Rewrite a pinned slot only after its previous H2D has run.
        copied = self._dp_meta_copied[slot]
        if copied is not None:
            copied.synchronize()
        host = self._dp_meta_host[slot]
        rows = host.numpy()
        rows[0] = gnt
        rows[1] = gnt_logprob
        dev = self._dp_meta_device[slot]
        dev.copy_(host, non_blocking=True)
        if copied is None:
            copied = torch.get_device_module(device).Event()
            self._dp_meta_copied[slot] = copied
        copied.record()
        return dev[0], dev[1]
