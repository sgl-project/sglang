from __future__ import annotations

import logging
import time
from contextlib import nullcontext
from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.kernels.ops.speculative.dspark.fp8_markov_walk import Fp8MarkovWalker
from sglang.kernels.ops.speculative.dspark.markov_walk import (
    MARKOV_RANK,
    MAX_BS,
    MAX_STEPS,
    MarkovWalker,
)
from sglang.srt.configs.draft_parallel import DraftParallelLayout
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.binding import megakernel_draft_sampler
from sglang.srt.kernel_plugins.nvidia.dspark_binding import (
    bind_dspark_draft_strategy,
)
from sglang.srt.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from sglang.srt.runtime_context import get_platform
from sglang.srt.speculative.dspark_components.dspark_block_accept_estimator import (
    block_accept_estimate_enabled,
)
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftNoise,
    DraftParams,
    ForceGreedy,
    draft_markov_block,
    resolve_draft_params_by_slot,
    select_draft_hidden_without_anchor,
    step_logits_width,
)
from sglang.srt.speculative.dspark_components.dspark_vp_shard import DsparkVpShard
from sglang.srt.speculative.online_acceptance_estimator import (
    OnlineAcceptanceEstimator,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.speculative.spec_utils import draft_tp_context
from sglang.srt.utils import is_xpu

if TYPE_CHECKING:
    from sglang.srt.sampling.sampling_params_pool import SamplingParamsTable

logger = logging.getLogger(__name__)

_is_xpu = is_xpu()


class DsparkDraftSampler:
    """The eager path's markov block, run as the draft cuda graph's tail."""

    verify_ids = None
    vp_size: int = 1

    def __init__(
        self,
        *,
        model,
        gamma,
        max_bs,
        device,
        noise: DraftNoise,
        tp_sync: SpecTpSync,
        greedy_draft: bool,
        sampling_params_table: SamplingParamsTable,
        sharded_accept: bool = False,
        out=None,
        buffers: Optional[DraftSamplerBuffers] = None,
        acceptance_estimator: Optional[OnlineAcceptanceEstimator] = None,
        markov_walker: Optional[MarkovWalker] = None,
        base_logits_layout: Optional[DraftParallelLayout] = None,
        fold_verify_ids: bool = False,
        verify_ids_out: Optional[torch.Tensor] = None,
    ):
        self.model = model
        self._base_logits_layout = base_logits_layout
        self.markov_head = model.markov_head
        self.gamma = int(gamma)
        self.sample_from_anchor = bool(model.sample_from_anchor)
        self.query_token_num = self.gamma if self.sample_from_anchor else self.gamma + 1
        self.max_bs = int(max_bs)
        if out is not None:
            assert out.shape == (self.max_bs * self.gamma,)
            assert out.dtype == torch.int64
            self.out = out
        else:
            self.out = torch.empty(
                (self.max_bs * self.gamma,), dtype=torch.int64, device=device
            )
        # [max_bs, gamma + 1] verify ids ([anchor | draft tokens]) written by the
        # graph tail, so the step skips its eager concat (SGLANG_OPT_DSV41_DSPARK_MID_FOLD).
        self.verify_ids: Optional[torch.Tensor] = None
        if envs.SGLANG_OPT_DSV41_DSPARK_MID_FOLD.get() or fold_verify_ids:
            if verify_ids_out is not None:
                assert verify_ids_out.shape == (self.max_bs, self.gamma + 1)
                assert verify_ids_out.dtype == torch.int64
                assert verify_ids_out.is_contiguous()
                self.verify_ids = verify_ids_out
            else:
                self.verify_ids = torch.empty(
                    (self.max_bs, self.gamma + 1), dtype=torch.int64, device=device
                )
        confidence_head = model.confidence_head
        self.acceptance_estimator = acceptance_estimator
        self.acceptance_features_out: Optional[torch.Tensor] = None
        if acceptance_estimator is not None:
            self.acceptance_features_out = torch.empty(
                (self.max_bs, self.gamma), dtype=torch.float32, device=device
            )
            self.confidence_out = torch.empty_like(self.acceptance_features_out)
            self.confidence_raw_out = None
        elif confidence_head is None:
            self.confidence_out = self.confidence_raw_out = None
        else:
            self.confidence_out = torch.empty(
                (self.max_bs, self.gamma), dtype=torch.float32, device=device
            )
            self.confidence_raw_out = torch.empty(
                (self.max_bs, self.gamma),
                dtype=confidence_head.proj.weight.dtype,
                device=device,
            )
        self.greedy_draft = greedy_draft
        self.sharded_accept = sharded_accept
        self._vp_shard = DsparkVpShard.for_head(self.model.lm_head)
        # Plugin samplers take a TP rank's shard of the step logits, not a VP rank's.
        is_vp_sharded_accept = sharded_accept and self._vp_shard is not None
        if self._vp_shard is not None and not (
            self._vp_shard.spans_replicas
            and self.markov_head is not None
            and self.markov_head.vocab_shard is not None
            and (sharded_accept or greedy_draft)
            and acceptance_estimator is None
        ):
            self._vp_shard = None
        self.vp_size = self._vp_shard.group.world_size if self._vp_shard else 1
        self._noise = noise
        self._tp_sync = tp_sync
        self.sampling_params_table = sampling_params_table
        self._force_greedy = ForceGreedy(device)
        step_logits_rows = self.vp_size * self.max_bs
        adopted = None
        if buffers is None:
            self.params = _make_draft_params(self.max_bs, device)
        else:
            assert buffers.greedy_draft == greedy_draft, "Draft buffer mode mismatch"
            self.params = buffers.params
            for name, tensor, dtype in (
                ("temperatures", self.params.temperatures, torch.float32),
                ("greedy_mask", self.params.greedy_mask, torch.bool),
                ("step_temperatures", self.params.step_temperatures, torch.float32),
            ):
                assert tensor.shape == (self.max_bs,), f"Invalid draft {name} shape"
                assert tensor.dtype == dtype, f"Invalid draft {name} dtype"
                assert tensor.device == self.out.device, f"Invalid draft {name} device"
                assert tensor.is_contiguous(), f"Draft {name} must be contiguous"
            if not greedy_draft:
                adopted = buffers.step_logits
                assert adopted is not None, "Sampling drafts require step logits"
                assert adopted.shape == (
                    step_logits_rows,
                    self.gamma,
                    _step_logits_width(self.model, self.sharded_accept),
                ), "Invalid draft step logits shape"
                assert adopted.dtype == self.markov_head.step_logits_dtype(
                    torch.bfloat16
                ), "Invalid draft step logits dtype"
                assert adopted.device == self.out.device, (
                    "Invalid draft step logits device"
                )
                assert adopted.is_contiguous(), "Draft step logits must be contiguous"
        bound_strategy = bind_dspark_draft_strategy(
            draft_model=self.model,
            gamma=self.gamma,
            max_bs=self.max_bs,
            greedy_draft=self.greedy_draft,
            noise=self._noise,
            draft_tokens=self.out,
            step_temperatures=self.params.step_temperatures,
            allocate_step_logits=lambda: (
                adopted
                if adopted is not None
                else _alloc_step_logits(
                    self.model,
                    step_logits_rows,
                    self.gamma,
                    self.sharded_accept,
                    self.out.device,
                )
            ),
            specialize=acceptance_estimator is None
            and self.vp_size == 1
            and not is_vp_sharded_accept,
        )
        self._draft_strategy = bound_strategy.strategy
        self.step_logits: Optional[torch.Tensor] = (
            bound_strategy.step_logits
            if bound_strategy.step_logits is not None
            else adopted
        )
        self._markov_walker = markov_walker
        if markov_walker is not None:
            self._init_markov_walker(markov_walker)

    def _init_markov_walker(self, walker: MarkovWalker) -> None:
        assert walker.gamma == self.gamma, (walker.gamma, self.gamma)
        if not self.greedy_draft:
            # The kernel writes bf16 logits and leaves temperature-0 rows' unwritten; a
            # mixed accept still reads them.
            shape = (self.max_bs, self.gamma, walker.vocab)
            if self.step_logits is None:
                self.step_logits = torch.zeros(
                    shape, dtype=torch.bfloat16, device=self.out.device
                )
            elif (
                self.step_logits.shape != shape
                or self.step_logits.dtype != torch.bfloat16
            ):
                # The verify graph may already have captured the adopted storage.
                raise ValueError("Incompatible step logits for INT8 Markov walk")
        if isinstance(walker, Fp8MarkovWalker):
            self.markov_head._derived_weight_cache_error = (
                "Online weight updates are not supported with FP8 Markov walk."
            )
        else:
            self.markov_head._derived_weight_cache_error = (
                "Online weight updates are not supported with "
                "SGLANG_DSPARK_OPT_INT8_MARKOV_WALK: the draft walks an int8 copy of the "
                "markov head made at startup."
            )

    def _step_logits(self, base_logits: torch.Tensor) -> torch.Tensor:
        if self.step_logits is None:
            # The runner's warmup calls the tail eagerly before capture.
            # torch.cuda's capture query raises on XPU builds.
            capturing = (
                torch.xpu.is_current_stream_capturing()
                if _is_xpu
                else torch.cuda.is_current_stream_capturing()
            )
            assert not capturing
            width = _step_logits_width(self.model, self.sharded_accept)
            self.step_logits = torch.zeros(
                (self.vp_size * self.max_bs, self.gamma, width),
                dtype=self.markov_head.step_logits_dtype(base_logits.dtype),
                device=base_logits.device,
            )
        return self.step_logits

    def prepare_step(self, *, bs: int, sampling_info) -> None:
        self._force_greedy.set(sampling_info.facts.all_greedy)

    def __call__(self, hidden_states, input_ids, req_pool_indices):
        bs = hidden_states.shape[0] // self.query_token_num
        resolve_draft_params_by_slot(
            self.sampling_params_table,
            req_pool_indices[:bs],
            force_greedy=self._force_greedy.flag,
            out=self.params,
        )
        if self.sample_from_anchor:
            model_hidden = hidden_states
            sample_hidden = hidden_states.view(bs, self.gamma, -1)
        else:
            model_hidden, sample_hidden = select_draft_hidden_without_anchor(
                hidden_states,
                bs=bs,
                gamma=self.gamma,
            )
        anchor = input_ids.view(bs, self.query_token_num)[:, 0]
        draft_tokens, confidence_features = self._draft_strategy.run(
            model_hidden=model_hidden,
            sample_hidden=sample_hidden,
            anchor_tokens=anchor,
            batch_size=bs,
            stock=self._markov_block,
        )
        if self.acceptance_estimator is not None:
            self.acceptance_estimator.predict(
                logits=self.step_logits[:bs],
                temperatures=self.params.step_temperatures[:bs],
                features_out=self.acceptance_features_out[:bs],
                predictions_out=self.confidence_out[:bs],
            )
        elif self.confidence_out is not None:
            confidence, confidence_raw = self.model.compute_confidence(
                anchor_tokens=anchor,
                draft_tokens=draft_tokens,
                confidence_features=confidence_features,
            )
            self.confidence_out[:bs].copy_(confidence)
            self.confidence_raw_out[:bs].copy_(confidence_raw)
        if self.verify_ids is not None:
            torch.cat(
                [anchor.view(bs, 1), self.out[: bs * self.gamma].view(bs, self.gamma)],
                dim=1,
                out=self.verify_ids[:bs],
            )

    def _markov_block(self, model_hidden, sample_hidden, anchor, bs: int):
        if self._vp_shard is not None:
            return self._vp_shard.draft_markov(
                self.model,
                model_hidden,
                anchor,
                bs,
                gamma=self.gamma,
                slot_rows=self.max_bs * self.gamma,
                step_temperatures=self.params.step_temperatures,
                noise=self._noise,
                tp_sync=self._tp_sync,
                step_logits=self._step_logits,
                out=self.out,
                greedy_draft=self.greedy_draft,
                sharded_accept=self.sharded_accept,
            )
        # A TARGET_LAYOUT draft keeps global MoE participation, while its DP
        # LM-head gather stays within attention TP via the layout resolved once
        # in target scope. Standalone callers leave base_logits_layout as None.
        logits_context = (
            nullcontext()
            if self._base_logits_layout is None
            else draft_tp_context(self._base_logits_layout)
        )
        with logits_context:
            base_logits, confidence_features = self.model.compute_base_logits(
                model_hidden
            )
        base_logits = base_logits.view(bs, self.gamma, -1)
        # bs is the padded graph bucket, a Python int: fixed per captured graph.
        if self._markov_walker is not None and self._markov_walker.supports(bs):
            draft_tokens = self._markov_walker.walk(
                base_logits=base_logits,
                anchor=anchor,
                temps=None if self.greedy_draft else self.params.step_temperatures[:bs],
                tokens_out=self.out[: bs * self.gamma],
                corrected_out=None if self.greedy_draft else self.step_logits[:bs],
            )
            # Every rank walks all the steps; rank 0's tokens are kept, as after each
            # step of the default walk.
            draft_tokens = self._tp_sync.sync(SpecTpSyncSite.DSPARK_DRAFT, draft_tokens)
            return draft_tokens, confidence_features
        draft_tokens, _ = draft_markov_block(
            markov_head=self.markov_head,
            base_logits=base_logits,
            anchor_tokens=anchor,
            draft_hidden=sample_hidden,
            step_temperatures=self.params.step_temperatures[:bs],
            noise=self._noise,
            tp_sync=self._tp_sync,
            logits_out=(
                None if self.greedy_draft else self._step_logits(base_logits)[:bs]
            ),
            greedy_draft=self.greedy_draft,
            sharded_accept=self.sharded_accept,
        )
        self.out[: draft_tokens.numel()].copy_(draft_tokens.reshape(-1))
        return draft_tokens, confidence_features


def _step_logits_width(model, sharded_accept: bool) -> int:
    if sharded_accept:
        return int(model.lm_head.num_embeddings_per_partition)
    # Unsharded base logits span the cropped vocab.
    return step_logits_width(model.markov_head, int(model.lm_head.org_vocab_size))


class DraftSamplerBuffers(msgspec.Struct, frozen=True):
    params: DraftParams
    step_logits: Optional[torch.Tensor]
    greedy_draft: bool


def _make_draft_params(max_bs: int, device) -> DraftParams:
    return DraftParams(
        temperatures=torch.ones((max_bs,), dtype=torch.float32, device=device),
        greedy_mask=torch.ones((max_bs,), dtype=torch.bool, device=device),
        step_temperatures=torch.zeros((max_bs,), dtype=torch.float32, device=device),
    )


def _alloc_step_logits(
    model, rows: int, gamma: int, sharded_accept: bool, device
) -> torch.Tensor:
    # Temperature-0 rows may be left unwritten, while mixed accept reads them.
    return torch.zeros(
        (rows, gamma, _step_logits_width(model, sharded_accept)),
        dtype=model.markov_head.step_logits_dtype(torch.bfloat16),
        device=device,
    )


def make_draft_sampler_buffers(
    *, model, gamma: int, max_bs: int, device, greedy_draft: bool, sharded_accept: bool
) -> DraftSamplerBuffers:
    step_logits = (
        None
        if greedy_draft
        else _alloc_step_logits(model, max_bs, gamma, sharded_accept, device)
    )
    return DraftSamplerBuffers(
        params=_make_draft_params(max_bs, device),
        step_logits=step_logits,
        greedy_draft=greedy_draft,
    )


def maybe_build_draft_sampler(
    *,
    draft_model,
    gamma: int,
    max_bs: int,
    device,
    tp_rank: int,
    noise: DraftNoise,
    greedy_draft: bool,
    tp_sync: SpecTpSync,
    sampling_params_table: SamplingParamsTable,
    sharded_accept: bool = False,
    out=None,
    buffers: Optional[DraftSamplerBuffers] = None,
    acceptance_estimator: Optional[OnlineAcceptanceEstimator] = None,
    base_logits_layout: Optional[DraftParallelLayout] = None,
    fold_verify_ids: bool = False,
    verify_ids_out: Optional[torch.Tensor] = None,
) -> Optional[DsparkDraftSampler]:
    """Build the graph-folded draft sampler, or None (reason logged) when the
    proposal must stay eager."""

    def _eager(reason):
        if tp_rank == 0:
            logger.info("DSpark draft proposal kept eager (reason=%s).", reason)
        return None

    if gamma <= 0:
        return _eager("gamma<=0")
    if draft_model.markov_head is None:
        return _eager("no markov head")
    markov_walker = None
    if envs.SGLANG_DSPARK_OPT_INT8_MARKOV_WALK.get():
        markov_walker = _build_int8_markov_walker(
            draft_model=draft_model,
            gamma=gamma,
            max_bs=min(max_bs, MAX_BS),
            device=device,
            seed=noise.key,
            megakernel=megakernel_draft_sampler(draft_model) is not None,
            online_estimator=acceptance_estimator is not None,
            tp_rank=tp_rank,
        )
    else:
        markov_walker = _maybe_build_fp8_markov_walker(
            draft_model=draft_model,
            gamma=gamma,
            max_bs=min(max_bs, MAX_BS),
            device=device,
            seed=noise.key,
            megakernel=megakernel_draft_sampler(draft_model) is not None,
            online_estimator=acceptance_estimator is not None,
            greedy_draft=greedy_draft,
            sharded_accept=sharded_accept,
            tp_rank=tp_rank,
        )
    sampler = DsparkDraftSampler(
        model=draft_model,
        gamma=gamma,
        max_bs=max_bs,
        device=device,
        noise=noise,
        tp_sync=tp_sync,
        greedy_draft=greedy_draft,
        sampling_params_table=sampling_params_table,
        sharded_accept=sharded_accept,
        out=out,
        buffers=buffers,
        acceptance_estimator=acceptance_estimator,
        markov_walker=markov_walker,
        base_logits_layout=base_logits_layout,
        fold_verify_ids=fold_verify_ids,
        verify_ids_out=verify_ids_out,
    )
    if tp_rank == 0:
        logger.info(
            "DSpark draft proposal (%s) folded into the draft cuda graph%s.",
            "greedy draft" if greedy_draft else "sampling",
            sampler._draft_strategy.log_suffix,
        )
    return sampler


def _int8_markov_walk_unsupported_reason(
    *,
    draft_model,
    megakernel: bool,
    online_estimator: bool,
    allow_padded_vocab: bool = False,
) -> Optional[str]:
    """None when the int8 kernel computes this drafter's default walk, up to the
    int8 weights and bf16 rounding; MarkovWalker checks the GPU, rank and gamma."""
    if megakernel:
        return "the NVIDIA megakernel plugin runs the draft sampler"
    if block_accept_estimate_enabled():
        return "the block-accept estimator reads greedy rows' step logits"
    if online_estimator:
        return "the online acceptance estimator reads greedy rows' step logits"
    head = draft_model.markov_head
    if head.step_logits_activation is not None:
        return "the walk samples base + bias, not its activation"
    if head.vocab_shard is not None:
        return "markov_w2 is vocab-sharded over the TP ranks"
    # The fused greedy step's test: the bias is exactly W2 W1[prev].
    if head.greedy_w2_weight() is None:
        return f"the {type(head).__name__} bias is not the markov_w2 GEMV"
    lm_head = draft_model.lm_head
    if not isinstance(lm_head, VocabParallelEmbedding):
        return f"lm_head is {type(lm_head).__name__}"
    vocab = int(lm_head.org_vocab_size)
    if head.vocab_size != vocab:
        return f"markov vocab {head.vocab_size} != lm_head vocab {vocab}"
    if not allow_padded_vocab and lm_head.num_embeddings_padded != vocab:
        # The kernel reads base logits with row stride V, not a cropped slice.
        return f"lm_head vocab is padded to {lm_head.num_embeddings_padded}"
    if lm_head.weight.dtype != torch.bfloat16:
        return f"lm_head is {lm_head.weight.dtype}, the kernel reads bf16 base logits"
    return None


def _build_int8_markov_walker(
    *,
    draft_model,
    gamma: int,
    max_bs: int,
    device,
    seed: int,
    megakernel: bool,
    online_estimator: bool,
    tp_rank: int,
) -> MarkovWalker:
    reason = _int8_markov_walk_unsupported_reason(
        draft_model=draft_model,
        megakernel=megakernel,
        online_estimator=online_estimator,
    )
    if reason is not None:
        raise ValueError(
            f"SGLANG_DSPARK_OPT_INT8_MARKOV_WALK cannot run this setup: {reason}."
        )
    tic = time.perf_counter()
    head = draft_model.markov_head
    walker = MarkovWalker(
        w1=head.markov_w1.weight.detach(),
        w2=head.greedy_w2_weight().detach(),
        gamma=gamma,
        max_bs=max_bs,
        device=device,
        seed=int(seed) ^ 0x517CC1B727220A95,
    )
    walker.warmup()
    if tp_rank == 0:
        logger.info(
            "Build DSpark int8 markov walk end. max_bs=%d, elapsed=%.2f s, "
            "mem usage=%.2f GB.",
            walker.max_bs,
            time.perf_counter() - tic,
            walker.memory_bytes() / (1 << 30),
        )
    return walker


def _maybe_build_fp8_markov_walker(
    *,
    draft_model,
    gamma: int,
    max_bs: int,
    device,
    seed: int,
    megakernel: bool,
    online_estimator: bool,
    greedy_draft: bool,
    sharded_accept: bool,
    tp_rank: int,
) -> Optional[Fp8MarkovWalker]:
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
    from sglang.srt.models.dspark import Qwen3DSparkModel

    plat = get_platform()
    if not (
        plat.is_cuda
        and plat.device_sm >= 89
        and isinstance(draft_model, Qwen3DSparkModel)
        and any(
            isinstance(getattr(m, "quant_method", None), Fp8LinearMethod)
            for m in draft_model.modules()
        )
    ):
        return None
    if (
        _int8_markov_walk_unsupported_reason(
            draft_model=draft_model,
            megakernel=megakernel,
            online_estimator=online_estimator,
            allow_padded_vocab=True,
        )
        is not None
    ):
        return None
    head = draft_model.markov_head
    vocab = int(draft_model.lm_head.org_vocab_size)
    w1_mod, w2 = getattr(head, "markov_w1", None), head.greedy_w2_weight()
    if (
        w1_mod is None
        or not (1 <= gamma <= MAX_STEPS and vocab >= 8 and vocab % 8 == 0)
        or w1_mod.weight.shape != (vocab, MARKOV_RANK)
        or w2.shape != (vocab, MARKOV_RANK)
        or (
            not greedy_draft
            and (
                _step_logits_width(draft_model, sharded_accept) != vocab
                or head.step_logits_dtype(torch.bfloat16) != torch.bfloat16
            )
        )
    ):
        return None
    tic = time.perf_counter()
    walker = Fp8MarkovWalker(
        w1=w1_mod.weight.detach(),
        w2=w2.detach(),
        gamma=gamma,
        max_bs=max_bs,
        device=device,
        seed=int(seed) ^ 0x517CC1B727220A95,
    )
    walker.warmup()
    if tp_rank == 0:
        logger.info(
            "Build DSpark fp8 markov walk end. max_bs=%d, elapsed=%.2f s, "
            "mem usage=%.2f GB.",
            walker.max_bs,
            time.perf_counter() - tic,
            walker.memory_bytes() / (1 << 30),
        )
    return walker
