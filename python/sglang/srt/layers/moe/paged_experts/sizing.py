"""K, the experts per MoE layer resident on the GPU, with ``--paged-experts-num-resident auto``
(see "Choosing K" in the paged experts docs). Layers are built with K = top_k; the KV cache's aim
is applied as ``--max-total-tokens``, and after the KV cache is allocated the expert slots take
what the static budget has left, in one allocation for all layers.
"""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from typing import List, Optional

import torch

from sglang.srt.runtime_context import (
    get_context,
    get_mm,
    get_model,
    get_schedule,
)

logger = logging.getLogger(__name__)

_GIB = 1 << 30


@dataclass
class KVFloor:
    tokens: int  # what the KV cache aims to hold
    minimum: int  # what it must hold: one full-length request, or --max-total-tokens
    requests: Optional[
        int
    ]  # full-length requests aimed for; None with --max-total-tokens
    source: str  # the flags they come from, for the log and errors
    hard: bool  # set by the user: fail if the KV cache cannot hold ``minimum``


def _requests_set() -> Optional[int]:
    """--max-running-requests if the user set it, else None: a value SGLang resolves itself
    (DeepSeek-V4's default) caps the request pool, but is no target for the KV cache."""
    schedule = get_schedule()
    if not schedule._max_running_requests_explicitly_set:
        return None
    return schedule.max_running_requests


def kv_floor(model_context_len: int) -> KVFloor:
    schedule = get_schedule()
    if schedule.max_total_tokens is not None:
        mtt = schedule.max_total_tokens
        return KVFloor(mtt, mtt, None, "--max-total-tokens", True)
    requests = _requests_set() or 1
    hard = get_model().context_length is not None
    context = "--context-length" if hard else "the model's context"
    # In whole pages: the KV cache rounds down to them, and one request must still fit.
    page = schedule.page_size
    request = -(-model_context_len // page) * page
    return KVFloor(
        request * requests,
        request,
        requests,
        f"{context} {model_context_len} x {requests} request(s)",
        hard,
    )


def static_budget_bytes(kv_configurator, pre_model_load_memory: float) -> int:
    """What is left of the static budget (``--mem-fraction-static``): free memory less the
    non-static slack and the multimodal reserve, as the KV configurator measures it (its other
    terms are for multi-GPU and post-capture KV sizing, which paged experts do not run)."""
    from sglang.srt.mem_cache.kv_cache_configurator import mm_runtime_reservation_gb
    from sglang.srt.utils.device import get_available_gpu_memory

    gc.collect()
    free_gb = get_available_gpu_memory(kv_configurator.device, kv_configurator.gpu_id)
    slack_gb = pre_model_load_memory * (1 - get_schedule().mem_fraction_static)
    mm_gb = mm_runtime_reservation_gb(
        is_multimodal=kv_configurator.model_config.is_multimodal,
        mm_feature_transport=get_mm().mm_feature_transport,
    )
    return int((free_gb - slack_gb - mm_gb) * _GIB)


def _mamba_charge(slots: int, per_slot: int) -> int:
    """Bytes a Mamba pool of ``slots`` takes: one padding slot beyond its size, as SGLang
    charges it (``KVCacheConfigurator._handle_max_mamba_cache``)."""
    return (slots + 1) * per_slot


def _mamba_share(budget_bytes: int, ratio: float, per_slot: int) -> int:
    """The slots SGLang's own share of ``budget_bytes`` holds (``--mamba-full-memory-ratio``),
    less the padding slot, as its ratio branch solves it."""
    return int((budget_bytes * ratio / (1 + ratio) - per_slot) // per_slot)


def _mamba_text(slots: int, per_request: int, requests: Optional[int]) -> str:
    """The log's Mamba part: how many requests run at a time (each needs its own state,
    whatever its length) and the flag that raises it."""
    at_once = slots // per_request
    text = f"Mamba state for {at_once} request(s) at a time ({slots} slot(s))"
    if requests is None:
        return text + "; set --max-running-requests to run more"
    if at_once < requests:
        return text + f" of --max-running-requests {requests}; the rest queue"
    return text


def _kv_tokens(kv_configurator, budget_bytes: int) -> int:
    """The tokens the KV cache holds in ``budget_bytes``, as SGLang's pool configurator sizes
    it."""
    from sglang.srt.model_executor.pool_configurator import (
        create_memory_pool_configurator,
    )

    configurator = create_memory_pool_configurator(kv_configurator)
    return configurator.calculate_pool_sizes(
        max(budget_bytes, 0), get_schedule().page_size
    ).max_total_num_tokens


def _step_tokens(kv_minimum: int) -> int:
    """The most tokens one host-planned step carries: a prefill chunk, or without chunking
    the larger of a prefill batch and one full request."""
    schedule = get_schedule()
    chunk = schedule.chunked_prefill_size
    if chunk is not None and chunk > 0:
        return chunk
    return max(schedule.max_prefill_tokens or 0, kv_minimum)


def _bytes_per_slot(method) -> int:
    """One more GPU slot of a layer: a row of every paged tensor."""
    from sglang.srt.layers.moe.paged_experts.method import _row_bytes

    return sum(_row_bytes(h) for h in method.store.host.values())


class ExpertSlotSizing:
    """Sizes the slot tables of the paged layers of one model built for ``auto``."""

    def __init__(
        self,
        layers: List,
        kv_configurator,
        pre_model_load_memory: float,
        budget_before_kv: int,
    ):
        self.layers = layers  # FusedMoE layers whose paged method waits to be sized
        self.kv_configurator = kv_configurator
        self.pre_model_load_memory = pre_model_load_memory
        self.floor = kv_floor(kv_configurator.model_config.context_len)
        self.budget_before_kv = budget_before_kv
        self.mamba_slots = self._size_mamba_cache()
        if get_schedule().max_total_tokens is None:
            get_context().override(
                "paged_experts.sizing", max_total_tokens=self.floor.tokens
            )

    @classmethod
    def for_model(
        cls, model, kv_configurator, pre_model_load_memory: float
    ) -> Optional[ExpertSlotSizing]:
        from sglang.srt.layers.moe.paged_experts.method import PagedExpertsMoEMethod

        layers = [
            m
            for m in model.modules()
            if isinstance(getattr(m, "quant_method", None), PagedExpertsMoEMethod)
            and m.quant_method.auto_size
        ]
        if not layers:
            return None
        if kv_configurator.post_capture_kv_active:
            raise RuntimeError(
                "Paged experts: --paged-experts-num-resident auto sizes the experts against "
                "the KV cache before CUDA graph capture, which post-capture KV sizing "
                "(SGLANG_ENABLE_POST_CAPTURE_KV_SIZING) would resize; set an explicit "
                "--paged-experts-num-resident"
            )
        return cls(
            layers,
            kv_configurator,
            pre_model_load_memory,
            static_budget_bytes(kv_configurator, pre_model_load_memory),
        )

    def _size_mamba_cache(self) -> Optional[int]:
        """Mamba state for the requests the KV cache aims for, within SGLang's own share of the
        budget (which is the slots' under ``auto``) and what the KV cache's minimum leaves: one
        full-length request comes first, more requests queue."""
        kvc = self.kv_configurator
        if (
            kvc.mambaish_config is None
            or get_schedule().max_mamba_cache_size is not None
        ):
            return None
        ratio = get_schedule().mamba_full_memory_ratio
        per_slot = (
            kvc.mambaish_config.mamba2_cache_params.mamba_cache_per_req
            + kvc.extra_mamba_cache_bytes_per_req
        )
        share = _mamba_share(self.budget_before_kv, ratio, per_slot)
        per_request = kvc._calculate_mamba_ratio()  # state slots one request needs
        requests = _requests_set()
        slots = max(per_request, min((requests or 1) * per_request, share))
        # One request fewer at a time until the KV cache's minimum fits next to them, by
        # size()'s rule (the KV cache rounds down to whole pages).
        page = get_schedule().page_size
        while slots > per_request and (
            _kv_tokens(kvc, self.budget_before_kv - _mamba_charge(slots, per_slot))
            + page
            <= self.floor.minimum
        ):
            slots = max(per_request, slots - per_request)
        get_context().override("paged_experts.sizing", max_mamba_cache_size=slots)
        self.mamba_text = _mamba_text(slots, per_request, requests)
        return slots

    def size(self, kv_tokens: int) -> List[int]:
        """After the KV cache is allocated: free the K = top-k tables, measure what the
        static budget has left and give it to the slots, in one allocation."""
        from sglang.srt.layers.moe.paged_experts.method import (
            _cap_decode_capture_batch_sizes,
            _router_top_k,
        )

        floor = self.floor
        page = get_schedule().page_size
        short = kv_tokens + page <= floor.minimum
        if floor.hard and short:
            need = (
                f"the {floor.minimum} from {floor.source}"
                if floor.requests is None
                else f"one request of {floor.minimum} ({floor.source})"
            )
            raise RuntimeError(
                f"Paged experts: the KV cache holds {kv_tokens} tokens next to the smallest "
                f"expert slots (K = top-k), fewer than {need}; lower them or raise "
                "--mem-fraction-static"
            )
        methods = [layer.quant_method for layer in self.layers]
        base = [m.num_resident for m in methods]
        num_experts = [m.num_experts for m in methods]
        row = [_bytes_per_slot(m) for m in methods]
        for layer, m in zip(self.layers, methods):
            m.release_slots(layer)
        spare = static_budget_bytes(self.kv_configurator, self.pre_model_load_memory)
        spare -= sum(k * r for k, r in zip(base, row))
        # A host-planned step (a prefill chunk) needs its merged entries and one compacted
        # runner call beyond what the runner itself takes; one MoE layer runs at a time.
        tokens = _step_tokens(self.floor.minimum)
        reserve = max(
            m.contract.prefill_bytes(
                m.hidden_size,
                m.intermediate_size,
                tokens,
                _router_top_k(layer),
                m.params_dtype,
            )
            for layer, m in zip(self.layers, methods)
        )
        spare -= reserve
        if spare < 0:
            logger.warning(
                "Paged experts: the smallest expert slots (K = top-k) leave %.2f GiB less "
                "than a %d-token prefill step needs (%.2f GiB); long prompts may run out of "
                "GPU memory. Lower --chunked-prefill-size or --max-total-tokens, or raise "
                "--mem-fraction-static",
                -spare / _GIB,
                tokens,
                reserve / _GIB,
            )
        # On the disk tier a layer grows to its host rows at most.
        ks = self._grow(base, [m.max_resident for m in methods], row, spare)
        slab = self._allocate(ks, methods)
        offset = 0
        for layer, m, k in zip(self.layers, methods, ks):
            offset = m.materialize(layer, k, slab, offset)
        _cap_decode_capture_batch_sizes(
            min(k // _router_top_k(layer) for layer, k in zip(self.layers, ks))
        )
        self._log(ks, num_experts, row, kv_tokens, short)
        return ks

    @staticmethod
    def _grow(base, num_experts, row, spare) -> List[int]:
        """K per layer: whole rounds of one more slot in every layer below its E, while a
        round fits ``spare`` bytes."""
        ks = list(base)
        while True:
            open_ = [i for i, k in enumerate(ks) if k < num_experts[i]]
            cost = sum(row[i] for i in open_)
            if not open_ or spare < cost:
                return ks
            rounds = min(spare // cost, min(num_experts[i] - ks[i] for i in open_))
            for i in open_:
                ks[i] += rounds
            spare -= rounds * cost

    def _allocate(self, ks, methods) -> torch.Tensor:
        from sglang.srt.layers.moe.paged_experts.method import _slot_table_bytes

        nbytes = sum(_slot_table_bytes(m, k) for m, k in zip(methods, ks))
        device = getattr(self.layers[0], next(iter(methods[0].store.host))).device
        try:
            return torch.empty(nbytes, dtype=torch.uint8, device=device)
        except torch.OutOfMemoryError as e:
            raise RuntimeError(
                "Paged experts: the expert slots do not fit the memory the KV cache left; "
                "lower --max-total-tokens, --context-length or --max-running-requests, or "
                "set --paged-experts-num-resident"
            ) from e

    def _log(self, ks, num_experts, row, kv_tokens, short) -> None:
        floor = self.floor
        k_text = str(min(ks)) if min(ks) == max(ks) else f"{min(ks)}-{max(ks)}"
        at_once = (
            ""
            if floor.requests is None
            else f", {kv_tokens // floor.minimum} request(s) of {floor.minimum} at once"
        )
        mamba = f"; {self.mamba_text}" if self.mamba_slots else ""
        logger.info(
            "Paged experts: K=%s of %d experts per MoE layer resident (%.2f GiB); KV cache "
            "%d tokens%s (aim %d: %s)%s. To pin: --paged-experts-num-resident %d",
            k_text,
            max(num_experts),
            sum(k * r for k, r in zip(ks, row)) / _GIB,
            kv_tokens,
            at_once,
            floor.tokens,
            floor.source,
            mamba,
            min(ks),
        )
        if short:
            logger.warning(
                "Paged experts: one request of the model's context (%d tokens) does not fit "
                "next to the smallest expert slots; the KV cache holds %d tokens, and requests "
                "are capped at that. Set --context-length to choose between context and "
                "resident experts",
                floor.minimum,
                kv_tokens,
            )


def _paged_layers(model) -> list:
    from sglang.srt.layers.moe.paged_experts.method import PagedExpertsMoEMethod

    return [
        m
        for m in model.modules()
        if isinstance(getattr(m, "quant_method", None), PagedExpertsMoEMethod)
    ]


def _probe_runner(model_runner):
    """A runner for eager dummy forwards (``BaseRunner._dummy_run``) and nothing else: it owns
    no buffers, so the server's own runners are not touched."""
    from sglang.srt.model_executor.runner.base_runner import BaseRunner

    class _Probe(BaseRunner):
        def can_run_graph(self, forward_batch):
            return False

        def load_batch(self, forward_batch, **kwargs):
            raise NotImplementedError

        def execute(self, forward_batch, **kwargs):
            raise NotImplementedError

    return _Probe(model_runner)


def _try_prefill_step(runner, tokens: int, vocab_size: int = 1) -> Optional[int]:
    """Run one eager ``tokens``-token prefill step (one request, paged experts as in serving)
    and return its peak GPU memory beyond what was in use before it (PyTorch's peak plus
    what kernels took outside it), or None if it ran out of memory. The prompt's token ids
    are distinct (up to ``vocab_size``): memory that grows with distinct ids (staged
    embedding rows) is what a real prompt of that size needs at most."""
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.model_executor.runner.flashinfer_autotune import (
        autotune_dummy_run_ctx,
    )

    dm = torch.get_device_module(runner.model_runner.device)
    gc.collect()
    dm.empty_cache()
    free = dm.mem_get_info()[0]
    allocated, reserved = dm.memory_allocated(), dm.memory_reserved()
    dm.reset_peak_memory_stats()
    buffers = None
    try:
        buffers = runner._alloc_dummy_decode_buffers(
            1, num_tokens_per_req=tokens, allocate_logits_buffer=False
        )
        ids = buffers.input_ids[:tokens]
        torch.remainder(
            torch.arange(1, tokens + 1, device=ids.device), vocab_size, out=ids
        )
        with runner.model_context(), torch.no_grad():
            runner._dummy_run(
                1,
                run_ctx=autotune_dummy_run_ctx(runner.model_runner, buffers),
                forward_mode_override=ForwardMode.EXTEND,
                buffers=buffers,
                extend_num_tokens_per_req=tokens,
            )
        dm.synchronize()
    except torch.OutOfMemoryError:
        return None
    finally:
        del buffers
    outside = free - dm.mem_get_info()[0] - (dm.memory_reserved() - reserved)
    return dm.max_memory_allocated() - allocated + max(0, outside)


# The steps measured at startup, after one unmeasured step that pays first-use costs; the
# larger reaches paths that start at 2048 tokens (Qwen3.8 stages a prompt's PLE rows on the
# GPU from 2048 rows). None is larger than the configured chunk.
_PROBE_STEPS = (1024, 2048)
# What PyTorch's caching allocator holds but cannot hand to a step (fragments of its segments,
# blocks cached by other streams): ~0.4 GiB at an out-of-memory error on Qwen3.8 / 16 GB.
_ALLOCATOR_MARGIN = 512 << 20
_MIN_CHUNK = 512
_CHUNK_ALIGN = 64


def fit_prefill_chunk(model_runner, chunk: Optional[int]) -> Optional[int]:
    """Paged experts: the prefill chunk to serve with, ``chunk`` or smaller.

    Auto K gives the expert slots what the KV cache leaves of the static budget; a prefill
    step's activations get what is free after startup. Once every startup allocation is made
    (slots, KV cache, graphs, sampling buffers), eager prefill steps of two sizes (paged
    experts as in serving) give the line a step's memory follows; a chunk that would not fit
    next to the allocator's margin is lowered to one that does, with a warning. A free memory
    too small for even ``_MIN_CHUNK`` tokens stops the server, naming the flags that make
    room. Small steps only: a step that runs out of memory can leave model state
    half-updated, so none is retried."""
    layers = _paged_layers(model_runner.model)
    if not layers or not chunk or chunk <= 0:
        return chunk
    context_len = model_runner.model_config.context_len
    sizes = sorted({min(n, chunk, context_len) for n in _PROBE_STEPS})
    vocab_size = model_runner.model_config.vocab_size
    runner = _probe_runner(model_runner)
    dm = torch.get_device_module(model_runner.device)
    # The first step pays first-use costs (kernel loads, lazy buffers): not measured.
    _try_prefill_step(runner, sizes[0], vocab_size)
    peaks = [_try_prefill_step(runner, n, vocab_size) for n in sizes]
    dm.empty_cache()
    free = dm.mem_get_info()[0]
    k = min(layer.quant_method.num_resident for layer in layers)
    advice = (
        f"next to K={k} expert slots and the KV cache ({free / _GIB:.2f} GiB free after "
        "startup); set a smaller --paged-experts-num-resident or --max-total-tokens"
    )
    if None in peaks:
        raise RuntimeError(
            f"Paged experts: a {sizes[peaks.index(None)]}-token prefill step does not fit "
            f"in GPU memory {advice}"
        )
    if len(sizes) == 2 and peaks[1] > peaks[0]:
        per_token = (peaks[1] - peaks[0]) / (sizes[1] - sizes[0])
        base = max(0.0, peaks[0] - per_token * sizes[0])
    else:
        per_token, base = max(peaks[-1] / sizes[-1], 1.0), 0.0
    fits = int((free - _ALLOCATOR_MARGIN - base) // per_token)
    if fits >= chunk:
        logger.info(
            "Paged experts: a %d-token prefill step fits in GPU memory (%.2f GiB free after "
            "startup)",
            chunk,
            free / _GIB,
        )
        return chunk
    fits = fits // _CHUNK_ALIGN * _CHUNK_ALIGN
    if fits < _MIN_CHUNK:
        raise RuntimeError(
            f"Paged experts: a {_MIN_CHUNK}-token prefill step does not fit in GPU memory "
            f"{advice}"
        )
    logger.warning(
        "Paged experts: --chunked-prefill-size %d lowered to %d: a %d-token prefill step "
        "would not fit in GPU memory next to K=%d expert slots and the KV cache (%.2f GiB "
        "free after startup)",
        chunk,
        fits,
        chunk,
        k,
        free / _GIB,
    )
    return fits
