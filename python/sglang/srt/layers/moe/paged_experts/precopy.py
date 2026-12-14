"""Pre-copy of the next MoE layer's predicted experts.

A decode step pages a layer's missing experts in only after the layer has routed, so every page-in
sits on the critical path. With pre-copy, while this layer pages its own misses a side stream
applies the next MoE layer's router to up to ``MAX_PRECOPY_TOKENS`` active rows of this layer's
input, and ``paged_experts_precopy_plan`` selects the next layer's best predicted missing experts
(margin above ``MARGIN``, at most ``MAX_COPIES``), protecting every predicted expert's resident slot
across the active batch and moving device residency ahead of ``decide`` (on the disk tier, only
host-row hits move residency while disk-only predictions are left to ``tiered_plan``). Once this
layer's own gather has finished, the side stream copies the planned host-resident experts at a
narrow grid (``copy_blocks``) beside this layer's compute, and the next layer joins the side stream
before it routes (``join``).

Installed for every pair of consecutive paged MoE layers whose second one uses ungrouped TopK
routing (``softmax`` or ``sigmoid``, optional static ``correction_bias``) on a host or CUDA tiered
expert store; other layers are skipped and logged. Runs in full CUDA-graph decode captures and
eager steps; not inside breakable (prefill) graphs, whose segments could split the fork from its
join.
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Tuple

import torch

from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.utils.device import (
    create_device_stream,
    device_stream_context,
    get_device_core_count,
    is_device_stream_capturing,
)

logger = logging.getLogger(__name__)

# Measured on an RTX 5070 Ti (70 SMs) and RTX 5090 D (170 SMs): single-token plain softmax keeps
# margin 0 and at most 3 copies per layer; sigmoid, biased, or multi-token (m > 1) steps use
# normalized per-slot margin 0.02 and at most 2 copies so tail or multi-row candidates do not
# overflow a layer's compute window or waste victim slots. At most 32 blocks saturate host-link
# bandwidth beside compute without starving attention or norm SMs.
MARGIN, MAX_COPIES, MAX_BLOCKS, MAX_PRECOPY_TOKENS = 0.0, 3, 32, 16
BIASED_MARGIN, BIASED_MAX_COPIES = 0.02, 2


def copy_blocks(core_count: int) -> int:
    """The pre-copy's grid: half the device's SMs, at most ``MAX_BLOCKS``, so the copy beside a
    layer's compute takes no larger share of a smaller GPU than of the one it was measured on."""
    return max(1, min(MAX_BLOCKS, core_count // 2))


LOG_EVERY_S = 30.0
_LOG = {"next": 0.0}


class Precopy:
    """Pre-copy into one layer (the target), launched by the layer before it (``plan`` + ``copy``,
    or ``launch``). Every buffer is made here, outside any capture (a tensor made in a capture
    re-runs its init with every replay)."""

    def __init__(
        self,
        method,
        weight: torch.Tensor,
        top_k: int,
        stream,
        margin: float = MARGIN,
        max_copies: int = MAX_COPIES,
        blocks: Optional[int] = None,
        *,
        scoring_func: str = "softmax",
        correction_bias: Optional[torch.Tensor] = None,
        max_tokens: Optional[int] = None,
    ):
        from sglang.srt.layers.moe.paged_experts.disk_tier import TieredExpertStore

        executor = method.device_executor
        r = executor.residency
        k, e = r.slot_expert.numel(), r.expert_slot.numel()
        device = r.step.device
        i32 = dict(dtype=torch.int32, device=device)
        self.method = method
        self.residency = r
        self.store = executor.store
        self.weight = weight  # the target's router [E, H]
        self.top_k = top_k
        self.stream = stream
        if blocks is None:
            blocks = copy_blocks(get_device_core_count(device.index or 0))
        self.margin, self.blocks = margin, blocks
        self.max_copies = min(max_copies, max(0, k - top_k))
        self.scoring_func = scoring_func
        self.correction_bias = (
            correction_bias.detach().to(device=device, dtype=torch.float32).contiguous()
            if correction_bias is not None
            else None
        )
        if max_tokens is None:
            max_tokens = min(MAX_PRECOPY_TOKENS, max(1, k // max(1, top_k)))
        self.max_tokens = max(1, min(32, int(max_tokens)))

        # Keep fp32 routers in fp32 so ULP-scale correction biases do not collapse in bf16; fp16
        # routers write fp16 into ``router_out`` and convert to bf16 ``logits``.
        logits_dtype = (
            torch.float32 if weight.dtype == torch.float32 else torch.bfloat16
        )
        self.logits = torch.zeros(
            (self.max_tokens, e), dtype=logits_dtype, device=device
        )
        self.router_out = (
            self.logits
            if weight.dtype == logits_dtype
            else torch.zeros((self.max_tokens, e), dtype=weight.dtype, device=device)
        )
        self.src = torch.zeros(k, **i32)
        self.dst = torch.zeros(k, **i32)
        self.count = torch.zeros(1, **i32)
        self.last = torch.full((k,), -1, **i32)
        self.last_stamp = torch.zeros(1, **i32)
        self.counts = torch.zeros(4, **i32)
        self._tiered = (
            isinstance(self.store, TieredExpertStore) and self.store.state is not None
        )
        self.rows_out = torch.full((k,), -1, **i32) if self._tiered else None
        # Inputs a captured side stream reads: kept as long as the graphs (the caching allocator
        # tracks a block's uses on its own stream only).
        self.keep: List[torch.Tensor] = []
        self.side_sleep = (
            0  # tests: GPU cycles the side stream spins between plan and copy
        )

    def _active_token_bound(self, m: int) -> Optional[torch.Tensor]:
        if m <= 1 or not has_forward_context():
            return None
        get_bound = get_forward_context().moe_num_token_non_padded
        if get_bound is None:
            return None
        bound = get_bound()
        if (
            bound is not None
            and bound.device == self.weight.device
            and bound.dtype == torch.int32
            and bound.numel() == 1
        ):
            return bound.view(1)
        return None

    def plan(self, hidden_states: torch.Tensor) -> None:
        """Predict and plan on the side stream concurrently with the predicting layer's gather."""
        from sglang.kernels.ops.moe.paged_experts import paged_experts_precopy_plan

        r = self.residency
        device = self.weight.device
        dev = torch.get_device_module(device)
        capturing = is_device_stream_capturing(device)
        main = dev.current_stream()
        self.stream.wait_stream(main)
        m = min(hidden_states.shape[0], self.max_tokens)
        margin = max(self.margin, BIASED_MARGIN) if m > 1 else self.margin
        max_copies = (
            min(self.max_copies, BIASED_MAX_COPIES) if m > 1 else self.max_copies
        )
        non_padded = self._active_token_bound(m)
        tiered_kw = (
            dict(
                expert_row=self.store.d_expert_row,
                row_stamp=self.store.d_row_stamp,
                clock=self.store.d_clock,
                rows_out=self.rows_out,
            )
            if self._tiered
            else {}
        )
        with device_stream_context(self.stream):
            x = hidden_states[:m]
            if x.dtype != self.weight.dtype:
                x = x.to(self.weight.dtype)
            out = self.router_out[:m]
            torch.mm(x, self.weight.t(), out=out)
            if self.router_out is not self.logits:
                self.logits[:m].copy_(out)
            paged_experts_precopy_plan(
                self.logits[:m],
                self.top_k,
                margin,
                max_copies,
                r.step,
                r.slot_expert,
                r.expert_slot,
                r.slot_lastuse,
                self.src,
                self.dst,
                self.count,
                self.last,
                self.last_stamp,
                self.counts,
                scoring_func=self.scoring_func,
                correction_bias=self.correction_bias,
                num_token_non_padded=non_padded,
                **tiered_kw,
            )
        if capturing:
            self.keep.append(hidden_states)
            if non_padded is not None:
                self.keep.append(non_padded)
        else:
            hidden_states.record_stream(self.stream)
            if non_padded is not None:
                non_padded.record_stream(self.stream)

    def copy(self, *, wait_main: bool = True) -> None:
        """After the predicting layer's own gather: copy planned host-resident experts on the side
        stream beside compute; the target's next ``join`` waits for it."""
        r = self.residency
        dev = torch.get_device_module(self.weight.device)
        if wait_main:
            main = dev.current_stream()
            self.stream.wait_stream(main)
        gather_kw = {"rows": self.rows_out} if self._tiered else {}
        with device_stream_context(self.stream):
            if self.side_sleep:
                dev._sleep(self.side_sleep)
            self.store.gather(
                src=self.src,
                dst=self.dst,
                count=self.count,
                blocks=self.blocks,
                **gather_kw,
            )
            done = dev.Event()
            done.record(self.stream)
        r.precopy_join = done

    def launch(self, hidden_states: torch.Tensor) -> None:
        """Plan and copy in one side-stream fork after the predicting layer's gather."""
        self.plan(hidden_states)
        self.copy(wait_main=False)


def join(residency) -> None:
    """Before a layer routes: wait for the copies a pre-copy started into it."""
    done = residency.precopy_join
    if done is not None:
        residency.precopy_join = None
        torch.get_device_module(residency.step.device).current_stream().wait_event(done)


# The pre-copies of the installed model, for the counters.
precopies: List[Precopy] = []


def counts() -> dict:
    """Pre-copy counters summed over the layers (a host sync): planned, used, wasted (of the plans
    tallied so far: a plan is tallied at the next one into its layer), skipped (predicted experts
    below the margin, only on disk, or already in a slot)."""
    if not precopies:
        return {}
    total = torch.stack([p.counts for p in precopies]).sum(0).tolist()
    return dict(zip(("planned", "used", "wasted", "skipped"), total))


def maybe_log() -> None:
    """From an eager step (prefill), at most every ``LOG_EVERY_S`` seconds: log the counters
    (debug level)."""
    if not precopies or is_device_stream_capturing(precopies[0].weight.device):
        return
    now = time.monotonic()
    if now < _LOG["next"]:
        return
    _LOG["next"] = now + LOG_EVERY_S
    logger.debug("Paged experts: pre-copy %s", counts())


def _resolve_routing(moe, experts: int) -> Tuple[Optional[Dict], Optional[str]]:
    """Return ``(precopy_kwargs, None)`` when the plan kernel reproduces ``moe``'s routing, or
    ``(None, reason)`` otherwise."""
    from sglang.srt.layers.moe.topk import TopK, TopKConfig

    topk = getattr(moe, "topk", None)
    tk = (
        topk.topk_config
        if isinstance(topk, TopK)
        else getattr(topk, "topk_config", None)
    )
    if not isinstance(tk, TopKConfig):
        return None, "no TopK config"
    if tk.custom_routing_function is not None:
        return None, "custom routing"
    if tk.num_shared_topk_slots:
        return None, "shared TopK slots"
    bias = tk.correction_bias
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != experts):
        return None, "a dynamic or mismatched correction bias"
    if tk.use_grouped_topk:
        num_group = int(tk.num_expert_group or 0)
        topk_group = int(tk.topk_group or 0)
        if num_group != 1 or topk_group != 1:
            return None, f"grouped routing ({num_group} groups, top-{topk_group})"
        # Matches topk.select_experts -> biased_grouped_topk, which always scores with sigmoid.
        scoring = "sigmoid" if bias is not None else tk.scoring_func
    else:
        scoring = tk.scoring_func
    if scoring not in ("softmax", "sigmoid"):
        return None, f"scoring {scoring!r}"
    biased_or_sigmoid = scoring == "sigmoid" or bias is not None
    return (
        dict(
            margin=BIASED_MARGIN if biased_or_sigmoid else MARGIN,
            max_copies=BIASED_MAX_COPIES if biased_or_sigmoid else MAX_COPIES,
            scoring_func=scoring,
            correction_bias=bias,
        ),
        None,
    )


def _copies_ahead(store) -> bool:
    """Whether pre-copy may copy into ``store`` beside compute: the host store's own ``gather``
    or a device-bound ``TieredExpertStore`` (which pre-copies host-row hits without moving
    residency for disk-only experts)."""
    from sglang.srt.layers.moe.paged_experts.disk_tier import TieredExpertStore
    from sglang.srt.layers.moe.paged_experts.store import HostExpertStore

    if type(store).gather is HostExpertStore.gather:
        return True
    return (
        isinstance(store, TieredExpertStore)
        and type(store).gather is TieredExpertStore.gather
        and store.state is not None
    )


def _iter_paged_moes(model):
    """Discover each decoder layer's paged MoE block in execution order (``mlp`` or
    ``block_sparse_moe``)."""
    from sglang.srt.layers.moe.paged_experts.method import PagedExpertsMoEMethod

    inner = getattr(model, "model", None)
    layers = getattr(inner, "layers", None)
    moes = []
    for layer in layers or ():
        for attr in ("mlp", "block_sparse_moe"):
            m = getattr(layer, attr, None)
            method = getattr(getattr(m, "experts", None), "quant_method", None)
            if (
                isinstance(method, PagedExpertsMoEMethod)
                and method.device_executor is not None
                and hasattr(getattr(m, "gate", None), "weight")
            ):
                moes.append((m, method))
                break
    return moes


def install(model) -> int:
    """Before the decode graphs are captured (the executors are final): link each paged MoE layer
    with a device executor to the next one whose routing the plan can predict; return how many
    pre-copies there are."""
    moes = _iter_paged_moes(model)
    if moes and any(m.device_executor.precopy_next is not None for _, m in moes):
        return len(
            precopies
        )  # linked by an earlier capture (recapture keeps the links)
    del precopies[:]
    if len(moes) < 2:
        return 0
    stream = None
    skipped = {}
    for (_, method), (nxt, nxt_method) in zip(moes, moes[1:]):
        experts = nxt_method.device_executor.residency.expert_slot.numel()
        routing_kw, why = _resolve_routing(nxt, experts)
        if why is None and getattr(nxt.gate, "bias", None) is not None:
            why = "a router linear bias"
        if why is None and not _copies_ahead(nxt_method.device_executor.store):
            why = "a store that plans its own copies"
        weight = nxt.gate.weight
        # Each layer's own routing width (some models set it per layer).
        top_k = int(nxt.topk.topk_config.top_k or 0) if why is None else 0
        if why is None and weight.dtype not in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
        ):
            why = f"a {weight.dtype} router"
        if why is None and weight.shape[0] != experts:
            why = "a router width other than the expert count (redundant experts)"
        if why is None and weight.shape[1] != method.hidden_size:
            why = "a router input width other than the expert hidden size (latent MoE)"
        if why is None and experts > 1024:
            why = f"{experts} experts (at most 1024)"
        if why is None and not 1 <= top_k <= min(32, experts - 1):
            why = f"top-{top_k} routing (1 to 32)"
        if why is None and nxt_method.num_resident <= top_k:
            why = "no slot beyond the routed ones"
        if why is not None:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        if stream is None:
            stream = create_device_stream(weight.device)
        pre = Precopy(nxt_method, weight.data, top_k, stream, **routing_kw)
        method.device_executor.precopy_next = pre
        precopies.append(pre)
    if skipped:
        logger.info(
            "Paged experts: no pre-copy into %s",
            ", ".join(f"{n} layer(s) with {why}" for why, n in skipped.items()),
        )
    if not precopies:
        return 0
    # cuBLAS sets up its workspace for a stream on the first GEMM there: warm up each router
    # dtype before any capture.
    seen_dtypes = set()
    with device_stream_context(stream):
        for p in precopies:
            if p.weight.dtype in seen_dtypes:
                continue
            seen_dtypes.add(p.weight.dtype)
            x = torch.zeros(
                (p.max_tokens, p.weight.shape[1]),
                dtype=p.weight.dtype,
                device=p.weight.device,
            )
            torch.mm(x, p.weight.t(), out=p.router_out)
    stream.synchronize()
    logger.info(
        "Paged experts: pre-copy of predicted experts into %d of %d MoE layers",
        len(precopies),
        len(moes),
    )
    return len(precopies)
