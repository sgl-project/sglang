"""Config fields of the ``schedule`` namespace."""

from __future__ import annotations

from typing import (
    List,
    Optional,
)

import msgspec

from sglang.srt.arg_groups.arg_utils import (
    A,
    Arg,
    Derived,
)
from sglang.srt.arg_groups.argparse_actions import DeprecatedAction
from sglang.srt.utils.common import human_readable_int


class Schedule(msgspec.Struct):
    """Namespace ``schedule``."""

    _NS_PATH = "schedule"

    # ---- derived: computed at publish from the leaves below.
    launches_before_result = Derived(
        fn="sglang.srt.arg_groups.model_override_base.launches_before_result_of",
        doc="Whether a request's previous step may still be in flight when it is "
        "scheduled again (the torch overlap loop), so a finished request may still "
        "have a forward in flight.",
    )
    runs_ahead_of_forwards = Derived(
        fn="sglang.srt.arg_groups.model_override_base.runs_ahead_of_forwards_of",
        doc="Whether launched steps may still be in flight while the scheduler "
        "builds the next batch (the torch overlap and PP loops).",
    )

    # -------------------------------------------------------------------------
    # SLA-constrained dynamic batching
    # -------------------------------------------------------------------------
    enable_sla_constraint: A[
        bool,
        "Enable SLA-constrained dynamic batching during decode phase.",
    ] = False
    sla_latency: A[
        float,
        "Target SLA decode latency D_SLA in seconds (default: 0.05s = 50ms).",
    ] = 0.05
    sla_epsilon: A[
        float,
        "SLA tolerance epsilon_D in seconds, defines the acceptable latency range (default: 0.01s = 10ms).",
    ] = 0.01
    sla_alpha: A[
        int,
        "Minimum search-interval width alpha in the SLA algorithm (default: 20).",
    ] = 20
    sla_sigma: A[
        int,
        "Conservative corrective step size delta in the SLA algorithm (default: 5).",
    ] = 5
    sla_max_change_per_step: A[
        int,
        "Maximum batch size change per step to prevent oscillation (default: 10).",
    ] = 10
    batch_size_lower: A[
        int,
        "Hard lower bound B_min for the SLA search space (default: 4).",
    ] = 4
    batch_size_upper: A[
        int,
        "Hard upper bound B_max for the SLA search space (default: 256).",
    ] = 256
    sla_avg_tokens_per_req: A[
        int,
        "Average tokens per request for KV cache memory estimation (default: 50).",
    ] = 50
    sla_max_growth_rate: A[
        float,
        "Maximum growth rate of upper bound to prevent overshoot (default: 1.2).",
    ] = 1.2


    # -------------------------------------------------------------------------
    # Memory and scheduling
    # -------------------------------------------------------------------------
    mem_fraction_static: A[
        Optional[float],
        "The fraction of the memory used for static allocation (model weights and KV cache memory pool). Use a smaller value if you see out-of-memory errors.",
    ] = None
    max_running_requests: A[
        Optional[int],
        "The maximum number of running requests.",
    ] = None
    max_running_requests_cap: A[
        Optional[int],
        "A lower cap on the running requests, e.g. to meet a latency SLO. Like "
        "--max-running-requests it is global and split across the attention-DP "
        "ranks, while memory stays sized by --max-running-requests. It can be "
        "changed at runtime through /set_internal_state, where null lifts it. "
        "None means no extra cap. Not supported with pipeline parallelism.",
    ] = None
    # Recorded by the cache hook from the raw input: a value resolved for the model
    # (DeepSeek-V4's default) leaves it False.
    _max_running_requests_explicitly_set: A[
        Optional[bool],
        Arg(no_cli=True),
    ] = None
    max_queued_requests: A[
        Optional[int],
        "The maximum number of queued requests. This option is ignored when using disaggregation-mode.",
    ] = None
    max_total_tokens: A[
        Optional[int],
        Arg(
            help=(
                "The maximum number of tokens in the memory pool. If not "
                "specified, it will be automatically calculated based on the "
                "memory usage fraction. This option is typically used for "
                "development and debugging purposes."
                + f"\n\n{human_readable_int.__doc__}"
            ),
            type_parser=human_readable_int,
        ),
    ] = None
    chunked_prefill_size: A[
        Optional[int],
        "The maximum number of tokens in a chunk for the chunked prefill. Setting this to -1 means disabling chunked prefill.",
    ] = None
    prefill_decode_interval: A[
        Optional[int],
        Arg(
            help="The number of decode rounds to run after a prefill batch before scheduling the next prefill. By default, this is disabled except for profiled Qwen3-VL serving configurations on Hopper. Without data-parallel attention, the interval is skipped while no request is decoding. In data-parallel attention mode, the interval is synchronized across all DP ranks. Set to 0 to disable.",
            resolvable=True,
        ),
    ] = None
    prefill_decode_interval_min_bs: A[
        int,
        "Apply --prefill-decode-interval only while the running batch holds at least this many requests. Below it, prefill is admitted every round so the batch fills quickly. In data-parallel attention mode, each rank compares its own running batch. Set to 0 to apply the interval at any batch size.",
    ] = 0
    enable_dynamic_chunking: A[
        bool,
        "Enable dynamic chunk size adjustment for pipeline parallelism. When enabled, chunk sizes are dynamically calculated based on fitted function to maintain consistent execution time across chunks.",
    ] = False
    max_prefill_tokens: A[
        Optional[int],
        Arg(
            help=(
                "The maximum number of tokens in a prefill batch. Automatically "
                "raised to at least the resolved chunked prefill size."
                + f"\n\n{human_readable_int.__doc__}"
            ),
            type_parser=human_readable_int,
            fallback=16384,
            resolvable=True,
        ),
    ] = None
    prefill_max_requests: A[
        Optional[int],
        "The maximum number of requests in a prefill batch. If not specified, there is no limit.",
    ] = None
    max_mm_patch_tokens_per_request: A[
        Optional[int],
        Arg(
            help="Maximum raw image/video ViT patches per request, excluding precomputed embeddings.",
            type_parser=human_readable_int,
        ),
    ] = None
    max_prefill_mm_patch_tokens: A[
        Optional[int],
        Arg(
            help="Maximum raw ViT patches per prefill batch. Oversized requests are rejected.",
            type_parser=human_readable_int,
        ),
    ] = None
    prefill_chunk_share_min_tokens: A[
        int,
        "While a prompt is prefilled in chunks, waiting requests whose uncached prefill fits share each prefill batch with it, in queue order, passing over longer ones; the chunked prompt keeps at least this many tokens of each batch. Cuts the wait of short requests behind a long uncached prompt. Not for --schedule-policy uniboost, which reserves room for shorter prefills itself. With --schedule-policy shortest-prefill-first it only sets the chunked prompt's floor, and only when --shortest-prefill-small-bypass-tokens or --shortest-prefill-age-cap-s is set; that policy reserves room for shorter prefills itself. 0 disables.",
    ] = 0
    schedule_policy: A[
        str,
        Arg(
            help="The scheduling policy of the requests.",
            choices=[
                "lpm",
                "random",
                "fcfs",
                "dfs-weight",
                "lof",
                "routing-key",
                "hrrn",
                "shortest-prefill-first",
                "uniboost",
            ],
        ),
    ] = "fcfs"
    shortest_prefill_aging_factor: A[
        float,
        "With --schedule-policy shortest-prefill-first, each prefill token processed while a request waits lowers its rank by this many tokens, bounding its wait to about its uncached length divided by the factor, in processed tokens. 0 disables aging.",
    ] = 0.0
    shortest_prefill_small_bypass_tokens: A[
        int,
        "With --schedule-policy shortest-prefill-first, requests with at most this many uncached tokens form a small class that is admitted shortest first ahead of the rest, behind only requests waiting at least the hard age cap; a prompt prefilled in chunks also leaves them room in each batch. 0 disables.",
    ] = 0
    shortest_prefill_age_cap_s: A[
        Optional[float],
        Arg(
            help="With --schedule-policy shortest-prefill-first, requests that waited in the prefill queue at least this many seconds go oldest first, after the small class (--shortest-prefill-small-bypass-tokens) and ahead of the other requests, so no request waits unboundedly. The wait is measured on a clock every rank of the attention group agrees on. Unset: 240 with shortest-prefill-first (at most --shortest-prefill-hard-age-cap-s), and off with --shortest-prefill-aging-factor, pipeline parallelism or --dllm-algorithm, or with another policy. 0 disables.",
            resolvable=True,
        ),
    ] = None
    shortest_prefill_hard_age_cap_s: A[
        Optional[float],
        "With --shortest-prefill-age-cap-s, requests that waited at least this many seconds go oldest first ahead of every other request, the small class included. Once one is prefilled in chunks, small requests share each batch with it only beyond --prefill-chunk-share-min-tokens, or beyond half the batch when that is 0. Unset: twice --shortest-prefill-age-cap-s.",
    ] = None
    uniboost_gamma: A[
        float,
        "Boost decay rate gamma (1/s) for --schedule-policy uniboost. Larger values behave more like fcfs, smaller values more like shortest-job-first. With --enable-uniboost-gamma-ada this is the starting value. Must be > 0.",
    ] = 10.0
    enable_uniboost_gamma_ada: A[
        bool,
        "Adapt --uniboost-gamma online to the observed latency tail (gamma-Ada): a heavy tail lowers gamma, a flat tail raises it. Incompatible with --enable-priority-scheduling.",
    ] = False
    enable_priority_scheduling: A[
        bool,
        "Enable priority scheduling. Requests with higher priority integer values will be scheduled first by default. Supported with --schedule-policy fcfs, lof, lpm, shortest-prefill-first, uniboost, dfs-weight, random, and routing-key.",
    ] = False
    disable_priority_preemption: A[
        bool,
        "Disable priority scheduling preemption.",
    ] = False
    default_priority_value: A[
        Optional[int], "Default priority for requests without explicit priority."
    ] = None
    abort_on_priority_when_disabled: A[
        bool,
        "If set, abort requests that specify a priority when priority scheduling is disabled.",
    ] = False
    schedule_low_priority_values_first: A[
        bool,
        "If specified with --enable-priority-scheduling, the scheduler will schedule requests with lower priority integer values first.",
    ] = False
    priority_scheduling_preemption_threshold: A[
        int,
        "Minimum difference in priorities for an incoming request to have to preempt running request(s).",
    ] = 10
    retraction_policy: A[
        str,
        Arg(
            help=(
                "The decode retraction policy to use when the KV cache is full. "
                "'length' preserves the existing behavior and retracts short-output, "
                "long-input requests first. 'priority' retracts lower-priority "
                "requests first, using the same priority direction as priority "
                "scheduling."
            ),
            choices=["length", "priority"],
        ),
    ] = "length"
    schedule_conservativeness: A[
        float,
        "How conservative the schedule policy is. A larger value means more conservative scheduling. Use a larger value if you see requests being retracted frequently. With --enable-dp-attention the value is multiplied by 0.3 at startup.",
    ] = 1.0
    page_size: A[
        Optional[int], Arg(help="The number of tokens in a page.", resolvable=True)
    ] = None
    c128_page_size: A[
        int,
        "The physical page size of the NPU DSV4 C128 KV cache. Must be a positive multiple of 16.",
    ] = 16
    swa_full_tokens_ratio: A[
        Optional[float],
        Arg(
            help=(
                "The ratio of SWA layer KV tokens / full layer KV tokens, regardless "
                "of the number of swa:full layers. It should be between 0 and 1. "
                "E.g. 0.5 means if each swa layer has 50 tokens, then each full "
                "layer has 100 tokens."
            ),
            resolvable=True,
            fallback=0.8,
        ),
    ] = None
    # Recorded by the cache hook; the effective field answers the fallback when unset.
    _swa_full_tokens_ratio_explicitly_set: A[
        Optional[bool],
        Arg(no_cli=True),
    ] = None
    swa_prefix_tails: A[
        Optional[int],
        Arg(
            help=(
                "When the SWA KV pool is sized from the request cap (DeepSeek-V4 "
                "family), how many radix-cached prefix tails it keeps room for. "
                "Each tail is one sliding window plus one page. Default: 4 x "
                "max_running_requests per attention-DP rank, multiplied by "
                "num_layers // draft_layers under encoder SWA bounded replay with "
                "DSpark (only draft layers are paged there); 0 when the radix "
                "cache is disabled."
            ),
        ),
    ] = None
    disable_hybrid_swa_memory: A[
        bool, Arg(help="Disable the hybrid SWA memory pool.", resolvable=True)
    ] = False
    prefill_only_disable_kv_cache: A[
        bool,
        "Skip the physical KV cache allocation for embedding-mode prefill-only workloads. Currently only valid with --is-embedding, --chunked-prefill-size=-1, --disable-radix-cache, an FA prefill backend, and non-FP4 KV cache so the fa_skip_kv_cache path is active (no layer reads or writes the cache). Other prefill-only workloads such as scoring/MIS may benefit from this later once their attention paths stop using paged KV. Scheduler admission accounting is unchanged; per-layer K/V tensors are sized to (page_size, head_num, head_dim) placeholders so GPU memory is not wasted.",
    ] = False
    disable_chunked_prefix_cache: A[
        bool,
        "Disable chunked prefix cache feature for deepseek, which should save overhead for short sequences.",
    ] = False
    disable_overlap_schedule: A[
        bool,
        Arg(
            help="Disable the overlap scheduler, which overlaps the CPU scheduler with GPU model worker.",
            resolvable=True,
        ),
    ] = False
    num_continuous_decode_steps: A[
        Optional[int],
        Arg(
            help="Deprecated. Has no effect.",
            action=DeprecatedAction,
            action_kwargs={"nargs": None, "type": int},
            resolvable=True,
        ),
    ] = None
    scheduler_recv_interval: A[
        int,
        "The interval to poll requests in scheduler. Can be set to >1 to reduce the overhead of this.",
    ] = 1
    enable_mixed_chunk: A[
        bool,
        "Enabling mixing prefill and decode in a batch when using chunked prefill.",
    ] = False

    # -------------------------------------------------------------------------
    # Mamba cache and linear attn
    # -------------------------------------------------------------------------
    max_mamba_cache_size: A[
        Optional[int],
        "The maximum size of the mamba cache.",
    ] = None
    mamba_full_memory_ratio: A[
        Optional[float],
        Arg(
            help="The ratio of mamba state memory to full kv cache memory.",
            resolvable=True,
            fallback=0.9,
        ),
    ] = None

    # -------------------------------------------------------------------------
    # Prefill delayer
    # -------------------------------------------------------------------------
    enable_prefill_delayer: A[
        bool, "Enable prefill delayer for DP attention to reduce idle time."
    ] = False
    prefill_delayer_max_delay_passes: A[
        int,
        "Maximum forward passes to delay prefill.",
    ] = 30
    prefill_delayer_token_usage_low_watermark: A[
        Optional[float], "Token usage low watermark for prefill delayer."
    ] = None
    prefill_delayer_forward_passes_buckets: A[
        Optional[List[float]],
        "Custom buckets for prefill delayer forward passes histogram. 0 and max_delay_passes-1 will be auto-added.",
    ] = None
    prefill_delayer_wait_seconds_buckets: A[
        Optional[List[float]],
        "Custom buckets for prefill delayer wait seconds histogram. 0 will be auto-added.",
    ] = None
    prefill_delayer_queue_min_ratio: A[
        Optional[float],
        (
            "Opt-in to the adaptive queue-based delay trigger (independent of the "
            "slot-based one). Delays prefill until the waiting queue reaches "
            "min(running_req * ratio, prefill_max_requests), falling back to the "
            "observed max_prefill_bs when no request limit is set. Unset (default) "
            "keeps the original slot-only behavior. Typical: 0.1 ~ 0.5."
        ),
    ] = None
    prefill_delayer_max_delay_ms: A[
        Optional[float],
        (
            "Wall-clock cap (ms) on a single queue-trigger delay; once exceeded, "
            "prefill is force-released to bound worst-case TTFT. Only consulted "
            "when --prefill-delayer-queue-min-ratio is set. Typical: 1000 ~ "
            "5000; defaults to 5000 if unset."
        ),
    ] = None
    prefill_delayer_mode: A[
        str,
        Arg(
            help=(
                "'legacy': delay by slot / queue triggers inside the prefill adder. "
                "'coalesce': negotiate once a pass after the waiting queue is ranked; "
                "hold prefill for --prefill-decode-interval passes after any DP rank "
                "prefilled (while decode exists), then until every rank has prefill "
                "work and the group's pending tokens fill --prefill-delayer-fill-ratio "
                "of the chunk, bounded by stall / TTFT / KV-pressure releases. "
                "In coalesce mode the delayer owns --prefill-decode-interval."
            ),
            choices=["legacy", "coalesce"],
        ),
    ] = "legacy"
    prefill_delayer_fill_ratio: A[
        float,
        "Coalesce mode: release once pending tokens >= ratio x chunk x prefillable ranks.",
    ] = 0.9
    prefill_delayer_stall_ticks: A[
        int,
        "Coalesce mode: release after this many passes in which the group's prefill work did not grow.",
    ] = 10
    prefill_delayer_ttft_ticks: A[
        int,
        "Coalesce mode: release after holding a prefill-ready group this many passes.",
    ] = 200
    prefill_delayer_kv_high_watermark: A[
        float,
        "Coalesce mode: release at once when any prefillable rank's KV usage reaches this.",
    ] = 0.9

    # -------------------------------------------------------------------------
    # Min free slots delay (prefill refill batching)
    # -------------------------------------------------------------------------
    min_free_slots_delay: A[
        Optional[int],
        (
            "Hold new prefills until at least N running-request slots have freed "
            "up, so they are admitted in one batch instead of one at a time. "
            "When every waiting request already fits in the free slots, they "
            "are held only a few scheduling rounds. Useful when each admission "
            "is disproportionately expensive, e.g. "
            "speculative decoding with a separate draft prefill pass. An "
            "explicit value always wins, but 1, or a value at or above a DP "
            "rank's running-request limit (its share of --max-running-requests, "
            "lowered by --max-running-requests-cap), disables it. When unset, "
            "DFlash workloads auto-enable the "
            "formula; other workloads stay disabled. Not supported with "
            "pipeline parallelism."
        ),
    ] = None
