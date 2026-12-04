"""Config fields of the ``memory`` namespace."""

from __future__ import annotations

import json
from typing import (
    Any,
    Dict,
    Optional,
)

import msgspec

from sglang.srt.arg_groups.arg_utils import (
    A,
    Arg,
)
from sglang.srt.arg_groups.choices import RADIX_EVICTION_POLICY_CHOICES


class Memory(msgspec.Struct):
    """Namespace ``memory``."""

    _NS_PATH = "memory"
    radix_eviction_policy: A[
        str,
        Arg(
            help=(
                "The eviction policy of radix trees. 'lru' stands for Least "
                "Recently Used, 'lfu' stands for Least Frequently Used, 'slru' "
                "stands for Segmented Least Recently Used, 'priority' evicts "
                "lower-priority requests first, and 'tlru' stands for "
                "Tail-Optimized LRU (arXiv:2510.15152), which evicts the part of "
                "a conversation that cannot affect tail TTFT before falling back "
                "to LRU. 'joint_lru' evicts full-attention and SWA KV in one "
                "shared least-recently-used order on a full/SWA hybrid model with "
                "--enable-unified-memory, and acts as 'lru' elsewhere. 'state_cost' "
                "evicts cached recurrent-state checkpoints on hybrid models by the "
                "prefill each one saves, aged by an eviction watermark (state-only, "
                "inspired by FlashStates: paper "
                "https://www.alphaxiv.org/abs/2611.flashstate, code "
                "https://github.com/FutureMLS-Lab/FlashStates, project page "
                "https://flashstates.ai), and acts as 'lru' on other models. "
                "See "
                "https://docs.sglang.io/docs/advanced_features/radix_eviction_policy "
                "for what each policy optimizes for."
            ),
            choices=RADIX_EVICTION_POLICY_CHOICES,
            resolvable=True,
        ),
    ] = "lru"
    # The value alone cannot distinguish the default from an explicit LRU
    # choice, which model-specific defaults must preserve.
    _radix_eviction_policy_explicitly_set: A[bool, Arg(no_cli=True)] = False
    radix_eviction_policy_config: A[
        Optional[Dict[str, Any]],
        Arg(
            help=(
                "Tuning parameters for --radix-eviction-policy, as a json object "
                "passed to the policy as keyword arguments. 'slru' takes "
                "protected_threshold (int, default 2), e.g. "
                "'{\"protected_threshold\": 4}'; 'tlru' takes threshold and "
                "next_prompt_estimate (ints, tokens), e.g. "
                "'{\"threshold\": 4096, \"next_prompt_estimate\": 512}'; 'state_cost' "
                "takes the prefill cost coefficients d and e (floats, only their ratio "
                'matters), e.g. \'{"d": 1.862e-5, "e": 3.33e-6}\'. An '
                "unrecognized key fails at startup, naming the key and the "
                "policy. See "
                "https://docs.sglang.io/docs/advanced_features/radix_eviction_policy#policy-parameters "
                "for the full parameter list."
            ),
            type_parser=json.loads,
        ),
    ] = None
    disable_radix_cache: A[
        bool,
        Arg(
            help="Disable RadixAttention for prefix caching.",
            resolvable=True,
        ),
    ] = False
    enable_page_major_kv_layout: A[
        bool,
        "Store the Mamba state and full/SWA KV caches as one entry per token "
        "slot, holding every layer's state, in a single page-granular buffer "
        "instead of one buffer per layer. Implied by --enable-unified-memory, "
        "and currently supported only with it.",
    ] = False
    enable_unified_memory: A[
        bool,
        "Replace the statically-partitioned hybrid-model pools (full-attn KV + "
        "SWA/Mamba state) with one byte buffer split dynamically between "
        "sub-pools. Requires stride-aware attention, linear-attention and Mamba "
        "backends; the allowed backends and the supported PD-disaggregation and "
        "speculative-decoding configurations are validated at startup.",
    ] = False
    enable_session_radix_cache: A[
        bool,
        "Track per-session references on UnifiedRadixCache KV: eviction consumes unreferenced entries before referenced ones, and closing a session only dereferences its KV.",
    ] = False
    radix_cache_backend: A[
        Optional[str],
        "Name of a radix-cache backend previously registered via register_radix_cache_backend. Omit this flag to use the built-in default cache selection chain.",
    ] = None

    # -------------------------------------------------------------------------
    # Hierarchical cache
    # -------------------------------------------------------------------------
    enable_hierarchical_cache: A[
        bool,
        Arg(help="Enable hierarchical cache", aliases=["--enable-hicache"]),
    ] = False
    hicache_host_memory_mode: A[
        Optional[str],
        Arg(
            help="Whether host memory is a persistent HiCache tier (cache) or a transient staging buffer between GPU and the storage backend (buffer_only). buffer_only requires --hicache-storage-backend. Defaults to cache, or to buffer_only on a GPU that shares memory with the host (e.g. GB10) when a storage backend is set.",
            choices=["cache", "buffer_only"],
            resolvable=True,
            fallback="cache",
        ),
    ] = None
    hicache_ratio: A[
        Optional[float],
        "The ratio of the size of host KV cache memory pool to the size of device pool. Defaults to 2.0 in cache mode, 1.2 in buffer_only mode, or 0.2 for backup-only host-pool decode retraction.",
    ] = None
    hicache_size: A[
        int,
        Arg(
            help="The size of host KV cache memory pool in gigabytes. Overrides --hicache-ratio in either host memory mode.",
            resolvable=True,
        ),
    ] = 0
    hicache_size_by_headroom: A[
        Optional[str],
        "Pick --hicache-size per node from the host memory headroom measured at startup, before any rank allocates its host pool: comma-separated <headroom GiB>:<size GB> pairs, e.g. '760:185,735:180'. Headroom is the node's available memory, bounded by visible cgroup limits, shared by all its ranks; size is per rank, as in --hicache-size. The highest threshold the headroom reaches sets the size, else --hicache-size applies. All ranks of a server use the smallest size any of its nodes picks. Requires --hicache-size.",
    ] = None
    hicache_host_memory_fraction: A[
        Optional[float],
        "Fraction of the available host memory, bounded by visible cgroup memory.max/memory.high or v1 memory limits (after a 10 GiB reserve) that the HiCache host pools of all ranks on this machine may use. Applies only when neither --hicache-ratio nor --hicache-size is set: the default ratio is then reduced until the pools fit. Lower it when several engines share a memory cgroup.",
    ] = 0.8
    hicache_write_policy: A[
        str,
        Arg(
            help="The write policy of hierarchical cache.",
            choices=["write_back", "write_through", "write_through_selective"],
        ),
    ] = "write_through"
    hicache_io_backend: A[
        str,
        Arg(
            help="The IO backend for KV cache transfer between CPU and GPU. 'direct' moves page_first_direct pages with copy engines; 'direct_kernel' moves the same layout with SM copy kernels driven by GPU-side indices (CUDA; MLA KV and DSA indexer pools only; pre-Blackwell PCIe hosts should keep 'direct').",
            choices=["direct", "direct_kernel", "kernel", "kernel_ascend"],
        ),
    ] = "kernel"
    hicache_mem_layout: A[
        str,
        Arg(
            help="The layout of host memory pool for hierarchical cache.",
            choices=[
                "layer_first",
                "page_first",
                "page_first_direct",
                "page_first_kv_split",
                "layer_first_kv_split",
                "page_head",
                "page_unified",
            ],
        ),
    ] = "page_first"
    hicache_storage_backend: A[
        Optional[str],
        Arg(
            help="The storage backend for hierarchical KV cache. Built-in backends: file, fast_file, mooncake, kvcr, npu_memcache, hf3fs, nixl, aibrix, tensorcast, seaweedfs. For dynamic backend, use --hicache-storage-backend-extra-config to specify: backend_name (custom name), module_path (Python module path), class_name (backend class name).",
            choices=[
                "file",
                "fast_file",
                "sim",
                "mooncake",
                "kvcr",
                "npu_memcache",
                "hf3fs",
                "nixl",
                "aibrix",
                "dynamic",
                "eic",
                "simm",
                "mori",
                "shm",
                "tensorcast",
                "seaweedfs",
            ],
        ),
    ] = None
    hicache_storage_prefetch_policy: A[
        str,
        Arg(
            help="Control when prefetching from the storage backend should stop.",
            choices=["best_effort", "wait_complete", "timeout"],
        ),
    ] = "timeout"
    hicache_storage_backend_extra_config: A[
        Optional[str],
        "A dictionary in JSON string format, or a string starting with a leading '@' and a config file in JSON/YAML/TOML format, containing extra configuration for the storage backend.",
    ] = None
    hicache_storage_prefetch_retry_poll_interval: A[
        int,
        Arg(
            help=(
                "Scheduling passes a queued request waits before its storage "
                "availability check is re-issued, when the prefetch found "
                "nothing and a backup may still be committing (under load the "
                "first check can run before it does). A re-issue that waits on "
                "staging or a moved match instead goes out on the next pass. "
                "Only passes that reach prefill scheduling count. 0 disables "
                "miss retries; known-hit deferrals are always re-issued."
            ),
        ),
    ] = 8
    hicache_storage_prefetch_retry_max_attempts: A[
        int,
        Arg(
            help=(
                "Storage availability re-issues a queued request may make, paced "
                "miss polls and immediate re-issues alike; past the cap it is "
                "admitted with whatever the device holds. 0 disables re-issues."
            ),
        ),
    ] = 8
    enable_hicache_write_back_device_anchor_lookup: A[
        bool,
        Arg(
            help=(
                "With --hicache-write-policy write_back and a storage backend "
                "in --hicache-host-memory-mode cache, also issue the storage "
                "lookup when the matched prefix ends on a node with no host "
                "copy. write_back backs up only evicted nodes, so the rest of "
                "the prompt can be in storage while its prefix is still on the "
                "device; without this flag that part is recomputed. Applies to "
                "non-disaggregated and prefill servers; a decode server's prefix "
                "match still issues the storage lookup only from a node with a "
                "host copy or from the root."
            ),
        ),
    ] = False
    enable_hicache_exclusive_l3: A[
        bool,
        Arg(
            help=(
                "With --hicache-write-policy write_back and a storage backend "
                "in --hicache-host-memory-mode cache, write a page to storage "
                "when it is about to leave the host tier instead of when it "
                "enters it, so storage holds what the host evicted and its "
                "capacity adds to the host's. Pages the host evicts before "
                "their write lands are dropped. Pair it with "
                "--enable-hicache-write-back-device-anchor-lookup so a prefix "
                "still on the device can reach its continuation in storage."
            ),
        ),
    ] = False
    enable_hicache_exclusive_l3_move_on_reload: A[
        bool,
        Arg(
            help=(
                "With --enable-hicache-exclusive-l3, a storage backend that "
                "can remove pages (Mooncake; the file backend without a size "
                "limit) and no --enable-kv-cache-sharding: a page reloaded from storage into the host tier is "
                "removed from storage once the backend's read lease has expired, "
                "unless it left the host tier or was written again first, and is "
                "written again ahead of its host eviction like any host-only "
                "page. Other servers sharing the store no longer find a page "
                "this server reloaded until it is written again."
            ),
        ),
    ] = False
    enable_hicache_l3_settle_miss_at_pp0: A[
        bool,
        Arg(
            help=(
                "With a storage backend in --hicache-host-memory-mode cache and "
                "pipeline parallelism, admit a request at the next scheduler "
                "step as a storage miss once pipeline stage 0's own storage "
                "query finds fewer hit tokens than the prefetch threshold, "
                "instead of waiting for every stage's query. Stage 0 then runs "
                "its storage queries on a separate thread."
            ),
        ),
    ] = False

    hicache_storage_key_scheme: A[
        str,
        Arg(
            help=(
                "How L3 storage object keys encode what an object holds. "
                "'rank-suffix' (legacy): keys carry the writer's tp/pp/cp rank, "
                "so only a bit-identical topology can reuse the cache. "
                "'unified': keys carry topology-free grid coordinates (a "
                "namespace digest plus absolute layer and head-group indices), "
                "so any topology whose shards tile the same grid shares one "
                "cache. Implies --hicache-mem-layout page_unified and "
                "--hicache-io-backend kernel. For dense MHA/MLA, the file and "
                "mooncake backends store one object per head/layer chunk. "
                "Ordinary DSA KV + indexer and DeepSeek V4/V4.1 native pools "
                "require the file backend and store complete pages per global "
                "owner layer. These pools require CP=1, DCP=1 and no draft sidecars."
            ),
            choices=["rank-suffix", "unified"],
        ),
    ] = "rank-suffix"
    hicache_storage_head_partition: A[
        Optional[int],
        Arg(
            help=(
                "KV heads per L3 chunk under --hicache-storage-key-scheme "
                "unified. A FLEET-WIDE agreement, not a local tuning knob: it "
                "fixes chunk boundaries, and the boundaries are part of the key "
                "namespace. Set it to total_kv_heads divided by the lcm of the "
                "attention-TP sizes in the fleet, so every member's local head "
                "count is a whole number of chunks. Unset, each deployment keys "
                "to its own head count and shares only with its own TP size. "
                "MLA-family models replicate KV across ranks and ignore it. "
                "DSA and DeepSeek V4/V4.1 native pools require unset or 1."
            ),
        ),
    ] = None
    hicache_storage_layer_partition: A[
        Optional[int],
        Arg(
            help=(
                "Layers per L3 chunk under --hicache-storage-key-scheme "
                "unified; the pipeline-parallel counterpart of "
                "--hicache-storage-head-partition and equally fleet-wide. Every "
                "stage must START on a multiple of it; only the final stage may "
                "end short, and that remainder forms the last chunk. Unset, "
                "each stage stores its own layer range and shares only with an "
                "identical split. DSA and DeepSeek V4/V4.1 native pools "
                "require unset or 1 and store each global owner layer separately."
            ),
        ),
    ] = None

    # -------------------------------------------------------------------------
    # Unified Radix Cache
    # -------------------------------------------------------------------------
    enable_unified_cache_external_linker: A[
        bool,
        "Link UnifiedRadixCache directly to an external KV store (direct L3), with no host cache tier.",
    ] = False
    unified_cache_external_linker_backend: A[
        str,
        Arg(
            help="Storage backend for --enable-unified-cache-external-linker.",
            choices=["mooncake", "mori", "supernode", "dynamic"],
        ),
    ] = "mooncake"
    unified_cache_external_linker_config: A[
        Optional[Dict[str, Any]],
        Arg(
            help=(
                "JSON configuration for the selected linker backend. Common "
                "options include load_mode (layer_wise or prefetch) and "
                "prefetch_policy (best_effort, wait_complete, or timeout). "
                "Defaults are layer_wise and timeout. Prefetch lookup is synchronous "
                "by default. Set prefetch_async_lookup to true to enable asynchronous "
                "lookup in prefetch mode. Built-in backends accept storage options "
                "directly. The dynamic backend "
                "requires linker (class name), linker_module_path (Python "
                "module), and optional linker_extra_config (object). May be "
                "supplied while the linker is disabled."
            ),
            type_parser=json.loads,
        ),
    ] = None
    enable_linker_mla_dedup: A[
        bool,
        "Load replicated MLA KV on rank 0 and broadcast each layer with the Mooncake linker.",
    ] = False

    # -------------------------------------------------------------------------
    # Hierarchical sparse attention
    # -------------------------------------------------------------------------
    enable_hisparse: A[bool, "Enable hierarchical sparse attention"] = False
    hisparse_config: A[
        Optional[str],
        Arg(
            help='A dictionary in JSON string format for hierarchical sparse attention configuration. Example: \'{"top_k": 2048, "device_buffer_size": 4096, "host_to_device_ratio": 2}\'',
            aliases=["--hierarchical-sparse-attention-extra-config"],
        ),
    ] = None

    # -------------------------------------------------------------------------
    # Hierarchical engram
    # -------------------------------------------------------------------------
    enable_hi_engram: A[
        bool,
        "Enable HiCache Engram storage. Configure the backend through --hi-engram-config.",
    ] = False
    hi_engram_config: A[
        Optional[str],
        'A dictionary in JSON string format for hierarchical Engram storage. Example: {"backend": "local", "local_dir": "/dev/shm/sglang-engram"}',
    ] = None

    # -------------------------------------------------------------------------
    # LMCache
    # -------------------------------------------------------------------------
    enable_lmcache: A[
        bool, "Using LMCache as an alternative hierarchical cache solution"
    ] = False
    lmcache_config_file: A[
        Optional[str],
        "Path to the LMCache YAML configuration file",
    ] = None

    # -------------------------------------------------------------------------
    # FlexKV
    # -------------------------------------------------------------------------
    enable_flexkv: A[
        bool,
        (
            "Route the default RadixCache through FlexKV's KVManager for "
            "host-tier (CPU / SSD / Remote) KV cache offload. Equivalent "
            "to --radix-cache-backend=flexkv but also participates in the "
            "auto-selection chain alongside --enable-lmcache."
        ),
    ] = False
    flexkv_config_file: A[
        Optional[str],
        (
            "Path to the FlexKV YAML / JSON configuration file. "
            "Equivalent to setting the FLEXKV_CONFIG_PATH environment "
            "variable."
        ),
    ] = None
