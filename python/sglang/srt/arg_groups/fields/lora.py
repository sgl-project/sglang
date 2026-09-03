"""Config fields of the ``lora`` namespace."""

from __future__ import annotations

import argparse
from typing import (
    List,
    Optional,
    Union,
)

import msgspec

from sglang.srt.arg_groups.arg_utils import (
    A,
    Arg,
)
from sglang.srt.arg_groups.argparse_actions import LoRAPathAction
from sglang.srt.arg_groups.choices import LORA_BACKEND_CHOICES
from sglang.srt.lora.lora_registry import LoRARef

SUPPORTED_LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "q_a_proj",
    "kv_a_proj_with_mqa",
    "q_b_proj",
    "kv_b_proj",
    "wq_a",
    "wkv",
    "compressor.wkv",
    "compressor.wgate",
    "wq_b",
    "wo_a",
    "wo_b",
    "wk",
    "weights_proj",
    "gate_proj",
    "self_attn.gate_proj",
    "up_proj",
    "down_proj",
    "qkv_proj",
    "gate_up_proj",
    "embed_tokens",
    "lm_head",
    # Inkling attention projections (merged q/k/v/r and its row-parallel output).
    "qkvr",
    "wo_ud",
    # GDN (GatedDeltaNet) projections
    "in_proj_qkvz",
    "in_proj_ba",
    "out_proj",
]

LORA_TARGET_ALL_MODULES = "all"


class Lora(msgspec.Struct):
    """Namespace ``lora``."""

    _NS_PATH = "lora"

    # -------------------------------------------------------------------------
    # LoRA
    # -------------------------------------------------------------------------
    enable_lora: A[
        Optional[bool],
        "Enable LoRA support for the model. This argument is automatically set to True if `--lora-paths` is provided for backward compatibility.",
    ] = None
    enable_lora_overlap_loading: A[
        Optional[bool],
        "Enable asynchronous LoRA weight loading in order to overlap H2D transfers with GPU compute. This should be enabled if you find that your LoRA workloads are bottlenecked by adapter weight loading, for example when frequently loading large LoRA adapters.",
    ] = None
    max_lora_rank: A[
        Optional[int],
        "The maximum rank of LoRA adapters. If not specified, it will be automatically inferred from the adapters provided in --lora-paths.",
    ] = None
    lora_target_modules: A[
        Optional[Union[set[str], List[str]]],
        Arg(
            help="The union set of all target modules where LoRA should be applied. If not specified, it will be automatically inferred from the adapters provided in --lora-paths. If 'all' is specified, all supported modules will be targeted.",
            nargs="*",
            choices=SUPPORTED_LORA_TARGET_MODULES + [LORA_TARGET_ALL_MODULES],
        ),
    ] = None
    dsv41_lora_can_fuse_wqa_wkv: A[bool, Arg(no_cli=True, resolvable=True)] = False
    lora_paths: A[
        Optional[Union[dict[str, str], List[dict[str, str]], List[str], List[LoRARef]]],
        Arg(
            help='The list of LoRA adapters to load. Each adapter must be specified in one of the following formats: <PATH> | <NAME>=<PATH> | JSON with schema {"lora_name":str,"lora_path":str,"pinned":bool}',
            action=LoRAPathAction,
            action_kwargs={"type": str, "nargs": "*"},
        ),
    ] = None
    max_host_loras: A[
        Optional[int],
        "Maximum number of LoRA adapters held in host (CPU) memory at a time; beyond it, the least recently used unpinned adapter is unloaded when another is loaded. Must be >= `--max-device-loras`. Unset means no limit.",
    ] = None
    max_device_loras: A[
        int,
        "GPU LoRA pool size in adapter slots, including the slot for base-model requests: a batch holds at most this many distinct adapters, and pinned adapters keep their slots. Must be <= `--max-host-loras`. With pipeline parallelism, shared across all in-flight microbatches.",
    ] = 8
    device_lora_eviction_policy: A[
        str,
        Arg(
            help="Eviction policy of the GPU LoRA pool when it is full. 'lru': Least Recently Used (default, better cache efficiency). 'fifo': First-In-First-Out. The host tier (`--max-host-loras`) is always LRU.",
            choices=["lru", "fifo"],
        ),
    ] = "lru"
    lora_backend: A[
        str,
        Arg(
            help="Choose the kernel backend for multi-LoRA serving.",
            choices=LORA_BACKEND_CHOICES,
        ),
    ] = "csgmv"
    max_lora_chunk_size: A[
        Optional[int],
        Arg(
            help="Maximum chunk size for the ChunkedSGMV LoRA backend. Only used when --lora-backend is 'csgmv'. Choosing a larger value might improve performance.",
            choices=[16, 32, 64, 128],
        ),
    ] = 16
    experts_shared_outer_loras: A[
        Optional[bool],
        Arg(
            help="Require shared MoE outer factors (expert_dim=1 for w1/w3 lora_A and w2 lora_B). Use --no-experts-shared-outer-loras to require per-expert factors. By default, infer the layout from preloaded adapters or fall back to per-expert factors. Hot-loaded adapters must match the selected layout.",
            action=argparse.BooleanOptionalAction,
        ),
    ] = None
    lora_use_virtual_experts: A[
        bool,
        "Enable virtual expert computation for MoE models. When set, the model will use virtual expert computation.",
    ] = False
    lora_strict_loading: A[
        bool,
        Arg(
            help="Enable strict loading for LoRA adapters. When set, mismatched or missing keys in the adapter weights will raise an error.",
            action=argparse.BooleanOptionalAction,
        ),
    ] = False
    lora_no_cpu_backup: A[
        bool,
        "Keep streamed LoRA weights on the GPU and drop the staged copy once the adapter is installed in the memory pool, instead of holding a host copy per TP rank. Evicting an adapter from the pool is then refused, so every loaded adapter needs its own slot.",
    ] = False
    lora_drain_wait_threshold: A[
        float,
        "For LoRA adapters whose requests wait longer than this threshold (seconds) and need a slot, selectively drain unpinned running adapters to make room. Draining is best effort: freed slots are not reserved and waiting time is not bounded. Set to 0 to disable draining (default).",
    ] = 0.0
