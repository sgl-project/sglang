"""Configurations the KV canary cannot check yet, refused at startup by name.

The canary checks the labels its own passes and copy paths keep in step with
the KV. A feature that writes, moves or transfers KV around them would report
false violations or index past the label buffers, so it is refused instead.
The first check runs when the canary is installed, and again for the new
role before a live PD role switch; the second once the scheduler has built the
prefix cache.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import msgspec

from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
from sglang.srt.kv_canary.config import HOST_POOL_INCOMPATIBILITY
from sglang.srt.kv_canary.storage.static import StaticCanaryStorage
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    HybridLinearKVPool,
    MHATokenToKVPool,
    MHATokenToKVPoolFP4,
    MLATokenToKVPool,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import (
    attention_backends,
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.utils import is_hip

if TYPE_CHECKING:
    from sglang.srt.kv_canary.config import CanaryConfig
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

# Speculative algorithms whose draft forwards run inside the canary bracket.
_BRACKETED_SPEC_ALGORITHMS = frozenset({"EAGLE", "EAGLE3", "STANDALONE"})
_MHA_BACKENDS = frozenset({"triton", "flashinfer", "fa3", "fa4", "trtllm_mha"})
_MLA_BACKENDS = frozenset(
    {"flashinfer", "flashmla", "trtllm_mla", "triton", "fa3", "fa4"}
)
_DRAFT_WINDOW_BACKENDS = frozenset({"triton", "flashinfer"})


class CanaryGateConfig(msgspec.Struct, frozen=True, kw_only=True):
    # None only for pool-only policy checks before selecting a backend pair.
    backends: tuple[str, str] | None = None
    device: str = "cuda"
    draft_window: int = 0
    is_encoder_decoder: bool = False
    enable_mis: bool = False
    dllm: bool = False
    prefill_cp: bool = False
    compact_verify: bool = False
    piecewise_prefill: bool = False
    enable_unified_memory: bool = False
    enable_hierarchical_cache: bool = False
    dcp_size: int = 1
    pp_size: int = 1
    enable_kv_cache_sharding: bool = False
    enable_nvidia_megakernel: bool = False
    speculative_algorithm: Optional[str] = None
    speculative_eagle_topk: Optional[int] = None
    speculative_adaptive: bool = False
    enable_multi_layer_eagle: bool = False
    disable_radix_cache: bool = False
    verify_token_check: bool = False
    chunked_prefill_size: Optional[int] = None
    disaggregation_mode: str = "null"
    decode_retraction_backup: Optional[str] = None
    decode_host_receive_threshold: float = 1.0
    real_kv_hash_mode: RealKvHashMode = RealKvHashMode.NONE
    fold_v_into_fingerprint: bool = False

    @classmethod
    def from_runtime(cls, *, canary: CanaryConfig, runner) -> CanaryGateConfig:
        from sglang.srt.model_executor.cuda_graph_config import (
            Backend,
            Phase,
            check_cuda_graph_backend,
        )
        from sglang.srt.speculative.ragged_verify import ragged_verify_compact_enabled

        spec = get_spec()
        disagg = get_disagg()
        draft = getattr(runner, "is_draft_worker", False)
        override = getattr(runner, "draft_attention_backend", None) if draft else None
        if hasattr(runner, "prefill_attention_backend_str"):
            pair = (
                runner.prefill_attention_backend_str,
                runner.decode_attention_backend_str,
            )
        else:
            pair = (override, override) if override else attention_backends()
        if not pair or len(pair) != 2 or not all(pair):
            raise ValueError("kv-canary: missing resolved attention backend pair")
        draft_window = 0
        if draft:
            from sglang.srt.speculative.spec_utils import resolve_draft_decode_window

            draft_window, _ = resolve_draft_decode_window(runner)
        return cls(
            backends=pair,
            device=str(getattr(runner, "device", "cuda")).split(":")[0],
            draft_window=draft_window,
            is_encoder_decoder=getattr(
                getattr(runner, "model_config", None), "is_encoder_decoder", False
            ),
            enable_mis=get_exec().features.enable_mis,
            dllm=get_exec().dllm.dllm_algorithm is not None,
            prefill_cp=get_parallel().enable_prefill_cp,
            compact_verify=bool(spec.speculative_algorithm)
            and ragged_verify_compact_enabled(),
            piecewise_prefill=check_cuda_graph_backend(
                Phase.PREFILL, Backend.TC_PIECEWISE
            ),
            enable_unified_memory=get_memory().enable_unified_memory,
            enable_hierarchical_cache=get_memory().enable_hierarchical_cache,
            dcp_size=get_parallel().dcp_size,
            pp_size=get_parallel().pp_size,
            enable_kv_cache_sharding=get_parallel().enable_kv_cache_sharding,
            enable_nvidia_megakernel=get_exec().kernel.enable_nvidia_megakernel,
            speculative_algorithm=spec.speculative_algorithm,
            speculative_eagle_topk=spec.speculative_eagle_topk,
            speculative_adaptive=bool(spec.speculative_adaptive),
            enable_multi_layer_eagle=spec.enable_multi_layer_eagle,
            disable_radix_cache=get_memory().disable_radix_cache,
            verify_token_check=canary.enable_verify_token_assert,
            chunked_prefill_size=get_schedule().chunked_prefill_size,
            disaggregation_mode=disagg.disaggregation_mode,
            decode_retraction_backup=disagg.disaggregation_decode_retraction_backup,
            decode_host_receive_threshold=disagg.disaggregation_decode_host_receive_threshold,
            real_kv_hash_mode=canary.real_kv_hash_mode,
            fold_v_into_fingerprint=canary.fold_v_into_fingerprint,
        )


_BOOL_CONFIG_RULES: tuple[tuple[str, str], ...] = (
    ("is_encoder_decoder", "encoder-decoder cross-attention"),
    ("enable_mis", "multi-item scoring rewrites token positions"),
    ("dllm", "diffusion language models do not write causal prefixes"),
    ("prefill_cp", "prefill context parallelism partitions the attention rows"),
    (
        "compact_verify",
        "compact ragged verification requires variable candidate widths",
    ),
    ("piecewise_prefill", "piecewise prefill graphs cannot bracket all KV reads"),
    ("enable_unified_memory", "--enable-unified-memory"),
    (
        "enable_hierarchical_cache",
        "--enable-hierarchical-cache: HiCache copies KV without its labels",
    ),
    ("enable_kv_cache_sharding", "--enable-kv-cache-sharding"),
    (
        "enable_nvidia_megakernel",
        "--enable-nvidia-megakernel: its kernels write KV unchecked",
    ),
)


def _physical_row_refusals(backend, path: str) -> list[str]:
    """Check the actual dispatcher and all reachable KV readers."""
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

    if (
        not isinstance(backend, AttentionBackend)
        or type(backend).physical_rows is AttentionBackend.physical_rows
    ):
        return [f"{path} {type(backend).__name__} does not expose physical rows"]
    reasons: list[str] = []
    if getattr(backend, "prefill_uses_dequant_workspace", False) or getattr(
        backend, "decode_uses_dequant_workspace", False
    ):
        from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend

        if type(backend).physical_rows is FlashInferAttnBackend.physical_rows:
            reasons.append(f"{path} FlashInfer dequant workspace uses scratch indices")
    for flag, name in (
        ("is_prefill_aware_swa", "prefill-aware SWA"),
        ("local_attn_builder", "chunked local attention"),
        ("fa_skip_kv_cache", "attention bypassing the KV cache"),
    ):
        if getattr(backend, flag, False):
            reasons.append(f"{path} {name} has no supported row view")
    for i, child in enumerate(backend.window_capacity_children()):
        reasons.extend(_physical_row_refusals(child, f"{path} child {i}"))
    return reasons


def _runner_physical_row_refusals(runner) -> list[str]:
    reasons = _physical_row_refusals(runner.attn_backend, "attention")
    model = getattr(runner, "model", None)
    if model is not None and any(
        getattr(layer, "window_anchor_at_start", False) for layer in model.modules()
    ):
        reasons.append("attention with the window anchored at the start")
    if (
        runner.is_draft_worker
        and (draft := getattr(runner, "draft_attn_backend", None)) is not None
    ):
        for step, backend in enumerate(draft.attn_backends):
            reasons.extend(_physical_row_refusals(backend, f"draft step {step}"))
    return reasons


def check_canary_backends(runner) -> None:
    """After backend construction or replacement, before any capture."""
    if runner.canary_manager is not None:
        _raise_if_any(_runner_physical_row_refusals(runner))


def refuse_unsupported_at_install(*, pool: object, config: CanaryGateConfig) -> None:
    _raise_if_any([*_config_refusals(config), *_pool_refusals(pool, config=config)])


def role_switch_refusal(
    *, pool: object, canary: CanaryConfig, new_role: str, runner
) -> Optional[str]:
    """Why the canary cannot check ``pool`` in ``new_role`` on a live PD role
    switch, or None."""
    config = msgspec.structs.replace(
        CanaryGateConfig.from_runtime(canary=canary, runner=runner),
        disaggregation_mode=new_role,
    )
    return _refusal(
        [
            *_config_refusals(config),
            *_pool_refusals(pool, config=config),
            *_runner_physical_row_refusals(runner),
        ]
    )


def refuse_unsupported_at_serving(
    *, tree_cache_type: type[BasePrefixCache], sweep_interval: int
) -> None:
    if sweep_interval > 0 and tree_cache_type is not UnifiedRadixCache:
        _raise_if_any(
            [
                f"--kv-canary-sweep-interval with the {tree_cache_type.__name__} "
                "prefix cache: the sweep walks only the unified radix cache"
            ]
        )


def _config_refusals(config: CanaryGateConfig) -> list[str]:
    reasons: list[str] = []
    # PyTorch reports "cuda" on HIP too; refuse ROCm and every non-CUDA device
    # before inspecting pools or backends.
    if is_hip() or config.device in ("hip", "rocm"):
        reasons.append("ROCm is unsupported by KV canary, including AITER and Triton")
    elif config.device != "cuda":
        reasons.append(f"{config.device} has no supported canary kernel")
    reasons.extend(
        reason for attr, reason in _BOOL_CONFIG_RULES if getattr(config, attr)
    )
    if config.dcp_size > 1:
        reasons.append("--dcp-size > 1")
    if config.disaggregation_mode == "decode" and (
        config.decode_host_receive_threshold < 1
        or config.decode_retraction_backup == "host_pool"
    ):
        reasons.append(HOST_POOL_INCOMPATIBILITY)
    reasons.extend(_spec_refusals(config))
    return reasons


def _spec_refusals(config: CanaryGateConfig) -> list[str]:
    algorithm = config.speculative_algorithm
    if algorithm is None:
        return []
    reasons: list[str] = []
    if algorithm not in _BRACKETED_SPEC_ALGORITHMS:
        reasons.append(
            f"--speculative-algorithm {algorithm}: its draft writes KV unchecked"
        )
    if algorithm == "STANDALONE" and not config.disable_radix_cache:
        reasons.append(
            "--speculative-algorithm STANDALONE needs --disable-radix-cache because "
            "the shifted draft boundary is outside the prefix key"
        )
    if config.enable_multi_layer_eagle:
        reasons.extend(
            _untested_with("multi-layer EAGLE", config=config, pd=True, pp=True)
        )
        if config.verify_token_check and (config.chunked_prefill_size or 1) > 0:
            reasons.append(
                "the token check (SGLANG_KV_CANARY_ENABLE_VERIFY_TOKEN_ASSERT) "
                "with multi-layer EAGLE and chunked prefill: the draft's last rows "
                "of a non-final chunk hold the target's sample and the draft's "
                "guesses where the prompt goes on; pass --chunked-prefill-size -1"
            )
    if (config.speculative_eagle_topk or 1) > 1:
        reasons.append(
            "--speculative-eagle-topk > 1: tree drafting moves accepted KV "
            "without its labels"
        )
    if config.speculative_adaptive:
        reasons.append(
            "--speculative-adaptive: adaptive speculative step counts are not "
            "supported with KV canary yet"
        )
    if config.disaggregation_mode != "null" and algorithm != "EAGLE":
        reasons.append(f"--speculative-algorithm {algorithm} with PD disaggregation")
    return reasons


def _pool_leaves(pool: object) -> tuple[tuple[str, object], ...]:
    if isinstance(pool, SWAKVPool):
        return (
            ("sliding-window attention", pool.full_kv_pool),
            ("sliding-window attention", pool.swa_kv_pool),
        )
    if isinstance(pool, HybridLinearKVPool):
        return (("hybrid linear attention", pool.full_kv_pool),)
    return (("", pool),)


def _pool_refusals(pool: object, *, config: CanaryGateConfig) -> list[str]:
    if config.enable_unified_memory:
        return []
    if isinstance(pool, DeepSeekV4TokenToKVPool):
        return ["DeepSeek-V4 has no complete window source before sparse selection"]
    leaves = _pool_leaves(pool)
    unserved_leaves = [
        f"{owner} over the {type(leaf).__name__} pool"
        for owner, leaf in leaves
        if owner and not StaticCanaryStorage.serves(leaf)
    ]
    if unserved_leaves:
        return unserved_leaves
    if not StaticCanaryStorage.serves(pool):
        return [f"the {type(pool).__name__} KV pool"]

    reasons = _attention_route_refusals(pool, config)
    if (
        config.disaggregation_mode == "decode"
        and not StaticCanaryStorage.retraction_carried(pool)
    ):
        reasons.append(
            f"{_pool_name(pool)} on a PD decode: its retraction backup does not "
            "carry its labels"
        )
        # One reason per configuration: the retraction reason stands for PD.
        config = msgspec.structs.replace(config, disaggregation_mode="null")

    if isinstance(pool, SWAKVPool):
        if pool.swa_req_ring_size is not None or pool.request_window is not None:
            return [*reasons, "a per-request sliding-window ring"]
        if isinstance(pool.swa_kv_pool, MLATokenToKVPool) or isinstance(
            pool.full_kv_pool, MLATokenToKVPool
        ):
            reasons.append("sliding-window attention over MLA has no complete row view")
    elif isinstance(pool, HybridLinearKVPool):
        reasons.extend(
            _untested_with("hybrid linear attention", config=config, pp=True, spec=True)
        )

    for _, leaf in leaves:
        reasons.extend(_leaf_refusals(leaf, config=config))
    return list(dict.fromkeys(reasons))


def _attention_route_refusals(pool: object, config: CanaryGateConfig) -> list[str]:
    """Check prefill and decode backend names before capture and on role switch."""
    if config.backends is None:
        return []
    window = isinstance(pool, SWAKVPool)
    base = (
        pool.full_kv_pool if isinstance(pool, (HybridLinearKVPool, SWAKVPool)) else pool
    )
    reasons: list[str] = []
    for phase, backend in zip(("prefill", "decode"), config.backends, strict=True):
        why = None
        if isinstance(base, DSATokenToKVPool):
            if backend != "dsa":
                why = "no complete dense input before sparse selection"
        elif isinstance(base, MLATokenToKVPool):
            if backend not in _MLA_BACKENDS:
                why = "no physical rows for MLA"
            elif phase == "prefill" and backend == "trtllm_mla":
                why = "the chunked MLA prefill can omit the cached address table"
        elif backend == "flashinfer" and (
            isinstance(base, MHATokenToKVPoolFP4)
            or getattr(getattr(base, "quant_method", None), "name", None) == "nvfp4"
        ):
            why = "FlashInfer dequant workspace uses scratch indices"
        elif backend not in _MHA_BACKENDS:
            why = "no qualified shared physical rows"
        elif window and backend == "triton" and phase == "decode":
            why = (
                "a packed window including the current token can omit the "
                "oldest required cached token"
            )
        # Preserve the first route diagnosis rather than overwriting it.
        if (
            why is None
            and phase == "decode"
            and config.draft_window
            and backend not in _DRAFT_WINDOW_BACKENDS
        ):
            why = "no clipped draft row layout"
        if why:
            reasons.append(f"{phase} attention backend {backend}: {why}")
    return reasons


def _pool_name(pool: object) -> str:
    if isinstance(pool, SWAKVPool):
        return (
            f"sliding-window attention over the {type(pool.swa_kv_pool).__name__} pool"
        )
    if isinstance(pool, HybridLinearKVPool):
        return (
            f"hybrid linear attention over the {type(pool.full_kv_pool).__name__} pool"
        )
    if isinstance(pool, MHATokenToKVPool) and pool.kv_cache_layout != "nhd":
        return f"the {pool.kv_cache_layout} KV cache layout"
    if isinstance(pool, MHATokenToKVPool) and pool.is_quantized_kv_cache:
        return f"the {pool.quant_method.name} KV cache"
    return f"the {type(pool).__name__} KV pool"


def _leaf_refusals(leaf: object, *, config: CanaryGateConfig) -> list[str]:
    if isinstance(leaf, MHATokenToKVPool):
        layout = leaf.kv_cache_layout
        if layout == "nhd":
            return []
        if layout not in ("hnd", "vectorized_5d"):
            return [f"the {layout} KV cache layout"]
        reasons: list[str] = []
        if (
            layout == "vectorized_5d"
            and config.real_kv_hash_mode is not RealKvHashMode.NONE
            and config.fold_v_into_fingerprint
        ):
            reasons.append(
                "SGLANG_KV_CANARY_ENABLE_MHA_V with the vectorized_5d KV cache layout: "
                "a token's V elements are not 16-byte loads"
            )
        # Both HND (rejected by get_contiguous_buf_infos) and vectorized_5d are
        # refused on both PD roles.
        reasons.extend(
            _untested_with(
                f"the {layout} KV cache layout",
                config=config,
                pd=True,
                pp=True,
                spec=True,
            )
        )
        return reasons
    if isinstance(leaf, DSATokenToKVPool):
        reasons = []
        if leaf.index_kpool != 1:
            reasons.append(
                "DSA index keys pooled over several tokens (index_kpool != 1)"
            )
        reasons.extend(
            _untested_with("DSA", config=config, pd=True, pp=True, spec=True)
        )
        return reasons
    return []


def _untested_with(
    family: str,
    *,
    config: CanaryGateConfig,
    pd: bool = False,
    pp: bool = False,
    spec: bool = False,
) -> list[str]:
    reasons: list[str] = []
    if pd and config.disaggregation_mode != "null":
        reasons.append(f"{family} with PD disaggregation")
    if pp and config.pp_size > 1:
        reasons.append(f"{family} with --pp-size > 1")
    if spec and config.speculative_algorithm is not None:
        reasons.append(f"{family} with speculative decoding")
    return reasons


def _refusal(reasons: list[str]) -> Optional[str]:
    if not reasons:
        return None
    return (
        "--kv-canary cannot check this configuration yet; run without "
        "--kv-canary, or without: " + "; ".join(reasons)
    )


def _raise_if_any(reasons: list[str]) -> None:
    if (refusal := _refusal(reasons)) is not None:
        raise ValueError(refusal)
