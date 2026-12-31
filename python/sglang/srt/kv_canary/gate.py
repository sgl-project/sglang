"""Configurations the KV canary cannot check yet, refused at startup by name.

The canary checks the labels its own passes and copy paths keep in step with
the KV. A feature that writes, moves or transfers KV around them would report
false violations or index past the label buffers, so it is refused instead.
Check the configuration at install and the actual prefix cache at attachment.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

import msgspec

from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
from sglang.srt.kv_canary.config import HOST_POOL_INCOMPATIBILITY
from sglang.srt.kv_canary.storage.static import StaticCanaryStorage, _routed_role_views
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.kv.memory.views import label_routing, label_view_spec
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import (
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
    elastic_ep_backend: Optional[str] = None
    enable_lmcache: bool = False
    enable_flexkv: bool = False
    radix_cache_backend: Optional[str] = None
    enable_unified_cache_external_linker: bool = False
    dcp_size: int = 1
    pp_size: int = 1
    enable_kv_cache_sharding: bool = False
    enable_megakernel: bool = False
    speculative_algorithm: Optional[str] = None
    speculative_eagle_topk: Optional[int] = None
    speculative_adaptive: bool = False
    enable_multi_layer_eagle: bool = False
    disable_radix_cache: bool = False
    verify_token_check: bool = False
    chunked_prefill_size: Optional[int] = None
    disaggregation_mode: str = "null"
    enable_pd_role_switch: bool = False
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
        from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
            resolve_attention_backend_strs,
        )
        from sglang.srt.speculative.ragged_verify import ragged_verify_compact_enabled

        spec = get_spec()
        disagg = get_disagg()
        resolved = resolve_attention_backend_strs(model_runner=runner)
        pair = (resolved.prefill, resolved.decode)
        if not all(pair):
            raise ValueError("kv-canary: missing resolved attention backend pair")
        draft_window = 0
        if runner.is_draft_worker:
            from sglang.srt.speculative.spec_utils import resolve_draft_decode_window

            draft_window, _ = resolve_draft_decode_window(runner)
        return cls(
            backends=pair,
            device=str(runner.device).split(":")[0],
            draft_window=draft_window,
            is_encoder_decoder=runner.model_config.is_encoder_decoder,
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
            elastic_ep_backend=get_exec().moe.elastic_ep_backend,
            enable_lmcache=get_memory().enable_lmcache,
            enable_flexkv=get_memory().enable_flexkv,
            radix_cache_backend=get_memory().radix_cache_backend,
            enable_unified_cache_external_linker=get_memory().enable_unified_cache_external_linker,
            dcp_size=get_parallel().dcp_size,
            pp_size=get_parallel().pp_size,
            enable_kv_cache_sharding=get_parallel().enable_kv_cache_sharding,
            enable_megakernel=get_exec().kernel.enable_megakernel,
            speculative_algorithm=spec.speculative_algorithm,
            speculative_eagle_topk=spec.speculative_eagle_topk,
            speculative_adaptive=bool(spec.speculative_adaptive),
            enable_multi_layer_eagle=spec.enable_multi_layer_eagle,
            disable_radix_cache=get_memory().disable_radix_cache,
            verify_token_check=canary.enable_verify_token_assert,
            chunked_prefill_size=get_schedule().chunked_prefill_size,
            disaggregation_mode=disagg.disaggregation_mode,
            enable_pd_role_switch=disagg.enable_pd_role_switch,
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
    (
        "enable_pd_role_switch",
        "--enable-pd-role-switch (KV canary requires fixed PD roles)",
    ),
    ("enable_unified_memory", "--enable-unified-memory"),
    (
        "enable_hierarchical_cache",
        "--enable-hierarchical-cache: HiCache copies KV without its labels",
    ),
    ("enable_lmcache", "--enable-lmcache: LMCache restores KV without its labels"),
    (
        "enable_flexkv",
        "--enable-flexkv: FlexKV restores KV without its labels",
    ),
    (
        "enable_unified_cache_external_linker",
        "--enable-unified-cache-external-linker: external KV linkers restore "
        "KV without their labels",
    ),
    ("enable_kv_cache_sharding", "--enable-kv-cache-sharding"),
    (
        "enable_megakernel",
        "--enable-megakernel: its kernels write KV unchecked",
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


def _mode_route_refusals(
    backend,
    path: str,
    *,
    modes: Sequence[object],
    sub_pools: Sequence[str],
) -> list[str]:
    """Query the resolved concrete backend for every reachable (mode, sub_pool)."""
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

    if not isinstance(backend, AttentionBackend):
        return []
    reasons: list[str] = []
    for mode in modes:
        resolved = backend.resolve(mode)
        if not isinstance(resolved, AttentionBackend):
            reasons.append(
                f"{path} ({mode.name}): {type(backend).__name__} resolved to "
                f"{type(resolved).__name__}, expected AttentionBackend"
            )
            continue
        for sub_pool in sub_pools:
            why = resolved.canary_physical_rows_refusal(mode, sub_pool=sub_pool)
            if why is not None:
                reasons.append(f"{path} ({mode.name}, {sub_pool}): {why}")
    return reasons


def _runner_physical_row_refusals(runner) -> list[str]:
    from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
    from sglang.srt.model_executor.forward_mode import ForwardMode

    reasons = _physical_row_refusals(runner.attn_backend, "attention")
    sub_pools = tuple(b.sub_pool for b in runner.canary_manager._bands) or (
        IdSpaceKind.FULL,
    )
    draft = None
    attn_modes: tuple[ForwardMode, ...]
    if runner.is_draft_worker:
        # Even a one-step draft runs draft extend. Only multi-step drafts
        # have separate decode backends, checked below.
        attn_modes = (ForwardMode.EXTEND, ForwardMode.DRAFT_EXTEND_V2)
        draft = getattr(runner, "draft_attn_backend", None)
    else:
        attn_modes = (ForwardMode.EXTEND, ForwardMode.DECODE)
        if get_spec().speculative_algorithm is not None:
            attn_modes += (ForwardMode.TARGET_VERIFY,)
    reasons.extend(
        _mode_route_refusals(
            runner.attn_backend, "attention", modes=attn_modes, sub_pools=sub_pools
        )
    )
    model = getattr(runner, "model", None)
    if model is not None and any(
        getattr(layer, "window_anchor_at_start", False) for layer in model.modules()
    ):
        reasons.append("attention with the window anchored at the start")
    if draft is not None:
        for step, backend in enumerate(draft.attn_backends):
            step_path = f"draft step {step}"
            reasons.extend(_physical_row_refusals(backend, step_path))
            reasons.extend(
                _mode_route_refusals(
                    backend,
                    step_path,
                    modes=(ForwardMode.DECODE,),
                    sub_pools=sub_pools,
                )
            )
    return list(dict.fromkeys(reasons))


def check_canary_backends(runner) -> None:
    """After backend construction or replacement, before any capture."""
    if runner.canary_manager is not None:
        _raise_if_any(_runner_physical_row_refusals(runner))


def refuse_unsupported_at_install(*, pool: object, config: CanaryGateConfig) -> None:
    _raise_if_any([*_config_refusals(config), *_pool_refusals(pool, config=config)])


def decode_graph_recapture_refusal(runner) -> Optional[str]:
    """Check the decode runner's effective buckets before reloading or recapturing."""
    if getattr(runner, "canary_manager", None) is None:
        return None

    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        get_batch_sizes_to_capture,
    )

    if runner.is_draft_worker and runner.owns_no_decode_graph():
        return None
    cfg = get_exec().graph.cuda_graph_config
    if cfg is None or cfg.decode.backend == Backend.DISABLED:
        return None
    width = runner.decode_num_tokens_per_req(
        num_draft_tokens=get_spec().speculative_num_draft_tokens
    )
    buckets, _ = get_batch_sizes_to_capture(
        runner,
        width,
        gathered_buffer_required=any(runner.decode_graph_gather_requirements()),
    )
    return runner.canary_manager.decode_graph_capture_refusal(
        max_bs=max(buckets), width=width
    )


def refuse_mlx_if_canary_enabled() -> None:
    """Refuse --kv-canary before MlxTpModelWorker bypasses ModelRunner install."""
    from sglang.srt.runtime_context import get_observability

    if get_observability().kv_canary != "none":
        _raise_if_any(["MLX backend has no KV canary installation or kernels"])


def refuse_unsupported_at_serving(
    *, tree_cache: BasePrefixCache, sweep_interval: int
) -> None:
    reasons: list[str] = []
    tree_cache_type = type(tree_cache)
    if (
        tree_cache_type.__name__ == "FlexKVRadixCache"
        or getattr(tree_cache, "flexkv_connector", None) is not None
    ):
        reasons.append("FlexKVRadixCache: FlexKV restores KV without its labels")
    if (
        tree_cache_type.__name__ == "LMCacheUnifiedRadixCache"
        or getattr(tree_cache, "lmcache_connector", None) is not None
    ):
        reasons.append("--enable-lmcache: LMCache restores KV without its labels")
    if getattr(tree_cache, "linker_attachment", None) is not None:
        reasons.append(
            "--enable-unified-cache-external-linker: external KV linkers "
            "restore KV without their labels"
        )
    if sweep_interval > 0 and tree_cache_type is not UnifiedRadixCache:
        reasons.append(
            f"--kv-canary-sweep-interval with the {tree_cache_type.__name__} "
            "prefix cache: the sweep walks only the unified radix cache"
        )
    _raise_if_any(reasons)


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
    if config.elastic_ep_backend is not None:
        # Even with resizing off, fault recovery can retry inside one canary step.
        reasons.append(
            "--elastic-ep-backend: Elastic EP retries and resizing are unsupported"
        )
    if config.radix_cache_backend == "flexkv":
        reasons.append(
            "--radix-cache-backend=flexkv: FlexKV restores KV without its labels"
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
        if not config.disable_radix_cache:
            reasons.append(
                "--enable-multi-layer-eagle needs --disable-radix-cache because "
                "the radix cache's one-token bigram lookahead does not cover "
                "draft steps reading two or more tokens ahead"
            )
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


def _pool_refusals(pool: object, *, config: CanaryGateConfig) -> list[str]:
    if config.enable_unified_memory:
        return []
    if isinstance(pool, DeepSeekV4TokenToKVPool):
        return ["DeepSeek-V4 has no complete window source before sparse selection"]
    pairs = _routed_role_views(pool)
    window = label_routing(pool) == "full_and_window"
    owner = "sliding-window attention" if window else "hybrid linear attention"
    if not StaticCanaryStorage.serves(pool):
        if pairs:
            unserved = [
                f"{owner} over the {type(leaf).__name__} pool"
                for _, leaf in pairs
                if not StaticCanaryStorage.serves(leaf)
            ]
            if unserved:
                return unserved
        return [f"the {type(pool).__name__} KV pool"]

    # Role order is full then window, even for a window-only draft.
    leaves = tuple(view for _, view in pairs) if pairs else (pool,)
    reasons = _attention_route_refusals(leaves[0], config, window=window)
    if (
        config.disaggregation_mode == "decode"
        and not StaticCanaryStorage.retraction_carried(pool)
    ):
        name = (
            f"{owner} over the {type(leaves[-1]).__name__} pool"
            if pairs
            else _pool_name(pool)
        )
        reasons.append(
            f"{name} on a PD decode: its retraction backup does not carry its labels"
        )
        # One reason per configuration: the retraction reason stands for PD.
        config = msgspec.structs.replace(config, disaggregation_mode="null")

    if window:
        if (
            getattr(pool, "swa_req_ring_size", None) is not None
            or getattr(pool, "request_window", None) is not None
        ):
            return [*reasons, "a per-request sliding-window ring"]
        if any(label_view_spec(leaf).rows != "separate_kv" for leaf in leaves):
            reasons.append("sliding-window attention over MLA has no complete row view")
    elif pairs:
        reasons.extend(
            _untested_with("hybrid linear attention", config=config, pp=True, spec=True)
        )

    for leaf in leaves:
        reasons.extend(_leaf_refusals(leaf, config=config))
    return list(dict.fromkeys(reasons))


def _attention_route_refusals(
    base: object, config: CanaryGateConfig, *, window: bool
) -> list[str]:
    """Check prefill and decode backend names before capture."""
    if config.backends is None:
        return []
    spec = label_view_spec(base)
    assert spec is not None
    reasons: list[str] = []
    for phase, backend in zip(("prefill", "decode"), config.backends, strict=True):
        why = None
        if spec.rows == "indexed_latent":
            if backend != "dsa":
                why = "no complete dense input before sparse selection"
        elif spec.rows == "latent":
            if backend not in _MLA_BACKENDS:
                why = "no physical rows for MLA"
            elif phase == "prefill" and backend == "trtllm_mla":
                why = "the chunked MLA prefill can omit the cached address table"
        elif backend == "flashinfer" and (
            spec.packed_fp4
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
    spec = label_view_spec(pool)
    if spec is not None and spec.rows == "separate_kv":
        if pool.kv_cache_layout != "nhd":
            return f"the {pool.kv_cache_layout} KV cache layout"
        method = getattr(getattr(pool, "quant_method", None), "name", None)
        if getattr(pool, "is_quantized_kv_cache", False) and method:
            return f"the {method} KV cache"
    return f"the {type(pool).__name__} KV pool"


def _leaf_refusals(leaf: object, *, config: CanaryGateConfig) -> list[str]:
    spec = label_view_spec(leaf)
    assert spec is not None
    if spec.rows == "separate_kv":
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
    if spec.rows == "indexed_latent":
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


def _raise_if_any(reasons: list[str]) -> None:
    if reasons:
        raise ValueError(
            "--kv-canary cannot check this configuration yet; run without "
            "--kv-canary, or without: " + "; ".join(reasons)
        )
