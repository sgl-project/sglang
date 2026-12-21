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

# The speculative algorithms whose draft forwards run inside the canary bracket.
_BRACKETED_SPEC_ALGORITHMS = frozenset({"EAGLE", "EAGLE3", "STANDALONE"})


class CanaryGateConfig(msgspec.Struct, frozen=True, kw_only=True):
    # None only for policy tests that exercise a pool before selecting a backend.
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
    enable_multi_layer_eagle: bool = False
    disable_radix_cache: bool = False
    # The token check (SGLANG_KV_CANARY_ENABLE_VERIFY_TOKEN_ASSERT), and the
    # chunk size it meets (-1: whole prompts).
    verify_token_check: bool = False
    chunked_prefill_size: Optional[int] = None
    disaggregation_mode: str = "null"
    decode_retraction_backup: Optional[str] = None
    decode_host_receive_threshold: float = 1.0
    # What the labels' fingerprints cover (--kv-canary-real-data,
    # SGLANG_KV_CANARY_ENABLE_MHA_V).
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
        # Installation precedes backend construction. Use the runner's
        # draft override here, then check the concrete objects before capture.
        from sglang.srt.runtime_context import attention_backends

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


def _physical_row_refusals(backend, path: str) -> list[str]:
    """Check the actual dispatcher and all reachable KV readers.

    A hybrid-linear backend exposes only its KV child. A TBO dispatcher
    inherits the base no-op even if its primary implements physical_rows.
    """
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

    if (
        not isinstance(backend, AttentionBackend)
        or type(backend).physical_rows is AttentionBackend.physical_rows
    ):
        return [f"{path} {type(backend).__name__} does not expose physical rows"]
    reasons = []
    # Inherited FlashInfer flags also exist on TRT-LLM, which supplies its
    # own persistent page table. Check which implementation lends the IDs.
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
    """Why the canary cannot check ``pool`` in ``new_role``, which a live PD
    role switch would give it, or None: the gate install runs, for that role. A
    pool admitted as a prefill can be one a decode refuses (its retraction
    backup)."""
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
    reasons = []
    # PyTorch also reports "cuda" on HIP. No ROCm backend is qualified
    # for the lifetime of the borrowed physical IDs in this release.
    if is_hip() or config.device in ("hip", "rocm"):
        reasons.append("ROCm is unsupported by KV canary, including AITER and Triton")
    if config.is_encoder_decoder:
        reasons.append("encoder-decoder cross-attention")
    if config.enable_mis:
        reasons.append("multi-item scoring rewrites token positions")
    if config.dllm:
        reasons.append("diffusion language models do not write causal prefixes")
    if config.prefill_cp:
        reasons.append("prefill context parallelism partitions the attention rows")
    if config.compact_verify:
        reasons.append("compact ragged verification requires variable candidate widths")
    if config.piecewise_prefill:
        reasons.append("piecewise prefill graphs cannot bracket all KV reads")
    if config.enable_unified_memory:
        reasons.append("--enable-unified-memory")
    if config.enable_hierarchical_cache:
        reasons.append(
            "--enable-hierarchical-cache: HiCache copies KV without its labels"
        )
    if config.dcp_size > 1:
        reasons.append("--dcp-size > 1")
    if config.enable_kv_cache_sharding:
        reasons.append("--enable-kv-cache-sharding")
    if config.enable_nvidia_megakernel:
        reasons.append("--enable-nvidia-megakernel: its kernels write KV unchecked")
    reasons += _spec_refusals(config)
    reasons += _pd_refusals(config)
    return reasons


def _spec_refusals(config: CanaryGateConfig) -> list[str]:
    algorithm = config.speculative_algorithm
    if algorithm is None:
        return []
    reasons = []
    if algorithm not in _BRACKETED_SPEC_ALGORITHMS:
        reasons.append(
            f"--speculative-algorithm {algorithm}: its draft writes KV unchecked"
        )
    # Standalone rotates draft inputs like EAGLE, but kv_cache_builder
    # enables bigram radix keys only for is_eagle(). Two equal prefixes
    # with different next tokens can share an incompatible last draft row.
    if algorithm == "STANDALONE" and not config.disable_radix_cache:
        reasons.append(
            "--speculative-algorithm STANDALONE needs --disable-radix-cache because the shifted draft boundary is outside the prefix key"
        )
    if config.enable_multi_layer_eagle:
        reasons += _untested_with("multi-layer EAGLE", config=config, pd=True, pp=True)
        if config.verify_token_check and (config.chunked_prefill_size or 1) > 0:
            # sglang's own bug, which the token check reports: EAGLE reads the
            # prompt past a non-final chunk (#26329), multi-layer EAGLE not yet.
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
    # An EAGLE draft's labels ride in the target's PD component, tested end to end.
    if config.disaggregation_mode != "null" and algorithm != "EAGLE":
        reasons.append(f"--speculative-algorithm {algorithm} with PD disaggregation")
    return reasons


def _pd_refusals(config: CanaryGateConfig) -> list[str]:
    if config.disaggregation_mode == "decode" and (
        config.decode_host_receive_threshold < 1
        or config.decode_retraction_backup == "host_pool"
    ):
        return [HOST_POOL_INCOMPATIBILITY]
    return []


def _pool_refusals(pool: object, *, config: CanaryGateConfig) -> list[str]:
    if config.enable_unified_memory:
        return []
    if isinstance(pool, DeepSeekV4TokenToKVPool):
        return ["DeepSeek-V4 has no complete window source before sparse selection"]
    if not StaticCanaryStorage.serves(pool):
        return [f"the {type(pool).__name__} KV pool"]
    routes = _attention_route_refusals(pool, config)
    reasons = _carriage_refusals(pool, config=config)
    if reasons:
        # One reason per configuration: the carriage reason stands for PD.
        config = msgspec.structs.replace(config, disaggregation_mode="null")
    return routes + reasons + _family_refusals(pool, config=config)


def _attention_route_refusals(pool, config):
    """Check every selected phase before capture and again on a role switch.

    A backend name alone cannot certify a particular launch. The producer must
    still supply a stable view of the selected tokens.
    """
    if config.backends is None:
        return []
    if config.device != "cuda":
        return [f"{config.device} has no supported canary kernel"]
    window = isinstance(pool, SWAKVPool)
    base = (
        pool.full_kv_pool if isinstance(pool, (HybridLinearKVPool, SWAKVPool)) else pool
    )
    reasons = []
    for phase, backend in zip(("prefill", "decode"), config.backends, strict=True):
        why = None
        if isinstance(base, DSATokenToKVPool):
            if backend != "dsa" or base.index_kpool != 1:
                why = "no complete dense input before sparse selection"
        elif isinstance(base, MLATokenToKVPool):
            if backend not in {
                "flashinfer",
                "flashmla",
                "trtllm_mla",
                "triton",
                "fa3",
                "fa4",
            }:
                why = "no physical rows for MLA"
            elif phase == "prefill" and backend == "trtllm_mla":
                why = "the chunked MLA prefill can omit the cached address table"
        elif backend == "flashinfer" and (
            isinstance(base, MHATokenToKVPoolFP4)
            or getattr(getattr(base, "quant_method", None), "name", None) == "nvfp4"
        ):
            why = "FlashInfer dequant workspace uses scratch indices"
        elif backend not in {"triton", "flashinfer", "fa3", "fa4", "trtllm_mha"}:
            why = "no qualified shared physical rows"
        elif window and backend == "triton" and phase == "decode":
            why = "a packed window including the current token can omit the oldest required cached token"
        if (
            phase == "decode"
            and config.draft_window
            and backend not in {"triton", "flashinfer"}
        ):
            why = "no clipped draft row layout"
        if why:
            reasons.append(f"{phase} attention backend {backend}: {why}")
    return reasons


def _carriage_refusals(pool: object, *, config: CanaryGateConfig) -> list[str]:
    """PD transfers KV, and a PD decode backs it up on retraction: a pool whose
    labels one of them does not carry is refused with it."""
    if config.disaggregation_mode == "null":
        return []
    carriage = StaticCanaryStorage.carriage_of(pool)
    if not carriage.pd:
        return [
            f"{_pool_name(pool)} with PD disaggregation: no transfer carries its labels"
        ]
    if config.disaggregation_mode == "decode" and not carriage.retraction:
        return [
            f"{_pool_name(pool)} on a PD decode: its retraction backup does not "
            "carry its labels"
        ]
    return []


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


def _family_refusals(pool: object, *, config: CanaryGateConfig) -> list[str]:
    if isinstance(pool, SWAKVPool):
        return _window_refusals(pool, config=config)
    if isinstance(pool, HybridLinearKVPool):
        return [
            *_sub_pool_refusals(
                pool.full_kv_pool, owner="hybrid linear attention", config=config
            ),
            *_untested_with(
                "hybrid linear attention", config=config, pp=True, spec=True
            ),
        ]
    return _rows_refusals(pool, config=config)


def _window_refusals(pool: SWAKVPool, *, config: CanaryGateConfig) -> list[str]:
    if pool.swa_req_ring_size is not None or pool.request_window is not None:
        return ["a per-request sliding-window ring"]
    reasons = [
        *_sub_pool_refusals(
            pool.full_kv_pool, owner="sliding-window attention", config=config
        ),
        *_sub_pool_refusals(
            pool.swa_kv_pool, owner="sliding-window attention", config=config
        ),
    ]
    if isinstance(pool.swa_kv_pool, MLATokenToKVPool) or isinstance(
        pool.full_kv_pool, MLATokenToKVPool
    ):
        reasons.append("sliding-window attention over MLA has no complete row view")
    return reasons


def _sub_pool_refusals(
    sub_pool: object, *, owner: str, config: CanaryGateConfig
) -> list[str]:
    if not StaticCanaryStorage.serves(sub_pool):
        return [f"{owner} over the {type(sub_pool).__name__} pool"]
    return _rows_refusals(sub_pool, config=config)


def _rows_refusals(pool: object, *, config: CanaryGateConfig) -> list[str]:
    """What the labels cannot fingerprint in one sub-pool's rows, or have not
    run with yet."""
    if isinstance(pool, MHATokenToKVPool):
        return _mha_layout_refusals(pool, config=config)
    if isinstance(pool, DSATokenToKVPool):
        return _dsa_refusals(pool, config=config)
    return []


def _mha_layout_refusals(
    pool: MHATokenToKVPool, *, config: CanaryGateConfig
) -> list[str]:
    layout = pool.kv_cache_layout
    if layout == "nhd":
        return []
    if layout not in ("hnd", "vectorized_5d"):
        return [f"the {layout} KV cache layout"]
    reasons = []
    hashing = config.real_kv_hash_mode is not RealKvHashMode.NONE
    if layout == "vectorized_5d" and hashing and config.fold_v_into_fingerprint:
        reasons.append(
            "SGLANG_KV_CANARY_ENABLE_MHA_V with the vectorized_5d KV cache layout: "
            "a token's V elements are not 16-byte loads"
        )
    # An HND pool refuses PD and the retraction backup's CPU copy itself.
    reasons += _untested_with(
        f"the {layout} KV cache layout",
        config=config,
        pd=layout == "vectorized_5d",
        pp=True,
        spec=True,
    )
    return reasons


def _dsa_refusals(pool: DSATokenToKVPool, *, config: CanaryGateConfig) -> list[str]:
    reasons = []
    if config.real_kv_hash_mode is not RealKvHashMode.NONE:
        mode = f"--kv-canary-real-data {config.real_kv_hash_mode.name.lower()}"
        if pool.index_kpool > 1:
            reasons.append(f"{mode} with DSA index keys pooled over several tokens")
    reasons += _untested_with("DSA", config=config, pd=True, pp=True, spec=True)
    return reasons


def _untested_with(
    family: str,
    *,
    config: CanaryGateConfig,
    pd: bool = False,
    pp: bool = False,
    spec: bool = False,
) -> list[str]:
    """The features ``family`` has no end-to-end canary test with yet."""
    reasons = []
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
