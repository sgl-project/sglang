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
from sglang.srt.kv_canary.storage.static import StaticCanaryStorage
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    HybridLinearKVPool,
    MHATokenToKVPool,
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
    enable_unified_memory: bool = False
    enable_hierarchical_cache: bool = False
    dcp_size: int = 1
    pp_size: int = 1
    enable_kv_cache_sharding: bool = False
    enable_nvidia_megakernel: bool = False
    speculative_algorithm: Optional[str] = None
    speculative_eagle_topk: Optional[int] = None
    enable_multi_layer_eagle: bool = False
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
    def from_runtime(cls, *, canary: CanaryConfig) -> CanaryGateConfig:
        spec = get_spec()
        disagg = get_disagg()
        return cls(
            enable_unified_memory=get_memory().enable_unified_memory,
            enable_hierarchical_cache=get_memory().enable_hierarchical_cache,
            dcp_size=get_parallel().dcp_size,
            pp_size=get_parallel().pp_size,
            enable_kv_cache_sharding=get_parallel().enable_kv_cache_sharding,
            enable_nvidia_megakernel=get_exec().kernel.enable_nvidia_megakernel,
            speculative_algorithm=spec.speculative_algorithm,
            speculative_eagle_topk=spec.speculative_eagle_topk,
            enable_multi_layer_eagle=spec.enable_multi_layer_eagle,
            verify_token_check=canary.enable_verify_token_assert,
            chunked_prefill_size=get_schedule().chunked_prefill_size,
            disaggregation_mode=disagg.disaggregation_mode,
            decode_retraction_backup=disagg.disaggregation_decode_retraction_backup,
            decode_host_receive_threshold=disagg.disaggregation_decode_host_receive_threshold,
            real_kv_hash_mode=canary.real_kv_hash_mode,
            fold_v_into_fingerprint=canary.fold_v_into_fingerprint,
        )


def refuse_unsupported_at_install(*, pool: object, config: CanaryGateConfig) -> None:
    _raise_if_any([*_config_refusals(config), *_pool_refusals(pool, config=config)])


def role_switch_refusal(
    *, pool: object, canary: CanaryConfig, new_role: str
) -> Optional[str]:
    """Why the canary cannot check ``pool`` in ``new_role``, which a live PD
    role switch would give it, or None: the gate install runs, for that role. A
    pool admitted as a prefill can be one a decode refuses (its retraction
    backup)."""
    config = msgspec.structs.replace(
        CanaryGateConfig.from_runtime(canary=canary), disaggregation_mode=new_role
    )
    return _refusal([*_config_refusals(config), *_pool_refusals(pool, config=config)])


def refuse_unsupported_at_serving(
    *, tree_cache: BasePrefixCache, sweep_interval: int
) -> None:
    if sweep_interval > 0 and type(tree_cache) is not UnifiedRadixCache:
        _raise_if_any(
            [
                f"--kv-canary-sweep-interval with the {type(tree_cache).__name__} "
                "prefix cache: the sweep walks only the unified radix cache"
            ]
        )


def _config_refusals(config: CanaryGateConfig) -> list[str]:
    reasons = []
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
    # sglang's own bug, which the canary reports: a PD decode's cpu_tensor
    # retraction backup copies the target's KV pool, not the EAGLE draft's own
    # pool on the same slots, so a restored request's draft rows keep stale KV.
    if (
        config.disaggregation_mode == "decode"
        and algorithm == "EAGLE"
        and config.decode_retraction_backup in (None, "cpu_tensor")
    ):
        reasons.append(
            "EAGLE on a PD decode with the cpu_tensor retraction backup: it "
            "restores the target's KV into a retracted request's new slots but "
            "not the draft's own pool; pass "
            "--disaggregation-decode-retraction-backup none"
        )
    return reasons


def _pd_refusals(config: CanaryGateConfig) -> list[str]:
    reasons = []
    if config.disaggregation_mode != "decode":
        return reasons
    if config.decode_host_receive_threshold < 1:
        reasons.append(
            "--disaggregation-decode-host-receive-threshold < 1: a host receive "
            "drops labels"
        )
    # Left unset, the backup is inferred as cpu_tensor while the canary is on.
    if config.decode_retraction_backup == "host_pool":
        reasons.append(
            "--disaggregation-decode-retraction-backup host_pool: the host pool "
            "restores KV without its labels; use cpu_tensor"
        )
    return reasons


def _pool_refusals(pool: object, *, config: CanaryGateConfig) -> list[str]:
    if config.enable_unified_memory:
        return []
    if not StaticCanaryStorage.serves(pool):
        return [f"the {type(pool).__name__} KV pool"]
    reasons = _carriage_refusals(pool, config=config)
    if reasons:
        # One reason per configuration: the carriage reason stands for PD.
        config = msgspec.structs.replace(config, disaggregation_mode="null")
    return reasons + _family_refusals(pool, config=config)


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
    if isinstance(pool, DeepSeekV4TokenToKVPool):
        return "DeepSeek-V4"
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
    if isinstance(pool, DeepSeekV4TokenToKVPool):
        return _deepseek_v4_refusals(pool, config=config)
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


def _deepseek_v4_refusals(
    pool: DeepSeekV4TokenToKVPool, *, config: CanaryGateConfig
) -> list[str]:
    """Only a paged window sub-pool is labelled, by identity alone."""
    if pool.swa_kv_pool is None or pool.swa_req_ring_size is not None:
        return ["DeepSeek-V4 without a paged window pool (a request window or a ring)"]
    reasons = []
    if config.real_kv_hash_mode is not RealKvHashMode.NONE:
        reasons.append(
            f"--kv-canary-real-data {config.real_kv_hash_mode.name.lower()} with "
            "DeepSeek-V4: its window rows are not fingerprinted"
        )
    if config.pp_size > 1:
        reasons.append("DeepSeek-V4 with --pp-size > 1")
    if config.speculative_algorithm is not None:
        reasons.append("DeepSeek-V4 with speculative decoding")
    return reasons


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
    if isinstance(pool.swa_kv_pool, MLATokenToKVPool):
        reasons += _untested_with(
            "sliding-window attention over MLA",
            config=config,
            pd=True,
            pp=True,
            spec=True,
        )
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
        if is_hip():
            reasons.append(f"{mode} with DSA on ROCm: AITER lays index keys out itself")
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
