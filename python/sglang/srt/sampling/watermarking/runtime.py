"""Engine entry points into the configured watermark algorithm.

The only place that decides which algorithm runs: each entry point dispatches on
``--watermark-algorithm`` to that algorithm's adapter module, which implements
``interface.WatermarkAdapter``.
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np
import torch

from sglang.srt.runtime_context import get_exec, get_spec
from sglang.srt.sampling.watermarking.gumbel import adapter as gumbel_adapter
from sglang.srt.sampling.watermarking.synthid import adapter as synthid_adapter

if TYPE_CHECKING:
    from sglang.srt.arg_groups.model_override_base import ResolvingConfig
    from sglang.srt.managers.req import Req
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.sampling.watermarking.interface import (
        WatermarkAdapter,
        WatermarkEngine,
        WatermarkPrefill,
        WatermarkRows,
    )

_ADAPTERS: dict[str, WatermarkAdapter] = {
    "gumbel": gumbel_adapter,
    "synthid": synthid_adapter,
}


def make_watermark_engine(
    *,
    max_num_reqs: int,
    max_contexts_per_req: int,
    vocab_size: int,
    device: str,
) -> Optional[WatermarkEngine]:
    features = get_exec().features
    if not features.enable_watermark:
        return None
    return _ADAPTERS[features.watermark_algorithm].make_engine(
        features,
        max_num_reqs=max_num_reqs,
        max_contexts_per_req=max_contexts_per_req,
        vocab_size=vocab_size,
        device=device,
    )


def pd_watermark_policy(engine: Optional[WatermarkEngine]) -> Optional[str]:
    if engine is None:
        return None
    features = get_exec().features
    policy = [
        features.watermark_algorithm,
        features.watermark_default_enabled or features.watermark_enforce_all,
        features.watermark_enforce_all,
        engine.handoff_settings(features),
    ]
    return hashlib.blake2b(
        json.dumps(policy, sort_keys=True).encode(),
        person=b"sglang-pd-wm-v1",
        digest_size=16,
    ).hexdigest()


def seed_pd_watermark(
    engine: WatermarkEngine,
    reqs: Sequence[Req],
    candidates_host: np.ndarray,
) -> None:
    marked = [req for req in reqs if candidates_host[req.kv.req_pool_idx]]
    if marked:
        engine.seed_disagg_decode(marked, get_exec().features)


def num_watermark_fields() -> int:
    features = get_exec().features
    if not features.enable_watermark:
        return 0
    return _ADAPTERS[features.watermark_algorithm].NUM_POOL_FIELDS


def watermark_pool_values(req: Req) -> tuple[bool, Sequence[int]]:
    features = get_exec().features
    return _ADAPTERS[features.watermark_algorithm].pool_values(req, features=features)


def build_watermark_rows(
    values: torch.Tensor, candidates_host: np.ndarray
) -> Optional[WatermarkRows]:
    """The step's rows from its gathered pool values, or None without a candidate
    (always without watermarking: no row is a candidate)."""
    if not candidates_host.any():
        return None
    return _ADAPTERS[get_exec().features.watermark_algorithm].build_rows(
        values, candidates_host.tolist()
    )


def build_watermark_prefill(
    rows: WatermarkRows, reqs: Sequence[Req], num_prefill_rows: int
) -> Optional[WatermarkPrefill]:
    """The step's prefill rows (``WatermarkPrefill``), or None when no row seeds
    and every row commits."""
    features = get_exec().features
    return _ADAPTERS[features.watermark_algorithm].build_prefill(
        rows, reqs, num_prefill_rows, features=features
    )


def watermark_request_enabled(sampling_params: SamplingParams) -> bool:
    features = get_exec().features
    return _ADAPTERS[features.watermark_algorithm].request_enabled(
        sampling_params, features=features
    )


def watermark_requires_exact_acceptance(algorithm) -> bool:
    features = get_exec().features
    if not features.enable_watermark:
        return False
    return algorithm.supports_watermark_block_verify() or (
        algorithm.is_eagle()
        and features.watermark_algorithm == "synthid"
        and not get_spec().speculative_use_rejection_sampling
    )


def check_watermark_algorithm_args(cfg: ResolvingConfig) -> None:
    _ADAPTERS[cfg.watermark_algorithm].check_server_args(cfg)
