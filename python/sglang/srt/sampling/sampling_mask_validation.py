"""Request admission for sampling logprobs and masks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.disaggregation.utils import TransferBackend, lacks_decode_peer
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.mlx.runtime import use_mlx
from sglang.srt.sampling.sampling_params import TOP_K_ALL, SamplingParams
from sglang.srt.speculative.spec_sampling_mask import (
    validate_spec_sampling_mask_request,
)

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def validate_sampling_mask_request(
    req: Req,
    *,
    max_tokens: int,
    spec_algorithm: SpeculativeAlgorithm,
    disaggregation_mode: DisaggregationMode,
    transfer_backend: TransferBackend,
) -> Optional[str]:
    """Return an error when this server cannot serve the request's sampling flags.

    The sampler, not this check, enforces each row's exact size."""
    if req.captures_sampling and disaggregation_mode == DisaggregationMode.DECODE:
        if (
            transfer_backend == TransferBackend.FAKE
            or req.bootstrap_host == FAKE_BOOTSTRAP_HOST
        ):
            return (
                "Fake PD decode synthesizes its first token without a sampler. "
                "return_sampling_logprobs or return_sampling_mask requires a real prefill result."
            )
        if req.bootstrap_host is None:
            return (
                "PD decode sampling output requests require a bootstrap_host "
                "identifying the real prefill peer."
            )

    if req.sampling_params.max_new_tokens == 0:
        # No output token, so no row to bound or transfer.
        return None

    if req.captures_sampling and use_mlx():
        return (
            "The MLX backend does not support return_sampling_logprobs or "
            "return_sampling_mask with top-k/top-p/min-p sampling."
        )

    if (
        req.captures_sampling
        and disaggregation_mode != DisaggregationMode.NULL
        and not lacks_decode_peer(
            req,
            disaggregation_mode=disaggregation_mode,
            transfer_backend=transfer_backend,
        )
        and not envs.SGLANG_ENABLE_DISAGG_SAMPLING_MASK.get()
    ):
        return (
            "return_sampling_logprobs or return_sampling_mask requires SGLANG_ENABLE_DISAGG_SAMPLING_MASK=1 on "
            "both prefill and decode servers when using disaggregated serving."
        )

    if req.captures_sampling and req.return_sampling_mask:
        error_msg = _validate_support_bound(req.sampling_params, max_tokens)
        if error_msg is not None:
            return error_msg
    # An unfiltered request reads the output token logprob instead, which describes
    # the draw only under the same exact acceptance.
    if not spec_algorithm.is_none():
        return validate_spec_sampling_mask_request(req, spec_algorithm)
    return None


def _validate_support_bound(
    sampling_params: SamplingParams, max_tokens: int
) -> Optional[str]:
    top_k = sampling_params.top_k
    finite_top_k = top_k != TOP_K_ALL and 1 <= top_k <= max_tokens
    top_p_only = (
        top_k == TOP_K_ALL and sampling_params.top_p < 1 and sampling_params.min_p == 0
    )
    if finite_top_k or top_p_only:
        return None
    return (
        f"return_sampling_mask requires 1 <= top_k <= {max_tokens} "
        "(--sampling-mask-max-tokens) or top-p-only sampling (top_p < 1, min_p = 0, "
        f"top_k unset or -1); got top_k={-1 if top_k == TOP_K_ALL else top_k}, "
        f"top_p={sampling_params.top_p}, min_p={sampling_params.min_p}."
    )
