from __future__ import annotations

import logging
from typing import Optional

from torch import nn

from sglang.srt.configs.model_config import is_unlimited_ocr_v2
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import initialize_deferred_decode_logits
from sglang.srt.layers.sampler import Sampler
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline

logger = logging.getLogger(__name__)


class ShardedGreedyConfiguration:
    def __init__(self):
        self._initialized = False
        self._observer_registration_frozen = False

    def check_observer_change(self, *, observer, previous) -> None:
        if self._observer_registration_frozen and observer is not previous:
            raise ValueError(
                "SGLANG_ENABLE_SHARDED_GREEDY_DECODE freezes observer registration before graph initialization; register the observer before startup or restart with the option disabled"
            )

    def freeze(
        self,
        *,
        # A Torch model's processors are bound through modules(); any other model
        # (the MLX stub) keeps full logits.
        model: object,
        sampling_pipeline: Optional[SamplingPipeline],
        sampling_observer,
        forward_observer,
        forward_hooks,
        uocr_greedy_graph,
        hf_config,
    ) -> Optional[SamplingPipeline]:
        if self._initialized:
            return sampling_pipeline
        requested = envs.SGLANG_ENABLE_SHARDED_GREEDY_DECODE.get()
        local_allowed = (
            requested
            # Non-Torch runners (MLX) hold a stand-in model without modules().
            and isinstance(model, nn.Module)
            and sampling_pipeline is not None
            and type(sampling_pipeline.sampler) is Sampler
            and sampling_pipeline.sampler.supports_torch_greedy_argmax()
            and sampling_pipeline.watermark is None
            and sampling_observer is None
            and forward_observer is None
            # --forward-hooks may read a processor's logits after capture.
            and not forward_hooks
            and uocr_greedy_graph is None
            and not is_unlimited_ocr_v2(hf_config)
            and not any(
                flag.get()
                for flag in (
                    envs.SGLANG_SANITIZE_NAN_LOGITS,
                    envs.SGLANG_ENABLE_NAN_LOGITS_CHECK,
                    envs.SGLANG_ENABLE_ASYNC_ASSERT,
                    envs.SGLANG_TRACE_LOGITS_E2E,
                    envs.SGLANG_TRACE_LOGITS_E2E_SYNC,
                )
            )
        )
        allowed = initialize_deferred_decode_logits(model, local_allowed=local_allowed)
        if (
            sampling_pipeline is not None
            and sampling_pipeline.sharded_greedy_allowed != allowed
        ):
            sampling_pipeline = SamplingPipeline(
                sampler=sampling_pipeline.sampler,
                watermark=sampling_pipeline.watermark,
                sharded_greedy_allowed=allowed,
            )
        self._observer_registration_frozen = allowed
        self._initialized = True
        if requested and not allowed and get_parallel().tp_rank == 0:
            logger.info(
                "SGLANG_ENABLE_SHARDED_GREEDY_DECODE: full logits retained for this model/sampler/observer configuration"
            )
        return sampling_pipeline
