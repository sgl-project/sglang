# SPDX-License-Identifier: Apache-2.0

"""Motubrain2 robot action pipeline."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from time import perf_counter
from typing import Any

import numpy as np
import torch

from sglang.multimodal_gen.configs.pipeline_configs.motubrain2 import (
    Motubrain2PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.motubrain2 import Motubrain2SamplingParams
from sglang.multimodal_gen.runtime.cache.conditioning import (
    _live_caches,
    conditioning_weights_epoch,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.models.motubrain2.observation import (
    Motubrain2Preprocessor,
)
from sglang.multimodal_gen.runtime.models.motubrain2.policy import (
    Motubrain2PolicyModel,
    _nested_tensor_bytes,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.realtime.session import (
    ActionUpdate,
    BaseRealtimeState,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


class Motubrain2State(BaseRealtimeState):
    """CPU snapshots of the action prefix and generator state."""

    def __init__(self):
        self.values: dict[str, np.ndarray] = {}

    def fork(self) -> Motubrain2State:
        # predict replaces entries and treats the previous arrays as read-only.
        candidate = Motubrain2State()
        candidate.values = self.values.copy()
        return candidate


class Motubrain2ActionStage(PipelineStage):
    def __init__(self, model: Motubrain2PolicyModel, config: Motubrain2PipelineConfig):
        super().__init__()
        self.model = model
        self.preprocess = Motubrain2Preprocessor(config)
        self.encoded: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
        self._encoded_bytes: dict[tuple, int] = {}
        self._encoded_total_bytes = 0
        self._last_epoch = conditioning_weights_epoch()
        _live_caches.add(self)

    def invalidate(self, parameters: set[int] | None = None) -> None:
        del parameters
        self._clear_encoded()
        self._last_epoch = conditioning_weights_epoch()

    def _clear_encoded(self) -> None:
        self.encoded.clear()
        self._encoded_bytes.clear()
        self._encoded_total_bytes = 0

    def _evict_oldest_encoded(self) -> bool:
        if not self.encoded:
            return False
        key, _ = self.encoded.popitem(last=False)
        self._encoded_total_bytes -= self._encoded_bytes.pop(key, 0)
        return True

    def forward(self, batch: Req, server_args: ServerArgs) -> OutputBatch:
        request = batch.extra["motubrain2"]
        options = request["options"]
        worker_state = None
        connection_state = request.get("connection_state")
        if batch.extra.get("action_session"):
            if connection_state is not None or batch.session is None:
                raise RuntimeError("Invalid Motubrain2 session binding")
            # Invalid observations return an error payload, not OutputBatch.error.
            batch.session.action_update = ActionUpdate.KEEP
            worker_state = batch.session.get_or_create_state(Motubrain2State)
            connection_state = worker_state.values
        elif connection_state is not None:
            # The frontend retains the previous socket state until the reply.
            connection_state = connection_state.copy()
        config = server_args.pipeline_config
        timings = {}
        payload = {
            "request_id": batch.request_id,
            "parameters": {"num_inference_steps": batch.num_inference_steps},
            "parallel": {
                "split_group": False,
                "runtime_role": "monolithic",
                "action_sequence_parallel": False,
            },
        }
        if batch.is_warmup:
            actions = np.zeros(
                (config.action_horizon, config.output_action_dim), dtype=np.float32
            )
        else:
            start = perf_counter()
            try:
                observation = self.preprocess(request["observation"])
            except ValueError as exc:
                return OutputBatch(
                    output=[{"_motubrain2_client_error": str(exc)}],
                    metrics=batch.metrics,
                )
            timings["preprocess_ms"] = (perf_counter() - start) * 1000

            start = perf_counter()
            max_bytes = max(
                0, int(server_args.conditioning_cache_max_size_mb * 1024 * 1024)
            )
            epoch = conditioning_weights_epoch()
            global_cache_enabled = (
                not server_args.disable_conditioning_cache and max_bytes > 0
            )
            text_cache = (
                self.model.text_cache
                if isinstance(self.model, Motubrain2PolicyModel)
                else None
            )
            if epoch != self._last_epoch or not global_cache_enabled:
                self._clear_encoded()
                if text_cache is not None:
                    text_cache.sync_epoch(epoch)
                    if not global_cache_enabled:
                        text_cache.clear()
                self._last_epoch = epoch

            cache_enabled = (
                global_cache_enabled
                and options["enable_prefix_cache"]
                and config.enable_global_prefix_cache
                and config.prefix_cache_max_entries > 0
            )
            text_cache_enabled = (
                global_cache_enabled
                and options["enable_prefix_cache"]
                and config.enable_global_prefix_cache
            )
            key = (
                (epoch, self.model.observation_key(observation))
                if cache_enabled
                else None
            )
            example = self.encoded.get(key) if cache_enabled else None
            hit = example is not None
            timings["cache_lookup_ms"] = (perf_counter() - start) * 1000
            if hit:
                self.encoded.move_to_end(key)
            else:
                start = perf_counter()
                budget_ctx = (
                    text_cache.budget_scope(
                        enabled=text_cache_enabled,
                        epoch=epoch,
                        max_bytes=max_bytes,
                        peer_bytes=lambda: self._encoded_total_bytes,
                        evict_peer=lambda _needed: self._evict_oldest_encoded(),
                    )
                    if text_cache is not None
                    else nullcontext()
                )
                with budget_ctx:
                    example = self.model.encode_observation(observation)
                timings["prefix_ms"] = (perf_counter() - start) * 1000
                if cache_enabled:
                    entry_bytes = _nested_tensor_bytes(example)
                    if entry_bytes <= max_bytes:
                        if key in self.encoded:
                            self.encoded.pop(key)
                            self._encoded_total_bytes -= self._encoded_bytes.pop(key, 0)
                        while (
                            self._encoded_total_bytes
                            + (text_cache.total_bytes if text_cache is not None else 0)
                            + entry_bytes
                            > max_bytes
                        ):
                            if self._evict_oldest_encoded():
                                continue
                            if text_cache is not None and text_cache.evict_oldest():
                                continue
                            break
                        used = self._encoded_total_bytes + (
                            text_cache.total_bytes if text_cache is not None else 0
                        )
                        if used + entry_bytes <= max_bytes:
                            self.encoded[key] = example
                            self._encoded_bytes[key] = entry_bytes
                            self._encoded_total_bytes += entry_bytes
                            while len(self.encoded) > config.prefix_cache_max_entries:
                                self._evict_oldest_encoded()
                if config.empty_cache_after_prefix and self.model.device.type == "cuda":
                    torch.cuda.empty_cache()
            payload["cache"] = {
                "hit": hit,
                "scope": "global" if cache_enabled else "request",
                "mode": "exact" if cache_enabled else "disabled",
                "prefix_len": int(example["video"].shape[0]),
            }
            start = perf_counter()
            decoded, native_outputs = self.model.predict(
                observation,
                example,
                num_steps=batch.num_inference_steps,
                generator=batch.generator,
                connection_state=connection_state,
            )
            actions = decoded.cpu().numpy()
            timings["action_denoise_ms"] = (perf_counter() - start) * 1000
            if worker_state is not None:
                batch.session.action_update = (
                    ActionUpdate.COMMIT if connection_state else ActionUpdate.DELETE
                )
            elif connection_state is not None:
                payload["_motubrain2_connection_state"] = connection_state
            if native_outputs is not None:
                payload["decoded_valid"] = native_outputs["decoded_valid"]
                payload["extras"] = {
                    "native_outputs": native_outputs,
                    "decoded_valid": native_outputs["decoded_valid"],
                }
        start = perf_counter()
        payload["actions"] = (
            actions if options["output_format"] == "numpy" else actions.tolist()
        )
        if options["return_timing"]:
            timings["postprocess_ms"] = (perf_counter() - start) * 1000
            payload["timings"] = timings
        return OutputBatch(output=[payload], metrics=batch.metrics)


class Motubrain2Pipeline(ComposedPipelineBase):
    """SGLang Diffusion pipeline for Motubrain2 robot policies."""

    pipeline_name = "Motubrain2Pipeline"
    pipeline_config_cls = Motubrain2PipelineConfig
    sampling_params_cls = Motubrain2SamplingParams
    _required_config_modules: list[str] = []

    def validate_disagg_role(self, role: RoleType) -> None:
        if role != RoleType.MONOLITHIC:
            raise ValueError("Motubrain2Pipeline requires monolithic execution")

    def load_modules(
        self,
        server_args: ServerArgs,
        loaded_modules: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if loaded_modules is not None:
            return loaded_modules
        config: Motubrain2PipelineConfig = server_args.pipeline_config
        model = Motubrain2PolicyModel.from_pretrained(
            self.model_path, config, revision=server_args.revision
        )
        logger.info("Loaded Motubrain2 policy backend: %r", model)
        return {"policy_model": model}

    def create_pipeline_stages(self, server_args: ServerArgs) -> None:
        self.add_stage(
            Motubrain2ActionStage(
                self.get_module("policy_model"), server_args.pipeline_config
            ),
            "motubrain2_actions",
        )


EntryClass = Motubrain2Pipeline
