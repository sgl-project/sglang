# SPDX-License-Identifier: Apache-2.0
"""FineART-VLA on the Pi0.5 action pipeline. Clients send normalized state."""

import time

import numpy as np
import torch

from sglang.multimodal_gen.configs.pipeline_configs.fineart_vla import FineARTVLAConfig
from sglang.multimodal_gen.runtime.models.vlas.fineart_vla import decode_subtask
from sglang.multimodal_gen.runtime.pipelines.pi05 import Pi05Pipeline
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.pi05_preprocess import (
    Pi05Preprocessor,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.vla import (
    VLAActionDenoisingStage,
    VLAActionPostprocessStage,
    vla_state,
    vla_timings,
)


class FineARTPreprocessor(Pi05Preprocessor):
    def encode_text(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        ids = [self.tokenizer.bos_token_id, *ids]
        if len(ids) > self.config.max_token_len:
            raise ValueError("FineART prompt exceeds the checkpoint token limit")
        tokens = torch.tensor([ids], dtype=torch.long)
        return tokens, torch.ones_like(tokens, dtype=torch.bool)

    def _tokenize(self, prompt, state):
        return self.action_tokens(prompt[0], state)

    def __call__(self, raw):
        if (
            raw.get("subtask_mode", "action") != "action"
            and raw.get("tokens") is None
            and raw.get("tokenized_prompt") is None
        ):
            prompt = raw.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("FineART prediction requires a task or token IDs")
            tokens, masks = self.encode_text(f"User: {prompt}\nAssistant:")
            raw = {**raw, "tokens": tokens, "token_masks": masks}
        obs = super().__call__(raw)
        tokens, mask = obs.tokens, obs.token_masks
        if (
            tokens.ndim != 2
            or tokens.shape[0] != 1
            or tokens.shape != mask.shape
            or tokens.shape[1] > self.config.max_token_len
            or not mask.any()
            or (mask[:, 1:] & ~mask[:, :-1]).any()
            or (tokens < 0).any()
            or (tokens >= 257152).any()
        ):
            raise ValueError("Expected valid, right-padded FineART token IDs and mask")
        return obs

    def action_tokens(self, subtask, state):
        if state is not None:
            if not torch.isfinite(state).all() or state.shape != (
                1,
                self.config.state_dim,
            ):
                raise ValueError("Expected one finite normalized FineART state vector")
            bins = np.linspace(-1, 1, 257)[:-1]
            values = np.digitize(state[0].cpu().numpy(), bins) - 1
            subtask += ", State: " + " ".join(map(str, values)) + ";"
        return self.encode_text(f"User: {subtask}\n")


class FineARTPrefixStage(PipelineStage):
    def __init__(self, model, preprocessor):
        super().__init__()
        self.model = model
        self.processor = preprocessor

    @torch.inference_mode()
    def forward(self, batch, server_args):
        state = vla_state(batch)
        if batch.is_warmup:
            state["prefix_context"] = None
            return batch
        start = time.perf_counter()
        raw = dict(state.get("observation") or {})
        raw.setdefault("prompt", batch.prompt)
        mode = raw.get("subtask_mode", "action")
        if mode not in ("action", "predict", "joint"):
            raise ValueError("subtask_mode must be action, predict or joint")
        obs = self.processor(raw)
        state["observation_batch"] = obs
        if mode != "action":
            if mode == "joint" and obs.state is not None:
                raise ValueError(
                    "joint mode requires state encoded in the input tokens"
                )
            device = self.model.device
            order = obs.metadata["camera_order"]
            core = self.model.core_model
            prediction = decode_subtask(
                core,
                core.paligemma_with_expert.paligemma.lm_head,
                [obs.images[k].to(device) for k in order],
                [obs.image_masks[k].to(device) for k in order],
                obs.tokens.to(device),
                obs.token_masks.to(device),
                eos_token_id=self.processor.tokenizer.eos_token_id,
                fast_skip_tokens=self.model.config.fast_skip_tokens,
            )
            subtask = self.processor.tokenizer.decode(
                prediction.token_ids, skip_special_tokens=True
            ).strip()
            if not subtask:
                raise ValueError("FineART generated an empty subtask")
            state["extras"] = {
                "subtask": subtask,
                "subtask_tokens": prediction.token_ids,
            }
            if mode == "joint":
                state["prefix_context"] = prediction.joint_prefix
            else:
                # LeRobot's two-stream recipe rewrites the prompt and adds
                # proprioception. A bidirectional prefix cannot survive that edit.
                obs.tokens, obs.token_masks = self.processor.action_tokens(
                    subtask, obs.state
                )
                del prediction
        if mode != "joint":
            state["prefix_context"] = self.model.encode_prefix(
                obs, use_cuda_graph=False
            )
        state["cache"] = {"scope": "request", "joint_prefix": mode == "joint"}
        vla_timings(batch)["prefix_ms"] = (time.perf_counter() - start) * 1000
        return batch


class FineARTVLAPipeline(Pi05Pipeline):
    pipeline_name = "FineARTVLAPipeline"
    pipeline_config_cls = FineARTVLAConfig

    def initialize_pipeline(self, server_args):
        cfg = server_args.pipeline_config
        if (
            server_args.num_gpus != 1
            or cfg.enable_segmented_actions
            or any(
                (
                    cfg.offload_prefix_language_layers,
                    cfg.offload_prefix_language_layers_after_prefix,
                    cfg.offload_prefix_image_encoder,
                    cfg.offload_prefix_token_embedding,
                )
            )
        ):
            raise ValueError(
                "FineART currently requires one resident GPU and unsegmented actions"
            )
        self.preprocessor = FineARTPreprocessor(cfg)

    def create_pipeline_stages(self, server_args):
        model = self.get_module("policy_model")
        self.add_stage(FineARTPrefixStage(model, self.preprocessor), "fineart_prefix")
        self.add_stage(VLAActionDenoisingStage(model), "fineart_denoise")
        self.add_stage(VLAActionPostprocessStage(), "fineart_postprocess")


EntryClass = FineARTVLAPipeline
