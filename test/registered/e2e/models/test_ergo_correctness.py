"""Ergo numerical correctness on tiny random checkpoints.

Compares the engine's teacher-forced logprobs (prefill and decode) against
`ergo_naive_reference`, an independent plain-PyTorch forward of the same weights.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Optional

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

import sglang as sgl
from sglang.quantize_ergo_checkpoint import quantize_checkpoint
from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.environ import envs
from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.fp8_utils import mxfp8_group_quantize
from sglang.srt.layers.quantization.mxfp4 import (
    Mxfp4Config,
    _dequant_mxfp4_to_bf16_torch,
    quantize_to_mxfp4,
)
from sglang.srt.layers.quantization.mxfp8_block_convert import (
    dequant_mxfp8_2d_to_bf16,
)
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models.ergo import ErgoMoEFeedForward
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.test import ergo_naive_reference
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b", runner_config="1-gpu-small")

_BASE_CONFIG = {
    "architectures": ["ErgoForCausalLM"],
    "model_type": "ergo",
    "torch_dtype": "bfloat16",
    "vocab_size": 1024,
    "hidden_size": 256,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 128,
    "max_position_embeddings": 512,
    "rope_theta": 1000000.0,
    "rms_norm_eps": 1e-12,
    "global_attention_every_n_layers": 2,
    # Shorter than the prompt, so local layers drop tokens.
    "local_attention_window": 16,
    "bos_token_id": 2,
    "eos_token_id": 1,
    "pad_token_id": 0,
}
_DENSE_CONFIG = {**_BASE_CONFIG, "intermediate_size": 512}
_MOE_CONFIG = {
    **_BASE_CONFIG,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "num_dense_blocks": 1,
    "first_dense_intermediate_size": 512,
    "moe_intermediate_size": 256,
    "shared_intermediate_size": 256,
    "moe_routed_scaling_factor": 2.0,
    "moe_load_balance_strategy": "deepseek",
    "moe_expert_output_rms_norm": True,
}
# DeepGEMM's quantized MoE packs four 128-wide activation scale groups per int32,
# so the expert GEMMs' input sizes are multiples of 512.
_QUANTIZED_MOE_CONFIG = {
    **_MOE_CONFIG,
    "hidden_size": 512,
    "moe_intermediate_size": 512,
}
_PROMPT_LENGTH = 48
_MAX_NEW_TOKENS = 8
# Measured 90th percentiles are 0.02 on an H100, and 0.06 (MXFP4) and 0.12
# (MXFP8) on a GB300 against a reference with the same rounded expert weights;
# the rest is the experts' FP8 activations, which the reference does not round.
# Not the max: a near-tied random router occasionally picks a different expert
# than the reference and moves a single position by about 1.
_LOGPROB_DIFF_90TH_PERCENTILE_LIMITS = {None: 0.1, "mxfp4": 0.1, "mxfp8": 0.2}


class TestErgoCorrectness(CustomTestCase):
    def test_dense(self):
        self._check_engine_matches_reference(_DENSE_CONFIG)

    def test_moe(self):
        self._check_engine_matches_reference(_MOE_CONFIG)

    def test_moe_with_expert_slabs(self):
        """Expert stacks split into `<stack>[first:end]` slabs load like whole ones."""
        self._check_engine_matches_reference(_MOE_CONFIG, expert_slab_size=3)

    @unittest.skipUnless(
        torch.cuda.get_device_capability()[0] == 10,
        "DeepGEMM's packed-FP4 GEMM exists for Blackwell only",
    )
    def test_moe_mxfp4(self):
        """Experts quantized at load match a reference whose experts went
        through the same quantization."""
        self._check_engine_matches_reference(
            _QUANTIZED_MOE_CONFIG, quantization="mxfp4"
        )

    @unittest.skipUnless(
        torch.cuda.get_device_capability()[0] == 10,
        "DeepGEMM's packed-FP4 GEMM exists for Blackwell only",
    )
    def test_moe_mxfp4_checkpoint(self):
        """A checkpoint quantized by quantize_ergo_checkpoint serves exactly
        like quantizing its source at load."""
        self._check_engine_matches_reference(
            _QUANTIZED_MOE_CONFIG,
            quantization="mxfp4",
            expert_slab_size=3,
            quantize_checkpoint_offline=True,
        )

    @unittest.skipUnless(
        torch.cuda.get_device_capability()[0] == 10,
        "NVIDIA MXFP8 MoE exists for Blackwell only",
    )
    def test_moe_mxfp8_checkpoint(self):
        self._check_engine_matches_reference(
            _QUANTIZED_MOE_CONFIG,
            quantization="mxfp8",
            expert_slab_size=3,
            quantize_checkpoint_offline=True,
        )

    def test_moe_host_backed_experts(self):
        """Expert stacks kept in page-locked host memory, which the GPU reads in
        place, give the reference's logprobs: one MoE layer's in GPU memory, the
        others' in host memory."""
        self._check_host_backed_residency(
            _MOE_CONFIG, quant_config=None, num_gpu_layers=1
        )
        with envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(1):
            self._check_engine_matches_reference(_MOE_CONFIG, expert_slab_size=3)

    @unittest.skipUnless(
        torch.cuda.get_device_capability()[0] == 10,
        "Ergo quantizes experts to MXFP8 at load for DeepGEMM on Blackwell only",
    )
    def test_moe_mxfp8_host_backed_experts(self):
        """Experts quantized to MXFP8 at load serve from host memory as from
        GPU memory."""
        for serialized in (False, True):
            self._check_host_backed_residency(
                _QUANTIZED_MOE_CONFIG,
                quant_config=Fp8Config(
                    is_checkpoint_fp8_serialized=serialized, use_mxfp8=True
                ),
                num_gpu_layers=0,
            )
        self._check_host_backed_matches_gpu("mxfp8", quantize_checkpoint_offline=False)

    @unittest.skipUnless(
        torch.cuda.get_device_capability()[0] == 10,
        "DeepGEMM's packed-FP4 GEMM exists for Blackwell only",
    )
    def test_moe_mxfp4_checkpoint_host_backed_experts(self):
        """An MXFP4 checkpoint's experts serve from host memory as from GPU
        memory."""
        self._check_host_backed_residency(
            _QUANTIZED_MOE_CONFIG,
            quant_config=Mxfp4Config(is_checkpoint_mxfp4_serialized=True),
            num_gpu_layers=0,
        )
        with self.assertRaisesRegex(ValueError, "static pre-quantized MXFP4"):
            self._check_host_backed_residency(
                _QUANTIZED_MOE_CONFIG,
                quant_config=Mxfp4Config(is_checkpoint_mxfp4_serialized=False),
                num_gpu_layers=0,
            )
        self._check_host_backed_matches_gpu("mxfp4", quantize_checkpoint_offline=True)

    def _check_host_backed_residency(
        self,
        config_dict: dict,
        *,
        quant_config,
        num_gpu_layers: int,
    ):
        config = ErgoConfig(**config_dict)
        with (
            envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(num_gpu_layers),
            get_context().override_server_args(model_path="dummy"),
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.DEEP_GEMM,
                a2a_backend=MoeA2ABackend.NONE,
            ),
            get_parallel().override(
                moe_ep_size=1,
                moe_ep_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                tp_size=1,
                tp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                enable_shared_experts_attn_tp=False,
            ),
            set_default_torch_dtype(torch.bfloat16),
            torch.device("cuda"),
        ):
            layers = torch.nn.ModuleList(
                ErgoMoEFeedForward(
                    config,
                    layer_id=layer_id,
                    quant_config=quant_config,
                    prefix=f"layers.{layer_id}.feed_forward",
                )
                for layer_id in range(config.num_dense_blocks, config.num_hidden_layers)
            )
            for layer in layers:
                for scale_name in ("w13_weight_scale_inv", "w2_weight_scale_inv"):
                    scale = getattr(layer.experts, scale_name, None)
                    if scale is not None and scale.dtype == torch.uint8:
                        scale.data.fill_(127)
            DefaultModelLoader.postprocess_weights(layers, torch.device("cuda"))
            gpu_layers = 0
            host_layers = 0
            for layer_id, layer in zip(
                range(config.num_dense_blocks, config.num_hidden_layers), layers
            ):
                expect_host = layer_id - config.num_dense_blocks >= num_gpu_layers
                if expect_host:
                    host_layers += 1
                    self.assertTrue(
                        getattr(layer.experts, "_has_host_backed_weights", False)
                    )
                    self.assertEqual(
                        set(layer.host_expert_weights), {"up_proj", "down_proj"}
                    )
                    for leaf_name, param in (
                        ("up_proj", layer.experts.w13_weight),
                        ("down_proj", layer.experts.w2_weight),
                    ):
                        host = layer.host_expert_weights[leaf_name]
                        self.assertTrue(host.is_pinned())
                        self.assertTrue(param.is_cuda)
                        self.assertEqual(param.data_ptr(), host.data_ptr())
                        self.assertEqual(param.shape, host.shape)
                        self.assertEqual(
                            param.numel() * param.element_size(),
                            host.numel() * host.element_size(),
                        )
                else:
                    gpu_layers += 1
                    self.assertEqual(layer.host_expert_weights, {})
                    self.assertFalse(
                        getattr(layer.experts, "_has_host_backed_weights", False)
                    )
            total_moe = config.num_hidden_layers - config.num_dense_blocks
            expected_gpu = min(max(num_gpu_layers, 0), total_moe)
            self.assertEqual(gpu_layers, expected_gpu)
            self.assertEqual(host_layers, total_moe - expected_gpu)
        del layers
        torch.cuda.empty_cache()

    def _check_host_backed_matches_gpu(
        self, quantization: str, quantize_checkpoint_offline: bool
    ):
        generator = torch.Generator().manual_seed(0)
        config = _QUANTIZED_MOE_CONFIG
        prompt_ids = torch.randint(
            3, config["vocab_size"], (_PROMPT_LENGTH,), generator=generator
        ).tolist()
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            checkpoint_dir = Path(checkpoint_dir)
            (checkpoint_dir / "config.json").write_text(json.dumps(config))
            save_file(
                _split_expert_stacks(_random_weights(config, generator), 3),
                str(checkpoint_dir / "model.safetensors"),
            )
            engine_quantization = quantization
            if quantize_checkpoint_offline:
                quantized_dir = checkpoint_dir / quantization
                quantize_checkpoint(
                    checkpoint_dir, quantized_dir, quantization=quantization
                )
                checkpoint_dir, engine_quantization = quantized_dir, None
            # Every MoE layer in GPU memory, set explicitly: an ambient value must
            # not turn the baseline into host-backed, and None cannot be used
            # because the engine's processes would read the string "None".
            with envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(
                config["num_hidden_layers"]
            ):
                gpu_logprobs, gpu_token_ids = _engine_logprobs(
                    checkpoint_dir, prompt_ids, engine_quantization
                )
            with envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(0):
                host_logprobs, host_token_ids = _engine_logprobs(
                    checkpoint_dir, prompt_ids, engine_quantization
                )
        self.assertEqual(gpu_token_ids, host_token_ids)
        # The engine does not score the first prompt token.
        diff = (torch.tensor(gpu_logprobs[1:]) - torch.tensor(host_logprobs[1:])).abs()
        self.assertLess(diff.max().item(), 1e-3)

    def _check_engine_matches_reference(
        self,
        config: dict,
        quantization: Optional[str] = None,
        expert_slab_size: Optional[int] = None,
        quantize_checkpoint_offline: bool = False,
    ):
        generator = torch.Generator().manual_seed(0)
        prompt_ids = torch.randint(
            3, config["vocab_size"], (_PROMPT_LENGTH,), generator=generator
        ).tolist()
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            checkpoint_dir = Path(checkpoint_dir)
            (checkpoint_dir / "config.json").write_text(json.dumps(config))
            weights = _random_weights(config, generator)
            save_file(
                _split_expert_stacks(weights, expert_slab_size),
                str(checkpoint_dir / "model.safetensors"),
            )
            engine_logprobs, token_ids = _engine_logprobs(
                checkpoint_dir, prompt_ids, quantization
            )
            if quantize_checkpoint_offline:
                quantized_dir = checkpoint_dir / quantization
                quantize_checkpoint(
                    checkpoint_dir, quantized_dir, quantization=quantization
                )
                # config.json declares the quantization; no flag is needed.
                quantized_logprobs, quantized_token_ids = _engine_logprobs(
                    quantized_dir, prompt_ids, quantization=None
                )
                self.assertEqual(quantized_token_ids, token_ids)
                self.assertEqual(quantized_logprobs, engine_logprobs)
            reference_config = ergo_naive_reference.NaiveErgoConfig(config)
            reference_state = {name: weight.cuda() for name, weight in weights.items()}
        if quantization is not None:
            _round_trip_experts(reference_state, quantization)
        logits = ergo_naive_reference.naive_forward_logits(
            reference_config, reference_state, token_ids
        )
        next_token_ids = torch.tensor(token_ids[1:], device=logits.device)
        reference_logprobs = (
            F.log_softmax(logits[:-1], dim=-1)
            .gather(-1, next_token_ids[:, None])
            .squeeze(-1)
        )
        # The engine does not score the first prompt token.
        diff = (torch.tensor(engine_logprobs[1:]) - reference_logprobs[1:].cpu()).abs()
        self.assertLess(
            torch.quantile(diff, 0.9).item(),
            _LOGPROB_DIFF_90TH_PERCENTILE_LIMITS[quantization],
        )


def _split_expert_stacks(weights: dict, slab_size: Optional[int]) -> dict:
    if slab_size is None:
        return weights
    split = {}
    for name, weight in weights.items():
        if not name.endswith((".up_proj", ".down_proj")):
            split[name] = weight
            continue
        for first in range(0, weight.shape[0], slab_size):
            end = min(first + slab_size, weight.shape[0])
            split[f"{name}[{first}:{end}]"] = weight[first:end].contiguous()
    return split


def _round_trip_experts(state: dict, quantization: str) -> None:
    for name, weight in state.items():
        if name.endswith((".up_proj", ".down_proj")):
            # MX blocks run along an expert matrix's input dimension, which
            # the checkpoint's [num_experts, in, out] layout holds second.
            experts = weight.transpose(1, 2).contiguous()
            if quantization == "mxfp4":
                dequantized = _dequant_mxfp4_to_bf16_torch(*quantize_to_mxfp4(experts))
            else:
                rows = experts.view(-1, experts.shape[-1])
                dequantized = dequant_mxfp8_2d_to_bf16(
                    *mxfp8_group_quantize(rows)
                ).view_as(experts)
            state[name] = dequantized.transpose(1, 2).contiguous()


def _engine_logprobs(
    checkpoint_dir: Path, prompt_ids: list[int], quantization: Optional[str]
) -> tuple[list[float], list[int]]:
    """Logprobs of tokens 1.. of the prompt plus a greedy continuation, and
    that whole token sequence."""
    engine = sgl.Engine(
        model_path=str(checkpoint_dir),
        skip_tokenizer_init=True,
        enable_fp32_lm_head=True,
        random_seed=0,
        quantization=quantization,
    )
    try:
        output = engine.generate(
            input_ids=[prompt_ids],
            sampling_params={
                "temperature": 0,
                "max_new_tokens": _MAX_NEW_TOKENS,
                "ignore_eos": True,
            },
            return_logprob=True,
            logprob_start_len=1,
        )[0]
    finally:
        engine.shutdown()
    prompt_logprobs = output["meta_info"]["input_token_logprobs"]
    new_logprobs = output["meta_info"]["output_token_logprobs"]
    logprobs = [logprob for logprob, _, _ in prompt_logprobs + new_logprobs]
    token_ids = prompt_ids + [token_id for _, token_id, _ in new_logprobs]
    return logprobs, token_ids


def _random_weights(config: dict, generator: torch.Generator) -> dict:
    hidden = config["hidden_size"]
    head_dim = config["head_dim"]
    num_heads = config["num_attention_heads"]
    qkv_rows = (num_heads + 2 * config["num_key_value_heads"]) * head_dim

    def matrix(*shape: int) -> torch.Tensor:
        values = torch.randn(shape, generator=generator) / shape[-1] ** 0.5
        return values.to(torch.bfloat16)

    def scale(*shape: int) -> torch.Tensor:
        return 1.0 + 0.2 * torch.randn(shape, generator=generator)

    def residual_scale() -> torch.Tensor:
        return torch.randn(hidden, generator=generator)

    weights = {
        # The embedding is fp32 in checkpoints; these values do not fit bf16.
        "tok_embeddings.weight": torch.randn(
            config["vocab_size"], hidden, generator=generator
        )
        / hidden**0.5,
        "output.weight": matrix(config["vocab_size"], hidden),
        "norm.weight": scale(hidden),
    }
    for layer_id in range(config["num_hidden_layers"]):
        layer = f"layers.{layer_id}."
        weights[layer + "attention_norm.weight"] = scale(hidden)
        weights[layer + "attention.wqkv.weight"] = matrix(qkv_rows, hidden)
        weights[layer + "attention.q_norm.weight"] = scale(head_dim)
        weights[layer + "attention.k_norm.weight"] = scale(head_dim)
        weights[layer + "attention.wo.weight"] = matrix(hidden, num_heads * head_dim)
        weights[layer + "post_attention_norm.weight"] = scale(hidden)
        weights[layer + "post_attention_residual.scale"] = residual_scale()
        weights[layer + "ffn_norm.weight"] = scale(hidden)
        weights[layer + "post_ffn_norm.weight"] = scale(hidden)
        weights[layer + "post_ffn_residual.scale"] = residual_scale()
        feed_forward = layer + "feed_forward."
        if "num_experts" not in config:
            intermediate = config["intermediate_size"]
            weights[feed_forward + "up_gate.weight"] = matrix(2 * intermediate, hidden)
            weights[feed_forward + "down.weight"] = matrix(hidden, intermediate)
        elif layer_id < config["num_dense_blocks"]:
            intermediate = config["first_dense_intermediate_size"]
            weights[feed_forward + "up.weight"] = matrix(intermediate, hidden)
            weights[feed_forward + "down.weight"] = matrix(hidden, intermediate)
        else:
            num_experts = config["num_experts"]
            intermediate = config["moe_intermediate_size"]
            shared = config["shared_intermediate_size"]
            # Checkpoint MoE matrices are [in, out]; experts are stacked in front.
            up_proj = matrix(num_experts, intermediate, hidden).transpose(1, 2)
            down_proj = matrix(num_experts, hidden, intermediate).transpose(1, 2)
            weights[feed_forward + "gate_kernel"] = matrix(hidden, num_experts).float()
            weights[feed_forward + "router_bias"] = 0.1 * torch.randn(
                num_experts, generator=generator
            )
            weights[feed_forward + "up_proj"] = up_proj
            weights[feed_forward + "down_proj"] = down_proj
            weights[feed_forward + "expert_output_norm.scale"] = scale(
                num_experts, hidden
            )
            weights[feed_forward + "shared_up_proj"] = matrix(shared, hidden).t()
            weights[feed_forward + "shared_down_proj"] = matrix(hidden, shared).t()
            weights[feed_forward + "shared_expert_output_norm.scale"] = scale(hidden)
    return {name: weight.contiguous() for name, weight in weights.items()}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
