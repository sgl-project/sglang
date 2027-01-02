# SPDX-License-Identifier: Apache-2.0
"""The weight layout of MiniCPM5 loads what ``load_weights`` does, and refuses experts that
FusedMoE would store wrong."""

import copy
import re
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from transformers import PretrainedConfig

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE  # noqa: E402
from sglang.srt.layers.moe.utils import MoeRunnerBackend  # noqa: E402
from sglang.srt.layers.quantization.unquant import (  # noqa: E402
    UnquantizedFusedMoEMethod,
)
from sglang.srt.model_loader.weight_layout import Experts, experts  # noqa: E402
from sglang.srt.models.minicpm5 import MiniCPM5ForCausalLM  # noqa: E402
from sglang.srt.runtime_context import get_flags  # noqa: E402
from sglang.test.weight_layout_utils import (  # noqa: E402
    WeightLayoutTestCase,
    one_rank,
    random_checkpoint,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

CONFIG = dict(
    architectures=["MiniCPM5ForCausalLM"],
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=1,
    vocab_size=64,
    head_dim=16,
    max_position_embeddings=128,
    n_routed_experts=2,
    n_shared_experts=1,
    first_k_dense_replace=1,
    rope_theta=10000.0,
    rope_scaling=None,
    use_gated_attention=True,
    attention_bias=True,
    rms_norm_eps=1e-6,
    tie_word_embeddings=False,
    hidden_act="silu",
    num_experts_per_tok=1,
    routed_scaling_factor=1.0,
    moe_intermediate_size=32,
    norm_topk_prob=True,
    n_group=1,
    topk_group=1,
)


def _mlp(size):
    return {
        "gate_proj.weight": (size, 32),
        "up_proj.weight": (size, 32),
        "down_proj.weight": (32, size),
    }


# Q has its gate in the same tensor. Layer 0 is dense.
COMMON = {
    "model.embed_tokens.weight": (64, 32),
    "model.layers.{0-1}.input_layernorm.weight": (32,),
    "model.layers.{0-1}.post_attention_layernorm.weight": (32,),
    "model.layers.{0-1}.self_attn.q_proj": {"weight": (64, 32), "bias": (64,)},
    "model.layers.{0-1}.self_attn.k_proj": {"weight": (16, 32), "bias": (16,)},
    "model.layers.{0-1}.self_attn.v_proj": {"weight": (16, 32), "bias": (16,)},
    "model.layers.{0-1}.self_attn.o_proj.weight": (32, 32),
    "model.layers.{0-1}.self_attn.rotary_emb.inv_freq": (8,),
    "model.layers.0.mlp": _mlp(64),
    "model.norm.weight": (32,),
    "lm_head.weight": (64, 32),
}
MOE = {
    "model.layers.1.mlp.gate.weight": (2, 32),
    "model.layers.1.mlp.gate.e_score_correction_bias": (2,),
    "model.layers.1.mlp.experts.{0-1}": _mlp(32),
    "model.layers.1.mlp.shared_experts": _mlp(32),
}


def _model_config(path, experts=2):
    return SimpleNamespace(
        model_path=path,
        revision=None,
        quantization=None,
        dtype=torch.float32,
        hf_config=PretrainedConfig(**{**CONFIG, "n_routed_experts": experts}),
    )


# The W4AFP8 export: FP8 linear layers with a scale for each block of 128, and INT4
# experts with a scale for each group of 128 and one input scale for each projection.
W4AFP8_CONFIG = {
    **CONFIG,
    "hidden_size": 128,
    "intermediate_size": 256,
    "moe_intermediate_size": 128,
    "head_dim": 64,
    "num_key_value_heads": 2,
    "quantization_config": {"quant_method": "w4afp8"},
}


def _fp8(rows, columns, bias=False):
    tensors = {
        "weight": ((rows, columns), torch.float8_e4m3fn),
        "weight_scale_inv": (rows // 128, columns // 128),
    }
    return {**tensors, "bias": (rows,)} if bias else tensors


def _int4(rows, columns):
    return {
        "weight": ((rows, columns // 2), torch.int8),
        "weight_scale_inv": (rows, columns // 128),
        "input_scale": ((1,), torch.bfloat16),
    }


def _fp8_mlp(size):
    return {
        "gate_proj": _fp8(size, 128),
        "up_proj": _fp8(size, 128),
        "down_proj": _fp8(128, size),
    }


W4AFP8 = {
    "model.embed_tokens.weight": (64, 128),
    "model.layers.{0-1}.input_layernorm.weight": (128,),
    "model.layers.{0-1}.post_attention_layernorm.weight": (128,),
    "model.layers.{0-1}.self_attn.q_proj": _fp8(256, 128, bias=True),
    "model.layers.{0-1}.self_attn.k_proj": _fp8(128, 128, bias=True),
    "model.layers.{0-1}.self_attn.v_proj": _fp8(128, 128, bias=True),
    "model.layers.{0-1}.self_attn.o_proj": _fp8(128, 128),
    "model.layers.{0-1}.self_attn.rotary_emb.inv_freq": (32,),
    "model.layers.0.mlp": _fp8_mlp(256),
    "model.norm.weight": (128,),
    "lm_head.weight": (64, 128),
    "model.layers.1.mlp.gate.weight": (2, 128),
    "model.layers.1.mlp.gate.e_score_correction_bias": (2,),
    "model.layers.1.mlp.experts.{0-1}": {
        "gate_proj": _int4(128, 128),
        "up_proj": _int4(128, 128),
        "down_proj": _int4(128, 128),
    },
    "model.layers.1.mlp.shared_experts": _fp8_mlp(128),
}


class TestMiniCPM5WeightLoading(WeightLayoutTestCase):
    def test_same_weights(self):
        dense = {"model.layers.1.mlp": _mlp(64)}
        for num_experts, layer, rank in (
            (2, MOE, {}),
            (2, MOE, dict(fused_shared=True)),
            (None, dense, {}),
        ):
            with (
                self.subTest(experts=num_experts, **rank),
                tempfile.TemporaryDirectory() as path,
                one_rank(**rank),
            ):
                checkpoint = random_checkpoint({**COMMON, **layer}, torch.float32)
                self.assert_same_weights(
                    MiniCPM5ForCausalLM, _model_config(path, num_experts), checkpoint
                )

    def test_a_rank_reads_only_the_files_of_its_own_experts(self):
        weights = random_checkpoint({**COMMON, **MOE}, torch.float32)
        files = {"expert_0": {}, "expert_1": {}, "rest": {}}
        for name, tensor in weights.items():
            expert = name.partition(".experts.")[2][:1]
            files[f"expert_{expert}" if expert else "rest"][name] = tensor
        with (
            tempfile.TemporaryDirectory() as path,
            one_rank(rank=1, size=2, ep_size=2),
        ):
            for name, tensors in files.items():
                save_file(tensors, Path(path) / f"{name}.safetensors")
            _, read = self.assert_same_weights(MiniCPM5ForCausalLM, _model_config(path))
        self.assertEqual(read, {"expert_1.safetensors", "rest.safetensors"})

    def test_w4afp8(self):
        config = SimpleNamespace(
            revision=None,
            quantization="w4afp8",
            dtype=torch.bfloat16,
            is_draft_model=False,
            hf_config=PretrainedConfig(**W4AFP8_CONFIG),
        )
        checkpoint = random_checkpoint(W4AFP8, torch.float32)
        gate, up = (
            f"model.layers.1.mlp.experts.0.{name}.input_scale"
            for name in ("gate_proj", "up_proj")
        )
        # FusedMoE keeps one input scale for the two, and refuses two that differ.
        for expert in (0, 1):
            checkpoint[up.replace(".0.", f".{expert}.")] = checkpoint[
                gate.replace(".0.", f".{expert}.")
            ].clone()
        with tempfile.TemporaryDirectory() as path, one_rank():
            config.model_path = path
            self.assert_same_weights(MiniCPM5ForCausalLM, config, checkpoint)
            # FusedMoE would repeat the first of these, and fill the second with zeros.
            for edit, reason in (
                (lambda t: t.repeat(1, 2), "2 along the hidden size, not 1"),
                (lambda t: t[:64], "64 along the intermediate size, not 128"),
            ):
                changed = {
                    name: edit(tensor).contiguous()
                    if re.search(r"experts\.\d+\.gate_proj\.weight_scale", name)
                    else tensor
                    for name, tensor in checkpoint.items()
                }
                with self.subTest(reason):
                    self.assert_refused(MiniCPM5ForCausalLM, config, changed, reason)

        # The two writes of an expert wait for each other, so if they ran side by side,
        # both would find the 1 and pass.
        checkpoint[up] = checkpoint[gate] + 1
        together = [threading.Barrier(2) for _ in range(2)]
        write = FusedMoE._load_single_value

        def write_together(moe, *, param, expert_id, **value):
            if param is moe.w13_input_scale:
                try:
                    together[expert_id].wait(timeout=0.3)
                except threading.BrokenBarrierError:
                    together[expert_id].reset()
            write(moe, param=param, expert_id=expert_id, **value)

        with (
            tempfile.TemporaryDirectory() as path,
            one_rank(),
            patch.object(FusedMoE, "_load_single_value", write_together),
            self.assertRaisesRegex(ValueError, "input_scales of w1 and w3"),
        ):
            config.model_path = path
            self._load(MiniCPM5ForCausalLM, config, checkpoint, layout=True)

    def test_a_runner_that_rounds_the_buffers_up(self):
        """Its buffers have 128 channels where the model has 16. The rest stay zero, so the
        check has to tell them from channels that the checkpoint should have."""
        weights = random_checkpoint({**COMMON, **MOE}, torch.float32)
        short = {
            name: tensor[2:].clone() if ".gate_proj." in name else tensor
            for name, tensor in weights.items()
        }
        with (
            tempfile.TemporaryDirectory() as path,
            one_rank(rank=1, size=2),
            get_flags().moe.override(runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM),
            # It packs loaded weights with kernels that a CPU does not have.
            patch.object(UnquantizedFusedMoEMethod, "process_weights_after_loading"),
        ):
            config = _model_config(path)
            self.assert_same_weights(MiniCPM5ForCausalLM, config, weights)
            reason = r"w13_weight\[0\].w1: .* 30 along the intermediate size, not 32"
            self.assert_refused(MiniCPM5ForCausalLM, config, short, reason)

    def test_refuses_what_the_expert_loader_would_hide(self):
        """FusedMoE reports none of these, and leaves zeros, copies or old memory behind."""
        layout = MiniCPM5ForCausalLM.weight_layout
        without_w3 = copy.deepcopy(layout)
        without_w3.weights["model.layers.{layer}.mlp.experts"] = Experts(
            "model.layers.{layer}.mlp.experts.{expert}", w1="gate_proj", w2="down_proj"
        )
        weights = random_checkpoint({**COMMON, **MOE}, torch.float32)
        gates, ups = (
            [f"model.layers.1.mlp.experts.{i}.{name}.weight" for i in range(2)]
            for name in ("gate_proj", "up_proj")
        )
        for used, names, edit, reason in (
            (
                layout,
                gates[1:],
                lambda t: t[2:],
                "is not .*, as in the experts before it",
            ),
            # The experts agree with each other, so only the build can tell.
            (layout, gates, lambda t: t[2:], "30 along the intermediate size, not 32"),
            (layout, gates, lambda t: t[:, :1], "1 along the hidden size, not 32"),
            (layout, gates, lambda t: t[0], "not a matrix"),
            # The checkpoint lacks the same tensors, so no name is missing or left over.
            (without_w3, ups, None, "the entry names no w3"),
        ):
            checkpoint = dict(weights)
            for name in names:
                tensor = checkpoint.pop(name)
                if edit is not None:
                    checkpoint[name] = edit(tensor).contiguous()
            with (
                self.subTest(reason),
                tempfile.TemporaryDirectory() as path,
                one_rank(rank=1, size=2),
                patch.object(MiniCPM5ForCausalLM, "weight_layout", used),
            ):
                self.assert_refused(
                    MiniCPM5ForCausalLM, _model_config(path), checkpoint, reason
                )
        # A slot that no expert goes to, as a build with more slots would have. And a paged
        # expert without a slot, which looks like one of another rank.
        paged = SimpleNamespace(moe=SimpleNamespace(enable_paged_experts=True))
        fewer = {k: v for k, v in weights.items() if ".experts.1." not in k}
        for name, value, checkpoint, reason in (
            ("_num_routed_experts", 1, fewer, "1 slots get no w1"),
            ("get_exec", paged, weights, "paged experts are not supported"),
        ):
            with (
                self.subTest(reason),
                tempfile.TemporaryDirectory() as path,
                one_rank(),
                patch.object(experts, name, return_value=value),
            ):
                self.assert_refused(
                    MiniCPM5ForCausalLM, _model_config(path), checkpoint, reason
                )


if __name__ == "__main__":
    unittest.main()
