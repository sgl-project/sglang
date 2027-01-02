"""
Usage:
python3 -m unittest test_lora.TestCPULoRA
"""

import json
import os
import tempfile
import unittest

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, DeepseekV3Config, Qwen3Config

import sglang as sgl
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=90, suite="extra-test-cpu-intel")

COMMON = dict(
    vocab_size=1024,
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=2,
    num_attention_heads=4,
    max_position_embeddings=2048,
    tie_word_embeddings=False,
    bos_token_id=1,
    eos_token_id=2,
    initializer_range=0.1,
)


def save_adapter(model, targets, rank, seed, path):
    """Save a random adapter for `model` and return its weight deltas."""
    generator = torch.Generator().manual_seed(seed)
    tensors, deltas = {}, {}
    for name, module in model.named_modules():
        if name.split(".")[-1] not in targets:
            continue
        rows, cols = module.weight.shape
        a = torch.randn(rank, cols, generator=generator) * module.weight.std()
        b = torch.randn(rows, rank, generator=generator) * 0.1
        tensors[f"base_model.model.{name}.lora_A.weight"] = a
        tensors[f"base_model.model.{name}.lora_B.weight"] = b
        deltas[name] = 2 * b @ a
    os.makedirs(path)
    save_file(tensors, os.path.join(path, "adapter_model.safetensors"))
    with open(os.path.join(path, "adapter_config.json"), "w") as f:
        json.dump(
            dict(peft_type="LORA", r=rank, lora_alpha=2 * rank, target_modules=targets),
            f,
        )
    return deltas


class TestCPULoRA(CustomTestCase):
    """Adapters served by the engine against the same adapters merged into the
    float32 weights, with two adapters of different rank and the base model in
    one batch."""

    def _check(self, config, targets):
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32).eval()
        base = {n: p.detach().clone() for n, p in model.named_parameters()}
        generator = torch.Generator().manual_seed(1)
        prompts = [
            torch.randint(3, 1000, (n,), generator=generator).tolist()
            for n in (5, 40, 200, 17)
        ]
        names = ["a", None, "b", "a"]
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "model")
            model.to(torch.bfloat16).save_pretrained(path)
            model.float()
            deltas = {None: {}}
            for name, rank in (("a", 8), ("b", 4)):
                deltas[name] = save_adapter(
                    model, targets, rank, rank, os.path.join(root, name)
                )
            engine = sgl.Engine(
                model_path=path,
                device="cpu",
                skip_tokenizer_init=True,
                mem_fraction_static=0.3,
                max_total_tokens=2048,
                lora_paths=[f"{n}={os.path.join(root, n)}" for n in ("a", "b")],
                log_level="error",
            )
            try:
                # The first call computes logits for the last prompt token only,
                # the second one for the whole prompt.
                calls = [
                    engine.generate(
                        input_ids=prompts,
                        sampling_params=dict(
                            max_new_tokens=4, temperature=0, ignore_eos=True
                        ),
                        lora_path=names,
                        return_logprob=True,
                        logprob_start_len=start,
                    )
                    for start in (-1, 0)
                ]
            finally:
                engine.shutdown()

        for name, prompt, *outputs in zip(names, prompts, *calls):
            with torch.no_grad():
                for n, p in model.named_parameters():
                    p.copy_(base[n].bfloat16() + deltas[name].get(n[:-7], 0))
            for output in outputs:
                ids = torch.tensor([prompt + output["output_ids"]])
                with torch.no_grad():
                    logits = model(ids, use_cache=False).logits[0, :-1]
                expected = logits.log_softmax(-1).gather(1, ids[0, 1:, None])[:, 0]
                info = output["meta_info"]
                # The prompt runs in prefill and the output in decode.
                for tokens, reference in (
                    (info["input_token_logprobs"][1:], expected[: len(prompt) - 1]),
                    (info["output_token_logprobs"], expected[len(prompt) - 1 :]),
                ):
                    if not tokens:
                        continue
                    actual = torch.tensor([t[0] for t in tokens])
                    error = (actual - reference).abs().mean().item()
                    self.assertLess(error, 0.2, f"adapter {name}")

    def test_dense(self):
        config = Qwen3Config(**COMMON, num_key_value_heads=2, head_dim=64)
        attention = ["q_proj", "k_proj", "v_proj", "o_proj"]
        self._check(
            config, attention + ["gate_proj", "up_proj", "down_proj", "lm_head"]
        )

    def test_mla(self):
        config = DeepseekV3Config(
            **COMMON,
            num_key_value_heads=4,
            first_k_dense_replace=2,
            moe_layer_freq=1,
            q_lora_rank=64,
            kv_lora_rank=64,
            qk_nope_head_dim=32,
            qk_rope_head_dim=32,
            v_head_dim=64,
            rope_parameters=dict(
                rope_type="yarn",
                rope_theta=10000.0,
                factor=4.0,
                original_max_position_embeddings=512,
                mscale=1.0,
                mscale_all_dim=1.0,
            ),
        )
        self._check(config, ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj"])


if __name__ == "__main__":
    unittest.main()
