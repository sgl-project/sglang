"""Run on one A2/A3 NPU. A local BF16 Qwen3-MoE checkpoint can replace the fixture."""

import json
import os
import tempfile
import unittest
from pathlib import Path

import requests
import torch
from safetensors.torch import save_file
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=360, suite="full-test-1-npu-a3", nightly=True)


def tiny_checkpoint(path):
    """Use checkpoint-side per-expert names, exercising the actual production loader."""
    h, inner, experts, layers, vocab = 512, 256, 8, 3, 256
    cfg = dict(
        architectures=["Qwen3MoeForCausalLM"],
        model_type="qwen3_moe",
        hidden_size=h,
        head_dim=128,
        intermediate_size=1024,
        moe_intermediate_size=inner,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=experts,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        hidden_act="silu",
        torch_dtype="bfloat16",
        rms_norm_eps=1e-6,
        vocab_size=vocab,
        max_position_embeddings=512,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=2,
        rope_theta=1000000,
    )
    (path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    generator = torch.Generator().manual_seed(1427)

    def matrix(*shape):
        return (torch.randn(shape, generator=generator) * 0.02).bfloat16()

    tensors = {
        "model.embed_tokens.weight": matrix(vocab, h),
        "model.norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "lm_head.weight": matrix(vocab, h),
    }
    for index in range(layers):
        prefix = f"model.layers.{index}."
        for n in ("input_layernorm", "post_attention_layernorm"):
            tensors[prefix + n + ".weight"] = torch.ones(h, dtype=torch.bfloat16)
        for n, width in (("q", h), ("k", 256), ("v", 256), ("o", h)):
            tensors[prefix + f"self_attn.{n}_proj.weight"] = matrix(width, h)
        for n in ("q_norm", "k_norm"):
            tensors[prefix + f"self_attn.{n}.weight"] = torch.ones(
                128, dtype=torch.bfloat16
            )
        tensors[prefix + "mlp.gate.weight"] = matrix(experts, h)
        for expert in range(experts):
            for proj, shape in (
                ("gate", (inner, h)),
                ("up", (inner, h)),
                ("down", (h, inner)),
            ):
                tensors[prefix + f"mlp.experts.{expert}.{proj}_proj.weight"] = matrix(
                    *shape
                )
    save_file(tensors, str(path / "model.safetensors"), metadata={"format": "pt"})


def serve(model, slots, predict):
    from sglang.test.test_utils import (
        DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        DEFAULT_URL_FOR_TEST,
        popen_launch_server,
        terminate_and_kill_process_tree,
    )

    url = DEFAULT_URL_FOR_TEST
    args = [
        "--device",
        "npu",
        "--enable-paged-experts",
        "--paged-experts-num-resident",
        str(slots),
        "--cuda-graph-backend-decode",
        "disabled",
        "--cuda-graph-backend-prefill",
        "disabled",
        "--disable-shared-experts-fusion",
        "--disable-radix-cache",
        "--skip-tokenizer-init",
        "--skip-server-warmup",
        "--max-total-tokens",
        "512",
        "--context-length",
        "256",
        "--load-format",
        "safetensors",
        "--dtype",
        "bfloat16",
    ]
    proc = popen_launch_server(
        model,
        url,
        timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        device="npu",
        other_args=args,
        env={"SGLANG_NPU_PAGED_EXPERTS_PREFETCH": str(int(predict))},
    )
    try:
        outputs = []
        for ids in ([1, 42, 11, 7], [[1, 3, 22], [1, 22, 41, 19]]):
            response = requests.post(
                url + "/generate",
                json={
                    "input_ids": ids,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 32,
                        "ignore_eos": True,
                    },
                },
                timeout=900,
            )
            response.raise_for_status()
            data = response.json()
            outputs.extend(
                r["output_ids"] for r in (data if isinstance(data, list) else [data])
            )
        response = requests.get(url + "/server_info", timeout=60)
        response.raise_for_status()
        return outputs, response.json()["internal_states"][0]["paged_experts"]
    finally:
        terminate_and_kill_process_tree(proc)


class TestAscendPagedMoE(CustomTestCase):
    def test_grouped_compute_matches_dense_experts(self):
        import torch_npu  # noqa: F401
        from sgl_kernel_npu.operators import activation
        from sglang.srt.hardware_backend.npu.moe.paged_method import AscendPagedMethod

        generator = torch.Generator().manual_seed(1427)

        def weights(*shape):
            return (torch.randn(shape, generator=generator) * 0.03).bfloat16()

        x = weights(4, 512)
        gate_up = weights(4, 512, 512)
        down = weights(4, 512, 256)
        # Slot 1 is empty; the fourth physical page is the reserved staging slot.
        groups = torch.tensor([1, 0, 3], dtype=torch.int64, device="npu")
        method = AscendPagedMethod(None, 3)
        method.slots = 3
        expanded = method._gmm(x.npu(), gate_up.npu(), groups)
        result = method._gmm(activation.swiglu(expanded), down.npu(), groups)
        expected = []
        for row, expert in zip(x, [0, 2, 2, 2]):
            gate, up = (
                (gate_up[expert].float() @ row.float()).bfloat16().float().chunk(2)
            )
            act = (torch.nn.functional.silu(gate) * up).bfloat16().float()
            expected.append(down[expert].float() @ act)
        torch.testing.assert_close(
            result.cpu().float(), torch.stack(expected), rtol=0.02, atol=0.002
        )

    def test_prediction_is_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = os.getenv("PAGED_MOE_MODEL")
            slots = int(os.getenv("PAGED_MOE_SLOTS", "32" if model else "3"))
            if model is None:
                tiny_checkpoint(Path(tmp))
                model = tmp
            baseline, demand = serve(model, slots, False)
            output, predicted = serve(model, slots, True)
        self.assertEqual([len(ids) for ids in baseline], [32, 32, 32])
        self.assertEqual(output, baseline)
        self.assertEqual(demand["prefetches"], 0)
        self.assertGreater(demand["h2d_bytes"], 0)
        self.assertGreater(predicted["prefetches"], 0)
        self.assertEqual(demand["expert_hbm_bytes"], predicted["expert_hbm_bytes"])
        for m in (demand, predicted):
            self.assertEqual(
                m["prefetches"], m["useful_prefetches"] + m["useless_prefetches"]
            )
            self.assertLessEqual(m["demand_hits"], m["demand_pages"])
        print(json.dumps({"on_demand": demand, "predict": predicted}, indent=2))


if __name__ == "__main__":
    unittest.main()
