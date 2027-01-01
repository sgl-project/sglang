"""Regression test: Triton sliding-window decode must attend the same window as prefill.

Before the fix, the Triton backend kept min(seq_len, sliding_window_size) keys in decode, where
sliding_window_size is the model's HF window minus one and seq_len already counts the query, so
decode attended one key fewer than prefill and than the FlashInfer backend. A tiny random-weight
Gemma3 text model with a short window (16) makes that one-key difference large: before the fix the
mean |logprob| gap between the Triton and FlashInfer backends is ~0.05, after it ~0.003.

  python3 -m pytest test/registered/attention/test_triton_swa_decode_window.py -q   (needs a CUDA GPU)
"""

import gc
import tempfile
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

# Tiny random-weight model, two short engine runs (Triton, FlashInfer).
register_cuda_ci(est_time=80, stage="base-b", runner_config="1-gpu-small")


def _tiny_swa_model(path: str, window: int = 16) -> None:
    from transformers import AutoTokenizer, Gemma3ForCausalLM, Gemma3TextConfig

    cfg = Gemma3TextConfig(
        vocab_size=262144,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        sliding_window=window,
        max_position_embeddings=2048,
        layer_types=["sliding_attention"] * 4,
    )
    torch.manual_seed(0)
    model = Gemma3ForCausalLM(cfg)
    with torch.no_grad():  # sharpen attention so a missing key changes the output
        for name, p in model.named_parameters():
            if name.endswith(("q_proj.weight", "k_proj.weight")):
                p.mul_(4.0)
    model.save_pretrained(path)
    AutoTokenizer.from_pretrained("unsloth/gemma-3-1b-it").save_pretrained(path)


def _generate(path: str, backend: str, prompts, gen_len: int):
    import sglang as sgl

    llm = sgl.Engine(
        model_path=path,
        attention_backend=backend,
        dtype="bfloat16",
        mem_fraction_static=0.4,
        log_level="error",
    )
    try:
        outs = llm.generate(
            input_ids=prompts,
            return_logprob=True,
            sampling_params={
                "temperature": 0.0,
                "max_new_tokens": gen_len,
                "ignore_eos": True,
            },
        )
    finally:
        llm.shutdown()
        gc.collect()
        torch.cuda.empty_cache()
    return [
        [(float(t[0]), int(t[1])) for t in o["meta_info"]["output_token_logprobs"]]
        for o in outs
    ]


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
class TestTritonSlidingWindowDecode(CustomTestCase):
    def test_decode_window_matches_flashinfer(self):
        window, prompt_len, gen_len = 16, 32, 48
        g = torch.Generator().manual_seed(0)
        prompts = [
            torch.randint(1000, 200000, (prompt_len,), generator=g).tolist()
            for _ in range(4)
        ]
        with tempfile.TemporaryDirectory() as path:
            _tiny_swa_model(path, window)
            triton = _generate(path, "triton", prompts, gen_len)
            flashinfer = _generate(path, "flashinfer", prompts, gen_len)
        # Compare logprobs of each backend's own greedy tokens until their outputs diverge.
        gaps = []
        for a, b in zip(triton, flashinfer):
            for (la, ta), (lb, tb) in zip(a, b):
                if ta != tb:
                    break
                gaps.append(abs(la - lb))
        self.assertGreater(len(gaps), 8, "backends diverged almost immediately")
        mean_gap = sum(gaps) / len(gaps)
        self.assertLess(
            mean_gap,
            0.015,
            f"Triton vs FlashInfer mean |dlogprob| {mean_gap:.4f}: "
            "sliding-window decode windows differ",
        )


if __name__ == "__main__":
    unittest.main()
