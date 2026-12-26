"""Weight-free NemotronH Mamba2 regression on Ascend NPU.

Covers AscendMamba2AttnBackend dispatch, native causal_conv1d layout, Triton SSD
chunk-scan/selective-state-update, true eager vs decode NPU graph output parity
on identical deterministic weights, and SSM/conv + paged KV coordination across
chunked prefill and radix prefix hits.
"""

import math

import pytest
import torch
from safetensors.torch import save_file

import sglang
from sglang.srt.configs.nemotron_h import NemotronHConfig
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=300, suite="full-test-1-npu-a3", nightly=True)


def _mini_nemotron_h_config():
    return NemotronHConfig(
        architectures=["NemotronHForCausalLM"],
        layers_block_type=["mamba", "mlp", "attention", "mlp", "mamba", "mlp"],
        vocab_size=1024,
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        mamba_num_heads=8,
        mamba_n_groups=1,
        n_groups=1,
        mamba_head_dim=64,
        ssm_state_size=128,
        conv_kernel=4,
        chunk_size=128,
    )


def _build_deterministic_mini_checkpoint(model_dir):
    """Save a small deterministic BF16 NemotronH checkpoint so eager and graph runs share exact weights."""
    config = _mini_nemotron_h_config()
    config.save_pretrained(model_dir)
    gen = torch.Generator().manual_seed(419)

    def randn(*shape, scale=0.02, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=gen) * scale).to(dtype)

    h = config.hidden_size
    inter = config.intermediate_size
    m_inter = config.mamba_num_heads * config.mamba_head_dim
    conv_dim = m_inter + 2 * config.mamba_n_groups * config.ssm_state_size
    in_proj_dim = m_inter + conv_dim + config.mamba_num_heads

    weights = {
        "backbone.embeddings.weight": randn(config.vocab_size, h),
        "backbone.norm_f.weight": torch.ones(h, dtype=torch.bfloat16),
        "lm_head.weight": randn(config.vocab_size, h),
    }
    for idx, layer_type in enumerate(config.layers_block_type):
        prefix = f"backbone.layers.{idx}"
        weights[f"{prefix}.norm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        if layer_type == "mamba":
            weights[f"{prefix}.mixer.in_proj.weight"] = randn(in_proj_dim, h)
            weights[f"{prefix}.mixer.conv1d.weight"] = randn(
                conv_dim, 1, config.conv_kernel
            )
            weights[f"{prefix}.mixer.conv1d.bias"] = torch.zeros(
                conv_dim, dtype=torch.bfloat16
            )
            weights[f"{prefix}.mixer.A_log"] = torch.zeros(
                config.mamba_num_heads, dtype=torch.float32
            )
            weights[f"{prefix}.mixer.D"] = torch.ones(
                config.mamba_num_heads, dtype=torch.float32
            )
            weights[f"{prefix}.mixer.dt_bias"] = torch.zeros(
                config.mamba_num_heads, dtype=torch.float32
            )
            weights[f"{prefix}.mixer.norm.weight"] = torch.ones(
                m_inter, dtype=torch.bfloat16
            )
            weights[f"{prefix}.mixer.out_proj.weight"] = randn(h, m_inter)
        elif layer_type == "attention":
            q_dim = config.num_attention_heads * config.head_dim
            kv_dim = config.num_key_value_heads * config.head_dim
            weights[f"{prefix}.mixer.q_proj.weight"] = randn(q_dim, h)
            weights[f"{prefix}.mixer.k_proj.weight"] = randn(kv_dim, h)
            weights[f"{prefix}.mixer.v_proj.weight"] = randn(kv_dim, h)
            weights[f"{prefix}.mixer.o_proj.weight"] = randn(h, q_dim)
        elif layer_type == "mlp":
            weights[f"{prefix}.mixer.up_proj.weight"] = randn(inter, h)
            weights[f"{prefix}.mixer.down_proj.weight"] = randn(h, inter)

    save_file(weights, str(model_dir / "model.safetensors"))


def _run_mode(model_dir, disable_cuda_graph):
    engine = sglang.Engine(
        model_path=str(model_dir),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        mamba_ssm_dtype="float32",
        attention_backend="ascend",
        context_length=1024,
        max_running_requests=4,
        max_total_tokens=1024,
        mem_fraction_static=0.25,
        disable_cuda_graph=disable_cuda_graph,
        cuda_graph_max_bs_decode=4,
        disable_radix_cache=False,
        chunked_prefill_size=128,
        random_seed=419,
    )
    try:
        state = engine.get_server_info()["internal_states"][0]
        if disable_cuda_graph:
            assert state["decode_cuda_graph_bs"] == []
        else:
            assert len(state["decode_cuda_graph_bs"]) > 0

        # Long shared prefix (>256 tokens) exercises chunked prefill (2+ chunks)
        # and radix SSM/conv + paged KV prefix reuse across requests.
        shared_prefix = [((i * 37 + 13) % 900) + 10 for i in range(300)]
        prompt_a = shared_prefix + [42, 73, 91, 108]
        prompt_b = shared_prefix + [55, 88, 121, 204]
        sampling = {
            "temperature": 0.0,
            "max_new_tokens": 8,
            "ignore_eos": True,
        }

        outputs = {}
        for name, input_ids in (("prompt_a", prompt_a), ("prompt_b", prompt_b)):
            resp = engine.generate(
                input_ids=input_ids,
                sampling_params=sampling,
                return_logprob=True,
            )
            assert len(resp["output_ids"]) == 8
            assert resp["meta_info"]["prompt_tokens"] == len(input_ids)
            logprobs = [row[0] for row in resp["meta_info"]["output_token_logprobs"]]
            assert len(logprobs) == 8
            assert all(math.isfinite(lp) for lp in logprobs)
            outputs[name] = (resp["output_ids"], logprobs)

        # Verify cached continuation matches fresh prefill after cache flush.
        cached_resp = engine.generate(
            input_ids=prompt_a,
            sampling_params=sampling,
            return_logprob=True,
        )
        assert cached_resp["meta_info"]["cached_tokens"] > 0
        engine.flush_cache()
        fresh_resp = engine.generate(
            input_ids=prompt_a,
            sampling_params=sampling,
            return_logprob=True,
        )
        assert fresh_resp["meta_info"]["cached_tokens"] == 0
        assert cached_resp["output_ids"] == fresh_resp["output_ids"]

        # Verify a mixed prefill batch (one prefix-cached request + one fresh
        # request) followed by decode steps matches running each request alone.
        prompt_cached_cont = prompt_a + fresh_resp["output_ids"] + [61, 92, 134, 219]
        prompt_fresh = [((i * 53 + 701) % 900) + 10 for i in range(32)]

        engine.flush_cache()
        solo_fresh_resp = engine.generate(
            input_ids=prompt_fresh,
            sampling_params=sampling,
            return_logprob=True,
        )
        assert solo_fresh_resp["meta_info"]["cached_tokens"] == 0

        engine.flush_cache()
        solo_cached_cont_resp = engine.generate(
            input_ids=prompt_cached_cont,
            sampling_params=sampling,
            return_logprob=True,
        )
        assert solo_cached_cont_resp["meta_info"]["cached_tokens"] == 0

        # Warm only prompt_a so prompt_cached_cont hits Radix Cache while
        # prompt_fresh remains completely uncached in the same prefill batch.
        engine.flush_cache()
        warm_resp = engine.generate(
            input_ids=prompt_a,
            sampling_params=sampling,
            return_logprob=True,
        )
        assert warm_resp["meta_info"]["cached_tokens"] == 0

        mixed_cached_resp, mixed_fresh_resp = engine.generate(
            input_ids=[prompt_cached_cont, prompt_fresh],
            sampling_params=sampling,
            return_logprob=True,
        )
        assert mixed_cached_resp["meta_info"]["cached_tokens"] > 0
        assert mixed_fresh_resp["meta_info"]["cached_tokens"] == 0
        assert mixed_cached_resp["output_ids"] == solo_cached_cont_resp["output_ids"]
        assert mixed_fresh_resp["output_ids"] == solo_fresh_resp["output_ids"]
        for label, mixed_r, solo_r in (
            ("mixed_cached", mixed_cached_resp, solo_cached_cont_resp),
            ("mixed_fresh", mixed_fresh_resp, solo_fresh_resp),
        ):
            mixed_lps = [
                row[0] for row in mixed_r["meta_info"]["output_token_logprobs"]
            ]
            solo_lps = [row[0] for row in solo_r["meta_info"]["output_token_logprobs"]]
            lp_diff = max(abs(a - b) for a, b in zip(mixed_lps, solo_lps))
            assert lp_diff < 0.05, f"{label}: max logprob diff {lp_diff} >= 0.05"
        return outputs
    finally:
        engine.shutdown()


def test_nemotron_h_mamba2_eager_graph_and_radix_parity(tmp_path, monkeypatch):
    monkeypatch.setenv("ASCEND_USE_FIA", "1")
    _build_deterministic_mini_checkpoint(tmp_path)

    eager_outputs = _run_mode(tmp_path, disable_cuda_graph=True)
    graph_outputs = _run_mode(tmp_path, disable_cuda_graph=False)

    for name in ("prompt_a", "prompt_b"):
        eager_ids, eager_lps = eager_outputs[name]
        graph_ids, graph_lps = graph_outputs[name]
        assert graph_ids == eager_ids, f"{name}: graph {graph_ids} != eager {eager_ids}"
        max_diff = max(abs(a - b) for a, b in zip(eager_lps, graph_lps))
        assert max_diff < 0.05, f"{name}: max logprob diff {max_diff} >= 0.05"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
