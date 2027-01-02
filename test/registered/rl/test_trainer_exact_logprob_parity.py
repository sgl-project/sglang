"""End-to-end trainer-exact logprob parity test for SGLang deterministic inference.

Verifies on a real model (default ``Qwen/Qwen3-0.6B``, configurable via
``SGLANG_PARITY_TEST_MODEL``) that under ``--enable-deterministic-inference``:
1. Prefill input logprobs (single-pass and chunked, bs=1 and batched),
   top-logprobs, and token_ids_logprobs match a PyTorch trainer forward loaded
   from the same HuggingFace weights bit-for-bit (``max |dlogprob| == 0.0``).
2. On backends with a unified prefill/decode attention kernel (``fa3``, ``fa4``),
   decode output logprobs (greedy ``T=0`` and sampled ``T=0.7``), prefill
   rescore (``p_vs_d``), output top-k logprobs, and output token_ids_logprobs
   also match the trainer bit-for-bit; on ``triton`` (whose deterministic extend
   uses ``BLOCK_N=64`` while grouped decode uses ``BLOCK=32`` two-stage split),
   prefill-vs-trainer and decode batch-invariance (bs=1 vs batched) match
   bit-for-bit.
3. The trainer computes ``F.log_softmax(bf16_logits, dim=-1, dtype=torch.float32)``
   (exercising ``_half_to_float=True`` under ``batch_invariant_ops``) and
   ``F.log_softmax(bf16_logits.float() / T, dim=-1)``.
4. Without ``--enable-deterministic-inference`` (negative control), SGLang and
   standard HF trainer logprobs diverge, proving the harness detects mismatch.
"""

from __future__ import annotations

import gc
import os
import struct
import unittest
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=180, stage="extra-a", runner_config="1-gpu-large")

MODEL_PATH = os.environ.get("SGLANG_PARITY_TEST_MODEL", "Qwen/Qwen3-0.6B")
TOP_K = 5
PROBE_TOKEN_IDS = [0, 10, 100, 1000]
SAMPLE_TEMP = 0.7
SAMPLING_SEED = 42
MAX_NEW_TOKENS = 24
CHUNKED_PREFILL_SIZE = 64


def _default_deterministic_backend() -> str:
    env_backend = os.environ.get("SGLANG_PARITY_ATTENTION_BACKEND")
    if env_backend:
        return env_backend
    if not torch.cuda.is_available():
        return "triton"
    major, _ = torch.cuda.get_device_capability()
    if major == 9:
        return "fa3"
    if major == 10:
        return "fa4"
    return "triton"


def _float32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _chunk_size_for_backend(backend: str) -> int:
    # SM100 FA4 forces page_size=128 for non-MLA models and requires
    # chunked_prefill_size % page_size == 0.
    return 128 if backend == "fa4" else CHUNKED_PREFILL_SIZE


def _make_prompt_token_ids(vocab_size: int) -> List[List[int]]:
    # Varying lengths crossing both 64 (fa3/triton) and 128 (fa4) chunk boundaries.
    gen = torch.Generator().manual_seed(12345)
    hi = min(vocab_size - 1, 30000)
    lengths = [48, 64, 140, 280]
    return [
        torch.randint(100, hi, (length,), generator=gen).tolist() for length in lengths
    ]


class _Qwen3TrainerReference:
    """In-process PyTorch trainer forward over HuggingFace Qwen3 weights.

    Replays the exact batch-invariant operator sequence SGLang executes under
    ``--enable-deterministic-inference`` (including paged ``page_size=1``
    attention on ``fa3`` and ``page_size=128`` TMA paged attention on ``fa4``)
    so every logit is identical, then scores logprobs via
    ``F.log_softmax(logits, dim=-1, dtype=torch.float32)`` or
    ``F.log_softmax(logits.float() / temp_tensor, dim=-1)``.
    """

    def __init__(self, model_path: str, attention_backend: str):
        from transformers import AutoModelForCausalLM

        from sglang.srt.layers.rotary_embedding import get_rope

        self.backend = attention_backend
        self._prev_fa4_bi: Optional[bool] = None
        if self.backend == "fa4":
            from sglang.kernels.ops.attention.flash_attn.cute.batch_invariance import (
                is_batch_invariant,
                set_batch_invariant,
            )

            self._prev_fa4_bi = is_batch_invariant()
            set_batch_invariant(True)

        self.hf_model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16
        ).to("cuda")
        self.hf_model.eval()
        cfg = self.hf_model.config
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", cfg.hidden_size // self.num_heads)
        self.scaling = self.head_dim**-0.5
        self.eps = cfg.rms_norm_eps

        if (
            hasattr(cfg, "rope_parameters")
            and cfg.rope_parameters
            and "rope_theta" in cfg.rope_parameters
        ):
            rope_theta = cfg.rope_parameters["rope_theta"]
            rope_scaling = cfg.rope_parameters
        else:
            rope_theta = getattr(cfg, "rope_theta", 1000000)
            rope_scaling = getattr(cfg, "rope_scaling", None)
        with torch.device("cuda"):
            rope = get_rope(
                self.head_dim,
                rotary_dim=self.head_dim,
                max_position=cfg.max_position_embeddings,
                base=rope_theta,
                rope_scaling=rope_scaling,
                dtype=torch.bfloat16,
            )
        self.cos_sin_cache = rope.cos_sin_cache.cuda()

        # Pre-stack fused weights to match SGLang's QKVParallelLinear & MergedColumnParallelLinear.
        self.qkv_weights = []
        self.gate_up_weights = []
        for layer in self.hf_model.model.layers:
            attn = layer.self_attn
            self.qkv_weights.append(
                torch.cat(
                    [attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], dim=0
                ).contiguous()
            )
            mlp = layer.mlp
            self.gate_up_weights.append(
                torch.cat(
                    [mlp.gate_proj.weight, mlp.up_proj.weight], dim=0
                ).contiguous()
            )
        self.lm_head_weight = (
            self.hf_model.model.embed_tokens.weight
            if cfg.tie_word_embeddings
            else self.hf_model.lm_head.weight
        )

    def _run_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        seqlen = q.shape[0]
        if self.backend in ("fa3", "fa4"):
            if self.backend == "fa3":
                from sglang.kernels.ops.attention.flash_attention import (
                    flash_attn_with_kvcache,
                )

                page_size = 1
                chunk_size = _chunk_size_for_backend("fa3")
            else:
                from sglang.kernels.ops.attention.flash_attention_v4 import (
                    flash_attn_with_kvcache,
                )

                # SM100 FA4 uses page_size=128 (TMA paged KV) and chunked_prefill_size=128.
                page_size = 128
                chunk_size = _chunk_size_for_backend("fa4")

            pad_len = (-seqlen) % page_size
            if pad_len:
                k_padded = F.pad(k, (0, 0, 0, 0, 0, pad_len))
                v_padded = F.pad(v, (0, 0, 0, 0, 0, pad_len))
            else:
                k_padded, v_padded = k, v
            num_pages = k_padded.shape[0] // page_size
            k_cache = k_padded.view(
                num_pages, page_size, self.num_kv_heads, self.head_dim
            )
            v_cache = v_padded.view(
                num_pages, page_size, self.num_kv_heads, self.head_dim
            )

            out = torch.empty_like(q)
            for start in range(0, seqlen, chunk_size):
                end = min(start + chunk_size, seqlen)
                q_len = end - start
                cu_q = torch.tensor([0, q_len], dtype=torch.int32, device="cuda")
                cache_seqlens = torch.tensor([end], dtype=torch.int32, device="cuda")
                n_pages_used = (end + page_size - 1) // page_size
                page_table = torch.arange(
                    n_pages_used, dtype=torch.int32, device="cuda"
                ).unsqueeze(0)
                chunk_out = flash_attn_with_kvcache(
                    q=q[start:end].contiguous(),
                    k_cache=k_cache,
                    v_cache=v_cache,
                    page_table=page_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=cu_q,
                    max_seqlen_q=q_len,
                    softmax_scale=self.scaling,
                    causal=True,
                    num_splits=1,
                )
                out[start:end] = chunk_out
            return out
        if self.backend == "triton":
            from sglang.kernels.ops.attention.extend_attention import (
                extend_attention_fwd_unified,
            )

            o = torch.empty_like(q)
            qo_indptr = torch.tensor([0, seqlen], dtype=torch.int32, device="cuda")
            kv_indptr = torch.tensor([0, seqlen], dtype=torch.int32, device="cuda")
            kv_indices = torch.arange(seqlen, dtype=torch.int32, device="cuda")
            prefix_lens = torch.zeros(1, dtype=torch.int32, device="cuda")
            extend_attention_fwd_unified(
                q,
                o,
                k,
                v,
                1.0,
                1.0,
                qo_indptr,
                kv_indptr,
                kv_indices,
                prefix_lens,
                seqlen,
                sm_scale=self.scaling,
                is_causal=True,
                page_size=1,
            )
            return o
        raise ValueError(f"Unsupported backend for trainer parity: {self.backend}")

    @torch.inference_mode()
    def forward_logits_bi(self, token_ids: List[int]) -> torch.Tensor:
        """Compute BF16 logits [T, V] using SGLang's batch-invariant op sequence."""
        from sglang.kernels.ops.attention.rope import (
            apply_rope_with_cos_sin_cache_inplace,
        )
        from sglang.srt.batch_invariant_ops import (
            fused_add_rms_norm_batch_invariant,
            rms_norm_batch_invariant,
            set_batch_invariant_mode,
        )
        from sglang.srt.layers.activation import silu_and_mul

        ids = torch.tensor(token_ids, dtype=torch.long, device="cuda")
        positions = torch.arange(len(token_ids), dtype=torch.int64, device="cuda")
        q_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim

        with set_batch_invariant_mode(True):
            hidden = self.hf_model.model.embed_tokens(ids)
            residual: Optional[torch.Tensor] = None
            for i, layer in enumerate(self.hf_model.model.layers):
                if residual is None:
                    residual = hidden
                    hidden = rms_norm_batch_invariant(
                        hidden, layer.input_layernorm.weight, self.eps
                    )
                else:
                    hidden, residual = fused_add_rms_norm_batch_invariant(
                        hidden, residual, layer.input_layernorm.weight, self.eps
                    )

                qkv = F.linear(hidden, self.qkv_weights[i])
                q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
                q = rms_norm_batch_invariant(
                    q.reshape(-1, self.head_dim),
                    layer.self_attn.q_norm.weight,
                    self.eps,
                ).view(-1, self.num_heads, self.head_dim)
                k = rms_norm_batch_invariant(
                    k.reshape(-1, self.head_dim),
                    layer.self_attn.k_norm.weight,
                    self.eps,
                ).view(-1, self.num_kv_heads, self.head_dim)
                v = v.contiguous().view(-1, self.num_kv_heads, self.head_dim)
                apply_rope_with_cos_sin_cache_inplace(
                    positions=positions,
                    q=q,
                    k=k,
                    cos_sin_cache=self.cos_sin_cache,
                    is_neox=True,
                )
                attn_out = self._run_attention(q, k, v).reshape(-1, q_size)
                hidden = F.linear(attn_out, layer.self_attn.o_proj.weight)

                hidden, residual = fused_add_rms_norm_batch_invariant(
                    hidden, residual, layer.post_attention_layernorm.weight, self.eps
                )
                gate_up = F.linear(hidden, self.gate_up_weights[i])
                act_out = torch.empty(
                    (gate_up.shape[0], gate_up.shape[1] // 2),
                    dtype=gate_up.dtype,
                    device=gate_up.device,
                )
                silu_and_mul(gate_up, act_out)
                hidden = F.linear(act_out, layer.mlp.down_proj.weight)

            hidden, _ = fused_add_rms_norm_batch_invariant(
                hidden, residual, self.hf_model.model.norm.weight, self.eps
            )
            return torch.matmul(hidden, self.lm_head_weight.T)

    @torch.inference_mode()
    def forward_logprobs_bi(
        self, token_ids: List[int], temperature: float = 1.0
    ) -> torch.Tensor:
        from sglang.srt.batch_invariant_ops import set_batch_invariant_mode

        logits = self.forward_logits_bi(token_ids)
        with set_batch_invariant_mode(True):
            if temperature == 1.0:
                # Exercises aten::_log_softmax(..., half_to_float=True) on CUDA.
                return F.log_softmax(logits, dim=-1, dtype=torch.float32)
            # Divide by a CUDA FP32 tensor (matching SGLang's temperatures tensor),
            # not a Python float: PyTorch's CUDA div kernel replaces CPU-scalar
            # division with reciprocal multiplication (a * fp32(1.0 / T)), which
            # differs by 1 ULP from IEEE FP32 division on non-power-of-two T (e.g. 0.7).
            temp_tensor = torch.tensor(
                temperature, dtype=torch.float32, device=logits.device
            )
            return F.log_softmax(logits.float() / temp_tensor, dim=-1)

    @torch.inference_mode()
    def forward_logprobs_standard_hf(
        self, token_ids: List[int], temperature: float = 1.0
    ) -> torch.Tensor:
        ids = torch.tensor([token_ids], dtype=torch.long, device="cuda")
        logits = self.hf_model(input_ids=ids, use_cache=False).logits[0]
        if temperature == 1.0:
            return F.log_softmax(logits, dim=-1, dtype=torch.float32)
        return F.log_softmax(logits.float() / temperature, dim=-1)

    def close(self) -> None:
        if self._prev_fa4_bi is not None:
            from sglang.kernels.ops.attention.flash_attn.cute.batch_invariance import (
                set_batch_invariant,
            )

            set_batch_invariant(self._prev_fa4_bi)
            self._prev_fa4_bi = None
        del self.hf_model, self.qkv_weights, self.gate_up_weights, self.lm_head_weight
        gc.collect()
        torch.cuda.empty_cache()


def _compare_token_logprobs(
    sgl_entries: List[Tuple[Optional[float], int, Optional[str]]],
    trainer_logprobs: torch.Tensor,
    start_row: int,
) -> Tuple[int, int, float]:
    """Compare SGLang [(logprob, token_id, ...)] against trainer_logprobs[start_row:]."""
    total = 0
    differ = 0
    max_abs = 0.0
    for offset, entry in enumerate(sgl_entries):
        lp_sgl, tok_id = entry[0], entry[1]
        if lp_sgl is None:
            continue
        lp_trn = float(trainer_logprobs[start_row + offset, tok_id].item())
        total += 1
        if _float32_bits(lp_sgl) != _float32_bits(lp_trn):
            differ += 1
            max_abs = max(max_abs, abs(lp_sgl - lp_trn))
    return differ, total, max_abs


def _compare_nested_logprobs(
    sgl_rows: List[List[Tuple[float, int, Optional[str]]]],
    trainer_logprobs: torch.Tensor,
    start_row: int,
) -> Tuple[int, int, float]:
    """Compare per-position top-k or probe token logprobs against trainer."""
    total = 0
    differ = 0
    max_abs = 0.0
    for offset, row_entries in enumerate(sgl_rows):
        if row_entries is None:
            continue
        row_idx = start_row + offset
        for entry in row_entries:
            lp_sgl, tok_id = entry[0], entry[1]
            if lp_sgl is None:
                continue
            lp_trn = float(trainer_logprobs[row_idx, tok_id].item())
            total += 1
            if _float32_bits(lp_sgl) != _float32_bits(lp_trn):
                differ += 1
                max_abs = max(max_abs, abs(lp_sgl - lp_trn))
    return differ, total, max_abs


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestTrainerExactLogprobParity(CustomTestCase):
    def _run_deterministic_engine_suite(
        self,
        prompts: List[List[int]],
        *,
        attention_backend: str,
        max_new_tokens: int,
    ):
        """Run greedy, greedy prefill-rescore, and T=0.7 sampled passes on one Engine."""
        import sglang as sgl

        engine = sgl.Engine(
            model_path=MODEL_PATH,
            attention_backend=attention_backend,
            enable_deterministic_inference=True,
            chunked_prefill_size=_chunk_size_for_backend(attention_backend),
            mem_fraction_static=0.45,
            skip_tokenizer_init=True,
            cuda_graph_max_bs_decode=16,
        )
        try:
            sp_g = {
                "temperature": 0.0,
                "max_new_tokens": max_new_tokens,
                "ignore_eos": True,
            }
            gen_g = engine.generate(
                input_ids=prompts,
                sampling_params=sp_g,
                return_logprob=True,
                logprob_start_len=0,
                top_logprobs_num=TOP_K,
                token_ids_logprob=PROBE_TOKEN_IDS,
            )
            single_gen_g = engine.generate(
                input_ids=prompts[0],
                sampling_params=sp_g,
                return_logprob=True,
                logprob_start_len=0,
                top_logprobs_num=TOP_K,
                token_ids_logprob=PROBE_TOKEN_IDS,
            )
            full_seqs = [
                p + out["output_ids"] for p, out in zip(prompts, gen_g, strict=True)
            ]
            sp_rescore = {
                "temperature": 0.0,
                "max_new_tokens": 1,
                "ignore_eos": True,
            }
            rescore_g = engine.generate(
                input_ids=full_seqs,
                sampling_params=sp_rescore,
                return_logprob=True,
                logprob_start_len=0,
                top_logprobs_num=TOP_K,
                token_ids_logprob=PROBE_TOKEN_IDS,
            )
            single_rescore_g = engine.generate(
                input_ids=full_seqs[0],
                sampling_params=sp_rescore,
                return_logprob=True,
                logprob_start_len=0,
                top_logprobs_num=TOP_K,
                token_ids_logprob=PROBE_TOKEN_IDS,
            )

            sp_s = {
                "temperature": SAMPLE_TEMP,
                "sampling_seed": SAMPLING_SEED,
                "max_new_tokens": max_new_tokens,
                "ignore_eos": True,
            }
            gen_s = engine.generate(
                input_ids=prompts,
                sampling_params=sp_s,
                return_logprob=True,
                logprob_start_len=0,
                top_logprobs_num=TOP_K,
                token_ids_logprob=PROBE_TOKEN_IDS,
            )
            single_gen_s = engine.generate(
                input_ids=prompts[0],
                sampling_params=sp_s,
                return_logprob=True,
                logprob_start_len=0,
                top_logprobs_num=TOP_K,
                token_ids_logprob=PROBE_TOKEN_IDS,
            )
            return (
                gen_g,
                single_gen_g,
                rescore_g,
                single_rescore_g,
                gen_s,
                single_gen_s,
            )
        finally:
            engine.shutdown()
            gc.collect()
            torch.cuda.empty_cache()

    def _run_nondeterministic_generation(
        self,
        prompts: List[List[int]],
        *,
        attention_backend: str,
        max_new_tokens: int,
    ):
        import sglang as sgl

        engine = sgl.Engine(
            model_path=MODEL_PATH,
            attention_backend=attention_backend,
            enable_deterministic_inference=False,
            chunked_prefill_size=_chunk_size_for_backend(attention_backend),
            mem_fraction_static=0.45,
            skip_tokenizer_init=True,
            cuda_graph_max_bs_decode=16,
        )
        try:
            return engine.generate(
                input_ids=prompts,
                sampling_params={
                    "temperature": 0.0,
                    "max_new_tokens": max_new_tokens,
                    "ignore_eos": True,
                },
                return_logprob=True,
                logprob_start_len=0,
                top_logprobs_num=TOP_K,
                token_ids_logprob=PROBE_TOKEN_IDS,
            )
        finally:
            engine.shutdown()
            gc.collect()
            torch.cuda.empty_cache()

    def test_deterministic_prefill_decode_chunked_and_trainer_parity(self):
        from transformers import AutoConfig

        backend = _default_deterministic_backend()
        vocab_size = AutoConfig.from_pretrained(MODEL_PATH).vocab_size
        prompts = _make_prompt_token_ids(vocab_size)

        # Run SGLang engine once and shut it down before loading HF trainer weights
        # so the two never compete for GPU memory on smaller GPUs or 1.7B+ models.
        (
            gen_g,
            single_gen_g,
            rescore_g,
            single_rescore_g,
            gen_s,
            single_gen_s,
        ) = self._run_deterministic_engine_suite(
            prompts,
            attention_backend=backend,
            max_new_tokens=MAX_NEW_TOKENS,
        )

        # Single vs batched chunked prefill & decode must be bit-identical on every backend.
        self.assertEqual(
            rescore_g[0]["meta_info"]["input_token_logprobs"],
            single_rescore_g["meta_info"]["input_token_logprobs"],
            f"[{backend}] bs=1 vs bs=4 chunked prefill differ",
        )
        self.assertEqual(
            gen_g[0]["meta_info"]["output_token_logprobs"],
            single_gen_g["meta_info"]["output_token_logprobs"],
            f"[{backend}] bs=1 vs bs=4 greedy decode differ",
        )
        self.assertEqual(
            gen_s[0]["meta_info"]["output_token_logprobs"],
            single_gen_s["meta_info"]["output_token_logprobs"],
            f"[{backend}] bs=1 vs bs=4 sampled T={SAMPLE_TEMP} decode differ",
        )

        trainer = _Qwen3TrainerReference(MODEL_PATH, attention_backend=backend)
        try:
            total_prompt_diff = total_prompt_n = 0
            total_prompt_topk_diff = total_prompt_topk_n = 0
            total_prompt_probe_diff = total_prompt_probe_n = 0
            total_decode_diff = total_decode_n = 0
            total_pvd_diff = total_pvd_n = 0
            total_topk_diff = total_topk_n = 0
            total_probe_diff = total_probe_n = 0

            for prompt, gen_out, res_out in zip(prompts, gen_g, rescore_g, strict=True):
                full_seq = prompt + gen_out["output_ids"]
                trn_lp = trainer.forward_logprobs_bi(full_seq, temperature=1.0)

                # Prompt logprobs (position 0 is None; position t predicts full_seq[t] from row t-1).
                in_lps = gen_out["meta_info"]["input_token_logprobs"]
                d, n, _ = _compare_token_logprobs(in_lps[1:], trn_lp, start_row=0)
                total_prompt_diff += d
                total_prompt_n += n

                d, n, _ = _compare_nested_logprobs(
                    gen_out["meta_info"]["input_top_logprobs"][1:], trn_lp, start_row=0
                )
                total_prompt_topk_diff += d
                total_prompt_topk_n += n

                d, n, _ = _compare_nested_logprobs(
                    gen_out["meta_info"]["input_token_ids_logprobs"][1:],
                    trn_lp,
                    start_row=0,
                )
                total_prompt_probe_diff += d
                total_prompt_probe_n += n

                # Decode output logprobs (step k predicts output_ids[k] from row len(prompt)-1+k).
                out_lps = gen_out["meta_info"]["output_token_logprobs"]
                d, n, _ = _compare_token_logprobs(
                    out_lps, trn_lp, start_row=len(prompt) - 1
                )
                total_decode_diff += d
                total_decode_n += n

                # Prefill rescore vs decode (p_vs_d).
                res_in_lps = res_out["meta_info"]["input_token_logprobs"]
                for step, dec_entry in enumerate(out_lps):
                    pre_entry = res_in_lps[len(prompt) + step]
                    total_pvd_n += 1
                    if _float32_bits(dec_entry[0]) != _float32_bits(pre_entry[0]):
                        total_pvd_diff += 1

                # Output top-k and token_ids_logprob values vs trainer.
                d, n, _ = _compare_nested_logprobs(
                    gen_out["meta_info"]["output_top_logprobs"],
                    trn_lp,
                    start_row=len(prompt) - 1,
                )
                total_topk_diff += d
                total_topk_n += n

                d, n, _ = _compare_nested_logprobs(
                    gen_out["meta_info"]["output_token_ids_logprobs"],
                    trn_lp,
                    start_row=len(prompt) - 1,
                )
                total_probe_diff += d
                total_probe_n += n

            self.assertGreater(total_prompt_n, 0)
            self.assertGreater(total_prompt_topk_n, 0)
            self.assertGreater(total_prompt_probe_n, 0)
            self.assertGreater(total_decode_n, 0)
            self.assertGreater(total_pvd_n, 0)
            self.assertGreater(total_topk_n, 0)
            self.assertGreater(total_probe_n, 0)

            self.assertEqual(
                total_prompt_diff,
                0,
                f"[{backend}] prompt logprobs differ vs trainer: {total_prompt_diff}/{total_prompt_n}",
            )
            self.assertEqual(
                total_prompt_topk_diff,
                0,
                f"[{backend}] prompt top-k logprobs differ vs trainer: "
                f"{total_prompt_topk_diff}/{total_prompt_topk_n}",
            )
            self.assertEqual(
                total_prompt_probe_diff,
                0,
                f"[{backend}] prompt token_ids logprobs differ vs trainer: "
                f"{total_prompt_probe_diff}/{total_prompt_probe_n}",
            )

            # FA3 and FA4 share a unified prefill/decode attention kernel; Triton's
            # deterministic extend uses BLOCK_N=64 while grouped decode uses BLOCK=32
            # two-stage split, so only FA3/FA4 are expected to be bit-identical on p_vs_d.
            if backend in ("fa3", "fa4"):
                self.assertEqual(
                    total_decode_diff,
                    0,
                    f"[{backend}] greedy decode logprobs differ vs trainer: "
                    f"{total_decode_diff}/{total_decode_n}",
                )
                self.assertEqual(
                    total_pvd_diff,
                    0,
                    f"[{backend}] prefill vs decode differ: {total_pvd_diff}/{total_pvd_n}",
                )
                self.assertEqual(
                    total_topk_diff,
                    0,
                    f"[{backend}] output top-k logprobs differ vs trainer: "
                    f"{total_topk_diff}/{total_topk_n}",
                )
                self.assertEqual(
                    total_probe_diff,
                    0,
                    f"[{backend}] output token_ids logprobs differ vs trainer: "
                    f"{total_probe_diff}/{total_probe_n}",
                )

                # Sampled (T=0.7, seeded): output token, top-k, and token_ids logprobs vs trainer.
                sampled_diff = sampled_n = 0
                sampled_topk_diff = sampled_topk_n = 0
                sampled_probe_diff = sampled_probe_n = 0
                sampled_max = 0.0
                for prompt, gen_out in zip(prompts, gen_s, strict=True):
                    full_seq = prompt + gen_out["output_ids"]
                    trn_lp_t = trainer.forward_logprobs_bi(
                        full_seq, temperature=SAMPLE_TEMP
                    )
                    d, n, mx = _compare_token_logprobs(
                        gen_out["meta_info"]["output_token_logprobs"],
                        trn_lp_t,
                        start_row=len(prompt) - 1,
                    )
                    sampled_diff += d
                    sampled_n += n
                    sampled_max = max(sampled_max, mx)

                    d, n, _ = _compare_nested_logprobs(
                        gen_out["meta_info"]["output_top_logprobs"],
                        trn_lp_t,
                        start_row=len(prompt) - 1,
                    )
                    sampled_topk_diff += d
                    sampled_topk_n += n

                    d, n, _ = _compare_nested_logprobs(
                        gen_out["meta_info"]["output_token_ids_logprobs"],
                        trn_lp_t,
                        start_row=len(prompt) - 1,
                    )
                    sampled_probe_diff += d
                    sampled_probe_n += n

                self.assertGreater(sampled_n, 0)
                self.assertGreater(sampled_topk_n, 0)
                self.assertGreater(sampled_probe_n, 0)
                self.assertEqual(
                    sampled_diff,
                    0,
                    f"[{backend}] T={SAMPLE_TEMP} decode logprobs differ vs trainer: "
                    f"{sampled_diff}/{sampled_n} (max {sampled_max:.3e})",
                )
                self.assertEqual(
                    sampled_topk_diff,
                    0,
                    f"[{backend}] T={SAMPLE_TEMP} output top-k logprobs differ vs trainer: "
                    f"{sampled_topk_diff}/{sampled_topk_n}",
                )
                self.assertEqual(
                    sampled_probe_diff,
                    0,
                    f"[{backend}] T={SAMPLE_TEMP} output token_ids logprobs differ vs trainer: "
                    f"{sampled_probe_diff}/{sampled_probe_n}",
                )
        finally:
            trainer.close()

    def test_nondeterministic_bi_off_negative_control(self):
        # Negative control: with deterministic inference OFF and standard HF
        # trainer forward (BI OFF), rollout vs trainer logprobs must diverge.
        from transformers import AutoConfig

        backend = _default_deterministic_backend()
        vocab_size = AutoConfig.from_pretrained(MODEL_PATH).vocab_size
        prompts = _make_prompt_token_ids(vocab_size)
        gen_nd = self._run_nondeterministic_generation(
            prompts,
            attention_backend=backend,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        trainer = _Qwen3TrainerReference(MODEL_PATH, attention_backend=backend)
        try:
            total_diff = total_n = 0
            for prompt, gen_out in zip(prompts, gen_nd, strict=True):
                full_seq = prompt + gen_out["output_ids"]
                trn_lp = trainer.forward_logprobs_standard_hf(full_seq, temperature=1.0)
                d, n, _ = _compare_token_logprobs(
                    gen_out["meta_info"]["output_token_logprobs"],
                    trn_lp,
                    start_row=len(prompt) - 1,
                )
                total_diff += d
                total_n += n
            self.assertGreater(total_n, 0)
            self.assertGreater(
                total_diff,
                0,
                f"negative control failed: BI-off SGLang unexpectedly matched HF on all {total_n} tokens",
            )
        finally:
            trainer.close()


if __name__ == "__main__":
    unittest.main()
