import math
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

# FA4 on SM100 serves fp8_e5m2 and fp8_e4m3 caches.
_CACHE_DTYPE = torch.float8_e5m2
_CACHE_DTYPES = (torch.float8_e5m2, torch.float8_e4m3fn)
_CACHE_DTYPE_STR = {torch.float8_e5m2: "fp8_e5m2", torch.float8_e4m3fn: "fp8_e4m3"}
_TOKENS, _HEADS, _KV_HEADS, _HEAD_DIM = 320, 8, 2, 128
# Non-MLA FA4 on SM100 runs with page size 128. The request's tokens start at
# slot `page` (page 1) and its row spans _ROW_WIDTH slots.
_PAGE = 128
_ROW_WIDTH = 3 * _PAGE
# Relative L2 error bounds of the extend tests, above the measured errors noted
# at each test (e4m3 keeps 3 mantissa bits, e5m2 2).
_BOUNDS = {torch.float8_e5m2: 0.07, torch.float8_e4m3fn: 0.035}


def _make_backend(
    model_dtype=torch.bfloat16,
    attention_chunk_size=None,
    page=_PAGE,
    cache_dtype=_CACHE_DTYPE,
    attention_arch=AttentionArch.MHA,
    **backend_kwargs,
):
    size = page + _ROW_WIDTH
    pool = MHATokenToKVPool(
        size=size,
        page_size=page,
        dtype=cache_dtype,
        head_num=_KV_HEADS,
        head_dim=_HEAD_DIM,
        layer_num=1,
        device="cuda",
        enable_memory_saver=False,
    )
    req_pool = SimpleNamespace(
        row_width=_ROW_WIDTH,
        req_to_token=torch.arange(
            page, page + _ROW_WIDTH, device="cuda", dtype=torch.int32
        ).view(1, -1),
    )
    runner = SimpleNamespace(
        sliding_window_size=None,
        model_config=SimpleNamespace(
            is_encoder_decoder=False,
            context_len=_ROW_WIDTH,
            attention_arch=attention_arch,
            is_local_attention_model=attention_chunk_size is not None,
            head_dim=_HEAD_DIM,
            hf_text_config=SimpleNamespace(num_attention_heads=_HEADS),
            get_num_kv_heads=lambda _: _KV_HEADS,
        ),
        device="cuda",
        dtype=model_dtype,
        req_to_token_pool=req_pool,
        token_to_kv_pool=pool,
        kv_cache_dtype=cache_dtype,
        kv_cache_dtype_str=_CACHE_DTYPE_STR[cache_dtype],
        page_size=page,
        attention_chunk_size=attention_chunk_size,
        is_draft_worker=False,
        runner_ids=RunnerIds(
            req_to_token=req_pool.req_to_token,
            token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
            token_to_kv_pool=pool,
            page_size=page,
            device="cuda",
        ),
    )
    return FlashAttentionBackend(runner, fa_impl_ver=4, **backend_kwargs), pool


def _extend_batch(prefix_len, extend_len, page):
    seq_len = prefix_len + extend_len
    return ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=1,
        input_ids=torch.zeros(extend_len, device="cuda", dtype=torch.int64),
        req_pool_indices=torch.zeros(1, device="cuda", dtype=torch.int64),
        seq_lens=torch.tensor([seq_len], device="cuda"),
        seq_lens_cpu=torch.tensor([seq_len]),
        seq_lens_sum=seq_len,
        out_cache_loc=torch.arange(page + prefix_len, page + seq_len, device="cuda"),
        extend_num_tokens=extend_len,
        extend_prefix_lens_cpu=[prefix_len],
        extend_seq_lens_cpu=[extend_len],
        extend_seq_lens=torch.tensor([extend_len], device="cuda"),
        extend_prefix_lens=torch.tensor([prefix_len], device="cuda"),
        extend_start_loc=torch.zeros(1, device="cuda", dtype=torch.int64),
    )


def _reference(q, k_cache, v_cache, prefix_len, scaling, chunk_size, cache_dtype):
    """Causal attention of the FP8-rounded Q over the dequantized cache; with
    chunk_size, each query sees only keys in its own attention chunk."""
    group = _HEADS // _KV_HEADS
    qf = q.to(cache_dtype).float()
    kf = k_cache.float().repeat_interleave(group, 1)
    vf = v_cache.float().repeat_interleave(group, 1)
    scores = torch.einsum("qhd,khd->hqk", qf, kf) * scaling
    rows = prefix_len + torch.arange(q.shape[0], device="cuda")
    cols = torch.arange(k_cache.shape[0], device="cuda")
    mask = cols[None, :] > rows[:, None]
    if chunk_size is not None:
        mask |= (cols[None, :] // chunk_size) != (rows[:, None] // chunk_size)
    scores.masked_fill_(mask[None], -torch.inf)
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), vf)


@unittest.skipIf(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    "FA4 prefill reads an FP8 KV cache with an FP8 Q on SM100 only.",
)
class TestFA4FP8KVPrefill(CustomTestCase):
    """BUG REGRESSION. FA4 prefill over an fp8_e5m2 or fp8_e4m3 KV cache on SM100
    must run (the forward rejects a BF16 Q over an FP8 K/V), honor the per-layer
    k/v scales and match the reference."""

    def _extend_error(
        self, kv_scales, cache_dtype, logit_scale=1.0, chunk_size=None, page=_PAGE
    ):
        """Relative L2 error of a two-chunk extend over the FP8 cache against the
        fp32 reference; logit_scale shrinks the softmax scale."""
        prefix_len, extend_len = 200, _TOKENS - 200
        with get_context().override_server_args():
            torch.manual_seed(0)
            backend, pool = _make_backend(
                attention_chunk_size=chunk_size, page=page, cache_dtype=cache_dtype
            )
            layer = RadixAttention(
                _HEADS,
                _HEAD_DIM,
                logit_scale * _HEAD_DIM**-0.5,
                num_kv_heads=_KV_HEADS,
                layer_id=0,
                use_irope=chunk_size is not None,
            )
            if kv_scales is not None:
                layer.k_scale = torch.tensor(kv_scales[0], device="cuda")
                layer.v_scale = torch.tensor(kv_scales[1], device="cuda")
                layer.k_scale_float, layer.v_scale_float = kv_scales
            q = torch.randn(
                _TOKENS, _HEADS, _HEAD_DIM, device="cuda", dtype=torch.bfloat16
            )
            k = torch.randn(
                _TOKENS, _KV_HEADS, _HEAD_DIM, device="cuda", dtype=torch.bfloat16
            )
            v = torch.randn_like(k)

            # A first chunk fills the prefix; the second reads it from the cache.
            for start, length in ((0, prefix_len), (prefix_len, extend_len)):
                batch = _extend_batch(start, length, page)
                backend.init_forward_metadata(batch)
                rows = slice(start, start + length)
                out = backend.forward_extend(q[rows], k[rows], v[rows], layer, batch)
            self.assertEqual(out.dtype, torch.bfloat16)

            k_scale, v_scale = kv_scales or (1.0, 1.0)
            k_cache = pool.get_key_buffer(0)[page : page + _TOKENS].float() * k_scale
            v_cache = pool.get_value_buffer(0)[page : page + _TOKENS].float() * v_scale
            ref = _reference(
                q[prefix_len:],
                k_cache,
                v_cache,
                prefix_len,
                layer.scaling,
                chunk_size,
                cache_dtype,
            )
            return ((out.view_as(ref).float() - ref).norm() / ref.norm()).item()

    def _check_extend(self, **kwargs):
        for cache_dtype in _CACHE_DTYPES:
            for kv_scales in (None, (0.5, 2.0)):
                with self.subTest(cache_dtype=cache_dtype, kv_scales=kv_scales):
                    err = self._extend_error(kv_scales, cache_dtype, **kwargs)
                    self.assertLess(err, _BOUNDS[cache_dtype])

    def test_extend_over_an_fp8_cache_matches_the_dequantized_reference(self):
        """Small logits: this pins the FP8 Q path and the k/v descales."""
        # Measured on SM103: e5m2 0.046 either way (e5m2 keeps 2 mantissa bits).
        # Measured on SM100: e5m2 0.046, e4m3 0.023, either way.
        self._check_extend(logit_scale=0.1)

    def test_local_attention_extend_spans_several_chunks(self):
        """Chunked local attention (use_irope) splits each request into virtual
        batches, one per attention chunk; the per-layer k/v descales must follow
        that batch. Chunks of 128 split both extend chunks (0-199, 200-319)."""
        # Measured on SM103: e5m2 0.035 either way.
        # Measured on SM100: e5m2 0.035, e4m3 0.017, either way.
        self._check_extend(logit_scale=0.1, chunk_size=128)

    def test_extend_with_unit_logits(self):
        """Unit logits at page size 128, the layout SM100 FA4 serves."""
        # Measured on SM103: e5m2 0.044 either way.
        # Measured on SM100: e5m2 0.044, e4m3 0.022, either way.
        self._check_extend()

    def test_extend_with_unit_logits_page_1(self):
        """BUG REGRESSION. At page size 1 this input measured 0.21 error over an
        fp8_e4m3 cache while the kernel let the row max lag (P saturated in its
        FP8 P@V)."""
        # Measured on SM103: e5m2 0.050 either way.
        # Measured on SM100: e5m2 0.045, e4m3 0.023, either way (0.050 and 0.21
        # with the lag).
        self._check_extend(page=1)

    def test_row_max_rising_in_a_later_kv_tile(self):
        """BUG REGRESSION. The SM100 kernel visits KV tiles (128 keys) last to
        first and kept a stale row max when a later tile raised it by up to 4
        log2 units, so P (256 at the row max) passed fp8_e4m3's 448 and the
        output shrank. Key 20 (tile 0) scores 2 log2 units above key 138."""
        from sglang.kernels.ops.attention.flash_attention_v4 import (
            flash_attn_varlen_func,
        )

        for cache_dtype in _CACHE_DTYPES:
            with self.subTest(cache_dtype=cache_dtype):
                torch.manual_seed(0)
                q = torch.zeros(4, 1, _HEAD_DIM, device="cuda")
                k = torch.zeros(2 * 128, 1, _HEAD_DIM, device="cuda")
                q[..., 0], q[..., 1], k[..., 1] = 1.0, 16.0, -16.0
                k[138, 0, :2] = torch.tensor([2.0, 0.0])
                k[20, 0, :2] = torch.tensor([3.0, 0.0])
                q, k, v = (t.to(cache_dtype) for t in (q, k, torch.randn_like(k)))
                scale = 2.0 * math.log(2)
                ends = lambda n: torch.tensor([0, n], device="cuda", dtype=torch.int32)
                out = flash_attn_varlen_func(
                    q,
                    k,
                    v,
                    cu_seqlens_q=ends(4),
                    cu_seqlens_k=ends(256),
                    max_seqlen_q=4,
                    max_seqlen_k=256,
                    softmax_scale=scale,
                    k_descale=torch.ones(1, 1, device="cuda"),
                    v_descale=torch.ones(1, 1, device="cuda"),
                )
                scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) * scale
                ref = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v.float())
                err = ((out.float() - ref).norm() / ref.norm()).item()
                # Measured on SM100: 0.002 for both (e4m3 0.54 with the lag).
                self.assertLess(err, 0.05)

    def test_fp16_embedding_model_without_a_kv_cache_is_accepted(self):
        """The skip-KV-cache embedding prefill attends the batch's 16-bit k/v and
        never reads the FP8 cache, so an FP16 model is fine there."""
        with get_context().override_server_args(
            prefill_only_disable_kv_cache=True,
            is_embedding=True,
            chunked_prefill_size=-1,
            disable_radix_cache=True,
        ):
            backend, _ = _make_backend(model_dtype=torch.float16)
            self.assertTrue(backend.fa_skip_kv_cache)

    def test_mla_over_an_fp8_e4m3_cache_is_accepted(self):
        """Absorbed MLA runs a separate kernel; the FP8 checks above are for the
        dense path."""
        with get_context().override_server_args():
            backend, _ = _make_backend(
                cache_dtype=torch.float8_e4m3fn, attention_arch=AttentionArch.MLA
            )
        self.assertTrue(backend.use_mla)
        self.assertEqual(backend.kv_cache_dtype, torch.float8_e4m3fn)


if __name__ == "__main__":
    unittest.main()
