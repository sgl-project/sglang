"""Unit tests for NPU DSA fused indexer preprocessing and early TP query sharding."""

import contextlib
import types
import unittest
from unittest import mock

import torch

import sglang.srt.layers.attention.dsa.dsa_npu_indexer as npu_indexer
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_npu_indexer import (
    DSANPUIndexerMixin,
    _get_decode_indexer_shard,
    _try_fused_prep_qwk,
    create_npu_hadamard_128,
    prepare_interleaved_hadamard_128,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=4, suite="extra-a-test-npu")


def _ref_apply_rope(
    x: torch.Tensor, pos: torch.Tensor, cos_sin: torch.Tensor, is_neox: bool
) -> torch.Tensor:
    orig_ndim = x.ndim
    if orig_ndim == 2:
        x = x.unsqueeze(1)
    pe = x[..., :64].float()
    nope = x[..., 64:]
    cs = cos_sin.index_select(0, pos.long()).float()
    cos, sin = cs[:, :32].unsqueeze(1), cs[:, 32:].unsqueeze(1)
    if is_neox:
        a, b = pe[..., :32], pe[..., 32:]
        pe_out = torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).to(
            torch.bfloat16
        )
    else:
        a, b = pe[..., 0::2], pe[..., 1::2]
        pe_out = (
            torch.stack([a * cos - b * sin, b * cos + a * sin], dim=-1)
            .flatten(-2)
            .to(torch.bfloat16)
        )
    out = torch.cat([pe_out, nope], dim=-1)
    return out.squeeze(1) if orig_ndim == 2 else out


def _ref_rotary_mul(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """CPU reference for sgl_kernel_npu NeoX rotary_mul on [T, H, 1, D] inputs."""
    xf = x.float()
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    return (xf * cos.float() + rotated * sin.float()).to(x.dtype)


def _ref_dynamic_quant_int8(
    x: torch.Tensor, dst_type: torch.dtype = torch.int8, **kwargs
):
    del dst_type, kwargs
    xf = x.reshape(-1, 128).float()
    absmax = xf.abs().amax(dim=-1)
    scale = torch.where(absmax > 0, absmax / 127.0, torch.ones_like(absmax))
    inv = torch.where(absmax > 0, 127.0 / absmax, torch.zeros_like(absmax))
    scaled = xf * inv.unsqueeze(-1)
    rounded = torch.where(
        scaled >= 0.0,
        torch.floor(scaled + 0.5),
        -torch.floor(-scaled + 0.5),
    )
    q = torch.clamp(rounded, -127, 127).to(torch.int8)
    return q, scale


def _ref_prepare_interleaved_hadamard_128(hadamard: torch.Tensor) -> torch.Tensor:
    perm = torch.cat(
        [
            torch.arange(0, 64, 2, device=hadamard.device),
            torch.arange(1, 64, 2, device=hadamard.device),
            torch.arange(64, 128, device=hadamard.device),
        ]
    )
    return hadamard.to(torch.bfloat16).index_select(0, perm).contiguous()


def _unpermute_interleaved_hadamard(h_prep: torch.Tensor) -> torch.Tensor:
    inv_perm = torch.empty(128, dtype=torch.long, device=h_prep.device)
    inv_perm[0:64:2] = torch.arange(0, 32, device=h_prep.device)
    inv_perm[1:64:2] = torch.arange(32, 64, device=h_prep.device)
    inv_perm[64:128] = torch.arange(64, 128, device=h_prep.device)
    return h_prep.index_select(0, inv_perm)


def _fake_fused_q(
    q_bf16,
    positions,
    cos_sin_cache,
    hadamard,
    *,
    is_neox_style,
    do_quant,
    dst_dtype=torch.int8,
    scale_dtype=torch.float16,
    hadamard_is_prepared=False,
):
    bs, n_heads, _ = q_bf16.shape
    if bs * n_heads == 0:
        out_dt = torch.int8 if do_quant else torch.bfloat16
        return (
            torch.empty((bs, n_heads, 128), dtype=out_dt),
            torch.empty((bs, n_heads), dtype=scale_dtype) if do_quant else None,
        )
    x = q_bf16
    apply_rope = positions is not None and cos_sin_cache is not None
    effective_is_neox = is_neox_style or not apply_rope
    if apply_rope:
        x = _ref_apply_rope(x, positions, cos_sin_cache, effective_is_neox)
    if not do_quant:
        return x, None
    h = (
        _unpermute_interleaved_hadamard(hadamard)
        if (hadamard_is_prepared and not effective_is_neox)
        else hadamard
    )
    x_rot = x @ h.to(torch.bfloat16)
    qi8, sc = _ref_dynamic_quant_int8(x_rot)
    return qi8.view(bs, n_heads, 128), sc.to(scale_dtype).view(bs, n_heads)


def _fake_fused_k(
    k_proj,
    weight,
    bias,
    eps,
    positions,
    cos_sin_cache,
    hadamard,
    *,
    is_rms_norm,
    is_neox_style,
    do_quant,
    dst_dtype=torch.int8,
    scale_dtype=torch.float16,
    hadamard_is_prepared=False,
):
    bs = k_proj.shape[0]
    if bs == 0:
        out_dt = torch.int8 if do_quant else torch.bfloat16
        return (
            torch.empty((0, 1, 128), dtype=out_dt),
            torch.empty((0,), dtype=scale_dtype) if do_quant else None,
        )
    xf = k_proj.float()
    if is_rms_norm:
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        kn = (xf * rstd * weight.float()).to(torch.bfloat16)
    else:
        mean = xf.mean(dim=-1, keepdim=True)
        var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
        kn = ((xf - mean) * torch.rsqrt(var + eps) * weight.float() + bias.float()).to(
            torch.bfloat16
        )
    apply_rope = positions is not None and cos_sin_cache is not None
    effective_is_neox = is_neox_style or not apply_rope
    if apply_rope:
        kn = _ref_apply_rope(kn, positions, cos_sin_cache, effective_is_neox)
    if not do_quant:
        return kn.view(bs, 1, 128), None
    h = (
        _unpermute_interleaved_hadamard(hadamard)
        if (hadamard_is_prepared and not effective_is_neox)
        else hadamard
    )
    k_rot = kn @ h.to(torch.bfloat16)
    ki8, sc = _ref_dynamic_quant_int8(k_rot)
    return ki8.view(bs, 1, 128), sc.to(scale_dtype).view(bs)


class _DummyStream:
    def wait_stream(self, other):
        pass

    def wait_event(self, ev):
        assert ev is not None

    def record_event(self):
        return object()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _LinearTracker:
    def __init__(self, in_dim: int, out_dim: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        self.weight = (torch.randn((out_dim, in_dim), generator=g) * 0.05).to(
            torch.bfloat16
        )
        self.call_rows = []

    def __call__(self, x):
        if isinstance(x, tuple):
            act, dscale = x
            act = (act.float() * dscale.view(-1, 1).float()).to(torch.bfloat16)
        else:
            act = x
        self.call_rows.append(int(act.shape[0]))
        return ((act.float() @ self.weight.float().T).to(torch.bfloat16),)


class _FakeRotaryEmb:
    def __init__(self, is_neox_style: bool):
        self.is_neox_style = is_neox_style
        g = torch.Generator().manual_seed(42)
        self.cos_sin_cache = torch.randn((512, 64), generator=g, dtype=torch.float32)

    def __call__(self, positions, q_pe, k_pe):
        assert positions.shape[0] == q_pe.shape[0] == k_pe.shape[0]
        cs = self.cos_sin_cache.index_select(0, positions.long())
        cos, sin = cs[:, :32].unsqueeze(1), cs[:, 32:].unsqueeze(1)

        def _rot(pe):
            pef = pe.float()
            if self.is_neox_style:
                a, b = pef[..., :32], pef[..., 32:]
                return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).to(
                    torch.bfloat16
                )
            a, b = pef[..., 0::2], pef[..., 1::2]
            return (
                torch.stack([a * cos - b * sin, b * cos + a * sin], dim=-1)
                .flatten(-2)
                .to(torch.bfloat16)
            )

        return _rot(q_pe), _rot(k_pe)


class _Norm128:
    def __init__(self, is_rms: bool):
        g = torch.Generator().manual_seed(77)
        self.weight = (1.0 + 0.1 * torch.randn(128, generator=g)).to(torch.bfloat16)
        self.bias = (
            None
            if is_rms
            else (0.05 * torch.randn(128, generator=g)).to(torch.bfloat16)
        )
        self.variance_epsilon = 1e-5

    def __call__(self, x):
        xf = x.float()
        if self.bias is None:
            rstd = torch.rsqrt(
                xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon
            )
            return (xf * rstd * self.weight.float()).to(torch.bfloat16)
        mean = xf.mean(dim=-1, keepdim=True)
        var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
        return (
            (xf - mean) * torch.rsqrt(var + self.variance_epsilon) * self.weight.float()
            + self.bias.float()
        ).to(torch.bfloat16)


def _build_indexer(rope_mode: str, n_heads: int = 8) -> DSANPUIndexerMixin:
    idx = DSANPUIndexerMixin()
    idx.hidden_size = 64
    idx.n_heads = n_heads
    idx.head_dim = 128
    idx.rope_head_dim = 64 if rope_mode != "skip" else 0
    idx.index_topk = 4
    idx.num_init_tokens = 0
    idx.num_local_tokens = 0
    idx.dsa_enable_prefill_cp = False
    idx.alt_stream = _DummyStream()
    idx.rotary_emb = (
        None
        if rope_mode == "skip"
        else _FakeRotaryEmb(is_neox_style=(rope_mode == "neox"))
    )
    idx.wq_b = _LinearTracker(32, n_heads * 128, seed=11)
    idx.wk = _LinearTracker(64, 128, seed=22)
    idx.weights_proj = _LinearTracker(64, n_heads, seed=33)
    idx.k_norm = _Norm128(is_rms=(rope_mode == "neox"))
    return idx


def _mock_topk_kernel(**kw):
    q = kw["query"].float() * kw["query_dequant_scale"].float().unsqueeze(-1)
    scores = (q.sum(dim=-1) * kw["weights"].float()).sum(dim=-1)
    sparse_count = kw["sparse_count"]
    out = torch.zeros((q.shape[0], 1, sparse_count), dtype=torch.int32)
    prev = 0
    for i, q_end in enumerate(kw["actual_seq_lengths_query"].tolist()):
        kvl = int(kw["actual_seq_lengths_key"][i].item())
        blk = int(kw["block_table"][i, 0].item())
        for r in range(prev, q_end):
            sig = int(torch.round(scores[r] * 10.0).item()) + kvl * 100 + blk * 1000
            out[r, 0] = sig + torch.arange(sparse_count, dtype=torch.int32)
        prev = q_end
    return out


class TestNpuFusedIndexerPrep(CustomTestCase):
    def _make_pool(self, slots: int = 64):
        hadamard = create_npu_hadamard_128(128, device="cpu")
        k_buf = torch.zeros((slots, 1, 128), dtype=torch.int8)
        s_buf = torch.zeros((slots, 1), dtype=torch.float16)
        return types.SimpleNamespace(
            start_layer=0,
            index_k_scale_buffer=s_buf,
            indexer_hadamard_128=hadamard,
            index_k_store_dtype=torch.int8,
            index_k_scale_dtype=torch.float16,
            indexer_quant_mode=npu_indexer.QUANT_MODE_TOKEN_INT8,
            layer_shard_enabled=False,
            get_index_k_buffer=lambda _: k_buf,
            get_index_k_scale_buffer=lambda _: s_buf,
            set_index_k_buffer=lambda _, loc, v, **kw: k_buf.__setitem__(
                loc, v.view(-1, 1, 128)
            ),
            set_index_k_scale_buffer=lambda _, loc, v: s_buf.__setitem__(
                loc, v.view(-1, 1)
            ),
            k_buf=k_buf,
            s_buf=s_buf,
        )

    def _patch_ctx(
        self,
        *,
        fused: bool,
        backend,
        pool,
        ag_fn,
        max_q_rows: int = 32768,
        max_k_rows: int = 8192,
    ):
        dummy_stream = _DummyStream()
        fake_npu = types.SimpleNamespace(
            current_stream=lambda: dummy_stream,
            stream=lambda s: _DummyStream(),
            is_current_stream_capturing=lambda: False,
        )
        return (
            mock.patch.object(torch, "npu", fake_npu, create=True),
            mock.patch.object(torch.Tensor, "record_stream", lambda self, s: None),
            mock.patch.object(npu_indexer, "_HAS_TRITON_FUSED_INDEXER_PREP", True),
            mock.patch.object(
                envs.SGLANG_NPU_FUSED_INDEXER_PREP, "get", return_value=fused
            ),
            mock.patch.object(
                envs.SGLANG_NPU_USE_MULTI_STREAM, "get", return_value=True
            ),
            mock.patch.object(npu_indexer, "MAX_FUSED_K_ROWS", max_k_rows, create=True),
            mock.patch.object(npu_indexer, "MAX_FUSED_Q_ROWS", max_q_rows, create=True),
            mock.patch.object(
                npu_indexer,
                "fused_indexer_q_rope_hadamard_quant",
                _fake_fused_q,
                create=True,
            ),
            mock.patch.object(
                npu_indexer,
                "fused_indexer_k_norm_rope_hadamard_quant",
                _fake_fused_k,
                create=True,
            ),
            mock.patch.object(
                npu_indexer, "dynamic_quant", _ref_dynamic_quant_int8, create=True
            ),
            mock.patch.object(npu_indexer, "rotary_mul", _ref_rotary_mul, create=True),
            mock.patch.object(
                npu_indexer,
                "get_indexer_weight_stream",
                return_value=dummy_stream,
                create=True,
            ),
            mock.patch.object(npu_indexer, "get_attn_backend", return_value=backend),
            mock.patch.object(npu_indexer, "get_token_to_kv_pool", return_value=pool),
            mock.patch.object(
                npu_indexer, "get_dsa_token_shard_plan", return_value=None
            ),
            mock.patch.object(
                torch.ops,
                "npu",
                types.SimpleNamespace(npu_quant_lightning_indexer=_mock_topk_kernel),
                create=True,
            ),
            mock.patch.object(
                npu_indexer, "attn_tp_all_gather_into_tensor", side_effect=ag_fn
            ),
        )

    def test_decode_early_q_shard_and_empty_ranks(self):
        tp_size, num_reqs = 4, 3
        g = torch.Generator().manual_seed(10)
        x = torch.randn((num_reqs, 64), generator=g, dtype=torch.bfloat16)
        q_lora = torch.randn((num_reqs, 32), generator=g, dtype=torch.bfloat16)
        dscale = torch.rand((num_reqs,), generator=g, dtype=torch.float32) + 0.5
        pos = torch.arange(10, 10 + num_reqs, dtype=torch.int64)
        kv_lens = torch.tensor([128, 129, 130], dtype=torch.int32)
        q_ends = torch.tensor([1, 2, 3], dtype=torch.int32)
        table = torch.tensor([[1], [2], [3]], dtype=torch.int32)

        for rope_mode in ("interleave", "neox", "skip"):
            results = {}
            wq_calls = {}
            for fused in (False, True):
                tiles = []
                calls = []
                for rank in range(tp_size):
                    idx = _build_indexer(rope_mode)
                    pool = self._make_pool(16)
                    backend = types.SimpleNamespace(
                        forward_metadata=types.SimpleNamespace(
                            seq_lens=kv_lens,
                            seq_lens_cpu_int=kv_lens,
                            actual_seq_lengths_q=q_ends,
                            block_tables=table,
                        ),
                        use_decode_indexer_request_shard=True,
                        is_draft_worker=False,
                    )
                    batch = types.SimpleNamespace(
                        forward_mode=ForwardMode.DECODE,
                        attn_cp_metadata=None,
                        out_cache_loc=torch.arange(num_reqs, dtype=torch.int64),
                    )
                    holder = {}

                    def _ag(out, loc):
                        holder["tile"] = loc.clone()

                    with contextlib.ExitStack() as stack:
                        stack.enter_context(
                            get_parallel().override(
                                attn_tp_size=tp_size,
                                attn_tp_rank=rank,
                                dcp_enabled=False,
                            )
                        )
                        for p in self._patch_ctx(
                            fused=fused, backend=backend, pool=pool, ag_fn=_ag
                        ):
                            stack.enter_context(p)
                        idx.forward_npu(
                            x.clone(),
                            q_lora.clone(),
                            pos.clone(),
                            batch,
                            0,
                            dynamic_scale=dscale.clone(),
                        )
                    tiles.append(holder["tile"])
                    calls.append(idx.wq_b.call_rows)
                    self.assertTrue(pool.k_buf[:num_reqs].abs().sum().item() > 0)
                results[fused] = torch.cat(tiles, dim=0)[:num_reqs]
                wq_calls[fused] = calls

            self.assertTrue(torch.equal(results[False], results[True]))
            self.assertEqual(wq_calls[False], [[3], [3], [3], [3]])
            # Active ranks project 1 row; empty rank 3 skips wq_b while still writing K!
            self.assertEqual(wq_calls[True], [[1], [1], [1], []])

    def test_prefill_early_q_shard_across_all_rope_styles(self):
        tp_size = 4
        prefix_lens, extend_lens = [32, 16], [5, 2]
        total_real = sum(extend_lens)
        padded = 8
        g = torch.Generator().manual_seed(20)
        x = torch.randn((padded, 64), generator=g, dtype=torch.bfloat16)
        q_lora = torch.randn((padded, 32), generator=g, dtype=torch.bfloat16)
        pos = torch.arange(padded, dtype=torch.int64)
        seq_lens = torch.tensor([37, 18], dtype=torch.int32)
        ext_t = torch.tensor(extend_lens, dtype=torch.int32)
        table = torch.tensor([[1], [2], [3]], dtype=torch.int32)

        for rope_mode in ("interleave", "neox", "skip"):
            results = {}
            wq_calls = {}
            for fused in (False, True):
                tiles = []
                calls = []
                for rank in range(tp_size):
                    idx = _build_indexer(rope_mode)
                    pool = self._make_pool(16)
                    backend = types.SimpleNamespace(
                        forward_metadata=types.SimpleNamespace(
                            seq_lens=seq_lens,
                            seq_lens_cpu_int=seq_lens,
                            actual_seq_lengths_q=None,
                            block_tables=table,
                        ),
                        use_decode_indexer_request_shard=True,
                        is_draft_worker=False,
                    )
                    batch = types.SimpleNamespace(
                        forward_mode=ForwardMode.EXTEND,
                        extend_prefix_lens_cpu=list(prefix_lens),
                        extend_seq_lens_cpu=list(extend_lens),
                        extend_seq_lens=ext_t,
                        input_ids=torch.zeros(padded, dtype=torch.int64),
                        seq_lens=seq_lens,
                        attn_cp_metadata=None,
                        out_cache_loc=torch.arange(padded, dtype=torch.int64),
                    )
                    holder = {}

                    def _ag(out, loc):
                        holder["tile"] = loc.clone()

                    with contextlib.ExitStack() as stack:
                        stack.enter_context(
                            get_parallel().override(
                                attn_tp_size=tp_size,
                                attn_tp_rank=rank,
                                dcp_enabled=False,
                            )
                        )
                        for p in self._patch_ctx(
                            fused=fused, backend=backend, pool=pool, ag_fn=_ag
                        ):
                            stack.enter_context(p)
                        idx.forward_npu(
                            x.clone(), q_lora.clone(), pos.clone(), batch, 0
                        )
                    tiles.append(holder["tile"])
                    calls.append(idx.wq_b.call_rows)
                    if fused and rope_mode == "interleave":
                        self.assertIsNotNone(
                            getattr(pool, "_indexer_hadamard_128_interleaved", None)
                        )
                results[fused] = torch.cat(tiles, dim=0)[:total_real]
                wq_calls[fused] = calls

            self.assertTrue(torch.equal(results[False], results[True]))
            self.assertEqual(wq_calls[True], [[2], [2], [2], [2]])

    def test_get_decode_indexer_shard_gates(self):
        backend = types.SimpleNamespace(
            use_decode_indexer_request_shard=True,
            forward_metadata=types.SimpleNamespace(
                seq_lens=torch.tensor([64, 65], dtype=torch.int32),
                seq_lens_cpu_int=None,
                actual_seq_lengths_q=None,
            ),
        )
        batch = types.SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            ragged_verify_layout=None,
        )
        with get_parallel().override(attn_tp_size=2, attn_tp_rank=1):
            self.assertIsNone(
                _get_decode_indexer_shard(
                    backend,
                    batch,
                    2,
                    torch.device("cpu"),
                    input_on_attn_tp_slices=True,
                )
            )
            shard = _get_decode_indexer_shard(
                backend,
                batch,
                2,
                torch.device("cpu"),
                input_on_attn_tp_slices=False,
            )
            self.assertIsNotNone(shard)
            self.assertEqual(shard.start, 1)
            self.assertEqual(shard.num_real, 1)

    def test_graceful_fallback_when_kernel_wheel_lacks_fused_ops(self):
        self.assertEqual(npu_indexer.MAX_FUSED_Q_ROWS, 32768)
        self.assertEqual(npu_indexer.MAX_FUSED_K_ROWS, 8192)
        idx = _build_indexer("interleave")
        pool = self._make_pool(16)
        h = create_npu_hadamard_128(128, device="cpu")
        self.assertTrue(
            torch.equal(
                prepare_interleaved_hadamard_128(h),
                _ref_prepare_interleaved_hadamard_128(h),
            )
        )
        backend = types.SimpleNamespace(
            use_decode_indexer_request_shard=True,
            forward_metadata=types.SimpleNamespace(
                seq_lens=torch.tensor([32], dtype=torch.int32),
                seq_lens_cpu_int=None,
                actual_seq_lengths_q=torch.tensor([1], dtype=torch.int32),
            ),
        )
        batch = types.SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            ragged_verify_layout=None,
        )
        x = torch.randn((1, 64), dtype=torch.bfloat16)
        q_lora = torch.randn((1, 32), dtype=torch.bfloat16)
        pos = torch.zeros((1,), dtype=torch.int64)
        with (
            mock.patch.object(npu_indexer, "_HAS_TRITON_FUSED_INDEXER_PREP", False),
            mock.patch.object(
                envs.SGLANG_NPU_FUSED_INDEXER_PREP, "get", return_value=True
            ),
            mock.patch.object(npu_indexer, "get_token_to_kv_pool", return_value=pool),
        ):
            self.assertIsNone(
                _try_fused_prep_qwk(
                    idx,
                    x,
                    q_lora,
                    pos,
                    None,
                    batch,
                    None,
                    attn_backend=backend,
                    is_prefill=False,
                    input_on_attn_tp_slices=False,
                    use_fused_lim=False,
                )
            )


if __name__ == "__main__":
    unittest.main()
