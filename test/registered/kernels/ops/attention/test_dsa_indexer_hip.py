"""Kimi-K3.1 ROCm DSA indexer hooks (dsa_indexer_hip) against their plain paths."""

import contextlib
import importlib
import itertools
import sys
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock, patch

import torch

import sglang.srt.layers.attention.dsa.dsa_indexer as dsa_indexer
import sglang.srt.layers.attention.dsa.indexer_prologue_hip as prologue_hip
from sglang.kernels.ops.attention.dsa.fp4_index_hip import (
    fp4_paged_mqa_logits,
    fp4_ragged_mqa_logits,
    gather_fp4_index_k_rows,
    indexer_q_fp4_head_gate,
    stage_fp4_index_k_rows,
    store_fp4_index_k,
)
from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_indexer_hip
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.dcp import layout as dcp_layout
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, published_topology

# backend-specific: AITER's preshuffled index-K, paged-MQA logits and NoPE prologue.
register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

PAGE, HEADS, HEAD_DIM = 64, 32, 128
ROWS = 4096
HIDDEN, Q_LORA = 7168, 1536


def _make_pool() -> DSATokenToKVPool:
    return DSATokenToKVPool(
        size=ROWS,
        page_size=PAGE,
        kv_lora_rank=512,
        dtype=torch.float8_e4m3fn,
        qk_rope_head_dim=64,
        layer_num=1,
        device="cuda",
        index_head_dim=HEAD_DIM,
        enable_memory_saver=False,
        kv_cache_dim=656,
    )


def _make_mla_pool() -> DSATokenToKVPool:
    with published_topology():
        return _make_pool()


class _IndexerStub:
    _store_index_k_cache = Indexer._store_index_k_cache
    _write_index_k_cache = Indexer._write_index_k_cache
    block_size, scale_fmt = 128, "ue8m0"
    fp4_index_k = False


def _store(pool, loc, key) -> torch.Tensor:
    backend = SimpleNamespace(token_to_kv_pool=pool)
    with forward_context(ForwardContext(attn_backend=backend)):
        _IndexerStub()._store_index_k_cache(SimpleNamespace(out_cache_loc=loc), 0, key)
    return pool.get_index_k_with_scale_buffer(0)


@unittest.skipUnless(
    dsa_indexer._use_aiter_preshuffle, "needs SGLANG_USE_AITER=1 and preshuffle"
)
class TestDSAIndexerHip(CustomTestCase):
    @unittest.skipIf(
        is_gfx1250_supported(), "index-K sharding under DCP is gfx950-only"
    )
    def test_dcp_store_keeps_this_ranks_tokens(self):
        """A rank's index-K equals a DCP1 store of only the tokens it owns
        (slot % N == rank) at row slot // N."""
        dcp_size = 8
        gen = torch.Generator(device="cuda").manual_seed(0)
        loc = torch.randperm(ROWS * dcp_size, device="cuda", generator=gen)[:700]
        loc[::50] = -1  # padded tokens write nothing
        key = torch.randn(loc.numel(), HEAD_DIM, device="cuda", generator=gen)
        key = key.bfloat16()
        rank = dcp_size - 1
        with patch.object(dcp_layout, "_dsa_shards_index_k", True):
            with published_topology(tp_size=dcp_size, dcp_size=dcp_size):
                with get_parallel().override(attn_dcp_rank=rank, dcp_rank=rank):
                    got = _store(_make_pool(), loc, key)
            owned = (loc >= 0) & (loc % dcp_size == rank)
            with published_topology():
                ref = _store(_make_pool(), loc[owned] // dcp_size, key[owned])
        self.assertTrue(ref.any(), "no index-K row was stored")
        self.assertTrue(torch.equal(got, ref))


def _exact_linear(x, weight):
    # fp64 accumulation: the bf16 result does not depend on the GEMM's N or blocking
    return (x.double() @ weight.double().t()).bfloat16()


class _Linear(torch.nn.Module):
    """GEMM stand-in, deterministic (AITER's split-K bf16 GEMMs reduce with atomics)
    and N-independent, so a merged [wk | weights_proj] GEMM matches the separate ones."""

    def __init__(self, n: int, k: int, gen: torch.Generator):
        super().__init__()
        self.weight = (
            torch.randn(n, k, device="cuda", generator=gen) * 0.02
        ).bfloat16()
        self.quant_method = SimpleNamespace(
            apply=lambda layer, x: _exact_linear(x, layer.weight)
        )

    def forward(self, x):
        return _exact_linear(x, self.weight), None


def _kimi_k31_indexer() -> Indexer:
    config = SimpleNamespace(
        architectures=["KimiLinearForCausalLM"],
        index_topk=2048,
        index_rope_dim=0,
        index_apply_hadamard=False,
        index_k_norm_eps=1e-5,
        index_bf16_head_gate=True,
    )
    with published_topology():
        indexer = Indexer(
            hidden_size=HIDDEN,
            index_n_heads=HEADS,
            index_head_dim=HEAD_DIM,
            rope_head_dim=64,
            index_topk=2048,
            q_lora_rank=Q_LORA,
            max_position_embeddings=4096,
            rope_theta=10000.0,
            layer_id=0,
            scale_fmt="ue8m0",
            block_size=128,
            config=config,
        ).cuda()
    gen = torch.Generator(device="cuda").manual_seed(1)
    indexer.wq_b = _Linear(HEADS * HEAD_DIM, Q_LORA, gen)
    indexer.wk = _Linear(HEAD_DIM, HIDDEN, gen)
    indexer.weights_proj = _Linear(HEADS, HIDDEN, gen)
    with torch.no_grad():
        indexer.k_norm.weight.copy_(torch.rand(HEAD_DIM, generator=gen, device="cuda"))
        indexer.k_norm.bias.copy_(torch.randn(HEAD_DIM, generator=gen, device="cuda"))
    return indexer


@unittest.skipUnless(
    dsa_indexer._use_aiter and dsa_indexer._is_gfx95_supported,
    "needs SGLANG_USE_AITER=1 on gfx950",
)
class TestNoPEPrologueHip(CustomTestCase):
    def _forward(self, indexer, pool, mode, x, q_lora, loc, rocm_prologue):
        captured = {}

        def capture_topk(forward_batch, layer_id, q_fp8, weights, metadata):
            captured.update(q_fp8=q_fp8.clone(), weights=weights.clone())
            return torch.zeros(q_fp8.shape[0], 1, dtype=torch.int32, device="cuda")

        num_tokens = loc.numel()
        seq_lens = torch.full((num_tokens,), 3000, dtype=torch.int32, device="cuda")
        forward_batch = SimpleNamespace(
            forward_mode=mode,
            out_cache_loc=loc,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens.cpu(),
            attn_cp_metadata=None,
        )
        backend = SimpleNamespace(
            token_to_kv_pool=pool, get_indexer_metadata=lambda *_: object()
        )
        spy = patch.object(
            prologue_hip, "indexer_q_quant_head_gate", wraps=indexer_q_quant_head_gate
        )
        generic = patch.object(indexer, "rocm_nope_prologue", None)
        with forward_context(ForwardContext(attn_backend=backend)), spy as fused:
            with (
                patch.object(indexer, "_get_topk_paged", capture_topk),
                contextlib.nullcontext() if rocm_prologue else generic,
            ):
                indexer.forward_cuda(
                    x, q_lora, torch.arange(num_tokens, device="cuda"), forward_batch, 0
                )
        self.assertEqual(fused.called, rocm_prologue)
        torch.cuda.synchronize()
        return captured

    def test_nope_prologue_matches_generic_path(self):
        """DCP8 target verify with wk / weights_proj merged by prepare_merged_k_gate
        and AITER's 3-tuple input: q_fp8, head weights and this rank's stored
        index-K equal the generic path's."""
        num_tokens, dcp_size = 48, 8
        gen = torch.Generator(device="cuda").manual_seed(2)
        indexer = _kimi_k31_indexer()
        self.assertIsNotNone(indexer.rocm_nope_prologue)
        indexer.prepare_merged_k_gate()
        self.assertIsNotNone(indexer.rocm_nope_prologue.k_gate_weight)
        x = torch.randn(num_tokens, HIDDEN, device="cuda", generator=gen).bfloat16()
        x[1] *= 1e-3
        q_lora = torch.randn(num_tokens, Q_LORA, device="cuda", generator=gen)
        q_lora = q_lora.bfloat16()
        q_lora[0] = 0  # amax floor of every head
        # AITER's fused RMSNorm output; the fp8 half is never read
        x = (x.view(torch.float8_e4m3fn)[:, :HIDDEN], None, x)
        loc = torch.randperm(ROWS * dcp_size, device="cuda", generator=gen)
        loc = loc[:num_tokens]
        self._check_same(indexer, ForwardMode.TARGET_VERIFY, x, q_lora, loc, dcp_size)

    def _check_same(self, indexer, mode, x, q_lora, loc, dcp_size):
        rank = dcp_size - 1
        with patch.object(dcp_layout, "_dsa_shards_index_k", dcp_size > 1):
            with published_topology(tp_size=dcp_size, dcp_size=dcp_size):
                with get_parallel().override(attn_dcp_rank=rank, dcp_rank=rank):
                    generic_pool, prologue_pool = _make_pool(), _make_pool()
                    generic = self._forward(
                        indexer, generic_pool, mode, x, q_lora, loc, False
                    )
                    prologue = self._forward(
                        indexer, prologue_pool, mode, x, q_lora, loc, True
                    )
        q8, generic_q8 = prologue["q_fp8"], generic["q_fp8"]
        self.assertTrue(torch.equal(q8.view(torch.uint8), generic_q8.view(torch.uint8)))
        weights, generic_weights = prologue["weights"], generic["weights"]
        self.assertTrue(
            torch.equal(weights.view(torch.int32), generic_weights.view(torch.int32))
        )
        generic_k = generic_pool.get_index_k_with_scale_buffer(0)
        prologue_k = prologue_pool.get_index_k_with_scale_buffer(0)
        self.assertTrue(generic_k.any(), "no index-K row was stored")
        self.assertTrue(torch.equal(prologue_k, generic_k), "stored index-K differs")


_E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


def _fp4_values(codes: torch.Tensor, exps: torch.Tensor) -> torch.Tensor:
    """Packed e2m1 bytes [..., 64] and ue8m0 exponents [..., 4] -> [..., 128] fp32."""
    lut = torch.tensor(_E2M1, device=codes.device)
    nibbles = torch.stack([codes.long() & 15, codes.long() >> 4], -1).flatten(-2)
    return lut[nibbles] * torch.exp2(exps.float() - 127).repeat_interleave(32, -1)


@unittest.skipUnless(
    dsa_indexer._use_aiter and dsa_indexer._is_gfx95_supported,
    "needs SGLANG_USE_AITER=1 on gfx950",
)
class TestFp4IndexKHip(CustomTestCase):
    def test_decode_and_prefill_logits_read_the_stored_fp4_values(self):
        """AITER's decode (row-group) and prefill logits over keys and queries our FP4
        kernels wrote, the prefill keys gathered and staged back into pages, equal torch
        scores of the same FP4 values: a layout drift on either side breaks them."""
        gen = torch.Generator(device="cuda").manual_seed(0)
        lens = torch.tensor([300, 2500, 1, 1730], dtype=torch.int32)
        batch, next_n = lens.numel(), 5
        pages = (lens + PAGE - 1) // PAGE
        perm = torch.randperm(
            int(pages.sum()) + 3, generator=torch.Generator().manual_seed(0)
        )
        table = torch.zeros(batch, int(pages.max()), dtype=torch.int32)
        for b, first in enumerate(torch.cumsum(pages, 0) - pages):
            table[b, : pages[b]] = perm[first : first + pages[b]].int()
        table, lens_d = table.cuda(), lens.cuda()
        payload = torch.zeros(perm.numel(), PAGE * 64, dtype=torch.uint8, device="cuda")
        scale = torch.zeros(perm.numel(), PAGE * 4, dtype=torch.uint8, device="cuda")

        channel = torch.exp(0.5 * torch.randn(HEAD_DIM, device="cuda", generator=gen))
        keys, locs = [], []
        for b in range(batch):
            rows = torch.arange(int(lens[b]), device="cuda")
            keys.append(
                (
                    torch.randn(rows.numel(), HEAD_DIM, device="cuda", generator=gen)
                    * channel
                ).bfloat16()
            )
            locs.append(table[b, rows // PAGE].long() * PAGE + rows % PAGE)
        key, loc = torch.cat(keys), torch.cat(locs)
        # other DCP ranks' tokens (-1) between this rank's write nothing
        store_fp4_index_k(
            torch.stack([key, torch.randn_like(key)], 1).flatten(0, 1),
            payload,
            scale,
            torch.stack([loc, torch.full_like(loc, -1)], 1).flatten(),
        )
        rows = gather_fp4_index_k_rows(
            payload, scale, table, lens_d, int(lens.sum()), int(lens.max())
        )
        key_fp4 = _fp4_values(rows[:, :64], rows[:, 64:])
        group_err = (key_fp4 - key.float()).view(-1, 4, 32).abs().amax(-1)
        group_amax = key.float().view(-1, 4, 32).abs().amax(-1)
        self.assertTrue(
            bool((group_err <= group_amax / 4 + 1e-6).all()), "keys not FP4-rounded"
        )

        query = torch.randn(
            batch * next_n, HEADS, HEAD_DIM, device="cuda", generator=gen
        ).bfloat16()
        gate = torch.randn(
            batch * next_n, HEADS, device="cuda", generator=gen
        ).bfloat16()
        q, weights = indexer_q_fp4_head_gate(query, gate, HEAD_DIM**-0.5)
        heads = torch.arange(HEADS, device="cuda")
        q_exps = q.scale.view(-1, 4, 16, 4)[:, :, heads % 16, heads // 16].transpose(
            1, 2
        )
        query_fp4 = _fp4_values(q.payload, q_exps)
        ends = (
            (lens[:, None] - next_n + 1 + torch.arange(next_n))
            .clamp_min(1)
            .flatten()
            .cuda()
            .int()
        )
        starts = torch.arange(
            0, batch * next_n + 1, next_n, dtype=torch.int32, device="cuda"
        )
        logits = fp4_paged_mqa_logits(
            q,
            weights.squeeze(-1),
            payload,
            scale,
            table,
            starts,
            ends,
            table.shape[1] * PAGE,
        )
        # prefill reads a bf16 gate and takes the softmax scale as its weight scale
        first = (torch.cumsum(lens, 0) - lens).cuda().int()
        ks = first.repeat_interleave(next_n)
        q_prefill, gate_bf16 = indexer_q_fp4_head_gate(query, gate, 1.0, torch.bfloat16)
        prefill = fp4_ragged_mqa_logits(
            q_prefill,
            gate_bf16.squeeze(-1),
            HEAD_DIM**-0.5,
            stage_fp4_index_k_rows(rows),
            ks,
            ks + ends,
        )
        for r in range(batch * next_n):
            start, end = int(ks[r]), int(ends[r])
            ref = (
                torch.relu(query_fp4[r] @ key_fp4[start : start + end].T) * weights[r]
            ).sum(0)
            tol = dict(rtol=1e-5, atol=1e-5 * float(ref.abs().max()))
            torch.testing.assert_close(logits[r, :end], ref, **tol)
            torch.testing.assert_close(prefill[r, start : start + end], ref, **tol)

    def test_fp4_topk_paged_dcp1_fused_transform_returns_physical_slots(self):
        """On ROCm, fused PAGED top-k through fp4_topk_paged must return physical page_table_1 slots."""
        from types import SimpleNamespace
        from unittest.mock import patch

        from sglang.kernels.ops.attention.dsa import fp4_index_hip
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.dsa import dsa_indexer, dsa_indexer_hip
        from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import (
            DSAIndexerMetadata,
        )
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
            DSATopKBackend,
            TopkTransformMethod,
        )
        from sglang.srt.layers.attention.dsa_backend import DSAMetadata
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.runtime_context import get_parallel

        device = torch.device("cuda")
        q = fp4_index_hip.Fp4IndexQuery(
            payload=torch.zeros(4, 32, 64, dtype=torch.uint8, device=device),
            scale=torch.zeros(4, 4, 64, dtype=torch.uint8, device=device),
        )
        weights = torch.ones(4, 32, 1, dtype=torch.float32, device=device)
        topk, seq_len, n_pages = 2048, 3000, 48
        max_len = n_pages * 64
        block_tables = torch.arange(
            1, 4 * n_pages + 1, dtype=torch.int32, device=device
        ).view(4, n_pages)
        seqlens_exp = torch.full((4,), seq_len, dtype=torch.int32, device=device)
        seqlens_req = torch.full((4,), seq_len, dtype=torch.int32, device=device)
        page_table_1 = (
            torch.arange(10000, 10000 + max_len, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(4, -1)
            .contiguous()
        )
        dsa_meta = DSAMetadata(
            page_size=64,
            cache_seqlens_int32=seqlens_req,
            max_seq_len_q=1,
            max_seq_len_k=max_len,
            cu_seqlens_q=torch.arange(5, dtype=torch.int32, device=device),
            cu_seqlens_k=torch.zeros(1, dtype=torch.int32, device=device),
            page_table_1=page_table_1,
            real_page_table=block_tables,
            dsa_cache_seqlens_int32=seqlens_exp.clamp(max=topk),
            dsa_cu_seqlens_q=torch.arange(5, dtype=torch.int32, device=device),
            dsa_cu_seqlens_k=torch.zeros(5, dtype=torch.int32, device=device),
            dsa_extend_seq_lens_list=[1, 1, 1, 1],
            dsa_seqlens_expanded=seqlens_exp,
            topk_indices_offset=None,
        )
        meta = DSAIndexerMetadata(
            attn_metadata=dsa_meta,
            topk_transform_method=TopkTransformMethod.PAGED,
            topk_backend=DSATopKBackend.SGL_KERNEL,
            force_unfused_topk=False,
        )
        pool = SimpleNamespace(
            index_page_size=64,
            get_index_k_fp4_buffers=lambda lid: (
                torch.zeros(1, device=device),
                torch.zeros(1, device=device),
            ),
        )
        indexer = SimpleNamespace(
            index_topk=topk,
            _mask_init_and_local_tokens=lambda logits, lengths: (
                dsa_indexer.Indexer._mask_init_and_local_tokens(
                    SimpleNamespace(num_init_tokens=1, num_local_tokens=0),
                    logits,
                    lengths,
                )
            ),
        )
        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)

        def fake_logits(q_in, w_in, pay, sc, tables, starts, row_ends, max_len):
            return torch.arange(max_len, dtype=torch.float32, device=device).repeat(
                q_in.shape[0], 1
            )

        with (
            forward_context(
                ForwardContext(attn_backend=SimpleNamespace(token_to_kv_pool=pool))
            ),
            get_parallel().override(attn_dcp_size=1),
            envs.SGLANG_OPT_USE_TOPK_V2.override(False),
            patch.object(
                fp4_index_hip, "fp4_paged_mqa_logits", side_effect=fake_logits
            ),
        ):
            out = dsa_indexer_hip.fp4_topk_paged(indexer, fb, 0, q, weights, meta)
        expected_set = {10000} | set(
            range(10000 + seq_len - (topk - 1), 10000 + seq_len)
        )
        for row in out.cpu().tolist():
            self.assertEqual(set(row), expected_set)


class TestPrefillLogitsKernelChoiceHip(CustomTestCase):
    """On gfx950, SGLANG_USE_GLUON_DSA_PREFILL_LOGITS unset calls FlyDSL, or Triton if FlyDSL is missing;
    enabled (=1), it calls aiter's Triton fp8_mqa_logits."""

    def _logits(self, q, kv, scale, weights, ks, ke, *, use_gluon: Optional[bool]):
        # Patch the sys.modules entry, which production's from-import reads;
        # a dotted import can return a stale attribute once the legacy alias loaded.
        triton_mod = importlib.import_module(
            "aiter.ops.triton.attention.fp8_mqa_logits"
        )

        spies = {"triton": Mock(wraps=triton_mod.fp8_mqa_logits)}
        patches = [
            patch.object(
                target=triton_mod, attribute="fp8_mqa_logits", new=spies["triton"]
            )
        ]
        try:
            # The same probe as production: a missing export falls back to Triton.
            from aiter.ops.flydsl import flydsl_fp8_mqa_logits
        except ImportError:
            pass
        else:
            import aiter.ops.flydsl as flydsl_mod

            spies["flydsl"] = Mock(wraps=flydsl_fp8_mqa_logits)
            patches.append(
                patch.object(
                    target=flydsl_mod,
                    attribute="flydsl_fp8_mqa_logits",
                    new=spies["flydsl"],
                )
            )
        dsa_indexer_hip._prefill_mqa_logits_fn.cache_clear()
        try:
            with contextlib.ExitStack() as stack:
                for p in patches:
                    stack.enter_context(p)
                flag = envs.SGLANG_USE_GLUON_DSA_PREFILL_LOGITS
                stack.enter_context(flag.override(bool(use_gluon)))
                if use_gluon is None:
                    # Unset inside the override, which restores the caller's value.
                    flag.clear()
                indexer = SimpleNamespace(fp4_index_k=False)
                out = dsa_indexer_hip.ragged_mqa_logits(
                    indexer=indexer,
                    q=q,
                    weights=weights,
                    kv_fp8=(kv, scale),
                    ks=ks,
                    ke=ke,
                )
        finally:
            dsa_indexer_hip._prefill_mqa_logits_fn.cache_clear()
        called = [name for name, spy in spies.items() if spy.call_count]
        self.assertEqual(first=len(called), second=1, msg=called)
        return called[0], "flydsl" in spies, out

    def test_gluon_kernel_matches_flydsl_on_a_tail_block(self):
        """For rows % 4 != 0, the opt-in backend must match FlyDSL on valid logits."""
        if not dsa_indexer_hip._is_gfx95:
            self.skipTest("gfx950 picks between the two kernels")
        torch.manual_seed(0)
        rows, seq_kv, heads, dim = 23, 4096, HEADS, HEAD_DIM
        kv = torch.randn(seq_kv, dim, device="cuda")
        scale = (kv.abs().amax(dim=1) / 448.0).clamp(min=1e-4)
        kv_fp8 = (kv / scale[:, None]).to(torch.float8_e4m3fn)
        q = torch.randn(rows, heads, dim, device="cuda").to(torch.float8_e4m3fn)
        weights = torch.randn(rows, heads, device="cuda")
        # Every row's window starts far from column 0, as for a later request.
        ks = torch.full(size=(rows,), fill_value=3000, dtype=torch.int32, device="cuda")
        ke = 3500 + torch.arange(rows, dtype=torch.int32, device="cuda")
        inputs = dict(q=q, kv=kv_fp8, scale=scale, weights=weights, ks=ks, ke=ke)
        fly_kernel, has_flydsl, fly = self._logits(**inputs, use_gluon=None)
        tri_kernel, _, tri = self._logits(**inputs, use_gluon=True)
        self.assertEqual(first=fly_kernel, second="flydsl" if has_flydsl else "triton")
        self.assertEqual(first=tri_kernel, second="triton")
        col = torch.arange(seq_kv, device="cuda")
        window = (col >= ks[:, None]) & (col < ke[:, None])
        if has_flydsl:
            torch.testing.assert_close(
                actual=tri[window], expected=fly[window], rtol=1e-5, atol=1e-3
            )
        else:
            k_deq = kv_fp8.float() * scale[:, None]
            scores = torch.einsum("rhd,kd->rhk", q.float(), k_deq)
            ref = (torch.relu(scores) * weights[:, :, None]).sum(dim=1)
            torch.testing.assert_close(
                actual=tri[window], expected=ref[window], rtol=1e-3, atol=1e-2
            )


class TestDsaDecodeFusionsGfx950(CustomTestCase):
    """Parity and edge-case contracts for gfx950 DSA decode kernels."""

    def setUp(self):
        if not dsa_indexer_hip._is_gfx95:
            self.skipTest("gfx950-only DSA decode kernels")

    def test_fp4_front_prenorm_matches_unfused_bit_exact(self):
        """The fused front writes the unfused sequence's bytes, and declines
        non-contiguous page buffers."""
        from sglang.kernels.ops.attention.dsa import fp4_index_hip

        torch.manual_seed(0)
        device = torch.device("cuda")
        kn = dsa_indexer_hip.Fp32LayerNormHip(128, dtype=torch.float32, eps=1e-6).to(
            device
        )
        with torch.no_grad():
            kn.weight.normal_(1.0, 0.2)
            kn.bias.normal_(0.0, 0.2)

        for q_tokens, k_tokens, canceling in (
            (16, 16, False),
            (16, 16, True),
            (288, 288, True),
            (1, 4, False),
            (0, 3, False),
        ):
            key = torch.randn(k_tokens, 128, dtype=torch.bfloat16, device=device) * 3.0
            if canceling:
                from sglang.kernels.ops.attention.fla.layernorm_gated import (
                    calc_rows_per_block,
                )

                if calc_rows_per_block(k_tokens, device) != 1:
                    continue
                # Catastrophic FP32 cancellation (+/-2^24) pins down single-row reduction order.
                key = torch.randint(-8, 9, (k_tokens, 128), device=device).bfloat16()
                key[:, 0] = 0
                key[:, 1:25] = 2**24
                key[:, 25:49] = -(2**24)
                perm = torch.rand(k_tokens, 127, device=device).argsort(dim=1)
                key[:, 1:] = key[:, 1:].gather(1, perm)
                with torch.no_grad():
                    kn.weight.zero_()
                    kn.weight[0] = 2**24
                    kn.bias[1] = 4
            query = (
                torch.randn(q_tokens, 32, 128, dtype=torch.bfloat16, device=device)
                * 2.0
            )
            gate = torch.randn(q_tokens, 32, dtype=torch.bfloat16, device=device)
            loc = torch.arange(k_tokens, dtype=torch.int64, device=device)
            if k_tokens > 3:
                loc[1::3] = -1

            pages = max(2, (k_tokens + 63) // 64)
            p_ref = torch.full((pages, 4096), 0x5A, dtype=torch.uint8, device=device)
            s_ref = torch.full((pages, 256), 0x3C, dtype=torch.uint8, device=device)
            p_got, s_got = p_ref.clone(), s_ref.clone()

            fp4_index_hip.store_fp4_index_k(
                kn(key), p_ref, s_ref, torch.where(loc > 0, loc, -1)
            )
            q_ref, w_ref = fp4_index_hip.indexer_q_fp4_head_gate(query, gate, 128**-0.5)
            q_got, w_got = fp4_index_hip.indexer_fp4_front_prenorm(
                key=key,
                norm_weight=kn.weight,
                norm_bias=kn.bias,
                norm_eps=kn.variance_epsilon,
                k_payload=p_got,
                k_scale=s_got,
                loc=loc,
                query=query,
                gate=gate,
                softmax_scale=128**-0.5,
            )
            self.assertTrue(
                torch.equal(p_ref, p_got),
                msg=f"k_payload mismatch q={q_tokens},k={k_tokens},canceling={canceling}",
            )
            self.assertTrue(
                torch.equal(s_ref, s_got),
                msg=f"k_scale mismatch q={q_tokens},k={k_tokens},canceling={canceling}",
            )
            self.assertTrue(torch.equal(q_ref.payload, q_got.payload))
            self.assertTrue(torch.equal(q_ref.scale, q_got.scale))
            self.assertTrue(torch.equal(w_ref, w_got))

        # Non-contiguous (padded) page views must be rejected rather than corrupting page 0.
        key = torch.randn(2, 128, dtype=torch.bfloat16, device=device)
        query = torch.randn(2, 32, 128, dtype=torch.bfloat16, device=device)
        gate = torch.randn(2, 32, dtype=torch.bfloat16, device=device)
        loc = torch.tensor([0, 64], dtype=torch.int64, device=device)
        p_padded = torch.empty((2, 4160), dtype=torch.uint8, device=device)[:, :4096]
        s_dense = torch.empty((2, 256), dtype=torch.uint8, device=device)
        with self.assertRaises(AssertionError):
            fp4_index_hip.indexer_fp4_front_prenorm(
                key=key,
                norm_weight=kn.weight,
                norm_bias=kn.bias,
                norm_eps=kn.variance_epsilon,
                k_payload=p_padded,
                k_scale=s_dense,
                loc=loc,
                query=query,
                gate=gate,
                softmax_scale=128**-0.5,
            )

    def test_fp4_front_stores_mla_rows_as_the_pool_write(self):
        """Index and MLA stores independently honor ownership; both skip reserved slot 0."""
        from sglang.kernels.ops.attention.dsa import fp4_index_hip
        from sglang.kernels.ops.kvcache.mla_buffer import (
            Fp8DsMlaRows,
            set_mla_kv_buffer_fp8_ds_mla_triton,
        )

        torch.manual_seed(1)
        device = torch.device("cuda")
        kn = dsa_indexer_hip.Fp32LayerNormHip(128, dtype=torch.float32, eps=1e-6).to(
            device
        )
        for tokens, index_world, mla_world, rank, scale_ue8m0 in (
            (8, 1, 1, 0, True),
            (16, 1, 1, 0, False),
            (24, 1, 1, 0, True),
            (32, 1, 1, 0, False),
            (1, 1, 1, 0, True),
            (96, 8, 8, 0, False),
            (288, 8, 8, 7, True),
            (96, 8, 1, 3, True),
            (96, 1, 8, 3, False),
        ):
            key, gate = torch.randn(
                tokens, 160, dtype=torch.bfloat16, device=device
            ).split((128, 32), dim=-1)
            query = torch.randn(tokens, 32, 128, dtype=torch.bfloat16, device=device)
            latent = (torch.randn(tokens, 576, device=device) * 4).bfloat16()
            latent[-1, :128] = 0
            rows = Fp8DsMlaRows(
                k_nope=latent[:, :512].contiguous(), k_rope=latent[:, 512:]
            )
            loc = torch.randperm(tokens, device=device)
            loc[loc == 1] = -1
            pages = (tokens + 63) // 64
            p_ref = torch.full((pages, 4096), 0x5A, dtype=torch.uint8, device=device)
            s_ref = torch.full((pages, 256), 0x3C, dtype=torch.uint8, device=device)
            kv_ref = torch.randint(
                0, 256, (tokens, 1, 656), dtype=torch.uint8, device=device
            )
            p_got, s_got, kv_got = p_ref.clone(), s_ref.clone(), kv_ref.clone()
            indexer = SimpleNamespace(
                k_norm=kn, n_heads=32, head_dim=128, softmax_scale=128**-0.5
            )

            index_rank = rank % index_world
            mla_rank = rank % mla_world
            local_loc = torch.where(
                (loc > 0) & (loc % index_world == index_rank), loc // index_world, -1
            )
            fp4_index_hip.store_fp4_index_k(kn(key), p_ref, s_ref, local_loc)
            q_ref, w_ref = fp4_index_hip.indexer_q_fp4_head_gate(
                query, gate, indexer.softmax_scale
            )
            set_mla_kv_buffer_fp8_ds_mla_triton(
                kv_ref,
                loc,
                rows.k_nope,
                rows.k_rope,
                scale_ue8m0=scale_ue8m0,
                dcp_world_size=mla_world,
                dcp_rank=mla_rank,
            )
            pool = _make_mla_pool()
            pool.kv_scale_ue8m0 = scale_ue8m0
            pool.dcp_replicated = index_world > mla_world
            pool.get_key_buffer = lambda layer_id: kv_got
            pool.size, pool.page_size = kv_got.shape[0] - 1, 1
            pool.get_index_k_fp4_buffers = lambda layer_id: (p_got, s_got)
            backend = SimpleNamespace(token_to_kv_pool=pool)
            with (
                forward_context(ForwardContext(attn_backend=backend)),
                get_parallel().override(
                    attn_dcp_size=max(index_world, mla_world), attn_dcp_rank=rank
                ),
                patch.object(
                    dsa_indexer, "dsa_shards_index_k", return_value=index_world > 1
                ),
            ):
                q_got, w_got = dsa_indexer_hip.fp4_index_front_prenorm(
                    indexer,
                    SimpleNamespace(out_cache_loc=loc),
                    0,
                    key,
                    query,
                    gate,
                    rows,
                )

            self.assertTrue(rows.stored)
            self.assertTrue(torch.equal(kv_ref, kv_got), msg=f"MLA rows, T={tokens}")
            self.assertTrue(torch.equal(p_ref, p_got) and torch.equal(s_ref, s_got))
            self.assertTrue(torch.equal(q_ref.payload, q_got.payload))
            self.assertTrue(torch.equal(q_ref.scale, q_got.scale))
            self.assertTrue(
                torch.equal(w_ref.view(torch.uint8), w_got.view(torch.uint8))
            )

    def test_native_fp4_codes_match_software_rne(self):
        """Hardware conversion must preserve RNE ties, unsigned zero codes and NaNs."""
        from sglang.kernels.ops.quantization.fp4_indexer_quant import (
            quantize_fp4_indexer_tensor,
        )

        ties = torch.tensor(
            [0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6],
            device="cuda",
            dtype=torch.bfloat16,
        )
        query = torch.cat([ties, -ties]).repeat(8)[:128].repeat(1, 16, 1)
        query[0, 0, :32] = torch.nan
        packed, scales = quantize_fp4_indexer_tensor(query, rne=True)
        result, _ = indexer_q_fp4_head_gate(query, query[..., 0].contiguous(), 1.0)
        self.assertTrue(
            torch.equal(
                result.payload, packed.view(torch.uint8).view_as(result.payload)
            )
        )
        self.assertTrue(
            torch.equal(
                result.scale[:, 0, :, :, 0].transpose(1, 2),
                scales.view(torch.uint8).view(1, 16, 4),
            )
        )

    def test_native_fp4_pack_matches_the_rne_reference_on_every_finite_bf16(self):
        """Every finite BF16 bit pattern, in groups of mixed and of similar
        magnitude so the UE8M0 scales span the range, at 16..64 heads."""
        from sglang.kernels.ops.quantization.fp4_indexer_quant import (
            quantize_fp4_indexer_tensor,
        )

        bits = torch.arange(-32768, 32768, dtype=torch.int32, device="cuda")
        values = bits.to(torch.int16).view(torch.bfloat16)
        values = values[values.isfinite()]
        g = torch.Generator(device="cuda").manual_seed(0)
        orders = (
            values[torch.randperm(values.numel(), device="cuda", generator=g)],
            values[values.float().abs().argsort(stable=True)],
        )
        for v, heads in itertools.product(orders, (16, 32, 48, 64)):
            tokens = -(-v.numel() // (heads * 128))
            q = torch.cat([v, v])[: tokens * heads * 128].view(tokens, heads, 128)
            packed, scales = quantize_fp4_indexer_tensor(q, rne=True)
            result, _ = indexer_q_fp4_head_gate(q, q[..., 0].contiguous(), 1.0)
            self.assertTrue(
                torch.equal(
                    result.payload, packed.view(torch.uint8).view_as(result.payload)
                )
            )
            ref = scales.view(torch.uint8).view(tokens, heads // 16, 16, 4)
            got = result.scale[:, 0].permute(0, 3, 2, 1)
            self.assertTrue(torch.equal(got[:, : heads // 16], ref))
            self.assertEqual(int(got[:, heads // 16 :].count_nonzero()), 0)

    def test_hip_graph_capture_and_replay_parity(self):
        """The fused FP4 front must capture cleanly into a HIP graph and match eager
        outputs after mutating input buffers in place across replays."""
        from sglang.kernels.ops.attention.dsa import fp4_index_hip

        torch.manual_seed(7)
        device = torch.device("cuda")
        tokens = 8
        kn = dsa_indexer_hip.Fp32LayerNormHip(128, dtype=torch.float32, eps=1e-6).to(
            device
        )
        key = torch.randn(tokens, 128, dtype=torch.bfloat16, device=device)
        query = torch.randn(tokens, 32, 128, dtype=torch.bfloat16, device=device)
        idx_gate = torch.randn(tokens, 32, dtype=torch.bfloat16, device=device)
        loc = torch.arange(tokens, dtype=torch.int64, device=device)
        k_pay = torch.zeros((2, 4096), dtype=torch.uint8, device=device)
        k_scl = torch.zeros((2, 256), dtype=torch.uint8, device=device)

        # Warmup before capture
        fp4_index_hip.indexer_fp4_front_prenorm(
            key=key,
            norm_weight=kn.weight,
            norm_bias=kn.bias,
            norm_eps=kn.variance_epsilon,
            k_payload=k_pay,
            k_scale=k_scl,
            loc=loc,
            query=query,
            gate=idx_gate,
            softmax_scale=128**-0.5,
        )
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            q_cap, w_cap = fp4_index_hip.indexer_fp4_front_prenorm(
                key=key,
                norm_weight=kn.weight,
                norm_bias=kn.bias,
                norm_eps=kn.variance_epsilon,
                k_payload=k_pay,
                k_scale=k_scl,
                loc=loc,
                query=query,
                gate=idx_gate,
                softmax_scale=128**-0.5,
            )

        # Mutate inputs in place and replay on fresh slots.
        key.normal_(0.0, 2.0)
        query.normal_(0.0, 1.5)
        idx_gate.normal_(0.0, 1.0)
        loc.copy_(torch.arange(64, 64 + tokens, dtype=torch.int64, device=device))
        k_pay.zero_()
        k_scl.zero_()
        graph.replay()
        torch.cuda.synchronize()

        k_pay_ref = torch.zeros_like(k_pay)
        k_scl_ref = torch.zeros_like(k_scl)
        fp4_index_hip.store_fp4_index_k(kn(key), k_pay_ref, k_scl_ref, loc)
        q_ref, w_ref = fp4_index_hip.indexer_q_fp4_head_gate(query, idx_gate, 128**-0.5)

        self.assertTrue(torch.equal(k_pay, k_pay_ref))
        self.assertTrue(torch.equal(k_scl, k_scl_ref))
        self.assertTrue(torch.equal(q_cap.payload, q_ref.payload))
        self.assertTrue(torch.equal(q_cap.scale, q_ref.scale))
        self.assertTrue(torch.equal(w_cap, w_ref))

    def test_unfused_index_k_store_skips_repeated_padding_slots(self):
        """Repeated padding never writes row 0; rank 1's positive slot still does."""
        from sglang.kernels.ops.attention.dsa import fp4_index_hip

        torch.manual_seed(9)
        device = torch.device("cuda")
        for world, rank, global_loc in (
            (1, 0, [0, 0, 0, 3, 5, 0, 70]),
            (2, 0, [0, 0, 2, 4, 0, 9, 130]),
            (2, 1, [0, 0, 1, 3, 0, 8, 131]),
        ):
            loc = torch.tensor(global_loc, dtype=torch.int64, device=device)
            key = torch.randn(loc.numel(), 128, device=device).bfloat16()
            got_p = torch.full((4, 4096), 0x5A, dtype=torch.uint8, device=device)
            got_s = torch.full((4, 256), 0x3C, dtype=torch.uint8, device=device)
            ref_p, ref_s = got_p.clone(), got_s.clone()
            pool = SimpleNamespace(
                get_index_k_fp4_buffers=lambda layer_id: (got_p, got_s)
            )
            batch = SimpleNamespace(out_cache_loc=loc)
            with patch.object(
                dsa_indexer_hip,
                "_dcp_local_store_loc",
                dsa_indexer_hip._PerForwardMemo(),
            ):
                dsa_indexer_hip.store_fp4_index_k(batch, pool, 0, key, world, rank)
            owned = (loc > 0) & (loc % world == rank)
            fp4_index_hip.store_fp4_index_k(
                key, ref_p, ref_s, torch.where(owned, loc // world, -1)
            )
            torch.cuda.synchronize()
            case = f"world={world}"
            self.assertTrue(torch.equal(got_p, ref_p), case)
            self.assertTrue(torch.equal(got_s, ref_s), case)

    @unittest.skipUnless(dsa_indexer._use_aiter, "needs SGLANG_USE_AITER=1")
    def test_indexer_forward_hands_mla_rows_to_the_fused_front(self):
        """Indexer.forward_cuda hands the MLA rows to the fused front; a pool it
        cannot serve leaves them unstored for the backend."""
        from sglang.kernels.ops.attention.dsa import fp4_index_hip
        from sglang.kernels.ops.kvcache.mla_buffer import (
            Fp8DsMlaRows,
            set_mla_kv_buffer_fp8_ds_mla_triton,
        )
        from sglang.srt.layers.attention.dsa.indexer_prologue_hip import (
            RocmNoPEPrologue,
        )

        torch.manual_seed(5)
        device = torch.device("cuda")
        tokens = 16
        for world, rank, index_page_size, fused in (
            (1, 0, 64, True),
            (8, 3, 64, True),
            (1, 0, 128, False),
        ):
            indexer = _kimi_k31_indexer()
            indexer.fp4_index_k = True
            indexer.rocm_nope_prologue = RocmNoPEPrologue(fp4_index_k=True)
            indexer.k_norm = dsa_indexer_hip.Fp32LayerNormHip(
                128, dtype=torch.float32, eps=1e-6
            ).to(device)
            with torch.no_grad():
                indexer.k_norm.weight.uniform_(0.5, 1.5)
                indexer.k_norm.bias.normal_()
            x = torch.randn(tokens, HIDDEN, device=device).bfloat16()
            q_lora = torch.randn(tokens, Q_LORA, device=device).bfloat16()
            latent = (torch.randn(tokens, 576, device=device) * 4).bfloat16()
            rows = Fp8DsMlaRows(
                k_nope=latent[:, :512].contiguous(), k_rope=latent[:, 512:]
            )
            # Slot 8 + rank is this rank's; 9 + rank is another rank's under DCP8.
            picked = [8 + rank, 9 + rank]
            rest = torch.randperm(4 * tokens - 1).add(1).tolist()
            loc = torch.tensor(
                picked + [slot for slot in rest if slot not in picked][: tokens - 2],
                device=device,
            )
            pages = 4 * tokens // world // 64 + 1
            p_got = torch.full((pages, 4096), 0x5A, dtype=torch.uint8, device=device)
            s_got = torch.full((pages, 256), 0x3C, dtype=torch.uint8, device=device)
            kv_got = torch.full(
                (4 * tokens // world + 1, 1, 656),
                0x77,
                dtype=torch.uint8,
                device=device,
            )
            p_ref, s_ref, kv_ref = p_got.clone(), s_got.clone(), kv_got.clone()
            pool = _make_mla_pool()
            pool.kv_scale_ue8m0 = True
            pool.dcp_replicated = False
            pool.index_page_size = index_page_size
            pool.get_key_buffer = lambda layer_id: kv_got
            pool.size, pool.page_size = kv_got.shape[0] - 1, 1
            pool.get_index_k_fp4_buffers = lambda layer_id: (p_got, s_got)
            forward_batch = SimpleNamespace(
                forward_mode=ForwardMode.TARGET_VERIFY,
                out_cache_loc=loc,
                seq_lens=torch.full((tokens,), 3000, dtype=torch.int32, device=device),
                attn_cp_metadata=None,
            )
            backend = SimpleNamespace(
                token_to_kv_pool=pool, get_indexer_metadata=lambda *_: object()
            )
            captured = {}

            def capture_topk(fb, layer_id, q_fp4, weights, metadata):
                captured.update(q=q_fp4, w=weights)
                return torch.zeros(tokens, 1, dtype=torch.int32, device=device)

            with (
                forward_context(ForwardContext(attn_backend=backend)),
                get_parallel().override(attn_dcp_size=world, attn_dcp_rank=rank),
                patch.object(dsa_indexer, "dsa_shards_index_k", return_value=world > 1),
                patch.object(indexer, "_get_topk_paged", capture_topk),
            ):
                indexer.forward_cuda(
                    x,
                    q_lora,
                    torch.arange(tokens, device=device),
                    forward_batch,
                    0,
                    mla_rows=rows,
                )
            torch.cuda.synchronize()

            case = f"world={world}, page={index_page_size}"
            self.assertEqual(rows.stored, fused, case)
            key = indexer.wk(x)[0]
            gate = indexer.weights_proj(x)[0]
            query = indexer.wq_b(q_lora)[0].view(-1, HEADS, HEAD_DIM)
            owned = (loc > 0) & (loc % world == rank)
            fp4_index_hip.store_fp4_index_k(
                indexer.k_norm(key), p_ref, s_ref, torch.where(owned, loc // world, -1)
            )
            q_ref, w_ref = fp4_index_hip.indexer_q_fp4_head_gate(
                query, gate, indexer.softmax_scale
            )
            if fused:
                set_mla_kv_buffer_fp8_ds_mla_triton(
                    kv_ref,
                    loc,
                    rows.k_nope,
                    rows.k_rope,
                    scale_ue8m0=True,
                    dcp_world_size=world,
                    dcp_rank=rank,
                )
            self.assertTrue(torch.equal(kv_got, kv_ref), msg=f"KV bytes, {case}")
            self.assertEqual(bool((kv_got != 0x77).any()), fused, case)
            self.assertTrue(torch.equal(p_got, p_ref), msg=case)
            self.assertTrue(torch.equal(s_got, s_ref), msg=case)
            self.assertTrue(torch.equal(captured["q"].payload, q_ref.payload), msg=case)
            self.assertTrue(torch.equal(captured["w"], w_ref), msg=case)

    def test_hip_graph_replay_stores_index_and_mla_rows_as_the_unfused_writes(self):
        """A HIP graph of the production front, MLA rows included, replayed on new
        rows, new slots and padding, leaves both caches as the unfused writes do:
        store_fp4_index_k, then quantize_k_cache_separate and the pool's scatter."""
        from sglang.kernels.ops.attention.dsa import fp4_index_hip
        from sglang.kernels.ops.kvcache.mla_buffer import (
            Fp8DsMlaRows,
            set_mla_kv_buffer_dcp_sharded_triton,
            set_mla_kv_buffer_triton,
        )
        from sglang.kernels.ops.quantization.dsa_quant_k_cache import (
            quantize_k_cache_separate,
        )

        torch.manual_seed(11)
        device = torch.device("cuda")
        kn = dsa_indexer_hip.Fp32LayerNormHip(128, dtype=torch.float32, eps=1e-6).to(
            device
        )
        indexer = SimpleNamespace(
            k_norm=kn, n_heads=32, head_dim=128, softmax_scale=128**-0.5
        )
        for tokens, world, rank, scale_ue8m0 in (
            (8, 1, 0, True),
            (96, 8, 3, False),
        ):
            slots = 4 * tokens
            key = torch.randn(tokens, 128, dtype=torch.bfloat16, device=device)
            query = torch.randn(tokens, 32, 128, dtype=torch.bfloat16, device=device)
            gate = torch.randn(tokens, 32, dtype=torch.bfloat16, device=device)
            rows = Fp8DsMlaRows(
                k_nope=torch.randn(tokens, 512, dtype=torch.bfloat16, device=device),
                k_rope=torch.randn(tokens, 64, dtype=torch.bfloat16, device=device),
            )
            loc = torch.arange(1, tokens + 1, dtype=torch.int64, device=device)
            pages = slots // world // 64 + 1
            k_pay = torch.zeros((pages, 4096), dtype=torch.uint8, device=device)
            k_scl = torch.zeros((pages, 256), dtype=torch.uint8, device=device)
            kv = torch.zeros(
                (slots // world + 1, 1, 656), dtype=torch.uint8, device=device
            )
            pool = _make_mla_pool()
            pool.kv_scale_ue8m0 = scale_ue8m0
            pool.dcp_replicated = False
            pool.get_key_buffer = lambda layer_id: kv
            pool.size, pool.page_size = kv.shape[0] - 1, 1
            pool.get_index_k_fp4_buffers = lambda layer_id: (k_pay, k_scl)

            def front():
                return dsa_indexer_hip.fp4_index_front_prenorm(
                    indexer,
                    SimpleNamespace(out_cache_loc=loc),
                    0,
                    key,
                    query,
                    gate,
                    rows,
                )

            with (
                forward_context(
                    ForwardContext(attn_backend=SimpleNamespace(token_to_kv_pool=pool))
                ),
                get_parallel().override(attn_dcp_size=world, attn_dcp_rank=rank),
                patch.object(dsa_indexer, "dsa_shards_index_k", return_value=world > 1),
            ):
                front()
                torch.cuda.synchronize()
                rows.stored = False
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    q_cap, w_cap = front()
                self.assertTrue(rows.stored, "the pool's own write must be skipped")

                for replay in range(2):
                    key.normal_(0.0, 2.0)
                    query.normal_(0.0, 1.5)
                    gate.normal_()
                    rows.k_nope.normal_(0.0, 4.0)
                    rows.k_rope.normal_()
                    picked = [8 + rank, 9 + rank]
                    shuffled = torch.randperm(slots - 1).add(1).tolist()
                    remaining = [slot for slot in shuffled if slot not in picked]
                    loc.copy_(
                        torch.tensor(
                            remaining[:2] + picked + remaining[2 : tokens - 2],
                            device=device,
                        )
                    )
                    loc[replay::5] = 0
                    k_pay.fill_(0x5A)
                    k_scl.fill_(0x3C)
                    kv.fill_(0x77)
                    graph.replay()
                    torch.cuda.synchronize()

                    pay_ref, scl_ref, kv_ref = (
                        torch.full_like(k_pay, 0x5A),
                        torch.full_like(k_scl, 0x3C),
                        torch.full_like(kv, 0x77),
                    )
                    owned = (loc > 0) & (loc % world == rank)
                    fp4_index_hip.store_fp4_index_k(
                        kn(key), pay_ref, scl_ref, torch.where(owned, loc // world, -1)
                    )
                    q_ref, w_ref = fp4_index_hip.indexer_q_fp4_head_gate(
                        query, gate, indexer.softmax_scale
                    )
                    nope, rope = quantize_k_cache_separate(
                        rows.k_nope, rows.k_rope, scale_ue8m0=scale_ue8m0
                    )
                    if world == 1:
                        set_mla_kv_buffer_triton(kv_ref, loc, nope, rope)
                    else:
                        set_mla_kv_buffer_dcp_sharded_triton(kv_ref, loc, nope, rope)
                    case = f"T={tokens}, world={world}, replay={replay}"
                    self.assertTrue(owned.any() and not owned.all(), msg=case)
                    self.assertTrue(torch.equal(kv, kv_ref), msg=f"MLA rows, {case}")
                    self.assertTrue(torch.equal(k_pay, pay_ref), msg=case)
                    self.assertTrue(torch.equal(k_scl, scl_ref), msg=case)
                    self.assertTrue(torch.equal(q_cap.payload, q_ref.payload))
                    self.assertTrue(torch.equal(q_cap.scale, q_ref.scale))
                    self.assertTrue(torch.equal(w_cap, w_ref))

    def test_pool_write_takes_the_one_launch_writer_only_where_it_is_faster(self):
        """Without DCP the pool hands rows to the one-launch writer up to its row
        limit and to quantize + scatter above it; a DCP rank always takes the
        writer. Either way the stored bytes are the same."""
        from sglang.kernels.ops.kvcache import mla_buffer
        from sglang.srt.mem_cache import memory_pool

        limit = mla_buffer.FP8_DS_MLA_ONE_LAUNCH_MAX_ROWS
        device = torch.device("cuda")
        torch.manual_seed(3)
        for tokens, world, rank, one_launch in (
            (limit, 1, 0, True),
            (limit + 1, 1, 0, False),
            (limit + 1, 8, 3, True),
        ):
            k_nope = torch.randn(tokens, 512, dtype=torch.bfloat16, device=device) * 4
            k_rope = torch.randn(tokens, 64, dtype=torch.bfloat16, device=device)
            loc = torch.randperm(tokens + 8, device=device)[:tokens]
            kv_ref = torch.full(
                ((tokens + 8) // world + 1, 1, 656), 0x77, dtype=torch.uint8
            ).to(device)
            kv_got = kv_ref.clone()
            mla_buffer.set_mla_kv_buffer_fp8_ds_mla_triton(
                kv_ref,
                loc,
                k_nope,
                k_rope,
                scale_ue8m0=True,
                dcp_world_size=world,
                dcp_rank=rank,
            )
            pool = _make_mla_pool()
            pool.kv_scale_ue8m0 = True
            pool.dcp_replicated = False
            pool.write_loc_is_dcp_resolved = False
            with (
                get_parallel().override(attn_dcp_size=world, attn_dcp_rank=rank),
                patch.object(
                    memory_pool,
                    "set_mla_kv_buffer_fp8_ds_mla_triton",
                    wraps=mla_buffer.set_mla_kv_buffer_fp8_ds_mla_triton,
                ) as writer,
            ):
                pool._write_mla_kv_buffer(kv_got, loc, k_nope, k_rope)
            self.assertEqual(writer.call_count, int(one_launch), (tokens, world))
            self.assertTrue(torch.equal(kv_got, kv_ref), (tokens, world))

    def test_fp4_front_dcp_owner_and_unused_q_scales(self):
        """Fused front computes DCP ownership inline and zeros all unused Q-scale tiles."""
        from sglang.kernels.ops.attention.dsa import fp4_index_hip
        from sglang.srt.layers.attention.dsa.dsa_indexer_hip import Fp32LayerNormHip

        kn = Fp32LayerNormHip(128).cuda()
        for heads in (16, 32, 48, 64):
            tokens = 6
            key = torch.randn((tokens, 128), dtype=torch.bfloat16, device="cuda")
            query = torch.randn(
                (tokens, heads, 128), dtype=torch.bfloat16, device="cuda"
            )
            gate = torch.randn((tokens, heads), dtype=torch.bfloat16, device="cuda")
            # Widened loc=3 owned by rank 3 of world 4 maps to local row 0.
            widened_loc = torch.tensor(
                [-1, 3, 4, 7, 11, 2], dtype=torch.int64, device="cuda"
            )
            k_pay = torch.full((4, 4096), 0xAB, dtype=torch.uint8, device="cuda")
            k_scl = torch.full((4, 256), 0xCD, dtype=torch.uint8, device="cuda")
            q_out, w_out = fp4_index_hip.indexer_fp4_front_prenorm(
                key=key,
                norm_weight=kn.weight,
                norm_bias=kn.bias,
                norm_eps=kn.variance_epsilon,
                k_payload=k_pay,
                k_scale=k_scl,
                loc=widened_loc,
                query=query,
                gate=gate,
                softmax_scale=128**-0.5,
                k_dcp_world_size=4,
                k_dcp_rank=3,
            )
            local_loc = torch.where(
                (widened_loc >= 0) & (widened_loc % 4 == 3), widened_loc // 4, -1
            )
            k_pay_ref = torch.full_like(k_pay, 0xAB)
            k_scl_ref = torch.full_like(k_scl, 0xCD)
            fp4_index_hip.store_fp4_index_k(kn(key), k_pay_ref, k_scl_ref, local_loc)
            q_ref, w_ref = fp4_index_hip.indexer_q_fp4_head_gate(query, gate, 128**-0.5)
            self.assertTrue(torch.equal(k_pay, k_pay_ref))
            self.assertTrue(torch.equal(k_scl, k_scl_ref))
            self.assertTrue(torch.equal(q_out.payload, q_ref.payload))
            self.assertTrue(torch.equal(q_out.scale, q_ref.scale))
            self.assertTrue(torch.equal(w_out, w_ref))
            scale_tiles = q_out.scale.reshape(tokens, 4, 16, 4)
            self.assertEqual(int(scale_tiles[..., heads // 16 :].count_nonzero()), 0)
            # Non-bf16 gate must be declined by operand coverage check.
            self.assertFalse(
                fp4_index_hip.front_operands_covered(
                    key=key,
                    norm_weight=kn.weight,
                    norm_bias=kn.bias,
                    k_payload=k_pay,
                    k_scale=k_scl,
                    loc=widened_loc,
                    query=query,
                    gate=gate.float(),
                )
            )

    def test_fp4_front_padding_slot_zero_is_never_written(self):
        """Repeated zero padding locs leave the reserved slot 0 untouched and the valid rows exact."""
        from sglang.kernels.ops.attention.dsa import fp4_index_hip
        from sglang.srt.layers.attention.dsa.dsa_indexer_hip import Fp32LayerNormHip

        kn = Fp32LayerNormHip(128).cuda()
        tokens, heads = 288, 32
        key = torch.randn((tokens, 128), dtype=torch.bfloat16, device="cuda")
        query = torch.randn((tokens, heads, 128), dtype=torch.bfloat16, device="cuda")
        gate = torch.randn((tokens, heads), dtype=torch.bfloat16, device="cuda")
        loc = torch.zeros(tokens, dtype=torch.int64, device="cuda")
        loc[:11] = torch.arange(1, 12, device="cuda")
        k_pay = torch.full((4, 4096), 0xAB, dtype=torch.uint8, device="cuda")
        k_scl = torch.full((4, 256), 0xCD, dtype=torch.uint8, device="cuda")
        fp4_index_hip.indexer_fp4_front_prenorm(
            key=key,
            norm_weight=kn.weight,
            norm_bias=kn.bias,
            norm_eps=kn.variance_epsilon,
            k_payload=k_pay,
            k_scale=k_scl,
            loc=loc,
            query=query,
            gate=gate,
            softmax_scale=128**-0.5,
        )
        k_pay_ref = torch.full_like(k_pay, 0xAB)
        k_scl_ref = torch.full_like(k_scl, 0xCD)
        local_loc = torch.where(loc > 0, loc, -1)
        fp4_index_hip.store_fp4_index_k(kn(key), k_pay_ref, k_scl_ref, local_loc)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(k_pay, k_pay_ref))
        self.assertTrue(torch.equal(k_scl, k_scl_ref))


if __name__ == "__main__":
    sys.exit(unittest.main())
