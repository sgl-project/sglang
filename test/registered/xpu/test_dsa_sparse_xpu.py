"""XPU unit tests for the native BF16 sparse DSA routes.

Covers ``dsa_backend_xpu``: the sparse route shared by prefill and decode
(``flash_mla_sparse_fwd`` read straight off the KV pool), the dense/sparse
prefill threshold, and q-head padding.

The sparse route is checked against two independent references:
  - a float64 gather-and-attention reference, for absolute correctness;
  - the gather + ``flash_mla_decode`` route it replaces, to show the decode
    swap is behaviour-preserving.

The mock runner mirrors the one in test_dsa_indexer_xpu.py, with a BF16 KV
cache instead of FP8 since the sparse MLA kernel is BF16-only.
"""

import math
import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=60, suite="extra-test-1-gpu-xpu")

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.test_utils import CustomTestCase

KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
HEAD_DIM = KV_LORA_RANK + QK_ROPE_HEAD_DIM  # 576
INDEX_TOPK = 2048
PAGE_SIZE = 128
CONTEXT_LEN = 8192
MAX_BS = 8
SM_SCALE = 1.0 / math.sqrt(HEAD_DIM)

# bf16 carries ~8 mantissa bits, so a 576-wide dot plus a softmax lands a few
# 1e-3 from float64; this is the tolerance test_xpu_dcp.py uses for the same
# kernels.
BF16_ATOL = 2e-2
BF16_RTOL = 2e-2

DEFAULT_CONFIG = {
    "device": "xpu",
    "dtype": torch.bfloat16,
    "kv_cache_dtype": torch.bfloat16,
    "context_len": CONTEXT_LEN,
    "max_bs": MAX_BS,
    "index_topk": INDEX_TOPK,
    "index_head_dim": 128,
    "index_n_heads": 32,
    "kv_lora_rank": KV_LORA_RANK,
    "qk_rope_head_dim": QK_ROPE_HEAD_DIM,
    "qk_nope_head_dim": 128,
    "page_size": PAGE_SIZE,
}


class MockModelRunner:
    """Minimal runner that is enough to build a real DeepseekSparseAttnBackend."""

    def __init__(self, config=None):
        cfg = {**DEFAULT_CONFIG, **(config or {})}
        self.device = cfg["device"]
        self.dtype = cfg["dtype"]
        self.kv_cache_dtype = cfg["kv_cache_dtype"]
        self.is_hybrid_swa = False
        self.is_draft_worker = False

        hf_config = type(
            "HfConfig",
            (),
            {
                "architectures": ["GlmMoeDsaForCausalLM"],
                "index_topk": cfg["index_topk"],
                "index_head_dim": cfg["index_head_dim"],
                "index_n_heads": cfg["index_n_heads"],
            },
        )()
        self.model_config = type(
            "ModelConfig",
            (),
            {
                "context_len": cfg["context_len"],
                "is_multimodal": False,
                "attention_arch": AttentionArch.MLA,
                "num_attention_heads": 128,
                "kv_lora_rank": cfg["kv_lora_rank"],
                "qk_rope_head_dim": cfg["qk_rope_head_dim"],
                "qk_nope_head_dim": cfg["qk_nope_head_dim"],
                "hf_config": hf_config,
            },
        )()
        self.sliding_window_size = None
        self.page_size = cfg["page_size"]
        self.req_to_token_pool = type(
            "TokenPool",
            (),
            {
                "size": cfg["max_bs"],
                "row_width": cfg["context_len"],
                "req_to_token": torch.zeros(
                    cfg["max_bs"],
                    cfg["context_len"],
                    dtype=torch.int32,
                    device=self.device,
                ),
            },
        )()
        self.token_to_kv_pool = DSATokenToKVPool(
            size=cfg["max_bs"] * cfg["context_len"],
            page_size=cfg["page_size"],
            dtype=cfg["kv_cache_dtype"],
            kv_lora_rank=cfg["kv_lora_rank"],
            qk_rope_head_dim=cfg["qk_rope_head_dim"],
            layer_num=1,
            device=self.device,
            index_head_dim=cfg["index_head_dim"],
            enable_memory_saver=False,
            kv_cache_dim=cfg["kv_lora_rank"] + cfg["qk_rope_head_dim"],
        )
        self.server_args = type(
            "ServerArgs",
            (),
            {
                "kv_cache_dtype": "auto",
                "speculative_eagle_topk": None,
                "speculative_num_draft_tokens": 0,
                "enable_deterministic_inference": False,
                "dsa_prefill_backend": "intel_xpu",
                "dsa_decode_backend": "intel_xpu",
                "dsa_topk_backend": "sgl-kernel",
                "dsa_paged_mqa_logits_backend": "auto",
                "disaggregation_mode": "null",
                "enable_two_batch_overlap": False,
            },
        )()
        self.hisparse_coordinator = None
        self.runner_ids = None


def _randn_bf16(shape, seed):
    """Small-magnitude bf16 noise; 0.5 keeps the 576-wide dot away from bf16 saturation."""
    gen = torch.Generator(device="xpu").manual_seed(seed)
    out = torch.randn(*shape, generator=gen, device="xpu", dtype=torch.float32)
    return (out * 0.5).to(torch.bfloat16)


def _reference_sparse_attention(q_all, kv_pool, indices, topk_length=None):
    """float64 gather-and-attention over the selected slots.

    q_all [rows, heads, 576], kv_pool [slots, 1, 576], indices [rows, topk].
    Slots that are negative, out of range, or past topk_length are masked off.
    """
    rows, heads, _ = q_all.shape
    num_slots = kv_pool.shape[0]
    idx = indices.to(torch.int64)
    valid = (idx >= 0) & (idx < num_slots)
    if topk_length is not None:
        pos = torch.arange(idx.shape[1], device=idx.device).unsqueeze(0)
        valid = valid & (pos < topk_length.to(torch.int64).unsqueeze(1))
    safe = idx.clamp(min=0, max=max(num_slots - 1, 0))
    kv = kv_pool[:, 0, :].to(torch.float64)[safe]
    logits = torch.einsum("rhd,rkd->rhk", q_all.to(torch.float64), kv) * SM_SCALE
    logits = logits.masked_fill(~valid.unsqueeze(1), float("-inf"))
    row_max = logits.max(dim=-1, keepdim=True).values
    # An all-masked row has -inf everywhere; pin it at 0 so exp() stays finite.
    row_max = torch.where(torch.isinf(row_max), torch.zeros_like(row_max), row_max)
    probs = torch.exp(logits - row_max)
    denom = probs.sum(dim=-1, keepdim=True)
    lse = (row_max + denom.log()).squeeze(-1)
    probs = probs / denom.clamp(min=1e-300)
    out = torch.einsum("rhk,rkd->rhd", probs, kv[:, :, :KV_LORA_RANK])
    return out, lse, valid.any(dim=-1)


def _gather_then_dense_decode(q_all, kv_pool, page_table_1):
    """The route the sparse decode replaces: gather top-k into virtual pages,
    then run the dense paged decode kernel over them."""
    from sgl_kernel import flash_mla_decode, flash_mla_get_workspace_size

    bs, topk = page_table_1.shape
    heads = q_all.shape[1]
    gather_page_size = 16
    assert topk % gather_page_size == 0
    num_pages = topk // gather_page_size

    valid_counts = (page_table_1 >= 0).sum(dim=1).to(torch.int32)
    gathered = kv_pool.view(-1, HEAD_DIM)[page_table_1.clamp(min=0).view(-1)]
    gathered = gathered.view(bs, topk, HEAD_DIM)
    gathered[page_table_1 < 0] = 0

    identity_page_table = torch.arange(
        bs * num_pages, device=q_all.device, dtype=torch.int32
    ).view(bs, num_pages)
    ws_size = flash_mla_get_workspace_size(topk, bs, heads, gather_page_size)
    workspace = torch.empty(ws_size, device=q_all.device, dtype=torch.uint8)
    return flash_mla_decode(
        q_all[:, :, :KV_LORA_RANK].contiguous(),
        q_all[:, :, KV_LORA_RANK:].contiguous(),
        gathered.view(bs * num_pages, gather_page_size, HEAD_DIM),
        valid_counts,
        identity_page_table,
        workspace,
        SM_SCALE,
    )


class _XpuDsaTestBase(CustomTestCase):
    """Scopes the attn_tp_size and top-k-v2 overrides to the class.

    A module-level override would stay in force for every later test file in
    the same pytest process; `attn_tp_size=1` in particular makes the XPU DCP
    decode tests disagree with full attention.
    """

    @classmethod
    def setUpClass(cls):
        cls._overrides = [
            get_parallel().override(attn_tp_size=1),
            # TileLang top-k v2 is CUDA-only.
            envs.SGLANG_OPT_USE_TOPK_V2.override(False),
        ]
        for override in cls._overrides:
            override.__enter__()
        server_args = ServerArgs(model_path="dummy")
        server_args.dsa_prefill_backend = "intel_xpu"
        server_args.dsa_decode_backend = "intel_xpu"
        set_global_server_args_for_scheduler(server_args)

    @classmethod
    def tearDownClass(cls):
        for override in reversed(getattr(cls, "_overrides", [])):
            override.__exit__(None, None, None)

    @classmethod
    def _build_backend(cls, pool_seed=None):
        cls.backend = DeepseekSparseAttnBackend(MockModelRunner())
        cls.kv_pool = cls.backend.kv_layers.read(0).key()
        cls.num_slots = cls.kv_pool.shape[0]
        if pool_seed is not None:
            cls.kv_pool.copy_(_randn_bf16(cls.kv_pool.shape, pool_seed))


@unittest.skipIf(not torch.xpu.is_available(), "XPU is required")
class TestXpuSparseDsaKernelRoute(_XpuDsaTestBase):
    """dsa_backend_xpu.forward_sparse against independent references."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._build_backend(pool_seed=1234)

    def _q(self, rows, heads, seed=0):
        return _randn_bf16((rows, heads, HEAD_DIM), seed)

    def _page_table(self, rows, topk, valid_counts, seed=0):
        """Flat KV slot ids with a -1 tail, as transform_index_page_table_* emits."""
        gen = torch.Generator(device="xpu").manual_seed(seed + 99)
        table = torch.full((rows, topk), -1, device="xpu", dtype=torch.int32)
        lengths = torch.empty(rows, device="xpu", dtype=torch.int32)
        for row in range(rows):
            count = min(valid_counts[row % len(valid_counts)], topk, self.num_slots)
            if count > 0:
                picks = torch.randperm(self.num_slots, generator=gen, device="xpu")
                table[row, :count] = picks[:count].to(torch.int32)
            lengths[row] = count
        return table, lengths

    def _run_sparse(
        self, q_all, table, topk_length=None, kv_cache=None, v_head_dim=KV_LORA_RANK
    ):
        from sglang.srt.layers.attention.dsa import dsa_backend_xpu

        return dsa_backend_xpu.forward_sparse(
            self.backend,
            q_all=q_all,
            kv_cache=self.kv_pool if kv_cache is None else kv_cache,
            page_table_1=table,
            sm_scale=SM_SCALE,
            v_head_dim=v_head_dim,
            topk_length=topk_length,
        )

    def _assert_matches_reference(self, q_all, table, topk_length=None):
        out = self._run_sparse(q_all, table, topk_length)
        expected, _, nonempty = _reference_sparse_attention(
            q_all, self.kv_pool, table, topk_length
        )
        self.assertFalse(torch.isnan(out).any(), "sparse output has NaN")
        self.assertFalse(torch.isinf(out).any(), "sparse output has Inf")
        torch.testing.assert_close(
            out[nonempty].to(torch.float64),
            expected[nonempty],
            atol=BF16_ATOL,
            rtol=BF16_RTOL,
        )
        return out, nonempty

    def test_full_width_topk_2048_matches_reference(self):
        q_all = self._q(rows=8, heads=16)
        table, _ = self._page_table(8, INDEX_TOPK, [INDEX_TOPK])
        self._assert_matches_reference(q_all, table)

    def test_supported_head_counts_match_reference(self):
        # Verified against the installed kernel: it fuses 8 q heads per
        # workgroup, so 8/16/64 run natively and 12 needs the pad.
        for heads in (8, 16, 64):
            with self.subTest(heads=heads):
                q_all = self._q(rows=6, heads=heads, seed=heads)
                table, _ = self._page_table(6, 512, [512], seed=heads)
                self._assert_matches_reference(q_all, table)

    def test_head_count_not_a_multiple_of_eight_is_padded(self):
        # GLM-5's 96 q heads over TP8 give 12, which the kernel rejects raw.
        q_all = self._q(rows=6, heads=12, seed=7)
        table, _ = self._page_table(6, 512, [512], seed=7)
        out, _ = self._assert_matches_reference(q_all, table)
        self.assertEqual(out.shape, (6, 12, KV_LORA_RANK))

    def test_ragged_counts_and_invalid_indices(self):
        # Row 3 selects nothing at all: the output must stay finite.
        counts = [1, 7, 64, 0, 511, 33]
        q_all = self._q(rows=12, heads=16, seed=3)
        table, lengths = self._page_table(12, 512, counts, seed=3)
        out, nonempty = self._assert_matches_reference(q_all, table)
        self.assertTrue((lengths == 0).any(), "expected an all-invalid row")
        empty = ~nonempty
        self.assertTrue(torch.isfinite(out[empty]).all())
        torch.testing.assert_close(
            out[empty], torch.zeros_like(out[empty]), atol=0.0, rtol=0.0
        )

    def test_topk_length_truncates_like_explicit_padding(self):
        counts = [128, 40, 512, 9]
        q_all = self._q(rows=8, heads=16, seed=5)
        table, _ = self._page_table(8, 512, [512], seed=5)
        lengths = torch.tensor(
            [counts[i % len(counts)] for i in range(8)],
            device="xpu",
            dtype=torch.int32,
        )
        with_length = self._run_sparse(q_all, table, topk_length=lengths)

        # Same selection expressed by blanking the tail instead.
        blanked = table.clone()
        positions = torch.arange(table.shape[1], device="xpu")
        blanked[positions.unsqueeze(0) >= lengths.unsqueeze(1)] = -1
        without_length = self._run_sparse(q_all, blanked)

        torch.testing.assert_close(with_length, without_length, atol=0.0, rtol=0.0)
        self._assert_matches_reference(q_all, table, topk_length=lengths)

    def test_page_size_128_slot_mapping_matches_reference(self):
        """Slots drawn through a page-size-128 page table still line up."""
        bs, topk = 4, 1024
        pages_per_req = CONTEXT_LEN // PAGE_SIZE
        gen = torch.Generator(device="xpu").manual_seed(21)
        page_ids = torch.stack(
            [
                torch.randperm(
                    self.num_slots // PAGE_SIZE, generator=gen, device="xpu"
                )[:pages_per_req]
                for _ in range(bs)
            ]
        ).to(torch.int32)
        # Flat slot id = page_id * page_size + offset, which is what a
        # page-size-1 table holds after the top-k transform.
        slots = (
            page_ids.to(torch.int64).unsqueeze(-1) * PAGE_SIZE
            + torch.arange(PAGE_SIZE, device="xpu").view(1, 1, -1)
        ).view(bs, -1)
        picks = torch.stack(
            [
                torch.randperm(slots.shape[1], generator=gen, device="xpu")[:topk]
                for _ in range(bs)
            ]
        )
        table = torch.gather(slots, 1, picks).to(torch.int32)
        q_all = self._q(rows=bs, heads=16, seed=21)
        self._assert_matches_reference(q_all, table)

    def test_log_sum_exp_matches_reference(self):
        from sgl_kernel.attention import flash_mla_sparse_fwd

        q_all = self._q(rows=8, heads=16, seed=11)
        table, lengths = self._page_table(8, 512, [512, 128, 5, 0], seed=11)
        _, _, lse = flash_mla_sparse_fwd(
            q=q_all,
            kv=self.kv_pool,
            indices=table.unsqueeze(1),
            sm_scale=SM_SCALE,
            d_v=KV_LORA_RANK,
        )
        _, expected_lse, nonempty = _reference_sparse_attention(
            q_all, self.kv_pool, table
        )
        self.assertEqual(lse.dtype, torch.float32)
        torch.testing.assert_close(
            lse[nonempty].to(torch.float64),
            expected_lse[nonempty],
            atol=1e-3,
            rtol=1e-3,
        )

    def test_sparse_decode_matches_gather_then_dense_decode(self):
        """The sparse route reproduces the gather + dense decode it replaces."""
        for counts in ([INDEX_TOPK], [2048, 1024, 16, 512]):
            with self.subTest(counts=counts):
                q_all = self._q(rows=4, heads=16, seed=len(counts))
                table, _ = self._page_table(4, INDEX_TOPK, counts, seed=len(counts))
                sparse = self._run_sparse(q_all, table)
                gathered = _gather_then_dense_decode(q_all, self.kv_pool, table)
                torch.testing.assert_close(
                    sparse.to(torch.float32),
                    gathered.view_as(sparse).to(torch.float32),
                    atol=5e-3,
                    rtol=5e-3,
                )

    def test_topk_width_need_not_be_a_multiple_of_sixteen(self):
        """The gather route required TOPK % 16 == 0; the sparse route does not."""
        q_all = self._q(rows=6, heads=16, seed=13)
        table, _ = self._page_table(6, 100, [100], seed=13)
        self._assert_matches_reference(q_all, table)

    # The four contracts below are the ones this backend relies on but does not
    # itself enforce. They are pinned here so a kernel upgrade that changes them
    # fails in CI rather than in a served model.

    def test_out_of_range_index_is_masked_like_negative_one(self):
        """The kernel documents -1 *or* >= s_kv as invalid; we only emit -1."""
        q_all = self._q(rows=4, heads=16, seed=17)
        out_of_range = torch.full(
            (4, 64), self.num_slots + 1234, device="xpu", dtype=torch.int32
        )
        negative = torch.full((4, 64), -1, device="xpu", dtype=torch.int32)
        from_oob = self._run_sparse(q_all, out_of_range)
        from_neg = self._run_sparse(q_all, negative)
        self.assertTrue(torch.isfinite(from_oob).all())
        torch.testing.assert_close(from_oob, from_neg, atol=0.0, rtol=0.0)

    def test_non_bfloat16_kv_is_rejected_rather_than_miscomputed(self):
        """BF16-only is the premise of this route; a different pool must raise."""
        q_all = self._q(rows=4, heads=16, seed=19)
        table, _ = self._page_table(4, 64, [64], seed=19)
        for dtype in (torch.float8_e4m3fn, torch.float16):
            with self.subTest(dtype=dtype):
                with self.assertRaises(RuntimeError):
                    self._run_sparse(q_all, table, kv_cache=self.kv_pool.to(dtype))

    def test_unsupported_v_head_dim_is_rejected(self):
        q_all = self._q(rows=4, heads=16, seed=23)
        table, _ = self._page_table(4, 64, [64], seed=23)
        with self.assertRaises(AssertionError):
            self._run_sparse(q_all, table, v_head_dim=256)

    def test_kv_pool_must_keep_the_single_kv_head_axis(self):
        """forward_sparse hands the pool straight to the kernel, which needs
        [slots, 1, d_qk]; a pool reshape would otherwise fail much later."""
        q_all = self._q(rows=4, heads=16, seed=29)
        table, _ = self._page_table(4, 64, [64], seed=29)
        flattened = self.kv_pool.view(self.num_slots, HEAD_DIM)
        with self.assertRaises(RuntimeError):
            self._run_sparse(q_all, table, kv_cache=flattened)


@unittest.skipIf(not torch.xpu.is_available(), "XPU is required")
class TestXpuDsaLayerRoutes(_XpuDsaTestBase):
    """dsa_backend_xpu.forward_extend / forward_decode on a real backend."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._build_backend(pool_seed=4321)
        cls.layer = type(
            "RadixAttention",
            (),
            {"scaling": SM_SCALE, "v_head_dim": KV_LORA_RANK},
        )()

    def _metadata(self, seq_lens_k, q_lens, page_table_1=None):
        """A DSAMetadata with just the fields the two XPU routes read."""
        from sglang.srt.layers.attention.dsa_backend import DSAMetadata

        bs = len(seq_lens_k)
        max_pages = -(-max(seq_lens_k) // PAGE_SIZE)
        # Request b owns a contiguous, non-aliasing run of physical pages.
        real_page_table = torch.arange(bs, device="xpu", dtype=torch.int32).unsqueeze(
            1
        ) * max_pages + torch.arange(
            max_pages, device="xpu", dtype=torch.int32
        ).unsqueeze(0)
        cache_seqlens = torch.tensor(seq_lens_k, device="xpu", dtype=torch.int32)
        cu_q = torch.zeros(bs + 1, device="xpu", dtype=torch.int32)
        cu_q[1:] = torch.tensor(q_lens, device="xpu", dtype=torch.int32).cumsum(0)
        cu_k = torch.zeros(bs + 1, device="xpu", dtype=torch.int32)
        cu_k[1:] = cache_seqlens.cumsum(0)
        rows = sum(q_lens)
        clipped = cache_seqlens.clamp(max=INDEX_TOPK)
        return DSAMetadata(
            page_size=PAGE_SIZE,
            cache_seqlens_int32=cache_seqlens,
            max_seq_len_q=max(q_lens),
            max_seq_len_k=max(seq_lens_k),
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            page_table_1=page_table_1,
            real_page_table=real_page_table,
            dsa_cache_seqlens_int32=torch.repeat_interleave(
                clipped, torch.tensor(q_lens, device="xpu")
            )[:rows],
            dsa_cu_seqlens_q=torch.arange(rows + 1, device="xpu", dtype=torch.int32),
            dsa_cu_seqlens_k=cu_k,
            dsa_extend_seq_lens_list=list(q_lens),
            dsa_seqlens_expanded=cache_seqlens,
        )

    def _slot_table(self, seq_lens_k, max_pages):
        """Flat KV slot id for each logical position of each request."""
        rows = []
        for b, length in enumerate(seq_lens_k):
            base = b * max_pages * PAGE_SIZE
            rows.append(torch.arange(base, base + length, device="xpu"))
        return rows

    def test_dense_route_matches_causal_reference(self):
        seq_lens_k, q_lens, heads = [256, 384], [256, 384], 16
        metadata = self._metadata(seq_lens_k, q_lens)
        rows = sum(q_lens)
        q_all = _randn_bf16((rows, heads, HEAD_DIM), 31)
        q_nope = q_all[:, :, :KV_LORA_RANK].contiguous()
        q_rope = q_all[:, :, KV_LORA_RANK:].contiguous()

        from sglang.srt.layers.attention.dsa import dsa_backend_xpu

        self.backend.xpu_dense_prefill_eligible = True
        out = dsa_backend_xpu.forward_extend(
            self.backend,
            layer=self.layer,
            metadata=metadata,
            kv_cache=self.kv_pool,
            q_nope=q_nope,
            q_rope=q_rope,
            q_all=q_all,
            page_table_1=None,
        )
        self.assertEqual(out.shape[:2], (rows, heads))
        self.assertTrue(torch.isfinite(out).all())

        # Dense causal attention expressed as a fully-populated sparse table.
        max_pages = -(-max(seq_lens_k) // PAGE_SIZE)
        slot_rows = self._slot_table(seq_lens_k, max_pages)
        table = torch.full((rows, max(seq_lens_k)), -1, device="xpu", dtype=torch.int32)
        at = 0
        for b, q_len in enumerate(q_lens):
            prefix = seq_lens_k[b] - q_len
            for i in range(q_len):
                keep = prefix + i + 1
                table[at + i, :keep] = slot_rows[b][:keep].to(torch.int32)
            at += q_len
        expected, _, nonempty = _reference_sparse_attention(q_all, self.kv_pool, table)
        torch.testing.assert_close(
            out.view(rows, heads, KV_LORA_RANK)[nonempty].to(torch.float64),
            expected[nonempty],
            atol=BF16_ATOL,
            rtol=BF16_RTOL,
        )

    def test_sparse_route_is_taken_when_dense_is_not_eligible(self):
        seq_lens_k, q_lens, heads = [4096, 4096], [8, 8], 16
        rows = sum(q_lens)
        max_pages = -(-max(seq_lens_k) // PAGE_SIZE)
        slot_rows = self._slot_table(seq_lens_k, max_pages)
        gen = torch.Generator(device="xpu").manual_seed(32)
        table = torch.full((rows, INDEX_TOPK), -1, device="xpu", dtype=torch.int32)
        at = 0
        for b, q_len in enumerate(q_lens):
            for i in range(q_len):
                picks = torch.randperm(seq_lens_k[b], generator=gen, device="xpu")[
                    :INDEX_TOPK
                ]
                table[at + i] = slot_rows[b][picks].to(torch.int32)
            at += q_len
        metadata = self._metadata(seq_lens_k, q_lens, page_table_1=table)
        q_all = _randn_bf16((rows, heads, HEAD_DIM), 32)

        from sglang.srt.layers.attention.dsa import dsa_backend_xpu

        self.backend.xpu_dense_prefill_eligible = False
        out = dsa_backend_xpu.forward_extend(
            self.backend,
            layer=self.layer,
            metadata=metadata,
            kv_cache=self.kv_pool,
            q_nope=q_all[:, :, :KV_LORA_RANK].contiguous(),
            q_rope=q_all[:, :, KV_LORA_RANK:].contiguous(),
            q_all=q_all,
            page_table_1=table,
        )
        expected, _, nonempty = _reference_sparse_attention(
            q_all, self.kv_pool, table, metadata.dsa_cache_seqlens_int32
        )
        torch.testing.assert_close(
            out[nonempty].to(torch.float64),
            expected[nonempty],
            atol=BF16_ATOL,
            rtol=BF16_RTOL,
        )

    def test_decode_route_matches_reference(self):
        seq_lens_k, heads = [4096, 1024, 300], 16
        bs = len(seq_lens_k)
        max_pages = -(-max(seq_lens_k) // PAGE_SIZE)
        slot_rows = self._slot_table(seq_lens_k, max_pages)
        gen = torch.Generator(device="xpu").manual_seed(33)
        table = torch.full((bs, INDEX_TOPK), -1, device="xpu", dtype=torch.int32)
        for b, length in enumerate(seq_lens_k):
            keep = min(length, INDEX_TOPK)
            picks = torch.randperm(length, generator=gen, device="xpu")[:keep]
            table[b, :keep] = slot_rows[b][picks].to(torch.int32)
        metadata = self._metadata(seq_lens_k, [1] * bs, page_table_1=table)
        q_all = _randn_bf16((bs, heads, HEAD_DIM), 33)

        from sglang.srt.layers.attention.dsa import dsa_backend_xpu

        out = dsa_backend_xpu.forward_decode(
            self.backend,
            layer=self.layer,
            metadata=metadata,
            kv_cache=self.kv_pool,
            q_nope=q_all[:, :, :KV_LORA_RANK].contiguous(),
            q_rope=q_all[:, :, KV_LORA_RANK:].contiguous(),
            q_all=q_all,
            page_table_1=table,
        )
        expected, _, nonempty = _reference_sparse_attention(
            q_all, self.kv_pool, table, metadata.dsa_cache_seqlens_int32
        )
        self.assertFalse(torch.isnan(out).any())
        torch.testing.assert_close(
            out[nonempty].to(torch.float64),
            expected[nonempty],
            atol=BF16_ATOL,
            rtol=BF16_RTOL,
        )


@unittest.skipIf(not torch.xpu.is_available(), "XPU is required")
class TestXpuDensePrefillThreshold(_XpuDsaTestBase):
    """dsa_backend_xpu.dense_prefill_eligible routing."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.backend = DeepseekSparseAttnBackend(MockModelRunner())

    @staticmethod
    def _batch(forward_mode, seq_lens):
        return type(
            "ForwardBatch",
            (),
            {
                "forward_mode": forward_mode,
                "seq_lens_cpu": (
                    None
                    if seq_lens is None
                    else torch.tensor(seq_lens, dtype=torch.int32)
                ),
            },
        )()

    def _eligible(self, batch):
        from sglang.srt.layers.attention.dsa import dsa_backend_xpu

        return dsa_backend_xpu.dense_prefill_eligible(self.backend, batch)

    def test_at_or_below_threshold_stays_dense(self):
        threshold = envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.get()
        for max_len in (1, threshold - 1, threshold):
            with self.subTest(max_len=max_len):
                batch = self._batch(ForwardMode.EXTEND, [16, max_len])
                self.assertTrue(self._eligible(batch))

    def test_above_threshold_switches_to_sparse(self):
        threshold = envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.get()
        for max_len in (threshold + 1, threshold * 2):
            with self.subTest(max_len=max_len):
                batch = self._batch(ForwardMode.EXTEND, [16, max_len])
                self.assertFalse(self._eligible(batch))

    def test_threshold_is_read_per_batch(self):
        batch = self._batch(ForwardMode.EXTEND, [4096])
        with envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.override(8192):
            self.assertTrue(self._eligible(batch))
        with envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.override(1024):
            self.assertFalse(self._eligible(batch))

    def test_speculative_and_graph_batches_keep_the_dense_route(self):
        long_batch = [INDEX_TOPK * 4]
        self.assertTrue(self._eligible(None))
        for mode in (ForwardMode.TARGET_VERIFY, ForwardMode.DRAFT_EXTEND_V2):
            with self.subTest(mode=mode):
                self.assertTrue(self._eligible(self._batch(mode, long_batch)))

    def test_missing_seq_lens_keeps_the_dense_route(self):
        self.assertTrue(self._eligible(self._batch(ForwardMode.EXTEND, None)))
        self.assertTrue(self._eligible(self._batch(ForwardMode.EXTEND, [])))

    def test_hisparse_always_takes_the_sparse_route(self):
        original = self.backend.hisparse_coordinator
        self.backend.hisparse_coordinator = object()
        try:
            self.assertFalse(self._eligible(self._batch(ForwardMode.EXTEND, [16])))
            self.assertFalse(
                self._eligible(self._batch(ForwardMode.TARGET_VERIFY, [16]))
            )
            self.assertFalse(self._eligible(None))
        finally:
            self.backend.hisparse_coordinator = original

    def test_dcp_always_takes_the_sparse_route(self):
        original = self.backend.attn_dcp_size
        self.backend.attn_dcp_size = 2
        try:
            self.assertFalse(self._eligible(self._batch(ForwardMode.EXTEND, [16])))
            self.assertFalse(self._eligible(None))
        finally:
            self.backend.attn_dcp_size = original


@unittest.skipIf(not torch.xpu.is_available(), "XPU is required")
class TestXpuDsaDcpPartial(CustomTestCase):
    """dsa_backend_xpu.forward_dcp_partial: merged rank partials equal the
    unsharded sparse attention."""

    NUM_SLOTS = 4096
    TOPK = 512

    @classmethod
    def setUpClass(cls):
        cls.global_pool = _randn_bf16((cls.NUM_SLOTS, 1, HEAD_DIM), 77)

    def _rank_partial(self, dcp_size, rank, q_all, table):
        from sglang.srt.layers.attention.dsa import dsa_backend_xpu
        from sglang.srt.layers.attention.dsa.dsa_dcp import DcpPageTableCache

        # The owner rule: global slot s lives on rank s % dcp at row s // dcp.
        local_pool = self.global_pool[rank::dcp_size].contiguous()
        backend = type(
            "Backend",
            (),
            {
                "attn_dcp_size": dcp_size,
                "attn_dcp_rank": rank,
                "forward_metadata": object(),
                "_dcp_page_table_cache": DcpPageTableCache(),
            },
        )()
        layer = type(
            "RadixAttention",
            (),
            {"layer_id": 0, "scaling": SM_SCALE, "v_head_dim": KV_LORA_RANK},
        )()
        return dsa_backend_xpu.forward_dcp_partial(
            backend, layer, local_pool, q_all, table, topk_indices=None
        )

    def _table(self, counts, seed):
        gen = torch.Generator(device="xpu").manual_seed(seed)
        table = torch.full(
            (len(counts), self.TOPK), -1, device="xpu", dtype=torch.int32
        )
        for row, count in enumerate(counts):
            picks = torch.randperm(self.NUM_SLOTS, generator=gen, device="xpu")
            table[row, :count] = picks[:count].to(torch.int32)
        return table

    def _assert_merge_matches(self, dcp_size, heads):
        # Row 3 selects nothing; row 6 selects only slots rank 0 owns.
        counts = [self.TOPK, 64, 1, 0, 33, 7, 0]
        table = self._table(counts, seed=dcp_size)
        rank0_slots = torch.arange(0, 40 * dcp_size, dcp_size, device="xpu")
        table[6, :40] = rank0_slots.to(torch.int32)
        q_all = _randn_bf16((len(counts), heads, HEAD_DIM), 100 + dcp_size)

        parts = [
            self._rank_partial(dcp_size, rank, q_all, table) for rank in range(dcp_size)
        ]
        for rank, (out, lse) in enumerate(parts):
            self.assertEqual(out.shape, (len(counts), heads, KV_LORA_RANK))
            self.assertEqual(lse.shape, (len(counts), heads))
            self.assertTrue(torch.isfinite(out).all())
            self.assertFalse(torch.isnan(lse).any())
            self.assertFalse(torch.isposinf(lse).any(), "an empty row must weigh 0")
            self.assertTrue(torch.isneginf(lse[3]).all())
            self.assertTrue((out[3] == 0).all())
            if rank > 0:
                self.assertTrue(torch.isneginf(lse[6]).all())
                self.assertTrue((out[6] == 0).all())

        # The model owns this merge and reads DSA partials as base 2.
        from sglang.srt.layers.dcp.layout import is_mla_dcp_lse_base_on_e

        self.assertFalse(is_mla_dcp_lse_base_on_e("dsa"))
        lses = torch.stack([lse.to(torch.float64) for _, lse in parts])
        global_lse = torch.logsumexp(lses * math.log(2), dim=0)
        merged = torch.zeros_like(parts[0][0], dtype=torch.float64)
        for out, lse in parts:
            weight = torch.exp(lse.to(torch.float64) * math.log(2) - global_lse)
            weight = torch.nan_to_num(weight, nan=0.0)
            merged += out.to(torch.float64) * weight.unsqueeze(-1)

        expected, expected_lse, nonempty = _reference_sparse_attention(
            q_all, self.global_pool, table
        )
        torch.testing.assert_close(
            merged[nonempty], expected[nonempty], atol=BF16_ATOL, rtol=BF16_RTOL
        )
        torch.testing.assert_close(
            global_lse[nonempty], expected_lse[nonempty], atol=1e-3, rtol=1e-3
        )
        self.assertTrue((merged[~nonempty] == 0).all())

    def test_merged_partials_match_unsharded_attention(self):
        # heads is the all-gathered count; 12 exercises the pad under DCP.
        for dcp_size, heads in ((2, 8), (4, 16), (2, 12)):
            with self.subTest(dcp_size=dcp_size, heads=heads):
                self._assert_merge_matches(dcp_size, heads)

    def test_empty_batch_returns_empty_partial(self):
        q_all = _randn_bf16((0, 8, HEAD_DIM), 5)
        table = torch.empty((0, self.TOPK), device="xpu", dtype=torch.int32)
        out, lse = self._rank_partial(2, 0, q_all, table)
        self.assertEqual(out.shape, (0, 8, KV_LORA_RANK))
        self.assertEqual(lse.shape, (0, 8))


if __name__ == "__main__":
    unittest.main()
