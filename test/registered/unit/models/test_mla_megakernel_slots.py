"""The MLA attention's megakernel slots: where forward_absorb_prepare and the DSA
indexer take a covered step's latent, q / k norms and indexer columns, and the gate and
arguments of the fused query + KV write that replaces the plain bf16 W_UK absorb."""

import dataclasses
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.plugin_kernels.megakernel.spec import MegakernelSlots
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_indexer
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.srt.layers.attention.dsa_backend import DSAMetadata
from sglang.srt.layers.layer_boundary.adapters.attention import AttentionInputs
from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla
from sglang.srt.runtime_context import get_context, get_forward, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _module(**overrides):
    """An MLA attention module every gate term accepts."""
    module = SimpleNamespace(
        w_kc=torch.zeros((2, 3, 4), dtype=torch.bfloat16),
        use_deep_gemm_bmm=False,
        kv_b_proj=SimpleNamespace(set_lora=False),
        _fuse_rope_for_trtllm_mla=lambda forward_batch: True,
        dcp_size=1,
        attn_mqa=SimpleNamespace(layer_id=5),
        rotary_emb=SimpleNamespace(cos_sin_cache=torch.zeros(8, 2)),
    )
    module.__dict__.update(overrides)
    return module


class TestMlaQueryKvWrite(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.key_buffer = torch.zeros((16, 1, 6))
        self.pool = SimpleNamespace(
            supports_external_mla_kv_write=True,
            get_key_buffer=lambda layer_id: self.key_buffer,
        )
        self.kv = SimpleNamespace(plain=True, view=self.pool, view_layer_id=0)
        self.forward_batch = SimpleNamespace(
            out_cache_loc=torch.tensor([3, 4]),
            out_cache_loc_is_physical=True,
            positions=torch.tensor([7, 9]),
        )
        self.q = torch.ones((2, 2, 6))

    def _call(self, module, *, llama_4_scaling=None, cp_overlap=False):
        slot = MagicMock(return_value=self.q)
        backend = SimpleNamespace(kv_layers=SimpleNamespace(layer=lambda i: self.kv))
        tensors = {
            name: torch.zeros(1) for name in ("q_nope", "q_pe", "k_nope", "k_pe")
        }
        with (
            patch.object(forward_mla, "get_attn_backend", return_value=backend),
            get_forward().scoped(
                megakernel_slots=MegakernelSlots(mla_query_kv_write=slot)
            ),
        ):
            out = forward_mla._megakernel_query_kv_write(
                module,
                forward_batch=self.forward_batch,
                llama_4_scaling=llama_4_scaling,
                cp_overlap=cp_overlap,
                **tensors,
            )
        return out, slot, tensors

    def test_the_slot_writes_where_the_stock_mla_door_writes(self):
        module = _module()
        out, slot, tensors = self._call(module)
        self.assertIs(out, self.q)
        kw = slot.call_args.kwargs
        self.assertIs(kw["kv_rows"], self.key_buffer)
        self.assertIs(kw["loc"], self.forward_batch.out_cache_loc)
        self.assertIs(kw["positions"], self.forward_batch.positions)
        self.assertIs(kw["w_kc"], module.w_kc)
        self.assertIs(kw["cos_sin_cache"], module.rotary_emb.cos_sin_cache)
        self.assertIs(kw["layer"], module.attn_mqa)
        for name, tensor in tensors.items():
            self.assertIs(kw[name], tensor)

    def test_each_gate_term_keeps_the_stock_absorb(self):
        """Each term names a branch whose query or KV write the fused one would not
        match; a dropped term would hand the slot a shape it does not compute."""
        cases = {
            "fp8 W_UK": dict(
                module=_module(w_kc=torch.zeros(1, dtype=torch.float8_e4m3fn))
            ),
            "DeepGEMM absorb": dict(module=_module(use_deep_gemm_bmm=True)),
            "kv_b LoRA": dict(
                module=_module(
                    kv_b_proj=SimpleNamespace(
                        set_lora=True, lora_backend=SimpleNamespace(name="triton")
                    )
                )
            ),
            "RoPE outside the TRT-LLM FP8 route": dict(
                module=_module(_fuse_rope_for_trtllm_mla=lambda forward_batch: False)
            ),
            "CP overlap": dict(module=_module(), cp_overlap=True),
            "MLA DCP": dict(module=_module(dcp_size=2)),
            "llama-4 scaling": dict(module=_module(), llama_4_scaling=torch.ones(2)),
        }
        for name, case in cases.items():
            with self.subTest(name):
                out, slot, _ = self._call(**case)
                self.assertIsNone(out)
                slot.assert_not_called()
        with self.subTest("attention DCP"), get_parallel().override(attn_dcp_size=2):
            out, slot, _ = self._call(_module())
            self.assertIsNone(out)
            slot.assert_not_called()
        for name, change in (
            ("a routed layer", dict(plain=False)),
            (
                "a pool whose MLA door differs",
                dict(view=SimpleNamespace(supports_external_mla_kv_write=False)),
            ),
        ):
            with self.subTest(name):
                self.kv = SimpleNamespace(**{**vars(self.kv), **change})
                out, slot, _ = self._call(_module())
                self.assertIsNone(out)
                slot.assert_not_called()
                self.kv = SimpleNamespace(plain=True, view=self.pool, view_layer_id=0)


class _QBProjected(Exception):
    """Stops forward_absorb_prepare at the q_b projection, with its input."""


def _absorb_module(*, q_lora_rank=4, kv_lora_rank=3, rope=2):
    def q_b_proj_forward(q):
        raise _QBProjected(q)

    return SimpleNamespace(
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=rope,
        use_dsa=False,
        alt_stream=None,
        use_deep_gemm_bmm=False,
        w_kc_qrep=None,
        _can_fuse_bmm_into_attention=lambda forward_batch: False,
        is_dcp_q_replicate_phase=lambda forward_batch: False,
        q_a_layernorm=lambda q: q + 1,
        kv_a_layernorm=lambda k: k + 1,
        q_b_proj_forward=q_b_proj_forward,
    )


class TestMlaLatentSlots(CustomTestCase):
    """forward_absorb_prepare takes a covered step's latent instead of projecting and
    gathering its input, and its q / k norms instead of norming; the q it hands on
    (the q_lora downstream) is the slot's."""

    def _prepare(self, slots, fetched):
        module = _absorb_module()
        hidden_states, forward_batch = torch.zeros(2, 8), SimpleNamespace()
        ctx = MagicMock()
        ctx.fetch_qkv_latent.return_value = fetched
        with (
            patch.object(forward_mla, "get_attn_tp_context", return_value=ctx),
            get_forward().scoped(megakernel_slots=slots),
            self.assertRaises(_QBProjected) as stop,
        ):
            forward_mla.DeepseekMLAForwardMixin.forward_absorb_prepare(
                module, torch.zeros(2), hidden_states, forward_batch, None
            )
        return module, hidden_states, forward_batch, ctx, stop.exception.args[0]

    def test_the_slots_replace_the_projection_and_the_norms(self):
        latent = torch.arange(18.0).view(2, 9)
        normed = (torch.full((2, 4), 7.0), torch.full((2, 3), 8.0))
        latent_slot = MagicMock(return_value=latent)
        norms_slot = MagicMock(return_value=normed)
        module, hidden_states, forward_batch, ctx, q = self._prepare(
            MegakernelSlots(mla_qkv_latent=latent_slot, mla_qk_norms=norms_slot),
            fetched=None,
        )
        ctx.fetch_qkv_latent.assert_not_called()
        latent_slot.assert_called_once_with(module, hidden_states, forward_batch)
        (_, q_in, k_nope_in), _ = norms_slot.call_args
        self.assertTrue(torch.equal(q_in, latent[:, :4]))
        self.assertTrue(torch.equal(k_nope_in, latent[:, 4:7]))
        self.assertIs(q, normed[0])

    def test_declining_slots_leave_the_stock_projection_and_norms(self):
        fetched = torch.arange(18.0).view(2, 9)
        decline = MagicMock(return_value=None)
        *_, ctx, q = self._prepare(
            MegakernelSlots(mla_qkv_latent=decline, mla_qk_norms=decline),
            fetched=fetched,
        )
        ctx.fetch_qkv_latent.assert_called_once()
        self.assertTrue(torch.equal(q, fetched[:, :4] + 1))


class TestIndexerKeyGateSlot(CustomTestCase):
    def test_the_slots_columns_replace_the_merged_key_gate_gemm(self):
        """The indexer splits a covered step's [key | head gate] columns as it splits
        its own merged GEMM's, and runs no GEMM."""
        indexer = SimpleNamespace(
            head_dim=3,
            n_heads=2,
            use_dsa_indexer_fusion=True,
            wk_weights_proj=MagicMock(),
        )
        x, kw = torch.zeros(4, 8), torch.arange(20.0).view(4, 5)
        slot = MagicMock(return_value=kw)
        with get_forward().scoped(
            megakernel_slots=MegakernelSlots(indexer_key_gate=slot)
        ):
            key, gate = Indexer._fused_k_weights(indexer, x)
        slot.assert_called_once_with(indexer, x)
        indexer.wk_weights_proj.assert_not_called()
        self.assertTrue(torch.equal(key, kw[:, :3]))
        self.assertTrue(torch.equal(gate, kw[:, 3:]))

        indexer.wk_weights_proj.return_value = (kw + 1,)
        key, _ = Indexer._fused_k_weights(indexer, x)
        self.assertTrue(torch.equal(key, kw[:, :3] + 1))

    def test_input_left_on_the_slice_has_no_stock_key_gate(self):
        """An attention input left on this rank's attention-TP slice holds only
        some of the rows, so the indexer's own GEMM must not run on it."""
        indexer = SimpleNamespace(
            head_dim=3,
            n_heads=2,
            use_dsa_indexer_fusion=True,
            wk_weights_proj=MagicMock(),
        )
        on_slices = AttentionInputs(
            torch.zeros(2, 8), None, lambda h, fb: h, on_attn_tp_slices=True
        )
        slots = MegakernelSlots(attn_input_on_slices=True)
        with (
            get_forward().scoped(megakernel_slots=slots, attn_inputs=on_slices),
            self.assertRaisesRegex(RuntimeError, "attention-TP slice"),
        ):
            Indexer._fused_k_weights(indexer, torch.zeros(2, 8))
        indexer.wk_weights_proj.assert_not_called()


class TestTopkV2PagedKernel(CustomTestCase):
    def test_a_given_kernel_runs_the_v2_paged_route_with_sglangs_operands(self):
        """The indexer's paged top-k hands a megakernel's kernel exactly what the v2
        route hands its own: the scores, lengths, compact page table, output, page
        size and per-forward plan."""
        metadata = SimpleNamespace(
            real_page_table=torch.zeros((2, 1), dtype=torch.int32),
            topk_v2_plan=torch.zeros(3, dtype=torch.int32),
            page_size=64,
        )
        logits, lengths = torch.zeros((2, 8)), torch.tensor([5, 6], dtype=torch.int32)
        kernel = MagicMock()
        with (
            envs.SGLANG_DSA_FUSE_TOPK.override(True),
            envs.SGLANG_OPT_USE_TOPK_V2.override(True),
        ):
            out = DSATopKBackend.SGL_KERNEL.topk_transform(
                logits=logits,
                lengths=lengths,
                topk=4,
                topk_transform_method=TopkTransformMethod.PAGED,
                attn_metadata=metadata,
                paged_v2_kernel=kernel,
            )
        args = kernel.call_args.args
        self.assertIs(args[0], logits)
        self.assertIs(args[1], lengths)
        self.assertIs(args[2], metadata.real_page_table)
        self.assertIs(args[3], out)
        self.assertEqual(out.shape, (2, 4))
        self.assertEqual(args[4:], (64, metadata.topk_v2_plan))

    def test_batch_invariant_mode_keeps_the_stock_kernel(self):
        """Its result is ordered by the raw indices, which a given kernel lacks."""
        metadata = SimpleNamespace(
            real_page_table=torch.zeros((1, 1), dtype=torch.int32),
            topk_v2_plan=torch.zeros(2, dtype=torch.int32),
            page_size=64,
        )

        def stock(scores, lens, table, out, page_size, plan, *, out_raw_indices, **_):
            out_raw_indices.copy_(torch.tensor([[7, 2, 5, -1]]))
            out.copy_(torch.tensor([[107, 102, 105, -1]]))

        kernel = MagicMock()
        module = "sglang.srt.layers.attention.dsa.dsa_topk_backend"
        with (
            envs.SGLANG_DSA_FUSE_TOPK.override(True),
            envs.SGLANG_OPT_USE_TOPK_V2.override(True),
            patch(f"{module}.is_batch_invariant_mode_enabled", return_value=True),
            patch(
                "sglang.kernels.ops.attention.dsv4.topk.topk_transform_paged_v2", stock
            ),
        ):
            out = DSATopKBackend.SGL_KERNEL.topk_transform(
                logits=torch.zeros((1, 8)),
                lengths=torch.tensor([8], dtype=torch.int32),
                topk=4,
                topk_transform_method=TopkTransformMethod.PAGED,
                attn_metadata=metadata,
                paged_v2_kernel=kernel,
            )
        self.assertEqual(out.tolist(), [[102, 105, 107, -1]])
        kernel.assert_not_called()


def _indexer_metadata(num_reqs=3, rows_per_req=2):
    """A decode-verify batch: request r has KV length 10 * (r + 1), and its rows the
    lengths 10 * (r + 1) - rows_per_req + 1 + j."""
    rows = num_reqs * rows_per_req
    lens = torch.tensor([10 * (r + 1) for r in range(num_reqs)], dtype=torch.int32)
    expanded = (
        lens.repeat_interleave(rows_per_req)
        - rows_per_req
        + 1
        + torch.arange(rows_per_req, dtype=torch.int32).repeat(num_reqs)
    )
    attn = DSAMetadata(
        page_size=64,
        cache_seqlens_int32=lens,
        max_seq_len_q=rows_per_req,
        max_seq_len_k=int(lens.max()),
        cu_seqlens_q=torch.arange(0, rows + 1, rows_per_req, dtype=torch.int32),
        cu_seqlens_k=torch.zeros(num_reqs + 1, dtype=torch.int32),
        page_table_1=torch.zeros(rows, 64, dtype=torch.int32),
        real_page_table=torch.arange(rows, dtype=torch.int32).view(-1, 1) * 100,
        dsa_cache_seqlens_int32=expanded,
        dsa_cu_seqlens_q=torch.arange(rows + 1, dtype=torch.int32),
        dsa_cu_seqlens_k=torch.zeros(rows + 1, dtype=torch.int32),
        dsa_extend_seq_lens_list=[rows_per_req] * num_reqs,
        dsa_seqlens_expanded=expanded,
        topk_v2_plan=torch.zeros(rows + 1, 2, dtype=torch.int32),
    )
    ctx_lens_2d = expanded.view(num_reqs, rows_per_req)
    return DSAIndexerMetadata(
        attn_metadata=attn,
        topk_transform_method=TopkTransformMethod.PAGED,
        paged_mqa_ctx_lens_2d=ctx_lens_2d,
        paged_mqa_schedule_metadata=torch.zeros(4, 2, dtype=torch.int32),
    )


class TestIndexerRequestSplit(CustomTestCase):
    def _select(self, metadata, *, logits_backend="auto", **kwargs):
        schedules, plans = [], []

        def schedule_fn(ctx_lens_2d, block_kv, num_sms):
            schedules.append((ctx_lens_2d, block_kv, num_sms))
            return torch.ones(num_sms + 1, 2, dtype=torch.int32)

        def plan_topk_v2(seq_lens, *, out=None):
            plans.append((seq_lens, out))
            return torch.zeros(seq_lens.shape[0] + 1, 2, dtype=torch.int32)

        with (
            patch(
                "sglang.srt.layers.attention.dsa.utils."
                "resolve_paged_mqa_logits_metadata_fn",
                return_value=schedule_fn,
            ),
            patch("sglang.kernels.ops.attention.dsv4.topk.plan_topk_v2", plan_topk_v2),
            get_context().override_server_args(
                dsa_paged_mqa_logits_backend=logits_backend
            ),
        ):
            local = metadata.select_requests(
                req_idx=torch.tensor([2, 0]),
                req_pad=torch.tensor([False, True]),
                row_idx=torch.tensor([4, 5, 0, 1]),
                row_pad=torch.tensor([False, False, True, True]),
                rows_per_req=2,
                num_sms=8,
                **kwargs,
            )
        return local, schedules, plans

    def test_the_selection_is_the_paged_top_k_of_those_requests(self):
        metadata = _indexer_metadata()
        source = metadata.attn_metadata
        out = torch.empty(2, dtype=torch.int32)
        local, schedules, plans = self._select(
            metadata, out={"cache_seqlens_int32": out}
        )
        attn = local.attn_metadata
        self.assertIs(attn.cache_seqlens_int32, out)
        self.assertEqual(attn.cache_seqlens_int32.tolist(), [30, 0])  # pad: length 0
        self.assertEqual(attn.dsa_seqlens_expanded.tolist(), [29, 30, 0, 0])
        self.assertEqual(attn.real_page_table.view(-1).tolist(), [400, 500, 0, 100])
        # The DeepGEMM route needs q_offset // requests == rows a request.
        self.assertEqual(attn.dsa_extend_seq_lens_list, [2, 2])
        self.assertEqual(local.paged_mqa_ctx_lens_2d.tolist(), [[29, 30], [0, 0]])
        ((ctx, block_kv, num_sms),) = schedules
        self.assertIs(ctx, local.paged_mqa_ctx_lens_2d)
        self.assertEqual((block_kv, num_sms), (64, 8))
        ((plan_lens, _),) = plans
        self.assertIs(plan_lens, attn.dsa_seqlens_expanded)
        # Both levels carry the selection; only the v2 PAGED route may read it.
        self.assertIs(attn.paged_mqa_ctx_lens_2d, local.paged_mqa_ctx_lens_2d)
        self.assertIs(
            attn.paged_mqa_schedule_metadata, local.paged_mqa_schedule_metadata
        )
        self.assertIsNone(attn.page_table_1)
        self.assertIs(attn.cu_seqlens_q, source.cu_seqlens_q)
        self.assertEqual(source.cache_seqlens_int32.tolist(), [10, 20, 30])

        # DeepGEMM's schedule would pass for FlashInfer's, whose kernel builds its own.
        local, _, _ = self._select(metadata, logits_backend="flashinfer")
        self.assertIsNone(local.paged_mqa_schedule_metadata)
        self.assertIsNone(local.attn_metadata.paged_mqa_schedule_metadata)
        self.assertEqual(local.paged_mqa_ctx_lens_2d.tolist(), [[29, 30], [0, 0]])

        with self.assertRaisesRegex(ValueError, "indexer_page_table has 5 rows"):
            self._select(
                dataclasses.replace(
                    metadata, indexer_page_table=torch.zeros(5, 1, dtype=torch.int32)
                )
            )

    def test_the_v2_paged_top_k_runs_on_the_selection(self):
        """Without page_table_1, the selection's top-k takes the v2 PAGED route on the
        selected page table, lengths and plan."""
        local, _, _ = self._select(_indexer_metadata())
        kernel = MagicMock()
        with (
            envs.SGLANG_DSA_FUSE_TOPK.override(True),
            envs.SGLANG_OPT_USE_TOPK_V2.override(True),
        ):
            local.topk_transform(torch.zeros(4, 64), topk=4, paged_v2_kernel=kernel)
        attn = local.attn_metadata
        args = kernel.call_args.args
        self.assertIs(args[1], attn.dsa_seqlens_expanded)
        self.assertIs(args[2], attn.real_page_table)
        self.assertEqual(args[4:], (64, attn.topk_v2_plan))

    def test_a_covered_step_takes_the_slots_top_k(self):
        topk = torch.zeros(4, 8, dtype=torch.int32)
        slot = MagicMock(return_value=topk)
        with get_forward().scoped(
            megakernel_slots=MegakernelSlots(indexer_paged_topk=slot)
        ):
            got = dsa_indexer._megakernel_indexer_paged_topk(indexer=None, layer_id=3)
        self.assertIs(got, topk)
        slot.assert_called_once_with(indexer=None, layer_id=3)
        self.assertIsNone(
            dsa_indexer._megakernel_indexer_paged_topk(indexer=None, layer_id=3)
        )


class _OProj:
    """Stands in for RowParallelLinear: returns (3 * x, None)."""

    def __init__(self, reduce_results=False, use_decode_attn_tp=False):
        self.reduce_results = reduce_results
        self.use_decode_attn_tp = use_decode_attn_tp

    def __call__(self, x):
        return x * 3, None


class _LoraOProj:
    """Stands in for a LoRA wrapper around o_proj, which is no RowParallelLinear."""

    reduce_results = False
    use_decode_attn_tp = False

    def __call__(self, x):
        return x * 3, None


class TestAttentionOutputProjection(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def _finish(self, o_proj, slot, next_skip_topk=None):
        module = SimpleNamespace(o_proj=o_proj, next_skip_topk=next_skip_topk)
        slots = MegakernelSlots(attention_output_projection=slot)
        with (
            patch.object(forward_mla, "RowParallelLinear", _OProj),
            get_forward().scoped(megakernel_slots=slots),
        ):
            return forward_mla._finish_absorb_output(
                module, torch.ones(2, 4), None, "topk"
            )

    def test_the_slot_replaces_an_o_proj_that_leaves_its_sum_to_the_boundary(self):
        pushed = torch.zeros(2, 4)
        slot = MagicMock(return_value=pushed)
        self.assertIs(self._finish(_OProj(), slot), pushed)
        self.assertEqual(self._finish(_OProj(), slot, next_skip_topk=True)[1], "topk")

        # An o_proj that completes its own sum, or a LoRA wrapper that adds its
        # delta, keeps the stock projection; so does a declining slot.
        slot.reset_mock()
        stock = torch.full((2, 4), 3.0)
        for o_proj in (
            _OProj(reduce_results=True),
            _OProj(use_decode_attn_tp=True),
            _LoraOProj(),
        ):
            with self.subTest(o_proj=o_proj):
                torch.testing.assert_close(self._finish(o_proj, slot), stock)
        slot.assert_not_called()
        torch.testing.assert_close(self._finish(_OProj(), lambda m, x: None), stock)


if __name__ == "__main__":
    unittest.main()
