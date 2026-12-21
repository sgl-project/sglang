"""gfx950 DSA target verify: the sparse-attention input pack in forward_extend.

The packed path must hand TileLang the tensors the separate launches produce
(transform_index_page_table_prefill, the 64-column padding, the FP8 query
cast), and every guard must fall back to those launches.
"""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.layers.attention.dsa_backend as dsa_backend
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=180, suite="base-b-test-1-gpu-small-amd-mi35x")

# GLM-5.3-Flash at TP4 with EAGLE 5 steps / 6 draft tokens
HEADS, DIM, DRAFT_TOKENS = 16, 512, 6
INDEX_TOPK, INDEX_KPOOL = 2048, 4
TOPK_WIDTH = INDEX_TOPK + INDEX_KPOOL - 1
PADDED_TOPK = 2112
KV_SLOTS = 16384
FP8 = torch.float8_e4m3fn
CONTEXTS = [1, 64, 65, 2048, 2051, 2052, 8193, 70000]


def _bytes_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
    )


def _routed(pool):
    """A stand-in pool whose layers its own plain router hands out."""
    pool.start_layer, pool.layer_transfer_counter = 0, None
    pool.layer_router = PlainPoolRouter(pool, IdSpaceKind.FULL)
    return pool


def _query(rows):
    return torch.randn(rows, HEADS * DIM, device="cuda", dtype=torch.bfloat16)


def _query_heads_first(rows):
    """The serving layout of the absorbed query: a rows-first view of a
    contiguous [heads, rows, dim] tensor, handed over with a separate q_rope."""
    return torch.randn(HEADS, rows, DIM, device="cuda", dtype=torch.bfloat16).transpose(
        0, 1
    )


def _topk_indices(rows, context):
    """Row r sees context - rows + 1 + r tokens and selects up to TOPK_WIDTH."""
    topk_indices = torch.full((rows, TOPK_WIDTH), -1, device="cuda", dtype=torch.int32)
    for r in range(rows):
        visible = max(context - rows + 1 + r, 1)
        count = min(visible, TOPK_WIDTH)
        topk_indices[r, :count] = torch.randperm(visible, device="cuda")[:count].int()
        topk_indices[r, 0] = visible - 1
    return topk_indices


def _metadata(rows, context, per_row_lens=True):
    """Target-verify metadata: an expanded page table, one cu_seqlens_q step per
    row; the CUDA-graph path lists one extend length per row, eager one per request."""
    return SimpleNamespace(
        page_table_1=torch.randint(
            0, KV_SLOTS, (rows, context), device="cuda", dtype=torch.int32
        ),
        cu_seqlens_q=torch.arange(rows + 1, device="cuda", dtype=torch.int32),
        dsa_extend_seq_lens_list=(
            [1] * rows if per_row_lens else [DRAFT_TOKENS] * (rows // DRAFT_TOKENS)
        ),
        dcp_gathered_prefill=False,
        max_seq_len_k=context,
        topk_indices_offset=None,
    )


def _backend_config(**overrides):
    config = dict(
        device=torch.device("cuda"),
        dsa_prefill_impl="tilelang",
        dsa_decode_impl="tilelang",
        kv_cache_dtype=FP8,
        qk_rope_head_dim=0,
        speculative_num_draft_tokens=DRAFT_TOKENS,
        use_fused_topk=False,
        hisparse_coordinator=None,
        attn_dcp_size=1,
        attn_dcp_rank=0,
        dsa_shards_index_k=False,
        dsa_index_topk=INDEX_TOPK,
        dsa_index_kpool=INDEX_KPOOL,
        dsa_kv_cache_store_fp8=False,
        use_mha=False,
    )
    config.update(overrides)
    return config


class _VerifyRouteBackend(DeepseekSparseAttnBackend):
    """DeepseekSparseAttnBackend over the attributes forward_extend reads on its
    tilelang target-verify route. The real constructor needs a model runner."""

    def __init__(self, **attrs):
        self.__dict__.update(attrs)


def _backend(metadata, kv, **overrides):
    """The attributes forward_extend reads on its tilelang target-verify route."""
    from sglang.srt.layers.attention.dsa import dsa_backend_hip

    backend = _VerifyRouteBackend(
        **_backend_config(**overrides),
        forward_metadata=metadata,
        token_to_kv_pool=_routed(SimpleNamespace(get_key_buffer=lambda _: kv)),
    )
    backend._verify_input_pack_table = dsa_backend_hip.init_verify_input_pack(backend)
    return backend


def _max_rows():
    """The largest verify batch the dispatch packs, in query rows."""
    from sglang.srt.layers.attention.dsa import dsa_backend_hip

    return dsa_backend_hip._VERIFY_INPUT_PACK_MAX_ROWS


def _forward(backend, q, topk_indices, mode=ForwardMode.TARGET_VERIFY, split=False):
    layer = SimpleNamespace(
        layer_id=0,
        is_cross_attention=False,
        tp_q_head_num=HEADS,
        head_dim=DIM,
        v_head_dim=DIM,
        scaling=DIM**-0.5,
    )
    batch = SimpleNamespace(forward_mode=mode)
    kwargs = dict(topk_indices=topk_indices)
    if split:
        # the caller's (q_nope, q_rope) form; a NoPE rope is zero columns wide
        kwargs["q_rope"] = q.new_empty(q.shape[0], HEADS, 0)
    return backend.forward_extend(q, None, None, layer, batch, **kwargs)


@contextmanager
def _spies():
    """(the pack, main's page-table transform, the TileLang attention) as spies."""
    from sglang.kernels.ops.attention.dsa import tilelang_kernel
    from sglang.srt.layers.attention.dsa import dsa_backend_hip

    with (
        patch.object(
            dsa_backend_hip,
            "dsa_verify_input_pack",
            wraps=dsa_backend_hip.dsa_verify_input_pack,
        ) as pack,
        patch.object(
            dsa_backend,
            "transform_index_page_table_prefill",
            wraps=dsa_backend.transform_index_page_table_prefill,
        ) as transform,
        patch.object(
            tilelang_kernel,
            "tilelang_sparse_fwd",
            wraps=tilelang_kernel.tilelang_sparse_fwd,
        ) as attention,
    ):
        yield pack, transform, attention


@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx95_supported(), "requires gfx950"
)
class TestDsaVerifyInputPackGfx950(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.kv = torch.randn(KV_SLOTS, 1, DIM, device="cuda", dtype=torch.bfloat16).to(
            FP8
        )

    def tearDown(self):
        torch.cuda.empty_cache()

    def _run_packed(self, backend, q, topk_indices, **kwargs):
        with _spies() as (pack, transform, attention):
            out = _forward(backend, q, topk_indices, **kwargs)
        self.assertEqual(pack.call_count, 1)
        self.assertEqual(transform.call_count, 0)
        self.assertEqual(attention.call_count, 1)
        return out, attention.call_args.kwargs

    def _run_separate(self, backend, q, topk_indices, **kwargs):
        """The launches main runs, asserted to be the ones that ran."""
        with _spies() as (pack, transform, attention):
            out = _forward(backend, q, topk_indices, **kwargs)
        self.assertEqual(pack.call_count, 0)
        self.assertEqual(transform.call_count, 1)
        self.assertEqual(attention.call_count, 1)
        return out, attention.call_args.kwargs

    def _assert_same_attention(self, packed, separate):
        (packed_out, packed_args), (separate_out, separate_args) = packed, separate
        # the separate path hands tilelang_sparse_fwd the BF16 query and casts inside
        self.assertEqual(separate_args["q"].dtype, torch.bfloat16)
        self.assertTrue(
            _bytes_equal(packed_args["q"], separate_args["q"].to(self.kv.dtype))
        )
        self.assertTrue(packed_args["q"].is_contiguous())
        self.assertEqual(packed_args["indices"].shape[1:], (1, PADDED_TOPK))
        self.assertTrue(_bytes_equal(packed_args["indices"], separate_args["indices"]))
        self.assertIs(packed_args["kv"], separate_args["kv"])
        self.assertEqual(packed_args["sm_scale"], separate_args["sm_scale"])
        self.assertEqual(packed_args["d_v"], separate_args["d_v"])
        self.assertTrue(_bytes_equal(packed_out, separate_out))

    @torch.no_grad()
    def test_packed_path_feeds_tilelang_the_same_tensors(self):
        # 1 to 8 requests at every context, and the largest packed batch
        sizes = [
            (requests * DRAFT_TOKENS, c) for requests in (1, 2, 3, 8) for c in CONTEXTS
        ]
        sizes.append((_max_rows(), 8193))
        for rows, context in sizes:
            for per_row_lens, split, heads_first in (
                (True, False, False),
                (False, False, False),
                (True, True, False),
                # the form GLM-5.3-Flash target verify hands over in serving
                (True, True, True),
            ):
                with self.subTest(
                    rows=rows,
                    context=context,
                    per_row_lens=per_row_lens,
                    split=split,
                    heads_first=heads_first,
                ):
                    metadata = _metadata(rows, context, per_row_lens)
                    backend = _backend(metadata, self.kv)
                    self.assertIsNotNone(backend._verify_input_pack_table)
                    q = _query_heads_first(rows) if heads_first else _query(rows)
                    self.assertEqual(q.is_contiguous(), not heads_first)
                    topk_indices = _topk_indices(rows, context)

                    packed = self._run_packed(backend, q, topk_indices, split=split)
                    backend._verify_input_pack_table = None
                    separate = self._run_separate(backend, q, topk_indices, split=split)
                    self._assert_same_attention(packed, separate)
                    self.assertEqual(packed[0].shape, (rows, HEADS, DIM))

    @torch.no_grad()
    def test_cuda_graph_replay_matches_eager_separate_launches(self):
        """A verify layer captured with the pack and replayed over rewritten
        buffers equals the eager separate launches on the same buffers."""
        context = 9000
        # the last case is the serving form: a heads-first query and a separate q_rope
        for requests, serving_form in (
            (1, False),
            (2, False),
            (3, False),
            (8, False),
            (2, True),
        ):
            rows = requests * DRAFT_TOKENS
            with self.subTest(requests=requests, serving_form=serving_form):
                metadata = _metadata(rows, context)
                backend = _backend(metadata, self.kv)
                reference = _backend(metadata, self.kv)
                reference._verify_input_pack_table = None
                q = _query_heads_first(rows) if serving_form else _query(rows)
                topk_indices = _topk_indices(rows, context)
                # compile both paths outside the capture
                _forward(backend, q, topk_indices, split=serving_form)
                _forward(reference, q, topk_indices, split=serving_form)
                torch.cuda.synchronize()

                graph = torch.cuda.CUDAGraph()
                with _spies() as (pack, transform, _), torch.cuda.graph(graph):
                    captured = _forward(backend, q, topk_indices, split=serving_form)
                self.assertEqual((pack.call_count, transform.call_count), (1, 0))

                for step, live_context in enumerate((context, 1, 2051, 300)):
                    q.copy_(_query(rows).view(q.shape))
                    topk_indices.copy_(_topk_indices(rows, live_context))
                    metadata.page_table_1.random_(0, KV_SLOTS)
                    graph.replay()
                    torch.cuda.synchronize()
                    expected, _ = self._run_separate(
                        reference, q, topk_indices, split=serving_form
                    )
                    self.assertTrue(_bytes_equal(captured, expected), f"{step=}")

    @torch.no_grad()
    def test_forward_extend_guards_take_the_separate_launches(self):
        rows = DRAFT_TOKENS
        metadata = _metadata(rows, 5000)
        q, topk_indices = _query(rows), _topk_indices(rows, 5000)

        with self.subTest("draft extend is not target verify"):
            backend = _backend(metadata, self.kv)
            self._run_separate(
                backend, q, topk_indices, mode=ForwardMode.DRAFT_EXTEND_V2
            )

        with self.subTest("a verify batch past the packed sizes"):
            more_rows = _max_rows() + DRAFT_TOKENS
            backend = _backend(_metadata(more_rows, 5000), self.kv)
            self.assertIsNotNone(backend._verify_input_pack_table)
            self._run_separate(
                backend, _query(more_rows), _topk_indices(more_rows, 5000)
            )

        with self.subTest("another decode backend"):
            from sglang.kernels.ops.attention.dsa import triton_sparse_mla

            # a k-pool tail is TileLang-only, so this route is an unpooled model's
            backend = _backend(metadata, self.kv, dsa_index_kpool=1)
            self.assertIsNotNone(backend._verify_input_pack_table)
            backend.dsa_decode_impl = "triton"
            sentinel = torch.zeros(1, rows, HEADS, DIM, device="cuda")
            with (
                _spies() as (pack, transform, attention),
                patch.object(
                    triton_sparse_mla,
                    "triton_sparse_mla_fwd",
                    MagicMock(return_value=sentinel),
                ) as triton_attention,
            ):
                out = _forward(backend, q, topk_indices)
            self.assertEqual(out.shape, (rows, HEADS, DIM))
            self.assertEqual((pack.call_count, transform.call_count), (0, 1))
            self.assertEqual(
                (attention.call_count, triton_attention.call_count), (0, 1)
            )

        with self.subTest("a top-k transform other than PAGED"):
            ragged = _metadata(rows, 5000)
            ragged.topk_indices_offset = torch.zeros(
                rows, device="cuda", dtype=torch.int32
            )
            backend = _backend(ragged, self.kv)
            self.assertIsNotNone(backend._verify_input_pack_table)
            backend.get_topk_transform_method = lambda _mode: TopkTransformMethod.RAGGED
            # The RAGGED route builds no page table, so forward_extend's tilelang
            # branch has none to pass: reaching that branch is the evidence that
            # the pack stayed out and the RAGGED offsets ran.
            with (
                _spies() as (pack, transform, attention),
                self.assertRaisesRegex(UnboundLocalError, "page_table_1"),
            ):
                _forward(backend, q, topk_indices)
            self.assertEqual(
                (pack.call_count, transform.call_count, attention.call_count),
                (0, 0, 0),
            )

    def test_backend_config_guards(self):
        from sglang.srt.layers.attention.dsa import dsa_backend_hip

        def table(**overrides):
            return dsa_backend_hip.init_verify_input_pack(
                SimpleNamespace(**_backend_config(**overrides))
            )

        built = table()
        self.assertEqual((built.shape, built.dtype), ((65536,), torch.uint8))
        # one table per device and dtype, whichever backend asks
        self.assertIs(table(), built)

        for name, overrides in (
            ("BF16 cache", dict(kv_cache_dtype=torch.bfloat16)),
            ("gfx942's FP8 dtype", dict(kv_cache_dtype=torch.float8_e4m3fnuz)),
            ("decode backend", dict(dsa_decode_impl="triton")),
            ("RoPE query", dict(qk_rope_head_dim=64)),
            ("no speculative decoding", dict(speculative_num_draft_tokens=None)),
            ("zero draft tokens", dict(speculative_num_draft_tokens=0)),
            ("fused top-k", dict(use_fused_topk=True)),
            ("hisparse", dict(hisparse_coordinator=object())),
            ("DCP", dict(attn_dcp_size=2)),
            ("sharded index-K", dict(dsa_shards_index_k=True)),
        ):
            with self.subTest(name):
                self.assertIsNone(table(**overrides))
        with (
            self.subTest("not gfx950"),
            patch.object(dsa_backend_hip, "_is_gfx95", False),
        ):
            self.assertIsNone(table())

    def test_call_guards(self):
        """pack_tilelang_verify_inputs returns None, without a launch, for
        every input the pack does not reproduce."""
        from sglang.srt.layers.attention.dsa import dsa_backend_hip

        rows, context = 2 * DRAFT_TOKENS, 5000

        def call(mutate=None, rows=rows):
            metadata = _metadata(rows, context)
            args = SimpleNamespace(
                backend=SimpleNamespace(**_backend_config()),
                q_nope=_query(rows).view(rows, HEADS, DIM),
                q_rope=torch.empty(rows, HEADS, 0, device="cuda", dtype=torch.bfloat16),
                kv=self.kv,
                topk_indices=_topk_indices(rows, context),
                metadata=metadata,
            )
            args.backend._verify_input_pack_table = (
                dsa_backend_hip.init_verify_input_pack(args.backend)
            )
            if mutate is not None:
                mutate(args)
            with patch.object(
                dsa_backend_hip,
                "dsa_verify_input_pack",
                wraps=dsa_backend_hip.dsa_verify_input_pack,
            ) as pack:
                result = dsa_backend_hip.pack_tilelang_verify_inputs(
                    args.backend,
                    args.q_nope,
                    args.q_rope,
                    args.kv,
                    args.topk_indices,
                    args.metadata,
                )
            return result, pack.call_count

        result, launches = call()
        self.assertEqual(launches, 1)
        q_fp8, page_table_1 = result
        self.assertEqual((q_fp8.dtype, q_fp8.shape), (FP8, (rows, HEADS, DIM)))
        self.assertEqual(page_table_1.shape, (rows, PADDED_TOPK))

        # the row cap: packed up to it, not past it
        max_rows = _max_rows()
        self.assertEqual(call(rows=max_rows)[1], 1)
        self.assertEqual(call(rows=max_rows + 1), (None, 0))
        self.assertEqual(call(rows=max_rows + DRAFT_TOKENS), (None, 0))

        # a query in any dense layout is packed: the serving form (a rows-first
        # view of a [heads, rows, dim] tensor) and a strided slice
        layouts = {
            "heads first": lambda q: q.transpose(0, 1).contiguous().transpose(0, 1),
            "every other element": lambda q: q.repeat(1, 1, 2)[:, :, ::2],
        }
        for name, layout in layouts.items():
            with self.subTest(layout=name):
                seen = {}

                def relayout(args, layout=layout, seen=seen):
                    args.q_nope = seen["q"] = layout(args.q_nope)

                result, launches = call(relayout)
                self.assertEqual(launches, 1)
                self.assertFalse(seen["q"].is_contiguous())
                self.assertTrue(result[0].is_contiguous())
                self.assertTrue(_bytes_equal(result[0], seen["q"].to(FP8)))

        def set_attr(owner, name, value):
            return lambda args: setattr(getattr(args, owner), name, value(args))

        def replace(name, value):
            return lambda args: setattr(args, name, value(args))

        def empty_batch(args):
            args.q_nope, args.q_rope = args.q_nope[:0], args.q_rope[:0]
            args.topk_indices = args.topk_indices[:0]
            args.metadata.dsa_extend_seq_lens_list = []

        cases = {
            "no cast table": set_attr(
                "backend", "_verify_input_pack_table", lambda a: None
            ),
            "no top-k": replace("topk_indices", lambda a: None),
            "no page table": set_attr("metadata", "page_table_1", lambda a: None),
            "no cu_seqlens_q": set_attr("metadata", "cu_seqlens_q", lambda a: None),
            "no extend lens": set_attr(
                "metadata", "dsa_extend_seq_lens_list", lambda a: None
            ),
            "empty batch": empty_batch,
            "RoPE columns": replace(
                "q_rope", lambda a: a.q_nope.new_zeros(rows, HEADS, 64)
            ),
            "fp32 query": replace("q_nope", lambda a: a.q_nope.float()),
            "2-D query": replace("q_nope", lambda a: a.q_nope.reshape(rows, -1)),
            "bf16 cache": replace("kv", lambda a: a.kv.to(torch.bfloat16)),
            "int64 top-k": replace("topk_indices", lambda a: a.topk_indices.long()),
            "fewer top-k rows": replace("topk_indices", lambda a: a.topk_indices[:-1]),
            "1-D top-k": replace("topk_indices", lambda a: a.topk_indices[0]),
            "short page table": set_attr(
                "metadata", "page_table_1", lambda a: a.metadata.page_table_1[:-1]
            ),
            "int64 page table": set_attr(
                "metadata", "page_table_1", lambda a: a.metadata.page_table_1.long()
            ),
            "int64 cu_seqlens_q": set_attr(
                "metadata", "cu_seqlens_q", lambda a: a.metadata.cu_seqlens_q.long()
            ),
            "strided cu_seqlens_q": set_attr(
                "metadata",
                "cu_seqlens_q",
                lambda a: torch.arange(
                    2 * (rows + 1), device="cuda", dtype=torch.int32
                )[::2],
            ),
            "cu_seqlens_q of another batch": set_attr(
                "metadata", "cu_seqlens_q", lambda a: a.metadata.cu_seqlens_q[:-1]
            ),
            "masked rows": set_attr(
                "metadata", "dsa_extend_seq_lens_list", lambda a: [1] * (rows - 1)
            ),
            "top-k on another device": replace(
                "topk_indices", lambda a: a.topk_indices.cpu()
            ),
        }
        for name, mutate in cases.items():
            with self.subTest(name):
                self.assertEqual(call(mutate), (None, 0))


if __name__ == "__main__":
    unittest.main()
