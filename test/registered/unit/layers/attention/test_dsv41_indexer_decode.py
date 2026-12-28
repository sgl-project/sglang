"""On SM90 the index layers of a DeepSeek-V4.1 DSpark verify step of 4 or 6 rows
per request run the dedicated verify kernels; every other call, and a process
whose shapes the kernels do not cover, keeps the generic path. All three layer
kinds take the kernels at the page table widths of the served context lengths,
and the op refuses positions past its bitmaps."""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention.dsv4 import indexer_decode_sm90 as kernels
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsv4.metadata import expand_index_page_table
from sglang.srt.layers.attention.dsv4.v41_indexer import verify_sm90
from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import (
    BlockIds,
    DenseBlocksBackend,
)
from sglang.srt.layers.attention.dsv4.v41_indexer.full_topk import FullTopKIndexer
from sglang.srt.layers.attention.dsv4.v41_indexer.selector import TopKSelector
from sglang.srt.layers.attention.dsv4.v41_indexer.types import DecodeInputs
from sglang.srt.mem_cache.allocation_sizing import get_req_to_token_row_width
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-large")

SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
COLS = 1 << 15  # req_to_token width: the narrowest context the kernels take at ratio 2
SOURCE_LAYER, CONSUMER_LAYER, FULL_LAYER = 20, 24, 2


class _Indexer:
    """The projections of DeepseekV41Indexer as identities: the test feeds queries and head weights directly."""

    index_topk, n_heads, index_head_dim = 512, 32, 128

    def queries(self, q_lora, freqs_cis):
        return q_lora

    def head_weights(self, x):
        return x


class _Pool:
    def __init__(self, tables):
        self.tables = tables

    def get_index_k_with_scale_buffer(self, layer_id):
        return self.tables[2 if layer_id == FULL_LAYER else 1]


def _dspark(rows_per_request, mode="null"):
    """A DSpark server's config with this many verify rows per request (256-token KV pages)."""
    return get_context().override_server_args(
        speculative_algorithm="DSPARK",
        speculative_num_draft_tokens=rows_per_request,
        page_size=256,
        disaggregation_mode=mode,
    )


def _inputs(*, layer, page_table, req, pos, q, w, freqs, rows_per_request, **kw):
    ratio = 2 if layer == FULL_LAYER else 1
    md = SimpleNamespace(
        rows_per_request=rows_per_request,
        compressed_page_size=64,
        page_table=page_table,
        max_compressed_seq_len=freqs // ratio,
    )
    return DecodeInputs(
        indexer=_Indexer(),
        layer_id=layer,
        compress_ratio=ratio,
        freqs_cis=torch.zeros((freqs, 1), device=q.device),
        x=w,
        q_lora=q,
        positions=pos,
        req_rows=req,
        paged_metadata=md,
        out_page_indices=torch.full(
            (q.shape[0], 512), -1, dtype=torch.int32, device=q.device
        ),
        **kw,
    )


class _Batch:
    """A dense verify batch: requests of consecutive rows on random FP4 index-K pages."""

    def __init__(self, lens, rows_per_request):
        dev, g = torch.device("cuda"), torch.Generator("cuda").manual_seed(len(lens))
        self.nr, n = rows_per_request, len(lens)
        rows = n * rows_per_request
        self.r2t = torch.zeros((n + 1, COLS), dtype=torch.int32, device=dev)
        for i in range(n):
            self.r2t[i + 1] = (
                torch.arange(COLS, device=dev, dtype=torch.int32) + i * COLS
            )
        tables = {}
        for ratio in (1, 2):
            pages = n * COLS // ratio // 64
            t = torch.randint(
                0, 256, (pages, 4352), dtype=torch.uint8, device=dev, generator=g
            )
            t[:, 4096:] = torch.randint(
                118, 124, (pages, 256), dtype=torch.uint8, device=dev, generator=g
            )
            tables[ratio] = t
        self.pool = _Pool(tables)
        self.req = torch.arange(1, n + 1, device=dev).repeat_interleave(
            rows_per_request
        )
        self.pos = torch.cat(
            [torch.arange(rows_per_request, device=dev) + m - 1 for m in lens]
        )
        self.q = (torch.randn((rows, 32, 128), device=dev, generator=g) * 2).to(
            torch.bfloat16
        )
        self.w = (torch.randn((rows, 32), device=dev, generator=g) * 0.02).to(
            torch.bfloat16
        )

    def inputs(self, layer, *, is_verify=True, rows_per_request=None):
        ratio = 2 if layer == FULL_LAYER else 1
        page_table = (self.r2t[self.req][:, :: 64 * ratio] // (64 * ratio)).contiguous()
        return _inputs(
            layer=layer,
            page_table=page_table,
            req=self.req,
            pos=self.pos,
            q=self.q if layer != CONSUMER_LAYER else self.q.roll(1, 1),
            w=self.w,
            freqs=COLS,
            rows_per_request=rows_per_request or self.nr,
            is_verify=is_verify,
        )


def _prepare(
    *,
    rows_per_request,
    mode="null",
    blocks=(2048, 8),
    context_len=COLS,
    topk=DSATopKBackend.SGL_KERNEL,
):
    """What verify_sm90.prepare enables for a backend of a DSpark server with this config."""
    with _dspark(rows_per_request, mode):
        cols = get_req_to_token_row_width(context_len)
        return verify_sm90.prepare(
            candidate_topk_blocks=blocks[0],
            candidate_block_size=blocks[1],
            req_to_token=torch.zeros((1, cols), dtype=torch.int32),
            selector=TopKSelector(topk),
        )


def _step(batch, verify_rows, **kw):
    """The three kinds of index layer of one step: (full output, published, source output, consumer output)."""
    pool, selector = batch.pool, TopKSelector(DSATopKBackend.SGL_KERNEL)
    dense = DenseBlocksBackend(
        token_to_kv_pool=pool,
        req_to_token=batch.r2t,
        candidate_topk_blocks=2048,
        candidate_block_size=8,
        use_deep_gemm_publish=True,
        use_deep_gemm_consume=False,
        selector=selector,
        verify_rows_per_request=verify_rows,
    )
    full = FullTopKIndexer(
        token_to_kv_pool=pool,
        req_to_token=batch.r2t,
        use_deep_gemm_prefill=True,
        use_deep_gemm_decode=False,
        selector=selector,
        verify_rows_per_request=verify_rows,
    )
    f, s, c = (
        batch.inputs(layer, **kw)
        for layer in (FULL_LAYER, SOURCE_LAYER, CONSUMER_LAYER)
    )
    full.topk_decode(f)
    published = dense.publish_decode(s)
    dense.consume_decode(c, published)
    return f.out_page_indices, published, s.out_page_indices, c.out_page_indices


def _kernel_args(batch, layer):
    x = batch.inputs(layer)
    return dict(
        q=x.q_lora,
        weights=x.x,
        req=x.req_rows,
        pos=x.positions,
        req_to_token=batch.r2t,
        table=batch.pool.get_index_k_with_scale_buffer(layer),
        page_table=x.paged_metadata.page_table,
        out=x.out_page_indices,
        rows_per_request=batch.nr,
    )


def _kernel_outputs(batch):
    """The same step straight through the kernels."""
    full, source, consumer = (
        _kernel_args(batch, layer)
        for layer in (FULL_LAYER, SOURCE_LAYER, CONSUMER_LAYER)
    )
    kernels.dsv41_indexer_decode_full(**full)
    published = kernels.dsv41_indexer_decode_source(**source)
    kernels.dsv41_indexer_decode_consume(published=published, **consumer)
    return full["out"], source["out"], consumer["out"]


@unittest.skipUnless(SM90, "needs an SM90 GPU")
class TestVerifyIndexerSm90Gate(CustomTestCase):
    LENS = [30000, 700, 20001]

    def test_verify_step_takes_the_kernels(self):
        for nr in kernels.ROWS_PER_REQUEST:
            with self.subTest(rows_per_request=nr):
                rows = _prepare(rows_per_request=nr)
                batch = _Batch(self.LENS, nr)
                full, published, source, consumer = _step(batch, rows)
                self.assertIsInstance(published, verify_sm90.Published)
                for got, want in zip((full, source, consumer), _kernel_outputs(batch)):
                    self.assertTrue(torch.equal(got, want))

    def test_other_calls_keep_the_generic_path(self):
        rows = _prepare(rows_per_request=4)
        batch = _Batch(self.LENS, 4)
        for kw in (dict(is_verify=False), dict(rows_per_request=1)):
            with self.subTest(**kw):
                self.assertIsInstance(_step(batch, rows, **kw)[1], BlockIds)
        many = _Batch([3000] * (kernels.MAX_REQUESTS + 1), 4)
        self.assertIsInstance(_step(many, rows)[1], BlockIds)
        self.assertIsInstance(_step(_Batch(self.LENS, 6), rows)[1], BlockIds)

    def test_unsupported_processes_keep_the_generic_path(self):
        for kw in (
            dict(mode="prefill"),
            dict(blocks=(1024, 8)),
            dict(context_len=kernels.MAX_CONTEXT + 1),
            # the kernels' own selection would replace FlashInfer's tie-break
            dict(topk=DSATopKBackend.FLASHINFER),
        ):
            with self.subTest(**kw):
                rows = _prepare(rows_per_request=4, **kw)
                self.assertIsInstance(_step(_Batch(self.LENS, 4), rows)[1], BlockIds)


class TestVerifyIndexerSm90Widths(CustomTestCase):
    """Host shapes only: runs without a GPU."""

    def test_served_context_lengths_take_the_kernels(self):
        """Odd KV page counts (200000, 96000, 32000, 500000) make the ratio-2 page table 2 mod 4 wide: the full layers
        still take the kernels; only the source needs a multiple of 4, and its width always is one."""
        table = torch.zeros((1, kernels.INDEX_K_PAGE_SIZE * 68), dtype=torch.uint8)
        odd = set()
        for nr in kernels.ROWS_PER_REQUEST:
            for context_len in (32000, 96000, 200000, 262144, 500000, 1 << 20):
                with (
                    self.subTest(rows_per_request=nr, context_len=context_len),
                    _dspark(nr),
                ):
                    r2t = torch.zeros(
                        (2, get_req_to_token_row_width(context_len)), dtype=torch.int32
                    )
                    self.assertTrue(verify_sm90._covers_context(r2t))
                    req = torch.ones(nr, dtype=torch.int64)
                    kv_pages = r2t[req][:, ::256] // 256  # the runtime's KV page table
                    q = torch.zeros((nr, 32, 128), dtype=torch.bfloat16)
                    for layer, mode in (
                        (FULL_LAYER, "full"),
                        (SOURCE_LAYER, "source"),
                        (CONSUMER_LAYER, "consume"),
                    ):
                        ratio = 2 if mode == "full" else 1
                        page_table = expand_index_page_table(
                            kv_pages,
                            full_page_size=256,
                            compress_ratio=ratio,
                            index_page_size=64,
                        )
                        if page_table.shape[1] % 4:
                            odd.add(context_len)
                        inputs = _inputs(
                            layer=layer,
                            page_table=page_table,
                            req=req,
                            pos=torch.arange(nr) + context_len - 1,
                            q=q,
                            w=q[:, :, 0],
                            freqs=r2t.shape[1],
                            rows_per_request=nr,
                            is_verify=True,
                        )
                        reason = verify_sm90._unsupported_reason(
                            inputs,
                            mode=mode,
                            rows_per_request=nr,
                            table=table,
                            req_to_token=r2t,
                        )
                        # 32000 / 2 positions: too few for the full layers' candidate scheme
                        narrow = mode == "full" and r2t.shape[1] // 2 < 2048 * 8
                        self.assertEqual(reason, "narrow_context" if narrow else None)
        self.assertEqual(odd, {32000, 96000, 200000, 500000})

    def test_positions_past_the_bitmaps_raise(self):
        """A direct call that reaches past the select kernel's bitmaps raises instead of writing past them."""
        one = torch.zeros((1, 1), dtype=torch.int32)
        for name, ratio in (("full", 2), ("source", 1), ("consume", 1)):
            with self.subTest(mode=name):
                kw = dict(
                    q=torch.zeros((4, 32, 128), dtype=torch.bfloat16),
                    weights=torch.zeros((4, 32), dtype=torch.bfloat16),
                    req=torch.zeros(4, dtype=torch.int64),
                    pos=torch.zeros(4, dtype=torch.int64),
                    req_to_token=one.expand(1, ratio * kernels.MAX_POSITIONS + ratio),
                    table=torch.zeros((1, 4352), dtype=torch.uint8),
                    page_table=one.expand(4, 4),
                    out=torch.zeros((4, 512), dtype=torch.int32),
                    rows_per_request=4,
                )
                fn = getattr(kernels, f"dsv41_indexer_decode_{name}")
                if name == "consume":
                    kw["published"] = []
                with self.assertRaises(ValueError):
                    fn(**kw)


if __name__ == "__main__":
    unittest.main()
