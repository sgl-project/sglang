# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.multimodal_gen.configs.models.dits.magi2 import (
    Magi2BaseArchConfig,
    Magi2PreviewArchConfig,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_refiner import (
    Magi2BlockGrid,
    Magi2BlockGridAttention,
    cached_block_mask,
)
from sglang.test.test_utils import CustomTestCase

_HEADS = 4
_HEAD_DIM = 64
_LATENT_THW = (4, 8, 8)
_TAIL_ROOM = 256


def _grid(*, num_tail_tokens: int = 3, num_pad_tokens: int = 0) -> Magi2BlockGrid:
    return Magi2BlockGrid(
        latent_thw=_LATENT_THW,
        block_thw=(2, 2, 2),
        radius_thw=(1, 1, 1),
        num_tail_tokens=num_tail_tokens,
        num_pad_tokens=num_pad_tokens,
    )


def _bucketed_grid(*, num_tail_tokens: int) -> Magi2BlockGrid:
    """Same total length, different valid length: what bucketing produces."""
    return _grid(
        num_tail_tokens=num_tail_tokens,
        num_pad_tokens=_TAIL_ROOM - num_tail_tokens,
    )


def _qkv(grid: Magi2BlockGrid, *, device, dtype=torch.float32):
    generator = torch.Generator(device=device).manual_seed(0)
    return [
        torch.randn(
            grid.seq_len,
            _HEADS,
            _HEAD_DIM,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        for _ in range(3)
    ]


def _attend(attention, tensors, grid: Magi2BlockGrid) -> torch.Tensor:
    q, k, v = (t.transpose(0, 1)[None] for t in tensors)
    return attention._attend(q=q, k=k, v=v, grid=grid)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestFlexAttentionPath(unittest.TestCase):
    """Covers the compiled path; the mask tests only evaluate ``mask_mod``."""

    def setUp(self):
        self.device = torch.device("cuda")
        self.attention = Magi2BlockGridAttention(num_heads=_HEADS, head_dim=_HEAD_DIM)
        cached_block_mask.cache_clear()

    def test_sparse_block_mask_matches_the_dense_reference(self):
        # The tile occupancy handed to from_kv_blocks is a superset that mask_mod
        # refines, so too tight a superset silently drops keys.
        grid = _grid()
        # bf16 as served. These 8-token blocks put several patterns in one 128-key
        # tile, and on fp32 input torch 2.14's compiled flex kernel gets them wrong
        # once its key tile is narrower than 128; eager flex agrees with the mask.
        tensors = _qkv(grid, device=self.device, dtype=torch.bfloat16)
        dense = Magi2BlockGridAttention(
            num_heads=_HEADS, head_dim=_HEAD_DIM, dense_fallback=True
        )
        # bf16 rounding reaches 0.0034 here; a dropped key tile moves it by 0.47.
        torch.testing.assert_close(
            _attend(self.attention, tensors, grid).float(),
            _attend(dense, [t.float() for t in tensors], grid),
            rtol=0,
            atol=1e-2,
        )

    def test_full_blocks_match_the_dense_reference(self):
        # Block volume 8*4*4 = 128 is exactly one tile, so most allowed pairs are
        # fully unmasked and take from_kv_blocks' full_* path, which skips mask_mod
        # entirely. The other tests use an 8-token block, where no pair is ever full,
        # so without this one that path would be uncovered.
        grid = Magi2BlockGrid(
            latent_thw=(16, 16, 16),
            block_thw=(8, 4, 4),
            radius_thw=(2, 2, 2),
            num_tail_tokens=200,
        )
        mask = cached_block_mask(grid=grid, device=self.device)
        self.assertIsNotNone(mask.full_kv_num_blocks)
        self.assertGreater(int(mask.full_kv_num_blocks.sum()), 0)

        tensors = _qkv(grid, device=self.device)
        dense = Magi2BlockGridAttention(
            num_heads=_HEADS, head_dim=_HEAD_DIM, dense_fallback=True
        )
        torch.testing.assert_close(
            _attend(self.attention, tensors, grid),
            _attend(dense, tensors, grid),
            rtol=1e-4,
            atol=1e-4,
        )

    def test_padded_rows_do_not_reach_a_valid_row(self):
        # Pad rows stay attendable as queries to avoid an all -inf softmax, so they
        # must not leak into the rows that are gathered back.
        plain = _grid()
        padded = _grid(num_pad_tokens=2)
        tensors = _qkv(plain, device=self.device)
        base = _attend(self.attention, tensors, plain)

        padded_tensors = [
            torch.cat([t, t[-1:].expand(2, *t.shape[1:])], dim=0) for t in tensors
        ]
        got = _attend(self.attention, padded_tensors, padded)

        self.assertFalse(torch.isnan(got).any())
        torch.testing.assert_close(
            got[:, :, : plain.seq_len], base, rtol=1e-4, atol=1e-4
        )

    def test_bucketed_lengths_share_one_compiled_graph(self):
        # dynamo guards a captured int by value, so build_mask_mod carries the valid
        # length as a tensor. Bucketing fixes the shape while the valid length still
        # varies per prompt; as an int each value here would be its own graph and
        # nine would trip the default recompile_limit of 8.
        import torch._dynamo as dynamo

        dynamo.reset()
        dynamo.utils.counters.clear()

        lengths = (3, 17, 64, 129, 200, 231, 244, 250, 255)
        seq_lens = set()
        for num_tail in lengths:
            grid = _bucketed_grid(num_tail_tokens=num_tail)
            seq_lens.add(grid.seq_len)
            _attend(self.attention, _qkv(grid, device=self.device), grid)

        # Guard the premise: the point is one shape with many valid lengths.
        self.assertEqual(len(seq_lens), 1)
        self.assertEqual(len(lengths), 9)
        self.assertEqual(dynamo.utils.counters["stats"]["unique_graphs"], 1)


NUM_STREAM = 4
HIDDEN = 128
TOKENS = 37


def _inputs(device):
    torch.manual_seed(0)
    streams = torch.randn(
        TOKENS, NUM_STREAM, HIDDEN, device=device, dtype=torch.bfloat16
    )
    block_out = torch.randn(TOKENS, HIDDEN, device=device, dtype=torch.bfloat16)
    post = torch.rand(TOKENS, NUM_STREAM, device=device) * 2.0
    res = torch.rand(TOKENS, NUM_STREAM, NUM_STREAM, device=device)
    return streams, block_out, post, res / res.sum(-1, keepdim=True)


def _reference(streams, block_out, post, res):
    """fp32 throughout: the kernel accumulates in fp32, the einsum spelling does not."""
    return torch.einsum("tij,tjc->tic", res.float(), streams.float()) + (
        post.float()[..., None] * block_out.float()[:, None, :]
    )


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestMhcMixOutputKernel(unittest.TestCase):
    def test_matches_an_fp32_reference(self):
        from sglang.multimodal_gen.runtime.models.dits.magi2_preview import (
            mhc_mix_output,
        )

        args = _inputs(torch.device("cuda"))
        got = mhc_mix_output(*args)
        self.assertEqual(got.shape, args[0].shape)
        self.assertEqual(got.dtype, args[0].dtype)
        # bf16 output spacing at these magnitudes is ~0.06.
        torch.testing.assert_close(got.float(), _reference(*args), rtol=0, atol=0.07)

    def test_hidden_size_wider_than_one_column_block(self):
        from sglang.multimodal_gen.runtime.models.dits.magi2_preview import (
            mhc_mix_output,
        )

        hidden = Magi2PreviewArchConfig().hidden_size
        dev = torch.device("cuda")
        torch.manual_seed(1)
        streams = torch.randn(8, NUM_STREAM, hidden, device=dev, dtype=torch.bfloat16)
        block_out = torch.randn(8, hidden, device=dev, dtype=torch.bfloat16)
        post = torch.rand(8, NUM_STREAM, device=dev) * 2.0
        res = torch.rand(8, NUM_STREAM, NUM_STREAM, device=dev)
        res = res / res.sum(-1, keepdim=True)

        torch.testing.assert_close(
            mhc_mix_output(streams, block_out, post, res).float(),
            _reference(streams, block_out, post, res),
            rtol=0,
            atol=0.07,
        )

    def test_registered_as_an_op_so_compile_emits_an_opaque_call(self):
        # A raw Triton launch inside a compiled region breaks the graph and pays
        # Triton's JIT per block: measured as +330s on the first clip.
        self.assertTrue(hasattr(torch.ops.sglang, "magi2_mhc_mix_output"))

    def test_module_uses_the_kernel_and_tracks_the_einsum_fallback(self):
        from sglang.multimodal_gen.runtime.models.dits.magi2_preview import Magi2MHC

        dev = torch.device("cuda")
        mhc = Magi2MHC(num_stream=NUM_STREAM, hidden_size=HIDDEN).to(dev)
        streams, block_out, _, _ = _inputs(dev)
        h_post = torch.randn(TOKENS, NUM_STREAM, device=dev)
        h_res = torch.randn(TOKENS, NUM_STREAM, NUM_STREAM, device=dev)

        got = mhc.mix_output(streams, block_out, h_post, h_res)
        # The CPU branch keeps the einsum spelling, so this pins the fallback too.
        cpu = mhc.cpu().mix_output(
            streams.cpu(), block_out.cpu(), h_post.cpu(), h_res.cpu()
        )
        self.assertEqual(got.shape, streams.shape)
        torch.testing.assert_close(got.cpu().float(), cpu.float(), rtol=0, atol=0.07)


def _selected_block_reference(sq, sk, sv, indices):
    """Exact FP32 selected-block attention and natural-log LSE in sorted order."""
    heads, n, dim = sq.shape
    blocks = n // 64
    keep = indices.shape[-1]
    scale = dim**-0.5
    q_blk = sq.view(heads, blocks, 64, dim).float()
    k_blk = sk.view(heads, blocks, 64, dim).float()
    v_blk = sv.view(heads, blocks, 64, dim).float()
    out = torch.empty((heads, blocks, 64, dim), device=sq.device, dtype=torch.float32)
    lse = torch.empty((heads, blocks, 64), device=sq.device, dtype=torch.float32)
    head_idx = torch.arange(heads, device=sq.device)[:, None, None]
    for start in range(0, blocks, 16):
        stop = min(start + 16, blocks)
        idx = indices[:, start:stop].long()
        k_sel = k_blk[head_idx, idx].reshape(heads, stop - start, keep * 64, dim)
        v_sel = v_blk[head_idx, idx].reshape(heads, stop - start, keep * 64, dim)
        logits = torch.einsum("hbqd,hbkd->hbqk", q_blk[:, start:stop], k_sel) * scale
        lse[:, start:stop] = torch.logsumexp(logits, dim=-1)
        out[:, start:stop] = torch.einsum(
            "hbqk,hbkd->hbqd", torch.softmax(logits, dim=-1), v_sel
        )
    return out.reshape(heads, n, dim), lse.reshape(heads, n)


def _merge_three_partitions(sel_out, sel_lse, missed_out, missed_lse, ctx_out, ctx_lse):
    w = torch.stack((sel_lse, missed_lse, ctx_lse)).softmax(0)
    return (
        sel_out * w[0, :, :, None]
        + missed_out * w[1, :, :, None]
        + ctx_out * w[2, :, :, None]
    ).transpose(0, 1)


def _grouped_ssa2_reference(q_valid, k_valid, v_valid, sinks, *, n, keep, frame_tokens):
    """Independent grouped PyTorch reference counting learned sinks once."""
    from sglang.test.kernels.ssa2_reference import ssa2_reference

    valid, num_heads, head_dim = q_valid.shape
    num_kv_heads = k_valid.shape[1]
    group = num_heads // num_kv_heads
    scale = head_dim**-0.5
    device = q_valid.device
    ref_video = torch.empty(
        (n, num_heads, head_dim), device=device, dtype=torch.float32
    )
    ref_video_no_sink = torch.empty_like(ref_video)
    ref_tail = torch.empty(
        (valid - n, num_heads, head_dim), device=device, dtype=torch.float32
    )
    selected_refs = []

    for g in range(num_kv_heads):
        heads = slice(g * group, (g + 1) * group)
        qg, kg, vg, sg = q_valid[:, heads], k_valid[:, g], v_valid[:, g], sinks[heads]
        qkv_g = torch.stack(
            (qg[:n], kg[:n, None].expand_as(qg[:n]), vg[:n, None].expand_as(qg[:n])),
            dim=2,
        )
        sq, sk, sv, q_order, _, indices, missed, missed_lse = ssa2_reference(
            qkv_g, keep, frame_tokens=frame_tokens
        )
        sel_out_ref, sel_lse_ref = _selected_block_reference(sq, sk, sv, indices)
        selected_refs.append((qkv_g, sel_out_ref, sel_lse_ref))

        inv = q_order.argsort(dim=1)
        pos = inv[..., None].expand(-1, -1, head_dim)
        sel_out_orig = sel_out_ref.gather(1, pos)
        sel_lse_orig = sel_lse_ref.gather(1, inv)
        missed_orig = missed.float().gather(1, pos)
        missed_lse_orig = missed_lse.gather(1, inv)

        # Dense suffix [n:valid] holds the partial trailing video block + context.
        ctx_logits = torch.einsum("qhd,kd->hqk", qg[:n].float(), kg[n:].float()) * scale
        ctx_with_sink = torch.cat(
            (ctx_logits, sg[:, None, None].expand(group, n, 1)), dim=-1
        )
        ctx_lse = torch.logsumexp(ctx_with_sink, dim=-1)
        ctx_out = torch.einsum(
            "hqk,kd->hqd",
            torch.softmax(ctx_with_sink, dim=-1)[..., :-1],
            vg[n:].float(),
        )
        ref_video[:, heads] = _merge_three_partitions(
            sel_out_orig, sel_lse_orig, missed_orig, missed_lse_orig, ctx_out, ctx_lse
        )
        ref_video_no_sink[:, heads] = _merge_three_partitions(
            sel_out_orig,
            sel_lse_orig,
            missed_orig,
            missed_lse_orig,
            torch.einsum(
                "hqk,kd->hqd", torch.softmax(ctx_logits, dim=-1), vg[n:].float()
            ),
            torch.logsumexp(ctx_logits, dim=-1),
        )

        tail_logits = torch.einsum("qhd,kd->hqk", qg[n:].float(), kg.float()) * scale
        tail_with_sink = torch.cat(
            (tail_logits, sg[:, None, None].expand(group, valid - n, 1)), dim=-1
        )
        ref_tail[:, heads] = torch.einsum(
            "hqk,kd->hqd",
            torch.softmax(tail_with_sink, dim=-1)[..., :-1],
            vg.float(),
        ).transpose(0, 1)

    return ref_video, ref_video_no_sink, ref_tail, selected_refs


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.version.cuda is not None
    and torch.cuda.get_device_capability() in ((9, 0), (10, 0), (10, 3), (12, 0)),
    "Requires an SSA2 CUDA kernel",
)
class TestMagi2BaseSSA2(CustomTestCase):
    def setUp(self):
        super().setUp()
        previous = torch.backends.cuda.matmul.allow_tf32
        self.addCleanup(setattr, torch.backends.cuda.matmul, "allow_tf32", previous)
        torch.backends.cuda.matmul.allow_tf32 = False

    def test_ssa2_rejects_torch_compile(self):
        """Compiled attention must not silently replace requested SSA2 with dense."""
        from sglang.multimodal_gen.configs.pipeline_configs.magi2 import (
            Magi2BasePipelineConfig,
        )

        config = Magi2BasePipelineConfig()
        args = SimpleNamespace(
            explicit_residency_mode=lambda _: "resident",
            attention_backend="fa",
            component_attention_backends=None,
            attention_backend_config={"ssa2": True},
            enable_torch_compile=True,
            enable_cfg_parallel=False,
            dp_size=1,
            ring_degree=1,
            ulysses_degree=1,
            tp_size=1,
            num_gpus=1,
            nnodes=1,
        )
        with self.assertRaisesRegex(ValueError, "--enable-torch-compile"):
            config.validate_server_args(args)
        args.attention_backend_config = {}
        config.validate_server_args(args)

    @torch.inference_mode()
    def test_grouped_nonuniform_partial_block_sink_and_padding(self):
        """GQA SSA2 matches an independent grouped reference counting sinks once."""
        from sglang.kernels.ops.attention import ssa2_prepare
        from sglang.multimodal_gen.runtime.layers.attention.backends import flash_attn
        from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse.ssa2 import (
            _selected,
        )
        from sglang.multimodal_gen.runtime.models.dits.magi2_base import _Attention
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_denoising import (
            _ssa2_partition,
        )

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(7)
        group, num_kv_heads, head_dim = 8, 2, 128
        num_heads = group * num_kv_heads
        # 11 * 15 * 25 = 4125 video tokens = 64 full blocks (4096) + 29 trailing
        # partial video tokens; frame stride 375 is intentionally unaligned to 16.
        grid = [11, 15, 25]
        video_tokens = 11 * 15 * 25
        valid = video_tokens + 83
        total = valid + 13
        partition = _ssa2_partition(grid, valid=valid, sparsity=0.75, device=device)
        self.assertEqual(partition, (4096, 16, 375))
        n, keep, frame_tokens = partition

        q = (
            torch.randn(
                (total, num_heads, head_dim),
                device=device,
                dtype=torch.bfloat16,
                generator=gen,
            )
            * 0.6
        )
        k = (
            torch.randn(
                (total, num_kv_heads, head_dim),
                device=device,
                dtype=torch.bfloat16,
                generator=gen,
            )
            * 0.6
        )
        v = (
            torch.randn(
                (total, num_kv_heads, head_dim),
                device=device,
                dtype=torch.bfloat16,
                generator=gen,
            )
            * 0.5
        )
        # Separate the two KV groups and the partial-video/context suffix so
        # group mix-ups, missing sinks, or suffix leaks show up immediately.
        k[:, 0] += 0.15
        k[:, 1] -= 0.15
        v[:video_tokens, 0] += 0.75
        v[:video_tokens, 1] -= 1.25
        v[video_tokens:valid, 0] -= 0.9
        v[video_tokens:valid, 1] += 1.4
        # Garbage in padded rows must never leak into valid rows.
        q[valid:].fill_(32.0)
        k[valid:].fill_(32.0)
        v[valid:].fill_(64.0)
        sinks = torch.linspace(4.0, 9.0, num_heads, device=device, dtype=torch.float32)

        ref_video, ref_video_no_sink, ref_tail, selected_refs = _grouped_ssa2_reference(
            q[:valid],
            k[:valid],
            v[:valid],
            sinks,
            n=n,
            keep=keep,
            frame_tokens=frame_tokens,
        )
        # Ensure the sink contribution is large enough that omitting it fails.
        self.assertGreater((ref_video - ref_video_no_sink).abs().max().item(), 0.25)

        scale = head_dim**-0.5
        for qkv_g, sel_out_ref, sel_lse_ref in selected_refs:
            plan = ssa2_prepare(qkv_g, keep, frame_tokens=frame_tokens)
            sel_out, sel_lse, centering = _selected(plan)
            if centering is not None:
                qi, qs, k_mean = centering
                bias = (
                    (qi[0].float() * k_mean[0, :, None].float()).sum(-1)
                    * qs[0].repeat_interleave(32, 1)
                    * scale
                )
                sel_lse = sel_lse + bias
            torch.testing.assert_close(
                sel_out.float(), sel_out_ref, atol=0.06, rtol=0.05
            )
            torch.testing.assert_close(sel_lse, sel_lse_ref, atol=0.08, rtol=0.02)

        cfg = Magi2BaseArchConfig(
            hidden_size=256,
            num_attention_heads=num_heads,
            num_query_groups=num_kv_heads,
            head_dim=head_dim,
        )
        attn = _Attention(cfg, modalities=3, size=1, rank=0).to(device)
        attn.impl = flash_attn.FlashAttentionImpl(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_size=head_dim,
            causal=False,
            softmax_scale=scale,
        )
        version = 3 if torch.cuda.get_device_capability() == (9, 0) else 4
        attn.sinks.copy_(sinks)

        def attend(query):
            return attn._attend(
                query[None], k[None], v[None], valid, ssa2_partition=partition
            )

        with mock.patch.object(flash_attn, "fa_ver", version):
            actual = attend(q)

        self.assertEqual(actual.shape, (1, total, num_heads, head_dim))
        self.assertEqual(actual.dtype, torch.bfloat16)
        torch.testing.assert_close(
            actual[0, :n].float(), ref_video, atol=0.06, rtol=0.05
        )
        torch.testing.assert_close(
            actual[0, n:valid].float(), ref_tail, atol=0.015, rtol=0.015
        )
        self.assertTrue(
            torch.equal(actual[0, valid:], torch.zeros_like(actual[0, valid:]))
        )

        # Replay must refit the Ritz axes and reroute both KV groups. A frozen
        # routing plan can still pass the first comparison after capture.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with (
            torch.cuda.stream(stream),
            mock.patch.object(flash_attn, "fa_ver", version),
        ):
            # Stack two layers to exercise reuse of the auxiliary stream's
            # context storage after the previous layer has merged its output.
            def two_layers():
                return attend(attend(q)[0])

            expected = two_layers()
            with torch.cuda.graph(graph, stream=stream):
                replayed = two_layers()
            graph.replay()
            self.assertTrue(torch.equal(replayed, expected))
            for tensor in (q, k, v):
                tensor[:valid].normal_(std=0.6, generator=gen)
            updated = two_layers()
            graph.replay()
            self.assertFalse(torch.equal(expected, updated))
            self.assertTrue(torch.equal(replayed, updated))


if __name__ == "__main__":
    unittest.main()
