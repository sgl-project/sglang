# SPDX-License-Identifier: Apache-2.0
import math
import os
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


def _reference_pool(x, n, query):
    h, nb = x.shape[1], (n + 127) // 128
    counts = (n - torch.arange(nb * 4, device=x.device) * 32).clamp(0, 32)
    data = torch.nn.functional.pad(x[:n], (0, 0, 0, 0, 0, nb * 128 - n))
    sums = data.reshape(nb * 4, 32, h, 128).sum(1, dtype=torch.float32)
    means = sums / counts.clamp_min(1)[:, None, None]
    if query:
        means *= math.log2(math.e) / math.sqrt(128)
    counts = counts.reshape(nb, 4)
    weights = counts * 4.0 / counts.sum(1, keepdim=True)
    return means.transpose(0, 1).bfloat16(), weights


def _reference_scores(q, k, n):
    # Independent weighted logsumexp over all sixteen pairs. Use zero weight
    # for every absent group, including those duplicated by the 64-token path.
    qm, weights = _reference_pool(q, n, True)
    km, _ = _reference_pool(k, n, False)
    h, nb = q.shape[1], len(weights)
    logits = torch.bmm(qm.float(), km.repeat_interleave(8, 0).float().transpose(1, 2))
    logits = logits.reshape(h, nb, 4, nb, 4) * math.log(2)
    log_mass = weights.log()
    logits += log_mass[None, :, :, None, None]
    logits += log_mass[None, None, None, :, :]
    return logits.logsumexp((2, 4))


def _bf(x):
    return x.bfloat16().float()


@torch.no_grad()
def _focus_reference(q, k, v, ids, n_video):
    """Evaluate each real row without the kernel's BP/SP padding or ID inverse."""
    n = n_video
    nb, keep = ids.shape[1:]
    ns = min(nb, max(keep + 1, round(nb * 2048 / 3543)))
    h = q.shape[1]
    if keep == nb:
        return (
            q.new_zeros((n, h, 128)),
            q.new_full((h, n), -math.inf, dtype=torch.float32),
        )

    def arange(count):
        return torch.arange(count, device=q.device)

    rd = 1.0 / math.sqrt(128.0)
    head = arange(h)
    block = arange(nb)
    length = (n - 128 * block).clamp_max(128)
    query = q[:n].float().transpose(0, 1)
    kv = torch.cat((k[:n], v[:n]), dim=-1).float().transpose(0, 1)

    # Use actual tokens within each block and one variance sample per quartet.
    centers = _bf(torch.stack([part.mean(1) for part in kv.split(128, 1)], dim=1))
    rows = arange((n + 3) // 4) * 4
    sampled = kv[:, (rows + rows // 64 % 4).clamp_max(n - 1)]
    residual = _bf(
        torch.cat([x - x.mean(1, keepdim=True) for x in sampled.split(32, 1)], 1)
    )
    cov = _bf(_bf(residual[:, :, :128].mT @ residual) / max(1, rows.numel() - nb))[
        head // 8
    ]

    # Each query head uses a distinct phase within its eight-head group.
    r = (2 * arange(16) + 1) * nb // 32
    avg = (centers[:, r] * length[r, None]).sum(1) / length[r].sum()
    grid = (arange(ns) * nb + (2 * (head[:, None] % 8) + 1) * (nb // 16)) // ns
    avg = avg[head // 8, None]
    c = _bf(centers[head[:, None] // 8, grid] - avg)
    count = length.clamp_max(8)
    u = arange(8)
    idx = block[:, None] * 128 + (2 * u + 1) * length[:, None] // (2 * count[:, None])
    a = _bf(
        (query[:, idx.clamp_max(n - 1)] * (u < count[:, None])[..., None]).sum(2)
        / count[:, None]
    )
    selected = torch.zeros((h, nb, nb), device=q.device, dtype=torch.bool)
    selected.scatter_(2, ids.long(), True)
    live = ~selected.gather(2, grid[:, None].expand(-1, nb, -1))
    used = (live * length[grid][:, None]).sum(-1)
    omitted = (~selected * length).sum(-1)
    logits = _bf(a @ c[:, :, :128].mT) * rd + length[grid][:, None].float().log()
    logits = logits.masked_fill(~live, -math.inf)
    log = logits.logsumexp(-1) + (omitted / used).log()
    p = _bf(logits.softmax(-1))

    row = block[2::4] if nb >= 3 else block[:1]
    wt = length[row].float() * (nb / length[row].sum().float())
    prior = (p[:, row] * wt[:, None]).sum(1)
    u = arange(64)
    t = ((2 * u + 1) * ((n + 63) // 64) // 128 * 64 + 16 * (u % 4)).clamp_max(
        max(0, n - 9)
    )
    probes = _bf((query[:, t] - query[:, t + min(n - 1, 8)]) * rd)
    f = _bf(c[:, :, :128] @ probes.mT)
    seed = f[:, (2 * u + 1) * ns // 128]
    for step in range(3):
        dist = f @ _bf(seed).mT - 0.5 * seed.square().sum(-1)[:, None]
        assign = (dist.argmax(-1, keepdim=True) == u).float()
        weighted = _bf(assign * prior[:, :, None])
        norm = weighted.sum(1)
        means = (weighted.mT @ (c if step == 2 else f)) / norm.clamp_min(1.0e-30)[
            :, :, None
        ]
        if step < 2:
            seed = torch.where((norm > 0)[:, :, None], means, _bf(seed))
    proto = _bf(means)
    proto[:, :, 128:] = _bf(proto[:, :, 128:] * 1.12)
    mu, mass = _bf(p @ c), _bf(p @ assign)
    fold = _bf(mass @ proto)
    coef = wt.expand(h, -1)
    x = torch.cat((c, proto, mu[:, row], fold[:, row]), dim=1)
    w = torch.cat((prior, -norm, -coef, coef), dim=1)
    jac = _bf(x[:, :, :128] * w[:, :, None]).mT @ x / nb
    fit = _bf(cov[:, :, 128:] + jac[:, :, 128:])
    diag = _bf(jac[:, :, :128]).diagonal(dim1=1, dim2=2)[:, None]

    key, value = (mu - fold).chunk(2, -1)
    anchor = a * rd
    bias_k = (avg[:, :, :128] + key - anchor * diag) * rd
    bias_v = avg[:, :, 128:] + value - _bf(a @ _bf(jac[:, :, 128:])) * rd
    log = log + (anchor * (0.5 * anchor * diag - key)).sum(-1)
    weight = mass.log() - _bf(a @ proto[:, :, :128].mT) * rd

    parent = arange(n) // 128
    score = query @ proto[:, :, :128].mT * rd + weight[:, parent]
    y = ((query @ fit) + (_bf(score.softmax(-1) / rd) @ proto[:, :, 128:])) * rd
    y = (y + bias_v[:, parent]).transpose(0, 1).contiguous().bfloat16()
    delta = ((query @ cov[:, :, :128]) * query).sum(-1).div(512.0).clamp(0.0, 3.0)
    corr = (query * (query * (diag / 256.0) + bias_k[:, parent])).sum(-1)
    return y, (log[:, parent] + score.logsumexp(-1) + corr + delta).contiguous()


def _selected_block_reference(q, k, v, indices):
    """Dense FP32 mask over real tokens. A final half parent has only 64 keys."""
    n, h, dim = q.shape
    parent = torch.arange(n, device=q.device) // 128
    out = torch.empty_like(q, dtype=torch.float32)
    lse = q.new_empty((h, n), dtype=torch.float32)
    for head in range(h):
        group = head // 8
        mask = (indices[head, :, :, None] == parent).any(1)
        score = q[:, head].float() @ k[:, group].float().T * dim**-0.5
        score.masked_fill_(~mask[parent], -torch.inf)
        out[:, head] = score.softmax(1) @ v[:, group].float()
        lse[head] = score.logsumexp(1)
    return out, lse


def _video_reference(q, k, v, sinks, n, order, selected, missed):
    """Merge the suffix, two video partitions and one zero-valued sink in FP32."""
    h = q.shape[1]
    group = torch.arange(h, device=q.device) // 8
    key = k.float().transpose(0, 1)[group]
    value = v.float().transpose(0, 1)[group]
    query = q.float().transpose(0, 1)
    logits = query[:, n:] @ key.mT * 128**-0.5
    sink = sinks[:, None, None].expand(-1, logits.size(1), 1)
    tail = torch.cat((logits, sink), dim=-1).softmax(-1)[..., :-1] @ value

    # Compute dense context directly in the original query order. Restore
    # the other two outputs before combining, unlike the production kernel.
    ctx = query[:, :n] @ key[:, n:].mT * 128**-0.5
    inv = order.argsort(1)
    pos = inv[..., None].expand(-1, -1, 128)
    ys, ls = selected
    ym, lm = missed
    parts = torch.stack(
        (
            ys.transpose(0, 1).gather(1, pos),
            ym.float().transpose(0, 1).gather(1, pos),
            ctx.softmax(-1) @ value[:, n:],
        )
    )
    mass = torch.stack((ls.gather(1, inv), lm.gather(1, inv), ctx.logsumexp(-1)))
    with_sink = torch.cat((mass, sinks[None, :, None].expand(1, h, n)))
    video = (parts * with_sink.softmax(0)[:3, ..., None]).sum(0)
    no_sink = (parts * mass.softmax(0)[..., None]).sum(0)
    return video.transpose(0, 1), no_sink.transpose(0, 1), tail.transpose(0, 1)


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

    def test_backend_contract(self):
        from sglang.kernels.ops.attention.ssa2 import deco_selected, sage_selected
        from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse import (
            ssa2_gqa,
        )

        with mock.patch.object(ssa2_gqa, "_has_deco", return_value=True) as probe:
            self.assertIs(ssa2_gqa._selected_kernel("sage", (10, 0)), sage_selected)
            self.assertIs(ssa2_gqa._selected_kernel("auto", (9, 0)), sage_selected)
            probe.assert_not_called()
            for sm in ((10, 0), (10, 3), (12, 0)):
                self.assertIs(ssa2_gqa._selected_kernel("auto", sm), deco_selected)
        with mock.patch.object(ssa2_gqa, "_has_deco", return_value=False):
            self.assertIs(ssa2_gqa._selected_kernel("auto", (10, 0)), sage_selected)
            with self.assertRaisesRegex(ImportError, "11665"):
                ssa2_gqa._selected_kernel("deco", (10, 0))
            with self.assertRaisesRegex(ValueError, "SM90"):
                ssa2_gqa._selected_kernel("deco", (9, 0))
            with self.assertRaisesRegex(ValueError, "unknown"):
                ssa2_gqa._selected_kernel("unknown", (10, 0))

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
        # Check a complete parent, then a half parent with an odd keep64.
        for grid, expected in (
            ([11, 15, 25], (4096, 8)),
            ([13, 17, 19], (4160, 9)),
        ):
            with self.subTest(grid=grid):
                self._check_attention(grid, expected, capture=False)

    @torch.inference_mode()
    def test_grouped_cuda_graph_replay(self):
        self._check_attention([13, 17, 19], (4160, 9), capture=True)

    def _check_attention(self, grid, expected_partition, *, capture):
        from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse import (
            ssa2_gqa,
        )

        backends = ["sage"]
        if torch.cuda.get_device_capability() != (9, 0) and ssa2_gqa._has_deco():
            backends.append("deco")
        for backend in backends:
            with (
                self.subTest(backend=backend),
                mock.patch.dict(os.environ, {"SGLANG_MAGI2_SSA2_BACKEND": backend}),
            ):
                self._check_backend(
                    grid, expected_partition, capture=capture, backend=backend
                )

    def _check_backend(self, grid, expected_partition, *, capture, backend):
        from sglang.kernels.ops.attention.ssa2 import (
            compensate,
            reorder,
            select128,
        )
        from sglang.multimodal_gen.runtime.layers.attention.backends import flash_attn
        from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse import (
            ssa2_gqa as attention,
        )
        from sglang.multimodal_gen.runtime.models.dits.magi2_base import _Attention
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_denoising import (
            _ssa2_partition,
        )

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(7)
        group, num_kv_heads, head_dim = 8, 2, 128
        num_heads = group * num_kv_heads
        video_tokens = math.prod(grid)
        valid = video_tokens + 83
        total = valid + 13
        partition = _ssa2_partition(grid, valid=valid, sparsity=0.75, device=device)
        self.assertEqual(partition, expected_partition)
        n, keep128 = partition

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

        # Encode the original KV position in two exactly representable channels.
        token = torch.arange(n, device=device, dtype=torch.int32)
        v[:n, :, 0] = (token // 256)[:, None] / 256
        v[:n, :, 1] = (token % 256)[:, None] / 256
        scale = head_dim**-0.5
        if not capture:
            inputs = q[:valid], k[:valid], v[:valid]
            a, b, c, order = reorder(*inputs, n)
            source = (c[:n, :, 0] * 256).int() * 256 + (c[:n, :, 1] * 256).int()
            for x, sorted_x, ids in zip(inputs, (a, b, c), (order, source.T, source.T)):
                self.assertTrue(torch.equal(ids.sort(1).values, token.expand_as(ids)))
                self.assertTrue(torch.equal(ids // 512, (token // 512).expand_as(ids)))
                pos = ids.T.long().unsqueeze(-1).expand(-1, -1, head_dim)
                self.assertTrue(torch.equal(sorted_x[:n], x[:n].gather(0, pos)))
                self.assertTrue(torch.equal(sorted_x[n:], x[n:]))

            ids = select128(a, b, n, keep128)
            self.assertTrue((ids[..., 1:] > ids[..., :-1]).all().item())
            # Compare the scores of the winners, allowing equal-score IDs to
            # exchange places at the final BF16/FP32 rounding boundary.
            scores = _reference_scores(a, b, n)
            chosen = scores.gather(-1, ids.long()).sort(-1, descending=True).values
            torch.testing.assert_close(
                chosen, scores.topk(keep128).values, atol=4e-6, rtol=4e-6
            )
            selected = _selected_block_reference(a[:n], b[:n], c[:n], ids)
            missed = _focus_reference(a, b, c, ids, n)
            y, lse = compensate(a, b, c, ids, n)
            self.assertLess(
                (y.float() - missed[0].float()).square().mean().sqrt().item(), 0.01
            )
            self.assertLess((lse - missed[1]).square().mean().sqrt().item(), 0.01)
            ref_video, no_sink, ref_tail = _video_reference(
                *inputs, sinks, n, order, selected, missed
            )
            self.assertGreater((ref_video - no_sink).abs().max().item(), 0.25)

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
            if capture:
                self._check_replay(attend, q, k, v, valid, gen)
                return
            chosen_op = attention._selected_kernel(
                backend, torch.cuda.get_device_capability()
            )
            ys, ls = chosen_op(a, b, c, ids, n)
            torch.testing.assert_close(ys.float(), selected[0], atol=0.06, rtol=0.05)
            torch.testing.assert_close(ls, selected[1], atol=0.08, rtol=0.02)
            actual = attend(q)
            # Exercise the same strided output views as long-sequence
            # workspaces, without allocating a 30-second video in CI.
            from sglang.srt.runtime_context import get_stream

            by_group = torch.empty_like(q[:valid])
            main = torch.cuda.current_stream()
            aux = get_stream(f"ssa2_context_{q.device.index}")
            for i in range(num_kv_heads):
                h = slice(i * 8, (i + 1) * 8)
                g = slice(i, i + 1)
                attention._group_attention(
                    q[:valid, h],
                    k[:valid, g],
                    v[:valid, g],
                    sinks[h],
                    by_group[:, h],
                    n,
                    keep128,
                    chosen_op,
                    attn.impl,
                    main,
                    aux,
                )
                # Match the head count for an exact check of the scatter.
                # Multi-head batched GEMMs can change rounding across sizes.
                contiguous = torch.empty_like(
                    by_group[:, h], memory_format=torch.contiguous_format
                )
                attention._group_attention(
                    q[:valid, h],
                    k[:valid, g],
                    v[:valid, g],
                    sinks[h],
                    contiguous,
                    n,
                    keep128,
                    chosen_op,
                    attn.impl,
                    main,
                    aux,
                )
                self.assertTrue(torch.equal(by_group[:, h], contiguous))
            torch.testing.assert_close(
                by_group[:n].float(), ref_video, atol=0.06, rtol=0.05
            )
            torch.testing.assert_close(
                by_group[n:].float(), ref_tail, atol=0.015, rtol=0.015
            )
            delta = by_group.float() - actual[0, :valid].float()
            # A different head count changes the reduction schedule. Check the
            # global difference against half a BF16 ulp at 1.0, in addition
            # to the independent FP32 reference and the exact scatter above.
            rel = (delta.norm() / by_group.float().norm()).item()
            self.assertLess(rel, torch.finfo(torch.bfloat16).eps / 2)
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

    def _check_replay(self, attend, q, k, v, valid, gen):
        # Replay must refit the Ritz axes and reroute both KV groups. A frozen
        # routing plan can still pass the first comparison after capture.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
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
