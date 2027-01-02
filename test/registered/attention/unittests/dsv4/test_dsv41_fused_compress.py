"""The fused low-ratio compressor must write the real cache pool byte-identical to the unfused chain."""

import types
import unittest

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=25, stage="base-b", runner_config="1-gpu-small-amd-mi35x")
register_cuda_ci(est_time=36, stage="base-b", runner_config="1-gpu-large")

HIDDEN = 2048
HEAD_DIM = 512
# Read ratio-1/2 source layers from the pool rather than assuming the model ordering.
RATIOS = [0] * 2 + [2] * 18 + [1] * 20
KV_SOURCE_LAYERS = (2, 8, 14, 20)
POOL_PAGE_SIZE = 256
POOL_FULL_SIZE = 4 * POOL_PAGE_SIZE
MAX_REQS = 256
INDEX_HEAD_DIM = 128
ROPE_DIM = 64
EPS = 1e-6


def _make_pool():
    """The real DeepSeekV4TokenToKVPool, so the buffers, their dtypes, the page
    sizes and the pair-state ring all come from the code under test."""
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    return DeepSeekV4TokenToKVPool(
        max_num_reqs=MAX_REQS,
        swa_size=POOL_FULL_SIZE,
        c4_size=0,
        c128_size=0,
        c4_state_pool_size=0,
        c128_state_pool_size=0,
        page_size=POOL_PAGE_SIZE,
        swa_page_size=128,
        dtype=torch.float8_e4m3fn,
        c4_state_dtype=torch.float32,
        c128_state_dtype=torch.float32,
        qk_nope_head_dim=HEAD_DIM - ROPE_DIM,
        qk_rope_head_dim=ROPE_DIM,
        indexer_head_dim=INDEX_HEAD_DIM,
        layer_num=len(RATIOS),
        device="cuda",
        enable_memory_saver=False,
        compression_ratios=RATIOS,
        kv_source_layers=KV_SOURCE_LAYERS,
        full_size=POOL_FULL_SIZE,
    )


def _build(n: int, ratio: int, seed: int):
    """One decode step against the real pool."""
    from sglang.srt.layers.attention.deepseek_v4_backend import (
        _low_ratio_compression_metadata,
    )
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import (
        DeepseekV41Compressor,
        DeepseekV41Indexer,
        RMSNorm,
    )
    from sglang.srt.model_loader.utils import set_default_torch_dtype

    g = torch.Generator(device="cuda").manual_seed(seed)
    with set_default_torch_dtype(torch.bfloat16):
        compressor = DeepseekV41Compressor(
            HIDDEN, HEAD_DIM, ratio, EPS, fused_compress=True
        ).cuda()
        k_norm = RMSNorm(INDEX_HEAD_DIM, EPS).cuda()
        wk = torch.nn.Linear(
            HEAD_DIM, INDEX_HEAD_DIM, bias=False, dtype=torch.bfloat16
        ).cuda()
    # Not ones anywhere: a constant weight cannot catch a wrong element index.
    with torch.no_grad():
        for module in (compressor, k_norm, wk):
            for param in module.parameters():
                param.copy_(torch.randn(param.shape, generator=g, device="cuda") * 0.1)
    x = torch.randn(n, HIDDEN, generator=g, device="cuda", dtype=torch.bfloat16)

    # Every token is the last of its group, so every row completes and writes.
    pos = torch.arange(n, device="cuda", dtype=torch.int64) * ratio + (ratio - 1)
    raw_out_loc = (torch.arange(n, device="cuda", dtype=torch.int32) + 1) * ratio + (
        ratio - 1
    )
    out_loc, _ = _low_ratio_compression_metadata(
        ratio, raw_out_loc.to(torch.int64) + 1, raw_out_loc
    )

    ang = torch.randn(int(pos.max()) + 2, ROPE_DIM // 2, generator=g, device="cuda")
    freqs = torch.polar(torch.ones_like(ang), ang)

    pool = _make_pool()
    layer_id = pool.sources_by_ratio[ratio][0]
    # Use the real pool: get_extra_key_buffer exposes a uint8 store as an fp8 view.
    kv_cache = pool.get_extra_key_buffer(layer_id)
    compressed_page = pool.get_extra_key_page_size(layer_id)
    # ROCm keeps payload and scale split; CUDA fuses them into one 68-byte row
    split = pool.low_ratio_index_k_is_split(layer_id)
    if split:
        index_cache = (
            pool.get_index_k_fp4_payload_buffer(layer_id).view(torch.uint8),
            pool.get_index_k_fp4_scale_buffer(layer_id),
        )
    else:
        index_cache = (pool.get_index_k_with_scale_buffer(layer_id),)
    # Ratio 1 pools nothing, so it has no pair state -- the pool asserts on the
    # accessor rather than returning an empty one.
    state = pool.get_attention_compress_states(layer_id) if ratio == 2 else None
    assert int(out_loc.max()) < kv_cache.shape[0] * compressed_page, (
        "the test's slots must fit the pool"
    )

    indexer = types.SimpleNamespace(
        owns_k=True,
        wk=wk,
        k_norm=k_norm,
        rope_head_dim=ROPE_DIM,
        index_head_dim=INDEX_HEAD_DIM,
        # ROCm never takes the tiny GEMM for wk (_tiny_gemm_max_m returns -1).
        wk_small_max_m=-1,
    )
    # The real method, bound to the stand-in: it reads only wk, index_head_dim
    # and wk_small_max_m, and it is what decides whether the in-tree GEMM serves wk.
    captured = {}

    def forward_wk(latent):
        projected = DeepseekV41Indexer.forward_wk(indexer, latent)
        captured.update(latent=latent, projected=projected)
        return projected

    indexer.forward_wk = forward_wk

    if state is not None:
        # Seeded rather than zeroed, so a completing row that fails to read its
        # partner shows up instead of pairing against zeros.
        state.kv_score_buffer.kv_score.copy_(
            torch.randn(
                state.kv_score_buffer.kv_score.shape,
                generator=g,
                device="cuda",
                dtype=torch.float32,
            )
        )
    layer = types.SimpleNamespace(
        compressor=compressor,
        indexer=indexer,
        layer_id=layer_id,
        compress_ratio=ratio,
        rope_head_dim=ROPE_DIM,
        freqs_cis=freqs,
    )
    backend = types.SimpleNamespace(
        token_to_kv_pool=pool,
        forward_metadata=types.SimpleNamespace(
            core_metadata=types.SimpleNamespace(
                raw_out_loc=raw_out_loc, c1_out_loc=out_loc, c2_out_loc=out_loc
            )
        ),
    )
    return types.SimpleNamespace(
        backend=backend,
        layer=layer,
        x=x,
        pos=pos,
        freqs=freqs,
        out_loc=out_loc,
        kv_cache=kv_cache,
        index_cache=index_cache,
        index_k_split=split,
        compressor=compressor,
        k_norm=k_norm,
        captured=captured,
        pair_state=(
            state.kv_score_buffer.kv_score.clone() if state is not None else None
        ),
        ring_size=state.ring_size if state is not None else 0,
        compressed_page=compressed_page,
        req=torch.arange(n, device="cuda", dtype=torch.int64),
    )


def _reference(t, ratio: int):
    """Check numerics independently, then check byte-exact packing of actual latents."""
    from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
    from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
        index_k_rope_pack,
    )
    from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import rope_tail

    if ratio == 1:
        pooled = t.compressor.wkv(t.x)
    else:
        fused = t.compressor.project_fused(t.x)
        kv, score = fused[..., :HEAD_DIM], fused[..., HEAD_DIM:]
        # translate_from_req_position_to_state_loc for the slot pos - 1
        # left: the ring puts the read and the write on different rows.
        read = t.req * t.ring_size + (t.pos - 1) % t.ring_size
        partner_kv = t.pair_state[read, :HEAD_DIM]
        partner_score = t.pair_state[read, HEAD_DIM:]
        if hasattr(t, "draft_len"):
            # In-block predecessors come from this projection, not stale ring
            # slots. This reference deliberately uses the unfused torch chain.
            in_block = torch.arange(t.pos.numel(), device="cuda") % t.draft_len != 0
            partner_kv = torch.where(in_block[:, None], kv.roll(1, 0), partner_kv)
            partner_score = torch.where(
                in_block[:, None], score.roll(1, 0), partner_score
            )
        pooled = (
            torch.stack([partner_kv, kv], dim=1)
            * torch.stack([partner_score, score], dim=1).softmax(dim=1)
        ).sum(dim=1)
    live = t.out_loc > 0
    latent = t.captured["latent"]
    projected = t.captured["projected"]
    if live.any():
        normalized_input = pooled[live].bfloat16().double()
        normalized = normalized_input * torch.rsqrt(
            normalized_input.square().mean(dim=-1, keepdim=True) + EPS
        )
        expected_latent = normalized * t.compressor.norm.weight.double()
        # Pooling and normalization may differ by up to two bf16 ULPs.
        torch.testing.assert_close(
            latent[live].float(), expected_latent.float(), rtol=2**-6, atol=2**-20
        )
        expected_projection = F.linear(
            latent[live].float(), t.layer.indexer.wk.weight.float()
        )
        torch.testing.assert_close(
            projected[live].float(), expected_projection, rtol=1e-2, atol=1e-2
        )

    group_pos = t.pos & ~(ratio - 1)
    # fused_store_cache takes uint8, while the pool exposes an fp8 view;
    # compare and call any() through uint8 views of both buffers.
    kv_cache = torch.zeros(
        t.kv_cache.shape, dtype=torch.uint8, device=t.kv_cache.device
    )
    if not live.any():
        return kv_cache, tuple(torch.zeros_like(buf) for buf in t.index_cache)
    fused_store_cache(
        input=fake_quant_compressed_kv(
            rope_tail(latent[live], t.freqs[group_pos[live]], ROPE_DIM)
        ),
        cache=kv_cache,
        indices=t.out_loc[live],
        page_size=t.compressed_page,
        type="flashmla",
    )
    index_cache = tuple(torch.zeros_like(buf) for buf in t.index_cache)
    if t.index_k_split:
        from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache_hip import (
            store_fp4_index_k_cache_split,
        )
        from sglang.srt.layers.attention.dsv4.dsv41_sparse import _rope_fq4

        # the unfused ROCm chain: index_keys then the split-layout writer
        payload, scale = index_cache
        store_fp4_index_k_cache_split(
            _rope_fq4(t.k_norm(projected[live]), t.freqs[group_pos[live]], ROPE_DIM),
            payload.view(torch.float4_e2m1fn_x2),
            scale,
            t.out_loc[live],
            page_size=payload.shape[3],
            rne=True,
        )
    else:
        index_k_rope_pack(
            t.k_norm(projected[live]),
            t.freqs[group_pos[live]],
            ROPE_DIM,
            cache=index_cache[0],
            loc=t.out_loc[live],
        )
    return kv_cache, index_cache


class TestFusedLowRatioCompress(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # The pool reads the scheduler's config bags (spec, for the pair-ring
        # size), so they have to be published before one can be built.
        override = get_context().override_server_args(page_size=POOL_PAGE_SIZE)
        override.install()
        cls.addClassCleanup(override.restore)

    def _check_step(self, t, ratio: int, **kwargs):
        DeepseekV4AttnBackend._low_ratio_compress_fused(
            t.backend, t.layer, t.x, t.req, t.pos, **kwargs
        )
        ref_kv, ref_index = _reference(t, ratio)
        torch.cuda.synchronize()

        got_kv = t.kv_cache.view(torch.uint8)
        if (t.out_loc > 0).any():
            self.assertTrue(got_kv.any(), "the main-KV write published nothing")
            for got in t.index_cache:
                self.assertTrue(got.any(), "the index-K write published nothing")
        self.assertTrue(
            torch.equal(got_kv, ref_kv),
            f"{ratio=}: {int((got_kv != ref_kv).sum())} main-KV cache "
            f"bytes differ from the unfused chain",
        )
        for got, ref in zip(t.index_cache, ref_index):
            self.assertTrue(
                torch.equal(got, ref),
                f"{ratio=}: {int((got != ref).sum())} index-K "
                f"cache bytes differ from the unfused chain",
            )

    def test_matches_the_unfused_chain(self):
        for ratio in (1, 2):
            with self.subTest(ratio=ratio):
                self._check_step(_build(64, ratio, seed=164 + ratio), ratio)

    def test_declined_plugin_store_matches_the_unfused_chain(self):
        class DecliningOps:
            def __init__(self, result):
                self.result = result

            def project(self, layer, x):
                return None

            def fused_compress_and_index_k(self, **kwargs):
                return self.result

        for ratio in (1, 2):
            for result in (False, None):
                with self.subTest(ratio=ratio, result=result):
                    self._check_step(
                        _build(32, ratio, seed=132 + ratio),
                        ratio,
                        compressor_ops=DecliningOps(result),
                    )

    def test_pair_state_survives_the_next_decode_step(self):
        t = _build(8, 2, seed=3000)
        t.req.copy_(t.req.roll(1))
        state = t.backend.token_to_kv_pool.get_attention_compress_states(
            t.layer.layer_id
        ).kv_score_buffer.kv_score
        complete_slots = t.out_loc.clone()
        t.pos.sub_(1)
        t.out_loc.fill_(-1)
        projected = t.compressor.project_fused(t.x)
        expected_state = state.clone()
        write_rows = t.req * t.ring_size + t.pos % t.ring_size
        expected_state[write_rows] = projected
        self._check_step(t, 2)
        self.assertTrue(torch.equal(state, expected_state))

        t.pair_state = expected_state
        t.pos.add_(1)
        t.out_loc.copy_(complete_slots)
        t.x.normal_()
        self._check_step(t, 2)
        self.assertTrue(torch.equal(state, expected_state))

    def test_padded_rows_publish_nothing(self):
        n, pad = 5, 3
        for ratio in (1, 2):
            with self.subTest(ratio=ratio, mode="decode"):
                # The kernel sees the full bucket and must skip slot zero.
                t = _build(n + pad, ratio, seed=200 + ratio)
                core = t.backend.forward_metadata.core_metadata
                core.raw_out_loc[n:] = 0
                t.out_loc[n:] = 0
                self._check_step(t, ratio)

            with self.subTest(ratio=ratio, mode="prefill_break"):
                # One live token per request. Only the graph metadata is padded.
                t = _build(n, ratio, seed=200 + ratio)
                core = t.backend.forward_metadata.core_metadata
                core.raw_out_loc = F.pad(core.raw_out_loc, (0, pad))
                core.c1_out_loc = core.c2_out_loc = F.pad(t.out_loc, (0, pad))
                starts = t.req.int()
                self._check_step(
                    t, ratio, extend_offsets=(starts, torch.ones_like(starts))
                )
                self.assertEqual(core.raw_out_loc.numel(), n + pad)
                self.assertEqual(getattr(core, f"c{ratio}_out_loc").numel(), n + pad)

    def test_out_loc_metadata_padded_past_the_live_rows(self):
        """The decode kernels also require matching live row counts when only
        the out-loc metadata is padded past the live rows."""
        n, pad = 8, 5
        for ratio in (1, 2):
            with self.subTest(ratio=ratio):
                t = _build(n, ratio, seed=400 + ratio)
                core = t.backend.forward_metadata.core_metadata
                core.raw_out_loc = F.pad(core.raw_out_loc, (0, pad))
                core.c1_out_loc = core.c2_out_loc = F.pad(t.out_loc, (0, pad))
                self._check_step(t, ratio)
                self.assertEqual(core.raw_out_loc.numel(), n + pad)
                self.assertEqual(getattr(core, f"c{ratio}_out_loc").numel(), n + pad)

    def test_open_group_rows_publish_nothing(self):
        """A live ratio-2 token at an even position completes no group, so the metadata
        gives it c2_out_loc == -1; an index-K writer taking that -1 straight from
        the array would wrap to the last slot."""
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            _low_ratio_compression_metadata,
        )

        n, pending, ratio = 8, 3, 2
        t = _build(n, ratio, seed=300)
        core = t.backend.forward_metadata.core_metadata
        # One position back: even, so the tail's groups are still open.
        t.pos[-pending:] -= 1
        out_loc, _ = _low_ratio_compression_metadata(ratio, t.pos + 1, core.raw_out_loc)
        self.assertTrue(bool((out_loc[-pending:] == -1).all()), out_loc.tolist())
        self.assertTrue(bool((out_loc[:-pending] > 0).all()), out_loc.tolist())
        # _build hands the same tensor out as c2_out_loc and t.out_loc.
        core.c2_out_loc.copy_(out_loc)
        self._check_step(t, ratio)


if __name__ == "__main__":
    unittest.main()
