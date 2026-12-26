"""DFlash fused context-KV materialization into the draft KV cache."""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.speculative.fused_kv_materialize import (
    FusedKVMaterializeHelper,
)
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.mem_cache.memory_pool import _set_mha_kv_buffer_prefix_valid
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

DEVICE = torch.device("cuda")
# The Qwen4-35B-A3B DFlash2 draft: 5 layers of 2 KV heads x 128.
LAYERS, HEADS, HEAD_DIM, HIDDEN = 5, 2, 128, 256
Q_SIZE, KV_SIZE = 8 * HEAD_DIM, HEADS * HEAD_DIM
MAX_POS = 1 << 16
SLOTS = 1 << 15
BF16 = torch.bfloat16


def _helper(*, rotary_dim: int, seed: int) -> FusedKVMaterializeHelper:
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    rope = get_rope(
        HEAD_DIM,
        rotary_dim=rotary_dim,
        max_position=MAX_POS,
        base=10_000_000,
        is_neox_style=True,
    ).to(DEVICE)
    layers = []
    for _ in range(LAYERS):
        qkv = torch.randn(
            Q_SIZE + 2 * KV_SIZE, HIDDEN, device=DEVICE, dtype=BF16, generator=g
        )
        k_norm = torch.randn(HEAD_DIM, device=DEVICE, dtype=BF16, generator=g)
        attn = SimpleNamespace(
            num_kv_heads=HEADS,
            head_dim=HEAD_DIM,
            q_size=Q_SIZE,
            kv_size=KV_SIZE,
            rotary_emb=rope,
            qkv_proj=SimpleNamespace(weight=qkv / HIDDEN**0.5),
            k_norm=SimpleNamespace(weight=1 + 0.1 * k_norm, variance_epsilon=1e-6),
        )
        layers.append(SimpleNamespace(self_attn=attn))
    return FusedKVMaterializeHelper(
        layers=layers,
        rotary_emb=rope,
        num_kv_heads=HEADS,
        head_dim=HEAD_DIM,
        device=DEVICE,
        max_position_hint=MAX_POS,
    )


def _caches(page: int) -> list:
    """K caches of every layer, then V caches: slot rows, or HND pages."""
    if page == 1:
        shape = (SLOTS, HEADS, HEAD_DIM)
    else:
        shape = (SLOTS // page, HEADS, page, HEAD_DIM)
    return [torch.zeros(shape, device=DEVICE, dtype=BF16) for _ in range(2 * LAYERS)]


def _two_pass_writer(caches, *, page, loc_2d, commit_lens):
    """materialize()'s per-layer store, as the draft pool's prefix-valid writer."""

    def write(layer_idx, cache_k, cache_v):
        pool = SimpleNamespace(
            k_buffer=[caches[layer_idx]],
            v_buffer=[caches[LAYERS + layer_idx]],
            use_hnd=page > 1,
            page_size=page,
            head_dim=HEAD_DIM,
            v_head_dim=HEAD_DIM,
            row_dim=KV_SIZE,
            v_row_dim=KV_SIZE,
            dtype=BF16,
            store_dtype=BF16,
            start_layer=0,
        )
        _set_mha_kv_buffer_prefix_valid(
            pool, SimpleNamespace(layer_id=0), loc_2d, commit_lens, cache_k, cache_v
        )

    return write


def _inputs(*, rows: int, page: int, seed: int):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    hidden = torch.randn(rows, HIDDEN, device=DEVICE, dtype=BF16, generator=g)
    positions = torch.randint(0, MAX_POS, (rows,), device=DEVICE, generator=g)
    # Page 0 holds the padding slot.
    loc = torch.randperm(SLOTS - page, device=DEVICE, generator=g)[:rows] + page
    return hidden, positions, loc


def _assert_same_bytes(test, want, got):
    for w, g in zip(want, got):
        test.assertTrue(torch.equal(w.view(torch.int16), g.view(torch.int16)))


class TestDirectCacheStore(CustomTestCase):
    def _check(self, *, page, rotary_dim, commit):
        helper = _helper(rotary_dim=rotary_dim, seed=page + rotary_dim)
        # A verify block of 8 per request with commit lengths, or one prefill chunk.
        rows_per_req = 8 if commit is not None else 300
        bs = len(commit) if commit is not None else 1
        hidden, positions, loc = _inputs(rows=bs * rows_per_req, page=page, seed=bs)
        loc_2d = loc.view(bs, rows_per_req)
        commit_lens = torch.tensor(
            commit or [rows_per_req], device=DEVICE, dtype=torch.int32
        )

        want, got = _caches(page), _caches(page)
        helper.materialize(
            hidden,
            positions,
            write_layer_kv=_two_pass_writer(
                want, page=page, loc_2d=loc_2d, commit_lens=commit_lens
            ),
        )
        cache = helper.cache_for(
            k_buffers=got[:LAYERS], v_buffers=got[LAYERS:], page_size=page
        )
        self.assertIsNotNone(cache)
        helper.materialize_into_cache(
            ctx_hidden=hidden,
            positions=positions,
            cache=cache,
            loc=loc_2d if commit is not None else loc,
            commit_lens=commit_lens if commit is not None else None,
        )
        self.assertTrue(want[0].ne(0).any())
        _assert_same_bytes(self, want, got)

    def test_matches_two_pass_writer(self):
        for page in (1, 64):
            for rotary_dim in (HEAD_DIM, HEAD_DIM // 2):
                for commit in ([8, 3, 0, 5, 1, 8, 8], None):
                    with self.subTest(page=page, rotary_dim=rotary_dim, commit=commit):
                        self._check(page=page, rotary_dim=rotary_dim, commit=commit)

    def test_rejects_odd_rotary_dim(self):
        with self.assertRaisesRegex(ValueError, "Invalid fused KV rotary"):
            FusedKVMaterializeHelper(
                layers=[],
                rotary_emb=SimpleNamespace(rotary_dim=63, is_neox_style=True),
                num_kv_heads=HEADS,
                head_dim=HEAD_DIM,
                device=DEVICE,
            )

    def test_rejects_other_cache_dtype(self):
        helper = _helper(rotary_dim=HEAD_DIM, seed=0)
        caches = [c.to(torch.float8_e4m3fn) for c in _caches(1)]
        self.assertIsNone(
            helper.cache_for(
                k_buffers=caches[:LAYERS], v_buffers=caches[LAYERS:], page_size=1
            )
        )


def _occupy(freed: list, held: list) -> None:
    """Allocate on the current stream until every freed (ptr, nbytes) block is back."""
    for ptr, nbytes in freed:
        for _ in range(16):
            if any(buf.data_ptr() == ptr for buf in held):
                break
            held.append(torch.empty(nbytes, dtype=torch.uint8, device=DEVICE))
        else:
            raise AssertionError("the caching allocator kept the freed block")


class TestCapturedAppend(CustomTestCase):
    def _check(self, *, direct):
        """A captured append must not write into helper workspace that a later,
        larger eager append freed and the allocator handed to other tensors."""
        helper = _helper(rotary_dim=HEAD_DIM, seed=7)
        # Over 10 MiB per workspace buffer, so each gets its own allocator segment.
        small = 4104
        hidden, positions, loc = _inputs(rows=small, page=1, seed=1)
        loc_2d = loc.view(-1, 8)
        commit_lens = torch.full(
            (loc_2d.shape[0],), 8, device=DEVICE, dtype=torch.int32
        )
        caches = _caches(1)
        cache = helper.cache_for(
            k_buffers=caches[:LAYERS], v_buffers=caches[LAYERS:], page_size=1
        )
        writer = _two_pass_writer(
            caches, page=1, loc_2d=loc_2d, commit_lens=commit_lens
        )

        def append():
            if direct:
                helper.materialize_into_cache(
                    ctx_hidden=hidden,
                    positions=positions,
                    cache=cache,
                    loc=loc_2d,
                    commit_lens=commit_lens,
                )
            else:
                helper.materialize(hidden, positions, write_layer_kv=writer)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        held = []
        with torch.cuda.stream(stream):
            # Sizes the workspace to `small` rows.
            append()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                append()
            freed = [
                (buf.data_ptr(), buf.nbytes)
                for buf in (
                    helper._proj_workspace,
                    helper._k_workspace,
                    helper._v_workspace,
                )
            ]
            # Regrown buffers too large to reuse a freed block.
            big_hidden, big_positions, _ = _inputs(rows=4 * small, page=1, seed=2)
            helper.materialize(
                big_hidden, big_positions, write_layer_kv=lambda *args: None
            )
            _occupy(freed, held)
            for buf in held:
                buf.fill_(0x5A)
            new_hidden, new_positions, _ = _inputs(rows=small, page=1, seed=3)
            hidden.copy_(new_hidden)
            positions.copy_(new_positions)
            for c in caches:
                c.zero_()
            graph.replay()
        torch.cuda.synchronize()

        for buf in held:
            self.assertTrue(buf.eq(0x5A).all())
        with torch.cuda.stream(stream):
            want = _caches(1)
            helper.materialize(
                hidden,
                positions,
                write_layer_kv=_two_pass_writer(
                    want, page=1, loc_2d=loc_2d, commit_lens=commit_lens
                ),
            )
        torch.cuda.synchronize()
        _assert_same_bytes(self, want, caches)

    def test_survives_workspace_growth(self):
        for direct in (False, True):
            with self.subTest(direct=direct):
                self._check(direct=direct)


if __name__ == "__main__":
    unittest.main()
