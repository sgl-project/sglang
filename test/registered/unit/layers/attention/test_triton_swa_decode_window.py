"""How many keys a sliding-window layer attends in prefill and in decode.

A layer with ``sliding_window_size = W`` attends to its token and the W before
it, ``[p - W, p]`` (W + 1 keys): models pass W = (HF window) - 1, and the Triton
extend kernel masks ``q <= k + W``. Each case below runs prefill and then one
decode step at positions past the window, and compares the outputs with naive
attention over the last W + 1 keys and over the last W keys.

* Triton backend over a unified pool with a window sub-pool: prefill reads
  W + 1 keys; decode reads ``min(seq_len, W)`` (``update_sliding_window_buffer``),
  so the decode check fails until that is fixed.
* AITER: the Triton ``unified_attention`` kernel called with the arguments
  ``AiterAttnBackend`` passes on its sliding-window paths (``window_size =
  (W - 1, 0)`` for decode and for unified-attention extend), on a paged cache.

Each case prints the key count its outputs match.
"""

import unittest

import torch

from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import MHAGeometry, WindowLayers, kv_layer_decls
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_hip
from sglang.test.kits.attention_unittest.attention_methods import (
    dense_attention as _kit,
)
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
    DenseAttentionCase,
    MockModelRunner,
    TinyModelConfig,
)
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import setup_allocator_context

# The kit enters a process-wide single-rank parallel override when imported;
# keep it to this module's tests.
_kit._parallel_override.__exit__(None, None, None)

_HEADS, _KV_HEADS, _HEAD_DIM = 4, 2, 128
_WINDOW = 8  # the layer's sliding_window_size, W
_DTYPE = torch.bfloat16
_CONTEXT = 64
# Prompt lengths, all past the window; decode then writes position len.
_PROMPTS = {1: 21, 2: 13}
_MATCH_COS = 0.9999


def _naive(q, keys, values, positions, num_keys):
    """Attention of q rows [n, H, D] at `positions` over each row's last
    `num_keys` keys ending at its position; keys/values [L, KV, D]."""
    group = _HEADS // _KV_HEADS
    out = []
    for i, pos in enumerate(positions):
        first = max(0, pos + 1 - num_keys)
        k = keys[first : pos + 1].float().repeat_interleave(group, dim=1)
        v = values[first : pos + 1].float().repeat_interleave(group, dim=1)
        scores = torch.einsum("hd,khd->hk", q[i].float(), k) * _HEAD_DIM**-0.5
        out.append(torch.einsum("hk,khd->hd", torch.softmax(scores, -1), v))
    return torch.stack(out)


def _cos(a, b):
    return torch.nn.functional.cosine_similarity(
        a.float().flatten(), b.float().flatten(), dim=0
    ).item()


def _keys_read(tag, actual, ref_w1, ref_w):
    """The key count (W + 1 or W) whose reference `actual` matches."""
    cos_w1, cos_w = _cos(actual, ref_w1), _cos(actual, ref_w)
    if cos_w1 > _MATCH_COS and cos_w1 > cos_w:
        read = "W + 1"
    elif cos_w > _MATCH_COS and cos_w > cos_w1:
        read = "W"
    else:
        read = "neither"
    print(
        f"[swa-window] {tag}: reads {read} keys "
        f"(cos vs W + 1 = {cos_w1:.6f}, vs W = {cos_w:.6f}; W = {_WINDOW})",
        flush=True,
    )
    return read


def _inputs(seed):
    """Per request: K and V for every position up to the decode token, and Q
    for every position."""
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def rand(n, heads):
        return torch.randn(
            (n, heads, _HEAD_DIM), generator=gen, device="cuda", dtype=_DTYPE
        )

    return {
        row: (rand(n + 1, _KV_HEADS), rand(n + 1, _KV_HEADS), rand(n + 1, _HEADS))
        for row, n in _PROMPTS.items()
    }


class _TritonRig:
    """One full layer (0) and one window layer (1, window W) in a unified pool,
    read by a Triton backend whose runner window is W, as a model with
    ``get_attention_sliding_window_size() == W`` gets."""

    def __init__(self):
        setup_allocator_context()
        geometry = MHAGeometry(
            head_num=_KV_HEADS,
            head_dim=_HEAD_DIM,
            v_head_dim=_HEAD_DIM,
            kv_cache_dtype=_DTYPE,
        )
        decls = kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=geometry,
            windows=[WindowLayers(layer_ids=(1,), geometry=geometry, window=_WINDOW)],
        )
        plan = plan_kv_storage(decls, page_size=1)
        sized = size_plan(
            plan,
            KVSizingInputs(
                full_tokens=512,
                window_tokens=512,
                state_slots=0,
                max_running_requests=4,
                context_len=_CONTEXT,
                req_to_token_row_width=_CONTEXT,
                alignment=1,
            ),
        )
        storage = build_kv_storage(
            plan,
            sized,
            UnifiedBuildContext(
                device="cuda",
                start_layer=0,
                end_layer=2,
                enable_memory_saver=False,
                need_sort=False,
                max_num_reqs=4,
                lazy_compaction=True,
            ),
        )
        case = DenseAttentionCase(
            name="swa_window",
            backend="triton",
            forward_mode=ForwardMode.EXTEND,
            num_heads=_HEADS,
            num_kv_heads=_KV_HEADS,
            page_size=1,
            prefix_lens=(0,) * 4,
            sliding_window_size=_WINDOW,
        )
        runner = MockModelRunner(
            case=case,
            model_config=TinyModelConfig(
                num_heads=_HEADS,
                num_kv_heads=_KV_HEADS,
                head_dim=_HEAD_DIM,
                hidden_size=_HEADS * _HEAD_DIM,
                context_len=_CONTEXT,
                sliding_window_size=_WINDOW,
            ),
            dtype=_DTYPE,
            device="cuda",
            max_context_len=_CONTEXT,
            head_dim=_HEAD_DIM,
            runner_batch_size=4,
        )
        self.allocator = storage.allocator
        runner.req_to_token_pool = storage.requests
        runner.token_to_kv_pool = self.allocator.get_kvcache()
        runner.token_to_kv_pool_allocator = self.allocator
        runner.sliding_window_size = _WINDOW
        runner.init_runner_ids()
        self.runner = runner
        self.backend = TritonAttnBackend(runner)
        runner.runner_ids.bind_and_verify_backends([self.backend])
        self.layers = [
            RadixAttention(
                num_heads=_HEADS,
                head_dim=_HEAD_DIM,
                scaling=_HEAD_DIM**-0.5,
                num_kv_heads=_KV_HEADS,
                layer_id=layer_id,
                sliding_window_size=window,
            )
            for layer_id, window in ((0, -1), (1, _WINDOW))
        ]
        self.ids = {}
        for row, n in _PROMPTS.items():
            self.ids[row] = self.allocator.alloc(n + 1)
            runner.req_to_token_pool.req_to_token[row, : n + 1] = self.ids[row].to(
                torch.int32
            )

    def step(self, rows, prefix_lens, input_lens, decode):
        mode = ForwardMode.DECODE if decode else ForwardMode.EXTEND
        seq_lens = [p + n for p, n in zip(prefix_lens, input_lens)]
        positions = [p + i for p, n in zip(prefix_lens, input_lens) for i in range(n)]
        out = torch.cat(
            [self.ids[r][p : p + n] for r, p, n in zip(rows, prefix_lens, input_lens)]
        )
        batch = ForwardBatch(
            forward_mode=mode,
            batch_size=len(rows),
            input_ids=torch.zeros(len(positions), dtype=torch.int64, device="cuda"),
            req_pool_indices=torch.tensor(rows, dtype=torch.int32, device="cuda"),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
            seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
            out_cache_loc=out,
            seq_lens_sum=sum(seq_lens),
            positions=torch.tensor(positions, dtype=torch.int64, device="cuda"),
        )
        self.runner.runner_ids.bind_own_plan(batch)
        if not decode:
            batch.extend_prefix_lens = torch.tensor(
                prefix_lens, dtype=torch.int32, device="cuda"
            )
            batch.extend_prefix_lens_cpu = list(prefix_lens)
            batch.extend_seq_lens = torch.tensor(
                input_lens, dtype=torch.int32, device="cuda"
            )
            batch.extend_seq_lens_cpu = list(input_lens)
            batch.extend_num_tokens = sum(input_lens)
        self.backend.init_forward_metadata(batch)
        return batch


@unittest.skipUnless(torch.cuda.is_available(), "GPU required")
class TestTritonSlidingWindowKeys(CustomTestCase):
    def setUp(self):
        override = get_parallel().override(attn_tp_size=1, attn_dcp_rank=0)
        override.__enter__()
        self.addCleanup(override.__exit__, None, None, None)

    def test_decode_reads_the_keys_prefill_reads(self):
        rig = _TritonRig()
        data = _inputs(seed=7)
        rows = sorted(_PROMPTS)
        window_layer = rig.layers[1]
        results = {}
        with torch.no_grad():
            for decode in (False, True):
                if decode:
                    prefix = [_PROMPTS[r] for r in rows]
                    lens = [1] * len(rows)
                else:
                    prefix = [0] * len(rows)
                    lens = [_PROMPTS[r] for r in rows]
                batch = rig.step(rows, prefix, lens, decode)
                positions = [
                    [p + i for i in range(n)] for p, n in zip(prefix, lens)
                ]
                k, v, q = (
                    torch.cat(
                        [data[r][i][pos[0] : pos[-1] + 1] for r, pos in zip(rows, positions)]
                    )
                    for i in range(3)
                )
                # The full layer writes and reads its own K/V too.
                fn = rig.backend.forward_decode if decode else rig.backend.forward_extend
                fn(q.reshape(len(q), -1), k, v, rig.layers[0], batch)
                actual = fn(q.reshape(len(q), -1), k, v, window_layer, batch)
                actual = actual.view(len(q), _HEADS, _HEAD_DIM)
                # Only the rows past the window tell W from W + 1.
                refs = {}
                for num_keys in (_WINDOW + 1, _WINDOW):
                    refs[num_keys] = torch.cat(
                        [
                            _naive(
                                data[r][2][pos[0] : pos[-1] + 1],
                                data[r][0],
                                data[r][1],
                                pos,
                                num_keys,
                            )
                            for r, pos in zip(rows, positions)
                        ]
                    )
                past = torch.tensor(
                    [p >= _WINDOW for pos in positions for p in pos], device="cuda"
                )
                kind = "decode" if decode else "prefill"
                results[kind] = _keys_read(
                    f"triton {kind}",
                    actual[past],
                    refs[_WINDOW + 1][past],
                    refs[_WINDOW][past],
                )
        self.assertEqual(results["prefill"], "W + 1")
        self.assertEqual(
            results["decode"],
            "W + 1",
            "Triton decode reads a different key count than Triton prefill",
        )


def _aiter_unified_attention():
    try:
        from aiter.ops.triton.attention.unified_attention import unified_attention
    except ImportError:
        return None
    return unified_attention


@unittest.skipUnless(is_hip(), "ROCm required")
@unittest.skipUnless(_aiter_unified_attention() is not None, "aiter required")
class TestAiterUnifiedSlidingWindowKeys(CustomTestCase):
    """AiterAttnBackend serves sliding-window layers through aiter's
    `unified_attention` (always with a window sub-pool) and passes
    `window_size = (sliding_window_size - 1, 0)` in decode and in extend; this
    makes those calls on a paged cache holding every request's K/V."""

    _PAGE = 16

    def _run(self, data, rows, positions):
        unified_attention = _aiter_unified_attention()
        page = self._PAGE
        pages_per_row = -(-(max(_PROMPTS.values()) + 1) // page)
        num_pages = pages_per_row * len(rows)
        k_cache = torch.zeros(
            (num_pages, page, _KV_HEADS, _HEAD_DIM), dtype=_DTYPE, device="cuda"
        )
        v_cache = torch.zeros_like(k_cache)
        block_table = torch.zeros(
            (len(rows), pages_per_row), dtype=torch.int32, device="cuda"
        )
        seq_lens, q, cu = [], [], [0]
        for i, (r, pos) in enumerate(zip(rows, positions)):
            n = pos[-1] + 1  # keys up to the last query position
            block_table[i] = torch.arange(
                i * pages_per_row, (i + 1) * pages_per_row, device="cuda"
            )
            flat_k = k_cache[i * pages_per_row : (i + 1) * pages_per_row].view(
                -1, _KV_HEADS, _HEAD_DIM
            )
            flat_v = v_cache[i * pages_per_row : (i + 1) * pages_per_row].view(
                -1, _KV_HEADS, _HEAD_DIM
            )
            flat_k[:n] = data[r][0][:n]
            flat_v[:n] = data[r][1][:n]
            seq_lens.append(n)
            q.append(data[r][2][pos[0] : pos[-1] + 1])
            cu.append(cu[-1] + len(pos))
        q = torch.cat(q).contiguous()
        out = torch.empty_like(q)
        unified_attention(
            q=q,
            k=k_cache,
            v=v_cache,
            out=out,
            cu_seqlens_q=torch.tensor(cu, dtype=torch.int32, device="cuda"),
            seqused_k=torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
            max_seqlen_q=max(len(p) for p in positions),
            max_seqlen_k=pages_per_row * page,
            softmax_scale=_HEAD_DIM**-0.5,
            causal=True,
            window_size=(_WINDOW - 1, 0),
            block_table=block_table,
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            sinks=None,
        )
        return out

    def test_unified_attention_window_keys(self):
        data = _inputs(seed=11)
        rows = sorted(_PROMPTS)
        results = {}
        with torch.no_grad():
            for kind in ("prefill", "decode"):
                if kind == "decode":
                    positions = [[_PROMPTS[r]] for r in rows]
                else:
                    positions = [list(range(_PROMPTS[r])) for r in rows]
                actual = self._run(data, rows, positions)
                refs = {
                    num_keys: torch.cat(
                        [
                            _naive(
                                data[r][2][pos[0] : pos[-1] + 1],
                                data[r][0],
                                data[r][1],
                                pos,
                                num_keys,
                            )
                            for r, pos in zip(rows, positions)
                        ]
                    )
                    for num_keys in (_WINDOW + 1, _WINDOW)
                }
                past = torch.tensor(
                    [p >= _WINDOW for pos in positions for p in pos], device="cuda"
                )
                results[kind] = _keys_read(
                    f"aiter unified_attention {kind}, window_size=(W - 1, 0)",
                    actual[past],
                    refs[_WINDOW + 1][past],
                    refs[_WINDOW][past],
                )
        # The keys the layer means, and the ones Triton prefill reads.
        self.assertEqual(results["prefill"], "W + 1")
        self.assertEqual(results["decode"], "W + 1")


if __name__ == "__main__":
    unittest.main()
