# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Unit and CUDA-graph equivalence tests for FlashInfer SWA wrapper skipping
and sync-free ``fast_prefill_plan`` on ``DFLASH_VERIFY``.
"""

import unittest
from functools import partial
from types import SimpleNamespace

import torch
import torch.nn as nn

from sglang.srt.layers.attention import flashinfer_backend as fb
from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend,
    FlashInferIndicesUpdaterDecode,
    FlashInferIndicesUpdaterPrefill,
    WrapperDispatch,
    _has_full_attn_layers,
    fast_decode_plan,
    fast_prefill_plan,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.spec_info import SpecInputType
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

try:
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper

    _HAS_FLASHINFER = True
except ImportError:
    _HAS_FLASHINFER = False

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


def _fake_radix_attn(window: int) -> RadixAttention:
    mod = RadixAttention.__new__(RadixAttention)
    nn.Module.__init__(mod)
    mod.sliding_window_size = window
    return mod


class _FakeModel(nn.Module):
    def __init__(self, windows):
        super().__init__()
        self.layers = nn.ModuleList([_fake_radix_attn(w) for w in windows])


def _make_dflash_verify_spec(width: int, custom_mask=None) -> DFlashVerifyInput:
    spec = DFlashVerifyInput.__new__(DFlashVerifyInput)
    spec.spec_input_type = SpecInputType.DFLASH_VERIFY
    spec.draft_token_num = width
    spec.num_tokens_per_req = width
    spec.ragged_verify_layout = None
    spec.custom_mask = custom_mask
    return spec


def _make_runner_ids(pool: torch.Tensor):
    def pack_read_stream(plan, **kw):
        lengths = kw["seq_lens"].cpu().tolist()
        rows = kw["req_pool_indices"].cpu().tolist()
        starts = (
            kw["kv_start_idx"].cpu().tolist()
            if kw.get("kv_start_idx") is not None
            else [0] * len(rows)
        )
        gathered = torch.cat(
            [pool[r, s : s + n] for r, s, n in zip(rows, starts, lengths)]
        )
        kw["out"][: gathered.numel()].copy_(gathered)

    return SimpleNamespace(
        reads_are_translated=False,
        pack_read_stream=pack_read_stream,
    )


def _make_prefill_updater(
    *,
    has_full_attn: bool,
    dispatch_reason,
    window_size: int | None,
    bs: int,
    pool: torch.Tensor,
    heads: int = 16,
    kv_heads: int = 4,
    dim: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
) -> FlashInferIndicesUpdaterPrefill:
    num_wrappers = 2 if dispatch_reason is not None else 1
    updater = FlashInferIndicesUpdaterPrefill.__new__(FlashInferIndicesUpdaterPrefill)
    updater.num_qo_heads = heads
    updater.num_kv_heads = kv_heads
    updater.head_dim = dim
    updater.data_type = dtype
    updater.q_data_type = dtype
    updater.sliding_window_size = window_size
    updater.attn_backend = SimpleNamespace(
        has_full_attn=has_full_attn,
        dispatch_reason=dispatch_reason,
        num_wrappers=num_wrappers,
        runner_ids=_make_runner_ids(pool),
        dq_paged_kernel_lens=None,
    )
    updater.kv_indptr = [
        torch.zeros(bs + 1, dtype=torch.int32, device=device)
        for _ in range(num_wrappers)
    ]
    updater.qo_indptr = [
        torch.zeros(bs + 1, dtype=torch.int32, device=device)
        for _ in range(num_wrappers)
    ]
    updater.kv_last_page_len = torch.ones(bs, dtype=torch.int32, device=device)
    updater._swa_kv_pool = None
    updater._swa_space = None
    updater.prefill_wrappers_ragged = [
        SimpleNamespace(begin_forward=lambda *a, **kw: None)
        for _ in range(num_wrappers)
    ]
    if dispatch_reason == WrapperDispatch.SLIDING_WINDOW:
        updater.update = updater.update_sliding_window
    elif dispatch_reason == WrapperDispatch.CROSS_ATTENTION:
        updater.update = updater.update_cross_attention
    else:
        updater.update = updater.update_single_wrapper
    return updater


class TestFlashInferAllSwaAndFastPrefillPlanCPU(CustomTestCase):
    def test_has_full_attn_layers_detection(self):
        # Instantiated RadixAttention modules are the primary source of truth,
        # including all-SWA models whose HF config omits `layer_types`.
        all_swa_runner = SimpleNamespace(
            model=_FakeModel([255, 255, 255]),
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace()),
        )
        self.assertFalse(_has_full_attn_layers(all_swa_runner))

        hybrid_runner = SimpleNamespace(
            model=_FakeModel([255, -1, 255]),
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(layer_types=["sliding_attention"] * 3)
            ),
        )
        self.assertTrue(_has_full_attn_layers(hybrid_runner))

        # Config fallback when model is unavailable (e.g. mocked runner).
        cfg_all_swa = SimpleNamespace(
            model=None,
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(layer_types=["sliding_attention"] * 5)
            ),
        )
        self.assertFalse(_has_full_attn_layers(cfg_all_swa))

        cfg_hybrid = SimpleNamespace(
            model=None,
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(
                    layer_types=["sliding_attention", "full_attention"]
                )
            ),
        )
        self.assertTrue(_has_full_attn_layers(cfg_hybrid))

        cfg_sliced = SimpleNamespace(
            model=None,
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(
                    num_hidden_layers=2,
                    layer_types=[
                        "sliding_attention",
                        "sliding_attention",
                        "full_attention",
                    ],
                )
            ),
        )
        self.assertFalse(_has_full_attn_layers(cfg_sliced))

        cfg_incomplete = SimpleNamespace(
            model=None,
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(
                    num_hidden_layers=3, layer_types=["sliding_attention"] * 2
                )
            ),
        )
        self.assertTrue(_has_full_attn_layers(cfg_incomplete))

        # Conservative default when neither model nor layer_types is available.
        cfg_unknown = SimpleNamespace(
            model=None,
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace()),
        )
        self.assertTrue(_has_full_attn_layers(cfg_unknown))

    def test_get_wrapper_idx_guards_all_swa_backend(self):
        backend = FlashInferAttnBackend.__new__(FlashInferAttnBackend)
        backend.num_wrappers = 2
        backend.dispatch_reason = WrapperDispatch.SLIDING_WINDOW
        backend.has_full_attn = False

        self.assertEqual(
            backend._get_wrapper_idx(SimpleNamespace(sliding_window_size=128)), 0
        )
        with self.assertRaises(AssertionError):
            backend._get_wrapper_idx(SimpleNamespace(sliding_window_size=-1))

        backend.has_full_attn = True
        self.assertEqual(
            backend._get_wrapper_idx(SimpleNamespace(sliding_window_size=-1)), 1
        )

    def test_decode_update_sliding_window_respects_has_full_attn(self):
        for has_full_attn, expected_ids in [(False, [0]), (True, [0, 1])]:
            with self.subTest(has_full_attn=has_full_attn):
                called = []
                updater = FlashInferIndicesUpdaterDecode.__new__(
                    FlashInferIndicesUpdaterDecode
                )
                updater.sliding_window_size = 64
                updater.attn_backend = SimpleNamespace(has_full_attn=has_full_attn)
                updater.kv_indptr = [
                    torch.zeros(3, dtype=torch.int32),
                    torch.zeros(3, dtype=torch.int32),
                ]
                updater._swa_kv_pool = None
                updater.call_begin_forward = lambda wrapper, *a, **kw: called.append(
                    wrapper.id
                )

                wrappers = [SimpleNamespace(id=0), SimpleNamespace(id=1)]
                seq_lens = torch.tensor([10, 128], dtype=torch.int32)
                updater.update_sliding_window(
                    seq_lens=seq_lens,
                    seq_lens_cpu=seq_lens.clone(),
                    seq_lens_sum=138,
                    decode_wrappers=wrappers,
                    encoder_lens=None,
                    spec_info=None,
                    plan=None,
                    req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
                )
                self.assertEqual(called, expected_ids)

    def test_init_forward_metadata_out_graph_installs_fast_plans_selectively(self):
        for has_full_attn, custom_mask, host_lens, expected_fast in [
            (False, None, True, [True, False]),
            (True, None, True, [True, True]),
            (False, torch.ones(8, dtype=torch.bool), True, [False, False]),
            (False, None, False, [False, False]),
        ]:
            with self.subTest(
                has_full_attn=has_full_attn,
                has_mask=custom_mask is not None,
                host_lens=host_lens,
            ):
                backend = FlashInferAttnBackend.__new__(FlashInferAttnBackend)
                backend.dispatch_reason = WrapperDispatch.SLIDING_WINDOW
                backend.has_full_attn = has_full_attn
                backend.prefill_backend = "fa2"
                backend.use_sliding_window_kv_pool = False
                backend._prepare_cuda_graph_metadata = lambda *a, **kw: None
                w0 = SimpleNamespace(begin_forward=lambda *a, **kw: None)
                w1 = SimpleNamespace(begin_forward=lambda *a, **kw: None)
                backend.prefill_cuda_graph_metadata = {2: [w0, w1]}
                recorded_padding = []
                backend.indices_updater_prefill = SimpleNamespace(
                    update=lambda *a, **kw: recorded_padding.append(
                        kw.get("num_padding")
                    )
                )
                spec = _make_dflash_verify_spec(width=8, custom_mask=custom_mask)
                fb_view = SimpleNamespace(
                    batch_size=2,
                    req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
                    seq_lens=torch.tensor([16, 1], dtype=torch.int32),
                    seq_lens_cpu=(
                        torch.tensor([24, 1], dtype=torch.int32) if host_lens else None
                    ),
                    seq_lens_sum=25,
                    encoder_lens=None,
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    spec_info=spec,
                    ragged_verify_layout=None,
                    positions=torch.zeros(16, dtype=torch.int64),
                    iteration_ids=None,
                    num_padding=1,
                )

                backend.init_forward_metadata_out_graph(fb_view, in_capture=True)

                self.assertEqual(recorded_padding, [1])
                installed = [
                    isinstance(w.begin_forward, partial)
                    and w.begin_forward.func is fast_prefill_plan
                    for w in (w0, w1)
                ]
                self.assertEqual(installed, expected_fast)

        # Cross-attention must keep plain plan() and accept num_padding cleanly.
        cross_updater = _make_prefill_updater(
            has_full_attn=True,
            dispatch_reason=WrapperDispatch.CROSS_ATTENTION,
            window_size=None,
            bs=2,
            pool=torch.arange(64, dtype=torch.int32).reshape(2, 32),
        )
        cross_calls = []
        cross_updater.call_begin_forward = lambda *a, **kw: cross_calls.append(
            kw.get("num_padding")
        )
        cross_updater.update(
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
            seq_lens=torch.tensor([4, 4], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([4, 4], dtype=torch.int32),
            seq_lens_sum=8,
            prefix_lens=torch.tensor([2, 2], dtype=torch.int32),
            prefill_wrappers=[SimpleNamespace(), SimpleNamespace()],
            use_ragged=False,
            encoder_lens=torch.tensor([2, 2], dtype=torch.int32),
            spec_info=None,
            plan=None,
            num_padding=1,
        )
        self.assertEqual(len(cross_calls), 2)

        # Decode capture also skips installing fast_decode_plan on unused wrapper 1.
        backend = FlashInferAttnBackend.__new__(FlashInferAttnBackend)
        backend.dispatch_reason = WrapperDispatch.SLIDING_WINDOW
        backend.has_full_attn = False
        backend.disable_cuda_graph_kv_split = False
        backend.use_sliding_window_kv_pool = False
        backend._prepare_cuda_graph_metadata = lambda *a, **kw: None
        d0 = SimpleNamespace(begin_forward=lambda *a, **kw: None)
        d1 = SimpleNamespace(begin_forward=lambda *a, **kw: None)
        backend.decode_cuda_graph_metadata = {2: [d0, d1]}
        backend.indices_updater_decode = SimpleNamespace(update=lambda *a, **kw: None)
        decode_fb = SimpleNamespace(
            batch_size=2,
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
            seq_lens=torch.tensor([16, 1], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([16, 1], dtype=torch.int32),
            seq_lens_sum=17,
            encoder_lens=None,
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
            ragged_verify_layout=None,
            positions=torch.zeros(2, dtype=torch.int64),
            iteration_ids=None,
        )
        backend.init_forward_metadata_out_graph(decode_fb, in_capture=True)
        self.assertTrue(
            isinstance(d0.begin_forward, partial)
            and d0.begin_forward.func is fast_decode_plan
        )
        self.assertFalse(isinstance(d1.begin_forward, partial))

    def test_host_kwargs_match_device_indptr_with_swa_clamp_and_padding(self):
        window = 64
        width = 8
        pool = torch.arange(6 * 300, dtype=torch.int32).reshape(6, 300)

        cases = [
            # (name, has_full_attn, dispatch_reason, active_prefixes, pad_fills)
            (
                "all_swa_mixed_padded",
                False,
                WrapperDispatch.SLIDING_WINDOW,
                [0, 20, 64, 180],
                [1, 100],
            ),
            (
                "hybrid_swa_and_full_padded",
                True,
                WrapperDispatch.SLIDING_WINDOW,
                [12, 150],
                [1],
            ),
            (
                "all_swa_unpadded",
                False,
                WrapperDispatch.SLIDING_WINDOW,
                [0, 63, 64, 65],
                [],
            ),
            ("all_swa_all_padded", False, WrapperDispatch.SLIDING_WINDOW, [], [1, 90]),
            ("full_single_wrapper_padded", True, None, [12, 150], [1, 5]),
        ]

        for name, has_full_attn, dispatch_reason, active_prefixes, pad_fills in cases:
            with self.subTest(name=name):
                bs = len(active_prefixes) + len(pad_fills)
                num_padding = len(pad_fills)
                updater = _make_prefill_updater(
                    has_full_attn=has_full_attn,
                    dispatch_reason=dispatch_reason,
                    window_size=window if dispatch_reason else None,
                    bs=bs,
                    pool=pool,
                )
                calls = {}

                def make_recording_wrapper(wid):
                    w = SimpleNamespace(
                        is_cuda_graph_enabled=True,
                        _custom_mask_buf=None,
                    )

                    def fake_fast_plan(self_w, qo_indptr, kv_indptr, *a, **kw):
                        calls[wid] = (qo_indptr.clone(), kv_indptr.clone(), kw)

                    # Trigger the exact `uses_fast_prefill` check in call_begin_forward
                    # while intercepting fast_prefill_plan's arguments.
                    w._fake_plan = fake_fast_plan
                    w.begin_forward = partial(fast_prefill_plan, w)
                    return w

                wrappers = [
                    make_recording_wrapper(i)
                    for i in range(updater.attn_backend.num_wrappers)
                ]

                # Active rows carry prefix + width on CPU; padded rows carry fill_value.
                seq_lens_dev = torch.tensor(
                    active_prefixes + pad_fills, dtype=torch.int32
                )
                seq_lens_cpu = torch.tensor(
                    [p + width for p in active_prefixes] + pad_fills, dtype=torch.int32
                )
                seq_lens_cpu_orig = seq_lens_cpu.clone()
                spec = _make_dflash_verify_spec(width=width)

                orig_fast = fb.fast_prefill_plan

                def spy_fast(self_w, qo_indptr, kv_indptr, *a, **kw):
                    self_w._fake_plan(self_w, qo_indptr, kv_indptr, *a, **kw)

                # Rebind partial so `wrapper_paged.begin_forward.func is fast_prefill_plan`
                # stays True under the monkeypatched symbol.
                fb.fast_prefill_plan = spy_fast
                try:
                    for w in wrappers:
                        w.begin_forward = partial(fb.fast_prefill_plan, w)
                    updater.update(
                        req_pool_indices=torch.arange(bs, dtype=torch.int32),
                        seq_lens=seq_lens_dev,
                        seq_lens_cpu=seq_lens_cpu,
                        seq_lens_sum=int(seq_lens_cpu.sum()),
                        prefix_lens=None,
                        prefill_wrappers=wrappers,
                        use_ragged=False,
                        encoder_lens=None,
                        spec_info=spec,
                        plan=None,
                        num_padding=num_padding,
                    )
                finally:
                    fb.fast_prefill_plan = orig_fast

                # Caller's int32 seq_lens_cpu buffer must never be mutated in place.
                self.assertTrue(torch.equal(seq_lens_cpu, seq_lens_cpu_orig))

                expected_wids = (
                    [0] if dispatch_reason is None or not has_full_attn else [0, 1]
                )
                self.assertEqual(sorted(calls.keys()), expected_wids)

                for wid in expected_wids:
                    qo_dev, kv_dev, kw = calls[wid]
                    self.assertTrue(torch.equal(kw["qo_indptr_host"], qo_dev))
                    self.assertTrue(torch.equal(kw["kv_indptr_host"], kv_dev))
                    self.assertTrue(torch.equal(kw["kv_lens_host"], kv_dev.diff()))
                    self.assertEqual(kw["max_q_len"], width)
                    self.assertEqual(kw["max_kv_len"], int(kv_dev.diff().max()))
                    if dispatch_reason == WrapperDispatch.SLIDING_WINDOW and wid == 0:
                        self.assertEqual(kw["window_left"], window)
                    else:
                        self.assertNotIn("window_left", kw)


@unittest.skipUnless(
    torch.cuda.is_available() and _HAS_FLASHINFER,
    "requires CUDA and flashinfer",
)
class TestFlashInferSwaFastPrefillPlanGPU(CustomTestCase):
    def setUp(self):
        torch.manual_seed(20261209)
        self.device = "cuda"
        self.workspace = torch.empty(256 << 20, dtype=torch.uint8, device=self.device)

    def _new_graph_wrapper(self, bs: int, max_kv_indices: int):
        return BatchPrefillWithPagedKVCacheWrapper(
            self.workspace,
            "NHD",
            use_cuda_graph=True,
            backend="fa2",
            qo_indptr_buf=torch.zeros(bs + 1, dtype=torch.int32, device=self.device),
            paged_kv_indptr_buf=torch.zeros(
                bs + 1, dtype=torch.int32, device=self.device
            ),
            paged_kv_indices_buf=torch.zeros(
                max_kv_indices, dtype=torch.int32, device=self.device
            ),
            paged_kv_last_page_len_buf=torch.ones(
                bs, dtype=torch.int32, device=self.device
            ),
        )

    def test_swa_dflash_verify_cuda_graph_replay_matches_upstream_plan(self):
        bs, width, window = 3, 8, 64
        heads, kv_heads, dim = 16, 4, 128
        dtype = torch.bfloat16
        row_width = 256
        capacity = bs * row_width

        pool = torch.arange(capacity, dtype=torch.int32, device=self.device).reshape(
            bs, row_width
        )
        k_cache = torch.randn(
            capacity, 1, kv_heads, dim, dtype=dtype, device=self.device
        )
        v_cache = torch.randn(
            capacity, 1, kv_heads, dim, dtype=dtype, device=self.device
        )
        q = torch.randn(bs * width, heads, dim, dtype=dtype, device=self.device)

        for has_full_attn in (False, True):
            with self.subTest(has_full_attn=has_full_attn):
                max_idx = capacity + 256
                ref_wrappers = [
                    self._new_graph_wrapper(bs, max_idx),
                    self._new_graph_wrapper(bs, max_idx),
                ]
                fast_wrappers = [
                    self._new_graph_wrapper(bs, max_idx),
                    self._new_graph_wrapper(bs, max_idx),
                ]
                updater_ref = _make_prefill_updater(
                    has_full_attn=has_full_attn,
                    dispatch_reason=WrapperDispatch.SLIDING_WINDOW,
                    window_size=window,
                    bs=bs,
                    pool=pool,
                    heads=heads,
                    kv_heads=kv_heads,
                    dim=dim,
                    dtype=dtype,
                    device=self.device,
                )
                updater_fast = _make_prefill_updater(
                    has_full_attn=has_full_attn,
                    dispatch_reason=WrapperDispatch.SLIDING_WINDOW,
                    window_size=window,
                    bs=bs,
                    pool=pool,
                    heads=heads,
                    kv_heads=kv_heads,
                    dim=dim,
                    dtype=dtype,
                    device=self.device,
                )
                spec = _make_dflash_verify_spec(width=width)
                req_pool_indices = torch.arange(
                    bs, dtype=torch.int32, device=self.device
                )

                # Step 0 (capture) + steps 1..3 (live replays covering <window,
                # ==window, >window, prefix==0, and graph-padded rows).
                steps = [
                    ([16, 16, 16], []),  # capture
                    ([20, 64, 200], []),  # mixed unpadded
                    ([180], [1, 1]),  # bs=1 padded to bucket 3
                    ([0, 140], [1]),  # zero prefix + >window + padding
                ]
                active_wids = [0, 1] if has_full_attn else [0]
                ref_graphs, fast_graphs = {}, {}
                ref_outs, fast_outs = {}, {}

                for step_idx, (active_prefixes, pad_fills) in enumerate(steps):
                    num_padding = len(pad_fills)
                    seq_lens_dev = torch.tensor(
                        active_prefixes + pad_fills,
                        dtype=torch.int32,
                        device=self.device,
                    )
                    seq_lens_cpu = torch.tensor(
                        [p + width for p in active_prefixes] + pad_fills,
                        dtype=torch.int32,
                    )
                    seq_lens_sum = int(seq_lens_cpu.sum())

                    updater_ref.update(
                        req_pool_indices,
                        seq_lens_dev,
                        seq_lens_cpu,
                        seq_lens_sum,
                        prefix_lens=None,
                        prefill_wrappers=ref_wrappers,
                        use_ragged=False,
                        encoder_lens=None,
                        spec_info=spec,
                        plan=None,
                        num_padding=num_padding,
                    )
                    updater_fast.update(
                        req_pool_indices,
                        seq_lens_dev,
                        seq_lens_cpu,
                        seq_lens_sum,
                        prefix_lens=None,
                        prefill_wrappers=fast_wrappers,
                        use_ragged=False,
                        encoder_lens=None,
                        spec_info=spec,
                        plan=None,
                        num_padding=num_padding,
                    )

                    if step_idx == 0:
                        # Capture graphs after initial real plan(), then install
                        # fast_prefill_plan on the active wrappers only.
                        for wid in active_wids:
                            g_ref = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g_ref):
                                o_ref = ref_wrappers[wid].run(q, (k_cache, v_cache))
                            ref_graphs[wid] = g_ref
                            ref_outs[wid] = o_ref

                            g_fast = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g_fast):
                                o_fast = fast_wrappers[wid].run(q, (k_cache, v_cache))
                            fast_graphs[wid] = g_fast
                            fast_outs[wid] = o_fast

                            fast_wrappers[wid].begin_forward = partial(
                                fast_prefill_plan, fast_wrappers[wid]
                            )
                        if not has_full_attn:
                            # Wrapper 1 must remain completely untouched for all-SWA.
                            self.assertIsNone(fast_wrappers[1]._cached_module)
                        continue

                    q.normal_()
                    for wid in active_wids:
                        self.assertEqual(
                            fast_wrappers[wid]._plan_info,
                            ref_wrappers[wid]._plan_info,
                        )
                        ref_graphs[wid].replay()
                        fast_graphs[wid].replay()
                        torch.testing.assert_close(
                            fast_outs[wid], ref_outs[wid], rtol=0, atol=0
                        )

                # Mutation check: feeding unclamped host lengths (> window + width)
                # into fast_prefill_plan must diverge from the upstream reference,
                # proving this test is sensitive to the SWA clamp.
                unclamped_lens = torch.tensor([28, 72, 208], dtype=torch.int32)
                unclamped_indptr = torch.zeros(bs + 1, dtype=torch.int32)
                unclamped_indptr[1:] = torch.cumsum(unclamped_lens, dim=0)
                seq_dev = torch.tensor(
                    [20, 64, 200], dtype=torch.int32, device=self.device
                )
                seq_cpu = torch.tensor([28, 72, 208], dtype=torch.int32)
                updater_ref.update(
                    req_pool_indices,
                    seq_dev,
                    seq_cpu,
                    int(seq_cpu.sum()),
                    prefix_lens=None,
                    prefill_wrappers=ref_wrappers,
                    use_ragged=False,
                    encoder_lens=None,
                    spec_info=spec,
                    plan=None,
                )
                ref_graphs[0].replay()
                fast_prefill_plan(
                    fast_wrappers[0],
                    ref_wrappers[0]._qo_indptr_buf,
                    ref_wrappers[0]._paged_kv_indptr_buf,
                    ref_wrappers[0]._paged_kv_indices_buf[
                        : int(ref_wrappers[0]._paged_kv_indptr_buf[-1])
                    ],
                    ref_wrappers[0]._paged_kv_last_page_len_buf,
                    heads,
                    kv_heads,
                    dim,
                    1,
                    causal=True,
                    window_left=window,
                    q_data_type=dtype,
                    kv_data_type=dtype,
                    qo_indptr_host=torch.arange(
                        0, (bs + 1) * width, width, dtype=torch.int32
                    ),
                    kv_indptr_host=unclamped_indptr,
                    kv_lens_host=unclamped_lens,
                    max_q_len=width,
                    max_kv_len=int(unclamped_lens.max()),
                )
                fast_graphs[0].replay()
                self.assertFalse(
                    torch.allclose(fast_outs[0], ref_outs[0], rtol=1e-2, atol=1e-2),
                    "unclamped host kv_lens should diverge from clamped SWA reference",
                )

    def test_swa_dflash_verify_fast_prefill_plan_is_sync_free(self):
        bs, width, window = 2, 8, 64
        heads, kv_heads, dim = 16, 4, 128
        dtype = torch.bfloat16
        dummy_src = torch.arange(1024, dtype=torch.int32, device=self.device)

        def gpu_pack_read_stream(plan, **kw):
            out = kw["out"]
            n = min(out.numel(), dummy_src.numel())
            out[:n].copy_(dummy_src[:n], non_blocking=True)

        spec = _make_dflash_verify_spec(width=width)
        req_pool_indices = torch.arange(bs, dtype=torch.int32, device=self.device)
        seq_lens_dev = torch.tensor([160, 1], dtype=torch.int32, device=self.device)
        seq_lens_cpu = torch.tensor([168, 1], dtype=torch.int32)

        for has_full_attn in (False, True):
            with self.subTest(has_full_attn=has_full_attn):
                wrappers = [
                    self._new_graph_wrapper(bs, 1024),
                    self._new_graph_wrapper(bs, 1024),
                ]
                updater = _make_prefill_updater(
                    has_full_attn=has_full_attn,
                    dispatch_reason=WrapperDispatch.SLIDING_WINDOW,
                    window_size=window,
                    bs=bs,
                    pool=dummy_src.view(1, -1),
                    heads=heads,
                    kv_heads=kv_heads,
                    dim=dim,
                    dtype=dtype,
                    device=self.device,
                )
                updater.attn_backend.runner_ids = SimpleNamespace(
                    reads_are_translated=False,
                    pack_read_stream=gpu_pack_read_stream,
                )

                # Capture-time plan() populates _cached_module on active wrappers.
                updater.update(
                    req_pool_indices,
                    seq_lens_dev,
                    seq_lens_cpu,
                    int(seq_lens_cpu.sum()),
                    prefix_lens=None,
                    prefill_wrappers=wrappers,
                    use_ragged=False,
                    encoder_lens=None,
                    spec_info=spec,
                    plan=None,
                    num_padding=1,
                )
                active = wrappers if has_full_attn else wrappers[:1]
                for w in active:
                    w.begin_forward = partial(fast_prefill_plan, w)

                torch.cuda.synchronize()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    updater.update(
                        req_pool_indices,
                        seq_lens_dev,
                        seq_lens_cpu,
                        int(seq_lens_cpu.sum()),
                        prefix_lens=None,
                        prefill_wrappers=wrappers,
                        use_ragged=False,
                        encoder_lens=None,
                        spec_info=spec,
                        plan=None,
                        num_padding=1,
                    )
                finally:
                    torch.cuda.set_sync_debug_mode("default")
                if not has_full_attn:
                    self.assertIsNone(wrappers[1]._cached_module)


if __name__ == "__main__":
    unittest.main()
