"""FlashInfer replays ragged (compact) target-verify CUDA graphs.

Each token tier keeps its own wrappers, the plan covers the whole tier over the
captured slots, and the host-side DFLASH fast plan (uniform arange) stays off
ragged wrappers.
"""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention import flashinfer_backend as fi
from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend,
    WrapperDispatch,
    fast_prefill_plan,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.ragged_verify import (
    RaggedVerifyLayout,
    build_capture_verify_lens,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

GRID = [4, 8, 12, 16]


def _layout(verify_lens):
    return RaggedVerifyLayout.from_verify_lens(
        verify_lens_cpu=verify_lens, device=torch.device("cpu"), grid=GRID
    )


def _backend(dispatch_reason=None):
    """A real backend on CPU buffers; only the FlashInfer wrappers are stand-ins."""
    runner = Mock(
        device="cpu",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        sliding_window_size=(
            8 if dispatch_reason is WrapperDispatch.SLIDING_WINDOW else None
        ),
        page_size=1,
        max_running_requests=4,
    )
    runner.req_to_token_pool.size = 4
    config = runner.model_config
    config.num_attention_heads = 16
    config.get_max_num_attention_heads.return_value = 16
    config.get_num_kv_heads.return_value = 2
    config.head_dim = 128
    config.is_encoder_decoder = dispatch_reason is WrapperDispatch.CROSS_ATTENTION
    config.hf_config.architectures = ["LlamaForCausalLM"]
    quant = runner.token_to_kv_pool.get_kv_cache_quant_method.return_value
    quant.resolve_attention_access.return_value = None
    quant.needs_global_scale.return_value = False
    with (
        patch.object(fi.DllmConfig, "from_server_args", return_value=None),
        patch.multiple(
            fi,
            resolve_window_kv_pool=Mock(return_value=None),
            resolve_window_id_space=Mock(return_value=None),
            get_parallel=Mock(
                return_value=SimpleNamespace(attn_tp_size=1, attn_dcp_size=1)
            ),
            get_exec=lambda: SimpleNamespace(
                features=SimpleNamespace(enable_mis=False),
                deterministic=SimpleNamespace(enable_deterministic_inference=False),
            ),
            get_platform=Mock(return_value=SimpleNamespace(is_sm100=False)),
            get_buffer=Mock(return_value=torch.empty(0)),
            get_cuda_graph_max_batch_size=Mock(return_value=4),
            should_use_tensor_core=Mock(return_value=False),
            BatchPrefillWithRaggedKVCacheWrapper=Mock(),
            BatchPrefillWithPagedKVCacheWrapper=Mock(),
            BatchDecodeWithPagedKVCacheWrapper=Mock(),
            create=True,
        ),
    ):
        backend = FlashInferAttnBackend(runner)
    backend.prefill_backend = "fa2"
    backend._create_prefill_wrappers = lambda bs, use_custom_mask=False: [
        SimpleNamespace(begin_forward=lambda *args, **kwargs: None)
    ]
    backend.indices_updater_prefill = Mock()
    return backend


def _verify_batch(bs, layout, *, num_tokens):
    spec_info = DFlashVerifyInput(
        draft_token=None,
        positions=None,
        draft_token_num=4,
        ragged_verify_layout=layout,
    )
    seq_lens = torch.full((bs,), 10, dtype=torch.int64)
    return SimpleNamespace(
        batch_size=bs,
        req_pool_indices=torch.arange(bs),
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens.clone(),
        seq_lens_sum=int(seq_lens.sum()),
        encoder_lens=None,
        forward_mode=ForwardMode.TARGET_VERIFY,
        spec_info=spec_info,
        ragged_verify_layout=layout,
        positions=torch.zeros(num_tokens, dtype=torch.int64),
        iteration_ids=None,
        out_cache_loc=None,
    )


def _planned(backend):
    kwargs = backend.indices_updater_prefill.update.call_args.kwargs
    return kwargs["prefill_wrappers"], kwargs["spec_info"]


class TestFlashInferRaggedVerifyGraph(unittest.TestCase):
    def test_tiers_sharing_slots_keep_their_own_wrappers(self):
        backend = _backend()
        self.assertTrue(backend.supports_ragged_verify_graph)
        planned = {}
        for tier, lens in ((8, [2, 2, 2, 2]), (12, [3, 3, 3, 3]), (8, [1, 3, 2, 2])):
            batch = _verify_batch(4, _layout(lens), num_tokens=tier)
            backend.init_forward_metadata_out_graph(batch, in_capture=True)
            wrappers, _ = _planned(backend)
            self.assertIs(backend.forward_metadata.prefill_wrappers, wrappers)
            self.assertIs(planned.setdefault(tier, wrappers), wrappers)
        self.assertIsNot(planned[8], planned[12])
        self.assertEqual(
            set(backend.prefill_cuda_graph_metadata), {("ragged", 8), ("ragged", 12)}
        )

    def test_plan_covers_the_tier_over_the_captured_slots(self):
        cases = (
            # (live verify lens, captured slots): fewer live rows than slots,
            # and every slot live with fewer tokens than the tier.
            ([1, 3, 2], 4),
            ([1, 3, 2], 3),
        )
        for lens, slots in cases:
            with self.subTest(lens=lens, slots=slots):
                backend = _backend()
                capture = _layout(
                    build_capture_verify_lens(
                        num_tokens=8, num_slots=slots, num_draft_tokens=4
                    )
                )
                backend.init_forward_metadata_out_graph(
                    _verify_batch(slots, capture, num_tokens=8), in_capture=True
                )
                live = _layout(lens)
                self.assertEqual(live.graph_num_tokens, 8)
                batch = _verify_batch(slots, live, num_tokens=8)
                backend.init_forward_metadata_out_graph(batch)
                _, spec_info = _planned(backend)
                padded = spec_info.ragged_verify_layout
                self.assertEqual(padded.bs, slots)
                self.assertEqual(int(padded.qo_indptr_device[-1]), 8)
                self.assertEqual(padded.total_verify_tokens, 8)
                # Real rows keep their lengths.
                self.assertEqual(
                    padded.verify_lens[: len(lens) - 1].tolist(), lens[:-1]
                )
                # The worker's spec input is left as it was.
                self.assertIs(batch.spec_info.ragged_verify_layout, live)

    def test_added_tokens_read_the_sink_not_past_the_request_row(self):
        """The tier's leftover tokens widen the last row's keys. Near the context
        limit those keys lie past its req_to_token row, i.e. in the next
        request's row or outside the table, so they must read the sink (id 0).
        With fewer live rows than slots, the padding rows hold those tokens."""
        row_width = 12
        req_to_token = torch.arange(1, 4 * row_width + 1).view(4, row_width)

        def pack_read_stream(plan, *, req_pool_indices, seq_lens, indptr, out, **_):
            for row, n, start in zip(
                req_pool_indices.tolist(), seq_lens.tolist(), indptr.tolist()
            ):
                self.assertLessEqual(n, row_width)
                out[start : start + n] = req_to_token[row, :n]

        def stale(size, **kwargs):
            return torch.full((size,), -1, **kwargs)

        # Two live rows of 10 cached + 2 verify tokens fill their table rows; the
        # 8-token tier adds 4 tokens. A padding slot has one cached token.
        live_ids = req_to_token[:2].flatten().tolist()
        pad_ids = req_to_token[2:, 0].tolist()
        cases = (
            # (slots, cached tokens, qo_indptr, kv_indptr, kv_indices)
            (2, [10, 10], [0, 2, 8], [0, 12, 28], live_ids + [0] * 4),
            (
                4,
                [10, 10, 1, 1],
                [0, 2, 4, 6, 8],
                [0, 12, 24, 27, 30],
                live_ids + [pad_ids[0], 0, 0, pad_ids[1], 0, 0],
            ),
        )
        for slots, cached, want_qo, want_kv, want_ids in cases:
            with self.subTest(slots=slots):
                backend = _backend()
                backend.init_forward_metadata_out_graph(
                    _verify_batch(slots, _layout([8 // slots] * slots), num_tokens=8),
                    in_capture=True,
                )
                live = RaggedVerifyLayout.from_verify_lens_device(
                    verify_lens=torch.tensor([2, 2]), graph_num_tokens=8
                )
                backend.init_forward_metadata_out_graph(
                    _verify_batch(slots, live, num_tokens=8)
                )
                _, spec_info = _planned(backend)
                with patch("sglang.srt.speculative.dflash_info.torch.empty", stale):
                    kv_indices, kv_indptr, qo_indptr, _ = (
                        spec_info.generate_attn_arg_prefill(
                            req_pool_indices=torch.arange(slots),
                            paged_kernel_lens=torch.tensor(cached),
                            paged_kernel_lens_sum=sum(cached),
                            runner_ids=SimpleNamespace(
                                pack_read_stream=pack_read_stream
                            ),
                            plan=None,
                        )
                    )
                self.assertEqual(qo_indptr.tolist(), want_qo)
                self.assertEqual(kv_indptr.tolist(), want_kv)
                self.assertEqual(kv_indices.tolist(), want_ids)

    def test_ragged_wrappers_keep_the_device_plan(self):
        backend = _backend()
        batch = _verify_batch(4, _layout([2, 2, 2, 2]), num_tokens=8)
        backend.init_forward_metadata_out_graph(batch, in_capture=True)
        (wrapper,) = backend.prefill_cuda_graph_metadata[("ragged", 8)]
        self.assertNotIsInstance(wrapper.begin_forward, partial)

        # A uniform DFLASH verify graph still gets the host fast plan.
        batch = _verify_batch(2, None, num_tokens=8)
        backend.init_forward_metadata_out_graph(batch, in_capture=True)
        (wrapper,) = backend.prefill_cuda_graph_metadata[2]
        self.assertIsInstance(wrapper.begin_forward, partial)
        self.assertIs(wrapper.begin_forward.func, fast_prefill_plan)

    def test_wrapper_pairs_refuse_ragged_verify(self):
        for reason in (WrapperDispatch.SLIDING_WINDOW, WrapperDispatch.CROSS_ATTENTION):
            with self.subTest(reason=reason):
                backend = _backend(reason)
                self.assertEqual(backend.dispatch_reason, reason)
                self.assertFalse(backend.supports_ragged_verify_graph)
                batch = _verify_batch(4, _layout([2, 2, 2, 2]), num_tokens=8)
                with self.assertRaises(NotImplementedError):
                    backend.init_forward_metadata_out_graph(batch, in_capture=True)


if __name__ == "__main__":
    unittest.main()
