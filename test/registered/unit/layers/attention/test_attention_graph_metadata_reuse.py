"""CUDA graph variants must retain the metadata storage replay refreshes."""

import unittest
from contextlib import ExitStack, contextmanager
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention import flashinfer_mla_backend as mla
from sglang.srt.layers.attention import trtllm_mla_backend as trtllm_mla
from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _init_mla_graph_state(backend):
    backend.init_cuda_graph_state(
        2, 2, kv_indices_buf=torch.zeros(32, dtype=torch.int32)
    )


class TestFlashInferCudaGraphMetadataReuse(CustomTestCase):
    def test_variants_share_wrappers_until_the_graph_state_is_reinitialized(self):
        for mode in (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DLLM_EXTEND,
            ForwardMode.DRAFT_EXTEND_V2,
        ):
            with self.subTest(mode=mode):
                backend = FlashInferAttnBackend.__new__(FlashInferAttnBackend)
                backend.decode_cuda_graph_metadata = {}
                backend.prefill_cuda_graph_metadata = {}
                backend.dllm_graph_ragged_wrappers = []
                backend.draft_extend_cuda_graph_metadata = {}
                backend.num_wrappers = 1
                backend.max_kv_len = 4
                backend.skip_prefill = True
                backend.use_sliding_window_kv_pool = False
                backend.use_paged = False
                backend.init_cuda_graph_state(
                    4, 4, kv_indices_buf=torch.zeros(16, dtype=torch.int32)
                )
                backend._create_decode_wrappers = lambda bs, num_tokens: [object()]
                backend._create_prefill_wrappers = lambda bs, use_custom_mask=False: [
                    object()
                ]
                field = "decode_wrappers" if mode.is_decode() else "prefill_wrappers"
                backend._prepare_cuda_graph_metadata(2, 2, mode, None)
                first = getattr(backend.forward_metadata, field)
                backend._prepare_cuda_graph_metadata(2, 2, mode, None)
                self.assertIs(getattr(backend.forward_metadata, field), first)
                backend._prepare_cuda_graph_metadata(4, 4, mode, None)
                self.assertIsNot(getattr(backend.forward_metadata, field), first)
                backend._prepare_cuda_graph_metadata(2, 2, mode, None)
                self.assertIs(getattr(backend.forward_metadata, field), first)

                # A re-initialized state (recapture) binds new buffers.
                backend.init_cuda_graph_state(
                    4, 4, kv_indices_buf=torch.zeros(16, dtype=torch.int32)
                )
                backend._prepare_cuda_graph_metadata(2, 2, mode, None)
                self.assertIsNot(getattr(backend.forward_metadata, field), first)

    def test_dllm_graph_metadata_matches_paged_prefill_mode(self):
        for use_paged in (False, True):
            with self.subTest(use_paged=use_paged):
                backend = FlashInferAttnBackend.__new__(FlashInferAttnBackend)
                backend.prefill_cuda_graph_metadata = {}
                backend.dllm_graph_ragged_wrappers = []
                backend.use_paged = use_paged
                backend._create_prefill_wrappers = lambda bs, use_custom_mask=False: [
                    object()
                ]
                backend._prepare_cuda_graph_metadata(
                    2, 8, ForwardMode.DLLM_EXTEND, None
                )
                self.assertEqual(backend.forward_metadata.use_ragged, not use_paged)

    def test_mla_replay_refreshes_shared_wrappers_until_the_state_is_reinitialized(
        self,
    ):
        for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
            with self.subTest(mode=mode):
                backend = mla.FlashInferMLAAttnBackend.__new__(
                    mla.FlashInferMLAAttnBackend
                )
                backend.decode_cuda_graph_metadata = {}
                backend.prefill_cuda_graph_metadata = {}
                backend.workspace_buffer = object()
                backend.device = "cpu"
                backend.q_indptr_decode = torch.arange(3, dtype=torch.int32)
                backend.kv_indptr = torch.zeros(3, dtype=torch.int32)
                backend.fast_plan_qo_indptr_cpu = torch.zeros(3, dtype=torch.int32)
                backend.fast_plan_kv_indptr_cpu = torch.zeros(3, dtype=torch.int32)
                backend.fast_plan_kv_len_arr_cpu = torch.zeros(2, dtype=torch.int32)
                _init_mla_graph_state(backend)

                def update_decode(lengths, *args, decode_wrapper, **kwargs):
                    if not kwargs["init_metadata_replay"]:
                        self.assertNotIsInstance(decode_wrapper.plan, partial)
                    decode_wrapper.lengths.copy_(lengths)

                def update_prefill(
                    indices, lengths, *args, prefill_wrapper_paged, **kwargs
                ):
                    prefill_wrapper_paged.lengths.copy_(lengths)

                backend.indices_updater_decode = SimpleNamespace(update=update_decode)
                backend.indices_updater_prefill = SimpleNamespace(update=update_prefill)
                lengths = torch.tensor([1, 1], dtype=torch.int64)
                batch = SimpleNamespace(
                    batch_size=2,
                    req_pool_indices=torch.arange(2),
                    seq_lens=lengths,
                    seq_lens_cpu=lengths,
                    seq_lens_sum=2,
                    positions=torch.arange(2),
                    forward_mode=mode,
                    spec_info=SimpleNamespace(
                        draft_token_num=1,
                        spec_input_type=mla.SpecInputType.EAGLE_VERIFY,
                    ),
                    ragged_verify_layout=None,
                    iteration_ids=None,
                )
                with (
                    patch.object(
                        mla,
                        "BatchMLAPagedAttentionWrapper",
                        side_effect=lambda *a, **k: SimpleNamespace(
                            lengths=torch.zeros(2, dtype=torch.int64), plan=Mock()
                        ),
                        create=True,
                    ) as wrapper_cls,
                    patch.object(mla, "update_local_kv_lens_for_dcp"),
                ):
                    backend.init_forward_metadata_out_graph(batch, in_capture=True)
                    field = "decode_wrapper" if mode.is_decode() else "prefill_wrapper"
                    first = getattr(backend.forward_metadata, field)
                    backend.init_forward_metadata_out_graph(batch, in_capture=True)
                    lengths.copy_(torch.tensor([7, 11]))
                    batch.seq_lens_sum = 18
                    backend.init_forward_metadata_out_graph(batch)

                    torch.testing.assert_close(first.lengths, lengths)

                    # A re-initialized state plans a new wrapper on its buffers.
                    _init_mla_graph_state(backend)
                    backend.init_forward_metadata_out_graph(batch, in_capture=True)
                    self.assertIsNot(getattr(backend.forward_metadata, field), first)
                    self.assertEqual(wrapper_cls.call_count, 2)
                    self.assertIs(
                        wrapper_cls.call_args.kwargs["kv_indices"],
                        backend.cuda_graph_kv_indices,
                    )


class TestTRTLLMMLAGraphMetadata(unittest.TestCase):
    @patch.object(
        trtllm_mla, "get_parallel", return_value=SimpleNamespace(dcp_enabled=False)
    )
    def test_replay_updates_captured_storage_and_isolates_keys(self, _parallel):
        backend = trtllm_mla.TRTLLMMLABackend.__new__(trtllm_mla.TRTLLMMLABackend)
        backend.decode_cuda_graph_metadata = {}
        backend.decode_cuda_graph_kv_indices = torch.zeros((4, 4), dtype=torch.int32)
        backend.max_kv_len = 32
        backend.num_draft_tokens = 3
        backend._calc_padded_blocks = lambda _: 4
        backend.runner_ids = SimpleNamespace(
            is_translating=True,
            copy_page_table=lambda plan, out: out.copy_(plan[: out.shape[0]]),
        )
        captured = []
        for index, mode in enumerate(
            (
                ForwardMode.DECODE,
                ForwardMode.TARGET_VERIFY,
                ForwardMode.DRAFT_EXTEND_V2,
            )
        ):
            with self.subTest(mode=mode):
                lengths = torch.ones(2, dtype=torch.int64)
                backend._init_cuda_graph_metadata(2, mode, lengths.device)
                first = backend.forward_decode_metadata
                captured.append(first.seq_lens_k)
                backend._init_cuda_graph_metadata(2, mode, lengths.device)
                page_table = (
                    torch.arange(8, dtype=torch.int32).reshape(2, 4) + 8 * index
                )
                lengths.copy_(torch.tensor([7 + index, 11 + index]))
                batch = SimpleNamespace(
                    forward_mode=mode,
                    batch_size=2,
                    iteration_ids=page_table,
                    req_pool_indices=torch.tensor([0, 1]),
                    seq_lens=lengths,
                )
                backend.init_forward_metadata_out_graph(batch)
                backend.init_forward_metadata_in_graph(batch)

                expected = lengths.to(torch.int32)
                if mode.is_target_verify():
                    expected += backend.num_draft_tokens
                torch.testing.assert_close(first.seq_lens_k, expected)
                torch.testing.assert_close(first.block_kv_indices, page_table)

        lengths = torch.ones(4, dtype=torch.int64)
        backend._init_cuda_graph_metadata(4, ForwardMode.DECODE, lengths.device)
        captured.append(backend.forward_decode_metadata.seq_lens_k)
        self.assertEqual(len({buffer.data_ptr() for buffer in captured}), 4)
        backend._init_cuda_graph_metadata(2, ForwardMode.IDLE, lengths.device)
        self.assertEqual(
            backend.forward_decode_metadata.seq_lens_k.data_ptr(),
            captured[0].data_ptr(),
        )

    def _trtllm_mla_cpu_env(
        self, *, num_draft_tokens: int, page_size: int = 64, max_kv_len: int = 256
    ):
        @contextmanager
        def _ctx():
            num_pages = max_kv_len // page_size
            req_to_token = torch.zeros((4, max_kv_len), dtype=torch.int32)
            for req in range(4):
                for page in range(num_pages):
                    page_id = 10 * (req + 1) + page
                    start = page * page_size
                    req_to_token[req, start : start + page_size] = (
                        page_id * page_size + torch.arange(page_size, dtype=torch.int32)
                    )
            model_runner = SimpleNamespace(
                device="cpu",
                model=torch.nn.Module(),
                model_config=SimpleNamespace(
                    num_attention_heads=16,
                    get_num_kv_heads=lambda _tp: 1,
                    kv_lora_rank=512,
                    qk_nope_head_dim=128,
                    qk_rope_head_dim=64,
                    v_head_dim=128,
                ),
                req_to_token_pool=SimpleNamespace(
                    size=4, row_width=max_kv_len, req_to_token=req_to_token
                ),
                token_to_kv_pool=None,
                runner_ids=SimpleNamespace(is_translating=False),
                page_size=page_size,
                kv_cache_dtype=torch.bfloat16,
                dtype=torch.bfloat16,
                max_running_requests=4,
                sliding_window_size=None,
                is_draft_worker=False,
            )
            orig_zeros = torch.zeros

            def _no_pin_zeros(*args, pin_memory=False, **kwargs):
                return orig_zeros(*args, **kwargs)

            parallel = SimpleNamespace(
                attn_tp_size=1, attn_dcp_size=1, dcp_enabled=False
            )
            schedule = SimpleNamespace(
                page_size=page_size, disable_chunked_prefix_cache=True
            )
            spec = SimpleNamespace(
                speculative_num_draft_tokens=num_draft_tokens,
                speculative_draft_window_size=None,
            )
            patches = (
                (
                    mla,
                    "BatchPrefillWithRaggedKVCacheWrapper",
                    {"create": True, "side_effect": lambda *a, **k: object()},
                ),
                (
                    mla,
                    "BatchMLAPagedAttentionWrapper",
                    {"create": True, "side_effect": lambda *a, **k: object()},
                ),
                (
                    mla,
                    "FlashInferMLAIndicesUpdaterPrefill",
                    {"side_effect": lambda *a, **k: object()},
                ),
                (
                    mla,
                    "FlashInferMLAIndicesUpdaterDecode",
                    {"side_effect": lambda *a, **k: object()},
                ),
                (
                    mla,
                    "get_buffer",
                    {"side_effect": lambda _k, _fn: torch.empty(1, dtype=torch.uint8)},
                ),
                (
                    trtllm_mla,
                    "get_buffer",
                    {"side_effect": lambda _k, _fn: torch.empty(1, dtype=torch.int8)},
                ),
                (
                    mla,
                    "get_disagg",
                    {"return_value": SimpleNamespace(disaggregation_mode="null")},
                ),
                (mla, "get_schedule", {"return_value": schedule}),
                (
                    mla,
                    "get_exec",
                    {
                        "return_value": SimpleNamespace(
                            kernel=SimpleNamespace(flashinfer_mla_disable_ragged=True)
                        )
                    },
                ),
                (
                    mla,
                    "get_platform",
                    {"return_value": SimpleNamespace(is_sm100=False)},
                ),
                (mla, "get_cuda_graph_max_batch_size", {"side_effect": lambda n: n}),
                (trtllm_mla, "get_parallel", {"return_value": parallel}),
                (trtllm_mla, "get_schedule", {"return_value": schedule}),
                (trtllm_mla, "get_spec", {"return_value": spec}),
                (trtllm_mla, "_jit_fixup_module", {}),
                (
                    trtllm_mla,
                    "make_persistent_multi_ctas_kv_counter_buffer",
                    {"return_value": torch.empty(1, dtype=torch.int8)},
                ),
                (trtllm_mla, "megakernel_enabled", {"return_value": False}),
                (trtllm_mla, "can_use_set_mla_kv_concat_q", {"return_value": False}),
                (
                    trtllm_mla,
                    "can_use_set_mla_kv_concat_q_fp8",
                    {"return_value": False},
                ),
                (mla.torch, "zeros", {"side_effect": _no_pin_zeros}),
            )
            with ExitStack() as stack:
                for target, attr, kwargs in patches:
                    stack.enter_context(patch.object(target, attr, **kwargs))
                yield model_runner

        return _ctx()

    def test_init_cuda_graph_state_gating_and_no_parent_buffers(self):
        for skip_prefill, num_draft_tokens, expect_pad in (
            (False, 4, True),
            (True, 4, False),
            (False, 0, False),
        ):
            with (
                self.subTest(
                    skip_prefill=skip_prefill, num_draft_tokens=num_draft_tokens
                ),
                self._trtllm_mla_cpu_env(num_draft_tokens=num_draft_tokens) as runner,
            ):
                backend = trtllm_mla.TRTLLMMLABackend(runner, skip_prefill=skip_prefill)
                backend.decode_cuda_graph_metadata = {"stale": object()}

                backend.init_cuda_graph_state(max_bs=4, max_num_tokens=16)
                self.assertEqual(backend.decode_cuda_graph_metadata, {})
                self.assertFalse(hasattr(backend, "cuda_graph_kv_indices"))
                self.assertEqual(backend.padded_q_buffer is not None, expect_pad)
                self.assertEqual(backend.unpad_output_buffer is not None, expect_pad)

    def test_multistep_draft_capture_and_replay_page_boundary_without_cpu_lens(self):
        page_size = 64

        class _CpuFlashMLAKvIndices:
            def __getitem__(self, grid):
                def _run(
                    req_to_token,
                    req_pool_indices,
                    page_kernel_lens,
                    kv_start_idx,
                    kv_indices,
                    _req_stride,
                    _kv_stride,
                    PAGED_SIZE=64,
                ):
                    for pid in range(grid[0]):
                        req_idx = int(req_pool_indices[pid])
                        start = (
                            int(kv_start_idx[pid]) if kv_start_idx is not None else 0
                        )
                        end = start + int(page_kernel_lens[pid])
                        num_paged = (end - start + PAGED_SIZE - 1) // PAGED_SIZE
                        for page in range(num_paged):
                            token = int(
                                req_to_token[req_idx, start + page * PAGED_SIZE]
                            )
                            kv_indices[pid, page] = token // PAGED_SIZE

                return _run

        def _expected_pages(req_idx: int, length: int, width: int):
            num_paged = (length + page_size - 1) // page_size
            return [
                10 * (req_idx + 1) + p if p < num_paged else -1 for p in range(width)
            ]

        with (
            self._trtllm_mla_cpu_env(
                num_draft_tokens=4, page_size=page_size, max_kv_len=256
            ) as runner,
            patch.object(
                trtllm_mla,
                "create_flashmla_kv_indices_triton",
                _CpuFlashMLAKvIndices(),
            ),
        ):
            multi = trtllm_mla.TRTLLMMLAMultiStepDraftBackend(
                runner, topk=1, speculative_num_steps=4
            )
            self.assertFalse(multi.needs_cpu_seq_lens)
            multi.init_cuda_graph_state(max_bs=4, max_num_tokens=4)
            self.assertFalse(hasattr(multi, "cuda_graph_kv_indices"))
            for i, step in enumerate(multi.attn_backends):
                self.assertEqual(step.speculative_step_id, i)
                self.assertFalse(hasattr(step, "cuda_graph_kv_indices"))
                self.assertIsNone(step.padded_q_buffer)
                self.assertIsNone(step.unpad_output_buffer)

            seq_lens = torch.tensor([1, 1], dtype=torch.int64)
            fb = SimpleNamespace(
                forward_mode=ForwardMode.DECODE,
                batch_size=2,
                req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
                seq_lens=seq_lens,
                seq_lens_cpu=None,
                seq_lens_sum=None,
                iteration_ids=None,
                spec_info=None,
                ragged_verify_layout=None,
            )

            # Capture once with seq_lens_cpu=None.
            multi.init_forward_metadata_out_graph(fb, in_capture=True)
            multi.init_forward_metadata_in_graph(fb)
            captured = [
                (
                    step.forward_decode_metadata.seq_lens_k,
                    step.forward_decode_metadata.block_kv_indices,
                )
                for step in multi.attn_backends
            ]
            for i, (lens_k, block_table) in enumerate(captured):
                torch.testing.assert_close(lens_k, (seq_lens + i + 1).to(torch.int32))
                for row in range(2):
                    self.assertEqual(
                        block_table[row, :4].tolist(),
                        _expected_pages(row, int(seq_lens[row]) + i + 1, 4),
                    )

            # Run replay metadata prep twice with different page-boundary lengths
            # and seq_lens_cpu=None: step 0 at prefix_len=64 must get 65 and include
            # page 1; row 1 crosses from 1 page to 2 pages across steps/replays.
            for replay_lens in ([64, 62], [128, 63]):
                expected_committed = torch.tensor(replay_lens, dtype=torch.int64)
                seq_lens.copy_(expected_committed)
                multi.init_forward_metadata_out_graph(fb)
                multi.init_forward_metadata_in_graph(fb)
                torch.testing.assert_close(seq_lens, expected_committed)
                for i, step in enumerate(multi.attn_backends):
                    cap_lens, cap_table = captured[i]
                    self.assertEqual(
                        step.forward_decode_metadata.seq_lens_k.data_ptr(),
                        cap_lens.data_ptr(),
                    )
                    self.assertEqual(
                        step.forward_decode_metadata.block_kv_indices.data_ptr(),
                        cap_table.data_ptr(),
                    )
                    torch.testing.assert_close(
                        cap_lens, (seq_lens + i + 1).to(torch.int32)
                    )
                    for row, prefix_len in enumerate(replay_lens):
                        self.assertEqual(
                            cap_table[row, :4].tolist(),
                            _expected_pages(row, prefix_len + i + 1, 4),
                        )


if __name__ == "__main__":
    unittest.main()
