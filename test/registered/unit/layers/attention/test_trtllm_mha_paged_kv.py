"""trtllm_mha's paged K/V views keep the pool's slot stride.

``_reshape_paged_kv_cache`` turns a per-layer ``[slots, ...]`` buffer into the
``[pages, heads, page_size, head_dim]`` layout the trtllm kernels take. Its
nvfp4 callers also hand it block-scale rows that arrive FLAT
(``[slots, heads * head_dim // 16]``), so the row has to be shaped before the
pages are split: shaping it afterwards, or splitting with ``.view()``,
re-derives the size-1 page dimension's stride from the row at
``page_size == 1``. On a strided buffer (the unified pool's slots are a whole
entry apart, wider than one row) that stride is then wrong.

An HND pool hands over page-major ``[pages, heads, page_size, head_dim]``
buffers instead, which are already the kernel layout: they must reach the
kernel as themselves, head for head and token for token.

CPU-only.

    python -m pytest test/registered/unit/layers/attention/test_trtllm_mha_paged_kv.py -v
"""

import contextlib
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention import trtllm_mha_backend
from sglang.srt.layers.attention.trtllm_mha_backend import (
    TRTLLMHAAttnBackend,
    TRTLLMMHAMetadata,
)
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.mem_cache.kv.layout.mha import MHAView
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _strided_rows(num_slots, row_shape, slot_stride):
    # Distinct values, so equal values mean equal addresses.
    backing = torch.arange(num_slots * slot_stride, dtype=torch.float32)
    return backing.as_strided(
        (num_slots, *row_shape), (slot_stride, *torch.empty(row_shape).stride())
    )


def _fake_runner(*, req_to_token_row_width, kv_cache_dtype=torch.bfloat16, model=None):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            context_len=64,
            hidden_size=32,
            num_attention_heads=4,
            head_dim=8,
            v_head_dim=8,
        ),
        prefill_attention_backend_str="trtllm_mha",
        decode_attention_backend_str="trtllm_mha",
        kv_cache_dtype=kv_cache_dtype,
        dtype=torch.bfloat16,
        page_size=16,
        req_to_token_pool=SimpleNamespace(
            row_width=req_to_token_row_width,
            req_to_token=torch.zeros((2, req_to_token_row_width)),
        ),
        device="cpu",
        is_draft_worker=False,
        runner_ids=SimpleNamespace(is_translating=False, is_fused_draft=False),
        max_running_requests=4,
        model=torch.nn.Identity() if model is None else model,
    )


def _draft_pool(*, hnd=False):
    # 256-token pages, which a draft runner's backend reads as 64-token pages.
    return MHATokenToKVPool(
        size=512,
        page_size=256,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=8,
        layer_num=1,
        device="cpu",
        enable_memory_saver=False,
        enable_alt_stream=False,
        kv_cache_layout="hnd" if hnd else None,
    )


def _construct_backend(
    runner, *, configured=0, xqa=False, native_fp4=False, max_draft_tokens=1
):
    """Build a TRTLLMHAAttnBackend on CPU; returns it and the mocked
    ``_init_full_attn_kv_splits``."""
    access = (
        SimpleNamespace(
            kind=trtllm_mha_backend.KVCacheAttentionAccessKind.NATIVE_FP4,
            scale_recipe="nvfp4",
        )
        if native_fp4
        else SimpleNamespace(kind=trtllm_mha_backend.KVCacheAttentionAccessKind.PLAIN)
    )

    def parent_init(backend, model_runner, *args, **kwargs):
        backend.req_to_token_pool = model_runner.req_to_token_pool
        backend.max_kv_len = model_runner.req_to_token_pool.row_width
        backend.kv_cache_quant_method = SimpleNamespace(
            resolve_attention_access=lambda *args: access
        )
        backend.runner_ids = model_runner.runner_ids

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            trtllm_mha_backend.envs.SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS.override(
                configured
            )
        )
        stack.enter_context(
            patch.object(
                trtllm_mha_backend.FlashInferAttnBackend, "__init__", parent_init
            )
        )
        stack.enter_context(
            patch.object(
                trtllm_mha_backend,
                "get_platform",
                return_value=SimpleNamespace(is_sm90=xqa, is_sm120=False),
            )
        )
        stack.enter_context(
            patch.object(
                trtllm_mha_backend,
                "get_spec",
                return_value=SimpleNamespace(
                    speculative_eagle_topk=1, speculative_num_draft_tokens=None
                ),
            )
        )
        stack.enter_context(
            patch.object(
                trtllm_mha_backend,
                "get_buffer",
                side_effect=lambda *args: torch.ones(1),
            )
        )
        stack.enter_context(
            patch.object(
                trtllm_mha_backend, "resolve_window_kv_pool", return_value=None
            )
        )
        stack.enter_context(
            patch.object(
                trtllm_mha_backend,
                "make_persistent_multi_ctas_kv_counter_buffer",
                return_value=None,
            )
        )
        stack.enter_context(
            patch.object(
                trtllm_mha_backend,
                "get_parallel",
                return_value=SimpleNamespace(
                    attn_tp_size=1, attn_dcp_size=1, attn_dcp_rank=0
                ),
            )
        )
        stack.enter_context(
            patch.object(
                trtllm_mha_backend,
                "max_speculative_num_draft_tokens",
                return_value=max_draft_tokens,
            )
        )
        if native_fp4:
            stack.enter_context(
                patch.object(
                    trtllm_mha_backend,
                    "get_schedule",
                    return_value=SimpleNamespace(max_prefill_tokens=64),
                )
            )
            stack.enter_context(
                patch.object(
                    trtllm_mha_backend,
                    "max_prefill_buffer_tokens",
                    return_value=64,
                )
            )
            stack.enter_context(
                patch.object(
                    trtllm_mha_backend,
                    "get_exec",
                    return_value=SimpleNamespace(
                        graph=SimpleNamespace(
                            cuda_graph_config=SimpleNamespace(
                                decode=SimpleNamespace(max_bs=4)
                            )
                        )
                    ),
                )
            )
        initialize = stack.enter_context(
            patch.object(TRTLLMHAAttnBackend, "_init_full_attn_kv_splits")
        )
        return TRTLLMHAAttnBackend(runner), initialize


class TestTRTLLMHAPagedKV(CustomTestCase):
    def test_draft_splits_logical_pages_without_moving_slots(self):
        runner = _fake_runner(req_to_token_row_width=512)
        runner.page_size = 256
        runner.is_draft_worker = True
        runner.token_to_kv_pool = _draft_pool()
        backend, _ = _construct_backend(runner, xqa=True)
        layer = SimpleNamespace(tp_k_head_num=2, tp_v_head_num=2)
        keys = _strided_rows(512, (2, 8), 32)
        key_pages, _ = backend._reshape_paged_kv_cache(keys, keys, layer, head_dim=8)
        self.assertEqual(runner.page_size, 256)
        self.assertEqual(backend.max_num_pages, 8)
        self.assertEqual(key_pages.shape, (8, 2, 64, 8))
        torch.testing.assert_close(key_pages.permute(0, 2, 1, 3).flatten(0, 1), keys)
        # A ring indexes the original 256-token pages, so it cannot use the
        # 64-token kernel view without translating its page IDs.
        ring = SimpleNamespace(paged=True, sink_rows=256, pages_per_req=2)
        with self.assertRaisesRegex(ValueError, "same page size"):
            backend.set_draft_kv_ring(ring)

    def test_draft_rejects_splitting_unsupported_pools(self):
        runner = _fake_runner(req_to_token_row_width=512)
        runner.page_size = 256
        runner.is_draft_worker = True
        for unsupported_pool in (
            Mock(spec=SWAKVPool),
            Mock(spec=MHAView),
            SimpleNamespace(),
        ):
            with self.subTest(pool_type=unsupported_pool.__class__.__name__):
                runner.token_to_kv_pool = unsupported_pool
                with self.assertRaisesRegex(
                    ValueError, "plain, non-NVFP4 MHA KV cache"
                ):
                    _construct_backend(runner, xqa=True)

    def test_draft_rejects_splitting_hnd_pages(self):
        runner = _fake_runner(req_to_token_row_width=512)
        runner.page_size = 256
        runner.is_draft_worker = True
        runner.token_to_kv_pool = _draft_pool(hnd=True)
        with self.assertRaisesRegex(ValueError, "needs the NHD KV layout"):
            _construct_backend(runner, xqa=True)

    def test_draft_rejects_splitting_translated_pages(self):
        runner = _fake_runner(req_to_token_row_width=512)
        runner.page_size = 256
        runner.is_draft_worker = True
        runner.runner_ids.is_translating = True
        runner.token_to_kv_pool = _draft_pool()
        with self.assertRaisesRegex(ValueError, "Drop --enable-unified-memory"):
            _construct_backend(runner, xqa=True)

    def test_graph_variants_keep_decode_prefix_sums_and_verify_row_map_alive(self):
        backend = TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
        backend.dcp_size = 1
        backend.dcp_rank = 0
        backend.device = "cpu"
        backend.max_num_pages = 4
        backend.speculative_num_draft_tokens = 3
        backend.use_sliding_window_kv_pool = False
        backend._swa_kv_pool = None
        backend.expand_encoder_only_verify = True
        backend.page_size = 1
        backend.req_to_token = torch.zeros((4, 4), dtype=torch.int32)
        backend._swa_full_to_swa_mapping = None
        backend.runner_ids = SimpleNamespace(is_translating=False)
        backend.init_cuda_graph_state(4, 12)

        def build(num_tokens, forward_mode):
            backend._build_cuda_graph_metadata(
                2, num_tokens, forward_mode, None, "cpu", ragged_verify_layout=None
            )

        build(2, ForwardMode.DECODE)
        captured = backend.decode_cuda_graph_metadata[2]
        build(2, ForwardMode.DECODE)

        def update(**kwargs):
            lengths = kwargs["seq_lens"].to(torch.int32)
            kwargs["cache_seqlens"].copy_(lengths)
            kwargs["cu_seqlens_k"][1:].copy_(lengths.cumsum(0))

        with patch(
            "sglang.srt.layers.attention.trtllm_mha_backend.update_trtllm_mha_graph_metadata",
            side_effect=update,
        ):
            backend._apply_cuda_graph_metadata(
                2, torch.tensor([0, 1]), torch.tensor([7, 11]), ForwardMode.DECODE, None
            )
        self.assertEqual(
            captured.cu_seqlens_q.data_ptr(),
            backend.decode_cuda_graph_metadata[2].cu_seqlens_q.data_ptr(),
        )
        torch.testing.assert_close(
            captured.cu_seqlens_k, torch.tensor([0, 7, 18], dtype=torch.int32)
        )

        build(6, ForwardMode.TARGET_VERIFY)
        captured_map = backend.target_verify_metadata[2].encoder_row_map
        build(6, ForwardMode.TARGET_VERIFY)
        self.assertEqual(
            captured_map.data_ptr(),
            backend.target_verify_metadata[2].encoder_row_map.data_ptr(),
        )
        torch.testing.assert_close(captured_map, torch.tensor([0, 0, 0, 1, 1, 1]))

    def test_reshape_keeps_slot_stride_for_packed_and_flat_rows(self):
        H, D, pages = 4, 32, 3
        slot_stride = 3 * H * D
        layer = SimpleNamespace(tp_k_head_num=H, tp_v_head_num=H)
        # 16 is the smallest page size trtllm_mha runs at; at 1, `.view()`
        # would give the size-1 page dim the row stride.
        for page_size in (1, 16):
            backend = TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
            backend.page_size = page_size
            # (row shape handed in, head_dim argument): nvfp4 packed K/V rows,
            # then the flat block-scale rows.
            for row_shape, head_dim in (
                ((H, D // 2), D // 2),
                ((H * D // 16,), D // 16),
            ):
                with self.subTest(page_size=page_size, row_shape=row_shape):
                    k = _strided_rows(pages * page_size, row_shape, slot_stride)
                    v = _strided_rows(pages * page_size, row_shape, slot_stride)
                    outs = backend._reshape_paged_kv_cache(k, v, layer, head_dim)
                    for flat, out in zip((k, v), outs):
                        self.assertEqual(
                            tuple(out.shape), (pages, H, page_size, head_dim)
                        )
                        self.assertEqual(out.stride(0), page_size * slot_stride)
                        self.assertEqual(out.stride(2), slot_stride)
                        for token in range(pages * page_size):
                            page, slot = divmod(token, page_size)
                            self.assertTrue(
                                torch.equal(
                                    out[page, :, slot],
                                    flat[token].reshape(H, head_dim),
                                )
                            )


class TestTRTLLMHAFullAttnKVSplit(CustomTestCase):
    """SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS scopes the SM count trtllm-gen
    decode reads, which sets its KV splits per (request, KV head) to
    sm_count // (batch * kv_heads) and its grid to that many CTAs."""

    SMS, KV_HEADS, SPLITS = 148, 4, 8

    def _backend(self, *, min_bs=12, max_split_ctas=1 << 20):
        backend = TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
        backend.dcp_size = 1
        backend._full_attn_kv_splits = self.SPLITS
        backend._full_attn_kv_split_min_bs = min_bs
        backend._device_sm_count = self.SMS
        backend._full_attn_kv_split_max_ctas = max_split_ctas
        return backend

    def _flashinfer(self, decode):
        return patch.object(
            trtllm_mha_backend,
            "flashinfer",
            SimpleNamespace(decode=decode),
            create=True,
        )

    def _kv_cache(self):
        k_cache = torch.empty(2, self.KV_HEADS, 16, 8)  # HND pages
        return (k_cache, k_cache)

    def _scope_sm_count(self, *, window_left, batch_size, **backend_kwargs):
        backend = self._backend(**backend_kwargs)
        decode = SimpleNamespace(get_device_sm_count=lambda device: self.SMS)
        with self._flashinfer(decode):
            with backend._full_attn_kv_split_scope(
                window_left=window_left,
                batch_size=batch_size,
                kv_cache=self._kv_cache(),
            ):
                seen = decode.get_device_sm_count(None)
            self.assertEqual(decode.get_device_sm_count(None), self.SMS)
        return seen

    def test_verify_launches_inside_the_scope_sized_by_requests(self):
        """A fixed-q-len verify launches q_len_per_req query rows per request and
        FlashInfer counts requests, so the launch must run inside the scope and
        size it by query rows // q_len_per_req."""
        backend = self._backend()
        backend.decode_seq_len_splits = 1
        backend.q_data_type = torch.bfloat16
        backend.max_kv_len = 1024
        backend.workspace_buffer = backend._multi_ctas_kv_counter_buffer = None
        seen = []
        decode = SimpleNamespace(get_device_sm_count=lambda device: self.SMS)

        def launch(**kwargs):
            seen.append(decode.get_device_sm_count(None))
            return kwargs["query"]

        decode.trtllm_batch_decode_with_kv_cache = launch
        bs, q_len_per_req = 32, 8
        with self._flashinfer(decode):
            backend._run_fixed_q_len_decode(
                torch.empty(bs * q_len_per_req, 16, 8),
                self._kv_cache(),
                torch.zeros(bs, 2, dtype=torch.int32),
                torch.ones(bs, dtype=torch.int32),
                bmm1_scale=1.0,
                bmm2_scale=1.0,
                window_left=-1,
                sinks=None,
                q_len_per_req=q_len_per_req,
            )
        self.assertEqual(seen, [self.SPLITS * self.KV_HEADS * bs])

    def test_splits_only_full_attention_batches_flashinfer_runs_unsplit(self):
        # Full attention at bs 32: 4 * 32 request-heads exceed the SMs, so
        # FlashInfer would run one CTA each; the scope makes it 8.
        self.assertEqual(
            self._scope_sm_count(window_left=-1, batch_size=32),
            self.SPLITS * self.KV_HEADS * 32,
        )
        # Sliding-window layers, batches under MIN_BS, and batches FlashInfer
        # already splits as finely keep the device SM count.
        self.assertEqual(self._scope_sm_count(window_left=127, batch_size=32), self.SMS)
        self.assertEqual(self._scope_sm_count(window_left=-1, batch_size=8), self.SMS)
        # At bs 4 FlashInfer already gives 148 // 16 = 9 splits.
        self.assertEqual(
            self._scope_sm_count(window_left=-1, batch_size=4, min_bs=1), self.SMS
        )

    def test_split_ctas_stay_within_the_workspace_and_counters(self):
        # 4 * 32 base CTAs and room for 640 split CTAs: 5 splits, not 8.
        self.assertEqual(
            self._scope_sm_count(window_left=-1, batch_size=32, max_split_ctas=640),
            5 * self.KV_HEADS * 32,
        )
        # Room for under 2 splits: no override.
        self.assertEqual(
            self._scope_sm_count(window_left=-1, batch_size=32, max_split_ctas=255),
            self.SMS,
        )

    def test_scope_restores_the_sm_count_after_an_error(self):
        decode = SimpleNamespace(get_device_sm_count=lambda device: self.SMS)
        with self._flashinfer(decode):
            with self.assertRaises(RuntimeError):
                with trtllm_mha_backend._trtllm_decode_sm_count(1024):
                    raise RuntimeError("kernel launch failed")
            self.assertEqual(decode.get_device_sm_count(None), self.SMS)


class _AttnTypeModule(torch.nn.Module):
    def __init__(self, attn_type: AttentionType):
        super().__init__()
        self.attn_type = attn_type


def _paged_gqa_single_token_decode(
    *,
    query: torch.Tensor,
    kv_cache: tuple[torch.Tensor, torch.Tensor],
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    bmm1_scale: float,
    bmm2_scale: float,
    sinks: torch.Tensor | None = None,
    q_len_per_req: int = 1,
    **kwargs,
) -> torch.Tensor:
    """Pure-PyTorch reference for ``trtllm_batch_decode_with_kv_cache`` at
    ``q_len_per_req == 1`` with optional per-query-head attention sinks."""
    assert q_len_per_req == 1
    k_cache, v_cache = kv_cache
    bs, num_q_heads, head_dim = query.shape
    num_kv_heads = k_cache.shape[1]
    assert num_q_heads % num_kv_heads == 0
    gqa_group = num_q_heads // num_kv_heads

    outputs = []
    for row in range(bs):
        seq_len = int(seq_lens[row].item())
        pages = block_tables[row].long()
        # [pages, kv_heads, page_size, head_dim] -> [kv_heads, tokens, head_dim]
        k = (
            k_cache[pages]
            .permute(1, 0, 2, 3)
            .reshape(num_kv_heads, -1, head_dim)[:, :seq_len]
            .repeat_interleave(gqa_group, dim=0)
            .float()
        )
        v = (
            v_cache[pages]
            .permute(1, 0, 2, 3)
            .reshape(num_kv_heads, -1, head_dim)[:, :seq_len]
            .repeat_interleave(gqa_group, dim=0)
            .float()
        )
        q_row = query[row].float()
        scores = torch.einsum("hd,htd->ht", q_row, k) * float(bmm1_scale)
        if sinks is not None:
            logits = torch.cat([scores, sinks.float().unsqueeze(-1)], dim=-1)
            probs = torch.softmax(logits, dim=-1)[..., :-1]
        else:
            probs = torch.softmax(scores, dim=-1)
        out_row = torch.einsum("ht,htd->hd", probs, v) * float(bmm2_scale)
        outputs.append(out_row.to(query.dtype))
    return torch.stack(outputs, dim=0)


class TestTRTLLMHAEncoderOnlyVerifyFold(CustomTestCase):
    def test_expand_encoder_only_verify_selection(self):
        encoder_model = torch.nn.Sequential(
            _AttnTypeModule(AttentionType.DECODER),
            _AttnTypeModule(AttentionType.ENCODER_ONLY),
        )
        decoder_model = torch.nn.Sequential(_AttnTypeModule(AttentionType.DECODER))

        cases = [
            # GenMHA with BF16 or FP8 KV cache folds ENCODER_ONLY verify.
            (encoder_model, torch.bfloat16, False, False, False),
            (encoder_model, torch.float8_e4m3fn, False, False, False),
            # XQA and SM100 native NVFP4 keep the expanded single-token path.
            (encoder_model, torch.bfloat16, True, False, True),
            (encoder_model, torch.float8_e4m3fn, True, False, True),
            (encoder_model, torch.bfloat16, False, True, True),
            # Models without ENCODER_ONLY layers never expand.
            (decoder_model, torch.bfloat16, False, False, False),
            (decoder_model, torch.float8_e4m3fn, False, False, False),
            (decoder_model, torch.bfloat16, True, False, False),
            (decoder_model, torch.bfloat16, False, True, False),
        ]
        for model, kv_dtype, xqa, native_fp4, expected in cases:
            with self.subTest(
                has_encoder=model is encoder_model,
                kv_dtype=kv_dtype,
                xqa=xqa,
                native_fp4=native_fp4,
            ):
                runner = _fake_runner(
                    req_to_token_row_width=64,
                    kv_cache_dtype=kv_dtype,
                    model=model,
                )
                backend, _ = _construct_backend(runner, xqa=xqa, native_fp4=native_fp4)
                self.assertEqual(backend.expand_encoder_only_verify, expected)

    def test_folded_gqa_limit(self):
        def layer(layer_id, attn_type, kv_heads):
            return RadixAttention(
                num_heads=32,
                num_kv_heads=kv_heads,
                head_dim=8,
                scaling=8**-0.5,
                layer_id=layer_id,
                attn_type=attn_type,
            )

        # Only the encoder layer folds. Its local ratio is 16, so 8 tokens fit exactly.
        model = torch.nn.Sequential(
            layer(0, AttentionType.DECODER, 1),
            layer(1, AttentionType.ENCODER_ONLY, 2),
        )
        runner = _fake_runner(req_to_token_row_width=64, model=model)
        for window, expected in ((8, False), (9, True)):
            with self.subTest(window=window):
                backend, _ = _construct_backend(runner, max_draft_tokens=window)
                self.assertEqual(backend.expand_encoder_only_verify, expected)

    def test_folded_path_skips_expanded_metadata_buffers(self):
        backend = TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
        backend.dcp_size = 1
        backend.device = "cpu"
        backend.max_num_pages = 4
        backend.speculative_num_draft_tokens = 7
        backend.use_sliding_window_kv_pool = False
        backend._swa_kv_pool = None
        backend.expand_encoder_only_verify = False
        backend.page_size = 16
        backend.req_to_token = torch.zeros((4, 64), dtype=torch.int32)
        backend._swa_full_to_swa_mapping = None
        backend.runner_ids = SimpleNamespace(is_translating=False)
        backend.init_cuda_graph_state(4, 28)

        self.assertNotIn("encoder_cache_seqlens", backend.target_verify_metadata)
        self.assertNotIn("encoder_page_table", backend.target_verify_metadata)
        metadata = backend._build_cuda_graph_metadata(
            2, 14, ForwardMode.TARGET_VERIFY, None, "cpu", ragged_verify_layout=None
        )
        self.assertIsNone(metadata.encoder_cache_seqlens)
        self.assertIsNone(metadata.encoder_page_table)
        self.assertIsNone(metadata.encoder_row_map)
        self.assertFalse(
            backend._needs_encoder_only_expand(ForwardMode.TARGET_VERIFY, metadata)
        )

    def _run_encoder_verify(
        self,
        *,
        expand: bool,
        q: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor],
        page_table: torch.Tensor,
        seq_lens: torch.Tensor,
        window: int,
        kv_heads: int,
        group: int,
        head_dim: int,
        page_size: int,
        sinks: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict]:
        bs = int(seq_lens.shape[0])
        num_q_heads = kv_heads * group
        backend = TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
        backend.dcp_size = 1
        backend.uses_trtllm_gen_native_fp4 = False
        backend.prefill_uses_native_fp4 = False
        backend.decode_uses_native_fp4 = False
        backend.is_xqa_impl = False
        backend.use_fmha_v2 = False
        backend.data_type = torch.float32
        backend.q_data_type = torch.float32
        backend.page_size = page_size
        backend.max_kv_len = page_table.shape[1] * page_size
        backend.workspace_buffer = None
        backend._multi_ctas_kv_counter_buffer = None
        backend.expand_encoder_only_verify = expand
        backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                read=lambda layer_id: SimpleNamespace(kv=lambda: kv_cache)
            )
        )

        row_map = torch.arange(bs * window) // window
        backend.forward_metadata = TRTLLMMHAMetadata(
            cache_seqlens_int32=seq_lens,
            max_seq_len_q=window,
            page_table=page_table,
            is_ragged_verify=False,
            encoder_cache_seqlens=seq_lens[row_map] if expand else None,
            encoder_page_table=page_table[row_map] if expand else None,
        )
        layer = SimpleNamespace(
            layer_id=0,
            attn_type=AttentionType.ENCODER_ONLY,
            tp_q_head_num=num_q_heads,
            tp_k_head_num=kv_heads,
            tp_v_head_num=kv_heads,
            head_dim=head_dim,
            scaling=1.0 / math.sqrt(head_dim),
            sliding_window_size=-1,
        )
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=bs,
        )

        captured = {}

        def fake_decode(**kwargs):
            captured.update(kwargs)
            return _paged_gqa_single_token_decode(**kwargs)

        decode_ns = SimpleNamespace(trtllm_batch_decode_with_kv_cache=fake_decode)
        with patch.object(
            trtllm_mha_backend,
            "flashinfer",
            SimpleNamespace(decode=decode_ns),
            create=True,
        ):
            out = backend.forward_extend(
                q,
                None,
                None,
                layer,
                forward_batch,
                save_kv_cache=False,
                sinks=sinks,
            )
        return out, captured

    def test_gqa_fold_matches_expanded_reference(self):
        page_size = 8
        head_dim = 16
        cases = [
            # (bs, window, kv_heads, group, use_sink, non_contiguous)
            (1, 7, 1, 2, False, False),
            (1, 7, 2, 4, True, False),
            (1, 7, 4, 8, True, True),
            (1, 8, 2, 1, True, False),
            (4, 7, 1, 2, False, False),
            (4, 7, 2, 4, False, True),
            (4, 7, 2, 4, True, False),
            (4, 7, 4, 8, True, True),
            (4, 1, 2, 4, True, False),
        ]
        for seed, (bs, window, kv_heads, group, use_sink, non_contiguous) in enumerate(
            cases, start=1
        ):
            with self.subTest(
                bs=bs,
                window=window,
                kv_heads=kv_heads,
                group=group,
                use_sink=use_sink,
                non_contiguous=non_contiguous,
            ):
                gen = torch.Generator().manual_seed(seed)
                num_q_heads = kv_heads * group
                q_dim = num_q_heads * head_dim
                seq_lens_list = [10, 23, 7, 19][:bs]
                seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32)
                pages_per_req = math.ceil(max(seq_lens_list) / page_size)
                num_pages = bs * pages_per_req + 1

                k_cache = torch.randn(
                    (num_pages, kv_heads, page_size, head_dim),
                    generator=gen,
                    dtype=torch.float32,
                )
                v_cache = torch.randn(
                    (num_pages, kv_heads, page_size, head_dim),
                    generator=gen,
                    dtype=torch.float32,
                )
                page_table = torch.arange(
                    1, 1 + bs * pages_per_req, dtype=torch.int32
                ).view(bs, pages_per_req)

                if non_contiguous:
                    q_backing = torch.randn(
                        (q_dim, bs * window), generator=gen, dtype=torch.float32
                    )
                    q = q_backing.transpose(0, 1)
                    self.assertFalse(q.is_contiguous())
                else:
                    q = torch.randn(
                        (bs * window, q_dim), generator=gen, dtype=torch.float32
                    )

                if use_sink:
                    if non_contiguous:
                        sink_backing = torch.randn(
                            (num_q_heads * 2,), generator=gen, dtype=torch.float32
                        )
                        sinks = sink_backing[::2]
                        self.assertFalse(sinks.is_contiguous())
                    else:
                        sinks = torch.randn(
                            (num_q_heads,), generator=gen, dtype=torch.float32
                        )
                else:
                    sinks = None

                folded_out, folded_call = self._run_encoder_verify(
                    expand=False,
                    q=q,
                    kv_cache=(k_cache, v_cache),
                    page_table=page_table,
                    seq_lens=seq_lens,
                    window=window,
                    kv_heads=kv_heads,
                    group=group,
                    head_dim=head_dim,
                    page_size=page_size,
                    sinks=sinks,
                )
                expanded_out, expanded_call = self._run_encoder_verify(
                    expand=True,
                    q=q,
                    kv_cache=(k_cache, v_cache),
                    page_table=page_table,
                    seq_lens=seq_lens,
                    window=window,
                    kv_heads=kv_heads,
                    group=group,
                    head_dim=head_dim,
                    page_size=page_size,
                    sinks=sinks,
                )

                self.assertEqual(
                    tuple(folded_call["query"].shape),
                    (bs, window * num_q_heads, head_dim),
                )
                self.assertEqual(
                    tuple(folded_call["block_tables"].shape), (bs, pages_per_req)
                )
                self.assertEqual(tuple(folded_call["seq_lens"].shape), (bs,))
                self.assertEqual(folded_call["q_len_per_req"], 1)
                self.assertEqual(
                    tuple(expanded_call["query"].shape),
                    (bs * window, num_q_heads, head_dim),
                )
                if use_sink:
                    self.assertEqual(
                        tuple(folded_call["sinks"].shape), (window * num_q_heads,)
                    )
                else:
                    self.assertIsNone(folded_call["sinks"])

                self.assertEqual(tuple(folded_out.shape), (bs * window, q_dim))
                torch.testing.assert_close(
                    folded_out, expanded_out, atol=1e-6, rtol=1e-6
                )


class TestPrefillSwaCacheLocBuffer(CustomTestCase):
    """Breakable prefill CUDA graphs read the static SWA cache-loc buffer up to
    the captured bucket width; replay must zero the tail after live tokens."""

    def _make_backend(self, capacity: int = 16) -> TRTLLMHAAttnBackend:
        runner = _fake_runner(req_to_token_row_width=64)
        runner.runner_ids = SimpleNamespace(
            is_translating=False,
            is_fused_draft=False,
            read_table=lambda iteration_ids, rows, kind=None: SimpleNamespace(
                is_translated=True, ids=torch.zeros((rows, 1), dtype=torch.int32)
            ),
            space=lambda kind: None,
            write_ids=lambda fb, kind: fb._swa_ids,
        )
        backend, _ = _construct_backend(runner)
        backend.use_sliding_window_kv_pool = True
        backend.prefill_cuda_graph_swa_out_cache_loc = torch.zeros(
            capacity, dtype=torch.int64
        )
        return backend

    @staticmethod
    def _make_batch(mode: ForwardMode, swa_ids: torch.Tensor) -> SimpleNamespace:
        n = swa_ids.shape[0]
        return SimpleNamespace(
            forward_mode=mode,
            batch_size=1,
            seq_lens=torch.tensor([n], dtype=torch.int32),
            req_pool_indices=torch.tensor([0], dtype=torch.int32),
            extend_seq_lens=torch.tensor([n], dtype=torch.int32),
            extend_seq_lens_cpu=[n],
            extend_prefix_lens_cpu=None,
            spec_info=None,
            iteration_ids=None,
            out_cache_loc=torch.arange(1, n + 1, dtype=torch.int64),
            _swa_ids=swa_ids,
        )

    def test_smaller_extend_zeroes_padding_tail(self):
        backend = self._make_backend(capacity=16)
        buf = backend.prefill_cuda_graph_swa_out_cache_loc

        large_ids = torch.arange(101, 111, dtype=torch.int64)
        backend.init_forward_metadata(self._make_batch(ForwardMode.EXTEND, large_ids))
        self.assertEqual(
            backend.forward_metadata.swa_out_cache_loc.data_ptr(), buf.data_ptr()
        )
        torch.testing.assert_close(buf[:10], large_ids)
        torch.testing.assert_close(buf[10:], torch.zeros(6, dtype=torch.int64))

        # A smaller extend replay must zero buf[4:] so captured padded rows hit
        # slot 0 instead of stale SWA slots from the previous batch.
        small_ids = torch.arange(201, 205, dtype=torch.int64)
        backend.init_forward_metadata(self._make_batch(ForwardMode.EXTEND, small_ids))
        self.assertEqual(
            backend.forward_metadata.swa_out_cache_loc.data_ptr(), buf.data_ptr()
        )
        torch.testing.assert_close(buf[:4], small_ids)
        torch.testing.assert_close(buf[4:], torch.zeros(12, dtype=torch.int64))

        # Eager decode leaves the prefill SWA buffer untouched.
        decode_ids = torch.tensor([301, 302], dtype=torch.int64)
        backend.init_forward_metadata(self._make_batch(ForwardMode.DECODE, decode_ids))
        self.assertEqual(
            backend.forward_metadata.swa_out_cache_loc.data_ptr(),
            decode_ids.data_ptr(),
        )
        torch.testing.assert_close(buf[:4], small_ids)
        torch.testing.assert_close(buf[4:], torch.zeros(12, dtype=torch.int64))

        # Eager extend larger than the prefill graph ceiling skips the buffer.
        oversize_ids = torch.arange(401, 421, dtype=torch.int64)
        backend.init_forward_metadata(
            self._make_batch(ForwardMode.EXTEND, oversize_ids)
        )
        self.assertEqual(
            backend.forward_metadata.swa_out_cache_loc.data_ptr(),
            oversize_ids.data_ptr(),
        )
        torch.testing.assert_close(buf[:4], small_ids)


class TestTRTLLMHAVerifyView(CustomTestCase):
    def test_view_matches_what_target_verify_decode_launches(self):
        """A kernel that replaces target_verify_decode reads verify_view instead of
        the launch arguments, so both must agree on table, lengths, and scales."""
        bs, kv_heads, head_dim, page_size, pages = 2, 2, 8, 4, 3
        for kv_dtype in (torch.float32, torch.float8_e4m3fn):
            for window in (1, 3):
                with self.subTest(kv_dtype=kv_dtype, window=window):
                    pool = torch.zeros(bs * pages * page_size, kv_heads * head_dim)
                    kv_raw = (pool.to(kv_dtype), pool.to(kv_dtype))
                    runner = _fake_runner(
                        req_to_token_row_width=pages * page_size,
                        kv_cache_dtype=kv_dtype,
                    )
                    runner.page_size = page_size
                    backend, _ = _construct_backend(runner)
                    self.assertFalse(backend.is_xqa_impl)
                    self.assertFalse(backend.uses_trtllm_gen_native_fp4)
                    self.assertEqual(backend.data_type, kv_dtype)
                    self.assertEqual(backend.q_data_type, torch.bfloat16)
                    self.assertEqual(backend.page_size, page_size)
                    # Built only on XQA; a stand-in shows which windows pass it.
                    backend._xqa_spec_dec_mask = torch.ones(1)
                    backend.token_to_kv_pool = SimpleNamespace(
                        layer_router=SimpleNamespace(
                            read=lambda layer_id: SimpleNamespace(kv=lambda: kv_raw)
                        )
                    )
                    backend.forward_metadata = TRTLLMMHAMetadata(
                        cache_seqlens_int32=torch.tensor([5, 9], dtype=torch.int32),
                        max_seq_len_q=window,
                        page_table=torch.arange(bs * pages, dtype=torch.int32).view(
                            bs, pages
                        ),
                        is_ragged_verify=False,
                    )
                    layer = SimpleNamespace(
                        layer_id=0,
                        attn_type=AttentionType.DECODER,
                        tp_q_head_num=kv_heads,
                        tp_k_head_num=kv_heads,
                        tp_v_head_num=kv_heads,
                        head_dim=head_dim,
                        scaling=0.25,
                        k_scale_float=0.5,
                        v_scale_float=2.0,
                        sliding_window_size=-1,
                    )
                    forward_batch = SimpleNamespace(
                        forward_mode=ForwardMode.TARGET_VERIFY, batch_size=bs
                    )
                    q = torch.zeros(bs * window, kv_heads * head_dim)
                    with patch.object(
                        backend,
                        "_run_fixed_q_len_decode",
                        side_effect=lambda query, *args, **kwargs: query,
                    ) as launch:
                        backend.forward_extend(
                            q, None, None, layer, forward_batch, save_kv_cache=False
                        )
                    view = backend.verify_view(layer, forward_batch)

                    _, _, page_table, seq_lens = launch.call_args.args
                    kwargs = launch.call_args.kwargs
                    self.assertIs(page_table, view.page_table)
                    self.assertIs(seq_lens, view.cache_seqlens)
                    self.assertEqual(kwargs["q_len_per_req"], view.max_seq_len_q)
                    self.assertEqual(kwargs["bmm1_scale"], view.bmm1_scale)
                    self.assertEqual(kwargs["bmm2_scale"], view.bmm2_scale)
                    self.assertEqual(kwargs["out_dtype"], view.out_dtype)
                    self.assertIs(
                        kwargs["mask"],
                        backend._xqa_spec_dec_mask if window > 1 else None,
                    )
                    self.assertIs(view.k_cache, kv_raw[0])
                    self.assertIs(view.v_cache, kv_raw[1])
                    self.assertFalse(view.uses_native_fp4)
                    self.assertEqual(view.kv_dtype, kv_dtype)

        # --kv-cache-dtype-skip-layers keeps this layer's K/V in the model dtype,
        # so the launch keeps Q unquantized and takes unit K/V scales.
        backend._model_dtype_kv_layer_ids = frozenset({layer.layer_id})
        with patch.object(
            backend,
            "_run_fixed_q_len_decode",
            side_effect=lambda query, *args, **kwargs: query,
        ) as launch:
            backend.forward_extend(
                q, None, None, layer, forward_batch, save_kv_cache=False
            )
        view = backend.verify_view(layer, forward_batch)
        kwargs = launch.call_args.kwargs
        self.assertNotEqual(launch.call_args.args[0].dtype, torch.float8_e4m3fn)
        self.assertEqual(view.kv_dtype, backend.q_data_type)
        self.assertEqual(kwargs["bmm1_scale"], view.bmm1_scale)
        self.assertEqual(kwargs["bmm2_scale"], view.bmm2_scale)

        # An ENCODER_ONLY layer's target verify runs single-token rows instead.
        encoder_layer = SimpleNamespace(
            **{**vars(layer), "attn_type": AttentionType.ENCODER_ONLY}
        )
        self.assertIsNone(backend.verify_view(encoder_layer, forward_batch))
        # Plain extend and decode do not run the fixed-length verify decode.
        for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
            self.assertIsNone(
                backend.verify_view(layer, SimpleNamespace(forward_mode=mode))
            )

        backend.forward_metadata = None
        self.assertIsNone(backend.verify_view(layer, forward_batch))


if __name__ == "__main__":
    unittest.main()
