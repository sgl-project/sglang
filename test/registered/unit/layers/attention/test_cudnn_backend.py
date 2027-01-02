"""CPU unit tests for CudnnAttnBackend invariants and server-arg overrides."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import torch

from sglang.srt.arg_groups.attention_hook import _validate_cudnn_attention_args
from sglang.srt.arg_groups.choices import ATTENTION_BACKEND_CHOICES
from sglang.srt.arg_groups.overrides import (
    _hybrid_swa_memory_backend_disable,
    _mla_backend_page_constraints,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention import cudnn_backend
from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
from sglang.srt.layers.attention.cudnn_backend import CudnnAttnBackend
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    default_cuda_graph_config,
    with_phase,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_runner(
    *,
    page_size: int = 16,
    dtype: torch.dtype = torch.bfloat16,
    kv_cache_dtype: torch.dtype | None = None,
    max_context_len: int = 128,
    hands_out_virtual_ids: bool = False,
    has_swa_sub_pool: bool = False,
):
    kv_dtype = dtype if kv_cache_dtype is None else kv_cache_dtype
    router = SimpleNamespace(
        sub_pool=lambda kind: object() if has_swa_sub_pool else None,
    )
    pool = SimpleNamespace(layer_router=router)
    return SimpleNamespace(
        device="cpu",
        gpu_id=0,
        dtype=dtype,
        kv_cache_dtype=kv_dtype,
        page_size=page_size,
        is_draft_worker=False,
        req_to_token_pool=SimpleNamespace(
            req_to_token=torch.zeros((4, max_context_len), dtype=torch.int32),
            row_width=max_context_len,
        ),
        token_to_kv_pool=pool,
        token_to_kv_pool_allocator=SimpleNamespace(
            hands_out_virtual_ids=hands_out_virtual_ids,
            get_kvcache=lambda: pool,
        ),
    )


@contextlib.contextmanager
def _patched_cudnn(
    *,
    has_cudnn: bool = True,
    prefill_api: object = object(),
    decode_api: object = object(),
    capability: tuple = (9, 0),
):
    with (
        mock.patch.object(cudnn_backend, "is_flashinfer_available", return_value=True),
        mock.patch.object(cudnn_backend, "has_cudnn", return_value=has_cudnn),
        mock.patch.object(
            cudnn_backend, "cudnn_batch_prefill_with_kv_cache", prefill_api
        ),
        mock.patch.object(
            cudnn_backend, "cudnn_batch_decode_with_kv_cache", decode_api
        ),
        mock.patch.object(
            cudnn_backend, "get_device_capability", return_value=capability
        ),
        envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.override(1024),
        get_parallel().override(
            attn_tp_size=1, attn_cp_size=1, dcp_size=1, dcp_enabled=False
        ),
    ):
        yield


def _build_backend(**runner_kwargs) -> CudnnAttnBackend:
    with _patched_cudnn():
        return CudnnAttnBackend(_make_runner(**runner_kwargs), init_new_workspace=True)


class TestCudnnAttnBackendUnit(CustomTestCase):
    def test_server_args_page_size_and_swa_overrides(self):
        self.assertIn("cudnn", ATTENTION_BACKEND_CHOICES)
        self.assertIn("cudnn", ATTENTION_BACKENDS)

        base = dict(
            attention_backend=None,
            prefill_attention_backend=None,
            decode_attention_backend=None,
            speculative_draft_attention_backend=None,
            page_size=1,
        )
        for overrides in (
            dict(attention_backend="cudnn"),
            dict(prefill_attention_backend="cudnn", decode_attention_backend="triton"),
            dict(prefill_attention_backend="triton", decode_attention_backend="cudnn"),
        ):
            view = SimpleNamespace(**{**base, **overrides})
            self.assertEqual(_mla_backend_page_constraints(view), {"page_size": 64})
            view.page_size = 32
            self.assertEqual(_mla_backend_page_constraints(view), {})

        # Split backends overriding base="cudnn" away must not force page_size=64.
        overridden = SimpleNamespace(
            **{
                **base,
                "attention_backend": "cudnn",
                "prefill_attention_backend": "flashinfer",
                "decode_attention_backend": "flashinfer",
            }
        )
        self.assertEqual(_mla_backend_page_constraints(overridden), {})

        fake_cfg = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["HybridLayerTypesForCausalLM"]),
            hf_text_config=SimpleNamespace(
                sliding_window=128,
                num_hidden_layers=2,
                layer_types=["sliding_attention", "full_attention"],
            ),
        )
        swa_view = SimpleNamespace(
            disable_hybrid_swa_memory=False,
            attention_backend="flashinfer",
            prefill_attention_backend="cudnn",
            decode_attention_backend="flashinfer",
        )
        with mock.patch(
            "sglang.srt.arg_groups.overrides.model_config_of", return_value=fake_cfg
        ):
            self.assertEqual(
                _hybrid_swa_memory_backend_disable(swa_view),
                {"disable_hybrid_swa_memory": True},
            )

    def test_validate_cudnn_attention_args(self):
        base_cg = default_cuda_graph_config()
        full_prefill_cg = with_phase(base_cg, Phase.PREFILL, backend=Backend.FULL)
        breakable_prefill_cg = with_phase(
            base_cg, Phase.PREFILL, backend=Backend.BREAKABLE
        )
        disabled_prefill_cg = with_phase(
            base_cg, Phase.PREFILL, backend=Backend.DISABLED
        )

        def _cfg(**overrides):
            defaults = dict(
                kv_cache_dtype="auto",
                speculative_algorithm=None,
                cuda_graph_config=breakable_prefill_cg,
            )
            defaults.update(overrides)
            return SimpleNamespace(**defaults)

        hopper = SimpleNamespace(is_cuda=True, device_sm=90)
        with mock.patch(
            "sglang.srt.arg_groups.attention_hook.get_platform", return_value=hopper
        ):
            # Allowed configurations: breakable/disabled prefill graphs, or full
            # prefill graphs when cuDNN is decode-only (prefill uses another backend).
            _validate_cudnn_attention_args(_cfg(), "cudnn")
            _validate_cudnn_attention_args(
                _cfg(cuda_graph_config=disabled_prefill_cg), "cudnn"
            )
            _validate_cudnn_attention_args(
                _cfg(cuda_graph_config=full_prefill_cg), "flashinfer"
            )

            # Rejected: full prefill CUDA graphs with cuDNN prefill.
            with self.assertRaisesRegex(ValueError, "full prefill CUDA graphs"):
                _validate_cudnn_attention_args(
                    _cfg(cuda_graph_config=full_prefill_cg), "cudnn"
                )
            with self.assertRaisesRegex(ValueError, "float16 or bfloat16"):
                _validate_cudnn_attention_args(_cfg(kv_cache_dtype="fp8_e4m3"), "cudnn")
            with self.assertRaisesRegex(ValueError, "speculative decoding"):
                _validate_cudnn_attention_args(
                    _cfg(speculative_algorithm="EAGLE"), "cudnn"
                )

        with mock.patch(
            "sglang.srt.arg_groups.attention_hook.get_platform",
            return_value=SimpleNamespace(is_cuda=True, device_sm=75),
        ):
            with self.assertRaisesRegex(ValueError, "SM80"):
                _validate_cudnn_attention_args(_cfg(), "cudnn")

    def test_constructor_fail_fast_guards(self):
        runner = _make_runner()
        with _patched_cudnn(has_cudnn=False):
            with self.assertRaisesRegex(ImportError, "nvidia-cudnn-frontend"):
                CudnnAttnBackend(runner, init_new_workspace=True)
        with _patched_cudnn(prefill_api=None):
            with self.assertRaisesRegex(RuntimeError, "flashinfer.cudnn"):
                CudnnAttnBackend(runner, init_new_workspace=True)
        for cap in ((7, 5), (None, None)):
            with _patched_cudnn(capability=cap):
                with self.assertRaisesRegex(ValueError, "SM80"):
                    CudnnAttnBackend(runner, init_new_workspace=True)
        for bad_kwargs, pattern in (
            (dict(page_size=1), "page-size"),
            (dict(kv_cache_dtype=torch.float8_e4m3fn), "float16 or bfloat16"),
            (dict(hands_out_virtual_ids=True), "virtual-ID"),
            (dict(has_swa_sub_pool=True), "hybrid SWA"),
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaisesRegex(ValueError, pattern):
                    _build_backend(**bad_kwargs)

    def test_prefill_bucketing_and_stale_seq_lens_cpu_guard(self):
        backend = _build_backend(page_size=16, max_context_len=128)
        with mock.patch.object(cudnn_backend, "build_trtllm_mha_page_table"):
            # Stale seq_lens_cpu must be ignored when seq_lens_sum is None.
            fb = SimpleNamespace(
                batch_size=2,
                forward_mode=ForwardMode.EXTEND,
                seq_lens=torch.tensor([21, 10], dtype=torch.int32),
                seq_lens_cpu=torch.tensor([999, 999], dtype=torch.int32),
                seq_lens_sum=None,
                extend_seq_lens=torch.tensor([5, 3], dtype=torch.int32),
                extend_seq_lens_cpu=[5, 3],
                extend_prefix_lens_cpu=None,
                req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
            )
            backend.init_forward_metadata(fb)
            meta = backend.forward_metadata
            self.assertEqual((meta.max_seq_len_kv, meta.max_seq_len_q), (32, 16))
            self.assertEqual(tuple(meta.page_table.shape), (2, 2))
            self.assertEqual(meta.cu_seqlens_q.tolist(), [0, 5, 8])

            # Single-token extend keeps max_seq_len_q == 1 distinct.
            fb_q1 = SimpleNamespace(
                batch_size=2,
                forward_mode=ForwardMode.MIXED,
                seq_lens=torch.tensor([33, 12], dtype=torch.int32),
                seq_lens_cpu=None,
                seq_lens_sum=None,
                extend_seq_lens=torch.tensor([1, 1], dtype=torch.int32),
                extend_seq_lens_cpu=[1, 1],
                extend_prefix_lens_cpu=[32, 11],
                req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
            )
            backend.init_forward_metadata(fb_q1)
            meta_q1 = backend.forward_metadata
            self.assertEqual((meta_q1.max_seq_len_kv, meta_q1.max_seq_len_q), (64, 1))
            self.assertEqual(tuple(meta_q1.page_table.shape), (2, 4))

        with self.assertRaises(NotImplementedError):
            backend.init_forward_metadata(
                SimpleNamespace(
                    batch_size=2,
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    seq_lens=torch.tensor([10, 10], dtype=torch.int32),
                    req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
                )
            )

    def test_cuda_graph_buffer_aliasing_and_layer_guards(self):
        backend = _build_backend(page_size=16, max_context_len=64)
        self.assertEqual(backend.get_cuda_graph_seq_len_fill_value(), 1)
        backend.init_cuda_graph_state(max_bs=4, max_num_tokens=4)

        backend.init_forward_metadata_out_graph(
            SimpleNamespace(batch_size=2, forward_mode=ForwardMode.DECODE),
            in_capture=True,
        )
        meta = backend.forward_metadata
        self.assertTrue(meta.is_cuda_graph)
        self.assertEqual(
            meta.actual_seq_lens_kv.data_ptr(), meta.cache_seqlens_int32.data_ptr()
        )
        meta.cache_seqlens_int32.copy_(torch.tensor([11, 27], dtype=torch.int32))
        self.assertEqual(meta.actual_seq_lens_kv.flatten().tolist(), [11, 27])

        with self.assertRaisesRegex(ValueError, "CUDA graphs for decode"):
            backend.init_forward_metadata_out_graph(
                SimpleNamespace(batch_size=2, forward_mode=ForwardMode.EXTEND),
                in_capture=True,
            )

        for bad_kwargs, pattern in (
            (dict(logit_cap=30.0), "logit cap"),
            (dict(is_cross_attention=True), "cross attention"),
            (dict(pos_encoding_mode="ROPE_LLAMA"), "pos_encoding_mode"),
            (dict(attn_type=AttentionType.DECODER_BIDIRECTIONAL), "BIDIRECTIONAL"),
            (
                dict(attn_type=AttentionType.ENCODER_ONLY, sliding_window_size=16),
                "ENCODER_ONLY",
            ),
        ):
            layer = RadixAttention(
                num_heads=8,
                head_dim=128,
                scaling=128**-0.5,
                num_kv_heads=2,
                layer_id=0,
                **bad_kwargs,
            )
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaisesRegex(ValueError, pattern):
                    backend._check_layer_supported(layer)


if __name__ == "__main__":
    unittest.main()
