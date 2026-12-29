"""FlashInfer's cascade (merge_state) module is built at backend init.

Regression test for https://github.com/sgl-project/sglang/issues/46803: on pip
installs without flashinfer-jit-cache, the module used to be JIT-compiled inside
the first ragged extend that attends to a cached prefix.
"""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention import flashinfer_backend as fi  # noqa: E402
from sglang.srt.layers.attention.flashinfer_backend import (  # noqa: E402
    FlashInferAttnBackend,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_FLASHINFER_WRAPPERS = (
    "BatchDecodeWithPagedKVCacheWrapper",
    "BatchPrefillWithPagedKVCacheWrapper",
    "BatchPrefillWithRaggedKVCacheWrapper",
    "FlashInferIndicesUpdaterPrefill",
    "FlashInferIndicesUpdaterDecode",
)


class _RecordingMergeState:
    """Stands in for FlashInfer's merge_state and records its inputs."""

    def __init__(self, error: Exception | None = None):
        self.calls: list[tuple[torch.Tensor, ...]] = []
        self.error = error

    def __call__(self, *args):
        self.calls.append(args)
        if self.error is not None:
            raise self.error
        return args[0], args[1]


class TestFlashInferCascadeWarmup(CustomTestCase):
    def _construct_backend(
        self,
        *,
        skip_prefill=False,
        use_paged=False,
        is_multimodal=False,
        enable_mis=False,
        deterministic=False,
        flashinfer_available=True,
        dtype=torch.bfloat16,
        num_heads=8,
        head_dim=128,
        v_head_dim=None,
        attn_tp_size=1,
        backend_cls=FlashInferAttnBackend,
        merge_error=None,
    ):
        model_runner = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(row_width=8, size=4),
            token_to_kv_pool=SimpleNamespace(
                get_kv_cache_quant_method=lambda: SimpleNamespace(
                    resolve_attention_access=lambda *_: None
                )
            ),
            runner_ids=object(),
            server_args=object(),
            # Not "flashinfer": keeps the KV-access support check out of init.
            prefill_attention_backend_str="fa2",
            decode_attention_backend_str="fa2",
            kv_cache_dtype=torch.float16,
            model_config=SimpleNamespace(
                num_attention_heads=num_heads,
                head_dim=head_dim,
                v_head_dim=head_dim if v_head_dim is None else v_head_dim,
                is_multimodal=is_multimodal,
                is_encoder_decoder=False,
                hf_config=SimpleNamespace(architectures=[]),
                get_num_kv_heads=lambda *_: 8,
            ),
            page_size=16,
            sliding_window_size=None,
            device="cpu",
            dtype=dtype,
        )
        merge_state = _RecordingMergeState(merge_error)

        with contextlib.ExitStack() as stack:
            stack.enter_context(fi.envs.SGLANG_FLASHINFER_USE_PAGED.override(use_paged))
            stack.enter_context(
                patch.object(fi, "resolve_window_kv_pool", return_value=None)
            )
            stack.enter_context(
                patch.object(fi, "resolve_window_id_space", return_value=None)
            )
            stack.enter_context(
                patch.object(
                    fi,
                    "get_exec",
                    return_value=SimpleNamespace(
                        features=SimpleNamespace(enable_mis=enable_mis),
                        deterministic=SimpleNamespace(
                            enable_deterministic_inference=deterministic
                        ),
                    ),
                )
            )
            stack.enter_context(
                patch.object(
                    fi,
                    "DllmConfig",
                    SimpleNamespace(from_server_args=lambda *_: None),
                )
            )
            stack.enter_context(
                patch.object(fi, "should_use_tensor_core", return_value=False)
            )
            stack.enter_context(
                patch.object(
                    fi,
                    "get_parallel",
                    return_value=SimpleNamespace(
                        attn_tp_size=attn_tp_size, attn_dcp_size=1
                    ),
                )
            )
            stack.enter_context(
                patch.object(
                    fi, "get_buffer", return_value=torch.empty(1, dtype=torch.uint8)
                )
            )
            stack.enter_context(
                patch.object(fi, "get_cuda_graph_max_batch_size", return_value=1)
            )
            stack.enter_context(
                patch.object(
                    fi, "get_platform", return_value=SimpleNamespace(is_sm100=False)
                )
            )
            for name in _FLASHINFER_WRAPPERS:
                stack.enter_context(
                    patch.object(fi, name, create=True, return_value=object())
                )
            stack.enter_context(
                patch.object(
                    fi, "is_flashinfer_available", return_value=flashinfer_available
                )
            )
            stack.enter_context(
                patch.object(fi, "_safe_merge_state", merge_state, create=True)
            )
            backend = backend_cls(model_runner, skip_prefill=skip_prefill)
        return backend, merge_state

    def test_init_builds_cascade_with_the_model_shape_and_dtype(self):
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                backend, merge_state = self._construct_backend(
                    dtype=dtype,
                    num_heads=16,
                    head_dim=192,
                    v_head_dim=128,
                    attn_tp_size=2,
                )

                self.assertIsInstance(backend, FlashInferAttnBackend)
                self.assertEqual(len(merge_state.calls), 1)
                v_a, s_a, v_b, s_b = merge_state.calls[0]
                # Per-rank query heads, and the V head dim of the attention output.
                self.assertEqual(tuple(v_a.shape), (1, 8, 128))
                self.assertEqual(v_a.dtype, dtype)
                self.assertEqual(tuple(s_a.shape), (1, 8))
                self.assertEqual(s_a.dtype, torch.float32)
                self.assertEqual(v_a.device.type, "cpu")
                self.assertIs(v_a, v_b)
                self.assertIs(s_a, s_b)

    def test_init_skips_cascade_when_merge_state_is_unreachable(self):
        class _NoCascadeBackend(FlashInferAttnBackend):
            uses_cascade_merge_state = False

        cases = {
            "skip_prefill": {"skip_prefill": True},
            "paged": {"use_paged": True},
            "multimodal": {"is_multimodal": True},
            "multi_item_scoring": {"enable_mis": True},
            "deterministic": {"deterministic": True},
            "flashinfer_unavailable": {"flashinfer_available": False},
            "unsupported_dtype": {"dtype": torch.float32},
            "no_heads": {"num_heads": 0},
            # At head_dim=128 and 16-bit values, FlashInfer allows 64 heads.
            "triton_fallback": {"num_heads": 65},
            "subclass_without_cascade": {"backend_cls": _NoCascadeBackend},
        }
        for name, overrides in cases.items():
            with self.subTest(name=name):
                backend, merge_state = self._construct_backend(**overrides)
                self.assertIsInstance(backend, FlashInferAttnBackend)
                self.assertEqual(merge_state.calls, [])

    def test_head_count_at_the_flashinfer_limit_still_builds_cascade(self):
        _, merge_state = self._construct_backend(num_heads=64, head_dim=128)
        self.assertEqual(len(merge_state.calls), 1)
        self.assertEqual(tuple(merge_state.calls[0][0].shape), (1, 64, 128))

    def test_warmup_failure_does_not_break_backend_init(self):
        with self.assertLogs(fi.logger, level="WARNING") as logs:
            backend, merge_state = self._construct_backend(
                merge_error=RuntimeError("nvcc not found")
            )
        self.assertIsInstance(backend, FlashInferAttnBackend)
        self.assertEqual(len(merge_state.calls), 1)
        self.assertTrue(
            any(
                "cascade warmup" in line and "nvcc not found" in line
                for line in logs.output
            ),
            logs.output,
        )

    def test_subclasses_without_the_ragged_merge_opt_out(self):
        from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
        from sglang.srt.speculative.clover_draft import CloverPreviewFlashInferBackend

        self.assertTrue(FlashInferAttnBackend.uses_cascade_merge_state)
        self.assertFalse(TRTLLMHAAttnBackend.uses_cascade_merge_state)
        self.assertFalse(CloverPreviewFlashInferBackend.uses_cascade_merge_state)


if __name__ == "__main__":
    unittest.main()
