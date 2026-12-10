"""CPU unit tests for FlashInfer autotune replay-only startup and CuTeDSL GDN AOT cache/prewarm."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.linear.gdn_backend import (
    GDNAttnBackend,
    RadixLinearAttention,
    prewarm_gdn_prefill_kernels,
)
from sglang.srt.model_executor.runner.base_runner import BaseRunner
from sglang.srt.model_executor.runner.flashinfer_autotune import (
    maybe_flashinfer_autotune_speculative_draft,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeRunner(BaseRunner):
    def can_run_graph(self, forward_batch):
        return False

    def load_batch(self, forward_batch):
        return forward_batch

    def execute(self, forward_batch, **kwargs):
        return None

    def __init__(self, mr):
        self.model_runner = mr
        self._pre_initialize_flashinfer_allreduce_workspace = MagicMock()
        self._pre_initialize_fi_a2a_workspace = MagicMock()
        self._pre_initialize_dcp_push_combine = MagicMock()
        self._pre_initialize_pcie_ipc_workspace = MagicMock()
        self._prepare_capture_state = MagicMock()
        self._finalize_symm_workspaces = MagicMock()
        self._autotune_buffers = MagicMock(return_value=("buf", 16))
        self._flashinfer_autotune = MagicMock()
        self._decode_autotune_num_tokens = MagicMock(return_value=16)


class TestColdStartJitOpt(CustomTestCase):
    def test_flashinfer_autotune_replay_only_attaches_cache_and_skips_tune(self):
        for replay_only in (True, False):
            with self.subTest(replay_only=replay_only):
                mr = SimpleNamespace(
                    device="cuda",
                    model=SimpleNamespace(),
                    model_config=SimpleNamespace(),
                    model_context=contextlib.nullcontext,
                    spec_algorithm=SimpleNamespace(is_speculative=lambda: False),
                    is_draft_worker=False,
                )
                runner = _FakeRunner(mr)
                with (
                    envs.SGLANG_FLASHINFER_AUTOTUNE_REPLAY_ONLY.override(replay_only),
                    patch(
                        "sglang.srt.model_executor.runner.base_runner.attach_flashinfer_managed_autotune_cache"
                    ) as mock_attach,
                    patch(
                        "sglang.srt.model_executor.runner.base_runner.prepare_megakernel"
                    ),
                    patch(
                        "sglang.srt.model_executor.runner.base_runner.hybrid_gdn_config",
                        return_value=None,
                    ),
                    patch(
                        "sglang.srt.model_executor.runner.base_runner.should_run_flashinfer_autotune",
                        return_value=True,
                    ),
                    patch(
                        "sglang.srt.model_executor.runner.base_runner.maybe_flashinfer_autotune_extend"
                    ) as mock_ext,
                ):
                    runner.warmup()

                mock_attach.assert_called_once_with(mr)
                if replay_only:
                    runner._flashinfer_autotune.assert_not_called()
                    mock_ext.assert_not_called()
                else:
                    runner._flashinfer_autotune.assert_called_once_with(
                        buffers="buf", batch_size=16
                    )
                    mock_ext.assert_called_once_with(runner, decode_num_tokens=16)

    def test_speculative_draft_autotune_skips_under_replay_only(self):
        mr = SimpleNamespace(
            spec_algorithm=SimpleNamespace(is_speculative=lambda: True),
            is_draft_worker=True,
        )
        runner = SimpleNamespace(model_runner=mr)
        forward_fn = MagicMock()
        with (
            envs.SGLANG_FLASHINFER_AUTOTUNE_REPLAY_ONLY.override(True),
            patch(
                "sglang.srt.model_executor.runner.flashinfer_autotune.should_run_flashinfer_autotune",
                return_value=True,
            ),
            patch(
                "sglang.srt.model_executor.runner.flashinfer_autotune.run_flashinfer_autotune_forward"
            ) as mock_run,
        ):
            maybe_flashinfer_autotune_speculative_draft(runner, forward_fn)
        mock_run.assert_not_called()
        forward_fn.assert_not_called()

    def test_prewarm_gdn_prefill_kernels_dispatches_cutedsl(self):
        class CuteDSLGDNKernel:
            supports_prefill = True

            def __init__(self):
                self.prewarm_extend = MagicMock(return_value=4)

        kernel = CuteDSLGDNKernel()

        gdn = GDNAttnBackend.__new__(GDNAttnBackend)
        gdn.kernel_dispatcher = SimpleNamespace(extend_kernel=kernel)
        gdn.state_pool = SimpleNamespace(
            mamba_cache=SimpleNamespace(temporal=torch.empty(0, dtype=torch.float32))
        )

        hybrid = HybridLinearAttnBackend.__new__(HybridLinearAttnBackend)
        hybrid.linear_attn_backend = gdn

        layer = RadixLinearAttention.__new__(RadixLinearAttention)
        layer.num_q_heads = 16
        layer.num_v_heads = 32
        layer.head_k_dim = 128
        layer.head_v_dim = 128
        model = SimpleNamespace(modules=lambda: [layer, layer])

        prewarm_gdn_prefill_kernels(attn_backend=hybrid, model=model)
        kernel.prewarm_extend.assert_called_once_with(
            num_qk_heads=16,
            num_v_heads=32,
            head_k_dim=128,
            head_v_dim=128,
            pool_state_dtype=torch.float32,
        )

    def test_gdn_blackwell_jit_cache_uses_persistent_tvm_ffi_cache(self):
        import importlib.util
        from pathlib import Path

        cache_file = (
            Path(__file__).resolve().parents[5]
            / "python/sglang/kernels/ops/attention/linear/gdn_blackwell/_cache.py"
        )
        spec = importlib.util.spec_from_file_location("gdn_bw_cache", cache_file)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        sentinel = object()
        with patch.object(mod, "get_jit_cache", return_value=sentinel) as mock_get:
            res = mod.get_gdn_blackwell_jit_cache("h")
        self.assertIs(res, sentinel)
        mock_get.assert_called_once()
        args, kwargs = mock_get.call_args
        self.assertEqual(args, ("gdn_blackwell_h",))
        self.assertTrue(kwargs["enable_tvm_ffi"])
        self.assertEqual(len(kwargs["source_paths"]), 3)
        for p in kwargs["source_paths"]:
            self.assertTrue(Path(p).exists(), p)
        mod.get_gdn_blackwell_jit_cache.cache_clear()


if __name__ == "__main__":
    unittest.main()
