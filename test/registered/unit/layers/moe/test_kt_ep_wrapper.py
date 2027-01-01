"""Unit tests for kt_ep_wrapper — speculative draft models skip KT CPU offload."""

import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

from sglang.srt.layers.moe.kt_ep_wrapper import (  # noqa: E402
    KTConfig,
    create_kt_config_from_server_args,
)
from sglang.srt.layers.moe.utils import draft_model_build_scope  # noqa: E402
from sglang.srt.runtime_context import get_context  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _dummy_server_args(num_hidden_layers: int = 61) -> SimpleNamespace:
    return SimpleNamespace(
        _model_config=SimpleNamespace(
            hf_config=SimpleNamespace(num_hidden_layers=num_hidden_layers)
        )
    )


class TestKTSpeculativeScope(CustomTestCase):
    """KT CPU expert offload must be disabled inside draft_model_build_scope."""

    def _kt_context(self, kt_weight_path="/tmp/kt-gguf"):
        return get_context().override_server_args(
            model_path="dummy",
            device="cpu",
            kt_weight_path=kt_weight_path,
            kt_num_gpu_experts=64,
            kt_cpuinfer=96,
            kt_threadpool_count=2,
            kt_method="AMXINT4",
            kt_max_deferred_experts_per_token=2,
            chunked_prefill_size=4096,
        )

    def test_skips_kt_config_inside_draft_model_build_scope(self) -> None:
        server_args = _dummy_server_args(num_hidden_layers=61)
        with self._kt_context():
            target_cfg = create_kt_config_from_server_args(server_args, layer_idx=0)
            self.assertEqual(
                target_cfg,
                KTConfig(
                    layer_idx=0,
                    num_gpu_experts=64,
                    cpuinfer_threads=96,
                    threadpool_count=2,
                    weight_path="/tmp/kt-gguf",
                    chunked_prefill_size=4096,
                    max_deferred_experts_per_token=2,
                    method="AMXINT4",
                    num_layers=61,
                ),
            )

            with draft_model_build_scope():
                self.assertIsNone(
                    create_kt_config_from_server_args(server_args, layer_idx=0)
                )

            restored_cfg = create_kt_config_from_server_args(server_args, layer_idx=1)
            self.assertIsNotNone(restored_cfg)
            self.assertEqual(restored_cfg.layer_idx, 1)

    def test_restores_kt_config_after_exception_in_draft_scope(self) -> None:
        server_args = _dummy_server_args(num_hidden_layers=61)
        with self._kt_context():
            with self.assertRaisesRegex(RuntimeError, "draft build failed"):
                with draft_model_build_scope():
                    self.assertIsNone(
                        create_kt_config_from_server_args(server_args, layer_idx=0)
                    )
                    raise RuntimeError("draft build failed")

            restored_cfg = create_kt_config_from_server_args(server_args, layer_idx=0)
            self.assertIsNotNone(restored_cfg)
            self.assertEqual(restored_cfg.layer_idx, 0)

    def test_returns_none_when_kt_disabled(self) -> None:
        server_args = _dummy_server_args(num_hidden_layers=61)
        with self._kt_context(kt_weight_path=None):
            self.assertIsNone(
                create_kt_config_from_server_args(server_args, layer_idx=0)
            )
            with draft_model_build_scope():
                self.assertIsNone(
                    create_kt_config_from_server_args(server_args, layer_idx=0)
                )


if __name__ == "__main__":
    unittest.main()
