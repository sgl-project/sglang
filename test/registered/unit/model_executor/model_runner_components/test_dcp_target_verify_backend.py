"""Attention backend setup refuses what the selected backend cannot run: DCP
target verify, and fa4 MLA decode on a Ray worker's own GPU."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.model_config import AttentionArch  # noqa: E402
from sglang.srt.layers.attention.cutedsl_mla_backend import (  # noqa: E402
    CuteDslMLABackend,
    CuteDslMLAPrefillBackend,
)
from sglang.srt.layers.attention.hybrid_attn_backend import (  # noqa: E402
    HybridAttnBackend,
)
from sglang.srt.layers.attention.trtllm_mla_backend import (  # noqa: E402
    TRTLLMMLABackend,
)
from sglang.srt.model_executor.cuda_graph_config import (  # noqa: E402
    Backend,
    Phase,
    default_cuda_graph_config,
    with_phase,
)
from sglang.srt.model_executor.model_runner_components import (  # noqa: E402
    attention_backend_setup as setup,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _hybrid(prefill_cls, decode_cls, mode):
    """The pair as the runner composes it; the children are never run."""
    hybrid = object.__new__(HybridAttnBackend)
    hybrid.prefill_backend = object.__new__(prefill_cls)
    hybrid.decode_backend = object.__new__(decode_cls)
    hybrid.spec_attn_is_decode = mode == "decode"
    hybrid.spec_attn_is_prefill = mode == "prefill"
    return hybrid


def _require(hybrid, *, mode, algorithm="DFLASH", dcp=True, unified=True):
    runner = SimpleNamespace(
        is_draft_worker=False,
        spec_algorithm=SpeculativeAlgorithm.from_string(algorithm),
    )
    with (
        patch.object(
            setup,
            "get_parallel",
            return_value=SimpleNamespace(dcp_enabled=dcp, dcp_size=2 if dcp else 1),
        ),
        patch.object(
            setup,
            "get_memory",
            return_value=SimpleNamespace(enable_unified_memory=unified),
        ),
        patch.object(
            setup,
            "get_spec",
            return_value=SimpleNamespace(speculative_attention_mode=mode),
        ),
    ):
        setup._require_dcp_target_verify(runner, hybrid.target_verify_backend())


class TestDcpTargetVerifyBackend(CustomTestCase):
    def test_bf16_prefill_mode_verifies_on_trtllm_mla_and_is_refused(self):
        """DFLASH verify on the TRTLLM MLA prefill backend must fail at setup,
        before its unsupported DCP kernel is captured or executed."""
        hybrid = _hybrid(TRTLLMMLABackend, CuteDslMLABackend, "prefill")
        with self.assertRaisesRegex(ValueError, "TRTLLMMLABackend"):
            _require(hybrid, mode="prefill")

    def test_decode_mode_verifies_on_cutedsl_mla(self):
        for prefill_cls in (TRTLLMMLABackend, CuteDslMLAPrefillBackend):
            with self.subTest(prefill=prefill_cls.__name__):
                _require(
                    _hybrid(prefill_cls, CuteDslMLABackend, "decode"), mode="decode"
                )

    def test_only_unified_dcp_speculative_runs_are_checked(self):
        hybrid = _hybrid(TRTLLMMLABackend, CuteDslMLABackend, "prefill")
        _require(hybrid, mode="prefill", dcp=False)
        _require(hybrid, mode="prefill", unified=False)
        _require(hybrid, mode="prefill", algorithm="NONE")


class TestFa4MlaDecodeRayWorker(CustomTestCase):
    def _assert_refuses_gpu_3(self, *, disaggregation_mode, decode_graph_backend):
        graph_config = with_phase(
            default_cuda_graph_config(), Phase.DECODE, backend=decode_graph_backend
        )
        runner = SimpleNamespace(
            device="cpu",
            model_config=SimpleNamespace(attention_arch=AttentionArch.MLA),
            use_mla_backend=True,
            prefill_attention_backend_str="fa4",
            decode_attention_backend_str="fa4",
            is_draft_worker=False,
            draft_attention_backend=None,
        )
        with (
            patch.object(
                setup, "get_device", return_value=SimpleNamespace(use_ray=True)
            ),
            patch.object(
                setup,
                "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_mode=disaggregation_mode,
                    enable_pd_role_switch=False,
                ),
            ),
            patch(
                "sglang.srt.model_executor.cuda_graph_config.get_exec",
                return_value=SimpleNamespace(
                    graph=SimpleNamespace(cuda_graph_config=graph_config)
                ),
            ),
            patch("torch.cuda.current_device", return_value=3),
            patch(
                "sglang.srt.arg_groups.attention_hook.get_device_sm",
                side_effect=lambda device_id: {3: 90}[device_id],
            ),
            self.assertRaisesRegex(ValueError, "GPU 3 cannot run it"),
        ):
            setup.build_attention_backends(model_runner=runner)

    def test_ray_worker_checks_its_own_gpu(self):
        """Server-args resolution skips the fa4 MLA decode arch check under Ray,
        where placement is unknown; the worker must refuse its SM90 GPU before
        it builds the backend."""
        self._assert_refuses_gpu_3(
            disaggregation_mode="null", decode_graph_backend=Backend.DISABLED
        )

    def test_ray_prefill_worker_with_decode_graph_checks_its_gpu(self):
        """A PD prefill worker whose decode graph stays on captures fa4 decode."""
        self._assert_refuses_gpu_3(
            disaggregation_mode="prefill", decode_graph_backend=Backend.FULL
        )


if __name__ == "__main__":
    unittest.main()
