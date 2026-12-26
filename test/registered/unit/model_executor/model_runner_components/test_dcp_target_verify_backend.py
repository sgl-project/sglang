"""Attention backend setup refuses what the selected backend cannot run: DCP
target verify, and fa4 MLA decode on the worker's own GPU."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.configs.model_config import AttentionArch  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.layers import deep_gemm_wrapper  # noqa: E402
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
from sglang.srt.layers.deep_gemm_wrapper import compile_utils  # noqa: E402
from sglang.srt.model_executor.cuda_graph_config import (  # noqa: E402
    Backend,
    Phase,
    default_cuda_graph_config,
    with_phase,
)
from sglang.srt.model_executor.model_runner_components import (  # noqa: E402
    attention_backend_setup as setup,
)
from sglang.srt.model_executor.runner import base_runner  # noqa: E402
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


class TestFa4MlaDecodeWorkerCheck(CustomTestCase):
    """Each worker checks its own GPU before it builds the backends, whatever
    launched it (HTTP, Engine, a Ray actor), when it will run fa4 MLA decode:
    it serves decode, or it captures the decode graph, or its kernel warmup
    runs a decode-shaped dummy forward."""

    def _build(
        self,
        *,
        disaggregation_mode="null",
        decode_graph_backend=Backend.DISABLED,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        moe_runner_backend="auto",
        is_draft_worker=False,
        pp_deep_gemm_warmup=False,
        graph_persistence=False,
    ):
        graph_config = with_phase(
            default_cuda_graph_config(), Phase.DECODE, backend=decode_graph_backend
        )
        runner = SimpleNamespace(
            device="cuda",
            model=torch.nn.Module(),
            model_config=SimpleNamespace(
                attention_arch=AttentionArch.MLA, quantization=None
            ),
            use_mla_backend=True,
            is_generation=True,
            spec_algorithm=spec_algorithm,
            prefill_attention_backend_str="fa4",
            decode_attention_backend_str="fa4",
            is_draft_worker=is_draft_worker,
            draft_attention_backend=None,
        )
        disagg = SimpleNamespace(
            disaggregation_mode=disaggregation_mode, enable_pd_role_switch=False
        )
        exec_ = SimpleNamespace(
            graph=SimpleNamespace(cuda_graph_config=graph_config),
            kernel=SimpleNamespace(disable_flashinfer_autotune=False),
            deterministic=SimpleNamespace(enable_deterministic_inference=False),
            moe=SimpleNamespace(
                moe_runner_backend=moe_runner_backend, moe_a2a_backend="none"
            ),
            overlap=SimpleNamespace(enable_two_batch_overlap=False),
        )
        autotune = "sglang.srt.model_executor.runner.flashinfer_autotune"
        with (
            _pp_deep_gemm_warmup(disagg, enabled=pp_deep_gemm_warmup),
            patch.object(setup, "init_cublas"),
            patch.object(setup, "get_disagg", return_value=disagg),
            patch.object(setup, "get_exec", return_value=exec_),
            patch(
                "sglang.srt.model_executor.model_runner_components.cuda_graph_setup.get_disagg",
                return_value=disagg,
            ),
            patch(
                "sglang.srt.model_executor.model_runner_components.cuda_graph_setup.get_model",
                return_value=SimpleNamespace(model_impl="auto"),
            ),
            patch(
                "sglang.srt.model_executor.cuda_graph_config.get_exec",
                return_value=exec_,
            ),
            patch(f"{autotune}.get_exec", return_value=exec_),
            patch(
                f"{autotune}.get_foundry_adapter",
                return_value=SimpleNamespace(enabled=graph_persistence),
            ),
            patch(
                "sglang.srt.configs.model_execution.draft_moe_backend_names",
                return_value=(moe_runner_backend, "none"),
            ),
            patch(
                f"{autotune}.get_parallel",
                return_value=SimpleNamespace(enable_kv_cache_sharding=False),
            ),
            patch("torch.cuda.get_device_capability", return_value=(9, 0)),
            patch("torch.cuda.current_device", return_value=3),
            patch(
                "sglang.srt.arg_groups.attention_hook.get_device_sm",
                side_effect=lambda device_id: {3: 90}[device_id],
            ),
            # Reaching the backend build means the check let this worker through.
            patch.object(setup, "_build_resolved_backend", side_effect=_BackendBuilt),
        ):
            setup.build_attention_backends(model_runner=runner)

    def _assert_refused(self, **kwargs):
        with self.assertRaisesRegex(ValueError, "GPU 3 cannot run it"):
            self._build(**kwargs)

    def _assert_allowed(self, **kwargs):
        with self.assertRaises(_BackendBuilt):
            self._build(**kwargs)

    def test_decode_worker_checks_its_own_gpu(self):
        """Not only under Ray: server-args resolution skips Ray, and an Engine
        started with encoder_only, so the worker must refuse its SM90 GPU."""
        self._assert_refused()
        self._assert_refused(disaggregation_mode="decode")

    def test_prefill_worker_that_captures_decode_checks_its_gpu(self):
        """A PD prefill worker whose decode graph stays on captures fa4 decode."""
        self._assert_refused(
            disaggregation_mode="prefill", decode_graph_backend=Backend.FULL
        )
        self._assert_allowed(disaggregation_mode="prefill")

    def test_ngram_prefill_worker_with_decode_graph_allowed(self):
        """capture_decode_graph skips a speculative PD prefill target, and NGRAM
        has no draft model, so a kept decode graph runs no fa4 decode."""
        self._assert_allowed(
            disaggregation_mode="prefill",
            decode_graph_backend=Backend.FULL,
            spec_algorithm=SpeculativeAlgorithm.NGRAM,
        )

    def test_prefill_worker_whose_autotune_runs_decode_checks_its_gpu(self):
        """flashinfer_cutlass MoE makes kernel warmup autotune with a DECODE
        dummy forward, on a PD prefill worker too, and that runs fa4 decode."""
        for spec_algorithm in (SpeculativeAlgorithm.NONE, SpeculativeAlgorithm.NGRAM):
            with self.subTest(spec_algorithm=spec_algorithm):
                self._assert_refused(
                    disaggregation_mode="prefill",
                    spec_algorithm=spec_algorithm,
                    moe_runner_backend="flashinfer_cutlass",
                )

    def test_prefill_worker_with_graph_persistence_runs_no_decode_autotune(self):
        """Graph persistence skips the FlashInfer tuning pass, so a PD prefill
        worker that would otherwise autotune with a DECODE forward runs none."""
        self._assert_allowed(
            disaggregation_mode="prefill",
            moe_runner_backend="flashinfer_cutlass",
            graph_persistence=True,
        )

    def test_prefill_draft_autotunes_only_inside_its_decode_graph_capture(self):
        """An MLA draft with flashinfer_cutlass MoE autotunes only while it
        captures its decode graphs; with those disabled it runs no fa4 decode."""
        draft = dict(
            disaggregation_mode="prefill",
            spec_algorithm=SpeculativeAlgorithm.EAGLE,
            moe_runner_backend="flashinfer_cutlass",
            is_draft_worker=True,
        )
        self._assert_allowed(**draft)
        self._assert_refused(decode_graph_backend=Backend.FULL, **draft)

    def test_pp_deep_gemm_warmup_counts_only_when_it_sweeps_decode(self):
        """With PP=2 and SGLANG_PP_PARALLEL_DEEPGEMM_WARMUP=1 the warmup sweeps
        only EXTEND on a PD prefill worker, and DECODE elsewhere."""
        self._assert_allowed(disaggregation_mode="prefill", pp_deep_gemm_warmup=True)
        for mode, runs_decode in (("prefill", False), ("null", True), ("decode", True)):
            disagg = SimpleNamespace(
                disaggregation_mode=mode, enable_pd_role_switch=False
            )
            runner = SimpleNamespace(
                device="cuda",
                is_generation=True,
                spec_algorithm=SpeculativeAlgorithm.NONE,
            )
            with (
                self.subTest(disaggregation_mode=mode),
                _pp_deep_gemm_warmup(disagg, enabled=True),
                patch.object(
                    base_runner, "should_run_flashinfer_tuning_pass", return_value=False
                ),
            ):
                self.assertEqual(
                    base_runner.kernel_warmup_runs_decode(runner), runs_decode
                )


@contextlib.contextmanager
def _pp_deep_gemm_warmup(disagg, *, enabled):
    """The PP-parallel DeepGEMM warmup gate, on or off, at PP=2."""
    with (
        envs.SGLANG_PP_PARALLEL_DEEPGEMM_WARMUP.override(enabled),
        patch.object(deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
        patch.object(
            base_runner, "get_parallel", return_value=SimpleNamespace(pp_size=2)
        ),
        patch.object(compile_utils, "get_disagg", return_value=disagg),
    ):
        yield


class _BackendBuilt(Exception):
    pass


if __name__ == "__main__":
    unittest.main()
