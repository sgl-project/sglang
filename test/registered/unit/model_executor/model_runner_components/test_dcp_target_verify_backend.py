"""Reject unsupported DCP target verify on the backend selected by speculative mode."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention import attention_registry as registry  # noqa: E402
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


def _check_flashinfer(
    *,
    prefill="flashinfer",
    decode="flashinfer",
    mode="prefill",
    dcp=True,
    algorithm="NGRAM",
    use_mla=True,
    is_draft_worker=False,
    stamped=True,
):
    runner = SimpleNamespace(
        use_mla_backend=use_mla,
        is_draft_worker=is_draft_worker,
        server_args=SimpleNamespace(),
        prefill_attention_backend_str=prefill if stamped else None,
        decode_attention_backend_str=decode if stamped else None,
    )
    with (
        patch.object(
            registry,
            "get_parallel",
            return_value=SimpleNamespace(dcp_enabled=dcp),
        ),
        patch.object(
            registry,
            "get_spec",
            return_value=SimpleNamespace(
                speculative_algorithm=algorithm,
                speculative_attention_mode=mode,
            ),
        ),
        patch.object(registry, "resolved_view", side_effect=lambda args: args),
        patch.object(
            registry,
            "attention_backends_of",
            return_value=(prefill, decode),
        ),
    ):
        registry._check_flashinfer_mla_dcp_target_verify(runner)


class TestFlashInferMlaDcpTargetVerify(CustomTestCase):
    def test_flashinfer_mla_dcp_speculative_is_refused(self):
        # The reported combination: single flashinfer backend, either mode.
        for mode in ("prefill", "decode"):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(
                    ValueError, "FlashInfer MLA does not support"
                ):
                    _check_flashinfer(mode=mode)

    def test_hybrid_verifying_on_another_backend_is_allowed(self):
        # FlashInfer only on the non-verify side: DCP decode and plain
        # prefill both work, so these must not be rejected.
        _check_flashinfer(prefill="flashinfer", decode="cutedsl_mla", mode="decode")
        _check_flashinfer(prefill="cutedsl_mla", decode="flashinfer", mode="prefill")

    def test_hybrid_verifying_on_flashinfer_is_refused(self):
        with self.assertRaisesRegex(ValueError, "FlashInfer MLA does not support"):
            _check_flashinfer(
                prefill="flashinfer", decode="cutedsl_mla", mode="prefill"
            )
        with self.assertRaisesRegex(ValueError, "FlashInfer MLA does not support"):
            _check_flashinfer(prefill="cutedsl_mla", decode="flashinfer", mode="decode")

    def test_unstamped_runner_falls_back_to_configured_pair(self):
        with self.assertRaisesRegex(ValueError, "FlashInfer MLA does not support"):
            _check_flashinfer(stamped=False)
        _check_flashinfer(
            prefill="flashinfer", decode="cutedsl_mla", mode="decode", stamped=False
        )

    def test_only_mla_dcp_speculative_target_runs_are_checked(self):
        _check_flashinfer(dcp=False)
        _check_flashinfer(algorithm=None)
        _check_flashinfer(use_mla=False)
        _check_flashinfer(is_draft_worker=True)


if __name__ == "__main__":
    unittest.main()
