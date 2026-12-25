import logging
from typing import Optional

from sglang.srt.configs.model_config import get_dsa_index_kpool, is_deepseek_dsa
from sglang.srt.layers.attention.qsa.config import QSAProfile
from sglang.srt.runtime_context import attention_backends, get_spec
from sglang.srt.utils.device import (
    is_hip,
    is_musa,
    is_npu,
    is_sail,
)

logger = logging.getLogger(__name__)


def _assert_draft_needs_no_conv_sidecar(draft_model_runner) -> None:
    """Refuse a multi-step draft decode backend for a draft with conv layers."""
    from sglang.srt.configs.inkling import InklingMMConfig, InklingModelConfig

    if isinstance(
        draft_model_runner.model_config.hf_config,
        (InklingModelConfig, InklingMMConfig),
    ):
        raise NotImplementedError(
            "Inkling's draft model runs its own short convs, which need the "
            "conv-state sidecar the multi-step draft decode backend cannot carry. "
            "Use --enable-multi-layer-eagle."
        )


class DraftBackendFactory:
    def __init__(
        self,
        draft_model_runner,
        topk: int,
        speculative_num_steps: int,
        seed_dsa_topk_from_draft_extend: bool = False,
        qsa_profile: Optional[QSAProfile] = None,
    ):
        self.draft_model_runner = draft_model_runner
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.seed_dsa_topk_from_draft_extend = seed_dsa_topk_from_draft_extend
        self.qsa_profile = qsa_profile
        # The draft runner's own backend, not the process-wide config.
        self.draft_attn_backend = draft_model_runner.draft_attention_backend

    def _create_backend(
        self,
        backend_name: str,
        backend_map: dict,
        error_template: str,
        stamps_children: bool = False,
    ):
        # The split pair with the base-backend fallback already applied.
        prefill_backend, decode_backend = attention_backends()
        configured = (
            decode_backend
            if backend_name == "decode_attention_backend"
            else prefill_backend
        )
        backend_type = self.draft_attn_backend or configured

        if backend_type not in backend_map:
            raise ValueError(error_template.format(backend_type=backend_type))

        stamp, backend = backend_map[backend_type]()
        if backend is not None:
            if stamps_children:
                from sglang.srt.layers.attention.attention_registry import (
                    attn_backend_wrapper_for_draft_decode,
                )

                backend = attn_backend_wrapper_for_draft_decode(
                    self.draft_model_runner, backend
                )
            backend.prefill_attention_backend_str = stamp
            backend.decode_attention_backend_str = stamp
            if stamps_children:
                for child in backend.attn_backends:
                    child.prefill_attention_backend_str = stamp
                    child.decode_attention_backend_str = stamp
        return backend

    def create_decode_backend(self):
        # No multi-step draft backend for steps=0 (nospec) or steps=1.
        if self.speculative_num_steps <= 1:
            return None

        if self.qsa_profile is not None:
            return self._create_qwen_qsa_decode_backend()

        # Returns a per-step CONTAINER, not an AttentionBackend, so
        # attn_backend_wrapper_for_draft_extend cannot give it a conv sidecar.
        _assert_draft_needs_no_conv_sidecar(self.draft_model_runner)

        backend_map = {
            "mlu": self._create_mlu_decode_backend,
            "flashinfer": self._create_flashinfer_decode_backend,
            "triton": self._create_triton_decode_backend,
            "intel_amx": self._create_intel_amx_decode_backend,
            "intel_xpu": self._create_intel_xpu_decode_backend,
            "aiter": self._create_aiter_decode_backend,
            "fa3": self._create_fa3_decode_backend,
            "flashmla": self._create_flashmla_decode_backend,
            "trtllm_mha": self._create_trtllm_mha_decode_backend,
            "trtllm_mla": self._create_trtllm_mla_decode_backend,
            "cutedsl_mla": self._create_cutedsl_mla_decode_backend,
            "dsa": self._create_dsa_decode_backend,
            "sparse_mqa": self._create_sparse_mqa_decode_backend,
            "ascend": self._create_ascend_decode_backend,
            "fa4": self._create_fa4_decode_backend,
            "dsv4": self._create_dsv4_decode_backend,
            "ernie55": self._create_ernie55_decode_backend,
        }

        return self._create_backend(
            "decode_attention_backend",
            backend_map,
            "EAGLE is not supported in decode attention backend {backend_type}",
            stamps_children=True,
        )

    def create_draft_extend_backend(self):
        if self.qsa_profile is not None:
            return self._create_qwen_qsa_draft_extend_backend()

        backend_map = {
            "mlu": self._create_mlu_prefill_backend,
            "flashinfer": self._create_flashinfer_prefill_backend,
            "triton": self._create_triton_prefill_backend,
            "intel_amx": self._create_intel_amx_prefill_backend,
            "intel_xpu": self._create_intel_xpu_prefill_backend,
            "aiter": self._create_aiter_prefill_backend,
            "fa3": self._create_fa3_prefill_backend,
            "flashmla": self._create_flashmla_prefill_backend,
            "trtllm_mha": self._create_trtllm_mha_prefill_backend,
            "trtllm_mla": self._create_trtllm_mla_prefill_backend,
            # cute-dsl MLA only supports decode; draft-extend falls back to trtllm-gen.
            "cutedsl_mla": self._create_trtllm_mla_prefill_backend,
            "dsa": self._create_dsa_prefill_backend,
            "sparse_mqa": self._create_sparse_mqa_draft_extend_backend,
            "ascend": self._create_ascend_prefill_backend,
            "fa4": self._create_fa4_prefill_backend,
            "dsv4": self._create_dsv4_prefill_backend,
            "ernie55": self._create_ernie55_prefill_backend,
        }
        backend_name = (
            "decode_attention_backend"
            if get_spec().speculative_attention_mode == "decode"
            else "prefill_attention_backend"
        )
        backend = self._create_backend(
            backend_name,
            backend_map,
            "EAGLE is not supported in attention backend {backend_type}",
        )
        # A draft with conv layers of its own (Inkling) needs its sidecar here too.
        from sglang.srt.layers.attention.attention_registry import (
            attn_backend_wrapper_for_draft_extend,
        )

        wrapped = attn_backend_wrapper_for_draft_extend(
            self.draft_model_runner, backend
        )
        if wrapped is not backend and wrapped is not None and backend is not None:
            wrapped.prefill_attention_backend_str = (
                backend.prefill_attention_backend_str
            )
            wrapped.decode_attention_backend_str = backend.decode_attention_backend_str
        return wrapped

    def _create_mlu_decode_backend(self):
        from sglang.srt.hardware_backend.mlu.attention.multi_step_backend import (
            MLUMultiStepDraftBackend,
        )

        return "mlu", MLUMultiStepDraftBackend(
            self.draft_model_runner, self.topk, self.speculative_num_steps
        )

    def _create_mlu_prefill_backend(self):
        from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS

        return ("mlu", ATTENTION_BACKENDS["mlu"](self.draft_model_runner))

    def _create_sparse_mqa_draft_extend_backend(self):
        from sglang.srt.layers.attention.sparse_mqa_backend import (
            SparseMqaAttnBackend,
        )

        # The draft is full-attention only: give it a sparse MQA backend of its
        # own instead of the hybrid wrapper whose linear side has no draft layers.
        return "sparse_mqa", SparseMqaAttnBackend(self.draft_model_runner)

    def _create_sparse_mqa_decode_backend(self):
        from sglang.srt.layers.attention.sparse_mqa_backend import (
            SparseMqaMultiStepDraftBackend,
        )

        return "sparse_mqa", SparseMqaMultiStepDraftBackend(
            self.draft_model_runner, self.topk, self.speculative_num_steps
        )

    @staticmethod
    def _stamp_qsa(backend) -> None:
        backend.prefill_attention_backend_str = "qsa"
        backend.decode_attention_backend_str = "qsa"

    def _create_qwen_qsa_draft_extend_backend(self):
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            QwenSparseAttnBackend,
        )

        # The draft is full-attention only: give it a QSA backend of its own
        # instead of the hybrid wrapper whose linear side has no draft layers.
        backend = QwenSparseAttnBackend(self.draft_model_runner)
        self._stamp_qsa(backend)
        return backend

    def _create_qwen_qsa_decode_backend(self):
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            QwenSparseMultiStepDraftBackend,
        )

        backend = QwenSparseMultiStepDraftBackend(
            self.draft_model_runner, self.topk, self.speculative_num_steps
        )
        self._stamp_qsa(backend)
        for child in backend.attn_backends:
            self._stamp_qsa(child)
        return backend

    def _create_dsa_decode_backend(self):
        if is_sail():
            from sglang.srt.hardware_backend.sail.attention.dsa_backend import (
                SailDeepseekSparseAttnMultiStepBackend as DeepseekSparseAttnMultiStepBackend,
            )
        else:
            from sglang.srt.layers.attention.dsa_backend import (
                DeepseekSparseAttnMultiStepBackend,
            )

        return (
            "dsa",
            DeepseekSparseAttnMultiStepBackend(
                self.draft_model_runner,
                self.topk,
                self.speculative_num_steps,
                seed_dsa_topk_from_draft_extend=self.seed_dsa_topk_from_draft_extend,
            ),
        )

    def _create_dsa_prefill_backend(self):
        if is_sail():
            from sglang.srt.hardware_backend.sail.attention.dsa_backend import (
                SailDeepseekSparseAttnBackend as DeepseekSparseAttnBackend,
            )
        else:
            from sglang.srt.layers.attention.dsa_backend import (
                DeepseekSparseAttnBackend,
            )

        return (
            "dsa",
            DeepseekSparseAttnBackend(
                self.draft_model_runner,
                skip_prefill=False,
                seed_dsa_topk_from_draft_extend=self.seed_dsa_topk_from_draft_extend,
            ),
        )

    def _create_flashinfer_decode_backend(self):
        if not self.draft_model_runner.use_mla_backend:
            from sglang.srt.layers.attention.flashinfer_backend import (
                FlashInferMultiStepDraftBackend,
            )

            return (
                "flashinfer",
                FlashInferMultiStepDraftBackend(
                    self.draft_model_runner, self.topk, self.speculative_num_steps
                ),
            )
        else:
            from sglang.srt.layers.attention.flashinfer_mla_backend import (
                FlashInferMLAMultiStepDraftBackend,
            )

            return (
                "flashinfer",
                FlashInferMLAMultiStepDraftBackend(
                    self.draft_model_runner, self.topk, self.speculative_num_steps
                ),
            )

    def _create_triton_decode_backend(self):
        from sglang.srt.layers.attention.triton_backend import (
            TritonMultiStepDraftBackend,
        )

        return (
            "triton",
            TritonMultiStepDraftBackend(
                self.draft_model_runner, self.topk, self.speculative_num_steps
            ),
        )

    def _create_intel_amx_decode_backend(self):
        from sglang.srt.layers.attention.intel_amx_backend import (
            IntelAMXMultiStepDraftBackend,
        )

        return (
            "intel_amx",
            IntelAMXMultiStepDraftBackend(
                self.draft_model_runner, self.topk, self.speculative_num_steps
            ),
        )

    def _create_intel_xpu_decode_backend(self):
        from sglang.srt.layers.attention.xpu_backend import XPUMultiStepDraftBackend

        return (
            "intel_xpu",
            XPUMultiStepDraftBackend(
                self.draft_model_runner, self.topk, self.speculative_num_steps
            ),
        )

    def _create_aiter_decode_backend(self):
        from sglang.srt.layers.attention.aiter_backend import AiterMultiStepDraftBackend

        return (
            "aiter",
            AiterMultiStepDraftBackend(
                self.draft_model_runner, self.topk, self.speculative_num_steps
            ),
        )

    def _create_fa_decode_backend(self, fa_impl_ver: int = 3):
        if is_musa():
            from sglang.srt.hardware_backend.musa.attention.flashattention_backend import (
                MusaFlashAttentionMultiStepBackend as FlashAttentionMultiStepBackend,
            )
        elif is_sail():
            from sglang.srt.hardware_backend.sail.attention.flashattention_backend import (
                SailFlashAttentionMultiStepBackend as FlashAttentionMultiStepBackend,
            )
        else:
            from sglang.srt.layers.attention.flashattention_backend import (
                FlashAttentionMultiStepBackend,
            )

        return (
            f"fa{fa_impl_ver}",
            FlashAttentionMultiStepBackend(
                self.draft_model_runner,
                self.topk,
                self.speculative_num_steps,
                fa_impl_ver=fa_impl_ver,
            ),
        )

    def _create_fa3_decode_backend(self):
        return self._create_fa_decode_backend(fa_impl_ver=3)

    def _create_fa4_decode_backend(self):
        return self._create_fa_decode_backend(fa_impl_ver=4)

    def _create_flashmla_decode_backend(self):
        if is_sail():
            from sglang.srt.hardware_backend.sail.attention.flashmla_backend import (
                SailFlashMLAMultiStepDraftBackend as FlashMLAMultiStepDraftBackend,
            )
        else:
            from sglang.srt.layers.attention.flashmla_backend import (
                FlashMLAMultiStepDraftBackend,
            )

        return (
            "flashmla",
            FlashMLAMultiStepDraftBackend(
                self.draft_model_runner, self.topk, self.speculative_num_steps
            ),
        )

    def _create_trtllm_mha_decode_backend(self):
        from sglang.srt.layers.attention.trtllm_mha_backend import (
            TRTLLMHAAttnMultiStepDraftBackend,
        )

        return (
            "trtllm_mha",
            TRTLLMHAAttnMultiStepDraftBackend(
                self.draft_model_runner, self.topk, self.speculative_num_steps
            ),
        )

    def _create_trtllm_mla_decode_backend(self, backend: str = "trtllm-gen"):
        if not self.draft_model_runner.use_mla_backend:
            raise ValueError(
                "trtllm_mla backend requires MLA model (use_mla_backend=True)."
            )

        from sglang.srt.layers.attention.trtllm_mla_backend import (
            TRTLLMMLAMultiStepDraftBackend,
        )

        return (
            "trtllm_mla",
            TRTLLMMLAMultiStepDraftBackend(
                self.draft_model_runner,
                self.topk,
                self.speculative_num_steps,
                backend=backend,
            ),
        )

    def _create_cutedsl_mla_decode_backend(self):
        if not self.draft_model_runner.use_mla_backend:
            raise ValueError(
                "cutedsl_mla backend requires MLA model (use_mla_backend=True)."
            )

        from sglang.srt.layers.attention.cutedsl_mla_backend import (
            CuteDslMLAMultiStepDraftBackend,
        )

        return (
            "cutedsl_mla",
            CuteDslMLAMultiStepDraftBackend(
                self.draft_model_runner, self.topk, self.speculative_num_steps
            ),
        )

    def _create_ascend_decode_backend(self):
        config = self.draft_model_runner.model_config.hf_config
        if is_deepseek_dsa(config) and get_dsa_index_kpool(config) > 1:
            from sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend import (
                AscendDSAAttnMultiStepDraftBackend as backend_cls,
            )
        else:
            from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
                AscendAttnMultiStepDraftBackend as backend_cls,
            )

        return (
            "ascend",
            backend_cls(self.draft_model_runner, self.topk, self.speculative_num_steps),
        )

    def _create_dsv4_decode_backend(self):
        # Decode here is the EAGLE multi-step draft decode path.
        if is_npu():
            from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
                DeepseekV4AscendMultiStepDraftBackend,
            )

            return (
                "dsv4",
                DeepseekV4AscendMultiStepDraftBackend(
                    self.draft_model_runner, self.topk, self.speculative_num_steps
                ),
            )
        elif is_hip():
            from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import (
                DeepseekV4MultiStepBackend,
            )
        else:
            from sglang.srt.layers.attention.deepseek_v4_trtllm_backend import (
                create_deepseek_v4_multistep_backend as DeepseekV4MultiStepBackend,
            )

        return (
            "dsv4",
            DeepseekV4MultiStepBackend(
                self.draft_model_runner, self.topk, self.speculative_num_steps
            ),
        )

    def _create_ernie55_decode_backend(self):
        from sglang.srt.layers.attention.ernie55_backend import (
            Ernie5_5MultiStepBackend,
        )

        return "ernie55", Ernie5_5MultiStepBackend(
            self.draft_model_runner, self.topk, self.speculative_num_steps
        )

    def _create_ernie55_prefill_backend(self):
        from sglang.srt.layers.attention.ernie55_backend import Ernie5_5AttnBackend

        return "ernie55", Ernie5_5AttnBackend(
            self.draft_model_runner, skip_prefill=False
        )

    def _create_flashinfer_prefill_backend(self):
        if not self.draft_model_runner.use_mla_backend:
            from sglang.srt.layers.attention.flashinfer_backend import (
                FlashInferAttnBackend,
            )

            return (
                "flashinfer",
                FlashInferAttnBackend(self.draft_model_runner, skip_prefill=False),
            )
        else:
            from sglang.srt.layers.attention.flashinfer_mla_backend import (
                FlashInferMLAAttnBackend,
            )

            return (
                "flashinfer",
                FlashInferMLAAttnBackend(self.draft_model_runner, skip_prefill=False),
            )

    def _create_triton_prefill_backend(self):
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

        return (
            "triton",
            TritonAttnBackend(self.draft_model_runner, skip_prefill=False),
        )

    def _create_intel_amx_prefill_backend(self):
        from sglang.srt.layers.attention.intel_amx_backend import IntelAMXAttnBackend

        return ("intel_amx", IntelAMXAttnBackend(self.draft_model_runner))

    def _create_intel_xpu_prefill_backend(self):
        from sglang.srt.layers.attention.xpu_backend import XPUAttentionBackend

        return (
            "intel_xpu",
            XPUAttentionBackend(self.draft_model_runner, skip_prefill=False),
        )

    def _create_aiter_prefill_backend(self):
        from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend

        return ("aiter", AiterAttnBackend(self.draft_model_runner, skip_prefill=False))

    def _create_fa_prefill_backend(self, fa_impl_ver: int = 3):
        if is_musa():
            from sglang.srt.hardware_backend.musa.attention.flashattention_backend import (
                MusaFlashAttentionBackend as FlashAttentionBackend,
            )
        elif is_sail():
            from sglang.srt.hardware_backend.sail.attention.flashattention_backend import (
                SailFlashAttentionBackend as FlashAttentionBackend,
            )
        else:
            from sglang.srt.layers.attention.flashattention_backend import (
                FlashAttentionBackend,
            )
        return (
            f"fa{fa_impl_ver}",
            FlashAttentionBackend(
                self.draft_model_runner, skip_prefill=False, fa_impl_ver=fa_impl_ver
            ),
        )

    def _create_fa3_prefill_backend(self):
        return self._create_fa_prefill_backend(fa_impl_ver=3)

    def _create_fa4_prefill_backend(self):
        return self._create_fa_prefill_backend(fa_impl_ver=4)

    def _create_trtllm_mha_prefill_backend(self):
        from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend

        return (
            "trtllm_mha",
            TRTLLMHAAttnBackend(self.draft_model_runner, skip_prefill=False),
        )

    def _create_trtllm_mla_prefill_backend(self):
        if not self.draft_model_runner.use_mla_backend:
            raise ValueError(
                "trtllm_mla backend requires MLA model (use_mla_backend=True)."
            )

        from sglang.srt.layers.attention.trtllm_mla_backend import TRTLLMMLABackend

        return (
            "trtllm_mla",
            TRTLLMMLABackend(self.draft_model_runner, skip_prefill=False),
        )

    def _create_ascend_prefill_backend(self):
        from sglang.srt.layers.attention.attention_registry import (
            ATTENTION_BACKENDS,
        )

        # Reuse the registered factory to select KPool metadata for draft extend.
        return ("ascend", ATTENTION_BACKENDS["ascend"](self.draft_model_runner))

    def _create_flashmla_prefill_backend(self):
        if is_sail():
            logger.warning(
                "FlashMLA draft-extend backend construction is not supported on SAIL; "
                "retaining the draft runner's existing attention backend."
            )
            return None, None

        from sglang.srt.layers.attention.flashmla_backend import FlashMLABackend

        return (
            "flashmla",
            FlashMLABackend(self.draft_model_runner, skip_prefill=False),
        )

    def _create_dsv4_prefill_backend(self):
        # On NPU the "dsv4" backend resolves to the Ascend V4 subclass; its
        # draft-extend path uses the registered DSV4 prefill backend.
        if is_npu():
            from sglang.srt.layers.attention.attention_registry import (
                ATTENTION_BACKENDS,
            )

            return ("dsv4", ATTENTION_BACKENDS["dsv4"](self.draft_model_runner))
        elif is_hip():
            from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import (
                DeepseekV4HipRadixBackend,
            )

            return (
                "dsv4",
                DeepseekV4HipRadixBackend(self.draft_model_runner, skip_prefill=False),
            )
        from sglang.srt.layers.attention.deepseek_v4_trtllm_backend import (
            create_deepseek_v4_attn_backend,
        )

        return (
            "dsv4",
            create_deepseek_v4_attn_backend(
                self.draft_model_runner, skip_prefill=False
            ),
        )


def single_layer_draft_extend_last_index(
    forward_batch,
    num_tokens: int,
    *,
    has_aux_capture: bool = False,
):
    """Return ``last_index`` (shape ``[batch_size]``) when a single-layer EAGLE/MTP
    draft model can safely prune post-KV-write extend computation to the last
    token of each sequence, or ``None`` when full-sequence execution is required.
    """
    import torch

    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.layers.layer_boundary import get_attn_tp_context
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
    from sglang.srt.model_executor.runner import get_is_capture_mode
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        is_in_breakable_cuda_graph,
    )
    from sglang.srt.model_executor.runner_utils.prefill_graph import (
        is_in_prefill_graph_scope,
    )
    from sglang.srt.runtime_context import get_forward, get_parallel

    if has_aux_capture:
        return None
    if forward_batch.forward_mode != ForwardMode.EXTEND:
        return None
    if getattr(forward_batch, "attn_cp_metadata", None) is not None:
        return None
    if forward_batch.capture_hidden_mode == CaptureHiddenMode.FULL:
        return None
    if (
        forward_batch.return_logprob
        or forward_batch.token_indices_to_pool
        or forward_batch.multi_item_delimiter_indices
    ):
        return None
    parallel = get_parallel()
    if (
        is_dp_attention_enabled()
        or parallel.pp_size > 1
        or parallel.attn_cp_size > 1
        or parallel.dcp_size > 1
        or get_forward().sp_active
        or get_attn_tp_context().input_scattered
    ):
        return None
    if (
        get_is_capture_mode()
        or is_in_breakable_cuda_graph()
        or is_in_prefill_graph_scope()
        or forward_batch.can_run_dp_prefill_cuda_graph
    ):
        return None
    spec_info = getattr(forward_batch, "spec_info", None)
    if getattr(spec_info, "dsa_seed_topk_capture", None) is not None:
        return None
    extend_seq_lens = forward_batch.extend_seq_lens
    bs = forward_batch.batch_size
    if (
        extend_seq_lens is None
        or bs <= 0
        or bs >= num_tokens
        or extend_seq_lens.shape[0] != bs
    ):
        return None
    stream = forward_batch.residual_stream
    if (
        stream is None
        or stream.pending is not None
        or stream.residual is None
        or stream.residual.shape[0] != num_tokens
    ):
        return None
    return torch.cumsum(extend_seq_lens.to(torch.int64), dim=0) - 1


def prune_residual_stream_to_last_token(forward_batch, last_index) -> None:
    """Slice ``forward_batch.residual_stream.residual`` to ``last_index`` and
    mark ``forward_batch.extend_hidden_states_pruned`` for ``LogitsProcessor``."""
    forward_batch.residual_stream.residual = (
        forward_batch.residual_stream.residual.index_select(0, last_index).contiguous()
    )
    forward_batch.extend_hidden_states_pruned = True
