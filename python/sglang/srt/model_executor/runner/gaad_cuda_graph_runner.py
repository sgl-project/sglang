"""Capture ordinary decode alongside GaaD target verification."""

from __future__ import annotations

from copy import copy

from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
    FullCudaGraphBackend,
)
from sglang.srt.runtime_context import get_exec, get_parallel


class GaaDCudaGraphRunner(DecodeCudaGraphRunner):
    """Give one-token decode its own graph keys and attention metadata."""

    _decode_view = None

    def _supports_decode_graph(self) -> bool:
        model = self.model_runner
        return (
            isinstance(self.backend, FullCudaGraphBackend)
            and model.device == "cuda"
            and model.decode_attention_backend_str == "triton"
            and model.prefill_attention_backend_str == "triton"
            and not get_exec().deterministic.enable_deterministic_inference
            and not model.use_mla_backend
            and not model.is_hybrid_swa
            and not self.is_encoder_decoder
            and mambaish_config(model.model_config) is None
            and get_parallel().tp_size == 1
            and self.pp_size == 1
            and model.lora_manager is None
            and model.hisparse_coordinator is None
            and not self.enable_two_batch_overlap
            and not self.enable_torch_compile
            and self.attention_graph_variants is None
            and self._metadata_glue is None
            and self._verify_logits_processor is None
            and not self.ragged_verify_mode
        )

    def _capture_one_stream(self) -> None:
        self._decode_view = None
        super()._capture_one_stream()
        if not self._supports_decode_graph():
            return

        # Keep the configured buckets up to 64. The view shares the graph
        # pool and static storage, but keeps its own capture and replay sizes.
        sizes = [bs for bs in self.capture_bs if bs <= 64]
        if not sizes:
            return
        view = copy(self)
        view.capture_bs = sizes
        view.max_bs = sizes[-1]
        view.captured_req_width = 1
        view.capture_forward_mode = ForwardMode.DECODE
        DecodeCudaGraphRunner._capture_one_stream(view)
        self._decode_view = view

    def _make_graph_key(self, size, variant_label=None, attention_variant=None):
        if self.capture_forward_mode.is_decode():
            attention_variant = "gaad_decode"
        return super()._make_graph_key(size, variant_label, attention_variant)

    def get_spec_info(self, num_tokens, ragged_verify_layout=None):
        if self.capture_forward_mode.is_decode():
            return None
        return super().get_spec_info(num_tokens, ragged_verify_layout)

    def has_decode_bucket(self, bs: int) -> bool:
        view = self._decode_view
        if view is None:
            return False
        return bs in view.capture_bs if self.disable_padding else bs <= view.max_bs

    def _runner_for(self, batch):
        if (
            batch.forward_mode.is_decode()
            and batch.spec_info is None
            and self.has_decode_bucket(batch.batch_size)
        ):
            return self._decode_view
        return self

    def can_run_graph(self, forward_batch):
        return DecodeCudaGraphRunner.can_run_graph(
            self._runner_for(forward_batch), forward_batch
        )

    def execute(self, forward_batch, pp_proxy_tensors=None):
        return DecodeCudaGraphRunner.execute(
            self._runner_for(forward_batch), forward_batch, pp_proxy_tensors
        )
