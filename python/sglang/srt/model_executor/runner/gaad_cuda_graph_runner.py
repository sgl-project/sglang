"""Capture GaaD's single-token decode and short verification chains."""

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
    """Replay exactly the query width supplied by the grammar worker."""

    gaad_causal_verify = False

    def _supports_short_graphs(self) -> bool:
        model = self.model_runner
        return (
            isinstance(self.backend, FullCudaGraphBackend)
            and model.device == "cuda"
            and model.decode_attention_backend_str == "triton"
            and model.prefill_attention_backend_str == "triton"
            # Deterministic Triton builds uniform KV indices from max_extend_len.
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
        )

    def _capture_one_stream(self) -> None:
        # Allocate at the original maximum width once. Capture smaller shapes
        # in the same graph pool and reuse Triton's static metadata storage.
        self.gaad_causal_verify = self._supports_short_graphs()
        super()._capture_one_stream()
        self._short_graphs = {}
        if not self.gaad_causal_verify:
            return

        # At most 7 extra widths x 6 batch buckets, even with a large draft
        # budget. Leave the user's full-width capture grid unchanged.
        sizes = [bs for bs in self.capture_bs if bs in (1, 2, 4, 8, 16, 32)]
        if not sizes:
            return
        for width in range(min(self.captured_req_width - 1, 7), 0, -1):
            # Only the scalar shape and replay bookkeeping differ. All views
            # share the backend, static tensors and a single cleanup owner.
            view = copy(self)
            view.capture_bs = sizes
            view.max_bs = sizes[-1]
            view.captured_req_width = width
            if width == 1:
                view.capture_forward_mode = ForwardMode.DECODE
            DecodeCudaGraphRunner._capture_one_stream(view)
            self._short_graphs[width] = view

    def _make_graph_key(self, size, variant_label=None, attention_variant=None):
        if self.captured_req_width != self.speculative_num_draft_tokens:
            attention_variant = f"gaad_{self.captured_req_width}"
        return super()._make_graph_key(size, variant_label, attention_variant)

    def get_spec_info(self, num_tokens, ragged_verify_layout=None):
        # A one-token fallback reads the committed KV prefix including the
        # root. A verify graph would instead treat it as a new draft token.
        if self.capture_forward_mode.is_decode():
            return None
        info = super().get_spec_info(num_tokens, ragged_verify_layout)
        if self.gaad_causal_verify:
            info.custom_mask = None
            info.gaad_packed_verify = True
        return info

    def _runner_for(self, forward_batch):
        info = forward_batch.spec_info
        if forward_batch.forward_mode.is_decode() and info is None:
            return self._short_graphs.get(1, self)
        if forward_batch.forward_mode.is_target_verify() and info is not None:
            width = info.num_tokens_per_req
            if width > 1:
                return self._short_graphs.get(width, self)
        return self

    def can_run_graph(self, forward_batch):
        return DecodeCudaGraphRunner.can_run_graph(
            self._runner_for(forward_batch), forward_batch
        )

    def execute(self, forward_batch, pp_proxy_tensors=None):
        return DecodeCudaGraphRunner.execute(
            self._runner_for(forward_batch), forward_batch, pp_proxy_tensors
        )
