"""FlashInfer KDA decode/verify must refuse state views it cannot address.

FlashInfer's ``recurrent_kda`` computes state offsets as ``slot * stride(0)`` in
32 bits. Under unified memory every KDA state view is a strided view over one
arena whose slot stride is the whole multi-layer entry, so a large arena spans
more than 2**31 elements and small decode batches fault with an illegal memory
access. ``KDAAttnBackend`` must reject such a pool when it selects FlashInfer,
and keep selecting FlashInfer for a pool it can address.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    MambaAttnBackendBase,
)
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.layers.attention.linear.kernels.kda_flashinfer import (
    FlashInferKDAKernel,
)
from sglang.srt.layers.attention.linear.kernels.kda_triton import TritonKDAKernel
from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
from sglang.srt.mem_cache.kv.decl import TensorPartDecl
from sglang.srt.mem_cache.kv.layout.parts import TensorEntryLayout
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_KDA = "sglang.srt.layers.attention.linear.kda_backend"
# Kimi-Linear-shaped KDA state: per layer a [HV, V, K] fp32 recurrent state and
# a [kernel - 1, conv_dim] conv state.
_LAYERS, _HV, _DIM, _CONV = 27, 32, 128, (3, 12288)
_DRAFT_TOKENS = 4


class _FlashInferKDAKernel:
    """Stands in for the SM100-only FlashInfer kernel."""


def _arena_state(slots: int, device: str) -> MambaPool.SpeculativeState:
    """KDA state as the unified-memory pool lays it out: per-layer views over one
    arena whose slot stride is the whole entry of every layer."""
    layers = tuple(range(_LAYERS))
    layout = TensorEntryLayout(
        (
            TensorPartDecl(
                name="conv.0", shape=_CONV, dtype=torch.bfloat16, layer_ids=layers
            ),
            TensorPartDecl(
                name="temporal",
                shape=(_HV, _DIM, _DIM),
                dtype=torch.float32,
                layer_ids=layers,
            ),
        )
    )
    raw = torch.empty(slots * layout.entry_bytes, dtype=torch.uint8, device=device)
    views = layout.views(raw, slots)
    return MambaPool.SpeculativeState(
        conv=[views["conv.0"]],
        temporal=views["temporal"],
        intermediate_ssm=torch.empty(
            _LAYERS, 4, _DRAFT_TOKENS, _HV, _DIM, _DIM, device=device
        ),
        intermediate_conv_window=[],
    )


def _build_backend(mamba_cache, *, verify=LinearAttnKernelBackend.FLASHINFER):
    def base_init(self, model_runner):
        self.state_pool = SimpleNamespace(mamba_cache=mamba_cache)
        self.req_to_token_pool = SimpleNamespace(size=3)

    backends = SimpleNamespace(
        decode=LinearAttnKernelBackend.FLASHINFER,
        prefill=LinearAttnKernelBackend.TRITON,
        verify=verify,
    )
    spec = SimpleNamespace(speculative_eagle_topk=1, speculative_algorithm=None)
    with (
        patch.object(MambaAttnBackendBase, "__init__", base_init),
        patch(f"{_KDA}.bound_linear_attn_backends", return_value=backends),
        patch(f"{_KDA}.get_spec", return_value=spec),
        patch(f"{_KDA}.is_cuda", return_value=True),
        patch(f"{_KDA}.build_verify_intermediate_state_indices"),
        patch(f"{_KDA}.FlashInferKDAKernel", _FlashInferKDAKernel),
    ):
        return KDAAttnBackend(SimpleNamespace(device="cpu"))


class TestKDAFlashInferStateOffsets(CustomTestCase):
    def test_large_arena_view_is_rejected(self):
        # About 14.5M fp32 elements per slot entry, so slot 148 is past 2**31
        # elements from the temporal view's base. Meta tensors need no memory.
        mamba_cache = _arena_state(slots=300, device="meta")
        view = mamba_cache.temporal[0]
        span = 1 + sum((n - 1) * s for n, s in zip(view.shape, view.stride()))
        self.assertGreaterEqual(span, 2**31)
        with self.assertRaisesRegex(ValueError, "32-bit offsets") as ctx:
            _build_backend(mamba_cache)
        self.assertIn(str(span), str(ctx.exception))
        self.assertIn("--linear-attn-backend", str(ctx.exception))

    def test_small_arena_view_selects_flashinfer(self):
        backend = _build_backend(_arena_state(slots=2, device="meta"))
        dispatcher = backend.kernel_dispatcher
        self.assertIsInstance(dispatcher.decode_kernel, _FlashInferKDAKernel)
        self.assertIsInstance(dispatcher.verify_kernel, _FlashInferKDAKernel)

    def test_stage_without_kda_layers_selects_flashinfer(self):
        # A pipeline stage holding only full-attention layers still builds the
        # KDA backend, with an empty layer axis in its state views.
        mamba_cache = MambaPool.SpeculativeState(
            conv=[torch.empty(0, 2, *_CONV, device="meta")],
            temporal=torch.empty(0, 2, _HV, _DIM, _DIM, device="meta"),
            intermediate_ssm=torch.empty(
                0, 2, _DRAFT_TOKENS, _HV, _DIM, _DIM, device="meta"
            ),
            intermediate_conv_window=[],
        )
        backend = _build_backend(mamba_cache)
        self.assertIsInstance(
            backend.kernel_dispatcher.decode_kernel, _FlashInferKDAKernel
        )

    def test_replayssm_pool_rejects_flashinfer_verify_but_allows_triton_verify(self):
        mamba_cache = MambaPool.SpeculativeState(
            conv=[torch.empty(1, 2, *_CONV, device="meta")],
            temporal=torch.empty(1, 2, _HV, _DIM, _DIM, device="meta"),
            intermediate_ssm=None,
            intermediate_conv_window=[],
            replayssm_rawv=torch.empty(1, 2, _HV, _DRAFT_TOKENS, _DIM, device="meta"),
        )
        with self.assertRaisesRegex(ValueError, "ReplaySSM"):
            _build_backend(mamba_cache, verify=LinearAttnKernelBackend.FLASHINFER)

        backend = _build_backend(mamba_cache, verify=LinearAttnKernelBackend.TRITON)
        self.assertIsInstance(
            backend.kernel_dispatcher.decode_kernel, _FlashInferKDAKernel
        )
        self.assertIsInstance(backend.kernel_dispatcher.verify_kernel, TritonKDAKernel)

    def test_flashinfer_target_verify_rejects_replayssm_and_none_scratch(self):
        kernel = object.__new__(FlashInferKDAKernel)
        kernel._gate_cache = {}
        kernel._verify_idx_cache = {}
        heads, dim, steps = 2, 16, 4
        common = dict(
            A_log=torch.zeros(1, 1, heads, 1),
            dt_bias=torch.zeros(heads * dim),
            q=torch.zeros(1, steps, heads, dim, dtype=torch.bfloat16),
            k=torch.zeros(1, steps, heads, dim, dtype=torch.bfloat16),
            v=torch.zeros(1, steps, heads, dim, dtype=torch.bfloat16),
            a=torch.zeros(1, steps, heads, dim, dtype=torch.bfloat16),
            b=torch.zeros(1, steps, heads, dtype=torch.bfloat16),
            ssm_states=torch.zeros(2, heads, dim, dim, dtype=torch.bfloat16),
            cache_indices=torch.tensor([0], dtype=torch.int32),
            query_start_loc=torch.tensor([0, steps], dtype=torch.int32),
            intermediate_state_indices=torch.tensor([0], dtype=torch.int32),
            cache_steps=steps,
            retrieve_parent_token=None,
        )
        with self.assertRaisesRegex(NotImplementedError, "ReplaySSM"):
            kernel.target_verify(
                **common, intermediate_states_buffer=None, cache_ring=True
            )
        with self.assertRaisesRegex(NotImplementedError, "ReplaySSM"):
            kernel.target_verify(
                **common,
                intermediate_states_buffer=torch.zeros(2, steps, heads, dim, dim),
                cache_ring=True,
            )
        with self.assertRaisesRegex(ValueError, "intermediate_states_buffer"):
            kernel.target_verify(
                **common, intermediate_states_buffer=None, cache_ring=False
            )


if __name__ == "__main__":
    unittest.main()
