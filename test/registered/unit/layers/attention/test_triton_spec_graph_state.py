"""Unit tests for Triton speculative CUDA-graph buffer reclamation and sharing."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention.triton_backend import (
    TritonAttnBackend,
    TritonMultiStepDraftBackend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    _disable_decode_graph_buffers,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.draft_utils import DraftBackendFactory
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_model_runner(
    *,
    server_args: ServerArgs,
    max_bs: int = 8,
    max_kv_len: int = 64,
    num_head: int = 4,
    num_kv_head: int = 2,
    head_dim: int = 32,
    v_head_dim: int = 32,
    swa_v_head_dim: int = 32,
    sliding_window_size: int | None = None,
    is_draft_worker: bool = False,
    num_draft_tokens: int = 4,
    spec_algorithm: SpeculativeAlgorithm = SpeculativeAlgorithm.EAGLE,
):
    value_buf = torch.zeros((1, num_kv_head, v_head_dim), dtype=torch.bfloat16)
    return SimpleNamespace(
        server_args=server_args,
        device="cpu",
        gpu_id=0,
        is_draft_worker=is_draft_worker,
        draft_attention_backend="triton",
        spec_algorithm=spec_algorithm,
        sliding_window_size=sliding_window_size,
        page_size=1,
        kv_cache_dtype=torch.bfloat16,
        req_to_token_pool=SimpleNamespace(
            size=max_bs,
            row_width=max_kv_len,
            req_to_token=torch.zeros((max_bs, max_kv_len), dtype=torch.int32),
        ),
        token_to_kv_pool=SimpleNamespace(
            start_layer=0,
            layer_router=SimpleNamespace(
                sub_pool=lambda _name: None,
                sub_pools=lambda: (),
            ),
            get_value_buffer=lambda _layer_id: value_buf,
        ),
        token_to_kv_pool_allocator=None,
        runner_ids=SimpleNamespace(
            is_translating=False,
            window_sub_pools=(),
            window_storage="full",
        ),
        model_config=SimpleNamespace(
            attention_arch=AttentionArch.MHA,
            hf_config=SimpleNamespace(
                architectures=["LlamaForCausalLM"],
                get_text_config=lambda: SimpleNamespace(),
            ),
            linear_attn_registry_result=None,
            is_encoder_decoder=False,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            swa_v_head_dim=swa_v_head_dim,
            get_max_num_attention_heads=lambda: num_head,
            get_num_kv_heads=lambda tp, dcp=1: max(1, num_kv_head // tp),
        ),
        decode_num_tokens_per_req=lambda: num_draft_tokens,
    )


class TestTritonSpecGraphState(CustomTestCase):
    def _publish_context(
        self,
        *,
        speculative_num_steps: int = 3,
        speculative_eagle_topk: int = 1,
        speculative_num_draft_tokens: int = 4,
        enable_deterministic_inference: bool = False,
        triton_attention_num_kv_splits: int = 16,
    ):
        args = ServerArgs(
            model_path="dummy",
            device="cpu",
            speculative_algorithm="EAGLE",
            speculative_num_steps=speculative_num_steps,
            speculative_eagle_topk=speculative_eagle_topk,
            speculative_num_draft_tokens=speculative_num_draft_tokens,
            enable_deterministic_inference=enable_deterministic_inference,
            triton_attention_num_kv_splits=triton_attention_num_kv_splits,
        )
        publish(args, role="test")
        self.addCleanup(reset_context)
        return args

    def test_draft_extend_triton_backend_skips_decode_partials_and_sizes_kv_indices_by_bs(
        self,
    ):
        args = self._publish_context()
        runner = _make_model_runner(
            server_args=args,
            max_bs=8,
            max_kv_len=64,
            v_head_dim=32,
            swa_v_head_dim=16,
            sliding_window_size=12,
            is_draft_worker=True,
        )
        factory = DraftBackendFactory(runner, topk=1, speculative_num_steps=3)
        stamp, backend = factory._create_triton_prefill_backend()

        self.assertEqual(stamp, "triton")
        self.assertIsInstance(backend, TritonAttnBackend)
        self.assertFalse(backend.runs_decode)

        backend.init_cuda_graph_state(max_bs=8, max_num_tokens=32)

        self.assertEqual(backend.cuda_graph_attn_logits.shape[0], 0)
        self.assertEqual(backend.cuda_graph_extra_attn_logits[16].shape[0], 0)
        self.assertEqual(backend.cuda_graph_attn_lse.shape[0], 0)
        self.assertEqual(backend.cuda_graph_lean_Mp.shape[0], 0)
        self.assertEqual(backend.cuda_graph_lean_Lp.shape[0], 0)
        self.assertEqual(backend.cuda_graph_lean_Op.shape[0], 0)
        self.assertEqual(backend.cuda_graph_lean_locks.shape[0], 0)
        # Sized by max_bs (8), not max_num_tokens (32).
        self.assertEqual(backend.cuda_graph_kv_indices.numel(), 8 * 64)
        self.assertEqual(backend.cuda_graph_window_kv_indices["full"].numel(), 8 * 12)

        # TARGET_VERIFY and DRAFT_EXTEND_V2 metadata work with zero decode partials.
        for mode in (ForwardMode.TARGET_VERIFY, ForwardMode.DRAFT_EXTEND_V2):
            meta = backend._build_cuda_graph_forward_metadata(4, mode, None, {})
            self.assertIsNone(meta.attn_logits)
            self.assertIsNone(meta.attn_lse)

        # Capturing DECODE after disabling runs_decode must fail fast.
        with self.assertRaises(AssertionError):
            backend._build_cuda_graph_forward_metadata(4, ForwardMode.DECODE, None, {})

    def test_decode_backend_retains_full_decode_partials(self):
        args = self._publish_context(triton_attention_num_kv_splits=16)
        runner = _make_model_runner(
            server_args=args,
            max_bs=8,
            max_kv_len=64,
            num_head=4,
            v_head_dim=32,
            swa_v_head_dim=16,
            sliding_window_size=12,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            num_draft_tokens=1,
        )
        backend = TritonAttnBackend(runner)
        self.assertTrue(backend.runs_decode)

        backend.init_cuda_graph_state(max_bs=8, max_num_tokens=8)

        self.assertEqual(backend.cuda_graph_attn_logits.shape, (8, 4, 16, 32))
        self.assertEqual(backend.cuda_graph_extra_attn_logits[16].shape, (8, 4, 16, 16))
        self.assertEqual(backend.cuda_graph_attn_lse.shape, (8, 4, 16))
        self.assertGreater(backend.cuda_graph_lean_Mp.shape[0], 0)
        self.assertEqual(backend.cuda_graph_kv_indices.numel(), 8 * 64)

        meta = backend._build_cuda_graph_forward_metadata(
            4, ForwardMode.DECODE, None, {}
        )
        self.assertIs(meta.attn_logits, backend.cuda_graph_attn_logits)
        self.assertIs(meta.attn_lse, backend.cuda_graph_attn_lse)

    def test_multistep_draft_backend_shares_decode_partials_across_steps(self):
        args = self._publish_context(
            speculative_num_steps=4,
            speculative_eagle_topk=2,
            speculative_num_draft_tokens=8,
            triton_attention_num_kv_splits=16,
        )
        runner = _make_model_runner(
            server_args=args,
            max_bs=8,
            max_kv_len=64,
            num_head=4,
            v_head_dim=32,
            swa_v_head_dim=16,
            sliding_window_size=12,
            is_draft_worker=True,
            num_draft_tokens=8,
        )
        multi = TritonMultiStepDraftBackend(runner, topk=2, speculative_num_steps=4)
        self.assertEqual(len(multi.attn_backends), 3)

        multi.init_cuda_graph_state(max_bs=8, max_num_tokens=16)

        step0 = multi.attn_backends[0]
        self.assertEqual(step0.cuda_graph_attn_logits.shape, (16, 4, 16, 32))
        self.assertEqual(step0.cuda_graph_extra_attn_logits[16].shape, (16, 4, 16, 16))
        self.assertEqual(step0.cuda_graph_attn_lse.shape, (16, 4, 16))
        self.assertGreater(step0.cuda_graph_lean_Mp.shape[0], 0)

        for step_idx, step_be in enumerate(multi.attn_backends):
            # Each step retains its own kv_indices row from the multi-step tensor.
            self.assertEqual(
                step_be.cuda_graph_kv_indices.data_ptr(),
                multi.cuda_graph_kv_indices[step_idx].data_ptr(),
            )
            if step_idx > 0:
                self.assertNotEqual(
                    step_be.cuda_graph_kv_indices.data_ptr(),
                    step0.cuda_graph_kv_indices.data_ptr(),
                )
            # All sequential steps share step 0's decode scratch buffers.
            self.assertIs(step_be.cuda_graph_attn_logits, step0.cuda_graph_attn_logits)
            self.assertIs(
                step_be.cuda_graph_extra_attn_logits,
                step0.cuda_graph_extra_attn_logits,
            )
            self.assertIs(step_be.cuda_graph_attn_lse, step0.cuda_graph_attn_lse)
            self.assertIs(step_be.cuda_graph_lean_Mp, step0.cuda_graph_lean_Mp)
            self.assertIs(step_be.cuda_graph_lean_Lp, step0.cuda_graph_lean_Lp)
            self.assertIs(step_be.cuda_graph_lean_Op, step0.cuda_graph_lean_Op)
            self.assertIs(step_be.cuda_graph_lean_locks, step0.cuda_graph_lean_locks)
            self.assertIs(
                step_be.cuda_graph_num_kv_splits, multi.cuda_graph_num_kv_splits
            )

    def test_disable_decode_graph_buffers_reaches_wrapped_triton_backends(self):
        args = self._publish_context()
        runner = _make_model_runner(server_args=args)

        # Direct Triton backend
        direct = TritonAttnBackend(runner)
        self.assertTrue(direct.runs_decode)
        _disable_decode_graph_buffers(direct)
        self.assertFalse(direct.runs_decode)

        # HybridLinearAttnBackend-shaped wrapper (e.g. Qwen3.5 GDN + Triton)
        full = TritonAttnBackend(runner)
        linear = SimpleNamespace()
        hybrid_linear = SimpleNamespace(
            full_attn_backend=full,
            attn_backend_list=[full, linear],
            window_capacity_children=lambda: [full],
        )
        _disable_decode_graph_buffers(hybrid_linear)
        self.assertFalse(full.runs_decode)

        # HybridAttnBackend + TboAttnBackend nested wrappers
        prefill_be = TritonAttnBackend(runner)
        decode_be = TritonAttnBackend(runner)
        hybrid_attn = SimpleNamespace(
            prefill_backend=prefill_be,
            decode_backend=decode_be,
            window_capacity_children=lambda: [prefill_be, decode_be],
        )
        tbo_child = TritonAttnBackend(runner)
        tbo = SimpleNamespace(
            primary=hybrid_attn,
            children=[tbo_child],
            window_capacity_children=lambda: [hybrid_attn, tbo_child],
        )
        _disable_decode_graph_buffers(tbo)
        self.assertFalse(prefill_be.runs_decode)
        self.assertFalse(decode_be.runs_decode)
        self.assertFalse(tbo_child.runs_decode)


if __name__ == "__main__":
    unittest.main()
