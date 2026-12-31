"""Unit tests for Triton speculative CUDA-graph buffer reclamation and sharing."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
from sglang.srt.arg_groups.speculative_hook import (
    _speculative_graph_buffer_bytes_per_req,
)
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention.dots_hybrid_backend import (
    DotsHybridAttnBackend,
    DotsSWAMLAAttnBackend,
)
from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.minimax_sparse.hybrid_backend import (
    MiniMaxHybridAttnBackend,
)
from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
from sglang.srt.layers.attention.triton_backend import (
    TritonAttnBackend,
    TritonMultiStepDraftBackend,
)
from sglang.srt.mem_cache.allocation_sizing import req_to_token_row_width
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
    context_len: int | None = None,
    model_arch: str = "LlamaForCausalLM",
    num_head: int = 4,
    num_kv_head: int = 2,
    head_dim: int = 32,
    v_head_dim: int = 32,
    swa_v_head_dim: int = 32,
    sliding_window_size: int | None = None,
    config_sliding_window_size: int | None = None,
    attention_arch: AttentionArch = AttentionArch.MHA,
    kv_lora_rank: int | None = None,
    is_draft_worker: bool = False,
    num_draft_tokens: int = 4,
    spec_algorithm: SpeculativeAlgorithm = SpeculativeAlgorithm.EAGLE,
):
    buf_v_dim = kv_lora_rank if attention_arch == AttentionArch.MLA else v_head_dim
    value_buf = torch.zeros((1, num_kv_head, buf_v_dim), dtype=torch.bfloat16)
    cfg_window = (
        sliding_window_size
        if config_sliding_window_size is None
        else config_sliding_window_size
    )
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
            attention_arch=attention_arch,
            context_len=max_kv_len if context_len is None else context_len,
            vocab_size=32000,
            hf_config=SimpleNamespace(
                architectures=[model_arch],
                get_text_config=lambda: SimpleNamespace(),
            ),
            linear_attn_registry_result=None,
            is_encoder_decoder=False,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            swa_v_head_dim=swa_v_head_dim,
            sliding_window_size=cfg_window,
            attention_chunk_size=None,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=head_dim,
            qk_rope_head_dim=0,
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

        # Real HybridLinearAttnBackend wrapper (e.g. Qwen3.5 GDN + Triton)
        full = TritonAttnBackend(runner)
        linear = SimpleNamespace(
            needs_cpu_seq_lens=False, supports_retained_recurrent_state=False
        )
        hybrid_linear = HybridLinearAttnBackend(full, linear, [0])
        _disable_decode_graph_buffers(hybrid_linear)
        self.assertFalse(full.runs_decode)

        # Real HybridAttnBackend nested inside real TboAttnBackend
        prefill_be = TritonAttnBackend(runner)
        decode_be = TritonAttnBackend(runner)
        hybrid_attn = HybridAttnBackend(runner, prefill_be, decode_be)
        tbo_child = TritonAttnBackend(runner)
        tbo = TboAttnBackend(hybrid_attn, [tbo_child])
        _disable_decode_graph_buffers(tbo)
        self.assertFalse(prefill_be.runs_decode)
        self.assertFalse(decode_be.runs_decode)
        self.assertFalse(tbo_child.runs_decode)

        # Real MiniMaxHybridAttnBackend and DotsHybridAttnBackend wrappers
        mm_dense = TritonAttnBackend(runner)
        mm_sparse = SimpleNamespace(skips_unused_dense_metadata=lambda: False)
        mm_hybrid = MiniMaxHybridAttnBackend(mm_dense, mm_sparse, [0])
        _disable_decode_graph_buffers(mm_hybrid)
        self.assertFalse(mm_dense.runs_decode)

        dots_inner = TritonAttnBackend(runner)
        dots_hybrid = DotsHybridAttnBackend(
            SimpleNamespace(), DotsSWAMLAAttnBackend(dots_inner)
        )
        _disable_decode_graph_buffers(dots_hybrid)
        self.assertFalse(dots_inner.runs_decode)

    def test_estimator_matches_allocated_triton_graph_bytes(self):
        """Compare _speculative_graph_buffer_bytes_per_req directly against actual
        persistent Triton graph tensor bytes for windowed, heterogeneous, MLA, and TBO."""

        def _tensor_bytes(tensors) -> int:
            seen: set[int] = set()
            total = 0
            for t in tensors:
                if t is None or t.numel() == 0:
                    continue
                storage = t.untyped_storage()
                ptr = storage.data_ptr()
                if ptr in seen:
                    continue
                seen.add(ptr)
                total += storage.nbytes()
            return total

        def _triton_static_bytes(be: TritonAttnBackend) -> int:
            tensors = [
                be.cuda_graph_kv_indices,
                be.cuda_graph_attn_logits,
                be.cuda_graph_attn_lse,
                *be.cuda_graph_extra_attn_logits.values(),
                *be.cuda_graph_window_kv_indices.values(),
                getattr(be._verify_mask, "buffer", None),
            ]
            return _tensor_bytes(tensors)

        def _multistep_static_bytes(multi: TritonMultiStepDraftBackend) -> int:
            tensors = [
                multi.cuda_graph_kv_indices,
                getattr(multi, "cuda_graph_window_kv_indices", None),
            ]
            for step_be in multi.attn_backends:
                tensors.extend(
                    [
                        step_be.cuda_graph_kv_indices,
                        step_be.cuda_graph_attn_logits,
                        step_be.cuda_graph_attn_lse,
                        *step_be.cuda_graph_extra_attn_logits.values(),
                        *step_be.cuda_graph_window_kv_indices.values(),
                    ]
                )
            return _tensor_bytes(tensors)

        cases = (
            # (label, overrides, target_kw, draft_kw, sm_count)
            (
                "windowed_eagle",
                dict(
                    speculative_algorithm="EAGLE",
                    speculative_draft_window_size=64,
                    speculative_num_steps=3,
                    speculative_eagle_topk=1,
                    speculative_num_draft_tokens=4,
                    triton_attention_num_kv_splits=16,
                ),
                dict(context_len=256, num_head=4, v_head_dim=32, swa_v_head_dim=32),
                None,
                132,
            ),
            (
                # LlamaForCausalLMEagle3 gets its runner window from
                # --speculative-draft-window-size even with no checkpoint window.
                "llama_eagle3_server_window",
                dict(
                    speculative_algorithm="EAGLE3",
                    speculative_draft_window_size=64,
                    speculative_num_steps=3,
                    speculative_eagle_topk=1,
                    speculative_num_draft_tokens=4,
                    triton_attention_num_kv_splits=16,
                ),
                dict(context_len=256, num_head=4, v_head_dim=32, swa_v_head_dim=32),
                dict(
                    context_len=256,
                    model_arch="LlamaForCausalLMEagle3",
                    num_head=4,
                    v_head_dim=32,
                    swa_v_head_dim=32,
                    sliding_window_size=64,
                    config_sliding_window_size=0,
                ),
                132,
            ),
            (
                "swa_dual_value_width",
                dict(
                    speculative_algorithm="EAGLE",
                    speculative_num_steps=3,
                    speculative_eagle_topk=1,
                    speculative_num_draft_tokens=4,
                    triton_attention_num_kv_splits=16,
                ),
                dict(
                    context_len=256,
                    num_head=4,
                    v_head_dim=32,
                    swa_v_head_dim=16,
                    sliding_window_size=64,
                ),
                None,
                132,
            ),
            (
                "standalone_heterogeneous_draft",
                dict(
                    speculative_algorithm="STANDALONE",
                    speculative_draft_model_path="draft_small",
                    speculative_num_steps=3,
                    speculative_eagle_topk=2,
                    speculative_num_draft_tokens=4,
                    triton_attention_num_kv_splits=16,
                ),
                dict(context_len=256, num_head=8, v_head_dim=64, swa_v_head_dim=64),
                dict(context_len=256, num_head=4, v_head_dim=32, swa_v_head_dim=32),
                132,
            ),
            (
                # Power-of-two boundary: context_len=4096 has row_width=4104,
                # pushing MLA on 132 SMs from 128 splits up to 256 splits.
                "mla_draft_row_width_boundary",
                dict(
                    speculative_algorithm="EAGLE",
                    speculative_num_steps=3,
                    speculative_eagle_topk=1,
                    speculative_num_draft_tokens=4,
                    triton_attention_num_kv_splits=8,
                ),
                dict(
                    context_len=4096,
                    num_head=4,
                    head_dim=64,
                    v_head_dim=32,
                    swa_v_head_dim=32,
                    attention_arch=AttentionArch.MLA,
                    kv_lora_rank=64,
                ),
                None,
                132,
            ),
            (
                "tbo_target",
                dict(
                    speculative_algorithm="EAGLE",
                    enable_two_batch_overlap=True,
                    speculative_num_steps=3,
                    speculative_eagle_topk=1,
                    speculative_num_draft_tokens=4,
                    triton_attention_num_kv_splits=16,
                ),
                dict(context_len=256, num_head=4, v_head_dim=32, swa_v_head_dim=32),
                None,
                132,
            ),
        )

        max_bs = 4
        for label, overrides, target_kw, draft_kw, sm_count in cases:
            with self.subTest(case=label):
                steps = overrides["speculative_num_steps"]
                topk = overrides["speculative_eagle_topk"]
                draft_tokens = overrides["speculative_num_draft_tokens"]
                ctx_len = target_kw["context_len"]
                row_width = req_to_token_row_width(
                    ctx_len,
                    page_size=1,
                    speculative_algorithm=overrides["speculative_algorithm"],
                    speculative_num_steps=steps,
                    speculative_eagle_topk=topk,
                    max_draft_tokens=draft_tokens,
                )
                args = ServerArgs(
                    model_path="dummy",
                    device="cpu",
                    page_size=1,
                    attention_backend="triton",
                    **overrides,
                )
                publish(args, role="test")
                try:
                    target_runner = _make_model_runner(
                        server_args=args,
                        max_bs=max_bs,
                        max_kv_len=row_width,
                        num_draft_tokens=draft_tokens,
                        **target_kw,
                    )
                    draft_runner = _make_model_runner(
                        server_args=args,
                        max_bs=max_bs,
                        max_kv_len=row_width,
                        is_draft_worker=True,
                        num_draft_tokens=draft_tokens,
                        **(draft_kw or target_kw),
                    )
                    args._model_config = target_runner.model_config

                    with (
                        patch(
                            "sglang.srt.layers.attention.verify_mask.default_tree_mask_mode",
                            return_value=TreeMaskMode.FULL_MASK,
                        ),
                        patch(
                            "sglang.srt.layers.attention.triton_backend.get_device_core_count",
                            return_value=sm_count,
                        ),
                        patch(
                            "sglang.srt.arg_groups.speculative_hook.get_device_core_count",
                            return_value=sm_count,
                        ),
                        patch(
                            "sglang.srt.arg_groups.speculative_hook.build_draft_model_config",
                            return_value=draft_runner.model_config,
                        ),
                    ):
                        # Target verify backend (wrapped in TBO when enabled)
                        if overrides.get("enable_two_batch_overlap"):
                            target_be = TboAttnBackend.init_new(
                                lambda: TritonAttnBackend(target_runner)
                            )
                        else:
                            target_be = TritonAttnBackend(target_runner)
                        _disable_decode_graph_buffers(target_be)
                        target_be.init_cuda_graph_state(
                            max_bs=max_bs, max_num_tokens=max_bs * draft_tokens
                        )

                        # Draft extend + multistep draft decode backends
                        factory = DraftBackendFactory(
                            draft_runner, topk=topk, speculative_num_steps=steps
                        )
                        _, extend_be = factory._create_triton_prefill_backend()
                        extend_be.init_cuda_graph_state(
                            max_bs=max_bs, max_num_tokens=max_bs * draft_tokens
                        )
                        multi_be = TritonMultiStepDraftBackend(
                            draft_runner, topk=topk, speculative_num_steps=steps
                        )
                        multi_be.init_cuda_graph_state(
                            max_bs=max_bs, max_num_tokens=max_bs * topk
                        )

                        if label == "mla_draft_row_width_boundary":
                            self.assertEqual(
                                multi_be.attn_backends[0].max_kv_splits, 256
                            )

                        target_leaves = (
                            [target_be.primary, *target_be.children]
                            if isinstance(target_be, TboAttnBackend)
                            else [target_be]
                        )
                        actual_total_bytes = (
                            sum(_triton_static_bytes(b) for b in target_leaves)
                            + _triton_static_bytes(extend_be)
                            + _multistep_static_bytes(multi_be)
                        )
                        estimated_bytes = _speculative_graph_buffer_bytes_per_req(
                            args, args, draft_tokens, attn_dp_size=1
                        )
                        self.assertEqual(estimated_bytes, actual_total_bytes // max_bs)
                finally:
                    reset_context()


if __name__ == "__main__":
    unittest.main()
