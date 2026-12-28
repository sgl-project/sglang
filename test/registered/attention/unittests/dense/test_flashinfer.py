import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.dllm.config import DllmConfig
from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.cuda_graph_config import Backend, CudaGraphConfig
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_exec, get_memory
from sglang.srt.utils import is_flashinfer_available
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.attention_unittest import case_checks, dense_cases
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
    DenseAttentionCase,
    build_dense_attention_fixture,
    make_dense_cases,
    run_dense_attention_case,
)
from sglang.test.kits.attention_unittest.runner_modes.cuda_graph_decode_runner import (
    run_dense_cuda_graph_decode_case,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_draft_runner import (
    run_dense_eagle_draft_cuda_graph_runner_case,
    run_dense_frozen_kv_mtp_cuda_graph_runner_case,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_target_verify_runner import (
    run_dense_spec_verify_case,
    run_dense_spec_verify_cuda_graph_case,
)
from sglang.test.kits.attention_unittest.runner_modes.split_op_runner import (
    run_dense_split_op_extend_case,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=39, stage="base-b", runner_config="4-gpu-b200")
register_cuda_ci(est_time=33, stage="base-b", runner_config="1-gpu-large")


@unittest.skipIf(
    not torch.cuda.is_available() or not is_flashinfer_available(),
    "CUDA + flashinfer are required",
)
class TestFlashInferDenseAttentionBackendCorrectness(CustomTestCase):
    # FlashInfer SM90 prefill kernels require value head dim in {64, 128, 256}.
    HEAD_DIM = 64
    HIDDEN_SIZE = 256

    CASES = make_dense_cases("flashinfer")
    CUDA_GRAPH_CASES = dense_cases.decode_cases("flashinfer")
    SPLIT_OP_CASES = dense_cases.split_op_cases("flashinfer")
    SPEC_VERIFY_CASES = dense_cases.verify_cases("flashinfer")
    SPEC_VERIFY_CUDA_GRAPH_CASES = dense_cases.verify_cases(
        "flashinfer", cuda_graph=True
    )
    EAGLE_DRAFT_RUNNER_CASES = dense_cases.eagle_draft_cases("flashinfer")
    FROZEN_KV_MTP_RUNNER_CASES = (
        dense_cases.decode(
            "flashinfer",
            "runner_frozen_kv_mtp_decode_cuda_graph_chain",
            prefix_lens=(4, 7),
        ),
    )

    def _flashinfer_fixture(
        self, *, is_dllm=True, decode_graphs=True, dtype=torch.bfloat16
    ):
        case = DenseAttentionCase(
            name="diffusion_graph_replan",
            backend="flashinfer",
            forward_mode=ForwardMode.EXTEND,
            num_heads=4,
            num_kv_heads=2,
            page_size=1,
            prefix_lens=(0, 0, 0, 0),
            extend_lens=(32, 32, 32, 32),
        )
        dllm_config = SimpleNamespace(block_size=32) if is_dllm else None
        with patch.object(DllmConfig, "from_server_args", return_value=dllm_config):
            return build_dense_attention_fixture(
                self,
                case,
                head_dim=128,
                hidden_size=256,
                max_context_len=128,
                dtype=dtype,
                disable_cuda_graph=not decode_graphs,
            )

    def test_mis_packed_kv_and_pool_replanning(self):
        """Direct pages must ignore stale pool rows and not leak into generation."""
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                self._check_mis_pages(dtype)

    def _check_mis_pages(self, dtype):
        fixture = self._flashinfer_fixture(
            is_dllm=False, decode_graphs=False, dtype=dtype
        )
        batch = fixture.forward_batch
        layer = fixture.actual_module.attn
        with (
            get_exec().features.override(enable_mis=True),
            get_memory().override(disable_radix_cache=True),
        ):
            backend = FlashInferAttnBackend(fixture.runner)
            self.assertTrue(backend.allow_direct_mis_kv)
            with get_memory().override(disable_radix_cache=False):
                self.assertFalse(backend._supports_direct_mis_kv(dtype))
            with patch.object(
                fixture.runner.model_config.hf_text_config,
                "num_kv_shared_layers",
                2,
                create=True,
            ):
                self.assertFalse(backend._supports_direct_mis_kv(dtype))
            for prefill_backend, expected_supported in (
                (Backend.DISABLED, True),
                (Backend.BREAKABLE, True),
                (Backend.FULL, False),
            ):
                with get_exec().graph.override(
                    cuda_graph_config=CudaGraphConfig.from_dict(
                        {"prefill": {"backend": prefill_backend}}
                    )
                ):
                    self.assertEqual(
                        backend._supports_direct_mis_kv(dtype),
                        expected_supported,
                    )
        batch.multi_item_delimiter_indices = [
            torch.tensor([i, 16, 31]) for i in (2, 3, 4, 5)
        ]
        q, k, v = torch.randn(128, 8, 128, device="cuda", dtype=dtype).split(
            [4, 2, 2], dim=1
        )
        k_pool, v_pool = backend.kv_layers.read(layer.layer_id).kv()

        def run(keys, prefill_only):
            batch.is_prefill_only = prefill_only
            backend.init_forward_metadata(batch)
            return backend.forward_extend(q, keys, v, layer, batch)

        expected = run(k, False)
        for keys in (k, k.contiguous()):
            k_pool.zero_()
            v_pool.zero_()
            torch.testing.assert_close(run(keys, True), expected, rtol=0, atol=0)
            self.assertEqual(k_pool.count_nonzero().item(), 0)
            self.assertEqual(v_pool.count_nonzero().item(), 0)

        # input_embeds batches also use direct KV without writing to the pool.
        batch.input_embeds = torch.empty(128, 256, device="cuda", dtype=dtype)
        k_pool.zero_()
        v_pool.zero_()
        torch.testing.assert_close(run(k, True), expected, rtol=0, atol=0)
        self.assertEqual(k_pool.count_nonzero().item(), 0)
        self.assertEqual(v_pool.count_nonzero().item(), 0)
        batch.input_embeds = None

        k_pool.zero_()
        v_pool.zero_()
        torch.testing.assert_close(run(k, False), expected, rtol=0, atol=0)
        torch.testing.assert_close(k_pool[batch.out_cache_loc].view_as(k), k)
        torch.testing.assert_close(v_pool[batch.out_cache_loc].view_as(v), v)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10,
        "Blackwell ragged prefill backend selection",
    )
    def test_eager_prefill_keeps_cutlass_with_diffusion_graphs(self):
        for is_dllm, decode_graphs in ((False, True), (True, False), (True, True)):
            with self.subTest(is_dllm=is_dllm, decode_graphs=decode_graphs):
                fixture = self._flashinfer_fixture(
                    is_dllm=is_dllm, decode_graphs=decode_graphs
                )
                self.assertEqual(
                    fixture.backend.prefill_wrappers_ragged[0]._backend, "cutlass"
                )

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10,
        "Blackwell ragged prefill backend selection",
    )
    def test_dllm_ragged_graphs_survive_replanning_batch_sizes(self):
        fixture = self._flashinfer_fixture()
        backend = fixture.backend
        backend.init_cuda_graph_state(4, 128)
        layer = fixture.actual_module.attn
        layer.attn_type = AttentionType.ENCODER_ONLY
        torch.manual_seed(2026)
        q = torch.randn(128, 4, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(128, 2, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        reference = []
        for start in range(0, 128, 32):
            queries = q[start : start + 32].transpose(0, 1).float()
            keys = (
                k[start : start + 32]
                .transpose(0, 1)
                .float()
                .repeat_interleave(2, dim=0)
            )
            values = (
                v[start : start + 32]
                .transpose(0, 1)
                .float()
                .repeat_interleave(2, dim=0)
            )
            scores = queries @ keys.transpose(-1, -2) / 128**0.5
            reference.append((scores.softmax(-1) @ values).transpose(0, 1))
        reference = torch.cat(reference)
        graphs, outputs = {}, {}

        def plan(batch_size):
            eager_batch = fixture.forward_batch
            backend.init_forward_metadata(eager_batch)
            tokens = batch_size * 32
            batch = replace(
                eager_batch,
                forward_mode=ForwardMode.DLLM_EXTEND,
                batch_size=batch_size,
                input_ids=eager_batch.input_ids[:tokens],
                positions=eager_batch.positions[:tokens],
                out_cache_loc=eager_batch.out_cache_loc[:tokens],
                req_pool_indices=eager_batch.req_pool_indices[:batch_size],
                seq_lens=eager_batch.seq_lens[:batch_size],
                seq_lens_cpu=eager_batch.seq_lens_cpu[:batch_size],
                seq_lens_sum=tokens,
                extend_prefix_lens=eager_batch.extend_prefix_lens[:batch_size],
                extend_prefix_lens_cpu=eager_batch.extend_prefix_lens_cpu[:batch_size],
                extend_seq_lens=eager_batch.extend_seq_lens[:batch_size],
                extend_seq_lens_cpu=eager_batch.extend_seq_lens_cpu[:batch_size],
                extend_num_tokens=tokens,
            )
            fixture.runner.runner_ids.bind_own_plan(batch)
            backend.init_forward_metadata_out_graph(
                batch, in_capture=batch_size not in graphs
            )
            return batch

        def forward(batch):
            tokens = batch.batch_size * 32
            return backend.forward_extend(
                q[:tokens], k[:tokens], v[:tokens], layer, batch, save_kv_cache=False
            ).view(tokens, 4, 128)

        for batch_size in (4, 2, 1):
            batch = plan(batch_size)
            for _ in range(3):
                forward(batch)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs[batch_size] = forward(batch)
            graphs[batch_size] = graph
        for batch_size in (4, 1, 2, 4):
            with self.subTest(batch_size=batch_size):
                plan(batch_size)
                graphs[batch_size].replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    outputs[batch_size].float(),
                    reference[: batch_size * 32],
                    atol=0.02,
                    rtol=0.02,
                )

    def test_projected_dense_attention_cases(self):
        case_checks.run_cases(
            self,
            self.CASES,
            run_dense_attention_case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )

    # Layout-robustness: see dense/test_triton.py for full rationale.
    # Re-runs a representative extend + decode under non-tidy
    # (req_to_token, out_cache_loc) mappings to catch backend bugs in
    # page-table derivation that the default contiguous layout hides.
    LAYOUT_ROBUSTNESS_CASES = dense_cases.layout_cases("flashinfer")

    def test_layout_robustness_cases(self):
        case_checks.check_layouts(
            self,
            self.LAYOUT_ROBUSTNESS_CASES,
            run_dense_attention_case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )

    def test_runner_mode_cuda_graph_decode_cases(self):
        case_checks.run_cases(
            self,
            self.CUDA_GRAPH_CASES,
            run_dense_cuda_graph_decode_case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )

    def test_runner_mode_split_op_extend_cases(self):
        case_checks.check_split_op(
            self,
            self.SPLIT_OP_CASES,
            run_dense_split_op_extend_case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )

    def test_runner_mode_spec_verify_cases(self):
        case_checks.check_spec_verify(
            self,
            self.SPEC_VERIFY_CASES,
            run_dense_spec_verify_case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )

    def test_runner_mode_spec_verify_cuda_graph_cases(self):
        case_checks.check_spec_verify(
            self,
            self.SPEC_VERIFY_CUDA_GRAPH_CASES,
            run_dense_spec_verify_cuda_graph_case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )

    def test_runner_mode_eagle_draft_cuda_graph_runner_cases(self):
        case_checks.check_eagle_draft(
            self,
            self.EAGLE_DRAFT_RUNNER_CASES,
            run_dense_eagle_draft_cuda_graph_runner_case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )

    def test_runner_mode_frozen_kv_mtp_cuda_graph_runner_cases(self):
        case_checks.run_cases(
            self,
            self.FROZEN_KV_MTP_RUNNER_CASES,
            run_dense_frozen_kv_mtp_cuda_graph_runner_case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )


if __name__ == "__main__":
    unittest.main()
