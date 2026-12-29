import unittest

import torch

from sglang.kernels.ops.attention.linear.seg_la import SegLaMeta, seg_la_fwd
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.attention_unittest.attention_methods.lightning_attention import (
    LightningAttentionCase,
    make_lightning_cases,
    run_lightning_attention_case,
)
from sglang.test.kits.attention_unittest.runner_modes.cuda_graph_decode_runner import (
    run_lightning_cuda_graph_decode_case,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_target_verify_runner import (
    run_lightning_eagle_verify_case,
    run_lightning_eagle_verify_cuda_graph_case,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=17, stage="base-b", runner_config="4-gpu-b200")
register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=20, suite="base-b-test-1-gpu-large-amd")


def _verify_chain(kind: str, *, cuda_graph: bool = False):
    runner = "runner_cuda_graph" if cuda_graph else "runner"
    case = LightningAttentionCase(
        name=f"{runner}_{kind}_verify_lightning_chain",
        backend="triton",
        forward_mode=ForwardMode.TARGET_VERIFY,
        num_heads=2,
        page_size=16,
        prefix_lens=(4, 7),
        extend_lens=(3, 3),
    )
    return case, 1, kind


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestTritonLightningBackendCorrectness(CustomTestCase):
    CASES = make_lightning_cases("triton")
    # Lightning installs `LightningAttentionBackend` directly via
    # `ForwardContext` (not through `HybridLinearAttnBackend`), but the
    # `MambaAttnBackendBase` capture/replay contract still applies. See
    # lightning/README.md.
    CUDA_GRAPH_CASES = (
        LightningAttentionCase(
            name="runner_cuda_graph_lightning_decode_page_boundary",
            backend="triton",
            forward_mode=ForwardMode.DECODE,
            num_heads=2,
            page_size=16,
            prefix_lens=(14, 15, 16),
        ),
    )
    # Lightning's `seg_la` kernel processes draft tokens as a chain — it
    # has no parent-indices / retrieve-index plumbing for tree-shaped
    # drafts (see `linear/seg_la.py`). Tree verify (topk>1) is therefore
    # structurally unsupported and intentionally omitted; only the
    # chain (topk=1) shape is covered. The non-EAGLE chain spec kinds
    # (frozen_kv_mtp, dflash, ngram) match the chain-only contract and
    # pass against the seg_la recurrence reference.
    EAGLE_VERIFY_CASES = tuple(
        _verify_chain(kind) for kind in ("eagle", "frozen_kv_mtp", "dflash", "ngram")
    )
    EAGLE_VERIFY_CUDA_GRAPH_CASES = (_verify_chain("eagle", cuda_graph=True),)

    def test_projected_lightning_attention_cases(self):
        for case in self.CASES:
            with self.subTest(case=case.name, backend=case.backend):
                run_lightning_attention_case(self, case)

    # Layout-robustness. See dense/test_triton.py for the rationale.
    LAYOUT_ROBUSTNESS_CASES = (
        LightningAttentionCase(
            name="layout_lightning_extend_two_request",
            backend="triton",
            forward_mode=ForwardMode.EXTEND,
            num_heads=2,
            page_size=16,
            prefix_lens=(0, 0),
            extend_lens=(16, 16),
        ),
        LightningAttentionCase(
            name="layout_lightning_decode_page_boundary",
            backend="triton",
            forward_mode=ForwardMode.DECODE,
            num_heads=2,
            page_size=16,
            prefix_lens=(14, 15, 16),
        ),
    )

    def test_layout_robustness_cases(self):
        for case in self.LAYOUT_ROBUSTNESS_CASES:
            for layout in ("interleaved_pages", "non_monotonic_extend"):
                if layout == "non_monotonic_extend" and case.forward_mode.is_decode():
                    continue
                with self.subTest(case=case.name, layout=layout):
                    run_lightning_attention_case(self, case, loc_layout=layout)

    def test_batch_track_metadata(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from sglang.srt.layers.attention.linear import lightning_backend as la
        from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata

        backend = la.LightningAttentionBackend

        class MetadataBackend:
            init_forward_metadata = backend.init_forward_metadata
            init_forward_metadata_out_graph = backend.init_forward_metadata_out_graph
            _carry_request_source = backend._carry_request_source
            _prepare_seg_la_track_store = backend._prepare_seg_la_track_store

        obj = MetadataBackend()
        obj.linear_backend = "seg_la"
        obj._graph_q_lengths = {}
        src = ForwardMetadata(
            query_start_loc=torch.tensor([0, 5, 6]),
            mamba_cache_indices=torch.tensor([0, 1]),
            has_mamba_track_mask=True,
            track_ssm_h_dst=torch.tensor([3]),
        )
        obj._forward_metadata = lambda batch: src
        obj._replay_metadata = lambda *args, **kwargs: src
        batch = SimpleNamespace(
            batch_size=2,
            seq_lens=torch.tensor([5, 1]),
            extend_seq_lens=torch.tensor([5]),
            extend_prefix_lens=torch.tensor([0]),
            extend_num_tokens=5,
            mamba_track_mask=torch.tensor([True, False]),
            mamba_track_seqlens=torch.tensor([4, 0]),
            forward_mode=ForwardMode.MIXED,
            req_pool_indices=None,
            spec_info=None,
            seq_lens_cpu=None,
            ragged_verify_layout=None,
        )
        with patch.object(la, "mamba_cache_chunk_size", return_value=4):
            obj.init_forward_metadata(batch)
        md = obj.forward_metadata
        self.assertEqual(md.q_lengths.tolist(), [5])
        self.assertEqual(md.track_lens.tolist(), [4, 0])
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        obj.init_forward_metadata(batch)
        self.assertIsNone(obj.forward_metadata.track_lens)
        obj.init_forward_metadata_out_graph(batch, in_capture=True)
        captured = obj.forward_metadata.q_lengths
        src.query_start_loc = torch.tensor([0, 3, 3])
        obj.init_forward_metadata_out_graph(batch)
        self.assertIs(obj.forward_metadata.q_lengths, captured)
        self.assertEqual(captured.tolist(), [3, 0])

    def test_seg_la_prefill_tracks_extra_buffer_state(self):
        torch.manual_seed(20260703)
        device = "cuda"
        dtype = torch.float32
        batch_size = 1
        num_heads = 2
        head_dim = 128
        extend_len = 96
        track_len = 64
        active_slot = 0
        track_slot = 1
        untouched_slot = 2

        q = torch.randn(extend_len, num_heads, head_dim, dtype=dtype, device=device)
        k = torch.randn(extend_len, num_heads, head_dim, dtype=dtype, device=device)
        v = torch.randn(extend_len, num_heads, head_dim, dtype=dtype, device=device)
        slopes = torch.tensor([0.5, 0.25], dtype=torch.float32, device=device)

        s = torch.empty(
            3, num_heads, head_dim, head_dim, dtype=torch.float32, device=device
        )
        s[active_slot] = torch.randn_like(s[active_slot]) * 0.05
        s[track_slot].fill_(12345.0)
        s[untouched_slot].fill_(54321.0)
        initial_state = s[active_slot].clone()
        untouched_state = s[untouched_slot].clone()

        meta = SegLaMeta(
            batch_size=batch_size,
            max_q_length=None,
            q_offsets=torch.tensor([0, extend_len], dtype=torch.int32, device=device),
            s_offsets=torch.tensor([active_slot], dtype=torch.int32, device=device),
            q_lengths=torch.tensor([extend_len], dtype=torch.int32, device=device),
            s_scales=torch.tensor([True], dtype=torch.bool, device=device),
            mask=None,
        )

        seg_la_fwd(
            q=q,
            k=k,
            v=v,
            s=s,
            decay_scales=slopes,
            meta=meta,
            track_lens=torch.tensor([track_len], dtype=torch.int32, device=device),
            track_state_indices=torch.tensor(
                [track_slot], dtype=torch.int64, device=device
            ),
        )

        expected = initial_state.float()
        expected_at_track = None
        decay = torch.exp(-slopes)
        for token_idx in range(extend_len):
            for head_idx in range(num_heads):
                expected[head_idx] = expected[head_idx] * decay[head_idx] + torch.outer(
                    k[token_idx, head_idx], v[token_idx, head_idx]
                )
            if token_idx + 1 == track_len:
                expected_at_track = expected.clone()

        torch.testing.assert_close(
            s[track_slot],
            expected_at_track,
            atol=3e-2,
            rtol=3e-2,
        )
        torch.testing.assert_close(
            s[active_slot],
            expected,
            atol=3e-2,
            rtol=3e-2,
        )
        torch.testing.assert_close(s[untouched_slot], untouched_state)

    def test_runner_mode_cuda_graph_decode_cases(self):
        for case in self.CUDA_GRAPH_CASES:
            with self.subTest(case=case.name, backend=case.backend):
                run_lightning_cuda_graph_decode_case(self, case)

    def test_runner_mode_eagle_verify_cases(self):
        for case, topk, spec_kind in self.EAGLE_VERIFY_CASES:
            with self.subTest(
                case=case.name,
                backend=case.backend,
                topk=topk,
                spec_kind=spec_kind,
            ):
                run_lightning_eagle_verify_case(
                    self, case, topk=topk, spec_kind=spec_kind
                )

    def test_runner_mode_eagle_verify_cuda_graph_cases(self):
        for case, topk, spec_kind in self.EAGLE_VERIFY_CUDA_GRAPH_CASES:
            with self.subTest(
                case=case.name,
                backend=case.backend,
                topk=topk,
                spec_kind=spec_kind,
            ):
                run_lightning_eagle_verify_cuda_graph_case(self, case, topk=topk)

    # PCG/BCG split-op extend is deliberately NOT covered. Lightning's
    # backend `forward_extend` flattens the output via `o.view(-1,
    # tp_q_head_num * v_head_dim)` (`lightning_backend.py:335`), so eager
    # forward returns flat `[T, num_heads * head_dim]`. But under
    # piecewise CG (the split-op path), `RadixAttention.forward` writes
    # through `output = torch.empty_like(q)` of per-head shape
    # `[T, num_heads, head_dim]`, ignoring the backend's intended
    # flatten. The split-op runner compares eager_actual to the
    # piecewise actual, which then trips a shape mismatch. KDA and GDN
    # avoid this because their backends keep the per-head shape on the
    # return path. Fixing requires either a Lightning-specific split-op
    # runner that reshapes actual to flat, or a Lightning backend
    # change to keep per-head shape under piecewise CG.


if __name__ == "__main__":
    unittest.main()
