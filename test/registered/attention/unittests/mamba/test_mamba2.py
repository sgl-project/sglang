import unittest
from types import SimpleNamespace

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.attention_unittest.attention_methods.mamba2_attention import (
    DEFAULT_CONV_KERNEL,
    DEFAULT_HEAD_DIM,
    DEFAULT_HIDDEN_SIZE,
    DEFAULT_MAMBA_CHUNK_SIZE,
    DEFAULT_N_GROUPS,
    DEFAULT_NUM_HEADS,
    DEFAULT_STATE_SIZE,
    Mamba2AttentionCase,
    build_mamba2_attention_fixture,
    make_mamba2_cases,
    run_mamba2_attention_case,
)
from sglang.test.kits.attention_unittest.hybrid_dispatch import (
    check_eager_dispatch,
    check_graph_dispatch,
)
from sglang.test.kits.attention_unittest.runner_modes.cuda_graph_decode_runner import (
    run_mamba2_cuda_graph_decode_case,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_target_verify_runner import (
    run_mamba2_eagle_verify_case,
    run_mamba2_eagle_verify_cuda_graph_case,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=29, stage="base-b", runner_config="4-gpu-b200")
register_cuda_ci(est_time=22, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd")


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestTritonMamba2BackendCorrectness(CustomTestCase):
    CASES = make_mamba2_cases("triton")
    # `seq_lens_cpu=[5, 1, 1]` mixes a live row with two cuda-graph
    # fill-value rows so the replay padding count is non-trivial.
    REPLAY_METADATA_CASE = Mamba2AttentionCase(
        name="mamba2_decode_replay_metadata_padding",
        backend="triton",
        forward_mode=ForwardMode.DECODE,
        num_heads=DEFAULT_NUM_HEADS,
        head_dim=DEFAULT_HEAD_DIM,
        state_size=DEFAULT_STATE_SIZE,
        n_groups=DEFAULT_N_GROUPS,
        conv_kernel=DEFAULT_CONV_KERNEL,
        mamba_chunk_size=DEFAULT_MAMBA_CHUNK_SIZE,
        hidden_size=DEFAULT_HIDDEN_SIZE,
        page_size=16,
        prefix_lens=(4, 0, 0),
    )

    CUDA_GRAPH_CASES = (
        Mamba2AttentionCase(
            name="runner_cuda_graph_mamba2_decode_page_boundary",
            backend="triton",
            forward_mode=ForwardMode.DECODE,
            num_heads=DEFAULT_NUM_HEADS,
            head_dim=DEFAULT_HEAD_DIM,
            state_size=DEFAULT_STATE_SIZE,
            n_groups=DEFAULT_N_GROUPS,
            conv_kernel=DEFAULT_CONV_KERNEL,
            mamba_chunk_size=DEFAULT_MAMBA_CHUNK_SIZE,
            hidden_size=DEFAULT_HIDDEN_SIZE,
            page_size=16,
            prefix_lens=(14, 15, 16),
        ),
    )
    # Chain verify (topk=1) across EAGLE plus the three non-EAGLE chain
    # spec kinds (frozen_kv_mtp / dflash / ngram). Mamba2's SSM kernel
    # processes draft tokens linearly regardless of the spec_info tree
    # mask, so the EXTEND-style recurrence reference doubles as the
    # chain verify reference across all kinds. Tree verify (topk>1) is
    # structurally unsupported and skip-gated at the runner.
    EAGLE_VERIFY_CASES = tuple(
        (
            Mamba2AttentionCase(
                name=f"runner_{spec_kind}_verify_mamba2_chain",
                backend="triton",
                forward_mode=ForwardMode.TARGET_VERIFY,
                num_heads=DEFAULT_NUM_HEADS,
                head_dim=DEFAULT_HEAD_DIM,
                state_size=DEFAULT_STATE_SIZE,
                n_groups=DEFAULT_N_GROUPS,
                conv_kernel=DEFAULT_CONV_KERNEL,
                mamba_chunk_size=DEFAULT_MAMBA_CHUNK_SIZE,
                hidden_size=DEFAULT_HIDDEN_SIZE,
                page_size=16,
                prefix_lens=(4, 7),
                extend_lens=(3, 3),
            ),
            1,
            spec_kind,
        )
        for spec_kind in ("eagle", "frozen_kv_mtp", "dflash", "ngram")
    )
    EAGLE_VERIFY_CUDA_GRAPH_CASES = (
        (
            Mamba2AttentionCase(
                name="runner_cuda_graph_eagle_verify_mamba2_chain",
                backend="triton",
                forward_mode=ForwardMode.TARGET_VERIFY,
                num_heads=DEFAULT_NUM_HEADS,
                head_dim=DEFAULT_HEAD_DIM,
                state_size=DEFAULT_STATE_SIZE,
                n_groups=DEFAULT_N_GROUPS,
                conv_kernel=DEFAULT_CONV_KERNEL,
                mamba_chunk_size=DEFAULT_MAMBA_CHUNK_SIZE,
                hidden_size=DEFAULT_HIDDEN_SIZE,
                page_size=16,
                prefix_lens=(4, 7),
                extend_lens=(3, 3),
            ),
            1,
        ),
    )

    def test_projected_mamba2_attention_cases(self):
        for case in self.CASES:
            with self.subTest(case=case.name, backend=case.backend):
                run_mamba2_attention_case(self, case)

    # Layout-robustness. See dense/test_triton.py for the rationale.
    # Reuse the case generator's first two cases to avoid duplicating
    # all the Mamba2-specific config fields.
    def test_layout_robustness_cases(self):
        cases = [
            self.CASES[0],  # extend exact-page (zero-prefix, multi-token)
            self.CASES[3],  # extend with prefix (`prefix=16, extend=16`)
        ]
        for case in cases:
            for layout in ("interleaved_pages", "non_monotonic_extend"):
                with self.subTest(case=case.name, layout=layout):
                    run_mamba2_attention_case(self, case, loc_layout=layout)

    def test_runner_mode_cuda_graph_decode_cases(self):
        for case in self.CUDA_GRAPH_CASES:
            with self.subTest(case=case.name, backend=case.backend):
                run_mamba2_cuda_graph_decode_case(self, case)

    def test_runner_mode_eagle_verify_cases(self):
        for case, topk, spec_kind in self.EAGLE_VERIFY_CASES:
            with self.subTest(
                case=case.name,
                backend=case.backend,
                topk=topk,
                spec_kind=spec_kind,
            ):
                run_mamba2_eagle_verify_case(self, case, topk=topk, spec_kind=spec_kind)

    def test_runner_mode_eagle_verify_cuda_graph_cases(self):
        for case, topk in self.EAGLE_VERIFY_CUDA_GRAPH_CASES:
            with self.subTest(case=case.name, backend=case.backend, topk=topk):
                run_mamba2_eagle_verify_cuda_graph_case(self, case, topk=topk)

    # PCG/BCG split-op extend is deliberately NOT covered. The
    # `MambaMixer2.forward` asserts `num_actual_tokens ==
    # projected_states.shape[0]` (`mamba.py:467`) — the projection step
    # requires `hidden_states.shape[0]` to equal the LIVE token count
    # exactly, with no padding tolerance. The shared split-op runner
    # pads `hidden_states` to a fixed `static_num_tokens` upper bound
    # and then relies on the backend's per-layer slicing contract via
    # `global_num_token_non_padded_cpu`. Mamba2 doesn't support this padding
    # because its mixer projects BEFORE the attention dispatch sees
    # `global_num_token_non_padded_cpu`. Landing this needs either a Mamba2
    # mixer change to accept padded `hidden_states`, or a split-op
    # runner variant that passes unpadded `hidden_states` while still
    # padding the `forward_batch.input_ids` / `out_cache_loc`.

    def test_mamba2_replay_metadata_padding_indices(self):
        # Drive `init_forward_metadata_out_graph` (replay path) directly with
        # `seq_lens_cpu=[5, 1, 1]` (two trailing rows at the cuda-graph
        # fill value 1) so the padding-row count is observable in
        # `state_indices_list[bs - 1]`.
        case = self.REPLAY_METADATA_CASE
        fixture = build_mamba2_attention_fixture(
            self,
            case,
            disable_cuda_graph=False,
            runner_batch_size=case.batch_size,
        )
        backend = fixture.backend
        bs = case.batch_size

        backend.init_cuda_graph_state(max_bs=bs, max_num_tokens=bs)

        # Sentinel distinguishes "never written" from "overwritten with -1".
        backend.state_indices_list[bs - 1].fill_(99)

        device = fixture.runner.device
        req_pool_indices = torch.arange(bs, dtype=torch.int32, device=device)
        seq_lens_cpu = torch.tensor([5, 1, 1], dtype=torch.int32, device="cpu")
        seq_lens = seq_lens_cpu.to(device=device)

        # Slot 7 on req 0 must survive; the trailing two rows must be -1.
        fixture.runner.req_to_token_pool.req_index_to_mamba_index_mapping[
            req_pool_indices
        ] = torch.tensor([7, 0, 0], dtype=torch.int32, device=device)

        fb = SimpleNamespace(
            batch_size=bs,
            forward_mode=ForwardMode.DECODE,
            ragged_verify_layout=None,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            seq_lens_sum=int(seq_lens_cpu.sum().item()),
            spec_info=None,
            encoder_lens=None,
        )
        backend.init_forward_metadata_out_graph(fb)

        state_indices = backend.state_indices_list[bs - 1].cpu().tolist()
        self.assertEqual(
            state_indices,
            [7, -1, -1],
            "`MambaAttnBackendBase._replay_metadata` must use the "
            "unmutated `seq_lens_cpu` to count cuda-graph padding rows "
            "(== fill value 1). With `seq_lens_cpu - 1` (M21) the "
            "padding count for `[5, 1, 1]` drops from 2 to 0, leaving "
            "the trailing rows holding the real mamba indices instead "
            "of -1.",
        )

    def test_hybrid_dispatch_eager_init_forward_metadata_fan_out(self):
        check_eager_dispatch()

    def _make_sentinel_fb(self):
        return SimpleNamespace(
            batch_size=3,
            forward_mode=ForwardMode.DECODE,
            ragged_verify_layout=None,
            req_pool_indices=object(),
            seq_lens=object(),
            seq_lens_cpu=object(),
            seq_lens_sum=42,
            spec_info=object(),
            encoder_lens=None,
            positions=object(),
            input_ids=object(),
            out_cache_loc=None,
        )

    def test_hybrid_dispatch_replay_init_forward_metadata_fan_out(self):
        check_graph_dispatch(self._make_sentinel_fb())

    def test_hybrid_dispatch_capture_init_forward_metadata_fan_out(self):
        check_graph_dispatch(self._make_sentinel_fb(), in_capture=True)


if __name__ == "__main__":
    unittest.main()
