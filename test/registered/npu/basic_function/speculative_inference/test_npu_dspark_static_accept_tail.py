"""NPU arch35 graph-replay parity test for DSpark fused static accept tail."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.speculative.dspark_components import dspark_verify
from sglang.srt.speculative.dspark_components.dspark_verify import (
    CommitInjectCtx,
    DsparkVerifyEpilogue,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=20, suite="nightly-acc-test-4-npu-a5", nightly=True)

BS = 4
STRIDE = 5
VOCAB = 64
REQ_POOL_SIZE = 8


class _NoSiteTpSync:
    def enabled(self, _site) -> bool:
        return False

    def sync(self, _site, values: torch.Tensor) -> torch.Tensor:
        return values


class _StaticRecordingKvInjector:
    """Graph-safe injector that copies commit_lens into a static device buffer."""

    draft_kv_ring = None
    swa_ring_size = None

    def __init__(self, bs: int, device: torch.device):
        self.captured_commit_lens = torch.full(
            (bs,), -1, dtype=torch.int32, device=device
        )

    def inject_target_hidden(self, *, commit_lens: torch.Tensor, **_kwargs) -> None:
        self.captured_commit_lens.copy_(commit_lens)


def _build_greedy_case(
    *,
    accept_counts: list[int],
    bonus_ids: list[int],
    prefix_lens: list[int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build deterministic greedy candidates, logits, and prefix_lens."""
    bs = len(accept_counts)
    candidates = torch.arange(bs * STRIDE, dtype=torch.int64, device=device).view(
        bs, STRIDE
    )
    candidates = (candidates % (VOCAB - 4)) + 1
    logits = torch.full((bs, STRIDE, VOCAB), -5.0, dtype=torch.float32, device=device)
    for row, (n_acc, bonus) in enumerate(zip(accept_counts, bonus_ids)):
        for pos in range(STRIDE):
            if pos < n_acc:
                target_tok = int(candidates[row, pos + 1].item())
            elif pos == n_acc:
                target_tok = bonus
                if pos + 1 < STRIDE and target_tok == int(
                    candidates[row, pos + 1].item()
                ):
                    target_tok = (target_tok + 1) % VOCAB
            else:
                target_tok = (bonus + pos + 1) % VOCAB
            logits[row, pos, target_tok] = 10.0
    return (
        candidates.reshape(-1).contiguous(),
        logits.reshape(bs * STRIDE, VOCAB).contiguous(),
        torch.tensor(prefix_lens, dtype=torch.int64, device=device),
    )


def _build_epilogue(
    *, fused_accept_tail: bool, device: torch.device
) -> tuple[DsparkVerifyEpilogue, _StaticRecordingKvInjector]:
    injector = _StaticRecordingKvInjector(BS, device)
    req_to_token = torch.zeros((REQ_POOL_SIZE, 1), dtype=torch.int32, device=device)
    commit_ctx = CommitInjectCtx(
        draft_model=SimpleNamespace(folds_static_verify_commit=False),
        block_pos_offsets=torch.arange(STRIDE, dtype=torch.int64, device=device),
        resolve_pool=lambda: SimpleNamespace(
            set_swa_key_buffer_radix_fused_norm_rope=object()
        ),
        resolve_req_to_token=lambda: req_to_token,
        kv_injector=injector,
    )
    epilogue = DsparkVerifyEpilogue(
        max_bs=BS + 2,
        verify_num_draft_tokens=STRIDE,
        device=device,
        tp_sync=_NoSiteTpSync(),
        commit_ctx=commit_ctx,
        fused_accept_tail=fused_accept_tail,
        post_fold=True,
    )
    return epilogue, injector


def _capture_static_epilogue(
    epilogue: DsparkVerifyEpilogue,
    out: LogitsProcessorOutput,
    forward_batch: SimpleNamespace,
    warmup_verify_lens: torch.Tensor,
) -> "torch.npu.NPUGraph":
    # Warmup outside capture to allocate future_relay and compile the Triton kernel.
    epilogue.begin_step(warmup_verify_lens, armed=True)
    epilogue._static_epilogue(out, forward_batch)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        epilogue._static_epilogue(out, forward_batch)
    torch.npu.synchronize()
    return graph


class TestNpuDsparkStaticAcceptTailReplay(CustomTestCase):
    def test_arch35_graph_replay_matches_unfused_across_gate_transitions(self):
        if not (hasattr(torch, "npu") and torch.npu.is_available()):
            self.skipTest("NPU device required")
        if not is_npu_arch35():
            self.skipTest("NPU arch35 required for fused static accept tail")
        if dspark_verify._load_npu_static_accept_tail() is None:
            self.skipTest(
                "sgl_kernel_npu.operators.speculative.dspark_static_accept_tail "
                "is not installed in this environment"
            )

        device = torch.device("npu")
        fused, fused_kv = _build_epilogue(fused_accept_tail=True, device=device)
        separate, separate_kv = _build_epilogue(fused_accept_tail=False, device=device)

        self.assertTrue(fused._fused_accept_tail)
        self.assertTrue(fused.folds_static_commit)
        self.assertFalse(separate._fused_accept_tail)
        self.assertTrue(separate.folds_static_commit)

        # Static graph input buffers updated in-place across replays.
        static_input_ids = torch.zeros(BS * STRIDE, dtype=torch.int64, device=device)
        static_logits = torch.zeros(
            (BS * STRIDE, VOCAB), dtype=torch.float32, device=device
        )
        static_hidden = torch.zeros(
            (BS * STRIDE, 8), dtype=torch.float32, device=device
        )
        static_seq_lens = torch.zeros(BS, dtype=torch.int64, device=device)
        # Padded row (index 3) maps to dummy slot 0, matching serving layout.
        static_req_pool_indices = torch.tensor(
            [1, 3, 5, 0], dtype=torch.int64, device=device
        )
        static_cache_loc = torch.zeros(BS * STRIDE, dtype=torch.int64, device=device)
        static_positions = torch.zeros(BS * STRIDE, dtype=torch.int64, device=device)

        forward_batch = SimpleNamespace(
            batch_size=BS,
            input_ids=static_input_ids,
            seq_lens=static_seq_lens,
            req_pool_indices=static_req_pool_indices,
            out_cache_loc=static_cache_loc,
            positions=static_positions,
        )
        out = LogitsProcessorOutput(
            next_token_logits=static_logits,
            hidden_states=static_hidden,
        )

        # Step 1 inputs: 0 accepted, 2 accepted, all 4 accepted, plus padded row (verify_len=0).
        step1_ids, step1_logits, step1_seq_lens = _build_greedy_case(
            accept_counts=[0, 2, STRIDE - 1, 1],
            bonus_ids=[11, 22, 33, 44],
            prefix_lens=[10, 20, 30, 40],
            device=device,
        )
        static_input_ids.copy_(step1_ids)
        static_logits.copy_(step1_logits)
        static_seq_lens.copy_(step1_seq_lens)

        verify_lens_open = torch.tensor(
            [STRIDE, STRIDE, STRIDE, 0], dtype=torch.int64, device=device
        )
        fused_graph = _capture_static_epilogue(
            fused, out, forward_batch, verify_lens_open
        )
        separate_graph = _capture_static_epilogue(
            separate, out, forward_batch, verify_lens_open
        )

        self.assertIsNotNone(fused.future_relay)
        self.assertIsNotNone(separate.future_relay)

        # Step 2 inputs: mutate in-place to confirm replay reads fresh device buffers.
        step2_ids, step2_logits, step2_seq_lens = _build_greedy_case(
            accept_counts=[3, 1, 0, 2],
            bonus_ids=[50, 41, 19, 7],
            prefix_lens=[15, 25, 35, 45],
            device=device,
        )
        verify_lens_clamped = torch.tensor(
            [STRIDE, 1, STRIDE, 0], dtype=torch.int64, device=device
        )

        steps = [
            (
                "gate=1",
                True,
                verify_lens_open,
                (step1_ids, step1_logits, step1_seq_lens),
                [1, 3, STRIDE, 0],
            ),
            (
                "gate=0_reused_buffer",
                False,
                verify_lens_open,
                (step1_ids, step1_logits, step1_seq_lens),
                [0, 0, 0, 0],
            ),
            (
                "gate=1_updated_inputs",
                True,
                verify_lens_clamped,
                (step2_ids, step2_logits, step2_seq_lens),
                [4, 1, 1, 0],
            ),
        ]

        for label, armed, verify_lens, (ids, logits, seq_lens), expected_kv in steps:
            with self.subTest(step=label):
                static_input_ids.copy_(ids)
                static_logits.copy_(logits)
                static_seq_lens.copy_(seq_lens)

                # Fill relay and KV buffers with sentinels to detect stale or OOB writes.
                for epilogue, kv in ((fused, fused_kv), (separate, separate_kv)):
                    kv.captured_commit_lens.fill_(-9)
                    epilogue.future_relay.new_seq_lens.fill_(-17)
                    epilogue.future_relay.output_tokens.fill_(-17)
                    epilogue.begin_step(verify_lens, armed=armed)

                fused_graph.replay()
                separate_graph.replay()
                torch.npu.synchronize()

                expected_kv_tensor = torch.tensor(
                    expected_kv, dtype=torch.int32, device=device
                )
                torch.testing.assert_close(
                    fused_kv.captured_commit_lens, expected_kv_tensor, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    fused_kv.captured_commit_lens,
                    separate_kv.captured_commit_lens,
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    fused.future_relay.new_seq_lens,
                    separate.future_relay.new_seq_lens,
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    fused.future_relay.output_tokens,
                    separate.future_relay.output_tokens,
                    rtol=0,
                    atol=0,
                )

                fused_accept = fused.read_accept(BS)
                separate_accept = separate.read_accept(BS)
                torch.testing.assert_close(
                    fused_accept.num_correct_drafts,
                    separate_accept.num_correct_drafts,
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    fused_accept.bonus_tokens,
                    separate_accept.bonus_tokens,
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    fused_accept.accept_lens,
                    separate_accept.accept_lens,
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    fused_accept.new_seq_lens,
                    separate_accept.new_seq_lens,
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    fused_accept.tokens, separate_accept.tokens, rtol=0, atol=0
                )


if __name__ == "__main__":
    unittest.main()
