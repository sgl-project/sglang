import unittest
from types import SimpleNamespace

import torch

from sglang.srt.beam_search.batch_tail import BeamTail, BeamTailEntry
from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.beam_search.logits_capture import capture_pre_sample_logits
from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
from sglang.srt.beam_search.trie_constraint import BeamTrieConstraint
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

TOKEN_START = 1000
CODEBOOK = 16
BEAM = 8
PROMPT_LEN = 5
NUM_GROUPS = 2
VOCAB = TOKEN_START + 3 * CODEBOOK + 7


class _Req(SimpleNamespace):
    """Weak-referenceable, as BeamGroup holds a real Req."""


class _ReqToTokenPool:
    def __init__(self):
        self.device = torch.device("cuda")
        self.req_to_token = torch.arange(
            64 * 32, dtype=torch.int32, device="cuda"
        ).view(64, 32)
        self._next_row = NUM_GROUPS

    def alloc_rows(self, n):
        rows = list(range(self._next_row, self._next_row + n))
        self._next_row += n
        return rows

    def available_size(self):
        return 64 - self._next_row


class _Storage:
    def __init__(self, pool):
        self.take_rows = pool.alloc_rows


class _DenseModelConfig:
    hf_config = SimpleNamespace()
    model_path = ""
    vocab_size = 0
    revision = None
    is_draft_model = False


class _FutureMap:
    def __init__(self):
        self.tokens = torch.zeros(64, dtype=torch.int64, device="cuda")

    def stash(self, rows, payload):
        self.tokens[rows] = payload.bonus_tokens


def _setup(with_trie=True):
    def full(*shape):
        return torch.ones(shape, dtype=torch.bool, device="cuda")

    trie = (
        None
        if not with_trie
        else BeamTrieConstraint(
            config=TrieOutputHeadConfig(
                tensor_path="",
                token_start=TOKEN_START,
                codebook_size=CODEBOOK,
                num_codebooks=3,
            ),
            root_mask=full(CODEBOOK),
            level1_masks=full(CODEBOOK, CODEBOOK),
            level2_masks=full(CODEBOOK * CODEBOOK, CODEBOOK),
            level2_sparse=None,
            level_cardinalities=(CODEBOOK, CODEBOOK * CODEBOOK, CODEBOOK**3),
        )
    )
    pool = _ReqToTokenPool()
    coordinator = BeamCoordinator(
        model_config=_DenseModelConfig,
        spec_algorithm=None,
        dllm_enabled=False,
        max_req_len=0,
        req_to_token_pool=pool,
        token_to_kv_pool_allocator=SimpleNamespace(storage=_Storage(pool)),
        tree_cache=None,
        future_map=_FutureMap(),
        trie_constraint=trie,
    )
    reqs = []
    for row in range(NUM_GROUPS):
        group = BeamGroup(
            beam_width=BEAM, max_new_tokens=3, device="cuda", device_history=True
        )
        if with_trie:
            group.trie_prefix_codes = torch.empty(
                (1, 0), dtype=torch.int64, device="cuda"
            )
        group.prompt_len = PROMPT_LEN
        req = _Req(
            beam_group=group,
            kv=ReqKvInfo(
                req_pool_idx=row,
                kv_committed_len=PROMPT_LEN,
                kv_allocated_len=PROMPT_LEN,
            ),
            output_ids=[],
        )
        group.leader = req
        reqs.append(req)
    return coordinator, reqs


def _forward(mode, rows, width, with_normalizer):
    generator = torch.Generator(device="cuda").manual_seed(rows + width)
    logits = torch.randn((rows, width), generator=generator, device="cuda")
    output = LogitsProcessorOutput(next_token_logits=logits.to(torch.bfloat16))
    if with_normalizer:
        output.beam_normalizer = torch.randn(
            (rows, 2), generator=generator, device="cuda"
        ).abs()
    forward_batch = SimpleNamespace(
        forward_mode=mode, positions=torch.zeros(rows, device="cuda")
    )
    return output, forward_batch


def _run_request_steps(coordinator, reqs, with_trie=True):
    batch = SimpleNamespace(beam_tail=None, forward_mode=ForwardMode.EXTEND, reqs=reqs)
    output, forward_batch = _forward(ForwardMode.EXTEND, NUM_GROUPS, VOCAB, False)
    capture_pre_sample_logits(batch, forward_batch, output)
    for pos, req in enumerate(reqs):
        coordinator.select_leader_prefill(req, pos, output, tick=0)

    for tick in (1, 2):
        for req in reqs:
            req.kv.kv_committed_len = PROMPT_LEN + tick
        members = BEAM - 1
        batch = SimpleNamespace(
            beam_tail=BeamTail(
                num_base_rows=NUM_GROUPS,
                entries=[
                    BeamTailEntry(req.beam_group, i, i * members, (i + 1) * members)
                    for i, req in enumerate(reqs)
                ],
            ),
            forward_mode=ForwardMode.DECODE,
            reqs=reqs,
            forward_iter=tick,
        )
        # The trie head hands the selection codebook logits and their normalizer.
        output, forward_batch = _forward(
            ForwardMode.DECODE,
            NUM_GROUPS * BEAM,
            CODEBOOK if with_trie else VOCAB,
            with_trie,
        )
        capture_pre_sample_logits(batch, forward_batch, output)
        coordinator.select_and_relay_decode(batch, output)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestBeamLaunchHalf(CustomTestCase):
    def test_full_vocab_lse_preserves_scores_under_graph_replay(self):
        from sglang.kernels.ops.sampling.beam_selection import beam_logsumexp

        logits = torch.zeros((8, 151936 + 17), device="cuda")[:, :151936]
        for _ in range(3):
            beam_logsumexp(logits[:1])
            beam_logsumexp(logits[1:])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            leader_lse = beam_logsumexp(logits[:1])
            tail_lse = beam_logsumexp(logits[1:])
        for seed in (42, 43, 44):
            generator = torch.Generator(device="cuda").manual_seed(seed)
            logits.zero_()
            logits[:, :8] = (
                torch.randn((8, 8), device="cuda", generator=generator) * 1e-6 + 1
            )
            graph.replay()
            actual = torch.cat((leader_lse, tail_lse))
            expected = torch.cat(
                [
                    torch.logsumexp(piece, -1, keepdim=True)
                    for piece in (logits[:1], logits[1:])
                ]
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            actual_order = (logits[:, :8] - actual).flatten().topk(8).indices
            expected_order = (logits[:, :8] - expected).flatten().topk(8).indices
            self.assertTrue(torch.equal(actual_order, expected_order))

    def test_beam_launch_half_never_syncs_the_host(self):
        """Capture, selection, spawn, KV remap and relay issue no host sync."""
        _run_request_steps(*_setup())
        torch.cuda.synchronize()
        coordinator, reqs = _setup()
        torch.cuda.set_sync_debug_mode("error")
        try:
            _run_request_steps(coordinator, reqs)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        for req in reqs:
            group = req.beam_group
            self.assertEqual(group.num_generated, 3)
            self.assertEqual(len(group._pending_steps), 3)

    def test_selection_without_a_trie_never_syncs_the_host(self):
        """Selection from whole-vocabulary logits issues no host sync, on the
        default path and with the fast selection."""
        for use_fast_selection in (False, True):
            with self.subTest(use_fast_selection=use_fast_selection):
                with envs.SGLANG_USE_BEAM_FAST_VOCAB_SELECTION.override(
                    use_fast_selection
                ):
                    # The first call compiles the kernel.
                    _run_request_steps(*_setup(with_trie=False), with_trie=False)
                    torch.cuda.synchronize()
                    coordinator, reqs = _setup(with_trie=False)
                torch.cuda.set_sync_debug_mode("error")
                try:
                    _run_request_steps(coordinator, reqs, with_trie=False)
                finally:
                    torch.cuda.set_sync_debug_mode("default")
                for req in reqs:
                    self.assertEqual(req.beam_group.num_generated, 3)


if __name__ == "__main__":
    unittest.main()
