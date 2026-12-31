"""SGLANG_SIMULATE_ACC_LEN draws ignore the process RNG, so TP ranks draw alike."""

import random
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import dflash_worker_v2 as dflash_mod
from sglang.srt.speculative.dspark_components.dspark_verify import (
    DsparkVerifyEpilogue,
    TargetVerifyExecutor,
)
from sglang.srt.speculative.spec_utils import simulated_acc_len_generator
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _dspark_draw(monkeypatch):
    executor = TargetVerifyExecutor.__new__(TargetVerifyExecutor)
    executor.gamma = 5
    executor._simulate_acc_len = 3.5
    executor._simulated_num_correct_drafts = torch.zeros((1,), dtype=torch.int64)
    executor._simulated_acc_len_rng = simulated_acc_len_generator(17)
    executor._simulated_acc_len_draw = None
    executor._simulated_bonus_seed = None
    executor._sim_seed_cpu_buf = torch.empty((1,), dtype=torch.int64)
    executor._sim_seed_cpu_np = executor._sim_seed_cpu_buf.numpy()
    executor._sim_step_raw = None
    executor._sim_step_host_ring = None
    executor._sim_step_host_slots = None
    executor._sim_step_np_correct = None
    executor._sim_step_np_seed = None
    executor._sim_step_ring_idx = 0
    executor.verify_epilogue = None

    def draw():
        executor.begin_simulated_step()
        return (
            executor._simulated_num_correct_drafts.item(),
            executor._simulated_bonus_seed,
        )

    return draw


def _dflash_draw(monkeypatch):
    monkeypatch.setattr(dflash_mod, "SIMULATE_ACC_LEN", 2.5)
    worker = SimpleNamespace(
        _selector_sample=None,
        _tp_sync=SimpleNamespace(sync=lambda site, tensor: None),
        _use_triton_accept_bonus=False,
        _simulated_acc_len_rng=simulated_acc_len_generator(17),
        block_size=4,
    )

    def draw():
        return dflash_mod.DFlashWorkerV2._accept_block(
            worker,
            candidates=torch.tensor([[9, 1, 2, 3]]),
            next_token_logits=torch.zeros(1, 4, 8),
            sampling_info=SimpleNamespace(facts=SamplingFacts(all_greedy=True)),
            draft_input=object(),
            prefix_lens=torch.tensor([3]),
            bs=1,
        ).accept_lens.item()

    return draw


@pytest.mark.parametrize("make_draw", [_dspark_draw, _dflash_draw])
def test_ranks_draw_alike_whatever_else_reads_the_process_rng(make_draw, monkeypatch):
    ranks = [make_draw(monkeypatch) for _ in range(2)]
    draws = [[], []]
    for step in range(40):
        for rank, draw in enumerate(ranks):
            # rank 1 consumes the process RNG more often than rank 0
            random.seed(rank)
            torch.manual_seed(rank)
            for _ in range(rank * step):
                random.random()
                torch.rand(1)
            draws[rank].append(draw())
    assert draws[0] == draws[1]
    assert len(set(draws[0])) > 1


def test_lean_draw_matches_sample_simulated_acc_len():
    from sglang.srt.speculative.spec_utils import (
        SimulatedAccLenDraw,
        sample_simulated_acc_len,
    )

    for acc_len, method in (
        (3.51, "match-expected"),
        (3.0, "match-expected"),
        (1.0, "match-expected"),
        (float(6), "match-expected"),
        (3.51, "multinomial"),
    ):
        g_ref = simulated_acc_len_generator(4242)
        g_lean = simulated_acc_len_generator(4242)
        draw = SimulatedAccLenDraw(acc_len, method, 6)
        for _ in range(100):
            assert draw.acc_len(g_lean) == sample_simulated_acc_len(
                acc_len, method, 6, generator=g_ref
            )


def test_begin_sim_bonus_cache_invalidation():
    epilogue = DsparkVerifyEpilogue(
        max_bs=4,
        verify_num_draft_tokens=6,
        device="cpu",
        tp_sync=SimpleNamespace(sync=lambda site, t: None, enabled=lambda s: False),
        simulated_num_correct_drafts=torch.zeros((1,), dtype=torch.int64),
        simulate_fold=True,
    )
    temps = torch.tensor([0.7, 1.0], dtype=torch.float32)
    assert epilogue.begin_sim_bonus(2, temps) is True
    assert epilogue.sim_temperatures_buf[:2].tolist() == pytest.approx([0.7, 1.0])
    assert epilogue.begin_sim_bonus(2, temps) is False
    # Unchanged tensor skips copy; in-place edit bumps _version and updates buffer.
    temps[0] = 0.25
    assert epilogue.begin_sim_bonus(2, temps) is True
    assert epilogue.sim_temperatures_buf[:2].tolist() == pytest.approx([0.25, 1.0])
    # Greedy reset invalidates cache.
    assert epilogue.begin_sim_bonus(2, None) is True
    assert epilogue.begin_sim_bonus(2, None) is False
    assert epilogue.sim_temperatures_buf[:2].tolist() == [0.0, 0.0]
    assert epilogue.begin_sim_bonus(2, temps) is True
    assert epilogue.sim_temperatures_buf[:2].tolist() == pytest.approx([0.25, 1.0])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
