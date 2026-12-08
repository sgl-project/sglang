"""SGLANG_OPT_DSV41_DSPARK_SIM_DRAW_AHEAD: the simulated acceptance draw and the sim
bonus seed move before the draft launch. They read only the server-seeded generator,
the batch size and the request temperatures, so the ahead order writes exactly what
the after-draft order wrote; with real acceptance the switch is inert."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.speculative.dspark_components import dspark_worker_v2 as worker_mod
from sglang.srt.speculative.dspark_components.dspark_verify import (
    DsparkVerifyEpilogue,
    TargetVerifyExecutor,
)
from sglang.srt.speculative.spec_utils import simulated_acc_len_generator
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

GAMMA, BS = 5, 3


def _worker():
    correct_len = torch.zeros((1,), dtype=torch.int64)
    epilogue = DsparkVerifyEpilogue(
        max_bs=BS + 1,
        verify_num_draft_tokens=GAMMA + 1,
        device="cpu",
        tp_sync=SimpleNamespace(sync=lambda site, t: None, enabled=lambda s: False),
        simulated_num_correct_drafts=correct_len,
        simulate_fold=True,
    )
    executor = TargetVerifyExecutor.__new__(TargetVerifyExecutor)
    executor.gamma = GAMMA
    executor._simulate_acc_len = 3.51
    executor._simulated_num_correct_drafts = correct_len
    executor._simulated_acc_len_rng = simulated_acc_len_generator(1234)
    executor._simulated_bonus_seed = None
    executor.verify_epilogue = epilogue
    w = worker_mod.DSparkWorkerV2.__new__(worker_mod.DSparkWorkerV2)
    w._verify_executor = executor
    w.num_sim_draws_ahead = 0
    return w


def _draft_stand_in():
    # The draft's host path draws no host randomness; device work is order-free here.
    torch.ones(4, 4) @ torch.ones(4, 4)


def _snapshot(w):
    e = w._verify_executor.verify_epilogue
    return (
        int(w._verify_executor._simulated_num_correct_drafts.item()),
        int(e.sim_seed_buf.item()),
        e.sim_temperatures_buf[:BS].tolist(),
    )


def _temps(step):
    # Greedy (no bonus temperature) and sampled steps interleaved.
    return None if step % 3 == 0 else torch.tensor([0.7, 1.0, 0.3]) + step / 100


def test_ahead_matches_after_draft():
    steps = 40
    after, w = [], _worker()
    for step in range(steps):
        _draft_stand_in()
        w._verify_executor.begin_simulated_step()
        temps = _temps(step)
        w._verify_executor.verify_epilogue.begin_sim_bonus(BS, temps)
        after.append(_snapshot(w))

    ahead, w = [], _worker()
    for step in range(steps):
        temps = _temps(step)
        info = None if temps is None else SimpleNamespace(temperatures=temps)
        w._begin_simulated_step_ahead()
        _draft_stand_in()
        w._write_simulated_step(bs=BS, simulate_bonus_sampling_info=info)
        ahead.append(_snapshot(w))

    assert ahead == after
    assert len({s[0] for s in after}) > 1  # the draw really varies across steps
    assert w.num_sim_draws_ahead == steps


def test_lean_draw_matches_sample_simulated_acc_len():
    from sglang.srt.speculative.spec_utils import (
        SimulatedAccLenDraw,
        sample_simulated_acc_len,
    )

    for acc_len, method in (
        (3.51, "match-expected"),
        (3.0, "match-expected"),
        (1.0, "match-expected"),
        (float(GAMMA + 1), "match-expected"),
        (3.51, "multinomial"),
    ):
        g_ref = simulated_acc_len_generator(4242)
        g_lean = simulated_acc_len_generator(4242)
        draw = SimulatedAccLenDraw(acc_len, method, GAMMA + 1)
        for _ in range(100):
            assert draw.acc_len(g_lean) == sample_simulated_acc_len(
                acc_len, method, GAMMA + 1, generator=g_ref
            )


def test_begin_sim_bonus_cache_invalidation():
    epilogue = DsparkVerifyEpilogue(
        max_bs=4,
        verify_num_draft_tokens=GAMMA + 1,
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


def test_pinned_small_d2h_ring_roundtrip():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from sglang.srt.managers.utils import PinnedSmallD2HRing

    ring = PinnedSmallD2HRing()
    stream = torch.cuda.current_stream()
    outputs = []
    for step in range(4):
        slot = ring.next_slot()
        t = torch.tensor(
            [step * 10 + i for i in range(6)], device="cuda", dtype=torch.int64
        )
        outputs.append(ring.copy(slot, "next_token_ids", t, stream))
    torch.cuda.synchronize()
    for step, host in enumerate(outputs):
        assert host.is_pinned()
        assert host.tolist() == [step * 10 + i for i in range(6)]
    # Growing shape allocates a larger pinned slot without corrupting values.
    slot = ring.next_slot()
    big = torch.arange(128, device="cuda", dtype=torch.int64)
    host_big = ring.copy(slot, "next_token_ids", big, stream)
    torch.cuda.synchronize()
    assert host_big.tolist() == list(range(128))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
