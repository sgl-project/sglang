"""Unit tests for CorrectDraftsDistribution (flat, profiles, and 2-phase initial steps)."""

from types import SimpleNamespace

import pytest
from sglang_simulator.simulation.draft import CorrectDraftsDistribution


def test_flat_list_and_request_profiles_backwards_compat():
    flat = CorrectDraftsDistribution([0.0, 0.0, 1.0], seed=0)
    assert flat.enabled
    assert flat.max_correct_drafts == 2
    assert flat.sample(3) == 2
    assert flat.sample(1) == 1

    prof = CorrectDraftsDistribution(
        {"request_profiles": [[1, 0, 0], [0, 0, 1]]}, seed=0
    )
    assert prof.max_correct_drafts == 2
    r1, r2 = SimpleNamespace(), SimpleNamespace()
    draws = {prof.sample(2, r1), prof.sample(2, r2)}
    assert draws == {0, 2}
    # Subsequent draws stay pinned to the same request profile.
    assert prof.sample(2, r1) == prof.sample(2, r1)


def test_two_phase_initial_steps_transition_to_steady_state():
    dist = CorrectDraftsDistribution(
        {
            "initial_steps": 4,
            "initial_histogram": [1, 0, 0, 0],
            "histogram": [0, 0, 0, 1],
        },
        seed=7,
    )
    assert dist.max_correct_drafts == 3

    short_req = SimpleNamespace()
    assert [dist.sample(3, short_req) for _ in range(4)] == [0, 0, 0, 0]

    long_req = SimpleNamespace()
    seq = [dist.sample(3, long_req) for _ in range(10)]
    assert seq == [0, 0, 0, 0, 3, 3, 3, 3, 3, 3]


def test_two_phase_initial_steps_with_request_profiles():
    dist = CorrectDraftsDistribution(
        {
            "initial_steps": 2,
            "initial_histogram": [0, 1, 0, 0],
            "request_profiles": [[0, 0, 1, 0], [0, 0, 0, 1]],
        },
        seed=3,
    )
    r1, r2 = SimpleNamespace(), SimpleNamespace()
    assert [dist.sample(3, r1) for _ in range(2)] == [1, 1]
    assert [dist.sample(3, r2) for _ in range(2)] == [1, 1]
    steady = {dist.sample(3, r1), dist.sample(3, r2)}
    assert steady == {2, 3}


def test_step_ranges_and_step_profiles_distribution():
    dist = CorrectDraftsDistribution(
        {
            "step_ranges": [
                {"end_step": 2, "histogram": [1, 0, 0, 0]},
                {"end_step": 5, "histogram": [0, 1, 0, 0]},
            ],
            "histogram": [0, 0, 0, 1],
        },
        seed=5,
    )
    assert dist.max_correct_drafts == 3
    req = SimpleNamespace()
    assert [dist.sample(3, req) for _ in range(7)] == [0, 0, 1, 1, 1, 3, 3]
    # Zero-cap calls must not advance step counter.
    r_cap = SimpleNamespace()
    assert dist.sample(0, r_cap) == 0
    assert [dist.sample(3, r_cap) for _ in range(3)] == [0, 0, 1]

    prof = CorrectDraftsDistribution(
        {
            "step_profiles": [
                {
                    "step_ranges": [{"end_step": 2, "histogram": [1, 0, 0, 0]}],
                    "histogram": [0, 1, 0, 0],
                },
                {
                    "step_ranges": [{"end_step": 2, "histogram": [0, 0, 1, 0]}],
                    "histogram": [0, 0, 0, 1],
                },
            ]
        },
        seed=9,
    )
    assert prof.max_correct_drafts == 3
    r1, r2 = SimpleNamespace(), SimpleNamespace()
    s1 = [prof.sample(3, r1) for _ in range(4)]
    s2 = [prof.sample(3, r2) for _ in range(4)]
    assert {tuple(s1), tuple(s2)} == {(0, 0, 1, 1), (2, 2, 3, 3)}

    with pytest.raises(ValueError, match="cannot combine 'step_profiles'"):
        CorrectDraftsDistribution(
            {"step_profiles": [{"histogram": [1, 1]}], "histogram": [1, 1]}
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        CorrectDraftsDistribution(
            {
                "step_ranges": [
                    {"end_step": 4, "histogram": [1, 0]},
                    {"end_step": 4, "histogram": [0, 1]},
                ],
                "histogram": [1, 1],
            }
        )


def test_two_phase_validation_errors():
    with pytest.raises(ValueError, match="unsupported keys"):
        CorrectDraftsDistribution({"histogram": [1, 1], "bogus": 1})
    with pytest.raises(ValueError, match="exactly one"):
        CorrectDraftsDistribution({"histogram": [1, 1], "request_profiles": [[1, 1]]})
    with pytest.raises(
        ValueError, match="both 'initial_steps' and 'initial_histogram'"
    ):
        CorrectDraftsDistribution({"histogram": [1, 1], "initial_steps": 5})
    with pytest.raises(ValueError, match="positive int"):
        CorrectDraftsDistribution(
            {"histogram": [1, 1], "initial_steps": True, "initial_histogram": [1, 1]}
        )
    with pytest.raises(ValueError, match="match steady width"):
        CorrectDraftsDistribution(
            {
                "histogram": [0.1, 0.2, 0.7],
                "initial_steps": 5,
                "initial_histogram": [0.5, 0.5],
            }
        )


@pytest.mark.parametrize(
    "mode,expected",
    [("untracked", 3), ("verify", 3), ("decode", 2), ("overlap", 1)],
)
def test_reserve_correct_drafts_respects_decode_boundaries(mode, expected):
    from unittest.mock import patch

    import torch
    from sglang_simulator.simulation.sglang.sgl_kernel_hook import (
        install_load_utils_stub,
    )
    from sglang_simulator.simulation.sglang.speculative import reserve_correct_drafts

    install_load_utils_stub()

    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.decode_tracking import DecodeBoundaries, DecodeTracking
    from sglang.srt.runtime_context import get_context

    # At length five, three more tokens fit on the page. Ordinary decode
    # owns the crossing at eight, and overlap also reserves the step before it.
    req = SimpleNamespace(
        origin_input_ids=[1] * 5,
        sampling_params=SimpleNamespace(max_new_tokens=16),
        grammar=None,
        return_logprob=False,
        beam_group=None,
    )
    lengths = torch.tensor([5])
    batch = ScheduleBatch(
        reqs=[req],
        tree_cache=SimpleNamespace(page_size=8),
        token_to_kv_pool_allocator=SimpleNamespace(page_size=8),
        req_pool_indices=torch.tensor([0]),
        seq_lens=lengths,
        seq_lens_cpu=lengths,
        device="cpu",
    )
    if mode == "verify":
        batch.decode_tracking = DecodeTracking((0,))
    elif mode in ("decode", "overlap"):
        batch.decode_tracking = DecodeTracking(
            (0,),
            DecodeBoundaries(
                mask=(False,),
                steps=(1,),
                lazy=False,
            ),
        )

    distribution = CorrectDraftsDistribution([0, 0, 0, 1])
    group = SimpleNamespace(rank_in_group=0, world_size=1)
    with (
        get_context().override_server_args(
            mamba_track_interval=8,
            _mamba_cache_chunk_size=8,
            disable_overlap_schedule=mode != "overlap",
        ),
        patch("sglang.srt.mem_cache.allocation.alloc_for_spec_decode") as allocate,
    ):
        assert reserve_correct_drafts(batch, distribution, None, group) == [expected]
        assert allocate.call_args.kwargs["num_needed_tokens"] == expected


def test_simulation_server_args_supports_dflash(monkeypatch):
    from sglang_simulator.simulation.manager import ConfigManager
    from sglang_simulator.simulation.sglang import parallel as parallel_mod

    dist = CorrectDraftsDistribution([0.05] * 7 + [0.65], seed=0)
    assert dist.max_correct_drafts == 7
    monkeypatch.setattr(
        ConfigManager,
        "get_correct_drafts_distribution",
        classmethod(lambda cls, seed=0: dist),
    )
    monkeypatch.setattr(parallel_mod, "_simulation_parallel_args", lambda args: args)

    args = SimpleNamespace(
        speculative_algorithm="DFLASH",
        speculative_eagle_topk=None,
        speculative_num_steps=None,
        speculative_num_draft_tokens=8,
        speculative_draft_model_path="/tmp/dflash",
        enable_mixed_chunk=True,
    )
    resolved = parallel_mod.simulation_server_args(args)
    assert resolved._simulator_verify_width == 8
    assert resolved.speculative_algorithm is None
    assert resolved.speculative_draft_model_path is None
    assert resolved.speculative_num_draft_tokens is None
    assert resolved.speculative_num_steps is None
    assert resolved.enable_mixed_chunk is False

    # Width smaller than histogram max_correct_drafts + 1 must fail.
    too_narrow = SimpleNamespace(
        speculative_algorithm="DFLASH",
        speculative_eagle_topk=None,
        speculative_num_steps=None,
        speculative_num_draft_tokens=4,
        speculative_draft_model_path="/tmp/dflash",
        enable_mixed_chunk=False,
    )
    with pytest.raises(ValueError, match="Speculative verify width"):
        parallel_mod.simulation_server_args(too_narrow)

    # Unsupported algorithm still fails.
    bad_algo = SimpleNamespace(
        speculative_algorithm="NGRAM",
        speculative_eagle_topk=None,
        speculative_num_steps=None,
        speculative_num_draft_tokens=8,
        speculative_draft_model_path=None,
        enable_mixed_chunk=False,
    )
    with pytest.raises(ValueError, match="NEXTN/EAGLE/DFLASH"):
        parallel_mod.simulation_server_args(bad_algo)
