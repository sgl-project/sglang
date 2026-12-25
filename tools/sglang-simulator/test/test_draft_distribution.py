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
    with pytest.raises(ValueError, match="cannot combine 'initial_histograms'"):
        CorrectDraftsDistribution(
            {
                "histogram": [1, 1],
                "initial_steps": 1,
                "initial_histogram": [1, 0],
                "initial_histograms": [[1, 0]],
            }
        )
    with pytest.raises(ValueError, match="nonempty initial_histograms"):
        CorrectDraftsDistribution({"histogram": [1, 1], "initial_histograms": []})
    with pytest.raises(ValueError, match="match steady width"):
        CorrectDraftsDistribution(
            {"histogram": [1, 1, 1], "initial_histograms": [[1, 0, 0], [1, 0]]}
        )


def test_per_step_initial_histograms_ramp_to_steady_state():
    dist = CorrectDraftsDistribution(
        {
            "initial_histograms": [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
            ],
            "histogram": [0, 0, 0, 1],
        },
        seed=11,
    )
    assert dist.max_correct_drafts == 3
    r1, r2 = SimpleNamespace(), SimpleNamespace()
    # Zero-cap calls must not consume prefix steps.
    assert dist.sample(0, r1) == 0
    assert [dist.sample(3, r1) for _ in range(6)] == [0, 1, 2, 3, 3, 3]
    assert [dist.sample(3, r2) for _ in range(4)] == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="requires a request"):
        dist.sample(3)


def test_bic_draft_profile_selection_and_trace_extraction(tmp_path):
    import json

    from sglang_simulator.tools.train_ml_time_predictor.draft_profile import (
        fit_draft_profile,
        fit_draft_profile_from_root,
        load_rids_file,
    )

    stationary = [[6] * 10 for _ in range(40)]
    fit_stat = fit_draft_profile(stationary, width=6, min_step_samples=20)
    assert fit_stat.kind == "pooled"

    two_phase = [[1, 1, 1, 6, 6, 6, 6, 6] for _ in range(50)]
    fit_two = fit_draft_profile(two_phase, width=6, min_step_samples=20)
    assert fit_two.kind == "two_phase"
    assert fit_two.config["initial_steps"] == 3

    ramping = [[1, 3, 6, 6, 6, 6, 6, 6] for _ in range(60)]
    fit_ramp = fit_draft_profile(ramping, width=6, min_step_samples=20)
    assert fit_ramp.kind == "per_step"
    assert len(fit_ramp.config["initial_histograms"]) == 2
    assert fit_ramp.config["initial_histograms"][0] == [60, 0, 0, 0, 0, 0]
    assert fit_ramp.config["initial_histograms"][1] == [0, 0, 60, 0, 0, 0]

    # Verify sparse verify_ct alignment, TP-peer dedup, and RID filtering.
    run_a = tmp_path / "run_a"
    run_a.mkdir()
    rows = []
    for req_idx in range(35):
        rid = f"req-{req_idx}"
        for step, committed in enumerate([1, 3, 5, 5, 5], start=1):
            rows.append(
                json.dumps(
                    {
                        "forward_mode": 5,
                        "step_id": req_idx * 10 + step,
                        "request_infos": [{"rid": rid}],
                        "committed": [committed],
                        "verify_ct": [step],
                    }
                )
            )
    # Extra request excluded by RID filter.
    rows.append(
        json.dumps(
            {
                "forward_mode": 5,
                "step_id": 9999,
                "request_infos": [{"rid": "dev-only"}],
                "committed": [2],
                "verify_ct": [1],
            }
        )
    )
    (run_a / "TP0.schedule_batch.jsonl").write_text("\n".join(rows) + "\n")
    rids_file = tmp_path / "fit_rids.jsonl"
    rids_file.write_text(
        "\n".join(json.dumps({"rid": f"req-{i}"}) for i in range(35)) + "\n"
    )
    allowed = load_rids_file(rids_file)
    assert len(allowed) == 35
    fit_disk = fit_draft_profile_from_root(
        run_a, allowed_rids=allowed, min_step_samples=20
    )
    assert fit_disk is not None
    assert fit_disk.kind == "per_step"
    assert fit_disk.matched_rids == 35
    assert fit_disk.width == 5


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


def test_draft_profile_preserves_width_excludes_plain_decode_and_filters_rids_first(
    tmp_path,
):
    import json

    from sglang_simulator.tools.train_ml_time_predictor.draft_profile import (
        fit_draft_profile_from_root,
    )

    # 1. All-1-token verify with explicit verify_width=6 preserves 6 bins; omitting
    # verify_width without an explicit width override yields None, while explicit
    # width=6 recovers the 6-bin profile on legacy files.
    all_one = tmp_path / "all_one"
    all_one.mkdir()
    rows_no_width = [
        json.dumps(
            {
                "forward_mode": 5,
                "step_id": i,
                "request_infos": [{"rid": f"r-{i}"}],
                "committed": [1],
                "verify_ct": [1],
            }
        )
        for i in range(2)
    ]
    (all_one / "TP0.schedule_batch.jsonl").write_text("\n".join(rows_no_width) + "\n")
    assert fit_draft_profile_from_root(all_one) is None
    fit_explicit = fit_draft_profile_from_root(all_one, width=6)
    assert fit_explicit is not None
    assert fit_explicit.config == [2, 0, 0, 0, 0, 0]

    rows_with_width = [
        json.dumps(
            {
                "forward_mode": 5,
                "step_id": i,
                "verify_width": 6,
                "request_infos": [{"rid": f"r-{i}"}],
                "committed": [1],
                "verify_ct": [1],
            }
        )
        for i in range(2)
    ]
    (all_one / "TP0.schedule_batch.jsonl").write_text("\n".join(rows_with_width) + "\n")
    fit_recorded = fit_draft_profile_from_root(all_one)
    assert fit_recorded is not None
    assert fit_recorded.config == [2, 0, 0, 0, 0, 0]

    # 2. Mixing 16 plain decode steps (forward_mode=2, verify_ct=0) with 1 spec verify
    # step committing 4 tokens must exclude plain decode rather than adding 16 to bin 0.
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    mixed_rows = [
        json.dumps(
            {
                "forward_mode": 2,
                "step_id": i,
                "request_infos": [{"rid": f"plain-{i}"}],
                "committed": [1],
                "verify_ct": [0],
            }
        )
        for i in range(16)
    ]
    mixed_rows.append(
        json.dumps(
            {
                "forward_mode": 5,
                "step_id": 100,
                "verify_width": 4,
                "request_infos": [{"rid": "spec-0"}],
                "committed": [4],
                "verify_ct": [1],
            }
        )
    )
    # Excluded RID with verify_width=8 must not widen the retained width (4).
    mixed_rows.append(
        json.dumps(
            {
                "forward_mode": 5,
                "step_id": 101,
                "verify_width": 8,
                "request_infos": [{"rid": "excluded-rid"}],
                "committed": [8],
                "verify_ct": [1],
            }
        )
    )
    (mixed / "TP0.schedule_batch.jsonl").write_text("\n".join(mixed_rows) + "\n")
    fit_mixed = fit_draft_profile_from_root(
        mixed, allowed_rids={"spec-0", *(f"plain-{i}" for i in range(16))}
    )
    assert fit_mixed is not None
    assert fit_mixed.width == 4
    assert fit_mixed.num_steps == 1
    assert fit_mixed.config == [0, 0, 0, 1]


@pytest.mark.parametrize("recorded, committed", [(6, 2), (None, 5)])
def test_draft_profile_rejects_conflicting_width(tmp_path, recorded, committed):
    import json

    from sglang_simulator.tools.train_ml_time_predictor.draft_profile import (
        fit_draft_profile_from_root,
    )

    row = {
        "forward_mode": 2,
        "request_infos": [{"rid": "r"}],
        "verify_ct": [1],
        "committed": [committed],
    }
    if recorded is not None:
        row["verify_width"] = recorded
    path = tmp_path / "TP0.schedule_batch.jsonl"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="verify_width"):
        fit_draft_profile_from_root(path, width=4)
