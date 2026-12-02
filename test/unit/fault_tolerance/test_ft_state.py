from sglang.srt.fault_tolerance.ft_state import FaultToleranceState


def test_ft_mask_expands_dp_slots_to_physical_ranks():
    state = FaultToleranceState(
        dp_size=2, strategy="pause", max_world_size=6, attn_replica_size=2
    )
    assert state.expected_dp_mask == [True, True, False]
    assert (
        state.expand_dp_mask_to_global_rank_mask([True, False, False])
        == [True] * 2 + [False] * 4
    )
