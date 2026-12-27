from sglang.srt.fault_tolerance.ft_state import FaultToleranceState as State


def test_ft_mask_expands_dp_slots_to_physical_ranks():
    state = State(dp_size=2, strategy="pause", max_world_size=6, attn_replica_size=2)
    assert state.expected_dp_mask == [True, True, False]
    mask = state.expand_dp_mask_to_global_rank_mask([True, False, False])
    assert mask == [True] * 2 + [False] * 4
