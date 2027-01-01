# Reference: https://github.com/feifeibear/long-context-attention/blob/main/yunchang/globals.py


from .group_coordinator import new_device_group


class Singleton:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(Singleton, cls).__new__(cls, *args, **kwargs)
        return cls._instance


class ProcessGroupSingleton(Singleton):
    def __init__(self):
        self.ULYSSES_PG = None
        self.RING_PG = None
        self.KV_GATHER_PG = None


PROCESS_GROUP = ProcessGroupSingleton()


def set_seq_parallel_pg_by_sp_groups(
    sp_ulysses_degree,
    sp_ring_degree,
    rank: int,
    sp_groups: list[list[int]],
    use_ulysses_low: bool = True,
    sp_kv_gather_degree: int = 1,
):
    """Create Ulysses, Ring, and K/V-gather process groups inside each SP group.

    Ring and K/V-gather occupy the same outer sequence-sharding slot and are
    mutually exclusive. When ``sp_kv_gather_degree == sp_ulysses_degree == len(sp_ranks)``
    (the 1D ``sp=2`` auto-default alias), ``KV_GATHER_PG`` aliases ``ULYSSES_PG``
    so non-``USPAttention`` models and causal/sparse fallbacks keep a full-SP
    Ulysses group without allocating a second communicator.
    """
    assert not (sp_ring_degree > 1 and sp_kv_gather_degree > 1), (
        f"sp_ring_degree ({sp_ring_degree}) and sp_kv_gather_degree "
        f"({sp_kv_gather_degree}) are mutually exclusive"
    )

    is_1d_kv_gather_alias = (
        sp_kv_gather_degree > 1
        and sp_ring_degree == 1
        and sp_ulysses_degree == sp_kv_gather_degree
        and bool(sp_groups)
        and len(sp_groups[0]) == sp_kv_gather_degree
    )
    outer_degree = 1 if is_1d_kv_gather_alias else sp_ring_degree * sp_kv_gather_degree
    sp_degree = sp_ulysses_degree * outer_degree
    assert sp_degree > 0
    assert all(len(g) == sp_degree for g in sp_groups), (
        f"Each SP group must have size {sp_degree}, got sizes {[len(g) for g in sp_groups]}"
    )

    ulysses_pg = None
    outer_pg = None
    singleton_pg = None

    num_ulysses_pgs = outer_degree
    num_outer_pgs = sp_ulysses_degree

    def _map_indices_to_ranks(ranks: list[int], indices: list[int]) -> list[int]:
        return [ranks[i] for i in indices]

    # Create groups in the exact same order on all global ranks.
    for sp_ranks in sp_groups:
        if use_ulysses_low:
            for i in range(num_ulysses_pgs):
                idx = list(range(i * sp_ulysses_degree, (i + 1) * sp_ulysses_degree))
                ulysses_ranks = _map_indices_to_ranks(sp_ranks, idx)
                group = new_device_group(ulysses_ranks)
                if rank in ulysses_ranks:
                    ulysses_pg = group

            for i in range(num_outer_pgs):
                idx = list(range(i, sp_degree, num_outer_pgs))
                outer_ranks = _map_indices_to_ranks(sp_ranks, idx)
                group = new_device_group(outer_ranks)
                if rank in outer_ranks:
                    outer_pg = group
        else:
            for i in range(num_outer_pgs):
                idx = list(range(i * outer_degree, (i + 1) * outer_degree))
                outer_ranks = _map_indices_to_ranks(sp_ranks, idx)
                group = new_device_group(outer_ranks)
                if rank in outer_ranks:
                    outer_pg = group

            for i in range(num_ulysses_pgs):
                idx = list(range(i, sp_degree, num_ulysses_pgs))
                ulysses_ranks = _map_indices_to_ranks(sp_ranks, idx)
                group = new_device_group(ulysses_ranks)
                if rank in ulysses_ranks:
                    ulysses_pg = group

        if outer_degree > 1:
            # The inactive outer slot needs a singleton (gloo) group.
            for r in sp_ranks:
                group = new_device_group([r])
                if rank == r:
                    singleton_pg = group

    PROCESS_GROUP.ULYSSES_PG = ulysses_pg
    if is_1d_kv_gather_alias:
        PROCESS_GROUP.RING_PG = outer_pg
        PROCESS_GROUP.KV_GATHER_PG = ulysses_pg
    elif sp_kv_gather_degree > 1:
        PROCESS_GROUP.RING_PG = singleton_pg
        PROCESS_GROUP.KV_GATHER_PG = outer_pg
    else:
        PROCESS_GROUP.RING_PG = outer_pg
        PROCESS_GROUP.KV_GATHER_PG = singleton_pg if outer_degree > 1 else outer_pg
