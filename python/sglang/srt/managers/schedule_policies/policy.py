from enum import Enum


class SchedulePolicy(Enum):
    """Whether a policy ranks with prefix matches is its ranker's ``match_plan``."""

    LPM = "lpm"  # longest prefix match
    DFS_WEIGHT = "dfs-weight"  # depth-first search weighting
    HRRN = "hrrn"  # highest response ratio next, token-based aging
    SHORTEST_PREFILL_FIRST = "shortest-prefill-first"
    UNIBOOST = "uniboost"  # tail-aware admission boosting (UniBoost)
    FCFS = "fcfs"  # first come first serve
    LATENCY_TIERS = "latency-tiers"
    LOF = "lof"  # longest output first
    RANDOM = "random"
    ROUTING_KEY = "routing-key"  # prioritize by routing key frequency in running batch
