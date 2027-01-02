from sglang_simulator.simulation.types import RequestStats


class RequestStatsManager:
    """Shared request statistics manager for `Scheduler` and `HicacheController`."""

    def __init__(self):
        self.stats: dict[str, RequestStats] = {}

    def start(self, rid: str) -> RequestStats:
        self.stats[rid] = RequestStats(rid=rid)
        return self.stats[rid]

    def get_req_stats(self, rid: str) -> RequestStats:
        # Late cache notifications and redundant overlap steps must not recreate
        # a completed request.
        return self.stats.get(rid) or RequestStats(rid=rid)


request_stats_manager = RequestStatsManager()
