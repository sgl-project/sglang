"""When Ergo's MoE routing front stays off: a server feature reads or rewrites
the TopK module's routes, which the front bypasses (CPU only)."""

from sglang.srt.models import ergo


def test_front_off_when_topk_routes_are_read_or_rewritten(monkeypatch):
    from sglang.srt.environ import envs

    assert not ergo._routes_read_from_topk()
    with envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.override(True):
        assert ergo._routes_read_from_topk()
    with envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.override(True):
        assert ergo._routes_read_from_topk()
    for algorithm in ("fake", "lp"):
        monkeypatch.setattr(ergo, "_dispatch_algorithm", lambda: algorithm)
        assert ergo._routes_read_from_topk()
    monkeypatch.setattr(ergo, "_dispatch_algorithm", lambda: None)
    monkeypatch.setattr(ergo, "is_expert_remapping_enabled", lambda: True)
    assert ergo._routes_read_from_topk()
