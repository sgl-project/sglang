"""CPU contract tests of the sgl-router policy binding; no SGLang engine starts."""

import json

import pytest
from sgl_router_policy import PyRouter


def pools():
    return (
        [(f"http://node-{i}:30000", 0) for i in range(2)],
        [(f"http://node-{i}:30001", 0) for i in range(2)],
    )


def request(time=0, **extra):
    return json.dumps(
        dict(
            created_time=time,
            input_length=4,
            output_length=2,
            tokens=[1, 2, 3, 4],
            **extra,
        )
    )


@pytest.mark.parametrize(
    "policy",
    ["round_robin", "random", "power_of_two", "load_based", "session_aware", "sticky"],
)
def test_native_policies_keep_pd_pools_separate(policy):
    router = PyRouter(policy, "legacy_host_affinity")
    p, d = pools()
    for i in range(12):
        prefill, decode = router.route(p, d, request(i))
        assert 0 <= prefill < 2
        assert decode == prefill


def test_round_robin_resets_only_with_new_router():
    p, d = pools()
    router = PyRouter("round_robin", "legacy_host_affinity")
    assert [router.route(p, d, request(i)) for i in range(4)] == [(0, 0), (1, 1)] * 2
    assert PyRouter("round_robin", "legacy_host_affinity").route(p, d, request()) == (
        0,
        0,
    )


def test_load_release_changes_native_choice():
    router = PyRouter("load_based", "power_of_two")
    p, d = pools()
    p[0] = (p[0][0], 8)
    d[0] = (d[0][0], 8)
    assert router.route(p, d, request()) == (1, 1)
    p[0], p[1] = (p[0][0], 0), (p[1][0], 8)
    d[0], d[1] = (d[0][0], 0), (d[1][0], 8)
    assert router.route(p, d, request(1)) == (0, 0)


@pytest.mark.parametrize("policy", ["fused_score", "score_policy"])
def test_explicit_fused_load_terms(policy):
    router = PyRouter(policy, "power_of_two", ["--fuse", "load_based=1.0"])
    p, d = pools()
    assert all(0 <= index < 2 for index in router.route(p, d, request()))


def test_cache_input_is_required_not_invented():
    router = PyRouter("cache_aware")
    p, d = pools()
    with pytest.raises(ValueError, match="prefix snapshot"):
        router.route(p, d, request())
    prefix = {"query_blocks": 1, "matches": {}}
    assert all(0 <= index < 2 for index in router.route(p, d, request(prefix=prefix)))


def test_cache_snapshot_prefers_the_prefix_owner():
    router = PyRouter("cache_aware", "legacy_host_affinity")
    p, d = pools()
    req = json.dumps(
        {
            "created_time": 0,
            "input_length": 2048,
            "output_length": 2,
            "tokens": [1] * 2048,
            "prefix": {"query_blocks": 8, "matches": {p[1][0]: 8}},
        }
    )
    assert router.route(p, d, req) == (1, 1)


def test_sticky_uses_virtual_time_and_case_insensitive_headers():
    router = PyRouter(
        "sticky",
        "legacy_host_affinity",
        ["--sticky-idle-secs", "2", "--sticky-eviction-interval-secs", "1"],
    )
    p, d = pools()
    assert router.route(p, d, request(headers={"X-Sgl-Routing-Key": "a"})) == (0, 0)
    assert router.route(p, d, request(1, headers={"x-sgl-routing-key": "a"})) == (0, 0)
    assert router.route(p, d, request(4, headers={"x-sgl-routing-key": "a"})) == (1, 1)


@pytest.mark.parametrize(
    "policy", ["manual", "bucket", "consistent_hashing", "prefix_hash"]
)
def test_removed_gateway_policies_fail(policy):
    with pytest.raises(ValueError):
        PyRouter(policy)


def test_invalid_legacy_args_and_partial_snapshot_fail():
    with pytest.raises(ValueError, match="unsupported offline policy argument"):
        PyRouter("round_robin", "power_of_two", ["--cache-threshold", "0.3"])
    p, d = pools()
    router = PyRouter()
    with pytest.raises(ValueError, match="every worker"):
        router.route(p, d, request(engine_loads={}))
    with pytest.raises(ValueError, match="duplicate"):
        router.route(p, p, request())
