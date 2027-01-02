# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.configs.sample.action import ActionSamplingParams
from sglang.multimodal_gen.configs.sample.praxis import PraxisSamplingParams
from sglang.multimodal_gen.runtime.realtime.session import (
    ActionUpdate,
    BaseRealtimeState,
    RealtimeSessionCache,
)


def req(name):
    return SimpleNamespace(
        session=None,
        realtime_session_id=f"action/{name}",
        extra={"action_session": True},
    )


class History(BaseRealtimeState):
    rows = None


def test_interleaved_sessions_and_uncommitted_work():
    cache = RealtimeSessionCache(max_sessions=2)
    a, b = req("a"), req("b")
    for row, item in enumerate((a, b)):
        cache.attach(item)
        item.session.get_or_create_state(History).rows = row
        cache.commit_actions([item])
    failed = req("a")
    cache.attach(failed)
    failed.session.get_or_create_state(History).rows = 100
    retry = req("a")
    cache.attach(retry)
    assert retry.session.get_or_create_state(History).rows == 0
    cache.commit_actions([retry])
    assert cache.release("action/a")
    again = req("b")
    cache.attach(again)
    assert again.session.get_or_create_state(History).rows == 1


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Checks resident CUDA storage"
)
def test_shared_storage_is_charged_once_and_evicts_lru():
    cache = RealtimeSessionCache(max_sessions=3, max_bytes=128)
    for key in ("first", "second"):
        item = req(key)
        cache.attach(item)
        whole = torch.zeros(100, device="cuda", dtype=torch.uint8)
        item.session.get_or_create_state(History).rows = (whole[:2], whole[2:])
        assert item.session.resident_bytes() == 100
        cache.commit_actions([item])
    assert not cache.release("action/first")
    assert cache.release("action/second")


def test_batch_rejection_does_not_evict_previous_session():
    cache = RealtimeSessionCache(max_sessions=1)
    a, b = req("a"), req("b")
    cache.attach(a)
    a.session.get_or_create_state(History).rows = 42
    cache.commit_actions([a])
    cache.attach(a)
    cache.attach(b)
    a.session.get_state(History).rows = 17
    with pytest.raises(ValueError, match="budget"):
        cache.commit_actions([a, b])
    cache.attach(a)
    assert a.session.get_state(History).rows == 42
    assert not cache.release("action/b")


def test_only_opted_in_policies_bind_sessions():
    item = SimpleNamespace(extra={"vla": {"observation": {"session_id": "a"}}})
    ActionSamplingParams().apply_request_extra(item)
    assert "action_session" not in item.extra
    PraxisSamplingParams(observation={"session_id": "a"}).apply_request_extra(item)
    assert item.realtime_session_id == "action/a"
    assert item.extra["action_session"]


def test_keep_preserves_lru_and_rejected_batch_preserves_deleted_session():
    cache = RealtimeSessionCache(max_sessions=2)
    a, b, c, d = map(req, "abcd")
    for item in (a, b, c, d):
        cache.attach(item)
    cache.commit_actions([a, b])
    cache.attach(a)
    a.session.action_update = ActionUpdate.KEEP
    cache.commit_actions([a])
    cache.commit_actions([c])
    assert not cache.release("action/a")
    cache.attach(b)
    b.session.action_update = ActionUpdate.DELETE
    with pytest.raises(ValueError, match="Duplicate"):
        cache.commit_actions([b, b])
    a.session.action_update = ActionUpdate.COMMIT
    with pytest.raises(ValueError, match="budget"):
        cache.commit_actions([b, a, c, d])
    assert cache.release("action/b")
    cache.attach(c)
    c.session.action_update = ActionUpdate.DELETE
    cache.commit_actions([c, d])
    assert not cache.release("action/c")
    assert cache.release("action/d")
