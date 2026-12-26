# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.multimodal_gen.runtime.realtime import session


def action(key):
    return SimpleNamespace(
        realtime_session_id=f"action/{key}", extra={"action_session": True}
    )


@pytest.fixture
def clock(monkeypatch):
    timer = Mock(return_value=0.0)
    monkeypatch.setattr(session, "time", SimpleNamespace(monotonic=timer))
    return timer


def commit(cache, key):
    req = action(key)
    cache.attach(req)
    cache.commit_actions([req])
    return req


def test_default_and_video_sessions_never_expire():
    cache = session.RealtimeSessionCache()
    commit(cache, "a")
    assert cache.next_action_expiry() is None
    cache = session.RealtimeSessionCache(action_idle_timeout_s=1)
    cache.attach(
        SimpleNamespace(realtime_session_id="video", block_idx=0, session=None)
    )
    assert cache.next_action_expiry() is None


def test_only_successful_commits_renew_idle_timeout(clock):
    cache = session.RealtimeSessionCache(action_idle_timeout_s=10)
    first = commit(cache, "a")
    clock.return_value = 9
    pending = action("a")
    cache.attach(pending)
    assert pending.session is not first.session
    assert cache.expired_actions(9.99, set()) == []
    assert cache.expired_actions(10, set()) == ["action/a"]
    assert cache.expired_actions(12, {"action/a"}) == []
    clock.return_value = 12
    cache.commit_actions([pending])
    assert cache.next_action_expiry() == 22
    assert cache.expired_actions(21, set()) == []
    assert cache.release("action/a")
    assert cache.next_action_expiry() is None
    assert not cache.release("action/a")


def test_lru_and_rejected_batch_leave_no_stale_timers(clock):
    cache = session.RealtimeSessionCache(max_sessions=1, action_idle_timeout_s=10)
    commit(cache, "a")
    clock.return_value = 5
    a, b = action("a"), action("b")
    cache.attach(a)
    cache.attach(b)
    with pytest.raises(ValueError, match="budget"):
        cache.commit_actions([a, b])
    assert cache.expired_actions(20, set()) == ["action/a"]
    cache.commit_actions([b])
    assert cache.next_action_expiry() == 15
    assert cache.expired_actions(20, set()) == ["action/b"]


def test_expiry_counts_only_removed_sessions_and_skips_release_logs(clock, monkeypatch):
    cache = session.RealtimeSessionCache(max_sessions=2, action_idle_timeout_s=1)
    info = Mock()
    monkeypatch.setattr(session.logger, "info", info)
    commit(cache, "lru")
    commit(cache, "deleted")
    commit(cache, "expired")
    assert cache.release("action/deleted")
    info.assert_called_once()
    assert cache.expire_actions(["action/lru", "action/deleted", "action/expired"]) == 1
    assert cache.expire_actions(["action/expired"]) == 0
    assert cache.next_action_expiry() is None
    info.assert_called_once()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_expired_session_releases_cuda_storage(clock):
    cache = session.RealtimeSessionCache(action_idle_timeout_s=1, max_bytes=2**22)
    req = action("a")
    cache.attach(req)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    req.session.get_or_create_state(session.BaseRealtimeState).data = torch.empty(
        2**20, dtype=torch.uint8, device="cuda"
    )
    cache.commit_actions([req])
    del req
    assert torch.cuda.memory_allocated() >= before + 2**20
    assert cache.expire_actions(cache.expired_actions(1, set())) == 1
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() <= before
