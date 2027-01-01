# SPDX-License-Identifier: Apache-2.0
"""Shared fake device/stream helpers for memory-manager unit tests."""

from contextlib import nullcontext

from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise import (
    manager as layerwise_offload_mod,
)


class _FakeStream:
    def wait_stream(self, _stream) -> None:
        return None

    def wait_event(self, _event) -> None:
        return None


class _FakeEvent:
    def record(self, _stream) -> None:
        return None

    def synchronize(self) -> None:
        return None


class _FakeDeviceModule:
    @staticmethod
    def synchronize():
        pass

    @staticmethod
    def empty_cache():
        pass

    Stream = _FakeStream
    Event = _FakeEvent

    @staticmethod
    def is_available() -> bool:
        return True

    @staticmethod
    def current_device() -> int:
        return 0

    @staticmethod
    def current_stream() -> _FakeStream:
        return _FakeStream()

    @staticmethod
    def stream(_stream):
        return nullcontext()


def _patch_fake_device(monkeypatch) -> None:
    monkeypatch.setattr(
        layerwise_offload_mod.torch, "get_device_module", lambda: _FakeDeviceModule
    )
    monkeypatch.setattr(layerwise_offload_mod.current_platform, "device_type", "cpu")
