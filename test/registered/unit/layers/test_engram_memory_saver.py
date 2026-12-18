"""Engram lookup resolution and validation under --enable-memory-saver. CPU only."""

import unittest
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import ModuleType

import sglang.srt.arg_groups.deepseek_v4_hook as deepseek_v4_hook
import sglang.srt.layers.engram as engram
from sglang.srt.arg_groups.engram_config import EngramConfig, EngramLookup
from sglang.srt.layers.engram import resolve_engram_config
from sglang.srt.runtime_context import get_context, override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@contextmanager
def _override_attr(module: ModuleType, name: str, value: Callable[[], bool]):
    previous = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, previous)


class _CallCounter:
    def __init__(self, return_value: bool) -> None:
        self.calls = 0
        self._return_value = return_value

    def __call__(self) -> bool:
        self.calls += 1
        return self._return_value


@dataclass(frozen=True)
class _FakeHfConfig:
    model_type: str = "deepseek_v41"


@dataclass(frozen=True)
class _FakeModelConfig:
    hf_config: _FakeHfConfig = field(default_factory=_FakeHfConfig)


class TestEngramMemorySaver(CustomTestCase):
    def test_auto_lookup_skips_peer_read_and_collective_when_memory_saver_enabled(
        self,
    ) -> None:
        nvlink_spy = _CallCounter(return_value=True)
        with (
            get_context().override_server_args(
                tp_size=8,
                attn_dp_size=1,
                attn_cp_size=1,
                enable_memory_saver=True,
                engram_config=EngramConfig(),
            ),
            _override_attr(engram, "is_cuda", lambda: True),
            _override_attr(engram, "_tp_in_one_nvlink_domain", nvlink_spy),
        ):
            resolved = resolve_engram_config(columns=24)
        self.assertEqual(resolved.lookup, EngramLookup.ALL_REDUCE)
        self.assertEqual(nvlink_spy.calls, 0)

    def test_auto_lookup_uses_all_to_all_under_dp_attention_with_memory_saver(
        self,
    ) -> None:
        nvlink_spy = _CallCounter(return_value=True)
        with (
            get_context().override_server_args(
                tp_size=8,
                attn_dp_size=8,
                attn_cp_size=1,
                enable_memory_saver=True,
                engram_config=EngramConfig(),
            ),
            _override_attr(engram, "is_cuda", lambda: True),
            _override_attr(engram, "_tp_in_one_nvlink_domain", nvlink_spy),
        ):
            resolved = resolve_engram_config(columns=24)
        self.assertEqual(resolved.lookup, EngramLookup.ALL_TO_ALL)
        self.assertEqual(nvlink_spy.calls, 0)

    def test_auto_lookup_selects_peer_read_when_memory_saver_disabled(self) -> None:
        nvlink_spy = _CallCounter(return_value=True)
        with (
            get_context().override_server_args(
                tp_size=8,
                attn_dp_size=1,
                attn_cp_size=1,
                enable_memory_saver=False,
                engram_config=EngramConfig(),
            ),
            _override_attr(engram, "is_cuda", lambda: True),
            _override_attr(engram, "_tp_in_one_nvlink_domain", nvlink_spy),
        ):
            resolved = resolve_engram_config(columns=24)
        self.assertEqual(resolved.lookup, EngramLookup.PEER_READ)
        self.assertEqual(nvlink_spy.calls, 1)

    def test_explicit_peer_read_and_group_shards_refused_only_with_memory_saver(
        self,
    ) -> None:
        refused_cases = (
            {"lookup": "peer_read"},
            {
                "replication": "group_shards",
                "group_size": 8,
                "group_store": "/tmp/engram-group",
            },
        )
        for raw in refused_cases:
            args_on = ServerArgs(
                model_path="unused",
                tp_size=8,
                nnodes=1,
                pp_size=1,
                attn_dp_size=1,
                enable_memory_saver=True,
                engram_config=raw,
            )
            args_on._model_config = _FakeModelConfig()
            with (
                override_platform(is_cuda=True),
                self.assertRaisesRegex(
                    ValueError, "--engram-config.*--enable-memory-saver"
                ),
            ):
                deepseek_v4_hook._resolve_engram_config(args_on)

            args_off = ServerArgs(
                model_path="unused",
                tp_size=8,
                nnodes=1,
                pp_size=1,
                attn_dp_size=1,
                enable_memory_saver=False,
                engram_config=raw,
            )
            args_off._model_config = _FakeModelConfig()
            with override_platform(is_cuda=True):
                deepseek_v4_hook._resolve_engram_config(args_off)

        for raw in (None, {"lookup": "all_reduce"}):
            args_allowed = ServerArgs(
                model_path="unused",
                tp_size=8,
                nnodes=1,
                pp_size=1,
                attn_dp_size=1,
                enable_memory_saver=True,
                engram_config=raw,
            )
            args_allowed._model_config = _FakeModelConfig()
            with override_platform(is_cuda=True):
                deepseek_v4_hook._resolve_engram_config(args_allowed)


if __name__ == "__main__":
    unittest.main()
