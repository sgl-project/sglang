import asyncio
import sys
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.srt import plugins
from sglang.srt.entrypoints import engine, http_server
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.plugins.hook_registry import HookRegistry, HookType
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def test_http_tokenizer_worker_applies_plugins_before_worker_init(
    monkeypatch, tmp_path
):
    worker = Mock()

    class TestWorker(TokenizerManager):
        def __new__(cls, server_args, port_args):
            return worker

    def register_worker():
        HookRegistry.register(
            f"{__name__}.WorkerArgs.get_tokenizer_worker_class",
            lambda self: TestWorker,
            HookType.REPLACE,
        )

    server_args = WorkerArgs()
    scheduler_info = {"max_req_len": 32, "max_req_input_len": 16, "startup_time": 1.0}
    monkeypatch.setattr(plugins, "_plugins_loaded", False)
    monkeypatch.setattr(
        plugins,
        "load_plugins_by_group",
        lambda *args, **kwargs: {"test-tokenizer-worker": (register_worker, "test")},
    )
    monkeypatch.setattr(plugins, "_get_excluded_dists", lambda: set())
    # Isolate the registry from other tests and restore the patched method.
    monkeypatch.setattr(HookRegistry, "_hooks", defaultdict(list))
    monkeypatch.setattr(HookRegistry, "_patched", set())
    monkeypatch.setattr(
        WorkerArgs, "get_tokenizer_worker_class", WorkerArgs.get_tokenizer_worker_class
    )
    monkeypatch.setattr(http_server, "get_main_process_id", lambda: 1)
    monkeypatch.setattr(
        http_server,
        "read_from_shared_memory",
        lambda _: (SimpleNamespace(), server_args, scheduler_info),
    )
    monkeypatch.setattr(http_server, "publish", Mock())
    monkeypatch.setattr(http_server, "TemplateManager", Mock())
    monkeypatch.setattr(
        http_server, "get_model", lambda: SimpleNamespace(model_path="dummy")
    )
    monkeypatch.setattr(
        http_server,
        "get_serving",
        lambda: SimpleNamespace(chat_template=None, completion_template=None),
    )
    monkeypatch.setattr(
        http_server.tempfile,
        "NamedTemporaryFile",
        lambda **_: SimpleNamespace(name=str(tmp_path / "tokenizer")),
    )
    monkeypatch.setattr(http_server, "set_global_state", Mock())
    monkeypatch.setattr(http_server.setproctitle, "setproctitle", Mock())
    monkeypatch.setattr(http_server.torch, "set_num_threads", Mock())

    assert asyncio.run(http_server.init_multi_tokenizer()) is server_args

    state = http_server.set_global_state.call_args.args[0]
    assert state.tokenizer_manager is worker
    assert worker.max_req_len == 32
    worker.set_startup_time.assert_called_once_with(1.0)


def test_engine_attach_loads_plugins_before_worker_init(monkeypatch):
    server_args = SimpleNamespace()
    port_args = SimpleNamespace()
    scheduler_info = {}
    load_plugins = Mock()
    monkeypatch.setattr(engine, "load_plugins", load_plugins)
    monkeypatch.setattr(
        engine,
        "read_from_shared_memory",
        lambda _: (port_args, server_args, scheduler_info),
    )
    monkeypatch.setattr(engine, "publish", Mock())
    monkeypatch.setattr(engine.Engine, "_ensure_event_loop", Mock())
    tokenizer_manager, template_manager = Mock(), Mock()

    def init_tokenizer_worker(*args):
        load_plugins.assert_called_once_with()
        assert args == (server_args, port_args, scheduler_info)
        return tokenizer_manager, template_manager

    monkeypatch.setattr(
        engine.Engine, "_init_tokenizer_worker", staticmethod(init_tokenizer_worker)
    )

    attached = engine.Engine.attach_tokenizer_worker(parent_pid=1)
    assert attached.tokenizer_manager is tokenizer_manager


class WorkerArgs:
    def get_tokenizer_worker_class(self):
        pytest.fail("the worker factory was called before its plugin hook was applied")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
