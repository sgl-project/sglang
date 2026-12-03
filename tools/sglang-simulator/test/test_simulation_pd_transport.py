"""Unit tests of the transport adapter; the PD E2E tests cover the real scheduler path."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
from sglang_simulator.simulation.sglang import disaggregation


def module(monkeypatch, name, **attrs):
    result = ModuleType(name)
    result.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, result)
    return result


@pytest.mark.parametrize("mode", ["OFFLINE", "BLOCKING"])
@pytest.mark.parametrize("role", ["prefill", "decode", "null"])
@pytest.mark.parametrize("as_dict", [False, True])
def test_pd_clock_mode_is_checked_at_launch_and_in_workers(
    monkeypatch, mode, role, as_dict
):
    from sglang_simulator.compat import (
        SIMULATOR_SERVER_ARG_OVERRIDES,
        apply_simulator_server_args,
        validate_simulator_server_args,
    )

    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", mode)
    values = {"disaggregation_mode": role, **SIMULATOR_SERVER_ARG_OVERRIDES}
    target = dict(values) if as_dict else SimpleNamespace(**values)
    if mode == "BLOCKING" and role in ("prefill", "decode"):
        with pytest.raises(ValueError, match="PD simulation requires OFFLINE"):
            apply_simulator_server_args(target)
        assert (target if as_dict else vars(target)) == values
        # A direct engine call must also fail before scheduler initialization.
        with pytest.raises(ValueError, match="PD simulation requires OFFLINE"):
            validate_simulator_server_args(SimpleNamespace(**values))
    else:
        apply_simulator_server_args(target)
        validate_simulator_server_args(SimpleNamespace(**target) if as_dict else target)


def test_class_registration_defers_transport_until_runtime_start(monkeypatch):
    from sglang_simulator.simulation.sglang import hook_bootstrap

    events = []
    monkeypatch.setattr(hook_bootstrap, "_HOOKS_INSTALLED", False)
    monkeypatch.setattr(
        hook_bootstrap.sgl_kernel_hook, "install_load_utils_stub", lambda: None
    )
    monkeypatch.setattr(
        hook_bootstrap.sglang_simulator_hook,
        "install_class_hooks",
        lambda hooks: events.append("classes"),
    )
    monkeypatch.setattr(
        disaggregation, "install_transport_hooks", lambda: events.append("transport")
    )
    hook_bootstrap.install_simulator_hooks()
    hook_bootstrap.install_simulator_hooks()
    assert events == ["classes"]
    hook_bootstrap.install_simulator_runtime_hooks()
    assert events == ["classes", "transport"]


@pytest.mark.parametrize(
    "entry,module_name,needs_transport",
    [
        ("scheduler", "sglang.srt.managers.scheduler", True),
        ("detokenizer", "sglang.srt.managers.detokenizer_manager", False),
    ],
)
def test_worker_entry_installs_hooks_before_calling_runtime(
    monkeypatch, entry, module_name, needs_transport
):
    from sglang_simulator.simulation.sglang import hook_bootstrap

    events = []
    monkeypatch.setattr(
        hook_bootstrap, "install_simulator_hooks", lambda: events.append("classes")
    )
    monkeypatch.setattr(
        hook_bootstrap,
        "install_simulator_runtime_hooks",
        lambda: events.extend(["classes", "transport"]),
    )

    def worker(*args, **kwargs):
        assert events == (["classes", "transport"] if needs_transport else ["classes"])
        events.append("worker")
        return args, kwargs

    module(monkeypatch, module_name, **{f"run_{entry}_process": worker})
    result = getattr(hook_bootstrap, f"run_simulator_{entry}_process")("arg", rank=1)
    assert result == (("arg",), {"rank": 1})
    assert events[-1] == "worker"


@pytest.fixture
def transport_modules(monkeypatch):
    calls = []
    classes = SimpleNamespace(
        BOOTSTRAP_SERVER="bootstrap",
        MANAGER="manager",
        SENDER="sender",
        RECEIVER="receiver",
        KVARGS="args",
    )

    class FakeManager:
        def __init__(
            self, args, disaggregation_mode, server_args, is_mla_backend=False
        ):
            self.kv_args = args

    def get_kv_class(backend, kind):
        calls.append((backend, kind))
        return FakeManager if kind == classes.MANAGER else (backend, kind)

    def init_engine(*, gpu_id):
        calls.append(("engine", gpu_id))

    mode = SimpleNamespace(disaggregation_mode="prefill")
    module(monkeypatch, "sglang")
    module(monkeypatch, "sglang.srt")
    module(monkeypatch, "sglang.srt.distributed")
    utils = module(
        monkeypatch,
        "sglang.srt.disaggregation.utils",
        get_kv_class=get_kv_class,
        KVClassType=classes,
        TransferBackend=SimpleNamespace(FAKE="fake"),
    )
    module(monkeypatch, "sglang.srt.disaggregation", utils=utils)
    engine = module(
        monkeypatch,
        "sglang.srt.distributed.device_communicators.mooncake_transfer_engine",
        maybe_init_shared_mooncake_transfer_engine=init_engine,
    )
    module(
        monkeypatch,
        "sglang.srt.distributed.device_communicators",
        mooncake_transfer_engine=engine,
    )
    module(monkeypatch, "sglang.srt.runtime_context", get_disagg=lambda: mode)
    monkeypatch.setattr(disaggregation, "_TRANSPORT_HOOKS_INSTALLED", False)
    return utils, engine, mode, calls, get_kv_class, init_engine


def test_inactive_hooks_preserve_production_functions(transport_modules):
    utils, engine, _, _, original, init = transport_modules
    assert utils.get_kv_class is original
    assert engine.maybe_init_shared_mooncake_transfer_engine is init


def test_simulator_uses_fake_classes_without_engine(transport_modules):
    utils, engine, mode, calls, _, _ = transport_modules
    disaggregation.install_transport_hooks()
    disaggregation.install_transport_hooks()
    for kind in ("args", "sender", "receiver"):
        assert utils.get_kv_class("mooncake", kind) == ("fake", kind)
    manager_class = utils.get_kv_class("mooncake", "manager")
    manager = manager_class(
        "args",
        "prefill",
        SimpleNamespace(disaggregation_decode_allocation_policy="early"),
    )
    assert manager.kv_args == "args"
    assert manager.deferred_bootstrap is None
    bootstrap = utils.get_kv_class("mooncake", "bootstrap")(host="localhost", port=0)
    bootstrap.shutdown()
    for role in ("prefill", "decode"):
        mode.disaggregation_mode = role
        engine.maybe_init_shared_mooncake_transfer_engine(gpu_id=0)
    assert all(call[0] == "fake" for call in calls)
    mode.disaggregation_mode = "null"
    engine.maybe_init_shared_mooncake_transfer_engine(gpu_id=0)
    assert calls[-1] == ("engine", 0)


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_simulated_manager_rejects_unmodelled_allocation(transport_modules, role):
    utils, _, _, _, original, _ = transport_modules
    original_manager = original("fake", "manager")
    disaggregation.install_transport_hooks()
    manager_class = utils.get_kv_class("mooncake", "manager")
    assert issubclass(manager_class, original_manager)
    assert not hasattr(original_manager, "deferred_bootstrap")
    with pytest.raises(ValueError, match="decode allocation policy 'early'"):
        manager_class(
            None,
            role,
            SimpleNamespace(disaggregation_decode_allocation_policy="prefill_complete"),
        )


@pytest.mark.parametrize("method", ["_poll_with_metadata_gate", "_poll_with_staging"])
def test_transfer_gate_handles_req_list_without_extend(monkeypatch, method):
    polls = SimpleNamespace(Success=1, Transferring=2, Failed=0)
    module(monkeypatch, "sglang.srt.disaggregation.base.conn", KVPoll=polls)
    clock = [0.0]
    pending = {}
    state = disaggregation.StateManager
    monkeypatch.setattr(state, "get_global_clock", lambda: clock[0])
    monkeypatch.setattr(state, "get_pending_transfer_completion", pending.get)
    monkeypatch.setattr(state, "set_pending_transfer_completion", pending.__setitem__)
    monkeypatch.setattr(
        state, "clear_pending_transfer_completion", lambda rid: pending.pop(rid, None)
    )

    class Queue:
        def _poll_with_metadata_gate(self):
            return [polls.Success]

        def _poll_with_staging(self):
            return [polls.Success]

    req = SimpleNamespace(
        rid="r",
        sampling_params=SimpleNamespace(
            custom_params={"simulation": {"created_time": 0, "kv_xfer_visible_s": 5}}
        ),
    )
    disaggregation.C_DecodeTransferQueueHook.hook(Queue)
    queue = Queue()
    queue.queue = SimpleNamespace(items=lambda: [SimpleNamespace(req=req)])
    assert getattr(queue, method)() == [polls.Transferring]
    assert pending == {"r": 5}
    clock[0] = 4
    assert getattr(queue, method)() == [polls.Transferring]
    clock[0] = 5
    assert getattr(queue, method)() == [polls.Success]
    assert pending == {}


@pytest.mark.parametrize("raises", [False, True])
def test_sender_hook_restores_request_host(monkeypatch, raises):
    module(monkeypatch, "sglang.srt.disaggregation.mode", FAKE_BOOTSTRAP_HOST="fake")

    class Queue:
        def create_sender(self, req):
            assert req.bootstrap_host == "fake"
            if raises:
                raise RuntimeError("sender failed")
            req.disagg_kv_sender = SimpleNamespace(waiting_timeout=60)
            return None

    disaggregation.C_PrefillBootstrapQueueHook.hook(Queue)
    req = SimpleNamespace(bootstrap_host="original", disagg_kv_sender=None)
    if raises:
        with pytest.raises(RuntimeError, match="sender failed"):
            Queue().create_sender(req)
    else:
        assert Queue().create_sender(req) is None
        assert req.disagg_kv_sender.waiting_timeout == float("inf")
    assert req.bootstrap_host == "original"
