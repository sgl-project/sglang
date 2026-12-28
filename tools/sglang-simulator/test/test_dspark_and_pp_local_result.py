"""Focused unit tests for PP_PD_LOCAL_RESULT handoff, DSPARK SWA sizing/transfer, and CPU mamba stubs."""

from types import SimpleNamespace

import pytest
from sglang_simulator.simulation.manager import StateManager
from sglang_simulator.simulation.sglang.disaggregation import _PrefillLink, _Room
from sglang_simulator.simulation.sglang.mem_pool_host import get_transfer_size_per_unit
from sglang_simulator.simulation.sglang.model_runner import _dspark_swa_sizing_scope


def test_dspark_swa_sizing_scope_and_draft_layer_transfer_scaling(monkeypatch):
    import sglang.srt.model_executor.pool_configurator as pool_configurator
    from sglang.srt.runtime_context import get_context

    StateManager.reset()
    seen_overrides = []

    class FakeContext:
        def override(self, name, **kwargs):
            seen_overrides.append((name, kwargs))

    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_context", lambda: FakeContext()
    )
    monkeypatch.setattr(
        pool_configurator,
        "compute_swa_request_cap",
        lambda *a, **kw: "sized",
    )

    server_args = SimpleNamespace(
        _simulator_spec_algorithm="DSPARK", _simulator_verify_width=6
    )
    model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(dspark_target_layer_ids=[10, 20, 30])
    )
    with _dspark_swa_sizing_scope(server_args, model_config):
        assert pool_configurator.compute_swa_request_cap() == "sized"

    assert seen_overrides == [
        (
            "sim_dspark_swa_cap",
            {"speculative_algorithm": "DSPARK", "speculative_num_draft_tokens": 6},
        ),
        (
            "sim_dspark_swa_cap_restore",
            {"speculative_algorithm": None, "speculative_num_draft_tokens": None},
        ),
    ]
    assert StateManager.get_dspark_draft_swa_layers() == 3

    swa_pool = SimpleNamespace(
        pool_name="swa", layer_num=40, item_bytes=149760, slot_page_size=128
    )
    full_pool = SimpleNamespace(
        pool_name="deepseek_v4_c1", layer_num=1, item_bytes=149760, slot_page_size=256
    )
    idx_swa = list(range(128))
    idx_full = list(range(256))
    assert get_transfer_size_per_unit(swa_pool, None, idx_swa) == pytest.approx(
        149760 * 43
    )
    assert get_transfer_size_per_unit(
        swa_pool, None, idx_swa, layer_id=0
    ) == pytest.approx(149760 * (43 / 40))
    assert get_transfer_size_per_unit(full_pool, None, idx_full) == pytest.approx(149760)

    StateManager.reset()
    assert StateManager.get_dspark_draft_swa_layers() == 0
    assert get_transfer_size_per_unit(swa_pool, None, idx_swa) == pytest.approx(
        149760 * 40
    )


def test_apply_simulator_server_args_dsv41_flashmla_mega_and_engram(monkeypatch):
    from types import SimpleNamespace
    from sglang_simulator.compat import apply_simulator_server_args

    monkeypatch.setenv("SGLANG_USE_CPU_ENGINE", "1")
    args = SimpleNamespace(
        device="cpu",
        disaggregation_mode="decode",
        tp_size=16,
        ep_size=16,
        dsv4_attn_backend="flashmla_mega",
        engram_config='{"placement":"cpu","lookup":"peer_read"}',
        disable_decode_cuda_graph=False,
        disable_prefill_cuda_graph=False,
    )
    apply_simulator_server_args(args)
    assert args.dsv4_attn_backend == "flashmla"
    assert '"placement": "cpu"' in args.engram_config
    assert '"lookup": "auto"' in args.engram_config


def test_eager_bootstrap_handoff_completes_on_first_poll(monkeypatch):
    """Sender.__init__ and Receiver.send_metadata initiate bootstrap eagerly so
    Sender.poll() does not incur a guaranteed tick-1 miss when Decode already arrived."""
    import time
    from types import SimpleNamespace
    from unittest.mock import patch

    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.disaggregation.fake.conn import FakeKVReceiver, FakeKVSender
    from sglang.srt.utils.network import get_free_port
    from sglang_simulator.simulation.sglang import disaggregation as disagg

    port = get_free_port()
    d_endpoint = f"ipc://@sglang-sim-test-decode-{port}"
    par = SimpleNamespace(
        attn_tp_rank=0, attn_dp_rank=0, pp_rank=0, pp_size=1, nnodes=1
    )
    with (
        patch("sglang.srt.runtime_context.get_parallel", return_value=par),
        patch.object(disagg, "_decode_endpoint", return_value=d_endpoint),
        patch.object(disagg, "_per_rank_bandwidth", return_value=False),
    ):
        p_server = disagg._PrefillBootstrapServer("127.0.0.1", port)
        d_server = disagg._DecodeBootstrapServer(d_endpoint)
        try:
            Sender, create_receiver = disagg._wall_clock_endpoints(
                FakeKVSender, FakeKVReceiver
            )
            p_mgr = SimpleNamespace(connections={}, estimator=None, page_bytes=0)
            d_mgr = SimpleNamespace(connections={})
            room = 900123
            addr = f"127.0.0.1:{port}"

            # Decode arrives and sends metadata first (eagerly emits b"D").
            receiver = create_receiver(d_mgr, addr, room)
            receiver.init(prefill_dp_rank=0)
            receiver.send_metadata(kv_indices=[0, 1])
            assert receiver.reply is not None
            time.sleep(0.01)

            # Prefill constructs Sender (eagerly emits b"P"); first poll must
            # succeed immediately instead of returning KVPoll.Bootstrapping.
            sender = Sender(p_mgr, addr, room)
            assert sender.reply is not None
            assert sender.poll() == KVPoll.WaitingForInput
            assert sender.matched is True
            time.sleep(0.01)
            assert receiver.poll() == KVPoll.Transferring
            assert receiver.matched is True

            sender.send(kv_indices=[0, 1])
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if (
                    sender.poll() == KVPoll.Success
                    and receiver.poll() == KVPoll.Success
                ):
                    break
                time.sleep(0.002)
            assert sender.poll() == KVPoll.Success
            assert receiver.poll() == KVPoll.Success
        finally:
            d_server.shutdown()
            p_server.shutdown()


def test_parse_cpu_list_and_cuda_wheel_cpu_affinity_fallback():
    from sglang_simulator.simulation.sglang.sgl_kernel_hook import _parse_cpu_list

    assert _parse_cpu_list("0-3") == {0, 1, 2, 3}
    assert _parse_cpu_list("0-1,72-73,80") == {0, 1, 72, 73, 80}
    assert _parse_cpu_list([4, 5, 6]) == {4, 5, 6}
    assert _parse_cpu_list("") == set()
    assert _parse_cpu_list(None) == set()
