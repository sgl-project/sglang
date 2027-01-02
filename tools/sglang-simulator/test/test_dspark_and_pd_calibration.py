"""Focused unit tests for DeepSeek-V4.1 CPU compat/KV layout, DSPARK SWA scaling, eager PD handoff, and Decode rebootstrap."""

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from sglang_simulator.simulation.manager import ConfigManager, StateManager
from sglang_simulator.simulation.sglang.mem_pool_host import get_transfer_size_per_unit
from sglang_simulator.simulation.sglang.model_runner import (
    _attach_dspark_draft_swa_layers,
    _dspark_draft_swa_layers,
    _dspark_kv_layout_scope,
    _dsv4_target_kv_layout_scope,
)


def test_direct_transfer_counts_state_and_aux_only_on_the_final_segment():
    from sglang_simulator.simulation.sglang import disaggregation as pd
    from sglang_simulator.simulation.sglang.kv_transfer import KVTransferEstimator
    from sglang_simulator.simulation.sglang.wire_layout import DirectLayout

    from sglang.srt.disaggregation.fake.conn import FakeKVReceiver, FakeKVSender
    from sglang.srt.runtime_context import get_parallel

    args = SimpleNamespace(
        page_size=128,
        kv_item_lens=[128, 8],
        state_types=["swa", "c128_state"],
        state_item_lens=[[40, 40], [20]],
    )
    parallel = SimpleNamespace(pp_size=1, attn_cp_size=1, attn_tp_size=1)
    profile = dict(
        one_to_one=True,
        staging_buffer=False,
        kv_item_lens=[128, 8],
        aux_item_lens=[32, 8],
        states=[
            dict(type="swa", widths=[40, 40], index=0),
            dict(type="c128_state", widths=[20], index=1),
            dict(type="swa", widths=[40], index=0, same_window=True),
            dict(type="request_row", widths=[8], index=None),
        ],
    )
    layout = DirectLayout.from_registration(args, parallel, profile)
    assert layout.calls(2, None) == (272,)
    assert layout.calls(2, [[8], []]) == (272, 80, 40, 8, 40)
    assert layout.calls(0, [[6, 9], [3]], send_aux=False) == (160, 20, 80, 8)
    # Exercise native sender state and wire timing, including a metadata-only tail.
    manager = SimpleNamespace(
        connections={},
        estimator=KVTransferEstimator({"bandwidth_gbps": 1, "alpha_us": 10}),
        page_bytes=layout.page_bytes,
        kv_args=args,
        direct_layout=layout,
    )
    create_sender, _ = pd._wall_clock_endpoints(FakeKVSender, FakeKVReceiver)
    with (
        get_parallel().override(attn_tp_rank=0, attn_dp_rank=0, pp_rank=0, pp_size=1),
        patch.object(pd, "_RoomConnection") as link,
    ):
        sender = create_sender(manager, "127.0.0.1:8998", 7)
        sender.send([0, 1])
        sender.send([], [[8], []])
        waves = link.return_value.send.call_args_list
        assert sender.has_sent and sender.peak_send_tokens == 256
        assert len(waves) == 2
        assert pd._WAVE_TIMES.unpack(waves[0].args[-1]) == pytest.approx(
            (10e-6, 272e-9)
        )
        assert pd._WAVE_TIMES.unpack(waves[1].args[-1]) == pytest.approx(
            (40e-6, 168e-9)
        )

    parallel.pp_size = 2
    with pytest.raises(ValueError, match="one-to-one"):
        DirectLayout.from_registration(args, parallel, profile)


def test_dspark_kv_layout_and_pool_persisted_draft_layers():
    from sglang_simulator.simulation.sglang.sgl_kernel_hook import (
        install_load_utils_stub,
    )

    install_load_utils_stub()
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
        get_compress_state_ring_size,
        resolve_compress_state_ring_size,
    )
    from sglang.srt.runtime_context import get_context

    server_args = SimpleNamespace(
        _simulator_spec_algorithm="DSPARK", _simulator_verify_width=6
    )
    model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(dspark_target_layer_ids=[10, 20, 30])
    )
    with get_context().override_server_args(
        speculative_algorithm=None, speculative_num_draft_tokens=None
    ):
        with _dspark_kv_layout_scope(server_args):
            assert resolve_compress_state_ring_size(2) == get_compress_state_ring_size(
                2, 6
            )
        assert resolve_compress_state_ring_size(2) == get_compress_state_ring_size(2)

    draft_layers = _dspark_draft_swa_layers(server_args, model_config)
    assert draft_layers == 3

    swa_device_pool = SimpleNamespace(pool_name="swa", layer_num=40)
    token_to_kv_pool = SimpleNamespace(swa_kv_pool=swa_device_pool)
    _attach_dspark_draft_swa_layers(token_to_kv_pool, draft_layers)

    swa_host_pool = SimpleNamespace(
        pool_name="swa", layer_num=40, item_bytes=135168, slot_page_size=128
    )
    full_host_pool = SimpleNamespace(
        pool_name="deepseek_v4_c1", layer_num=1, item_bytes=73728, slot_page_size=256
    )
    idx_swa = list(range(128))
    idx_full = list(range(256))

    # Draft SWA layers live on the pool and must survive OFFLINE profile resets.
    for _ in range(2):
        StateManager.reset()
        assert get_transfer_size_per_unit(
            swa_host_pool, swa_device_pool, idx_swa
        ) == pytest.approx(135168 * 43)
        assert get_transfer_size_per_unit(
            swa_host_pool, token_to_kv_pool, idx_swa, layer_id=0
        ) == pytest.approx(135168 * (43 / 40))
        assert get_transfer_size_per_unit(
            full_host_pool, token_to_kv_pool, idx_full
        ) == pytest.approx(73728)

    # Switching to a non-DSPARK model builds a fresh pool without draft layers.
    plain_device_pool = SimpleNamespace(pool_name="swa", layer_num=40)
    assert get_transfer_size_per_unit(
        swa_host_pool, plain_device_pool, idx_swa
    ) == pytest.approx(135168 * 40)


def test_target_swa_policy_preserves_native_cache_params():
    from sglang_simulator.simulation.target_cache import TargetCache

    from sglang.srt.mem_cache.cache_init_params import CacheInitParams

    params = CacheInitParams(
        disable=False,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        page_size=128,
    )
    assert TargetCache.from_config({}).cache_params(params) is params
    key = "enable_decoder_swa_bounded_replay"
    projected = TargetCache.from_config({"target_cache": {key: True}}).cache_params(
        params
    )
    assert projected.decoder_swa_bounded_replay and projected.page_size == 128
    assert not params.decoder_swa_bounded_replay
    with pytest.raises(ValueError, match="boolean"):
        TargetCache.from_config({"target_cache": {key: "false"}})


def test_apply_simulator_server_args_dsv41_preserves_target_kv_layout(monkeypatch):
    from sglang_simulator.compat import apply_simulator_server_args
    from sglang_simulator.simulation.sglang.sgl_kernel_hook import (
        install_load_utils_stub,
    )
    from sglang_simulator.simulation.types import SchedulerConfig

    install_load_utils_stub()
    from sglang.srt.mem_cache import deepseek_v4_memory_pool
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
        KVLayout,
        resolve_compressed_kv_layout,
    )

    monkeypatch.setenv("SGLANG_USE_CPU_ENGINE", "1")
    monkeypatch.delenv("SGLANG_DSV4_KV_LAYOUT", raising=False)
    monkeypatch.delenv("SGLANG_DSV4_COMPRESSED_KV_LAYOUT", raising=False)

    # 1. flashmla_mega -> neutralized to flashmla for CPU init, but preserves V4.1 FP4 layout.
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
    assert SchedulerConfig(server_info=args).native_dsv4_attn_backend == "flashmla_mega"
    assert '"placement": "cpu"' in args.engram_config
    assert '"lookup": "auto"' in args.engram_config

    with _dsv4_target_kv_layout_scope(args):
        main_layout, comp_opt = deepseek_v4_memory_pool.select_dsv4_kv_layout()
        assert main_layout is KVLayout.V41
        c1_layout = resolve_compressed_kv_layout(main_layout, 1, comp_opt)
        c2_layout = resolve_compressed_kv_layout(main_layout, 2, comp_opt)
        assert main_layout.page_bytes(256) == 135_168
        assert c1_layout.page_bytes(256) == 73_728
        assert c2_layout.page_bytes(128) == 36_864

    # Explicit compressed KV layout override (fp8) is respected under flashmla_mega.
    monkeypatch.setenv("SGLANG_DSV4_COMPRESSED_KV_LAYOUT", "fp8")
    with _dsv4_target_kv_layout_scope(args):
        main_layout, comp_opt = deepseek_v4_memory_pool.select_dsv4_kv_layout()
        assert resolve_compressed_kv_layout(main_layout, 1, comp_opt) is KVLayout.V41
        assert (
            resolve_compressed_kv_layout(main_layout, 1, comp_opt).page_bytes(256)
            == 135_168
        )
    monkeypatch.delenv("SGLANG_DSV4_COMPRESSED_KV_LAYOUT", raising=False)

    # 2. Plain flashmla keeps native V4 layout on CPU (no target override).
    plain_args = SimpleNamespace(
        device="cpu",
        disaggregation_mode="prefill",
        dsv4_attn_backend="flashmla",
        disable_decode_cuda_graph=False,
        disable_prefill_cuda_graph=False,
    )
    apply_simulator_server_args(plain_args)
    assert plain_args._simulator_execution.dsv4_attn_backend == "flashmla"
    assert KVLayout.V4.page_bytes(256) == 149_760
    assert KVLayout.V4.page_bytes(128) == 74_880

    # 3. trtllm temporarily restores trtllm backend in runtime context for uniform-FP8 sizing.
    trt_args = SimpleNamespace(
        device="cpu",
        disaggregation_mode="null",
        dsv4_attn_backend="trtllm",
        disable_decode_cuda_graph=False,
        disable_prefill_cuda_graph=False,
    )
    apply_simulator_server_args(trt_args)
    assert trt_args.dsv4_attn_backend == "flashmla"
    assert trt_args._simulator_execution.dsv4_attn_backend == "trtllm"

    from sglang.srt.runtime_context import get_context, get_exec

    with get_context().override_server_args(dsv4_attn_backend="flashmla"):
        with _dsv4_target_kv_layout_scope(trt_args):
            assert get_exec().kernel.dsv4_attn_backend == "trtllm"
            assert deepseek_v4_memory_pool.select_dsv4_kv_layout() == (
                KVLayout.V4,
                None,
            )
        assert get_exec().kernel.dsv4_attn_backend == "flashmla"


def test_eager_bootstrap_handoff_is_nonblocking_and_completes(monkeypatch):
    from sglang_simulator.simulation.sglang import disaggregation as disagg

    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.disaggregation.fake.conn import FakeKVReceiver, FakeKVSender
    from sglang.srt.utils.network import get_free_port

    prefill_port = get_free_port()
    decode_port = get_free_port()
    decode_endpoint = f"tcp://127.0.0.1:{decode_port}"
    par = SimpleNamespace(
        attn_tp_rank=0, attn_cp_rank=0, attn_dp_rank=0, pp_rank=0, pp_size=1, nnodes=1
    )

    with (
        patch.object(ConfigManager, "_raw_config", {}),
        patch.object(disagg, "_decode_endpoint", return_value=decode_endpoint),
        patch("sglang.srt.runtime_context.get_parallel", return_value=par),
    ):
        p_server = disagg._PrefillBootstrapServer("127.0.0.1", prefill_port)
        d_server = disagg._DecodeBootstrapServer(decode_endpoint)
        try:
            Sender, create_receiver = disagg._wall_clock_endpoints(
                FakeKVSender, FakeKVReceiver
            )
            p_mgr = SimpleNamespace(
                connections={}, estimator=None, page_bytes=0, pp_local_result=False
            )
            d_mgr = SimpleNamespace(connections={})
            addr = f"127.0.0.1:{prefill_port}"

            # 1. Unmatched senders must never block per request (no N * 1ms accumulation).
            unmatched = [Sender(p_mgr, addr, 9000 + i) for i in range(64)]
            t0 = time.monotonic()
            for s in unmatched:
                assert s.poll() == KVPoll.Bootstrapping
            elapsed = time.monotonic() - t0
            assert elapsed < 0.05, (
                f"unmatched poll should be non-blocking, took {elapsed:.3f}s"
            )
            for s in unmatched:
                s.clear()

            # 2. Eager handoff sends P/D arrivals before poll() is called.
            room = 424242
            receiver = create_receiver(d_mgr, addr, room)
            receiver.send_metadata(kv_indices=[0, 1])
            assert receiver.reply is not None
            sender = Sender(p_mgr, addr, room)
            assert sender.reply is not None

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if sender.poll() == KVPoll.WaitingForInput:
                    break
                time.sleep(0.002)
            assert sender.matched is True

            sender.send(kv_indices=[0, 1])
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                s_st = sender.poll()
                r_st = receiver.poll()
                if s_st == KVPoll.Success and r_st == KVPoll.Success:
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


def test_decode_retraction_rebootstrap_dispatches_and_is_thread_safe(monkeypatch):
    """Verify BLOCKING rebootstrap dispatches HTTP recompute and handles all 3
    failure/completion orderings strictly on the scheduler thread."""
    from sglang_simulator.simulation.sglang import disaggregation as disagg

    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.disaggregation.fake.conn import FakeKVReceiver, FakeKVSender
    from sglang.srt.utils.network import get_free_port

    received = []
    done_ev = threading.Event()
    mode = {"behavior": "ok", "gate": threading.Event()}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append((self.path, body))
            behavior = mode["behavior"]
            if behavior == "gated_error":
                mode["gate"].wait(timeout=5.0)
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"late timeout")
                return
            if behavior == "immediate_error":
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"unavailable")
                return
            done_ev.set()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    http_port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    boot_port = get_free_port()
    decode_port = get_free_port()
    decode_endpoint = f"tcp://127.0.0.1:{decode_port}"
    serving = SimpleNamespace(host="127.0.0.1", port=http_port)
    par = SimpleNamespace(
        attn_tp_rank=0, attn_cp_rank=0, attn_dp_rank=0, pp_rank=0, pp_size=1, nnodes=1
    )

    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "BLOCKING")
    monkeypatch.setattr(disagg, "_TRANSPORT_HOOKS_INSTALLED", False)

    from sglang.srt.disaggregation.fake.conn import FakeKVManager
    from sglang.srt.disaggregation.utils import TransferBackend

    fake_utils = SimpleNamespace(
        TransferBackend=TransferBackend,
        KVClassType=SimpleNamespace(
            MANAGER="M", SENDER="S", RECEIVER="R", BOOTSTRAP_SERVER="B"
        ),
        _is_fake_transfer=lambda *a, **k: False,
        get_kv_class=lambda backend, cls_type: {
            "M": FakeKVManager,
            "S": FakeKVSender,
            "R": FakeKVReceiver,
            "B": object,
        }.get(cls_type),
    )
    fake_mc = SimpleNamespace(
        maybe_init_shared_mooncake_transfer_engine=lambda *a, **k: None
    )

    try:
        with (
            patch("sglang.srt.runtime_context.get_serving", return_value=serving),
            patch("sglang.srt.runtime_context.get_parallel", return_value=par),
            patch.object(ConfigManager, "_raw_config", {}),
            patch.object(disagg, "_decode_endpoint", return_value=decode_endpoint),
            patch("sglang.srt.disaggregation.utils", fake_utils, create=True),
            patch(
                "sglang.srt.distributed.device_communicators.mooncake_transfer_engine",
                fake_mc,
                create=True,
            ),
        ):
            disagg.install_transport_hooks()
            SimMgr = fake_utils.get_kv_class("mooncake", "M")
            Sender = fake_utils.get_kv_class("mooncake", "S")
            create_rcv = fake_utils.get_kv_class("mooncake", "R")

            p_server = disagg._PrefillBootstrapServer("127.0.0.1", boot_port)
            d_server = disagg._DecodeBootstrapServer(decode_endpoint)
            try:
                addr = f"127.0.0.1:{boot_port}"
                assert disagg._query_prefill_http_port(f"tcp://{addr}") == http_port

                d_mgr = SimMgr.__new__(SimMgr)
                d_mgr.connections = {}
                d_mgr._prefill_http_ports = {}
                d_mgr._recompute_executor = ThreadPoolExecutor(
                    max_workers=2, thread_name_prefix="sim-rebootstrap"
                )
                p_mgr = SimpleNamespace(
                    connections={}, estimator=None, page_bytes=0, pp_local_result=False
                )

                # Case 1: Normal dispatch succeeds.
                mode["behavior"] = "ok"
                rcv_ok = create_rcv(d_mgr, addr, 1001)
                d_mgr.submit_prefill_recompute(rcv_ok, {"rid": "req-ok"})
                assert done_ev.wait(timeout=5.0)
                assert received[-1] == ("/generate", {"rid": "req-ok"})
                rcv_ok.clear()

                # Case 2: Error BEFORE completion -> abort runs on scheduler thread, preserves reason.
                mode["behavior"] = "immediate_error"
                rcv_err = create_rcv(d_mgr, addr, 1002)
                abort_threads = []
                orig_abort = rcv_err.abort

                def tracked_abort():
                    abort_threads.append(threading.current_thread().ident)
                    return orig_abort()

                rcv_err.abort = tracked_abort
                d_mgr.submit_prefill_recompute(rcv_err, {"rid": "req-err"})
                deadline = time.monotonic() + 5.0
                while (
                    not rcv_err._recompute_future.done() and time.monotonic() < deadline
                ):
                    time.sleep(0.005)
                assert abort_threads == []
                assert rcv_err.poll() == KVPoll.Failed
                assert abort_threads == [threading.current_thread().ident]
                with pytest.raises(RuntimeError, match="HTTP Error 503|status=503"):
                    rcv_err.failure_exception()

                # Case 3: Late HTTP error AFTER KV transfer already succeeded -> stays Success!
                mode["behavior"] = "gated_error"
                mode["gate"].clear()
                rcv_late = create_rcv(d_mgr, addr, 1003)
                d_mgr.submit_prefill_recompute(rcv_late, {"rid": "req-late"})
                rcv_late.send_metadata(kv_indices=[0, 1])
                snd_late = Sender(p_mgr, addr, 1003)
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if snd_late.poll() == KVPoll.WaitingForInput:
                        break
                    time.sleep(0.002)
                snd_late.send(kv_indices=[0, 1])
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    s_st = snd_late.poll()
                    r_st = rcv_late.poll()
                    if s_st == KVPoll.Success and r_st == KVPoll.Success:
                        break
                    time.sleep(0.002)
                assert rcv_late.poll() == KVPoll.Success
                fut_late = rcv_late._recompute_future
                mode["gate"].set()
                if fut_late is not None:
                    deadline = time.monotonic() + 5.0
                    while not fut_late.done() and time.monotonic() < deadline:
                        time.sleep(0.005)
                assert rcv_late.poll() == KVPoll.Success

                # Case 4: Cleared before HTTP error -> stale error is ignored cleanly.
                mode["behavior"] = "gated_error"
                mode["gate"].clear()
                rcv_clr = create_rcv(d_mgr, addr, 1004)
                d_mgr.submit_prefill_recompute(rcv_clr, {"rid": "req-clr"})
                fut_clr = rcv_clr._recompute_future
                rcv_clr.clear()
                assert rcv_clr._recompute_future is None
                mode["gate"].set()
                deadline = time.monotonic() + 5.0
                while not fut_clr.done() and time.monotonic() < deadline:
                    time.sleep(0.005)
                assert rcv_clr.poll() == KVPoll.Failed

                d_mgr._recompute_executor.shutdown(wait=True)
            finally:
                d_server.shutdown()
                p_server.shutdown()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_transport_hooks_rebind_bootstrap_only_when_loaded(monkeypatch):
    from sglang_simulator.simulation.sglang import disaggregation as disagg

    sentinel = object()
    from sglang.srt.disaggregation.fake.conn import (
        FakeKVManager,
        FakeKVReceiver,
        FakeKVSender,
    )
    from sglang.srt.disaggregation.utils import TransferBackend

    fake_utils = SimpleNamespace(
        TransferBackend=TransferBackend,
        KVClassType=SimpleNamespace(
            MANAGER="M", SENDER="S", RECEIVER="R", BOOTSTRAP_SERVER="B"
        ),
        _is_fake_transfer=lambda *a, **k: False,
        get_kv_class=lambda backend, cls_type: {
            "M": FakeKVManager,
            "S": FakeKVSender,
            "R": FakeKVReceiver,
            "B": object,
        }.get(cls_type),
    )
    fake_mc = SimpleNamespace(maybe_init_shared_mooncake_transfer_engine=sentinel)

    # Order 1: bootstrap module is NOT in sys.modules -> must not fail or import it.
    monkeypatch.setenv("SGLANG_SIMULATOR_OUTPUT_MODE", "OFFLINE")
    monkeypatch.setattr(disagg, "_TRANSPORT_HOOKS_INSTALLED", False)
    monkeypatch.delitem(sys.modules, "sglang.srt.distributed.bootstrap", raising=False)
    with (
        patch("sglang.srt.disaggregation.utils", fake_utils, create=True),
        patch(
            "sglang.srt.distributed.device_communicators.mooncake_transfer_engine",
            fake_mc,
            create=True,
        ),
    ):
        disagg.install_transport_hooks()
    assert fake_mc.maybe_init_shared_mooncake_transfer_engine is not sentinel
    assert "sglang.srt.distributed.bootstrap" not in sys.modules

    # Order 2: bootstrap module IS already loaded -> cached reference is rebound.
    fake_mc2 = SimpleNamespace(maybe_init_shared_mooncake_transfer_engine=sentinel)
    fake_bootstrap = SimpleNamespace(
        maybe_init_shared_mooncake_transfer_engine=sentinel
    )
    monkeypatch.setattr(disagg, "_TRANSPORT_HOOKS_INSTALLED", False)
    monkeypatch.setitem(sys.modules, "sglang.srt.distributed.bootstrap", fake_bootstrap)
    with (
        patch("sglang.srt.disaggregation.utils", fake_utils, create=True),
        patch(
            "sglang.srt.distributed.device_communicators.mooncake_transfer_engine",
            fake_mc2,
            create=True,
        ),
    ):
        disagg.install_transport_hooks()
    assert fake_mc2.maybe_init_shared_mooncake_transfer_engine is not sentinel
    assert (
        fake_bootstrap.maybe_init_shared_mooncake_transfer_engine
        is fake_mc2.maybe_init_shared_mooncake_transfer_engine
    )
