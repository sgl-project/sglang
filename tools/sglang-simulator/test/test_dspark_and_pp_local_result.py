"""Focused unit tests for PP_PD_LOCAL_RESULT handoff, DSPARK SWA sizing/transfer, and CPU mamba stubs."""

from types import SimpleNamespace

import pytest
from sglang_simulator.simulation.manager import StateManager
from sglang_simulator.simulation.sglang.disaggregation import _PrefillLink, _Room
from sglang_simulator.simulation.sglang.mem_pool_host import get_transfer_size_per_unit
from sglang_simulator.simulation.sglang.model_runner import _dspark_swa_sizing_scope


def test_prefill_link_waits_for_last_stage_under_pp_local_result():
    sent = []
    link = _PrefillLink(
        lambda peer, room, status: sent.append((peer, room, status)),
        0.0,
        require_last_stage=True,
    )
    room = b"42"
    state = _Room(peers={b"P": b"p0", b"D": b"d0"}, finished={b"p0", b"d0"})
    link.rooms[room] = state

    # PP0 and Decode finished, but last PP stage has not signaled yet.
    link.complete_if_ready(room, state)
    assert sent == []
    assert room in link.rooms

    # Once last PP stage completes, both peers receive ok and room is cleared.
    state.last_finished = True
    link.complete_if_ready(room, state)
    assert set(sent) == {(b"p0", room, b"ok"), (b"d0", room, b"ok")}
    assert room not in link.rooms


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
