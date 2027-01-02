"""The gfx1250 MegaMoE receive bound: every rank must pass the same one, it must cover
every row its peers send, and rows over capacity must not reach the plain MoE path."""

import sys
from types import SimpleNamespace

import pytest
import torch

import sglang.srt.layers.moe.mega_moe_flydsl as mega
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=5, stage="base-b", runner_config="1-gpu-small-amd")

DISPATCH = "SGLANG_AMD_FLYDSL_MEGA_DISPATCH"


@pytest.fixture
def ranks(monkeypatch):
    """Set the DP counts, attention widths, dispatch and prefill graph backend."""

    def set_ranks(
        counts, *, attn_tp=1, dispatch="mori", prefill=Backend.DISABLED, capturing=False
    ):
        monkeypatch.setenv(DISPATCH, dispatch)
        monkeypatch.setattr(mega, "is_dsa_enable_prefill_cp", lambda: False)
        monkeypatch.setattr(mega, "get_dp_global_num_tokens", lambda: counts)
        monkeypatch.setattr(
            mega,
            "get_parallel",
            lambda: SimpleNamespace(
                attn_tp_size=attn_tp, attn_dp_size=len(counts or [0]), moe_ep_group=None
            ),
        )
        monkeypatch.setattr(
            mega,
            "get_flags",
            lambda: SimpleNamespace(
                dp=SimpleNamespace(capturing_prefill_graph=capturing)
            ),
        )
        graph = SimpleNamespace(prefill=SimpleNamespace(backend=prefill))
        monkeypatch.setattr(
            mega,
            "get_exec",
            lambda: SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=graph)),
        )

    return set_ranks


@pytest.mark.parametrize("dispatch", ["mori", "compact"])
@pytest.mark.parametrize("counts", [[32] * 4, [33, 1, 0, 7], [0, 0, 0, 5]])
def test_attention_tp_bound_covers_every_row_and_agrees(ranks, dispatch, counts):
    ranks(counts, attn_tp=2, dispatch=dispatch)
    # What each EP rank dispatches: its attention TP share, or one dummy row.
    rows = [
        max(1, len(part)) for n in counts for part in torch.arange(n).tensor_split(2)
    ]
    bounds = {mega._recv_token_bound(n, 8, 8 * 4096) for n in rows}
    assert len(bounds) == 1
    assert bounds.pop() >= sum(rows)


def test_prefill_graphs_drop_the_compact_bound_only(ranks):
    """A rank replaying a prefill graph passes no bound, so its eager peers must not
    either: the compact senders lay rows out by it."""
    on = Backend.BREAKABLE
    ranks([32] * 4, attn_tp=2, dispatch="compact", prefill=on)
    assert mega._recv_token_bound(16, 8, 8 * 4096) is None
    ranks([32] * 4, attn_tp=2, dispatch="mori", prefill=on)
    assert mega._recv_token_bound(16, 8, 8 * 4096) == 128
    ranks([32] * 4, attn_tp=2, dispatch="mori", prefill=on, capturing=True)
    assert mega._recv_token_bound(16, 8, 8 * 4096) is None


@pytest.mark.parametrize("dispatch, expected", [("compact", True), ("mori", False)])
def test_compact_gets_every_dp_count_under_dp_lm_head(monkeypatch, dispatch, expected):
    """Without them each rank sees its own count and the bound falls back to capacity."""
    from sglang.srt.layers import dp_attention

    parallel = SimpleNamespace(
        attn_dp_enabled=True,
        num_dp_ranks=4,
        moe_dense_tp_size=1,
        enable_dp_lm_head=True,
        tp_size=8,
        attn_tp_size=2,
        attn_cp_size=1,
        attn_dp_size=4,
        lm_head_vp_size=1,
    )
    moe = SimpleNamespace(elastic_ep_backend=None)
    monkeypatch.setenv(DISPATCH, dispatch)
    monkeypatch.setattr(dp_attention, "_is_hip", True)
    monkeypatch.setattr(dp_attention, "_is_gfx1250", True)
    monkeypatch.setattr(dp_attention, "get_parallel", lambda: parallel)
    monkeypatch.setattr(dp_attention, "get_exec", lambda: SimpleNamespace(moe=moe))
    megamoe = MoeA2ABackend.MEGAMOE
    assert dp_attention.require_mlp_tp_gather(moe_a2a_backend=megamoe) is expected


@pytest.mark.parametrize("gfx1250, dp", [(True, 4), (True, 1), (False, 4)])
def test_rows_over_capacity_raise_only_where_the_fallback_is_wrong(
    ranks, monkeypatch, gfx1250, dp
):
    ranks([4097] + [1] * (dp - 1))
    monkeypatch.setattr(mega, "_is_gfx1250", gfx1250)
    monkeypatch.setattr(mega, "_mtpr", lambda: 4096)
    monkeypatch.setattr(mega, "get_moe_a2a_backend", lambda: MoeA2ABackend.MEGAMOE)
    rows = torch.zeros(4097, 1)
    moe = SimpleNamespace(experts=SimpleNamespace(_mega_moe_weights_built=True))
    if gfx1250 and dp > 1:
        with pytest.raises(RuntimeError, match="MEGA_MOE_MTPR=4096"):
            mega.should_use_mega_moe(moe, rows)
    else:
        assert not mega.should_use_mega_moe(moe, rows)
    ranks([4096] + [1] * (dp - 1))
    assert mega.should_use_mega_moe(moe, rows[:4096])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
