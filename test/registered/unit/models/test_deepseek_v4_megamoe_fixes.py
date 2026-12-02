"""CPU tests for the DeepSeek-V4 MegaMoE fixes at attention TP > 1: the MLP-sync padding rows in the
request indices, the per-rank MegaMoE token gate, and the ROCm start-up check of the prefill size.

The tests import the real modules and replace only the per-forward parallel and DP context, so they
need no GPU and no process group.

    python -m pytest test/registered/unit/models/test_deepseek_v4_megamoe_fixes.py -v
"""

from types import SimpleNamespace

import pytest
import torch

import sglang.srt.arg_groups.mega_moe_hook as hook
import sglang.srt.layers.attention.dsv4.dsv41_sparse as sparse
import sglang.srt.layers.moe.mega_moe_flydsl as mega
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


# ---------- request index of padding rows (dsv41_sparse.py) ----------


def req_indices(req, lens, num_tokens):
    mode = SimpleNamespace(
        is_decode=lambda: False, is_target_verify=lambda: False, is_extend=lambda: True
    )
    fb = SimpleNamespace(
        req_pool_indices=torch.tensor(req),
        forward_mode=mode,
        extend_seq_lens_cpu=lens,
        extend_seq_lens=torch.tensor(lens),
    )
    return sparse.token_req_indices(fb, num_tokens=num_tokens)


def test_req_indices_padded_rows_use_request_zero():
    out = req_indices([3, 5], [2, 3], num_tokens=8)
    assert out.tolist() == [3, 3, 5, 5, 5, 0, 0, 0]


@pytest.mark.parametrize("num_tokens", [None, 5])
def test_req_indices_unpadded(num_tokens):
    assert req_indices([3, 5], [2, 3], num_tokens).tolist() == [3, 3, 5, 5, 5]


# ---------- per-rank MegaMoE gate (mega_moe_flydsl.py) ----------


@pytest.fixture
def gate(monkeypatch):
    def run(global_tokens, attn_tp, mtpr=8192, rows=1, capture=False):
        monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR", str(mtpr))
        monkeypatch.setattr(
            mega,
            "get_moe_a2a_backend",
            lambda: SimpleNamespace(is_megamoe=lambda: True),
        )
        monkeypatch.setattr(mega, "get_is_capture_mode", lambda: capture)
        monkeypatch.setattr(mega, "get_dp_global_num_tokens", lambda: global_tokens)
        monkeypatch.setattr(mega, "is_dsa_enable_prefill_cp", lambda: False)
        monkeypatch.setattr(
            mega, "get_parallel", lambda: SimpleNamespace(attn_tp_size=attn_tp)
        )
        moe = SimpleNamespace(experts=SimpleNamespace(_mega_moe_weights_built=True))
        return mega.should_use_mega_moe(moe, torch.empty(rows, 8))

    return run


@pytest.mark.parametrize(
    "tokens,tp,expect",
    [
        ([32768], 4, True),  # 8192 per rank = MTPR
        ([32769], 4, False),  # ceil -> 8193 per rank
        ([16384], 4, True),  # a 16k chunk: the global count alone would exceed MTPR
        ([8193], 4, True),  # ceil -> 2049
        ([8192], 1, True),
        ([8193], 1, False),
        ([100, 32768], 4, True),
        ([32772, 3], 4, False),
    ],
)
def test_gate_per_rank_ceil_div_around_mtpr(gate, tokens, tp, expect):
    assert gate(tokens, tp) is expect


def test_gate_without_global_counts_uses_local_rows(gate):
    assert gate(None, 4, rows=8192) is True
    assert gate(None, 4, rows=8193) is False


def test_gate_capture_mode_always_true(gate):
    assert gate([10**6], 4, capture=True) is True


# ---------- start-up check of the largest prefill forward (mega_moe_hook.py) ----------


@pytest.fixture
def startup(monkeypatch):
    monkeypatch.setenv("SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR", "8192")
    monkeypatch.setattr(hook, "get_platform", lambda: SimpleNamespace(is_hip=True))

    def run(chunk, dp=1, cp=1, mode="null", graph=Backend.DISABLED, graph_max_bs=None):
        cfg = SimpleNamespace(
            moe_a2a_backend="megamoe",
            disaggregation_mode=mode,
            enable_prefill_cp=cp > 1,
            chunked_prefill_size=chunk,
            cuda_graph_config=SimpleNamespace(
                prefill=SimpleNamespace(
                    backend=graph, max_bs=graph_max_bs, bs=[graph_max_bs or 0]
                )
            ),
            tp_size=4,
            attn_dp_size=dp,
            attn_cp_size=cp,
            ep_size=4,
            moe_dp_size=1,
            dcp_size=1,
        )
        monkeypatch.setattr(hook, "resolving_view", lambda server_args: cfg)
        hook.validate_mega_moe_token_budget(None, "DeepseekV4ForCausalLM")

    return run


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(chunk=32768),  # 8192 per attention TP rank = MTPR
        dict(chunk=16384, dp=2),  # per DP rank, attention TP 2
        dict(chunk=16384, graph_max_bs=65536),  # graphs off: not captured
        dict(chunk=16384, cp=4),  # 4096 rows per CP rank
        dict(chunk=32768, cp=4),  # 8192 rows per CP rank = MTPR
        dict(chunk=65536, mode="decode"),  # a decode worker runs no chunk
        dict(chunk=65536, mode="decode", graph=Backend.BREAKABLE, graph_max_bs=32768),
    ],
)
def test_startup_accepts_prefill_within_mtpr_per_rank(startup, kwargs):
    startup(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        # Eager: the gate sends the chunk to the fallback MoE, which cannot
        # read the repacked MegaMoE weights.
        dict(chunk=32769),
        dict(chunk=16385, dp=2),
        # Capture: the gate is always true, so MegaMoE gets 8193 rows per rank.
        dict(chunk=16384, graph=Backend.BREAKABLE, graph_max_bs=32769),
        # Prefill CP: the gate counts the rows of one CP rank's shard.
        dict(chunk=65536, cp=4),
        dict(chunk=32769, cp=4),
        # A decode worker with an explicit prefill graph backend still captures.
        dict(chunk=16384, mode="decode", graph=Backend.BREAKABLE, graph_max_bs=32769),
    ],
)
def test_startup_rejects_prefill_above_mtpr_per_rank(startup, kwargs):
    with pytest.raises(ValueError, match="8192 x"):
        startup(**kwargs)


def test_startup_rejects_unbounded_prefill(startup):
    with pytest.raises(ValueError, match="--chunked-prefill-size"):
        startup(chunk=-1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
