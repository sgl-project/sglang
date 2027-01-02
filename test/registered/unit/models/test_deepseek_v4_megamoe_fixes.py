"""CPU tests for the DeepSeek-V4 MegaMoE fixes at attention TP > 1: the MLP-sync padding rows in the
request indices, which the HIP backend builds once per eager extend, the per-rank MegaMoE token gate,
and the ROCm start-up check of the prefill size.

The tests import the real modules and replace only the per-forward parallel and DP context, so they
need no GPU and no process group.

    python -m pytest test/registered/unit/models/test_deepseek_v4_megamoe_fixes.py -v
"""

from types import SimpleNamespace

import pytest
import torch

import sglang.srt.arg_groups.mega_moe_hook as hook
import sglang.srt.layers.attention.deepseek_v4_backend as dsv4_backend
import sglang.srt.layers.attention.deepseek_v4_backend_hip_radix as hip_backend
import sglang.srt.layers.attention.dsa.utils as dsa_utils
import sglang.srt.layers.attention.dsv4.dsv41_sparse as sparse
import sglang.srt.layers.moe.mega_moe_flydsl as mega
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils import capture_mode
from sglang.srt.runtime_context import get_flags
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


# ---------- low-ratio rows built once per HIP eager extend (deepseek_v4_backend_hip_radix.py) ----------


def low_ratio_metadata():
    return hip_backend.DSV4Metadata(
        core_attn_metadata=SimpleNamespace(low_ratios=(1, 2)), indexer_metadata=None
    )


def extend_batch(lens, num_tokens, prefix=None, mode=ForwardMode.EXTEND):
    prefix = prefix or [0] * len(lens)
    positions = torch.cat([torch.arange(p, p + n) for p, n in zip(prefix, lens)])
    return SimpleNamespace(
        forward_mode=mode,
        req_pool_indices=torch.tensor([5, 7, 9][: len(lens)]),
        extend_seq_lens=torch.tensor(lens, dtype=torch.int32),
        extend_seq_lens_cpu=lens,
        positions=torch.nn.functional.pad(positions, (0, num_tokens - len(positions))),
        attn_cp_metadata=None,
        encoder_swa_replay=False,
    )


def low_ratio_sources(meta, fb, num_layers=1):
    """Runs the shared forward_low_ratio_sources; returns (rows, req, pos) per call."""
    seen = []
    backend = SimpleNamespace(
        forward_metadata=meta,
        tail_source_kv_layer_id=None,
        enable_decode_dp_for_prefill_cp=False,
        _low_ratio_in_prefill_graph=lambda: False,
        _low_ratio_compress=lambda layer, x, req, pos, fb, **_: seen.append(
            (x.shape[0], req, pos)
        ),
        _low_ratio_index_topk=lambda layer, x, q_lora, req, pos, fb, **_: seen.append(
            (x.shape[0], req, pos)
        ),
    )
    rows = fb.positions.shape[0]
    for layer_id in range(num_layers):
        hip_backend.DeepseekV4HipRadixBackend.forward_low_ratio_sources(
            backend,
            layer=SimpleNamespace(layer_id=layer_id, compressor=1, indexer=1),
            x=torch.zeros(rows, 4),
            q_lora=torch.zeros(rows, 4),
            positions=fb.positions,
            forward_batch=fb,
        )
    return seen


@pytest.fixture
def hip_init(monkeypatch):
    # Prefill CP is configured; a batch runs it when it carries CP metadata.
    monkeypatch.setattr(dsa_utils, "is_dsa_enable_prefill_cp", lambda: True)
    calls = []

    def counted(*args, **kwargs):
        calls.append(kwargs.get("num_tokens"))
        return sparse.token_req_indices(*args, **kwargs)

    monkeypatch.setattr(dsv4_backend, "token_req_indices", counted)
    monkeypatch.setattr(hip_backend, "token_req_indices", counted)

    def run(fb, tail=None, in_graph_rows=None):
        meta = low_ratio_metadata()

        def in_graph(fb):
            if in_graph_rows is not None:
                meta.low_ratio_req_indices, meta.low_ratio_pos_i64 = in_graph_rows

        backend = SimpleNamespace(
            mtp_enabled=False,
            enable_decoder_swa_bounded_replay=tail is not None,
            is_draft_worker=False,
            _build_forward_metadata=lambda fb: meta,
            init_forward_metadata_in_graph=in_graph,
            _refresh_fp4_prefill_workspace=lambda fb: None,
            _build_late_layer_tail_metadata=lambda fb: tail,
            _builds_low_ratio_extend_rows=(
                hip_backend.DeepseekV4HipRadixBackend._builds_low_ratio_extend_rows
            ),
        )
        hip_backend.DeepseekV4HipRadixBackend.init_forward_metadata(backend, fb)
        return backend

    run.calls = calls
    return run


@pytest.mark.parametrize(
    "lens,num_tokens,prefix,mode",
    [
        ([3, 2], 8, None, ForwardMode.EXTEND),  # MLP-sync padding rows
        ([3, 2], 5, [4, 0], ForwardMode.EXTEND),  # a later chunk of a chunked prefill
        ([1, 3], 4, None, ForwardMode.MIXED),
    ],
    ids=["padded", "chunked_prefill", "mixed"],
)
def test_hip_extend_rows_match_the_per_layer_call(
    hip_init, lens, num_tokens, prefix, mode
):
    fb = extend_batch(lens, num_tokens, prefix, mode)
    per_layer = low_ratio_sources(low_ratio_metadata(), fb)
    meta = hip_init(fb).forward_metadata
    assert meta.low_ratio_req_indices is not None
    built_once = low_ratio_sources(meta, fb)
    assert len(per_layer) == len(built_once) == 2  # compressor and indexer
    for (rows, req, pos), (rows_once, req_once, pos_once) in zip(per_layer, built_once):
        assert rows == rows_once == num_tokens
        assert torch.equal(req, req_once) and torch.equal(pos, pos_once)


def test_hip_eager_extend_builds_rows_once_per_forward(hip_init):
    fb = extend_batch([3, 2], 8)
    low_ratio_sources(low_ratio_metadata(), fb, num_layers=38)
    assert hip_init.calls == [8] * 38  # before: one call per low-ratio layer
    hip_init.calls.clear()
    meta = hip_init(fb).forward_metadata
    low_ratio_sources(meta, fb, num_layers=38)
    assert hip_init.calls == [8]
    assert meta.low_ratio_req_indices.tolist() == [5, 5, 5, 7, 7, 0, 0, 0]


def test_hip_extend_rows_leave_the_decoder_tail_rows(hip_init):
    tail = low_ratio_metadata()
    tail_req, tail_pos = torch.tensor([5, 7]), torch.tensor([2, 1])
    tail.low_ratio_req_indices, tail.low_ratio_pos_i64 = tail_req, tail_pos
    backend = hip_init(extend_batch([3, 2], 5), tail=tail)
    assert backend.tail_forward_metadata is tail
    assert tail.low_ratio_req_indices is tail_req
    assert tail.low_ratio_pos_i64 is tail_pos
    assert backend.forward_metadata.low_ratio_req_indices.tolist() == [5, 5, 5, 7, 7]


@pytest.mark.parametrize(
    "case", ["prefill_cp", "prefill_graph_capture", "decode_graph_capture"]
)
def test_hip_extend_rows_not_built_under_cp_or_capture(hip_init, monkeypatch, case):
    fb = extend_batch([3, 2], 8)
    if case == "prefill_cp":
        fb.attn_cp_metadata = SimpleNamespace()
    elif case == "prefill_graph_capture":
        monkeypatch.setattr(get_flags().dp, "capturing_prefill_graph", True)
    else:
        monkeypatch.setattr(capture_mode, "is_capture_mode", True)
    meta = hip_init(fb).forward_metadata
    assert meta.low_ratio_req_indices is None and meta.low_ratio_pos_i64 is None
    assert hip_init.calls == []


@pytest.mark.parametrize(
    "mode",
    [ForwardMode.TARGET_VERIFY, ForwardMode.DRAFT_EXTEND_V2],
    ids=["target_verify", "draft_extend_v2"],
)
def test_hip_rows_of_other_modes_unchanged(hip_init, mode):
    rows = (torch.tensor([5, 7]), torch.tensor([3, 4]))
    verify = mode.is_target_verify()
    meta = hip_init(
        extend_batch([1, 1], 2, mode=mode), in_graph_rows=rows if verify else None
    ).forward_metadata
    assert meta.low_ratio_req_indices is (rows[0] if verify else None)
    assert meta.low_ratio_pos_i64 is (rows[1] if verify else None)
    assert hip_init.calls == []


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
