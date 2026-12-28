"""The long-KV verify split of Inkling2 on gfx950 sizes its partial buffers by the
server's context length. Runs on CPU: the split and combine kernels are replaced by
recorders, and the device-side split geometry runs as plain Python."""

import inspect
import sys
from types import SimpleNamespace

import pytest
import torch
import triton.language as tl

from sglang.kernels.ops.attention import inkling2_attn_hip as attention_hip
from sglang.srt.environ import envs
from sglang.srt.layers.attention import triton_backend_hip
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Inkling2 global layers at TP8: 6 query heads and 1 KV head per rank.
H, HKV, D, EXT, PAGE = 6, 1, 128, 1024, 128
BASE_SPLITS = 32
THRESHOLDS = (262_144, 524_288)  # 32 and 64 splits of 8192 keys


@pytest.mark.parametrize(
    "context_len, splits",
    [
        (None, 128),
        (0, 32),
        (131_072, 32),
        (262_144, 32),
        (262_145, 64),
        (524_288, 64),
        (524_289, 128),
        (1_048_576, 128),
        (10_000_000, 128),
    ],
)
def test_split_count_follows_the_context_length(context_len, splits):
    """The smallest of 32, 64 and 128 splits that gives each at most 8192 keys of the
    longest prefix; an unknown context length takes the most."""
    assert attention_hip.long_kv_verify_splits(context_len, BASE_SPLITS) == splits


def test_split_keys_are_the_kernels_target():
    for kernel in (attention_hip._rel_verify_split, attention_hip._rel_verify_combine):
        target = inspect.signature(kernel.fn).parameters["TARGET"].default
        assert target == attention_hip.VERIFY_LONG_KV_SPLIT_KEYS


@pytest.fixture
def device_geometry(monkeypatch):
    """_t2_geometry (the splits and chunk each request takes on the device) as plain
    Python: its tl.where, tl.maximum and tl.static_range work on integers."""
    monkeypatch.setattr(tl, "static_range", range)
    monkeypatch.setattr(tl, "where", lambda cond, a, b: a if cond else b)
    monkeypatch.setattr(tl, "maximum", max)

    def geometry(prefix, splits):
        return attention_hip._t2_geometry.fn(
            prefix,
            splits,
            BASE_SPLITS,
            attention_hip.VERIFY_LONG_KV_SPLIT_KEYS,
            attention_hip.VERIFY_MIN_CHUNK,
        )

    return geometry


@pytest.mark.parametrize("context_len", [1, 100_000, *THRESHOLDS, 700_000, 1_048_576])
def test_cap_keeps_the_partition_of_every_prefix_in_the_context(
    device_geometry, context_len
):
    """A prefix within the context splits into the same (count, chunk) under the cap
    as under the most splits, so its result is unchanged; the longest one takes every
    split the cap allows."""
    cap = attention_hip.long_kv_verify_splits(context_len, BASE_SPLITS)
    for prefix in (0, 1, 63, 64, 4096, context_len // 2, context_len - 1, context_len):
        assert device_geometry(prefix, cap) == device_geometry(prefix, 128)
    assert device_geometry(context_len, 128)[0] == cap


@pytest.mark.parametrize("cap", [32, 64, 128])
def test_prefix_beyond_the_cap_is_still_covered(device_geometry, cap):
    """A prefix longer than the context length gets the cap's splits with longer
    chunks, which still cover all its keys."""
    for prefix in (1, *THRESHOLDS, 262_145, 524_289, 1_048_576, 3_000_000):
        count, chunk = device_geometry(prefix, cap)
        assert count <= cap and count * chunk >= prefix


class _Launches:
    """Stands in for a Triton kernel: records the grid and the arguments it is
    launched with by name, and runs nothing."""

    def __init__(self, kernel):
        self.names = list(inspect.signature(kernel.fn).parameters)
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            named = dict(zip(self.names, args))
            named.update({k: v for k, v in kwargs.items() if k in self.names})
            self.calls.append((grid, named))

        return launch


def _verify_launches(monkeypatch, batch, *, long_kv, window=-1, context_len=None):
    """The (grid, arguments) of the split and the combine launches of a verify of 8
    tokens per request on CPU tensors."""
    split = _Launches(attention_hip._rel_verify_split)
    combine = _Launches(attention_hip._rel_verify_combine)
    monkeypatch.setattr(attention_hip, "_rel_verify_split", split)
    monkeypatch.setattr(attention_hip, "_rel_verify_combine", combine)
    monkeypatch.setattr(attention_hip, "is_gfx95_supported", lambda: True)
    ext, tokens = 8, batch * 8
    q = torch.zeros(tokens, H, D, dtype=torch.bfloat16)
    k_ext = torch.zeros(tokens, HKV, D, dtype=torch.bfloat16)
    pool = torch.zeros(PAGE, HKV, D, dtype=torch.bfloat16)
    with envs.SGLANG_OPT_INKLING2_ROCM_VERIFY_LONG_KV.override(long_kv):
        attention_hip.rel_verify_attention(
            q, k_ext, k_ext, pool, pool, torch.zeros(tokens, H, EXT, dtype=q.dtype),
            torch.empty(q.shape), torch.empty(tokens, H),
            torch.arange(0, tokens + 1, ext, dtype=torch.int32),
            torch.zeros(batch + 1, dtype=torch.int32),
            torch.zeros(0, dtype=torch.int64),
            ext, D**-0.5, window=window, page_size=PAGE, context_len=context_len,
        )  # fmt: skip
    return split.calls[-1], combine.calls[-1]


@pytest.mark.parametrize(
    "context_len, splits",
    [
        (None, 128),
        (131_072, 32),
        (262_144, 32),
        (262_145, 64),
        (524_288, 64),
        (524_289, 128),
        (1_048_576, 128),
    ],
)
def test_partial_buffers_and_grid_follow_the_context_length(
    monkeypatch, context_len, splits
):
    """With the long-KV split on, a global layer's grid, SPLITS and partial buffers
    (a 64-row tile of 6 heads x 8 tokens per request and split) take the capped count."""
    batch = 6
    (grid, split), (_, combine) = _verify_launches(
        monkeypatch, batch, long_kv=True, context_len=context_len
    )
    assert grid == (batch, HKV, splits)
    for launch in (split, combine):
        assert launch["SPLITS"] == splits and launch["T2"] is True
        assert launch["S_BASE"] == BASE_SPLITS
        assert launch["Mid_O"].shape == (batch, HKV, splits, 64, D)
        assert launch["Mid_L"].shape == (batch, HKV, splits, 64)
        assert launch["Mid_O"].dtype == launch["Mid_L"].dtype == torch.float32
    assert split["Mid_O"] is combine["Mid_O"] and split["Mid_L"] is combine["Mid_L"]


@pytest.mark.parametrize("context_len", [None, 131_072, 10_000_000])
@pytest.mark.parametrize(
    "long_kv, batch, window, splits",
    [
        (False, 6, -1, 32),  # a global layer without the long-KV split
        (False, 6, 1023, 16),  # window layers
        (True, 6, 1023, 16),
        (False, 2, -1, 128),  # one or two requests per KV head (small batch)
        (True, 2, -1, 128),
    ],
)
def test_other_launches_keep_their_split_counts(
    monkeypatch, context_len, long_kv, batch, window, splits
):
    """Without the long-KV split, and for the window layers and small batches it does
    not cover, the split count is fixed whatever the context length."""
    (grid, split), (_, combine) = _verify_launches(
        monkeypatch, batch, long_kv=long_kv, window=window, context_len=context_len
    )
    assert grid[2] == split["SPLITS"] == combine["SPLITS"] == splits
    assert split["Mid_O"].shape[2] == splits
    assert not split.get("T2") and not combine.get("T2")


@pytest.mark.parametrize("lstages, lmin", [(0, 64), (4, 64), (3, 48)])
@pytest.mark.parametrize(
    "context_len, splits", [(None, 128), (131_072, 32), (500_000, 64)]
)
def test_load_pipeline_knobs_go_with_the_capped_splits(
    monkeypatch, context_len, splits, lstages, lmin
):
    """The load-pipeline depth and its minimum of far tiles reach the split launch next
    to the capped split count and do not change it; depth 0 passes neither."""
    with (
        envs.SGLANG_OPT_INKLING2_ROCM_VERIFY_LONG_KV_LSTAGES.override(lstages),
        envs.SGLANG_OPT_INKLING2_ROCM_VERIFY_LONG_KV_LMIN.override(lmin),
    ):
        (grid, split), (_, combine) = _verify_launches(
            monkeypatch, 6, long_kv=True, context_len=context_len
        )
    assert grid == (6, HKV, splits)
    assert split["SPLITS"] == combine["SPLITS"] == splits and split["T2"] is True
    if lstages:
        assert split["LSTAGES"] == lstages and split["LMIN"] == lmin
    else:
        assert "LSTAGES" not in split and "LMIN" not in split


def test_backend_state_holds_the_context_length():
    model_runner = SimpleNamespace(
        is_draft_worker=False,
        spec_algorithm=SimpleNamespace(is_dspark=lambda: False),
        model_config=SimpleNamespace(
            context_len=262_144,
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
        ),
    )
    backend = SimpleNamespace()
    triton_backend_hip.init_inkling2_state(backend, model_runner, 8)
    assert backend.rel_verify_context_len == 262_144


@pytest.mark.parametrize("max_extend_len", [8, 64])
def test_only_the_verify_launch_gets_the_context_length(monkeypatch, max_extend_len):
    launched = []
    monkeypatch.setattr(
        attention_hip,
        "rel_verify_attention",
        lambda *args, **kwargs: launched.append(("verify", kwargs)),
    )
    monkeypatch.setattr(
        attention_hip,
        "rel_extend_attention",
        lambda *args, **kwargs: launched.append(("extend", kwargs)),
    )
    pool = torch.zeros(PAGE, HKV, D, dtype=torch.bfloat16)
    backend = SimpleNamespace(
        forward_metadata=SimpleNamespace(
            max_extend_len=max_extend_len, qo_indptr=torch.zeros(2, dtype=torch.int32)
        ),
        kv_layers=SimpleNamespace(
            read=lambda layer_id: SimpleNamespace(key=lambda: pool, value=lambda: pool)
        ),
        page_size=PAGE,
        rel_verify_context_len=300_000,
    )
    layer = SimpleNamespace(
        layer_id=0, scaling=D**-0.5, tp_q_head_num=H, tp_k_head_num=HKV,
        tp_v_head_num=HKV, qk_head_dim=D, v_head_dim=D,
    )  # fmt: skip
    tokens = max_extend_len
    q = torch.zeros(tokens, H * D, dtype=torch.bfloat16)
    k = torch.zeros(tokens, HKV * D, dtype=torch.bfloat16)
    triton_backend_hip.forward_rel_extend(
        backend, q, k, k, torch.zeros_like(q), None,
        torch.zeros(tokens, H, EXT, dtype=q.dtype), layer,
        torch.zeros(2, dtype=torch.int32), torch.zeros(0, dtype=torch.int64), -1, True,
    )  # fmt: skip
    ((kind, kwargs),) = launched
    if max_extend_len == 8:
        assert kind == "verify" and kwargs["context_len"] == 300_000
    else:
        assert kind == "extend" and "context_len" not in kwargs


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
