"""CPU unit tests for Ergo MoE routing, breakable prefill gating, and collectives."""

import datetime
import os
import sys
import tempfile
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.deep_gemm import (
    DeepGemmRunnerOutput,
    post_permute_deep_gemm_to_standard,
)
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope
from sglang.srt.models import ergo as ergo_mod
from sglang.srt.runtime_context import get_forward, get_parallel, reset_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _cpu_pack_shared_routed(
    output: torch.Tensor,
    shared: torch.Tensor,
    routed: torch.Tensor,
    first_token: int,
) -> None:
    num_tokens = shared.shape[0]
    output[:num_tokens].copy_(shared)
    output[num_tokens:].zero_()
    if routed.shape[0] > 0:
        output[
            num_tokens + first_token : num_tokens + first_token + routed.shape[0]
        ].copy_(routed)


class _GlooGroupAdapter:
    def __init__(self, group, ca_comm=None):
        self._group = group
        self.ca_comm = ca_comm
        self.ops: list[tuple[str, tuple[int, ...]]] = []

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        self.ops.append(("all_reduce", tuple(tensor.shape)))
        out = tensor.clone()
        dist.all_reduce(out, group=self._group)
        return out

    def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        self.ops.append(("all_gather", tuple(tensor.shape)))
        world = dist.get_world_size(self._group)
        bufs = [torch.empty_like(tensor) for _ in range(world)]
        dist.all_gather(bufs, tensor.contiguous(), group=self._group)
        return torch.cat(bufs, dim=dim)


def _cpu_rms_norm_rows(
    rows: torch.Tensor, scale: torch.Tensor, eps: float
) -> torch.Tensor:
    if rows.shape[0] == 0:
        return rows
    return F.rms_norm(rows.float(), scale.shape, scale, eps).to(rows.dtype)


def _gloo_worker(rank: int, world_size: int, rendezvous_file: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        adapter = _GlooGroupAdapter(dist.group.WORLD)
        ffn = object.__new__(ergo_mod.ErgoMoEFeedForward)
        ffn.attn_tp_size = world_size
        ffn.attn_tp_rank = rank
        ffn.shard_shared_expert = True
        ffn.rms_norm_eps = 1e-6
        parallel = SimpleNamespace(attn_tp_group=adapter)
        pack_calls = 0

        def counting_pack(
            output: torch.Tensor,
            shared: torch.Tensor,
            routed: torch.Tensor,
            first_token: int,
        ) -> None:
            nonlocal pack_calls
            pack_calls += 1
            _cpu_pack_shared_routed(output, shared, routed, first_token)

        with (
            patch.object(ergo_mod, "get_parallel", return_value=parallel),
            patch.object(ergo_mod, "use_symmetric_memory", lambda _g: nullcontext()),
            patch.object(ergo_mod, "pack_shared_routed", counting_pack),
            patch.object(
                ergo_mod, "relu2", lambda x, fast_math=False: F.relu(x).square()
            ),
            patch.object(ergo_mod, "_rms_norm_rows_", _cpu_rms_norm_rows),
        ):
            for num_tokens in (0, 2, 10):
                hidden = 16
                gen = torch.Generator().manual_seed(100 + num_tokens)
                all_shared = torch.randn(
                    (world_size, num_tokens, hidden), generator=gen
                )
                all_routed_full = torch.randn((num_tokens, hidden), generator=gen)
                all_routed_partials = torch.randn(
                    (world_size, num_tokens, hidden), generator=gen
                )

                local_shared = all_shared[rank]
                local_slice = all_routed_full.tensor_split(world_size)[rank]
                expected_shared = all_shared.sum(dim=0)

                sh_comb, rt_comb = ffn._gather_routed_slices(
                    local_shared,
                    local_slice,
                    num_tokens=num_tokens,
                    combine_shared=True,
                )
                torch.testing.assert_close(sh_comb, expected_shared)
                torch.testing.assert_close(rt_comb, all_routed_full)

                sh_sep, rt_sep = ffn._gather_routed_slices(
                    local_shared,
                    local_slice,
                    num_tokens=num_tokens,
                    combine_shared=False,
                )
                torch.testing.assert_close(sh_sep, local_shared)
                torch.testing.assert_close(rt_sep, all_routed_full)

                ep_sh_comb, ep_rt_comb = ffn._reduce_allreduce_ep(
                    local_shared,
                    all_routed_partials[rank],
                    combine_shared=True,
                )
                expected_ep_routed = all_routed_partials.sum(dim=0)
                torch.testing.assert_close(ep_sh_comb, expected_shared)
                torch.testing.assert_close(ep_rt_comb, expected_ep_routed)

                ep_sh_sep, ep_rt_sep = ffn._reduce_allreduce_ep(
                    local_shared,
                    all_routed_partials[rank],
                    combine_shared=False,
                )
                torch.testing.assert_close(ep_sh_sep, local_shared)
                torch.testing.assert_close(ep_rt_sep, expected_ep_routed)

            hidden = 16
            dtype = torch.bfloat16
            max_packed_tokens = 10
            limit_bytes = (
                2
                * max_packed_tokens
                * hidden
                * torch.empty((), dtype=dtype).element_size()
            )
            verify_batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
            norm_scale = torch.linspace(0.8, 1.2, hidden, dtype=torch.float32)
            ffn.shared_expert_output_norm = SimpleNamespace(scale=norm_scale)

            for allreduce_ep in (False, True):
                ffn.allreduce_ep = allreduce_ep
                for num_tokens in (6, 10, 11, 16):
                    gen = torch.Generator().manual_seed(
                        500 + 100 * int(allreduce_ep) + num_tokens
                    )
                    hidden_states = torch.randn(
                        (num_tokens, hidden), generator=gen, dtype=dtype
                    )
                    # Quarter-step values keep 4-rank bf16 sums exact across ring chunks.
                    all_shared = (
                        torch.randint(
                            -8, 9, (world_size, num_tokens, hidden), generator=gen
                        ).to(dtype)
                        * 0.25
                    )
                    all_routed_full = (
                        torch.randint(-8, 9, (num_tokens, hidden), generator=gen).to(
                            dtype
                        )
                        * 0.25
                    )
                    all_routed_partials = (
                        torch.randint(
                            -8, 9, (world_size, num_tokens, hidden), generator=gen
                        ).to(dtype)
                        * 0.25
                    )
                    local_shared = all_shared[rank]
                    local_routed = (
                        all_routed_partials[rank]
                        if allreduce_ep
                        else all_routed_full.tensor_split(world_size)[rank]
                    )
                    expected_shared = _cpu_rms_norm_rows(
                        all_shared.sum(dim=0), norm_scale, ffn.rms_norm_eps
                    )
                    expected_routed = (
                        all_routed_partials.sum(dim=0)
                        if allreduce_ep
                        else all_routed_full
                    )
                    expected = (expected_routed.float() + expected_shared.float()).to(
                        dtype
                    )

                    ffn.shared_up_proj = lambda x: (x, None)

                    def shared_down(
                        _x: torch.Tensor,
                        skip_all_reduce: bool = False,
                        _local: torch.Tensor = local_shared,
                    ):
                        out = _local if skip_all_reduce else adapter.all_reduce(_local)
                        return out, None

                    ffn.shared_down_proj = shared_down
                    ffn._routed_experts = lambda _x, _rt=local_routed: _rt

                    adapter.ca_comm = SimpleNamespace(
                        disabled=False, max_size=limit_bytes
                    )
                    adapter.ops.clear()
                    pack_calls = 0
                    actual = ffn.forward(hidden_states, verify_batch)
                    actual_ops = list(adapter.ops)
                    actual_pack_calls = pack_calls

                    expect_packed = num_tokens <= max_packed_tokens
                    if expect_packed:
                        expected_ops = [("all_reduce", (2 * num_tokens, hidden))]
                        assert actual_pack_calls == 1
                    else:
                        assert actual_pack_calls == 0
                        if allreduce_ep:
                            expected_ops = [
                                ("all_reduce", (num_tokens, hidden)),
                                ("all_reduce", (num_tokens, hidden)),
                            ]
                        else:
                            q, rem = divmod(num_tokens, world_size)
                            gather_rows = q + (1 if rem else 0)
                            expected_ops = [
                                ("all_reduce", (num_tokens, hidden)),
                                ("all_gather", (gather_rows, hidden)),
                            ]
                    assert actual_ops == expected_ops

                    gathered_ops = [None] * world_size
                    dist.all_gather_object(
                        gathered_ops, actual_ops, group=dist.group.WORLD
                    )
                    assert all(ops == actual_ops for ops in gathered_ops)

                    adapter.ca_comm = SimpleNamespace(
                        disabled=False, max_size=1 if expect_packed else 1 << 20
                    )
                    adapter.ops.clear()
                    pack_calls = 0
                    counterpart = ffn.forward(hidden_states, verify_batch)
                    assert pack_calls == (0 if expect_packed else 1)
                    assert torch.equal(actual, expected)
                    assert torch.equal(actual, counterpart)

                    all_rank_outputs = [
                        torch.empty_like(actual) for _ in range(world_size)
                    ]
                    dist.all_gather(
                        all_rank_outputs, actual.contiguous(), group=dist.group.WORLD
                    )
                    for peer_out in all_rank_outputs:
                        assert torch.equal(actual, peer_out)
    finally:
        dist.destroy_process_group()


def test_ergo_moe_rejects_flashinfer_mxfp4_in_init():
    reset_context()
    cfg = ErgoConfig(
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        shared_intermediate_size=32,
        num_experts=8,
        num_experts_per_tok=2,
    )
    with (
        get_parallel().override(
            moe_tp_size=1,
            moe_ep_size=8,
            moe_ep_rank=3,
            attn_tp_size=8,
            attn_tp_rank=3,
        ),
        patch.object(ergo_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE),
        patch.object(
            ergo_mod,
            "get_moe_runner_backend",
            return_value=MoeRunnerBackend.FLASHINFER_MXFP4,
        ),
    ):
        with pytest.raises(ValueError, match="flashinfer_mxfp4.*layer_id=5, rank=3"):
            ergo_mod.ErgoMoEFeedForward(cfg, lid=5, qcfg=None, prefix="model.layers.5")
    reset_context()


def test_breakable_graph_break_only_in_prefill_scope():
    reset_context()
    ffn = object.__new__(ergo_mod.ErgoMoEFeedForward)
    calls = []

    def fake_run(x: torch.Tensor) -> torch.Tensor:
        calls.append(get_forward().is_extend_in_batch)
        return x + 1.0

    ffn._run_routed_experts = fake_run
    x = torch.zeros((4, 8))

    with (
        patch.object(ergo_mod, "is_in_breakable_cuda_graph", return_value=True),
        patch.object(
            ergo_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend.DEEPEP_V2
        ),
    ):
        # Decode / target-verify breakable graph stays outside prefill_graph_scope.
        with get_forward().scoped(is_extend_in_batch=False):
            out_decode = ffn._routed_experts(x)
            assert calls == [False]
            assert not get_forward().is_extend_in_batch
        torch.testing.assert_close(out_decode, torch.ones_like(x))

        # Prefill breakable graph enters prefill_graph_scope and forces extend flag.
        with (
            get_forward().scoped(is_extend_in_batch=False),
            prefill_graph_scope(full_graph=False),
        ):
            out_prefill = ffn._routed_experts(x)
            assert calls == [False, True]
            assert not get_forward().is_extend_in_batch
        torch.testing.assert_close(out_prefill, torch.ones_like(x))
    reset_context()


def test_eager_moe_short_circuits_before_prefill_scope_lookup():
    reset_context()
    ffn = object.__new__(ergo_mod.ErgoMoEFeedForward)
    ffn._run_routed_experts = lambda x: x + 2.0
    x = torch.zeros((4, 8))

    def fail_scope_lookup():
        raise AssertionError("is_in_prefill_graph_scope must not run on eager batches")

    with (
        patch.object(ergo_mod, "is_in_breakable_cuda_graph", return_value=False),
        patch.object(
            ergo_mod, "is_in_prefill_graph_scope", side_effect=fail_scope_lookup
        ),
    ):
        out = ffn._routed_experts(x)
    torch.testing.assert_close(out, torch.full_like(x, 2.0))
    reset_context()


def test_deep_gemm_no_combine_rows_reuses_src2dst_view():
    rows = torch.arange(24, dtype=torch.bfloat16).reshape(6, 4)
    topk_ids = torch.tensor([[0, -1], [-1, 2], [1, 0]], dtype=torch.int32)
    topk_weights = torch.ones((3, 2), dtype=torch.float32)
    runner_cfg = MoeRunnerConfig(
        num_experts=8,
        num_local_experts=4,
        top_k=2,
        no_combine=True,
        no_combine_rows=True,
    )
    for src2dst in (
        # Masked dispatch produces 1D int32 with -1 for remote routes.
        torch.tensor([0, -1, -1, 4, 2, 1], dtype=torch.int32),
        # Compact scatter produces 2D int32 with -1 for remote routes.
        torch.tensor([[0, -1], [-1, 4], [2, 1]], dtype=torch.int32),
    ):
        running_state = {
            "hidden_states_shape": (3, 4),
            "hidden_states_dtype": torch.bfloat16,
            "hidden_states_device": torch.device("cpu"),
            "topk_ids": topk_ids,
            "topk_weights": topk_weights,
            "src2dst": src2dst,
        }
        out = post_permute_deep_gemm_to_standard(
            DeepGemmRunnerOutput(hidden_states=rows),
            quant_info=None,
            runner_config=runner_cfg,
            running_state=running_state,
        )
        assert out.route_index is not None
        assert out.route_index.dtype == torch.int32
        assert out.route_index.shape == topk_ids.shape
        assert out.route_index.data_ptr() == src2dst.data_ptr()
        torch.testing.assert_close(out.route_index, src2dst.view_as(topk_ids))


def test_gather_routed_slices_skips_packed_allreduce_when_unsharded():
    ffn = object.__new__(ergo_mod.ErgoMoEFeedForward)
    ffn.attn_tp_size = 4
    ffn.attn_tp_rank = 1

    class _FakeGroup:
        def __init__(self):
            self.all_gather_calls = 0

        def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
            self.all_gather_calls += 1
            return torch.cat([x] * 4, dim=dim)

    group = _FakeGroup()
    parallel = SimpleNamespace(attn_tp_group=group)

    def fail_packed(*_args, **_kwargs):
        raise AssertionError("packed all-reduce must not run when combine_shared=False")

    ffn._allreduce_packed_shared_routed = fail_packed
    with patch.object(ergo_mod, "get_parallel", return_value=parallel):
        sh0 = torch.empty((0, 8))
        rt0 = torch.empty((0, 8))
        out_sh0, out_rt0 = ffn._gather_routed_slices(
            sh0, rt0, num_tokens=0, combine_shared=False
        )
        assert out_sh0 is sh0 and out_rt0 is rt0
        assert group.all_gather_calls == 0

        for num_tokens, local_rows in ((8, 2), (10, 3)):
            shared = torch.ones((num_tokens, 8))
            routed_slice = torch.ones((local_rows, 8))
            out_sh, out_rt = ffn._gather_routed_slices(
                shared, routed_slice, num_tokens=num_tokens, combine_shared=False
            )
            assert out_sh is shared
            assert out_rt.shape == (num_tokens, 8)
        assert group.all_gather_calls == 2


def test_should_combine_shared_respects_custom_allreduce_limit():
    ffn = object.__new__(ergo_mod.ErgoMoEFeedForward)
    ffn.shard_shared_expert = True
    group = SimpleNamespace(ca_comm=None)
    parallel = SimpleNamespace(attn_tp_group=group)
    decode_fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)
    verify_fb = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
    extend_fb = SimpleNamespace(forward_mode=ForwardMode.EXTEND)

    def hidden(num_tokens: int) -> torch.Tensor:
        return torch.empty((num_tokens, 8192), dtype=torch.bfloat16, device="meta")

    with patch.object(ergo_mod, "get_parallel", return_value=parallel):
        assert ffn._should_combine_shared(hidden(256), decode_fb) is True
        assert ffn._should_combine_shared(hidden(512), verify_fb) is True
        assert ffn._should_combine_shared(hidden(513), verify_fb) is False
        assert ffn._should_combine_shared(hidden(1024), verify_fb) is False
        assert ffn._should_combine_shared(hidden(256), extend_fb) is False

        group.ca_comm = SimpleNamespace(disabled=False, max_size=32 * 1024 * 1024)
        assert ffn._should_combine_shared(hidden(1024), verify_fb) is True
        assert ffn._should_combine_shared(hidden(1025), verify_fb) is False

        group.ca_comm = SimpleNamespace(disabled=False, max_size=8 * 1024 * 1024)
        assert ffn._should_combine_shared(hidden(256), verify_fb) is True
        assert ffn._should_combine_shared(hidden(512), verify_fb) is False

        group.ca_comm = SimpleNamespace(disabled=True, max_size=8 * 1024 * 1024)
        assert ffn._should_combine_shared(hidden(512), verify_fb) is True
        assert ffn._should_combine_shared(hidden(1024), verify_fb) is False

        group.ca_comm = SimpleNamespace(disabled=False, max_size=0)
        assert ffn._should_combine_shared(hidden(512), verify_fb) is True
        assert ffn._should_combine_shared(hidden(1024), verify_fb) is False

        ffn.shard_shared_expert = False
        assert ffn._should_combine_shared(hidden(256), decode_fb) is False


def test_dp_allreduce_ep_dispatch_and_idle_rank():
    from sglang.srt.layers.dp_attention import DpPaddingMode

    ffn = object.__new__(ergo_mod.ErgoMoEFeedForward)
    ffn.shard_shared_expert = True
    ffn.dp_allreduce_ep = True
    ffn._routed_experts = lambda g: g * 2.0

    # DP all-reduce EP never packs shared (attn_tp) with routed (tp) reductions.
    decode_fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)
    assert ffn._should_combine_shared(torch.empty((4, 8), dtype=torch.bfloat16), decode_fb) is False

    calls = []

    class _FakeGroup:
        def __init__(self, name: str):
            self.name = name

        def all_reduce(self, t: torch.Tensor) -> torch.Tensor:
            calls.append(("all_reduce", self.name, tuple(t.shape)))
            return t * 3.0

    tp_g, atp_g = _FakeGroup("tp"), _FakeGroup("attn_tp")

    def run_case(dp_size: int, tp_size: int, padding, local_rows: int, global_rows: int):
        calls.clear()
        p = SimpleNamespace(
            tp_size=tp_size,
            attn_dp_size=dp_size,
            attn_tp_size=tp_size // dp_size,
            tp_group=tp_g,
            attn_tp_group=atp_g,
        )
        fb = SimpleNamespace(dp_padding_mode=padding)
        x = torch.ones((local_rows, 8), dtype=torch.bfloat16)
        gbuf = torch.ones((global_rows, 8), dtype=torch.bfloat16)
        lbuf = torch.zeros((local_rows, 8), dtype=torch.bfloat16)

        def fake_rs(lo, ro):
            calls.append(("reduce_scatter", tuple(lo.shape), tuple(ro.shape)))
            lo.fill_(7.0)

        def fake_scatter(lo, ro, _fb):
            calls.append(("scatter", tuple(lo.shape), tuple(ro.shape)))
            if lo.shape[0] > 0:
                lo.copy_(ro[: lo.shape[0]])

        with (
            patch.object(ergo_mod, "get_parallel", return_value=p),
            patch.object(ergo_mod, "get_global_dp_buffer", return_value=gbuf),
            patch.object(
                ergo_mod,
                "get_local_dp_buffer",
                side_effect=lambda grp: (calls.append(("lbuf_group", grp.name)), lbuf)[1],
            ),
            patch.object(
                ergo_mod,
                "dp_gather_replicate",
                side_effect=lambda g, lx, _fb: calls.append(
                    ("gather", tuple(g.shape), tuple(lx.shape))
                ),
            ),
            patch.object(ergo_mod, "can_use_dp_reduce_scatter", return_value=True),
            patch.object(ergo_mod, "dp_reduce_scatter_tensor", side_effect=fake_rs),
            patch.object(ergo_mod, "dp_scatter", side_effect=fake_scatter),
        ):
            return ffn._forward_dp_allreduce_ep(x, fb), list(calls)

    # DP4/TP2/EP8 MAX_LEN -> reduce_scatter with attn_tp_group local buffer
    out, c = run_case(4, 8, DpPaddingMode.MAX_LEN, 4, 16)
    assert out.shape == (4, 8) and torch.all(out == 7.0)
    assert ("lbuf_group", "attn_tp") in c and ("reduce_scatter", (4, 8), (16, 8)) in c

    # DP8/TP1/EP8 MAX_LEN -> reduce_scatter with tp_group local buffer
    out, c = run_case(8, 8, DpPaddingMode.MAX_LEN, 2, 16)
    assert out.shape == (2, 8) and torch.all(out == 7.0)
    assert ("lbuf_group", "tp") in c and ("reduce_scatter", (2, 8), (16, 8)) in c

    # DP4/TP2/EP8 SUM_LEN active rank -> tp_group.all_reduce + dp_scatter
    out, c = run_case(4, 8, DpPaddingMode.SUM_LEN, 6, 10)
    assert out.shape == (6, 8) and torch.all(out == 6.0)
    assert ("all_reduce", "tp", (10, 8)) in c and ("scatter", (6, 8), (10, 8)) in c

    # DP4/TP2/EP8 SUM_LEN 0-row idle rank -> participates in gather + all_reduce, returns (0, 8)
    out, c = run_case(4, 8, DpPaddingMode.SUM_LEN, 0, 10)
    assert out.shape == (0, 8)
    assert ("all_reduce", "tp", (10, 8)) in c and ("scatter", (0, 8), (10, 8)) in c

    # Init rejects attn_cp_size > 1 under DP all-reduce EP.
    reset_context()
    cfg = ErgoConfig(
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        shared_intermediate_size=32,
        num_experts=8,
        num_experts_per_tok=2,
    )
    with (
        get_parallel().override(
            moe_tp_size=1,
            moe_ep_size=8,
            moe_ep_rank=0,
            attn_tp_size=2,
            attn_tp_rank=0,
            attn_dp_size=2,
            attn_cp_size=2,
        ),
        patch.object(ergo_mod, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE),
        patch.object(ergo_mod, "is_dp_attention_enabled", return_value=True),
    ):
        with pytest.raises(ValueError, match="attn_cp_size == 1"):
            ergo_mod.ErgoMoEFeedForward(cfg, lid=1, qcfg=None, prefix="model.layers.1")
    reset_context()


def test_ergo_collective_parity_4rank_gloo():
    with tempfile.TemporaryDirectory(prefix="ergo_gloo_") as tmpdir:
        rendezvous = os.path.join(tmpdir, "rendezvous")
        mp.spawn(_gloo_worker, args=(4, rendezvous), nprocs=4, join=True)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
