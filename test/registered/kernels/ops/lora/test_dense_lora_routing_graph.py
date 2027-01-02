"""Dense route cache lifetime across warmup, capture, and replay."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")

from sglang.kernels.ops.lora.common.lora_a import grouped_lora_a
from sglang.kernels.ops.lora.moe.lora_b import run_lora_b
from sglang.srt.lora.backend.triton_v2_backend import TritonV2LoRABackend
from sglang.srt.lora.dense.plan import DensePlan, Overlap
from sglang.srt.lora.moe.plan import (
    BFamily,
    BSpec,
    RouteBuilderFamily,
    RouteRequirement,
    Site,
)
from sglang.srt.lora.moe.routing import build_moe_routes
from sglang.srt.lora.utils import Phase
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    BreakableCUDAGraph,
    BreakableCUDAGraphCapture,
    enable_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
    set_tc_piecewise_forward_context,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _bind(runner, slots, *, graph_mode, prefill=False):
    runner.begin_batch(
        token_slots=slots,
        lora_ranks=torch.tensor([16, 8, 0, 4], device="cuda", dtype=torch.int32),
        scalings=torch.tensor([1.0, 0.5, 1.0, 2.0], device="cuda"),
        num_tokens=slots.numel(),
        phase=Phase.PREFILL if prefill else Phase.DECODE,
        graph_mode=graph_mode,
        is_prefill_graph=prefill,
    )


@pytest.mark.parametrize(
    "overlap,moe_first",
    # the two publication directions; NONE has no cross-stream traffic
    [(Overlap.A, False), (Overlap.AB_DELTA, True)],
    ids=["dense-first-a", "moe-first-ab_delta"],
)
def test_dense_moe_token_route_reuse_graph_replay(overlap, moe_first):
    backend = TritonV2LoRABackend(4, torch.device("cuda"))
    runner = backend.runner
    workspace = runner.workspace
    generator = torch.Generator(device="cuda").manual_seed(741)

    def rand(*shape):
        return (torch.randn(shape, device="cuda", generator=generator) * 0.1).bfloat16()

    a, b, base_weight = rand(4, 16, 128), rand(4, 128, 16), rand(128, 128)
    moe_a, moe_b = rand(4, 16, 128), rand(4, 3, 64, 16)
    plan = DensePlan(overlap=overlap)
    moe_plan = SimpleNamespace(
        route_requirements=lambda: {
            RouteRequirement.SHARED_TOKEN_PLAN,
            RouteRequirement.RAW_PER_EXPERT,
        },
        route_builder=RouteBuilderFamily.STANDARD,
    )
    captures = {}
    stream = torch.cuda.Stream()  # one stream for every bucket, as in a graph runner
    for tokens in (64, 8):
        x = rand(tokens, 128)
        slots = torch.arange(tokens, device="cuda", dtype=torch.int32) % 4
        _bind(runner, slots, graph_mode=True, prefill=True)
        runner.lora_ranks.fill_(16)
        runner.scalings.fill_(0.5)
        ranks, scalings = runner.lora_ranks, runner.scalings
        topk = (
            torch.arange(tokens * 2, device="cuda", dtype=torch.int32).view(tokens, 2)
            % 3
        )
        bridge = torch.empty(tokens, 16, device="cuda", dtype=x.dtype)
        delta = torch.empty(tokens * 2, 64, device="cuda", dtype=x.dtype)

        def moe_routes():
            return build_moe_routes(
                moe_plan,
                topk_ids=topk,
                token_lora_mapping=slots,
                num_local_experts=3,
                max_loras=4,
                block_size=16,
                workspace=workspace,
            )

        def base():
            if overlap is Overlap.A:
                # A model projection can run inline on the LoRA side stream
                # before the caller consumes its outstanding A result.
                side = workspace.side_stream(x.device)
                with torch.cuda.stream(side):
                    runner.run_a(x, -a, stack=1, plan=plan)
                torch.cuda.current_stream().wait_stream(side)
            return x @ base_weight.T

        def forward():
            backend.reset_routing_cache()
            routes = moe_routes() if moe_first else None
            dense = runner.apply(
                x,
                base,
                plan,
                a=a,
                b=b,
                offsets=(0, 128),
            )
            if routes is None:
                routes = moe_routes()
            cached = runner.route(16)
            assert (
                routes.shared_token.sorted_pair_ids.data_ptr()
                == cached.sorted_pair_ids.data_ptr()
            )
            assert routes.shared_token.groups_per_slot == 1
            grouped_lora_a(
                dense, moe_a, bridge, routes.shared_token, config=plan.a_tiles
            )
            run_lora_b(
                BSpec(Site.GATE_UP, BFamily.PER_ROW),
                bridge=bridge,
                weight=moe_b.flatten(0, 1),
                destination=delta,
                routing=routes.raw_per_expert,
                destination_offsets=(0,),
                config=plan.b_tiles,
                pair_bridge=False,
            )
            again = runner.apply(
                x,
                lambda: x @ base_weight.T,
                plan,
                a=a,
                b=b,
                offsets=(0, 128),
            )
            return dense, delta, again, cached

        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            forward()
            eager, _, again, _ = forward()
            torch.testing.assert_close(eager, again)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = forward()
        captures[tokens] = graph, x, slots, topk, ranks, scalings, outputs

    for iteration, tokens in enumerate((8, 64, 8, 64)):
        graph, x, slots, topk, ranks, scalings, (dense, delta, again, route) = captures[
            tokens
        ]
        x.copy_(rand(tokens, 128))
        slots.copy_(
            (torch.arange(tokens, device="cuda", dtype=torch.int32) + iteration) % 5 - 1
        )
        ranks.copy_(torch.tensor([16, 8, 0, 4], device="cuda", dtype=ranks.dtype))
        scalings.fill_(0.25 + iteration * 0.25)
        topk.copy_(
            (
                torch.arange(tokens * 2, device="cuda", dtype=torch.int32).view(
                    tokens, 2
                )
                + iteration
            )
            % 4
            - 1
        )
        if iteration == 2:
            slots.fill_(-1)
        route.sorted_pair_ids.fill_(-7)
        route.num_pairs_post_padded.zero_()
        graph.replay()
        torch.cuda.synchronize()
        expected = (x.float() @ base_weight.float().T).bfloat16().float()
        for token, slot in enumerate(slots.tolist()):
            if slot >= 0:
                rank = ranks[slot].item()
                low_rank = (
                    (x[token].float() @ a[slot, :rank].float().T).bfloat16().float()
                )
                expected[token] += scalings[slot] * (
                    low_rank @ b[slot, :, :rank].float().T
                )
        torch.testing.assert_close(dense.float(), expected, atol=0.012, rtol=0.04)
        torch.testing.assert_close(again, dense)
        expected_delta = torch.zeros_like(delta, dtype=torch.float32)
        for token, slot in enumerate(slots.tolist()):
            if slot < 0:
                continue
            low_rank = (dense[token].float() @ moe_a[slot].float().T).bfloat16().float()
            for k, expert in enumerate(topk[token].tolist()):
                if expert >= 0:
                    expected_delta[token * 2 + k] = (
                        low_rank @ moe_b[slot, expert].float().T
                    )
        torch.testing.assert_close(delta.float(), expected_delta, atol=0.005, rtol=0.04)


def _compressor_inputs(ratio, rows):
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Compressor
    from sglang.srt.lora.lora_manager import LoRAManager
    from sglang.srt.runtime_context import get_context, get_parallel

    comp = DeepseekV41Compressor(128, 64, ratio, 1e-6, fused_compress=True).cuda()
    model = torch.nn.Module()
    model.config = SimpleNamespace(
        model_type="deepseek_v41",
        num_hidden_layers=1,
        hidden_size=128,
        head_dim=64,
        num_attention_heads=2,
    )
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.layers[0].compressor = comp
    with (
        get_context().override_server_args() as args,
        get_parallel().override(tp_rank=0),
    ):
        manager = LoRAManager(
            model,
            model.config,
            4,
            None,
            torch.bfloat16,
            args,
            lora_backend="triton_v2",
            max_lora_rank=16,
            target_modules={"compressor.wkv", "compressor.wgate"},
        )
    manager.memory_pool.uid_to_buffer_id = {"a": 0, "b": 1, None: 2}
    manager.loras = {
        uid: SimpleNamespace(config=SimpleNamespace(r=rank), scaling=scale)
        for uid, rank, scale in (("a", 16, 1.0), ("b", 8, 0.5))
    }
    layer = comp.wkv_gate if ratio == 2 else comp.wkv
    gen = torch.Generator(device="cuda").manual_seed(41)
    x = layer.weight.new_empty((rows, 128))
    for tensor in (x, layer.lora_a, layer.lora_b):
        tensor.normal_(std=0.1, generator=gen)
    return manager, comp, x


@pytest.mark.parametrize("ratio", [1, 2])
@torch.inference_mode()
def test_dsv41_compressor_replay(ratio):
    from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
    from sglang.srt.model_executor.runner_utils.capture_mode import (
        capture_lora_variant,
        model_capture_mode,
    )

    manager, comp, x = _compressor_inputs(ratio, rows=8)
    layer = comp.wkv_gate if ratio == 2 else comp.wkv
    base = (
        linear_bf16_fp32(x, layer.weight)
        if ratio == 2
        else torch.nn.functional.linear(x, layer.weight)
    )
    manager.init_decode_cuda_graph_batch_info(len(x), 1)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE, batch_size=len(x), lora_ids=[None] * len(x)
    )
    # Capture before the first adapter request, then vary slots, ranks and scales.
    stream, graph = torch.cuda.Stream(), torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), model_capture_mode(), capture_lora_variant("lora"):
        manager.prepare_lora_batch(batch)
        layer(x)
        manager.reset_routing_cache()
        with torch.cuda.graph(graph, stream=stream):
            out = layer(x)
    torch.cuda.current_stream().wait_stream(stream)

    for ids in ([None, "a", "b"], ["b", None, "a"]):
        batch.lora_ids = (ids * len(x))[: len(x)]
        manager.prepare_lora_batch(batch)
        graph.replay()
        expected = base.float().clone()
        for slot, (uid, adapter) in enumerate(manager.loras.items()):
            rank = adapter.config.r
            rows = [i for i, name in enumerate(batch.lora_ids) if name == uid]
            for j in range(ratio):
                cols = slice(j * 64, (j + 1) * 64)
                a = layer.lora_a[slot, j * rank : (j + 1) * rank]
                b = layer.lora_b[slot, cols, :rank]
                low = (x[rows].float() @ a.float().T).bfloat16()
                expected[rows, cols] += adapter.scaling * (low.float() @ b.float().T)
        torch.testing.assert_close(out, expected.to(base.dtype), atol=0.002, rtol=0.01)
    batch.lora_ids = [None] * len(x)
    manager.prepare_lora_batch(batch)
    graph.replay()
    torch.testing.assert_close(out, base, rtol=0, atol=0)


@torch.inference_mode()
def test_dsv41_compressor_fp32_delta():
    from sglang.srt.lora.dense import plan as dense

    manager, comp, x = _compressor_inputs(2, rows=16)
    manager.prepare_lora_batch(
        SimpleNamespace(
            forward_mode=ForwardMode.DECODE, batch_size=len(x), lora_ids=["a"] * len(x)
        )
    )
    manager.lora_backend.runner.plan_for = lambda *args, **kwargs: DensePlan(
        a_family=dense.AFamily.ALL_SLOTS,
        b_family=dense.BFamily.PER_ROW,
        overlap=Overlap.AB_DELTA,
    )
    # A BF16 delta would round 1 + 2**-10 to 1 in both halves.
    layer = comp.wkv_gate
    x.fill_(1)
    layer.lora_a.zero_()[:, :, 0] = 1
    layer.lora_b.zero_()[:, :, 0] = 1
    layer.lora_b[:, :, 1] = 2**-10
    expected = layer.base_layer(x) + (1 + 2**-10)
    torch.testing.assert_close(comp.project_fused(x), expected, rtol=0, atol=0)


@torch.inference_mode()
def test_dsv41_compressor_padded_prefill_replay():
    from sglang.srt.layers.attention.deepseek_v4_backend import (
        _bcg_low_ratio_source_projections,
    )

    manager, comp, x = _compressor_inputs(ratio=2, rows=256)
    manager.lora_backend.init_prefill_cuda_graph_batch_info(len(x), 2)
    layer = SimpleNamespace(compressor=comp)
    bufs = {"kv_score": torch.empty_like(x, dtype=torch.float32)}

    def prepare(live, ids):
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            lora_ids=ids,
            extend_num_tokens=live,
            extend_seq_lens_cpu=[64, live - 64],
            global_num_token_non_padded_cpu=live,
        )
        manager.prepare_lora_batch(batch)
        return set_tc_piecewise_forward_context(batch, [], None, [], [])

    def forward():
        # Both captured segments reuse the bucket route across the live-row break.
        before = comp.project_fused(x)
        _bcg_low_ratio_source_projections(layer, x, None, None, bufs, True, False)
        return before, comp.project_fused(x)

    graph, stream = BreakableCUDAGraph(), torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with enable_breakable_cuda_graph(), prepare(len(x), [None, None]):
            forward()
            manager.reset_routing_cache()
            with BreakableCUDAGraphCapture(
                graph, pool=torch.cuda.graph_pool_handle(), stream=stream
            ):
                before, after = forward()

        # Prepare outside BCG so the eager break gets its own workspace on replay.
        for live, ids in ((129, ["a", "b"]), (217, ["b", "a"])):
            with prepare(live, ids), enable_breakable_cuda_graph():
                graph.replay()
            # A clobbered route can turn the live-row sentinel into a padding index.
            expected = comp.project_fused(x)
            torch.testing.assert_close(before, expected, rtol=0, atol=0)
            torch.testing.assert_close(after, expected, rtol=0, atol=0)
            projected = bufs["kv_score"]
            torch.testing.assert_close(
                projected[:live], comp.project_fused(x[:live]), rtol=0, atol=0
            )
            base = comp.wkv_gate.base_layer(x[:live])
            assert (projected[:live] != base).any(dim=1).all()
            assert not projected[live:].count_nonzero()


def _tail_slots(full, indices, scatter=None, bucket=None):
    from sglang.srt.layers.attention.deepseek_v4_backend import LateLayerTail
    from sglang.srt.models.deepseek_v4_replay_tail import tail_lora_slots

    tail = LateLayerTail(
        indices, indices, indices, [], indices, scatter_indices=scatter
    )
    return tail_lora_slots(tail, full.token_slots, bucket)


def test_bounded_replay_uses_live_tail_rows_and_padding():
    backend = TritonV2LoRABackend(4, torch.device("cuda"))
    runner = backend.runner
    full = backend.batch_info = backend._new_batch(2, 8, graph=True)
    _bind(runner, full.token_slots, graph_mode=True, prefill=True)
    # Two requests with a two-row window. Padding gathers row zero and
    # scatters past the current bucket, even when the tail fills the bucket.
    indices = torch.zeros(4, device="cuda", dtype=torch.long)
    scatter = indices.clone()

    def forward(bucket):
        runner.raw_route()  # Cache the full route before switching to the tail.
        with backend.use_prefill_tail_slots(
            _tail_slots(full, indices, scatter, bucket)
        ):
            dense = runner.raw_route().token_slots.clone()
            moe = backend.batch_info.token_slots.clone()
        return dense, moe, runner.raw_route().token_slots.clone()

    graphs = {}
    stream, pool = torch.cuda.Stream(), torch.cuda.graph_pool_handle()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for bucket in (8, 4):
            full.num_tokens = bucket
            runner.set_num_tokens(bucket)
            graph = torch.cuda.CUDAGraph()
            forward(bucket)
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                outputs = forward(bucket)
            assert backend.batch_info is full
            graphs[bucket] = graph, outputs

        for bucket, slots, rows, expected in (
            (4, [1, 0, 0, 0], [0, 1, 2, 4], [1, 0, 0, -1]),
            (8, [1] * 3 + [0] * 5, [1, 2, 6, 7], [1, 1, 0, 0]),
            (4, [-1, -1, 0, 0], [0, 1, 2, 3], [-1, -1, 0, 0]),
            (8, [0] * 7 + [-1], [5, 6, 7, 8], [0, 0, -1, -1]),
        ):
            graph, (dense, moe, restored) = graphs[bucket]
            full.token_slots[:bucket].copy_(full.token_slots.new_tensor(slots))
            scatter.copy_(scatter.new_tensor(rows))
            indices.copy_(torch.where(scatter < bucket, scatter, 0))
            graph.replay()
            assert dense.tolist() == moe.tolist() == expected
            assert restored.tolist() == slots


def test_tail_graph_refreshes_eager_slots_and_restores_full_batch():
    backend = TritonV2LoRABackend(2, torch.device("cuda"))
    runner = backend.runner
    stream, graph = torch.cuda.Stream(), torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        slots = torch.empty(256, dtype=torch.int32, device="cuda")
        # Base-only capture, dirty the entire bucket, then reuse it for 129 rows.
        cases = [([0, 0], 128), ([1, 1], 128), ([0, 0], 1), ([0, 1], 1)]
        for i, (ids, n) in enumerate(cases):
            batch = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                batch_size=2,
                extend_seq_lens_cpu=[300, n],
                extend_num_tokens=300 + n,
            )
            backend.prepare_lora_batch(
                batch, ids, [8 * i, 16 * i], [i / 4, i / 2], False
            )
            full = backend.batch_info
            indices = torch.arange(172, 300 + n, device="cuda")
            live = _tail_slots(full, indices)
            slots[: len(live)].copy_(live)
            if not i:
                with backend.use_prefill_tail_slots(slots, live_rows=len(live)):
                    info = backend.batch_info
                    assert info is not backend._tail_batch
                    assert info.is_prefill and info.has_active_lora
                    backend.begin_tail_capture()
                    runner.route(16)
                    backend.begin_tail_capture()
                    with torch.cuda.graph(graph, stream=stream):
                        route = runner.route(16)
                        dense = runner.raw_route().token_slots.clone()
                        moe = info.token_slots.clone()
                        ranks = runner.lora_ranks.clone()
                        scales = runner.scalings.clone()
            with backend.use_prefill_tail_slots(slots, live_rows=len(live)):
                assert not backend.batch_info.use_graph_workspace
                graph.replay()
                expected = [ids[0]] * 128 + [ids[1]] * n + [-1] * (128 - n)
                assert dense.tolist() == moe.tolist() == (expected if i else [-1] * 256)
                assert route.block_bucket_ids.max().item() == (max(ids) if i else -1)
                assert torch.equal(ranks, full.lora_ranks)
                assert torch.equal(scales, full.scalings)
                # An eager KV store on this stream must not reuse captured routes.
                runner.set_num_tokens(len(live))
                assert (
                    runner.route(16).sorted_pair_ids.data_ptr()
                    != route.sorted_pair_ids.data_ptr()
                )
            with pytest.raises(RuntimeError, match="tail failure"):
                with backend.use_prefill_tail_slots(slots, live_rows=len(live)):
                    raise RuntimeError("tail failure")
            assert backend.batch_info is full and runner.num_tokens == 300 + n
            assert runner.lora_ranks is full.lora_ranks
            assert runner.scalings is full.scalings
            assert torch.equal(runner.raw_route().token_slots, full.token_slots)


def test_route_cache_visibility_follows_parallel_stream_joins():
    backend = TritonV2LoRABackend(4, torch.device("cuda"))
    runner, workspace = backend.runner, backend.runner.workspace
    slots = torch.arange(32, device="cuda", dtype=torch.int32) % 4
    _bind(runner, slots, graph_mode=True)
    route = runner.route(16)
    inherited = ("sorted", 16, 4)
    side_only, not_joined, after_done = ("side",), ("unjoined",), ("late",)
    side_stream = workspace.side_stream(slots.device)

    def unexpected_build():
        pytest.fail("the existing stream wait should make the route reusable")

    def side():
        assert workspace.route(slots, inherited, unexpected_build) is route
        workspace.route(slots, side_only, lambda: route)
        workspace.route(slots, not_joined, lambda: route)

    def compute():
        def unjoined_build():
            builds.append("unjoined")
            return route

        workspace.route(slots, not_joined, unjoined_build)
        # This work follows the outer done event, so its route cannot be
        # exposed by that event's eventual caller-side wait.
        with torch.cuda.stream(side_stream):
            workspace.route(slots, after_done, lambda: route)

    builds = []
    workspace.run_parallel(
        name="route-cache-test", device=slots.device, compute=compute, side=side
    )
    assert builds == ["unjoined"]
    assert workspace.route(slots, side_only, unexpected_build) is route

    def late_build():
        builds.append("late")
        return route

    workspace.route(slots, after_done, late_build)
    assert builds == ["unjoined", "late"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
