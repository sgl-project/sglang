import contextlib
import gc
import mmap
import os
import tempfile
import threading
import unittest
import weakref
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.moe.paged_experts import AscendRunnerContract
from sglang.srt.layers.moe.paged_experts import (
    PagedExpertsMoEMethod,
    disk_tier,
    expert_cache,
    formats,
    sizing,
)
from sglang.srt.layers.moe.paged_experts.disk_tier import TieredExpertStore
from sglang.srt.layers.moe.paged_experts.expert_cache import (
    ExpertCache,
    ExpertReader,
    _sampler,
    read_many,
)
from sglang.srt.layers.moe.paged_experts.formats import (
    PostLoad,
    UnquantizedFormat,
    build_store,
)
from sglang.srt.layers.moe.paged_experts.method import (
    check_paged_experts_compat,
    make_for_layer,
)
from sglang.srt.layers.moe.paged_experts.residency import (
    DeviceResidency,
    LRUPolicy,
    plan_waves,
)
from sglang.srt.layers.moe.paged_experts.runners import (
    CombiningContract,
    MarlinContract,
    RunnerContract,
    TritonContract,
)
from sglang.srt.layers.moe.paged_experts.store import (
    ExpertLoads,
    HostExpertStore,
    same_bytes,
)
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.model_executor.runner.base_cuda_graph_runner import freeze_gc
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=19, suite="base-a-test-cpu")
# The captured cases (disk reads waited for or replayed inside a CUDA graph) need a GPU.
register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@contextlib.contextmanager
def _captured(graph, **kwargs):
    """A capture taken the way the server's graph runners take one (``freeze_gc``: the cyclic gc
    runs first, then leaves every live object alone until the capture ends). A capture without
    it lets a collection free a mailbox whose pinned rows an earlier capture copied into, on the
    same stream; torch's pinned allocator then records the block's free on a capturing stream,
    and the next pinned allocation fails ("invalid argument"; ``TestPinnedFreeDuringCapture``)."""
    with freeze_gc(False), torch.cuda.graph(graph, **kwargs):
        yield


E, K, H, TOP_K = 16, 4, 8, 2


class _LinearMoE:
    """Stand-in for the fused-MoE method in no-combine mode: the [tokens, top_k, hidden]
    entries w[t,j] * x[t] @ w13[id] @ w2[id], left for the caller to sum; expert id -1 gives
    zero entries."""

    runner = SimpleNamespace(config=SimpleNamespace(num_experts=E, num_local_experts=K))
    # What the triton runner's quantization does to a row: nothing here, so a row's output
    # does not depend on the other rows of its call.
    quant_info = SimpleNamespace(
        use_fp8_w8a8=False,
        use_int8_w8a8=False,
        block_shape=None,
        per_channel_quant=False,
        a13_scale=None,
        a2_scale=None,
    )

    def __init__(self):
        self.rows = 0
        self.calls = []  # (rows, top_k) of each call

    def get_triton_quant_info(self, layer):
        return self.quant_info

    def apply(self, layer, dispatch_output):
        topk = dispatch_output.topk_output
        ids, w = topk.topk_ids.long(), topk.topk_weights
        valid = ids >= 0
        self.rows += int(valid.sum())
        self.calls.append(tuple(ids.shape))
        ids = ids.clamp(min=0)
        y = torch.einsum(
            "th,tjhi->tji", dispatch_output.hidden_states, layer.w13_weight[ids]
        )
        y = torch.einsum("tji,tjio->tjo", y, layer.w2_weight[ids])
        return SimpleNamespace(hidden_states=(w * valid).unsqueeze(-1) * y)

    def create_moe_runner(self, layer, moe_runner_config):
        pass

    def process_weights_after_loading(self, layer):
        pass


class _CpuStore(HostExpertStore):
    def _alloc(self, shape, dtype):
        return torch.empty(shape, dtype=dtype)


class _CpuTiered(TieredExpertStore):
    _alloc = _CpuStore._alloc


def _sum_top_k(self, entries, out, routed_scaling_factor):
    out.copy_(entries.sum(1) * routed_scaling_factor)


class _CompactingContract(MarlinContract):
    _sum_top_k = _sum_top_k


class _SkippingContract(TritonContract):
    _sum_top_k = _sum_top_k


CONTRACTS = (_CompactingContract(), _SkippingContract())


def _reference(full, dispatch_output):
    return _LinearMoE().apply(full, dispatch_output).hidden_states.sum(1)


def _step(num_tokens, padded=False):
    """A random routing step; ``padded`` marks the first token's entries as padding (-1)."""
    ids = torch.stack([torch.randperm(E)[:TOP_K] for _ in range(num_tokens)]).int()
    if padded:
        ids[0] = -1
    weights = torch.rand(num_tokens, TOP_K, dtype=torch.float32)
    x = torch.randn(num_tokens, H, dtype=torch.float32)
    return StandardDispatchOutput(
        hidden_states=x,
        hidden_states_scale=None,
        topk_output=StandardTopKOutput(
            topk_weights=weights, topk_ids=ids, router_logits=None
        ),
    )


_METHOD = "sglang.srt.layers.moe.paged_experts.method."
_EXPERT_CACHE = "sglang.srt.layers.moe.paged_experts.expert_cache."


def _create(method, layer, contract):
    """Create the base method's expert tensors and runner as FusedMoE does, with
    ``contract`` for the runner and loads that wait (a mapped safetensors checkpoint)."""
    with (
        patch(_METHOD + "_loads_mapped_files", return_value=True),
        patch(_METHOD + "runner_config", side_effect=lambda config, num_slots: config),
        patch(_METHOD + "contract_for", return_value=contract),
        patch(_METHOD + "host_rows", side_effect=lambda rows, e, *a, **k: e),
        patch(_METHOD + "get_exec", return_value=_exec()),
    ):
        method.create_weights(
            layer=layer,
            num_experts=E,
            hidden_size=H,
            intermediate_size_per_partition=H,
            params_dtype=torch.float32,
        )
        method.create_moe_runner(layer, SimpleNamespace(routed_scaling_factor=None))


def _exec(enable_disk=False, deterministic=False):
    return SimpleNamespace(
        moe=SimpleNamespace(
            paged_experts_enable_disk=enable_disk, paged_experts_host_memory_gb=None
        ),
        deterministic=SimpleNamespace(enable_deterministic_inference=deterministic),
    )


def _load(method, layer, disk=False, router_top_k=K, tp_size=1):
    """The post-load step, with the host store on the CPU, the expert cache as ``disk`` says
    and the model's router top-k ``router_top_k`` (for a layer without one)."""
    model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(num_experts_per_tok=router_top_k)
    )
    with (
        patch.object(formats, "HostExpertStore", _CpuStore),
        patch(_EXPERT_CACHE + "HostExpertStore", _CpuStore),
        patch(_METHOD + "get_exec", return_value=_exec(disk)),
        patch(_METHOD + "get_parallel", return_value=SimpleNamespace(tp_size=tp_size)),
        patch(_METHOD + "process_model_config", return_value=model_config),
    ):
        method.process_weights_after_loading(layer)


def _copy_row(param, loaded_weight, **kw):
    """A layer's per-expert loader, reduced to copying the row it is given."""
    param.data[0].copy_(loaded_weight)


def _paged_layer(
    contract=CONTRACTS[0],
    extra_params=(),
    global_params=(),
    freed=(),
    load=True,
    num_resident=K,
    auto_size=False,
    top_k=None,
    seed=0,
):
    """A paged method over random experts, its layer created through the base method;
    ``load`` loads the experts and runs the post-load step (host store on the CPU).
    ``auto_size`` builds it with K = ``num_resident`` slots that sizing then grows, as for
    --paged-experts-num-resident auto; ``top_k`` sets the layer's router top-k."""
    torch.manual_seed(seed)
    full = {
        name: torch.randn(E, H, H)
        for name in ("w13_weight", "w2_weight", *extra_params)
    }

    class _Base(_LinearMoE):
        def create_weights(self, layer, num_experts, **kwargs):
            for name in ("w13_weight", "w2_weight", *extra_params, *global_params):
                param = torch.nn.Parameter(
                    torch.full((num_experts, H, H), 0.5), requires_grad=False
                )
                param.quant_method = "block"
                if name in global_params:
                    param._sglang_require_global_experts = True
                layer.register_parameter(name, param)

    expert_format = UnquantizedFormat()
    expert_format.freed = freed
    method = PagedExpertsMoEMethod(
        base_method=_Base(),
        expert_format=expert_format,
        num_experts=E,
        num_resident=num_resident,
        auto_size=auto_size,
    )
    layer = torch.nn.Module()
    layer.weight_load_method = None
    layer.top_k = top_k
    layer.quant_method = method  # as FusedMoE holds it
    _create(method, layer, contract)
    if load:
        for name_, t in full.items():
            method.loads.table[name_].copy_(t)
        _load(method, layer)
    return method, layer, SimpleNamespace(**full)


class TestPagedForward(CustomTestCase):
    def test_matches_unpaged(self):
        """Consecutive steps (which reuse and evict residents), in one wave (1, 2 tokens) or
        several (64 tokens), with and without padded entries: each output equals the unpaged
        layer, the slots hold the resident experts in every per-expert tensor (here also a
        bias the kernel ignores), and no wave computes the entries of another (without
        compaction, every wave would compute all of them)."""
        for contract in CONTRACTS:
            for num_tokens, padded in ((1, False), (2, False), (64, False), (3, True)):
                with self.subTest(
                    contract=type(contract).__name__,
                    num_tokens=num_tokens,
                    padded=padded,
                ):
                    method, layer, full = _paged_layer(
                        contract, extra_params=("w2_weight_bias",)
                    )
                    for _ in range(8):
                        d = _step(num_tokens, padded=padded)
                        method.base_method.rows = 0
                        out = method.apply(layer=layer, dispatch_output=d).hidden_states
                        torch.testing.assert_close(out, _reference(full, d))
                        for name, host in method.store.host.items():
                            for expert, slot in method.policy.resident.items():
                                torch.testing.assert_close(
                                    getattr(layer, name)[slot], host[expert]
                                )
                        self.assertLess(
                            method.base_method.rows, 2 * d.topk_output.topk_ids.numel()
                        )


class TestAscendContract(CustomTestCase):
    def test_runner_config(self):
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

        contract = AscendRunnerContract()
        config = contract.runner_config(MoeRunnerConfig(num_experts=E), K)
        self.assertTrue(contract.combines)
        self.assertFalse(contract.drops_outside)
        self.assertEqual(config.num_experts, K)
        self.assertEqual(config.num_local_experts, K)
        self.assertFalse(config.no_combine)

    def test_rejects_graphs_and_nz_weights_at_startup(self):
        """The contract refuses, before the checkpoint loads, what the MVP cannot serve:
        CUDA graphs (no device-side wave planning) and NZ weights (the host store must
        equal the GPU rows verbatim)."""
        module = "sglang.srt.hardware_backend.npu.moe.paged_experts."
        with patch(module + "cuda_graph_fully_disabled", return_value=False):
            with self.assertRaisesRegex(
                RuntimeError, "--disable-decode-cuda-graph --disable-prefill-cuda-graph"
            ):
                AscendRunnerContract().validate(_exec())
        with patch(module + "cuda_graph_fully_disabled", return_value=True):
            with patch.dict(os.environ):
                os.environ.pop("SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT", None)
                with self.assertRaisesRegex(
                    RuntimeError, "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT"
                ):
                    AscendRunnerContract().validate(_exec())
            with patch.dict(os.environ, {"SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT": "1"}):
                AscendRunnerContract().validate(_exec())  # accepted: eager, ND weights


class _FakeCombining(CombiningContract):
    """A combining contract whose runner config is a marker (the test configs are not
    dataclasses)."""

    MARKER = SimpleNamespace(combines=True)

    def runner_config(self, moe_runner_config, num_slots):
        return self.MARKER


def _combining_layer(contract=None, partial_dtype=None):
    """A paged layer whose runner sums the top-k outputs itself and, like a runner with a
    local expert range, computes only ids in ``[0, K)``: other ids are dropped whatever their
    router weight. ``calls`` records each call's ids and weights."""
    method, layer, full = _paged_layer(contract or _FakeCombining(), load=True)
    per_entry = method.base_method.apply
    calls = []

    def combining_apply(layer, dispatch_output):
        topk = dispatch_output.topk_output
        ids = topk.topk_ids.long()
        calls.append((ids.clone(), topk.topk_weights.clone()))
        local = (ids >= 0) & (ids < layer.num_local_experts)
        dropped = dispatch_output._replace(
            topk_output=topk._replace(topk_ids=ids.masked_fill(~local, -1))
        )
        out = per_entry(layer, dropped).hidden_states.sum(1)
        return SimpleNamespace(
            hidden_states=out if partial_dtype is None else out.to(partial_dtype)
        )

    method.base_method.apply = combining_apply
    return method, layer, full, calls


class TestCombiningRunner(CustomTestCase):
    def test_several_waves_add_in_fp32_and_one_wave_is_left_as_is(self):
        """A runner returning bf16: several waves reach ``finish`` as one FP32 sum, cast to
        the input's dtype once; a one-wave step reaches it as the runner's own output.
        Control: the same check on the one-wave step sees bf16."""
        seen = []

        class _Spy(_FakeCombining):
            def finish(self, merged, hidden_states, routed_scaling_factor):
                seen.append(merged.dtype)
                return super().finish(merged, hidden_states, routed_scaling_factor)

        method, layer, full, calls = _combining_layer(
            _Spy(), partial_dtype=torch.bfloat16
        )
        for num_tokens, dtype in ((64, torch.float32), (1, torch.bfloat16)):
            with self.subTest(num_tokens=num_tokens):
                seen.clear()
                calls.clear()
                d = _step(num_tokens)
                out = method.apply(layer=layer, dispatch_output=d).hidden_states
                self.assertEqual(seen, [dtype])
                self.assertEqual(out.dtype, d.hidden_states.dtype)
                self.assertEqual(len(calls) > 1, num_tokens == 64)
                torch.testing.assert_close(
                    out, _reference(full, d), atol=0.05 * num_tokens, rtol=0.02
                )


def _flashinfer_cutlass():
    try:
        from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
            _flashinfer_cutlass_fused_moe,
        )

        return _flashinfer_cutlass_fused_moe()[0]
    except (ImportError, RuntimeError):
        return None


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.cuda.get_device_capability() >= (8, 9)
    and _flashinfer_cutlass() is not None,
    "needs FlashInfer's CUTLASS MoE (built for SM89 and newer)",
)
class TestCutlassDropsIdsOutsideItsExperts(CustomTestCase):
    def test_a_route_to_id_k_is_not_computed_whatever_its_weight(self):
        """What the combining contract relies on: with K experts in its tables, FlashInfer's
        CUTLASS MoE computes nothing for a route to id K, even with router weight 1, so the
        output equals the step without that route (sent to expert 0 with weight 0).
        Negative control: the same route to expert 1 with weight 1 changes the output."""
        moe = _flashinfer_cutlass()
        torch.manual_seed(0)
        tokens, hidden, inter, k = 16, 256, 128, 4
        dev = dict(device="cuda", dtype=torch.bfloat16)
        x = torch.randn(tokens, hidden, **dev)
        w13 = torch.randn(k, 2 * inter, hidden, **dev) / hidden**0.5
        w2 = torch.randn(k, hidden, inter, **dev) / inter**0.5
        first = torch.randint(0, k, (tokens,), device="cuda")

        def run(second_id, second_weight):
            ids = torch.stack([first, torch.full_like(first, second_id)], 1).int()
            weights = torch.stack(
                [
                    torch.ones(tokens, device="cuda"),
                    torch.full((tokens,), second_weight, device="cuda"),
                ],
                1,
            )
            return moe(
                input=x,
                token_selected_experts=ids,
                token_final_scales=weights,
                fc1_expert_weights=w13,
                fc2_expert_weights=w2,
                output_dtype=torch.bfloat16,
                quant_scales=None,
            )[0]

        without = run(0, 0.0)
        torch.testing.assert_close(run(k, 1.0), without)
        self.assertFalse(torch.allclose(run(1, 1.0), without))


class TestLoading(CustomTestCase):
    def test_repack_runs_per_chunk_and_keeps_its_output(self):
        """A post-load step that repacks each expert into a new tensor runs over every expert,
        K at a time, each chunk from the layer's state before the first (a step that skips
        once it has run still repacks every chunk); the tensors it leaves per expert are
        paged, and the slots hold experts 0..K-1 repacked."""
        layer = _w13_layer(K)
        loads, values = _loads(layer, E + 1)  # a partial last chunk
        store = _post_load(layer, _Repacking(), loads)
        expected = (values * 10 + 1).reshape(E + 1, 2, 3)
        self.assertEqual(
            list(store.host), ["w13_qweight"]
        )  # not the deleted w13_weight
        self.assertTrue(torch.equal(store.host["w13_qweight"], expected))
        self.assertTrue(torch.equal(layer.w13_qweight.data, expected[:K]))


class _Repacking:
    """A post-load step that repacks each expert into a new tensor, once per layer state (as
    Marlin's ``is_marlin_converted``); ``calls`` counts the chunks it repacked, ``nan_first``
    makes expert 0 NaN (a valid output ``torch.equal`` never matches), ``validates`` rejects
    a row that was never loaded (-1, as NVFP4A16 checks rows), ``marks`` changes the layer's
    ``mode`` (state a loader may read)."""

    calls = 0
    nan_first = False
    validates = False
    marks = False

    def process_weights_after_loading(self, layer):
        if getattr(layer, "converted", False):
            return
        layer.converted = True
        if type(self).marks:
            layer.mode = "repacked"
        type(self).calls += 1
        raw = layer.w13_weight.data
        if type(self).validates and (raw == -1).any():
            raise ValueError("a row that was never loaded")
        packed = (raw * 10 + 1).reshape(raw.shape[0], 2, -1)
        if type(self).nan_first:
            packed[raw[:, 0] == 0] = float("nan")
        del layer.w13_weight
        layer.register_parameter(
            "w13_qweight", torch.nn.Parameter(packed, requires_grad=False)
        )


_same = same_bytes


def _mapped(tensor: torch.Tensor) -> torch.Tensor:
    """A copy of ``tensor`` as a view of a mapped file, mapped private as safetensors maps a
    checkpoint: its bytes are in the file, not in memory of its own."""
    data = tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    with tempfile.TemporaryFile() as f:
        f.write(data or b"\0")
        f.flush()
        buf = mmap.mmap(
            f.fileno(),
            max(1, len(data)),
            flags=mmap.MAP_PRIVATE,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
    out = torch.frombuffer(buf, dtype=tensor.dtype, count=tensor.numel())
    return out.view(tensor.shape)


def _w13_layer(num_slots: int, created: float = 0.0) -> torch.nn.Module:
    layer = torch.nn.Module()
    layer.register_parameter(
        "w13_weight",
        torch.nn.Parameter(torch.full((num_slots, 6), created), requires_grad=False),
    )
    return layer


def _loads(
    layer,
    num_experts,
    wait=False,
    skip=(),
    reads_mode=None,
    count=None,
    num_slots=K,
):
    """Loads of experts ``0..num_experts-1`` (values ``e * 6 .. e * 6 + 5``) for ``layer``:
    in a table, or (``wait``) waiting, ``skip`` never written (rows stay as created) and
    ``count`` called per replayed write; ``reads_mode``: the write reads that layer's
    ``mode`` and writes garbage unless it says "loaded"."""
    values = torch.arange(num_experts * 6.0).reshape(num_experts, 6)
    loads = ExpertLoads(layer, ("w13_weight",), num_experts, num_slots)
    if not wait:
        loads.table["w13_weight"].copy_(values)
        return loads, values
    for e in range(num_experts):

        def write(dest, e=e):
            if count is not None:
                count(e)
            if e in skip:
                return
            ok = reads_mode is None or reads_mode.mode == "loaded"
            dest.copy_(values[e] if ok else -values[e] - 7)

        assert loads.defer(e, "w13_weight", write, values[e])
    return loads, values


def _fill(step):
    """``build_store`` with the host store on the CPU."""
    with patch.object(formats, "HostExpertStore", _CpuStore):
        return build_store(step)


def _post_load(layer, base_method, loads, repacks=True):
    step = PostLoad(layer, base_method, loads, repacks, ())
    store = _fill(step)
    step.finish(store)
    return store


class TestResidency(CustomTestCase):
    def test_lru_evicts_least_recently_used(self):
        policy = LRUPolicy(4)  # slots start with experts 0..3
        wave = policy.place([0, 5])  # 0 stays; 5 evicts 1, the least recently used
        self.assertEqual(wave.loads, [(5, 1)])
        self.assertEqual(wave.slots, [0, 1])
        wave = policy.place([6, 7])  # evicts 2 and 3; 0 and 5 stay
        self.assertEqual(sorted(wave.loads), [(6, 2), (7, 3)])
        self.assertEqual(sorted(policy.resident), [0, 5, 6, 7])

    def test_waves_cover_every_expert_once(self):
        for distinct, sizes in (([], [0]), ([2, 9], [2]), (list(range(10)), [4, 4, 2])):
            with self.subTest(distinct=distinct):
                waves = plan_waves(policy=LRUPolicy(4), distinct=distinct)
                self.assertEqual([len(w.experts) for w in waves], sizes)
                self.assertEqual([e for w in waves for e in w.experts], distinct)
                for w in waves:  # within a wave, every expert has its own slot
                    self.assertEqual(len(set(w.slots)), len(w.slots))

    def test_device_state_round_trips_through_the_policy(self):
        """Host-planned steps between graph replays continue from the device's LRU state and
        leave theirs for the next replay."""
        state = DeviceResidency(num_experts=E, num_slots=4, device="cpu")
        state.slot_expert.copy_(torch.tensor([9, 2, 7, 5], dtype=torch.int32))
        state.slot_lastuse.copy_(torch.tensor([6, 3, 8, 3], dtype=torch.int32))
        state.step.fill_(8)
        policy = LRUPolicy(4)

        counts = torch.zeros(E + 1, dtype=torch.int32)
        counts[11] = 3
        self.assertEqual(state.load_into(policy, counts), counts.tolist())
        self.assertEqual(
            list(policy.resident.items()), [(2, 1), (5, 3), (9, 0), (7, 2)]
        )
        policy.place([11])  # evicts 2, the least recently used
        state.store_from(policy)

        self.assertEqual(state.slot_expert.tolist(), [9, 11, 7, 5])
        self.assertEqual(state.slot_lastuse.tolist(), [10, 12, 11, 9])
        self.assertEqual(int(state.step), 12)
        self.assertEqual(state.expert_slot[[9, 11, 7, 5, 2]].tolist(), [0, 1, 2, 3, -1])


class TestNextnCompat(CustomTestCase):
    def _check(
        self,
        num_resident=K,
        speculative_algorithm=None,
        load_format="auto",
        architecture="Qwen4ExpForConditionalGeneration",
        full=True,
        construct=False,
        tp_size=1,
        params_dtype=torch.bfloat16,
        enable_disk=False,
        expert_format=None,
        parallel_sizes=None,
        **flags,
    ):
        method = "sglang.srt.layers.moe.paged_experts.method."
        moe = SimpleNamespace(
            enable_eplb=False,
            paged_experts_num_resident=num_resident,
            paged_experts_enable_disk=enable_disk,
            enable_fused_moe_sum_all_reduce=False,
        )
        features = SimpleNamespace(
            enable_memory_saver=flags.get("enable_memory_saver", False)
        )
        kernel = SimpleNamespace(
            enable_megakernel=flags.get("enable_megakernel", False)
        )
        lora = SimpleNamespace(enable_lora=flags.get("enable_lora", False))
        layer = SimpleNamespace(
            top_k=TOP_K,
            num_fused_shared_experts=0,
            num_local_experts=E,
            params_dtype=params_dtype,
        )
        parallel = SimpleNamespace(
            tp_size=tp_size,
            ep_size=1,
            pp_size=1,
            dp_size=1,
            attn_dp_size=1,
            attn_cp_size=1,
        )
        for name, size in (parallel_sizes or {}).items():
            setattr(parallel, name, size)
        decode = SimpleNamespace(bs=[1, 2, 4, 8], max_bs=8)
        graph = SimpleNamespace(cuda_graph_config=SimpleNamespace(decode=decode))
        with (
            patch(method + "get_parallel", return_value=parallel),
            patch(
                method + "get_exec",
                return_value=SimpleNamespace(
                    moe=moe, features=features, kernel=kernel, graph=graph
                ),
            ),
            patch(method + "get_lora", return_value=lora),
            patch(
                method + "get_spec",
                return_value=SimpleNamespace(
                    speculative_algorithm=speculative_algorithm,
                    speculative_eagle_topk=flags.get("draft_topk", 1),
                    speculative_adaptive=flags.get("adaptive", False),
                    enable_multi_layer_eagle=flags.get("multi_layer", False),
                    speculative_num_draft_tokens=flags.get("draft_width", 3),
                    speculative_draft_model_path=flags.get("draft_path", "test-model"),
                    speculative_draft_model_revision=flags.get(
                        "draft_revision", "test-revision"
                    ),
                ),
            ),
            patch(
                method + "get_model",
                return_value=SimpleNamespace(
                    load_format=load_format,
                    model_path="test-model",
                    revision=flags.get("target_revision", "test-revision"),
                ),
            ),
            patch(
                method + "process_model_config",
                return_value=SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=[architecture])
                ),
            ),
            patch(
                method + "check_cuda_graph_backend",
                side_effect=lambda phase, backend: (
                    backend == ("full" if phase == "decode" and full else "disabled")
                ),
            ),
            patch(method + "cuda_graph_fully_disabled", return_value=not full),
            patch(method + "format_for", return_value=UnquantizedFormat()),
        ):
            if construct:
                make_for_layer(layer, _LinearMoE())
                return decode.bs
            check_paged_experts_compat(
                layer=layer, expert_format=expert_format or UnquantizedFormat()
            )

    def test_tp_supports_only_bf16_in_memory(self):
        """TP must keep rank-specific shard bytes out of the rank-unaware disk cache and must
        not silently enable quantized or FP16 layouts tested only at TP1."""
        self._check(tp_size=2)
        for name, kwargs in {
            "disk cache": {"enable_disk": True},
            "fp16": {"params_dtype": torch.float16},
            "quantized": {"expert_format": formats.Fp8BlockFormat()},
        }.items():
            with self.subTest(name):
                with self.assertRaisesRegex(RuntimeError, "--tp-size|unquantized BF16"):
                    self._check(tp_size=2, **kwargs)
        self._check(params_dtype=torch.float16)
        self._check(expert_format=formats.Fp8BlockFormat())

    def test_tp_keeps_other_parallel_modes_rejected(self):
        for name in ("ep_size", "pp_size", "dp_size", "attn_dp_size", "attn_cp_size"):
            with self.subTest(name):
                with self.assertRaisesRegex(
                    RuntimeError, f"--{name.replace('_', '-')}"
                ):
                    self._check(tp_size=2, parallel_sizes={name: 2})

    def test_tp_does_not_suggest_the_disabled_disk_cache(self):
        for tp_size in (1, 2):
            with (
                self.subTest(tp_size=tp_size),
                patch(_EXPERT_CACHE + "hint_disk") as hint,
            ):
                method, layer, _ = _paged_layer(load=False)
                _load(method, layer, tp_size=tp_size)
            self.assertEqual(hint.called, tp_size == 1)

    def test_nextn_bounds_verify_and_draft_extend_capture(self):
        # Six routed entries per request, even when the request might hit
        # duplicate experts. Never size the graph above the actual 16 slots.
        for arch in ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLMMTP"):
            with self.subTest(arch=arch):
                bs = self._check(
                    speculative_algorithm="EAGLE",
                    architecture=arch,
                    num_resident=100,
                    construct=True,
                )
                self.assertEqual(bs, [1, 2])
        with self.assertRaisesRegex(RuntimeError, "at least 6 expert slots"):
            self._check(speculative_algorithm="EAGLE", num_resident=5, construct=True)
        self.assertEqual(
            self._check(
                speculative_algorithm="EAGLE",
                num_resident=5,
                construct=True,
                full=False,
            ),
            [1, 2, 4, 8],
        )

    def test_nextn_accepts_an_explicit_draft_at_the_default_target_revision(self):
        # Passing the target path as the draft path resolves only the draft
        # revision to "main". Both still load the same checkpoint.
        self._check(
            speculative_algorithm="EAGLE", target_revision=None, draft_revision="main"
        )

    def test_nextn_refuses_a_different_draft_checkpoint(self):
        for overrides in ({"draft_path": "external"}, {"draft_revision": "other"}):
            with (
                self.subTest(**overrides),
                self.assertRaisesRegex(
                    RuntimeError, "same checkpoint path and revision"
                ),
            ):
                self._check(speculative_algorithm="EAGLE", **overrides)

    def test_refuses_unsupported_speculative_modes(self):
        for overrides in (
            {"speculative_algorithm": "EAGLE3"},
            {"draft_topk": 2},
            {"draft_width": 0},
            {"adaptive": True},
            {"multi_layer": True},
            {"num_resident": "auto"},
            {"architecture": "OtherForCausalLM"},
        ):
            args = {"speculative_algorithm": "EAGLE", **overrides}
            with (
                self.subTest(args=args),
                self.assertRaisesRegex(RuntimeError, "speculative decoding"),
            ):
                self._check(**args)


class TestSizing(CustomTestCase):
    _SIZING = "sglang.srt.layers.moe.paged_experts.sizing."

    def _schedule(self, **over):
        """The schedule namespace. A ``max_running_requests`` given is the user's unless
        ``_max_running_requests_explicitly_set=False`` says SGLang resolved it."""
        over.setdefault(
            "_max_running_requests_explicitly_set",
            over.get("max_running_requests") is not None,
        )
        return SimpleNamespace(
            **{
                "max_total_tokens": None,
                "max_running_requests": None,
                "max_mamba_cache_size": None,
                "mamba_full_memory_ratio": 0.9,
                "page_size": 1,
                "chunked_prefill_size": 4096,
                "max_prefill_tokens": 16384,
                **over,
            }
        )

    @contextlib.contextmanager
    def _patched(self, context_length=None, **schedule):
        """sizing's view of the server arguments; yields the overrides it makes."""
        overrides = []
        context = SimpleNamespace(override=lambda source, **f: overrides.append(f))
        with (
            patch(
                self._SIZING + "get_schedule", return_value=self._schedule(**schedule)
            ),
            patch(
                self._SIZING + "get_model",
                return_value=SimpleNamespace(context_length=context_length),
            ),
            patch(self._SIZING + "get_context", return_value=context),
        ):
            yield overrides

    def _floor(self, model_context, context_length=None, **schedule):
        with self._patched(context_length, **schedule):
            return sizing.kv_floor(model_context)

    def test_tp_budget_uses_the_minimum_free_memory(self):
        """When only one rank can fit another slot per layer, both ranks must stop growing.
        Otherwise they can capture different decode graphs containing TP collectives."""
        tp_group = SimpleNamespace(world_size=2, cpu_group=object())
        kvc = SimpleNamespace(
            device="cuda",
            gpu_id=0,
            model_config=SimpleNamespace(is_multimodal=False),
        )

        def free_memory(*, device, gpu_id, distributed, cpu_group):
            self.assertEqual(device, "cuda")
            self.assertIs(cpu_group, tp_group.cpu_group)
            return min(9, 6) if distributed else (9, 6)[gpu_id]

        with (
            self._patched(mem_fraction_static=0.75),
            patch(
                self._SIZING + "get_mm",
                return_value=SimpleNamespace(mm_feature_transport=None),
            ),
            get_parallel().override(tp_group=tp_group),
            patch(
                "sglang.srt.utils.device.get_available_gpu_memory",
                side_effect=free_memory,
            ),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator.mm_runtime_reservation_gb",
                return_value=0,
            ),
        ):
            budgets = []
            for rank in range(2):
                kvc.gpu_id = rank
                budgets.append(sizing.static_budget_bytes(kvc, pre_model_load_memory=0))

        self.assertEqual(budgets, [6 * sizing._GIB] * 2)
        for budget in budgets:
            self.assertEqual(
                sizing.ExpertSlotSizing._grow(
                    [TOP_K, TOP_K],
                    [E, E],
                    [sizing._GIB, sizing._GIB],
                    budget,
                ),
                [5, 5],
            )
        self.assertEqual(
            sizing.ExpertSlotSizing._grow(
                [TOP_K, TOP_K], [E, E], [sizing._GIB, sizing._GIB], 9 * sizing._GIB
            ),
            [6, 6],
        )

    def _sized(
        self,
        budget_slots,
        kv_tokens=10240,
        top_ks=(TOP_K, TOP_K),
        context_length=None,
        refuse=False,
        reserve_slots=0,
        **schedule,
    ):
        """Two layers built with K = top_k, sized through ``ExpertSlotSizing`` against a static
        budget of ``budget_slots`` slots per layer (each layer's slot bytes), of which a
        prefill step's working memory takes ``reserve_slots`` slots of one layer. Returns K
        per layer, the layers, the decode caps applied and the overrides made."""
        built = [
            _paged_layer(seed=seed, num_resident=top_k, top_k=top_k, auto_size=True)
            for seed, top_k in enumerate(top_ks)
        ]
        layers = [layer for _, layer, _ in built]
        row = sizing._bytes_per_slot(built[0][0])
        kvc = self._kvc()
        caps = []
        with (
            self._patched(context_length, **schedule) as overrides,
            patch(
                self._SIZING + "static_budget_bytes",
                return_value=budget_slots * row * len(layers),
            ),
            patch(
                _METHOD + "runner_config", side_effect=lambda config, num_slots: config
            ),
            patch(_METHOD + "runner_of", return_value=_LinearMoE.runner),
            patch(_METHOD + "_cap_decode_capture_batch_sizes", side_effect=caps.append),
            patch.object(
                RunnerContract, "prefill_bytes", return_value=reserve_slots * row
            ),
        ):
            model = torch.nn.ModuleList(layers)
            slots = sizing.ExpertSlotSizing.for_model(model, kvc, 0)
            # ``refuse``: the allocator refuses the slab (only around ``size``).
            refused = torch.OutOfMemoryError("refused")
            with (
                patch(self._SIZING + "torch.empty", side_effect=refused)
                if refuse
                else (contextlib.nullcontext())
            ):
                ks = slots.size(kv_tokens)
        return ks, built, caps, overrides

    def test_tp_startup_rejects_different_final_slot_and_capture_plans(self):
        # Equal free-memory measurements cannot guard against other sizing inputs:
        # reserve two slots for prefill on one rank, and none on the other.
        plans = []
        models = []
        for reserve in (0, 2):
            ks, built, caps, _ = self._sized(budget_slots=4, reserve_slots=reserve)
            plans.append((ks, [caps[0]], caps[0]))
            models.append(torch.nn.ModuleList([layer for _, layer, _ in built]))
        self.assertEqual([p[0] for p in plans], [[4, 4], [3, 3]])
        # Also cover unequal list lengths: a tensor all-reduce without a length
        # check would hang rather than report either of these mismatches.
        for peer in (plans[0], plans[1], ([4, 4], [1, 2], 2), ([4], [2], 2)):
            gathered = [plans[0], peer]
            for rank in range(2):
                local = gathered[rank]
                decode = SimpleNamespace(bs=local[1], max_bs=local[2])
                model = models[1] if local[0] == [3, 3] else models[0]
                if len(local[0]) == 1:
                    model = torch.nn.ModuleList([model[0]])

                def gather(plan):
                    self.assertEqual(plan, local)
                    return gathered

                group = SimpleNamespace(all_gather_object=gather)
                with (
                    self.subTest(peer=peer, rank=rank),
                    get_parallel().override(tp_size=2, tp_group=group),
                    patch(
                        self._SIZING + "get_exec",
                        return_value=SimpleNamespace(
                            graph=SimpleNamespace(
                                cuda_graph_config=SimpleNamespace(decode=decode)
                            )
                        ),
                    ),
                ):
                    if peer == plans[0]:
                        sizing.check_tp_sizing(model)
                    else:
                        with self.assertRaisesRegex(
                            RuntimeError, "differ across TP ranks"
                        ):
                            sizing.check_tp_sizing(model)

    @staticmethod
    def _kvc():
        return SimpleNamespace(
            mambaish_config=None,
            post_capture_kv_active=False,
            model_config=SimpleNamespace(context_len=4096),
        )

    def _mamba_slots(self, budget, context_length=None, kv_bytes=1, **schedule):
        """Mamba slots of 1000 B, 2 per request; ``kv_bytes`` per KV token, rounded down to
        whole pages like the KV cache."""
        page = schedule.get("page_size", 1)
        kvc = SimpleNamespace(
            mambaish_config=SimpleNamespace(
                mamba2_cache_params=SimpleNamespace(mamba_cache_per_req=1000)
            ),
            extra_mamba_cache_bytes_per_req=0,
            extra_mamba_cache_bytes_per_request_row=0,
            _calculate_mamba_ratio=lambda: 2,
            model_config=SimpleNamespace(context_len=context_length or 4096),
        )
        with (
            self._patched(context_length, **schedule) as overrides,
            patch(
                self._SIZING + "_kv_tokens",
                side_effect=lambda kvc, nbytes: (
                    max(nbytes, 0) // kv_bytes // page * page
                ),
            ),
        ):
            sizing.ExpertSlotSizing([], kvc, 0, budget)
        return [
            o["max_mamba_cache_size"] for o in overrides if "max_mamba_cache_size" in o
        ]

    def _sglang_mamba(self, rest_bytes, per_slot, **schedule):
        """SGLang's own Mamba accounting (``KVCacheConfigurator._handle_max_mamba_cache``) on
        a configurator of one GPU without speculative decoding: the bytes it deducts and the
        Mamba pool size it settles on."""
        from sglang.srt.mem_cache import kv_cache_configurator as kvc_mod

        sched = self._schedule(**schedule)
        context = SimpleNamespace(
            override=lambda source, **f: [setattr(sched, k, v) for k, v in f.items()]
        )
        fake = SimpleNamespace(
            mambaish_config=SimpleNamespace(
                mamba2_cache_params=SimpleNamespace(
                    layers=[0, 1], mamba_cache_per_req=per_slot
                )
            ),
            pp_size=1,
            fused_entry_bytes=lambda name: None,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            hybrid_gdn_config=None,
            hybrid_kda_config=None,
            _replayssm_spec_model=lambda: False,
            _mamba2_replayssm_spec=lambda: False,
            extra_mamba_cache_bytes_per_req=0,
            extra_mamba_cache_bytes_per_request_row=0,
            _req_pool_pre_alloc_size=lambda: 0,
            attn_dp_size=1,
            post_capture_mamba_active=False,
        )
        exec_ = SimpleNamespace(
            mamba=SimpleNamespace(
                enable_linear_replayssm_spec=False, decode_state_free_radix=False
            )
        )
        with (
            patch.object(kvc_mod, "get_schedule", return_value=sched),
            patch.object(kvc_mod, "get_context", return_value=context),
            patch.object(kvc_mod, "get_exec", return_value=exec_),
            patch.object(
                kvc_mod,
                "get_memory",
                return_value=SimpleNamespace(disable_radix_cache=False),
            ),
            patch.object(
                kvc_mod,
                "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_mode=None,
                    enable_pd_role_switch=False,
                    disaggregation_decode_extra_slots=None,
                ),
            ),
        ):
            rest = kvc_mod.KVCacheConfigurator._handle_max_mamba_cache(
                fake, rest_bytes / sizing._GIB
            )
        return round(
            (rest_bytes / sizing._GIB - rest) * sizing._GIB
        ), sched.max_mamba_cache_size

    def test_mamba_charge_and_share_match_sglang(self):
        """Our Mamba charge and share are SGLang's own: with --max-mamba-cache-size set (as
        auto sets it) SGLang deducts exactly ``_mamba_charge``, and with it unset its ratio
        branch settles on ``_mamba_share``. Control: a charge without the padding slot does
        not match."""
        per_slot = 1_000_000
        for slots in (1, 3, 16):
            charged, _ = self._sglang_mamba(
                10 * sizing._GIB, per_slot, max_mamba_cache_size=slots
            )
            self.assertEqual(charged, sizing._mamba_charge(slots, per_slot))
            self.assertNotEqual(charged, slots * per_slot)
        for budget, ratio in (
            (10 * sizing._GIB, 0.9),
            (3 * sizing._GIB, 9),
            (sizing._GIB, 0.5),
        ):
            _, size = self._sglang_mamba(
                budget, per_slot, mamba_full_memory_ratio=ratio
            )
            self.assertEqual(size, sizing._mamba_share(budget, ratio, per_slot))

    def test_spec_budget_prices_the_max_draft_width(self):
        """With spec decode on, the pool builds intermediate_ssm over
        ``max_speculative_num_draft_tokens()`` (adaptive EAGLE publishes a width
        above the initial ``--speculative-num-draft-tokens``), so the budget must
        reserve at the same width. Pins the explicit --max-mamba-cache-size branch
        against the hand-computed charge with the max width; a control shows the
        initial width would undercharge."""
        from sglang.srt.mem_cache import kv_cache_configurator as kvc_mod

        per_slot = 1_000_000
        d_init, d_max, ratio = 2, 6, 2
        sched = self._schedule(max_mamba_cache_size=16, max_running_requests=100)
        context = SimpleNamespace(
            override=lambda source, **f: [setattr(sched, k, v) for k, v in f.items()]
        )
        fake = SimpleNamespace(
            mambaish_config=SimpleNamespace(
                mamba2_cache_params=SimpleNamespace(
                    layers=[0, 1], mamba_cache_per_req=per_slot
                )
            ),
            pp_size=1,
            fused_entry_bytes=lambda name: None,
            spec_algorithm=SimpleNamespace(is_none=lambda: False),
            hybrid_gdn_config=None,
            hybrid_kda_config=None,
            extra_mamba_cache_bytes_per_req=0,
            extra_mamba_cache_bytes_per_request_row=0,
            _req_pool_pre_alloc_size=lambda: 0,
            attn_dp_size=1,
            allocate_intermediate_ssm=True,
            _replayssm_spec_model=lambda: False,
            _mamba2_replayssm_spec=lambda: False,
            _calculate_mamba_ratio=lambda: ratio,
            _linear_lossless_verify_enabled=lambda: False,
            post_capture_mamba_active=False,
        )
        # Upstream refactored the intermediate charge into this helper; bind the
        # real one so the test pins the production formula, not a mock.
        fake._spec_intermediate_bytes = MethodType(
            kvc_mod.KVCacheConfigurator._spec_intermediate_bytes, fake
        )
        exec_ = SimpleNamespace(
            mamba=SimpleNamespace(enable_linear_replayssm_spec=False)
        )
        spec = SimpleNamespace(speculative_num_draft_tokens=d_init)
        disagg = SimpleNamespace(
            disaggregation_mode=None,
            enable_pd_role_switch=False,
            disaggregation_decode_extra_slots=None,
        )
        rest_gb = 10.0
        with (
            patch.object(kvc_mod, "get_schedule", return_value=sched),
            patch.object(kvc_mod, "get_context", return_value=context),
            patch.object(kvc_mod, "get_exec", return_value=exec_),
            patch.object(kvc_mod, "get_spec", return_value=spec),
            patch.object(
                kvc_mod, "max_speculative_num_draft_tokens", return_value=d_max
            ),
            patch.object(
                kvc_mod,
                "get_memory",
                return_value=SimpleNamespace(disable_radix_cache=False),
            ),
            patch.object(kvc_mod, "get_disagg", return_value=disagg),
        ):
            rest = kvc_mod.KVCacheConfigurator._handle_max_mamba_cache(fake, rest_gb)
        capped_reqs = min(100, 16 // ratio)
        intermediate = per_slot * (capped_reqs + 1) * d_max
        main_state = (16 + 1) * per_slot
        self.assertEqual(
            round((rest_gb - rest) * sizing._GIB), intermediate + main_state
        )
        self.assertNotEqual(intermediate, per_slot * (capped_reqs + 1) * d_init)

    def test_replayssm_ring_charge_counts_pd_decode_pre_alloc_rows(self):
        """On PD decode the request-scoped ring spans
        ``mamba_spec_state_size + 1 = (num_reqs + pre_alloc) + 1`` rows, so the
        charge grows linearly with the pre-allocation slots."""
        from sglang.srt.mem_cache.kv_cache_configurator import (
            replayssm_ring_memory_charge,
        )

        per_req = 64_000
        pre_alloc = 12
        base_fixed, _ = replayssm_ring_memory_charge(
            per_req, request_scoped=True, max_running_requests=96, attn_dp_size=1
        )
        fixed, _ = replayssm_ring_memory_charge(
            per_req,
            request_scoped=True,
            max_running_requests=96,
            attn_dp_size=1,
            pre_alloc_rows=pre_alloc,
        )
        self.assertEqual(fixed - base_fixed, pre_alloc * per_req)
        self.assertEqual(fixed, per_req * (96 + pre_alloc + 1))


def _tiered_layer(
    folder,
    num_rows,
    contract=CONTRACTS[0],
    poison=(),
    auto_size=False,
    mapped=True,
    top_k=K,
):
    """A paged method whose experts live in the expert cache file in ``folder`` and
    ``num_rows`` host rows, built and loaded as FusedMoE does, its loads views of mapped
    files. A start that finds the file replays only the checked experts' loads; ``poison``
    gives the others other values in the checkpoint, which only a start that loads them
    sees."""
    torch.manual_seed(0)
    full = {name: torch.randn(E, H, H) for name in ("w13_weight", "w2_weight")}

    class _Base(_LinearMoE):
        def create_weights(self, layer, num_experts, **kwargs):
            for name in full:
                layer.register_parameter(
                    name,
                    torch.nn.Parameter(
                        torch.zeros(num_experts, H, H), requires_grad=False
                    ),
                )

    method = PagedExpertsMoEMethod(
        base_method=_Base(),
        expert_format=UnquantizedFormat(),
        num_experts=E,
        num_resident=K,
        auto_size=auto_size,
    )
    layer = torch.nn.Module()
    layer.weight_load_method = None
    layer.top_k = (
        top_k  # the router's top-k, as FusedMoE holds it: checked groups that wide
    )
    layer._weight_loader_impl = _copy_row
    entry = ExpertCache(os.path.join(folder, "layer-0.experts"), {"key": "k"})
    with (
        patch.object(formats, "HostExpertStore", _CpuStore),
        patch(_EXPERT_CACHE + "HostExpertStore", _CpuStore),
        patch(_METHOD + "TieredExpertStore", _CpuTiered),
        patch(_METHOD + "get_exec", return_value=_exec(True)),
        patch(_METHOD + "runner_config", side_effect=lambda config, num_slots: config),
        patch(_METHOD + "contract_for", return_value=contract),
        patch.object(PagedExpertsMoEMethod, "_expert_cache", return_value=entry),
        patch(_METHOD + "host_rows", return_value=num_rows),
        patch(_METHOD + "tier_cache", side_effect=lambda cache, *args: cache),
        patch(_METHOD + "_loads_mapped_files", return_value=mapped),
    ):
        method.create_weights(
            layer=layer,
            num_experts=E,
            hidden_size=H,
            intermediate_size_per_partition=H,
            params_dtype=torch.float32,
        )
        method.create_moe_runner(layer, SimpleNamespace(routed_scaling_factor=None))
        for name, t in full.items():
            param = getattr(layer, name)
            for e in range(E):
                value = torch.full_like(t[e], 7.0) if e in poison else t[e]
                param.weight_loader(param, _mapped(value), name, "w", e)
        method.process_weights_after_loading(layer)
    return method, layer, SimpleNamespace(**full)


def _every_second(others, k):
    return list(others)[1::2][:k]


# With E experts and groups of K, a cached start checks experts 0..3, 1..4, 12..15 (the last)
# and 6, 8, 10 (sampled: every second of the others): 5, 7, 9, 11 are not loaded.
TIER_UNCHECKED = (5, 7, 9, 11)


class TestDiskTier(CustomTestCase):
    def setUp(self):
        expert_cache._said.clear()
        expert_cache._write_failed = False
        expert_cache._prune_other_keys.cache_clear()
        margin = patch.object(expert_cache, "_FREE_MARGIN_BYTES", 0)  # any test disk
        margin.start()
        self.addCleanup(margin.stop)
        sampling = patch.object(_sampler, "sample", side_effect=_every_second)
        sampling.start()
        self.addCleanup(sampling.stop)

    def _assert_consistent(self, method, layer, full):
        """Each expert in at most one host row, and every row and slot holding the expert the
        maps say."""
        on_gpu = dict(method.policy.resident)  # expert -> slot
        in_rows = {e: r for r, e in enumerate(method.store.row_expert) if e >= 0}
        held = [e for e in method.store.row_expert if e >= 0]
        self.assertEqual(len(held), len(set(held)))
        for e, slot in on_gpu.items():
            self.assertTrue(torch.equal(layer.w2_weight[slot], full.w2_weight[e]))
        for e, row in in_rows.items():
            self.assertTrue(
                torch.equal(method.store.host["w2_weight"][row], full.w2_weight[e])
            )

    def _serve(self, method, layer, full):
        for num_tokens in (1, 2, 64):
            for _ in range(4):
                d = _step(num_tokens)
                out = method.apply(layer=layer, dispatch_output=d).hidden_states
                torch.testing.assert_close(out, _reference(full, d))
                self._assert_consistent(method, layer, full)

    def _corrupt(self, folder, expert):
        layout = expert_cache.ObjectLayout.of(
            {n: ((H, H), torch.float32) for n in ("w13_weight", "w2_weight")}
        )
        with open(os.path.join(folder, "layer-0.experts"), "r+b") as f:
            f.seek(expert_cache._HEADER_BYTES + expert * layout.object_bytes)
            f.write(b"\xff" * 4)

    def test_matches_unpaged_with_experts_on_disk(self):
        """Six host rows and four slots for sixteen experts: waves copy experts from host rows
        into slots and read the rest from the layer's file, with a repack (compacting
        contract) or not (masking contract). A later start does not load the unchecked experts
        (their checkpoint values are poisoned) and serves them from the file."""
        for contract in CONTRACTS:
            with (
                self.subTest(contract=type(contract).__name__),
                tempfile.TemporaryDirectory() as folder,
            ):
                method, layer, full = _tiered_layer(folder, 6, contract)
                self.assertIsInstance(method.store, TieredExpertStore)
                self._serve(method, layer, full)
                self.assertEqual(
                    os.listdir(folder), ["layer-0.experts"]
                )  # the entry only
                method, layer, full = _tiered_layer(
                    folder, 6, contract, poison=TIER_UNCHECKED
                )
                self._serve(method, layer, full)

    def test_a_step_reads_each_expert_on_disk_once(self):
        """A step in several waves serves the experts in host rows before those only on disk,
        so no read evicts a row a later wave of the step still needs: the step reads exactly
        the experts that were only on disk when it started. Negative control: waves ordered
        without the host rows read some experts more than once."""
        for ordered in (True, False):
            extra = 0
            with (
                self.subTest(ordered=ordered),
                tempfile.TemporaryDirectory() as folder,
                (
                    contextlib.nullcontext()
                    if ordered
                    else patch.object(_CpuTiered, "in_host_rows", lambda self: set())
                ),
            ):
                method, layer, full = _tiered_layer(folder, 6)
                for num_tokens in (8, 64, 8, 64, 3, 64):
                    d = _step(num_tokens)
                    needed = set(d.topk_output.topk_ids.flatten().tolist())
                    held = set(method.policy.resident) | set(method.store.row_expert)
                    with patch.object(
                        disk_tier, "read_many", wraps=disk_tier.read_many
                    ) as reads:
                        out = method.apply(layer=layer, dispatch_output=d).hidden_states
                    torch.testing.assert_close(out, _reference(full, d))
                    read = [
                        e
                        for c in reads.call_args_list
                        for _, rs in c.args[0]
                        for e, _ in rs
                    ]
                    if ordered:
                        self.assertEqual(sorted(read), sorted(needed - held))
                    extra += len(read) - len(needed - held)
                    self._assert_consistent(method, layer, full)
            self.assertEqual(extra > 0, not ordered)

    def test_an_entry_the_loaded_chunks_do_not_reproduce_is_rebuilt(self):
        with tempfile.TemporaryDirectory() as folder:
            _tiered_layer(folder, 6)
            self._corrupt(folder, 1)
            with self.assertLogs(expert_cache.logger, "WARNING") as logs:
                method, layer, full = _tiered_layer(folder, 6)
            self.assertIn("differs from the checkpoint", logs.output[0])
            self._serve(method, layer, full)
            method, layer, full = _tiered_layer(folder, 6, poison=TIER_UNCHECKED)
            self._serve(method, layer, full)

    def _requests_after_the_start(self, num_rows):
        with tempfile.TemporaryDirectory() as folder:
            method, layer, full = _tiered_layer(folder, num_rows)
            with patch.object(
                disk_tier, "read_many", wraps=disk_tier.read_many
            ) as reads:
                for _ in range(8):
                    d = _step(64)
                    out = method.apply(layer=layer, dispatch_output=d).hidden_states
                    torch.testing.assert_close(out, _reference(full, d))
            # No assertion that reads ran: with R = E nothing reads at all; the R = E - K
            # control shows the patch sees the reads.
            requests = [
                r for c in reads.call_args_list for _, rs in c.args[0] for r in rs
            ]
            if num_rows < E:
                self._assert_consistent(method, layer, full)
            else:  # R = E builds no tier: a plain host store, no row map to check
                self.assertFalse(hasattr(method.store, "row_expert"))
            return requests

    def test_inclusive_rows_match_unpaged_and_never_write_a_row_back(self):
        """Steps over many waves serve the unpaged result, the maps stay consistent, a slot's
        expert may keep its row, and a row's bytes change only when a disk read gives it
        another expert. Negative control: a store that writes the slot's old expert back
        into the row (exclusive rows, as the maps do not say) is caught."""
        self._never_write_back()

        def write_back(store, layer, copies):
            for name, host in store.host.items():
                gpu = getattr(layer, name).data
                for row, slot in copies:
                    held = host[row].clone()
                    host[row].copy_(gpu[slot])
                    gpu[slot].copy_(held)

        with patch.object(_CpuTiered, "apply", write_back):
            with self.assertRaises(AssertionError):
                self._never_write_back()

    def _never_write_back(self):
        rewritten = 0
        dups = 0
        with tempfile.TemporaryDirectory() as folder:
            method, layer, full = _tiered_layer(folder, 6)
            store = method.store
            for num_tokens in (1, 2, 8, 64) * 6:
                rows = store.host["w2_weight"].clone()
                d = _step(num_tokens)
                with patch.object(
                    disk_tier, "read_many", wraps=disk_tier.read_many
                ) as reads:
                    out = method.apply(layer=layer, dispatch_output=d).hidden_states
                torch.testing.assert_close(out, _reference(full, d))
                self._assert_consistent(method, layer, full)
                read = {
                    e
                    for c in reads.call_args_list
                    for _, rs in c.args[0]
                    for e, _ in rs
                }
                for r, e in enumerate(store.row_expert):
                    if e not in read and not torch.equal(
                        store.host["w2_weight"][r], rows[r]
                    ):
                        rewritten += 1
                dups += len(set(method.policy.resident) & set(store.row_expert))
        self.assertEqual(rewritten, 0)
        self.assertGreater(dups, 0)

    def test_a_slot_serves_its_expert_whatever_its_row_holds(self):
        """An expert in a slot and a row is served from the slot: overwriting its row (as a
        disk read into that row would) does not change the output. Control: overwriting the
        slot does."""
        with tempfile.TemporaryDirectory() as folder:
            method, layer, full = _tiered_layer(folder, 6)
            store = method.store
            for _ in range(8):
                method.apply(layer=layer, dispatch_output=_step(64))
            both = sorted(set(method.policy.resident) & set(store.row_expert))
            self.assertTrue(both)
            e = both[0]
            other = next(x for x in method.policy.resident if x != e)
            d = _step(1)
            d.topk_output.topk_ids[:] = torch.tensor([[e, other]], dtype=torch.int32)
            expected = _reference(full, d)
            for target in ("row", "slot"):
                with self.subTest(target=target):
                    if target == "row":
                        store.host["w2_weight"][store.row_expert.index(e)] = 1e3
                    else:
                        layer.w2_weight.data[method.policy.resident[e]] = 1e3
                    out = method.apply(layer=layer, dispatch_output=d).hidden_states
                    self.assertEqual(
                        torch.allclose(out, expected, rtol=1.3e-6, atol=1e-5),
                        target == "row",
                    )

    def test_nextn_uses_one_host_budget_for_target_and_draft_experts(self):
        """A larger BF16 draft can use the budget left by smaller quantized target layers."""
        from sglang.srt.layers.moe.paged_experts.method import _host_rows
        from sglang.srt.runtime_context import get_context

        target = {"weight": ((8,), torch.uint8)}
        draft = {"weight": ((16,), torch.bfloat16)}
        total = E * (2 * 8 + 16 * 2)
        config = SimpleNamespace(
            num_hidden_layers=2,
            hf_config={"architectures": ["Qwen4ExpForConditionalGeneration"]},
        )
        for disk in (False, True):
            for budget in (total, total - 1):
                with (
                    self.subTest(disk=disk, budget=budget),
                    patch.object(disk_tier, "_MODEL", disk_tier.ModelContext()),
                    get_context().override_server_args(
                        _model_config=config,
                        speculative_algorithm="EAGLE",
                        paged_experts_enable_disk=disk,
                        paged_experts_host_memory_gb=budget / (1 << 30),
                    ),
                ):
                    # Even a layer with every expert in GPU slots owns a host copy.
                    self.assertEqual(_host_rows(target, E, E, 0), E)
                    self.assertEqual(_host_rows(target, E, K, 1), E)
                    if budget == total:
                        self.assertEqual(_host_rows(draft, E, K, 0), E)
                    else:
                        with self.assertRaisesRegex(
                            RuntimeError, f"{total:,} bytes of pinned host memory"
                        ):
                            _host_rows(draft, E, K, 0)


class TestTpHostBudget(CustomTestCase):
    def _rows(
        self, hosts, rank, budget_gb, num_resident=K, *, nnodes=None, use_ray=False
    ):
        from sglang.srt.layers.moe.paged_experts import method as method_module

        def gather(boot_id):
            self.assertEqual(boot_id, hosts[rank])
            return hosts

        group = SimpleNamespace(rank_in_group=rank, all_gather_object=gather)
        nnodes = len(set(hosts)) if nnodes is None else nnodes
        exec_ctx = SimpleNamespace(
            moe=SimpleNamespace(
                paged_experts_host_memory_gb=budget_gb, paged_experts_enable_disk=False
            )
        )
        with (
            patch.object(disk_tier, "_MODEL", disk_tier.ModelContext()),
            patch.object(method_module, "get_exec", return_value=exec_ctx),
            patch("sglang.srt.runtime_context.get_exec", return_value=exec_ctx),
            patch(
                "sglang.srt.runtime_context.get_device",
                return_value=SimpleNamespace(use_ray=use_ray),
            ),
            get_parallel().override(tp_size=len(hosts), nnodes=nnodes, tp_group=group),
            patch(
                "sglang.srt.runtime_context.process_model_config",
                return_value=SimpleNamespace(num_hidden_layers=2),
            ),
            patch.object(disk_tier, "_host_boot_id", return_value=hosts[rank]),
        ):
            # Layout only: 2 GiB per rank across two layers, without allocating it.
            return method_module._host_rows(
                {"w": ((1 << 26,), torch.uint8)}, E, num_resident, 0
            )

    def test_tp_ranks_share_one_host_budget(self):
        for rank in range(2):
            with self.subTest(rank=rank):
                with self.assertRaisesRegex(RuntimeError, "2 TP ranks.*in total"):
                    self._rows([0, 0], rank, budget_gb=2)
                self.assertEqual(self._rows([0, 0], rank, budget_gb=4), E)

    def test_only_ranks_on_this_host_share_its_budget(self):
        # TP4 across two hosts needs 4 GiB on each, rather than 8 GiB per host.
        for rank in range(4):
            with self.subTest(rank=rank):
                self.assertEqual(self._rows([0, 0, 1, 1], rank, budget_gb=4), E)
        # Unequal host populations must also use their actual local rank counts.
        for rank in range(3):
            with self.assertRaisesRegex(RuntimeError, "3 TP ranks.*in total"):
                self._rows([0, 0, 0, 1], rank, budget_gb=4)
        self.assertEqual(self._rows([0, 0, 0, 1], 3, budget_gb=4), E)

    def test_ranks_in_separate_launch_nodes_on_one_kernel_share_the_budget(self):
        for rank in range(2):
            with self.subTest(rank=rank):
                with self.assertRaisesRegex(RuntimeError, "2 TP ranks.*in total"):
                    self._rows([0, 0], rank, budget_gb=2, nnodes=2)
                self.assertEqual(self._rows([0, 0], rank, budget_gb=4, nnodes=2), E)

    def test_one_logical_node_can_span_multiple_physical_hosts(self):
        # A custom Ray placement group can put each TP rank on a different
        # host while the logical launcher configuration still has nnodes=1.
        for rank in range(2):
            with self.subTest(rank=rank):
                self.assertEqual(
                    self._rows([0, 1], rank, budget_gb=2, nnodes=1, use_ray=True), E
                )

    def test_native_single_node_shares_budget_without_boot_id(self):
        for rank in range(2):
            with self.subTest(rank=rank):
                with self.assertRaisesRegex(RuntimeError, "2 TP ranks.*in total"):
                    self._rows([None, None], rank, budget_gb=2, nnodes=1)
                self.assertEqual(
                    self._rows([None, None], rank, budget_gb=4, nnodes=1), E
                )

    def test_missing_host_boot_id_fails_on_all_ranks(self):
        for nnodes, use_ray in ((2, False), (1, True)):
            for rank in range(2):
                with self.subTest(nnodes=nnodes, use_ray=use_ray, rank=rank):
                    with self.assertRaisesRegex(
                        RuntimeError, "could not read its Linux kernel boot ID"
                    ):
                        self._rows(
                            [0, None], rank, budget_gb=4, nnodes=nnodes, use_ray=use_ray
                        )

    def test_tp1_and_fully_resident_experts_obey_the_budget(self):
        for num_resident in (K, E):
            with self.subTest(num_resident=num_resident):
                self.assertEqual(self._rows([0], 0, 2, num_resident), E)
                with self.assertRaisesRegex(
                    RuntimeError, "--paged-experts-host-memory-gb"
                ):
                    self._rows([0], 0, 1, num_resident)
                with self.assertRaisesRegex(RuntimeError, "2 TP ranks.*in total"):
                    self._rows([0, 0], 0, 2, num_resident)


class TestExpertReader(CustomTestCase):
    """The disk tier reads single experts of a layer's file into host rows."""

    def setUp(self):
        expert_cache._said.clear()
        expert_cache._write_failed = False
        expert_cache._prune_other_keys.cache_clear()

    def _entry(self, folder):
        host = {
            "big": torch.randn(E, 1024),  # a page per row: read in place
            "small": torch.randn(E, 3, 5).half(),
            "empty": torch.empty(E, 0, dtype=torch.int32),
        }
        entry = ExpertCache(os.path.join(folder, "layer-0.experts"), {"key": "k"})
        entry.write(host)
        return entry, host

    @staticmethod
    def _page_aligned(shape, dtype):
        import math

        nbytes = max(1, math.prod(shape) * dtype.itemsize)
        return (
            torch.frombuffer(mmap.mmap(-1, nbytes), dtype=torch.uint8)[
                : math.prod(shape) * dtype.itemsize
            ]
            .view(dtype)
            .view(shape)
        )

    def _read_back(self, entry, host):
        reader = ExpertReader(entry, host)
        dests = {
            n: self._page_aligned((3, *t.shape[1:]), t.dtype) for n, t in host.items()
        }
        experts = (7, 0, 15)
        read_many(
            [
                (
                    reader,
                    [
                        (e, {n: d[i].data_ptr() for n, d in dests.items() if d.numel()})
                        for i, e in enumerate(experts)
                    ],
                )
            ]
        )
        for name, dest in dests.items():
            self.assertTrue(_same(dest, host[name][list(experts)]))

    def test_a_failed_read_raises_once_every_read_is_done(self):
        """Of reads in flight, a failed one is raised only after the others ended: none still
        writes into a row once the error reaches the caller. Control: the slow read was still
        running when the other had failed."""
        import concurrent.futures
        import time

        done = threading.Event()

        def fail():
            raise OSError("read failed")

        def slow():
            time.sleep(0.3)
            done.set()

        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(fail), pool.submit(slow)]
            futures[0].exception()
            self.assertFalse(done.is_set())
            with self.assertRaisesRegex(OSError, "read failed"):
                expert_cache.wait_reads((futures, []))
            self.assertTrue(done.is_set())


class TestReplay(CustomTestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
    def test_a_captured_step_waits_for_its_disk_reads(self):
        """A step that leaves an expert on disk waits at the layer: the host reads it into a
        row and answers, the step copies it into its slot and runs on, and nothing is replayed.
        Unanswered (negative control), the step times out and runs on, the host copies the
        expert in after it, the step replays and the timeout is counted and warned about. The
        read keeps its row and the expert its slot held is dropped. A read that fails is
        answered at once (the step does not wait out its timeout) and raises, and the tier
        refuses later steps; control: unanswered, the failed step waits out the timeout."""
        import ctypes
        import time

        from sglang.srt.model_executor.runner_backend_utils import replay_hooks

        k, e, r, width = 2, 8, 3, 4

        class _Reader:
            """Expert x's row on disk is ``width`` float32 values x."""

            def jobs(self, requests):
                return [
                    (self, x, [(a, width * 4)]) for x, d in requests for a in d.values()
                ], []

            def preadv(self, x, segments):
                data = torch.full((width,), float(x))  # alive until the copy is done
                for address, n in segments:
                    ctypes.memmove(address, data.data_ptr(), n)

        class _Failing(_Reader):
            def preadv(self, x, segments):
                raise OSError("read failed")

        i32 = dict(dtype=torch.int32, device="cuda")
        for mode in ("answered", "unanswered", "failed", "failed-unanswered"):
            answered = mode in ("answered", "failed")
            failed = mode.startswith("failed")
            timeout_ms = 1500 if failed else 200
            with (
                self.subTest(mode=mode),
                patch.object(replay_hooks, "_HOOKS", []),
                patch(
                    "sglang.srt.runtime_context.process_model_config",
                    return_value=SimpleNamespace(num_hidden_layers=2),
                ),
                patch.object(disk_tier, "WAIT_TIMEOUT_MS", timeout_ms),
                patch.object(disk_tier.logger, "warning") as warn,
            ):
                state = disk_tier._DeviceState()
                store = object.__new__(TieredExpertStore)
                store.num_slots, store._num_experts, store.num_rows = k, e, r
                store._reader = _Failing() if failed else _Reader()
                store.await_plan, store.clock = None, 0
                store.rows_out = torch.full((k,), -1, **i32)
                store.pin = True
                store.host = {"w": torch.zeros(r, width, pin_memory=True)}
                store.layer = SimpleNamespace(w=torch.zeros(k, width, device="cuda"))
                for slot in range(k):  # slots hold experts 0, 1; rows experts 2, 3, 4
                    store.layer.w[slot] = slot
                for row in range(r):
                    store.host["w"][row] = 2 + row
                store.row_expert, store.row_stamp = [2, 3, 4], [0, 0, 0]
                store.bind_device_gather(store.layer)
                store.device = store.layer.w.device
                store._device_state = state
                store.state = state.register(store, "cuda")
                (
                    doorbell,
                    store.d_expert_row,
                    store.d_row_expert,
                    store.d_row_stamp,
                    store.d_clock,
                ) = store.state.split([3 * k, e, r, r, 1])
                store.doorbell = doorbell.view(3, k)
                store.clock = 5
                store.write_maps()
                # The step routed to expert 7, only on disk: slot 1 (expert 1) was planned.
                src, dst = torch.tensor([7, 0], **i32), torch.tensor([1, 0], **i32)
                count = torch.ones(1, **i32)
                graph = torch.cuda.CUDAGraph()
                with _captured(graph):
                    store.gather(src, dst, count)
                self.assertIsNotNone(store.await_plan)  # the step waits at the layer
                reply = disk_tier._Mailbox.reply
                with patch.object(
                    disk_tier._Mailbox,
                    "reply",
                    reply if answered else lambda *args: None,
                ):
                    start = time.monotonic()
                    graph.replay()
                    if failed:
                        with self.assertRaisesRegex(OSError, "read failed"):
                            replay_hooks.needs_replay()
                    else:
                        replays = replay_hooks.needs_replay()
                    elapsed = time.monotonic() - start
                torch.cuda.synchronize()
                if failed:
                    if answered:
                        self.assertLess(elapsed, timeout_ms / 2000)
                        with self.assertRaisesRegex(RuntimeError, "earlier step"):
                            state.resolve()
                    else:
                        self.assertGreaterEqual(elapsed, timeout_ms / 1000)
                    continue
                self.assertEqual(replays, not answered)
                self.assertEqual(state.timeouts, 0 if answered else 1)
                self.assertEqual(warn.call_count, 0 if answered else 1)
                self.assertTrue((store.layer.w[1] == 7).all())  # in its slot either way
                # The read expert keeps its row and the slot's old one is dropped.
                held, dropped = 7, 1
                row = store.row_expert.index(held)
                self.assertTrue((store.host["w"][row] == held).all())
                self.assertEqual(store.state[: 3 * k].view(3, k)[0].tolist(), [0, 0])
                device_maps = store.state[3 * k :].tolist()
                self.assertEqual(device_maps, store.maps())
                self.assertEqual(device_maps[dropped], -1)  # not in a row
                self.assertEqual(device_maps[held], row)

    def test_a_replay_starts_from_the_saved_recurrent_state(self):
        """Each replay advances the recurrent state of the step's requests from where the step
        started, not where the last replay left it; other slots keep what the step wrote."""
        from sglang.srt.model_executor.runner_backend_utils import replay_hooks

        conv = torch.zeros(2, 6, 3)  # [layers, slots, ...]
        temporal = torch.zeros(2, 6, 4, 2)
        pool = SimpleNamespace(
            mamba_pool=SimpleNamespace(
                mamba_cache=SimpleNamespace(
                    conv=[conv], temporal=temporal, replayssm_d=None
                ),
                _slot_siblings=(),
            ),
            get_mamba_indices=lambda rows: rows + 1,  # request row r -> slot r + 1
            translate_mamba_indices=lambda slots: slots,
        )
        rows = torch.tensor([2, 0, 0])  # padded rows map to slot 1

        def step():
            for state in (conv, temporal):
                state[:, rows + 1] += 1
                state[:, 5] += 1  # a slot outside the batch: not restored

        asks = iter([True, True, False])
        with patch.object(replay_hooks, "_HOOKS", [lambda: next(asks)]):
            restore = replay_hooks.save_recurrent_state(pool, rows)
            step()
            replay_hooks.replay_until_settled(step, restore)
        for state in (conv, temporal):
            self.assertTrue((state[:, [1, 3]] == 1).all())  # three runs, advanced once
            self.assertTrue((state[:, [0, 2, 4]] == 0).all())
            self.assertTrue((state[:, 5] == 3).all())
        with patch.object(replay_hooks, "_HOOKS", []):
            self.assertIsNone(replay_hooks.save_recurrent_state(pool, rows))


def _plan_store(num_rows=6, num_experts=16, device_planned=False):
    """A tiered store's host side, rows 0.. holding experts 4.., as ``plan`` sees it."""
    store = object.__new__(TieredExpertStore)
    store._num_experts, store.num_rows = num_experts, num_rows
    store.host = {"w": torch.zeros(num_rows, 4)}
    store.rows_out = torch.zeros(2) if device_planned else None
    store.row_expert = [4 + r for r in range(num_rows)]
    store.row_stamp = [r for r in range(num_rows)]
    store.clock = num_rows
    return store


def _reference_plan(store, loads, drop=None):
    """``TieredExpertStore.plan`` with a Python sort of the free rows, for the equivalence
    test; ``drop`` removes one sort criterion (a control)."""
    where = {e: r for r, e in enumerate(store.row_expert) if e >= 0}
    pending = store.clock if store.rows_out is not None else None
    store.clock += 1
    copies, reads, used = [], [], set()
    disk = []
    for expert, slot in loads:
        row = where.get(expert)
        if row is None:
            disk.append((expert, slot))
            continue
        copies.append((row, slot))
        used.add(row)
        store.row_stamp[row] = store.clock
    if disk:

        def key(r):
            k = (
                store.row_stamp[r] == pending,
                store.row_expert[r] >= 0,
                store.row_stamp[r],
            )
            return k if drop is None else k[:drop] + k[drop + 1 :]

        free = sorted((r for r in range(store.num_rows) if r not in used), key=key)
        assert len(free) >= len(disk), (len(free), len(disk))
        for (expert, slot), row in zip(disk, free):
            reads.append((expert, store._dests(row)))
            copies.append((row, slot))
            store.row_expert[row] = expert
            store.row_stamp[row] = store.clock
    return copies, reads


def _reference_device_plan(store, row, drop=None):
    """``_DeviceState._plan`` with torch ops on the row copy."""
    store.read_maps(row)
    k = store.num_slots
    doorbell = row[: 3 * k].view(3, k)
    mask = doorbell[0].bool()
    loads = zip(*(doorbell[i][mask].tolist() for i in (1, 2)))
    return _reference_plan(store, list(loads), drop)


class TestPlanBookkeeping(CustomTestCase):
    """The per-layer plan with numpy rows and a numpy sort of the free rows plans exactly what
    a Python sort plans."""

    def _run(self, seed, device_planned, drop=None, steps=300):
        """Two stores in the same state, one planned by the reference, one by the fork, over
        ``steps`` random device rows (hits, misses, rows the step stamped with the published
        clock, rows emptied); the first step whose plan or maps differ, or None."""
        import copy
        import random

        rng = random.Random(seed)
        k, e, r = 4, 48, 12
        ref = _plan_store(r, e, device_planned)
        ref.num_slots = k
        new = copy.copy(ref)
        new.row_expert, new.row_stamp = list(ref.row_expert), list(ref.row_stamp)
        new.host = ref.host
        for step in range(steps):
            # The device's step: some rows emptied or stamped with the clock it published.
            for _ in range(rng.randrange(3)):
                row = rng.randrange(r)
                if rng.random() < 0.3:
                    ref.row_expert[row] = -1
                ref.row_stamp[row] = (
                    ref.clock if rng.random() < 0.6 else rng.randrange(ref.clock + 1)
                )
            held = [x for x in ref.row_expert if x >= 0]
            outside = [x for x in range(e) if x not in held]
            n = rng.randrange(1, k + 1)
            hits = rng.sample(held, min(len(held), rng.randrange(n + 1)))
            misses = rng.sample(outside, n - len(hits))
            experts = hits + misses
            rng.shuffle(experts)
            slots = rng.sample(range(k), len(experts))
            doorbell = torch.zeros(3, k, dtype=torch.int32)
            for j, (x, slot) in enumerate(zip(experts, slots)):
                doorbell[:, j] = torch.tensor([1, x, slot])
            maps = torch.tensor(ref.maps(), dtype=torch.int32)
            row = torch.cat([doorbell.flatten(), maps])
            new.row_expert, new.row_stamp, new.clock = (
                [-9] * r,
                [-9] * r,
                -9,
            )  # read_maps sets them
            want = _reference_device_plan(ref, row.clone(), drop)
            got = disk_tier._DeviceState._plan(new, row.numpy().copy())
            state = lambda s: (s.row_expert, s.row_stamp, s.clock, s.maps())
            if want != got or state(ref) != state(new):
                return step
        return None

    def test_plans_and_maps_equal_the_python_plan(self):
        """300 random steps per mode: the same copies, reads (expert, destinations) and maps.
        Negative control: a reference without the published-clock or the empty-row criterion
        differs within the run, so the steps exercise both."""
        for device_planned in (True, False):
            with self.subTest(device_planned=device_planned):
                self.assertIsNone(self._run(1, device_planned))
        self.assertIsNotNone(self._run(1, True, drop=0))
        self.assertIsNotNone(self._run(1, True, drop=1))


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestPinnedFreeDuringCapture(CustomTestCase):
    """A mailbox's pinned rows are written by copies captured on the capture stream, and the
    tiered stores and their device state hold each other, so only the cyclic gc frees them, at a
    point of its choosing. When torch's pinned allocator frees a block, it records an event on
    every stream the block was used on; if that stream is capturing, the record is captured, and
    the next pinned allocation fails ("CUDA error: invalid argument") querying the event, once per
    such event (tests that capture several graphs hit it when a collection fell into a later
    capture). The server's runners capture under ``freeze_gc``; this file's tests capture through
    ``_captured``, which does the same."""

    def _failed_allocations(self, capture) -> int:
        gc.collect()  # earlier tests' garbage goes now, outside any capture
        stream = torch.cuda.Stream()
        mailbox = disk_tier._Mailbox(2, 4, 8, 3)
        row = torch.arange(mailbox.rows.shape[1], dtype=torch.int32, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with capture(graph, stream=stream):
            mailbox.rows[0].copy_(row, non_blocking=True)  # what ``publish`` captures
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(mailbox.rows[0].tolist(), row.tolist())
        cycle = SimpleNamespace(mailbox=mailbox)
        cycle.me = cycle  # like the stores and their device state
        freed = weakref.ref(mailbox)
        del mailbox, cycle
        self.assertIsNotNone(freed())  # only a collection frees it
        later = torch.cuda.CUDAGraph()
        with capture(later, stream=stream):
            row.add_(1)
            gc.collect()  # a collection that falls into a later capture on the same stream
        torch.cuda.synchronize()
        gc.collect()
        self.assertIsNone(freed())
        failed = 0
        for _ in range(16):  # each captured event fails one allocation and is dropped
            try:
                torch.zeros(1, pin_memory=True)
                return failed
            except Exception as e:  # torch.AcceleratorError
                self.assertIn("invalid argument", str(e))
                failed += 1
        self.fail("the pinned allocator kept failing")


class TestSaveRecurrentState(CustomTestCase):
    """A disk-tier replay restores the step's recurrent state first, the pool's slot side
    states included (Qwen4-Exp's PLE short-conv window and N-gram context)."""

    def _pool(self, replayssm=False):
        from sglang.srt.mem_cache.ple_state_pool import NGramPool, ShortConvPool

        slots = 4
        cache = SimpleNamespace(
            conv=[torch.randn(2, slots + 1, 3, 5)],
            temporal=torch.randn(2, slots + 1, 2, 2),
            replayssm_d=torch.zeros(1) if replayssm else None,
        )
        conv = ShortConvPool(
            size=slots,
            state_shape=(6, 3),
            layer_ids=[1, 3],
            dtype=torch.float32,
            device="cpu",
        )
        conv.conv_state.normal_()
        ngram = NGramPool(size=slots, context_len=3, eos_token_id=7, device="cpu")
        ngram.context.random_(0, 1000)
        mamba = SimpleNamespace(mamba_cache=cache, _slot_siblings=[conv, ngram])
        pool = SimpleNamespace(
            mamba_pool=mamba,
            get_mamba_indices=lambda req: req + 1,
            translate_mamba_indices=lambda idx: idx,
        )
        return pool, cache, conv, ngram

    def _states(self, cache, conv, ngram):
        return [cache.conv[0], cache.temporal, conv.conv_state, ngram.context]

    def test_restores_side_states_of_the_steps_slots_only(self):
        from sglang.srt.model_executor.runner_backend_utils import replay_hooks

        pool, cache, conv, ngram = self._pool()
        before = [s.clone() for s in self._states(cache, conv, ngram)]
        with patch.object(replay_hooks, "_HOOKS", [lambda: False]):
            restore = replay_hooks.save_recurrent_state(
                pool, torch.tensor([1])
            )  # slot 2
        for s in self._states(cache, conv, ngram):  # the step advances every slot
            s.add_(1)
        after_step = [s.clone() for s in self._states(cache, conv, ngram)]
        restore()
        for axis, b, a, s in zip(
            (1, 1, 1, 0), before, after_step, self._states(cache, conv, ngram)
        ):
            self.assertTrue(torch.equal(s.select(axis, 2), b.select(axis, 2)))
            # the control: the other slots keep what the step wrote
            for other in (0, 1, 3, 4):
                self.assertTrue(
                    torch.equal(s.select(axis, other), a.select(axis, other))
                )


class _NoStep:
    """A post-load step that leaves the loaded rows as they are (FP8, bf16)."""

    def process_weights_after_loading(self, layer):
        pass


if __name__ == "__main__":
    unittest.main()
