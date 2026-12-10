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


def _load(method, layer, disk=False, router_top_k=K):
    """The post-load step, with the host store on the CPU, the expert cache as ``disk`` says
    and the model's router top-k ``router_top_k`` (for a layer without one)."""
    model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(num_experts_per_tok=router_top_k)
    )
    with (
        patch.object(formats, "HostExpertStore", _CpuStore),
        patch(_EXPERT_CACHE + "HostExpertStore", _CpuStore),
        patch(_METHOD + "get_exec", return_value=_exec(disk)),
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


def _embedding_stub(cls, weight, method=None, tp_size=1):
    """A ``cls`` (VocabParallelEmbedding or ParallelLMHead) holding ``weight``, built without
    its constructor (which needs the parallel groups)."""
    from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod

    module = cls.__new__(cls)
    torch.nn.Module.__init__(module)
    module.register_parameter("weight", torch.nn.Parameter(weight, requires_grad=False))
    module.quant_method = method or UnquantizedEmbeddingMethod()
    module.tp_size = tp_size
    module.org_vocab_size, module.embedding_dim = weight.shape
    return module


_PLANNED_TABLE = "sglang.srt.layers.moe.paged_experts.host_embedding.planned_bytes"


def _embedding_model(tied=False, extra_table=False, **embed_kw):
    """A model with an input table ``embed``, an LM head (tied to ``embed`` or its own) and,
    with ``extra_table``, a second input table (as per-layer input embeddings)."""
    from sglang.srt.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    m = torch.nn.Module()
    m.embed = _embedding_stub(
        VocabParallelEmbedding, torch.randn(1000, 256, device="cuda"), **embed_kw
    )
    m.lm_head = _embedding_stub(ParallelLMHead, torch.randn(1000, 256, device="cuda"))
    if tied:
        m.lm_head.weight = m.embed.weight
    if extra_table:
        m.per_layer = _embedding_stub(
            VocabParallelEmbedding, torch.randn(500, 64, device="cuda")
        )
    return m


def _lookup(module, ids):
    """The layer's own embedding method (the stock one: ``F.embedding`` on its weight)."""
    return module.quant_method.embedding(module, ids)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestHostEmbedding(CustomTestCase):
    def setUp(self):
        """The config of ``_embedding_model``'s token table (vocab 1000, hidden 256, untied), one
        GPU, a fresh model context (no expert host budget) and ample host memory left; a test
        patches only what it is about."""
        from sglang.srt.layers.moe.paged_experts import disk_tier, host_embedding

        config = SimpleNamespace(
            vocab_size=1000,
            hidden_size=256,
            dtype=torch.float32,
            hf_text_config=SimpleNamespace(tie_word_embeddings=False),
        )
        for patcher in (
            patch(
                "sglang.srt.runtime_context.process_model_config", return_value=config
            ),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(tp_size=1),
            ),
            patch.object(disk_tier, "_MODEL", disk_tier.ModelContext()),
            patch.object(host_embedding, "_host_room_bytes", return_value=1 << 40),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_planned_bytes_reserve_only_a_table_that_will_move(self):
        """The reserve is vocab x hidden x dtype; a table tied to the LM head reserves nothing
        (it stays on the GPU), nor does one sharded across GPUs."""
        from sglang.srt.layers.moe.paged_experts import host_embedding

        def config(tied):
            return SimpleNamespace(
                vocab_size=1000,
                hidden_size=64,
                dtype=torch.bfloat16,
                hf_text_config=SimpleNamespace(tie_word_embeddings=tied),
            )

        for tied, tp, expected in (
            (False, 1, 1000 * 64 * 2),
            (True, 1, 0),
            (False, 2, 0),
        ):
            with (
                self.subTest(tied=tied, tp=tp),
                patch(
                    "sglang.srt.runtime_context.process_model_config",
                    return_value=config(tied),
                ),
                patch(
                    "sglang.srt.runtime_context.get_parallel",
                    return_value=SimpleNamespace(tp_size=tp),
                ),
            ):
                self.assertEqual(host_embedding.planned_bytes(), expected)

    def test_only_untied_unquantized_input_tables_move(self):
        """The input table moves: its weight keeps its shape and rows, now in pinned host
        memory, and its VRAM is freed; the LM head stays. A quantized table, a sharded one and
        one tied to the LM head stay. Control: the tied model's table moves once the LM head
        has its own weight."""
        from sglang.srt.layers.moe.paged_experts.host_embedding import (
            move_input_embeddings_to_host,
        )

        m = _embedding_model()
        rows = m.embed.weight.data.clone()
        head = m.lm_head.weight.data_ptr()
        before = torch.cuda.memory_allocated()
        self.assertEqual(move_input_embeddings_to_host(m), ["embed"])
        self.assertLessEqual(
            torch.cuda.memory_allocated(), before - rows.numel() * rows.element_size()
        )
        self.assertEqual(tuple(m.embed.weight.shape), (1000, 256))
        self.assertTrue(m.embed.weight.is_cuda)
        self.assertEqual(m.lm_head.weight.data_ptr(), head)
        ids = torch.tensor([3, 999, 0], device="cuda")
        self.assertTrue(torch.equal(_lookup(m.embed, ids), rows[ids]))
        for kw in (dict(tied=True), dict(tp_size=2)):
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                m = _embedding_model(**kw)
                ptr = m.embed.weight.data_ptr()
                self.assertEqual(move_input_embeddings_to_host(m), [])
                self.assertEqual(m.embed.weight.data_ptr(), ptr)
        # A packed quantizer may register only qweight on the embedding.
        m = _embedding_model(method=object())
        m.embed.qweight = m.embed.weight
        del m.embed.weight
        self.assertEqual(move_input_embeddings_to_host(m), [])
        m = _embedding_model(tied=True)
        m.lm_head.weight = torch.nn.Parameter(
            m.lm_head.weight.data.clone(), requires_grad=False
        )
        self.assertEqual(move_input_embeddings_to_host(m), ["embed"])

    def test_tied_model_that_uses_the_embedding_directly_as_its_head(self):
        """A model can pass its input embedding directly to the logits processor,
        without registering a second parameter that would reveal the tie."""
        from sglang.srt.layers.moe.paged_experts.host_embedding import (
            move_input_embeddings_to_host,
        )
        from sglang.srt.runtime_context import process_model_config

        m = _embedding_model()
        del m.lm_head
        with patch.object(
            process_model_config().hf_text_config, "tie_word_embeddings", True
        ):
            ptr = m.embed.weight.data_ptr()
            self.assertEqual(move_input_embeddings_to_host(m), [])
            self.assertEqual(m.embed.weight.data_ptr(), ptr)

    def test_other_accelerators_keep_their_tables_and_reserve_nothing(self):
        """The device view needs a device address for pinned host pages (CUDA, and ROCm, which
        reports cuda): on another accelerator every table stays and the host budget reserves
        nothing. Control: the same model and config on CUDA move the table and reserve it
        (the tests above)."""
        from sglang.srt.layers.moe.paged_experts import host_embedding

        config = SimpleNamespace(
            vocab_size=1000,
            hidden_size=64,
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(tie_word_embeddings=False),
        )
        m = _embedding_model()
        ptr = m.embed.weight.data_ptr()
        with (
            patch.object(host_embedding, "accelerator_type", return_value="xpu"),
            patch(
                "sglang.srt.runtime_context.process_model_config", return_value=config
            ),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(tp_size=1),
            ),
        ):
            self.assertEqual(host_embedding.planned_bytes(), 0)
            self.assertEqual(host_embedding.move_input_embeddings_to_host(m), [])
        self.assertEqual(m.embed.weight.data_ptr(), ptr)

    def test_tables_stay_when_the_experts_need_their_host_memory(self):
        """When every expert fits in host memory only without the table
        (``ModelContext.embedding_stays``, set by the host budget), every table stays and
        nothing is reserved. Control: the same model and config with the flag unset move
        the table and reserve it."""
        from sglang.srt.layers.moe.paged_experts import disk_tier, host_embedding

        config = SimpleNamespace(
            vocab_size=1000,
            hidden_size=256,
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(tie_word_embeddings=False),
        )
        for stays in (True, False):
            model_ctx = disk_tier.ModelContext()
            model_ctx.embedding_stays = stays
            m = _embedding_model()
            ptr = m.embed.weight.data_ptr()
            with (
                self.subTest(stays=stays),
                patch.object(disk_tier, "_MODEL", model_ctx),
                patch(
                    "sglang.srt.runtime_context.process_model_config",
                    return_value=config,
                ),
                patch(
                    "sglang.srt.runtime_context.get_parallel",
                    return_value=SimpleNamespace(tp_size=1),
                ),
            ):
                self.assertEqual(
                    host_embedding.planned_bytes(), 0 if stays else 1000 * 256 * 2
                )
                moved = host_embedding.move_input_embeddings_to_host(m)
                self.assertEqual(moved, [] if stays else ["embed"])
                self.assertEqual(m.embed.weight.data_ptr() == ptr, stays)

    def test_only_the_token_input_embedding_moves(self):
        """Only the table with the config's vocabulary and hidden size moves: a second input
        table (another shape, possibly read densely) stays, also when the token table is tied
        to the LM head and stays itself. Control: the token table of the same model moves."""
        from sglang.srt.layers.moe.paged_experts.host_embedding import (
            move_input_embeddings_to_host,
        )

        m = _embedding_model(tied=True, extra_table=True)
        ptrs = (m.embed.weight.data_ptr(), m.per_layer.weight.data_ptr())
        self.assertEqual(move_input_embeddings_to_host(m), [])
        self.assertEqual(
            (m.embed.weight.data_ptr(), m.per_layer.weight.data_ptr()), ptrs
        )
        m = _embedding_model(extra_table=True)
        ptr = m.per_layer.weight.data_ptr()
        self.assertEqual(move_input_embeddings_to_host(m), ["embed"])
        self.assertEqual(m.per_layer.weight.data_ptr(), ptr)
        # A table that comes before the token table (e.g. a vision position table) stays too.
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

        m = torch.nn.Module()
        m.pos = _embedding_stub(
            VocabParallelEmbedding, torch.randn(500, 64, device="cuda")
        )
        m.embed = _embedding_model().embed
        ptr = m.pos.weight.data_ptr()
        self.assertEqual(move_input_embeddings_to_host(m), ["embed"])
        self.assertEqual(m.pos.weight.data_ptr(), ptr)

    def test_without_a_budget_the_table_moves_only_into_the_room_left(self):
        """Without an expert host budget (no disk-tier flags) the experts are pinned first, so
        the table moves only if what the host has left holds it, instead of pinning past the
        container's limit. Control: with exactly that much left, it moves."""
        from sglang.srt.layers.moe.paged_experts import host_embedding

        nbytes = 1000 * 256 * 4
        for room, moved in ((nbytes - 1, []), (nbytes, ["embed"])):
            m = _embedding_model()
            ptr = m.embed.weight.data_ptr()
            with (
                self.subTest(room=room),
                patch.object(host_embedding, "_host_room_bytes", return_value=room),
            ):
                self.assertEqual(host_embedding.move_input_embeddings_to_host(m), moved)
            self.assertEqual(m.embed.weight.data_ptr() == ptr, not moved)

    def test_with_a_budget_only_a_reserved_table_moves(self):
        """With an expert host budget the table moves only if the budget reserved it (a config
        read as tied reserves nothing), so the pinned total stays within
        --paged-experts-host-memory-gb. Control: with the reserve, it moves."""
        from sglang.srt.layers.moe.paged_experts import disk_tier, host_embedding

        nbytes = 1000 * 256 * 4
        for reserved, moved in ((0, []), (nbytes - 1, []), (nbytes, ["embed"])):
            model_ctx = disk_tier.ModelContext()
            model_ctx.budget_measured, model_ctx.embedding_reserved = True, reserved
            m = _embedding_model()
            with (
                self.subTest(reserved=reserved),
                patch.object(disk_tier, "_MODEL", model_ctx),
            ):
                self.assertEqual(host_embedding.move_input_embeddings_to_host(m), moved)

    def test_rows_match_the_gpu_table_eagerly_and_captured(self):
        """The moved table gives the same rows as the GPU table, for a prefill-sized lookup and
        for a captured one-token step replayed on new ids, in bf16 and fp32. Negative control:
        a different table does not match."""
        from sglang.srt.layers.moe.paged_experts.host_embedding import host_table

        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                table = torch.randn(1000, 256, device="cuda").to(dtype)
                moved = host_table(table)
                ids = torch.randint(0, 1000, (37,), device="cuda")
                expected = torch.nn.functional.embedding(ids, table)
                lookup = torch.nn.functional.embedding
                self.assertTrue(torch.equal(lookup(ids, moved), expected))
                self.assertFalse(
                    torch.equal(lookup(ids, host_table(table + 1)), expected)
                )
                one = torch.zeros(1, dtype=torch.int64, device="cuda")
                lookup(one, moved)
                graph = torch.cuda.CUDAGraph()
                with _captured(graph):
                    out = lookup(one, moved)
                for token in (5, 999, 0):
                    one.fill_(token)
                    graph.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(out, table[token : token + 1]))

    def test_a_weight_load_after_the_move_writes_the_host_table(self):
        """A weight update after the move (as for RL weight syncs) goes through the weight
        loader into the same pinned memory: the eager lookup and an already captured step
        return the new rows, and no VRAM is allocated for them. Negative control: before the
        load, the lookup returns the old rows."""
        from sglang.srt.layers.moe.paged_experts.host_embedding import (
            move_input_embeddings_to_host,
        )
        from sglang.srt.model_loader.weight_utils import default_weight_loader

        m = _embedding_model()
        move_input_embeddings_to_host(m)
        ptr = m.embed.weight.data_ptr()
        one = torch.tensor([42], device="cuda")
        _lookup(m.embed, one)
        graph = torch.cuda.CUDAGraph()
        with _captured(graph):
            out = _lookup(m.embed, one)
        new = torch.randn(1000, 256)
        graph.replay()
        torch.cuda.synchronize()
        self.assertFalse(torch.equal(out.cpu(), new[42:43]))
        before = torch.cuda.memory_allocated()
        default_weight_loader(m.embed.weight, new)
        torch.cuda.synchronize()
        self.assertEqual(torch.cuda.memory_allocated(), before)
        self.assertEqual(m.embed.weight.data_ptr(), ptr)
        ids = torch.tensor([0, 42, 999], device="cuda")
        self.assertTrue(torch.equal(_lookup(m.embed, ids).cpu(), new[[0, 42, 999]]))
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out.cpu(), new[42:43]))

    def test_a_draft_model_handed_the_table_reads_the_host_copy(self):
        """Speculative decoding hands the target's input table to the draft model
        (``get_embed_and_head`` / ``set_embed_and_head``): after the move the draft gets the
        same pinned table, with no VRAM copy. Control: the draft's lookup equals the target's."""
        from sglang.srt.layers.moe.paged_experts.host_embedding import (
            move_input_embeddings_to_host,
        )

        target = _embedding_model()
        move_input_embeddings_to_host(target)
        draft = _embedding_model()
        before = torch.cuda.memory_allocated()
        del draft.embed.weight
        draft.embed.weight = target.embed.weight
        self.assertLessEqual(torch.cuda.memory_allocated(), before)
        ids = torch.tensor([1, 2, 998], device="cuda")
        self.assertTrue(
            torch.equal(_lookup(draft.embed, ids), _lookup(target.embed, ids))
        )
        self.assertEqual(draft.embed.weight.data_ptr(), target.embed.weight.data_ptr())

    def test_a_table_that_cannot_be_pinned_stays_on_the_gpu(self):
        """If pinning fails (the host is at its limit), the table stays where it is and the
        server starts. Control: the same model moves its table when pinning works."""
        from sglang.srt.layers.moe.paged_experts import host_embedding

        m = _embedding_model()
        ptr = m.embed.weight.data_ptr()
        with patch.object(
            host_embedding,
            "_pin_until_freed",
            side_effect=RuntimeError("cudaHostRegister failed"),
        ):
            self.assertEqual(host_embedding.move_input_embeddings_to_host(m), [])
        self.assertEqual(m.embed.weight.data_ptr(), ptr)
        m = _embedding_model()
        self.assertEqual(host_embedding.move_input_embeddings_to_host(m), ["embed"])


class TestHostEmbeddingBudget(CustomTestCase):
    """The input embedding's share of the experts' host budget (disk-tier flags)."""

    def test_embedding_reserve_leaves_enough_expert_rows_for_a_wave(self):
        """Two layers need four bytes for two one-byte slots each. The table can
        use only the fifth byte, even if its planned size exceeds the budget."""
        for budget, table, reserved in ((4, 1, 0), (4, 9, 0), (5, 1, 1)):
            ctx = disk_tier.ModelContext()
            with (
                self.subTest(budget=budget, table=table),
                patch.object(disk_tier, "_MODEL", ctx),
                patch(_PLANNED_TABLE, return_value=table),
                patch(
                    "sglang.srt.runtime_context.get_exec",
                    return_value=SimpleNamespace(
                        moe=SimpleNamespace(
                            paged_experts_host_memory_gb=budget / (1 << 30)
                        )
                    ),
                ),
                patch(
                    "sglang.srt.runtime_context.process_model_config",
                    return_value=SimpleNamespace(num_hidden_layers=2),
                ),
                patch.object(disk_tier.platform, "machine", return_value="x86_64"),
                patch.object(disk_tier, "_check_replayable"),
            ):
                layout = {"w": ((1,), torch.uint8)}
                self.assertEqual(disk_tier.host_rows(layout, 6, 2, True, 0), 2)
                self.assertEqual(ctx.embedding_reserved, reserved)
                self.assertEqual(ctx.budget_bytes, budget - reserved)

    def test_unset_budget_pins_every_expert_that_fits(self):
        """Unset, every expert is pinned while they fit what is available (as without the
        disk tier), and only experts that would not fit go to disk, with the reserve kept;
        set, the flag is the budget even when more is available (the control). The input
        embedding's table comes out of the budget, but when every expert fits only without
        it, it stays on the GPU instead of sending experts to disk (controls: experts that
        fit with the table, and experts that do not fit either way, keep reserving it)."""
        from sglang.srt.mem_cache import host_memory
        from sglang.srt.mem_cache.pool_host import base

        reserve = base.HICACHE_HOST_MEMORY_RESERVE_BYTES
        memory = SimpleNamespace(available=512 << 30, total=1024 << 30)
        table = 1 << 30  # a pinned input embedding comes out of the same budget
        for gb, need, planned, expected, stays in (
            (None, 30 << 30, 0, None, False),  # fits the 30 GiB available: no budget
            (None, (30 << 30) + 1, 0, (30 << 30) - reserve, False),
            (4, 1 << 30, 0, 4 << 30, False),  # the flag, though everything fits
            (None, 30 << 30, table, None, True),  # fits only without the table
            (None, 29 << 30, table, None, False),  # fits with the table
            (None, (30 << 30) + 1, table, (29 << 30) - reserve, False),  # disk anyway
            (4, 4 << 30, table, 4 << 30, True),  # the flag: fits only without the table
            (4, 1 << 30, table, 3 << 30, False),
            (4, (4 << 30) + 1, table, 3 << 30, False),
        ):
            exec_ctx = SimpleNamespace(
                moe=SimpleNamespace(paged_experts_host_memory_gb=gb)
            )
            with (
                self.subTest(gb=gb, need=need, planned=planned),
                patch.object(disk_tier, "_MODEL", disk_tier.ModelContext()),
                patch(_PLANNED_TABLE, return_value=planned),
                patch("sglang.srt.runtime_context.get_exec", return_value=exec_ctx),
                patch.object(host_memory.psutil, "virtual_memory", return_value=memory),
                patch.object(
                    host_memory, "_cgroup_memory_headroom", return_value=30 << 30
                ),
            ):
                self.assertEqual(disk_tier.host_memory_budget_bytes(need), expected)
                self.assertEqual(disk_tier.current_model().embedding_stays, stays)
                self.assertEqual(
                    disk_tier.current_model().embedding_reserved,
                    0 if stays else planned,
                )

    def test_a_larger_later_layer_takes_back_the_embedding_reserve(self):
        """When the experts' pinned total ends past what was judged to fit, but within it plus
        the input embedding's reserve, the reserve goes back to the experts (the table stays
        on the GPU) instead of the start failing. Control: a reserve too small to cover it
        still fails with the flag to set."""
        small, large = (
            {"w": ((H, H), torch.float32)},
            {"w": ((4 * H, H), torch.float32)},
        )
        layer_bytes = E * H * H * 4
        for reserve, fails in ((3 * layer_bytes, False), (2 * layer_bytes, True)):
            model = disk_tier.ModelContext()
            model.budget_measured, model.fits_bytes = True, 2 * layer_bytes
            model.embedding_reserved = reserve
            with (
                self.subTest(reserve=reserve),
                patch.object(disk_tier, "_MODEL", model),
                patch(
                    "sglang.srt.runtime_context.process_model_config",
                    return_value=SimpleNamespace(num_hidden_layers=2),
                ),
            ):
                self.assertEqual(disk_tier.host_rows(small, E, K, True, 0), E)
                if fails:
                    with self.assertRaisesRegex(
                        RuntimeError, "--paged-experts-host-memory-gb"
                    ):
                        disk_tier.host_rows(large, E, K, True, 1)
                    self.assertFalse(model.embedding_stays)
                else:
                    self.assertEqual(disk_tier.host_rows(large, E, K, True, 1), E)
                    self.assertTrue(model.embedding_stays)
                    self.assertEqual(model.embedding_reserved, 0)


if __name__ == "__main__":
    unittest.main()
