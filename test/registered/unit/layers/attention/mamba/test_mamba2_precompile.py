"""Unit tests for the Mamba2 prefill precompile sweep layouts (no GPU).

The sweep in ``mamba2_precompile`` only removes live-traffic compiles
(issue #51628) if its batch layouts reach every Triton specialization the
prefill kernels can see.
These tests check that coverage on the layouts alone.
They also check which conv caches need their own causal conv1d compiles,
which runners and models the shared Mamba2 precompile covers, that startup
runs it from the kernel warmup and not after loading, what it passes to the
sweeps, and that Nano VL encoder-only workers skip it.
"""

import itertools
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import torch
from torch import nn

from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
    Mamba2AttnBackend,
)
from sglang.srt.layers.attention.mamba import causal_conv1d
from sglang.srt.layers.attention.mamba import mamba as mamba_layer
from sglang.srt.layers.attention.mamba import mamba2_precompile
from sglang.srt.layers.attention.mamba.mamba import MambaMixer2
from sglang.srt.layers.attention.mamba.mamba2_precompile import (
    Mamba2PrefillDims,
    Mamba2PrefillParams,
    _mamba2_mixer_layer_ids,
    _mamba2_precompile_plan,
    _run_prefill_conv,
    _tracked_requests,
    conv_cache_needs_own_compile,
    prefill_layouts,
)
from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.model_runner_components import (
    cuda_graph_setup,
    load_model_utils,
)
from sglang.srt.model_executor.runner import base_runner, eager_runner
from sglang.srt.model_executor.runner.base_runner import BaseRunner
from sglang.srt.models import falcon_h1, granitemoehybrid
from sglang.srt.models import mamba2 as mamba2_model
from sglang.srt.models import nemotron_h
from sglang.srt.models.falcon_h1 import (
    FalconH1ForCausalLM,
    FalconH1HybridAttentionDecoderLayer,
)
from sglang.srt.models.granitemoehybrid import (
    GraniteMoeHybridForCausalLM,
    GraniteMoeHybridMambaDecoderLayer,
)
from sglang.srt.models.mamba2 import Mamba2DecoderLayer, Mamba2ForCausalLM
from sglang.srt.models.nano_nemotron_vl import NemotronH_Nano_VL_V2
from sglang.srt.models.nemotron_h import (
    NemotronHForCausalLM,
    NemotronHMambaDecoderLayer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

CHUNK_SIZE = 256


def _int_class(value: int) -> str:
    # The integer classes Triton specializes kernel arguments on.
    if value == 1:
        return "one"
    return "div16" if value % 16 == 0 else "other"


def _covered_triples(layouts) -> set:
    # (logical chunks, chunks, tokens) integer classes the layouts produce.
    covered = set()
    for seq_lens in layouts:
        num_tokens = sum(seq_lens)
        num_chunks = -(-num_tokens // CHUNK_SIZE)
        ends = itertools.accumulate(seq_lens[:-1])
        num_logical = num_chunks + sum(end % CHUNK_SIZE != 0 for end in ends)
        covered.add(
            (
                _int_class(num_logical),
                _int_class(num_chunks),
                _int_class(num_tokens),
            )
        )
    return covered


def _reachable_triples(max_tokens: int) -> set:
    # Every (logical chunks, chunks, tokens) class triple a batch of at most
    # max_tokens tokens can produce. Each request boundary off the chunk grid
    # adds one logical chunk, so any count between the two ends is reachable.
    # Past 33 extra logical chunks no new class shows up, so the range stops.
    reachable = set()
    for num_tokens in range(1, max_tokens + 1):
        num_chunks = -(-num_tokens // CHUNK_SIZE)
        off_grid = num_tokens - 1 - (num_tokens - 1) // CHUNK_SIZE
        for num_logical in range(num_chunks, num_chunks + min(off_grid, 33) + 1):
            reachable.add(
                (
                    _int_class(num_logical),
                    _int_class(num_chunks),
                    _int_class(num_tokens),
                )
            )
    return reachable


class TestPrefillLayouts(CustomTestCase):
    def test_cover_integer_classes(self):
        token_classes, chunk_classes, request_classes = set(), set(), set()
        for seq_lens in prefill_layouts(CHUNK_SIZE):
            num_tokens = sum(seq_lens)
            token_classes.add(_int_class(num_tokens))
            chunk_classes.add(_int_class(-(-num_tokens // CHUNK_SIZE)))
            request_classes.add(_int_class(len(seq_lens)))
        expected = {"one", "div16", "other"}
        self.assertEqual(token_classes, expected)
        self.assertEqual(chunk_classes, expected)
        self.assertEqual(request_classes, expected)

    def test_cover_logical_chunk_counts(self):
        # _state_passing_fwd_kernel takes the token count, the chunk count and,
        # with initial states, the logical chunk count as separate integer
        # arguments, so the sweep must cover combinations of their classes, not
        # just each class on its own.
        covered = _covered_triples(prefill_layouts(CHUNK_SIZE))
        # (logical chunks, chunks, tokens): every combination a batch of up to
        # 16 chunks can produce. The last entry needs 16 requests in a single
        # chunk with a token count that is neither 1 nor a multiple of 16,
        # such as 15 1-token requests and one 2-token request.
        required = {
            ("div16", "div16", "div16"),
            ("div16", "div16", "other"),
            ("div16", "one", "div16"),
            ("div16", "other", "div16"),
            ("div16", "other", "other"),
            ("one", "one", "div16"),
            ("one", "one", "one"),
            ("one", "one", "other"),
            ("other", "div16", "div16"),
            ("other", "div16", "other"),
            ("other", "one", "div16"),
            ("other", "one", "other"),
            ("other", "other", "div16"),
            ("other", "other", "other"),
            ("div16", "one", "other"),
        }
        self.assertLessEqual(required, covered)

    def test_cap_at_max_tokens(self):
        # Under a cap (the chunked prefill size), the sweep stays within it
        # and still reaches every class triple a batch under the cap can have.
        for max_tokens in (1, 17, 300, 2048, 4096):
            with self.subTest(max_tokens=max_tokens):
                layouts = prefill_layouts(CHUNK_SIZE, max_tokens=max_tokens)
                self.assertLessEqual(max(map(sum, layouts)), max_tokens)
                self.assertEqual(
                    _covered_triples(layouts), _reachable_triples(max_tokens)
                )

    def test_exercise_state_tracking(self):
        tracked_counts = {
            len(_tracked_requests(seq_lens=seq_lens, chunk_size=CHUNK_SIZE)[0])
            for seq_lens in prefill_layouts(CHUNK_SIZE)
        }
        self.assertLessEqual({1, 2}, tracked_counts)


class TestTrackedRequests(CustomTestCase):
    def test_start_off_grid(self):
        seq_idx, end_locs = _tracked_requests(
            seq_lens=(100, 300, 50, 512), chunk_size=CHUNK_SIZE
        )
        # Request 1 starts at 100 and covers one full chunk; request 2 is
        # shorter than a chunk; request 3 starts at 450 and covers two chunks.
        self.assertEqual(seq_idx, [1, 3])
        self.assertEqual(end_locs, [100 + 256, 450 + 512])


class TestConvCacheLayout(CustomTestCase):
    # The causal conv1d takes the conv cache strides as constexpr arguments,
    # so only a cache laid out like the sweep's dense dummy shares its binaries.
    SLOTS, DIM, WIDTH = 5, 8, 3

    def test_dense_cache_reuses_sweep(self):
        conv = torch.zeros(self.SLOTS, self.DIM, self.WIDTH, dtype=torch.bfloat16)
        self.assertFalse(conv_cache_needs_own_compile(conv))

    def test_per_layer_view_of_dense_pool_reuses_sweep(self):
        # The default pool: one dense (layers, slots, dim, width) tensor.
        pool = torch.zeros(4, self.SLOTS, self.DIM, self.WIDTH, dtype=torch.bfloat16)
        self.assertFalse(conv_cache_needs_own_compile(pool[2]))

    def test_strided_entry_view_needs_own_compile(self):
        # Unified memory and page-major pools keep each slot's whole state in
        # one entry, so the conv view steps by the entry, not by dim * width.
        entries = torch.zeros(self.SLOTS, 100, dtype=torch.bfloat16)
        conv = entries[:, 40 : 40 + self.DIM * self.WIDTH].unflatten(
            1, (self.DIM, self.WIDTH)
        )
        self.assertTrue(conv_cache_needs_own_compile(conv))

    def test_misaligned_cache_needs_own_compile(self):
        flat = torch.zeros(self.SLOTS * self.DIM * self.WIDTH + 1, dtype=torch.bfloat16)
        conv = flat[1:].view(self.SLOTS, self.DIM, self.WIDTH)
        self.assertTrue(conv_cache_needs_own_compile(conv))


class _Mixer(MambaMixer2):
    # A MambaMixer2 without weights; the precompile only tells mixers apart by type.
    def __init__(self):
        nn.Module.__init__(self)


def _bare_mixer() -> MambaMixer2:
    return _Mixer()


class _Layer(nn.Module):
    def __init__(self, mixer_name: str, **layer_id):
        super().__init__()
        for name, value in layer_id.items():
            setattr(self, name, value)
        setattr(self, mixer_name, _bare_mixer())


class TestMixerLayerIds(CustomTestCase):
    # Decoder layers name their id layer_id or layer_idx and their mixer mixer or mamba.
    def test_pair_each_mixer_with_its_layer_id(self):
        model = nn.ModuleList(
            [
                _Layer("mixer", layer_id=0),
                _Layer("mamba", layer_idx=3),
                nn.Linear(2, 2),
            ]
        )
        # A layer's other children, such as its norm, are not mixers.
        model[0].norm = nn.Linear(2, 2)
        # A mixer under a module without a layer id is not paired with any cache.
        model.append(_Layer("mixer"))
        pairs = list(_mamba2_mixer_layer_ids(model))
        self.assertEqual([layer_id for _, layer_id in pairs], [0, 3])
        self.assertIs(pairs[0][0], model[0].mixer)
        self.assertIs(pairs[1][0], model[1].mamba)


class TestPrecompilePlan(CustomTestCase):
    # The shared precompile runs for every Mamba2 model that states its prefill conv.
    def _plan(self, model, *, disagg_mode="null", max_tokens=8192, is_mamba2=True):
        model_runner = SimpleNamespace(device="cuda", model_config=None, model=model)
        with (
            patch(
                "sglang.srt.configs.hybrid_arch.mamba2_config",
                return_value=object() if is_mamba2 else None,
            ),
            patch(
                "sglang.srt.runtime_context.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode=disagg_mode),
            ),
            patch(
                "sglang.srt.runtime_context.max_prefill_buffer_tokens",
                return_value=max_tokens,
            ),
        ):
            return _mamba2_precompile_plan(model_runner)

    def test_models_state_their_prefill_conv(self):
        self.assertTrue(NemotronHForCausalLM.mamba2_prefill_triton_conv)
        self.assertTrue(GraniteMoeHybridForCausalLM.mamba2_prefill_triton_conv)
        self.assertTrue(Mamba2ForCausalLM.mamba2_prefill_triton_conv)
        self.assertFalse(FalconH1ForCausalLM.mamba2_prefill_triton_conv)

    def test_falcon_h1_sweeps_the_conv_wrapper(self):
        model = SimpleNamespace(mamba2_prefill_triton_conv=False)
        self.assertEqual(self._plan(model), (False, 8192))

    def test_no_prefill_limit(self):
        model = SimpleNamespace(mamba2_prefill_triton_conv=True)
        self.assertEqual(self._plan(model, max_tokens=0), (True, None))

    def test_pd_decode_worker_skips(self):
        model = SimpleNamespace(mamba2_prefill_triton_conv=True)
        self.assertIsNone(self._plan(model, disagg_mode="decode"))

    def test_model_without_a_declaration_skips(self):
        self.assertIsNone(self._plan(SimpleNamespace()))

    def test_non_mamba2_model_skips(self):
        model = SimpleNamespace(mamba2_prefill_triton_conv=True)
        self.assertIsNone(self._plan(model, is_mamba2=False))

    def test_nano_vl_encoder_only_worker_skips(self):
        declaration = NemotronH_Nano_VL_V2.mamba2_prefill_triton_conv.fget
        nano_vl = SimpleNamespace(
            config=SimpleNamespace(encoder_only=True),
            language_model=SimpleNamespace(mamba2_prefill_triton_conv=True),
        )
        model = SimpleNamespace(mamba2_prefill_triton_conv=declaration(nano_vl))
        self.assertIsNone(self._plan(model))
        nano_vl.config.encoder_only = False
        model = SimpleNamespace(mamba2_prefill_triton_conv=declaration(nano_vl))
        self.assertEqual(self._plan(model), (True, 8192))


# Small per-rank sizes: intermediate 4 plus B and C of 2 each make conv_dim 8.
_DIMS = Mamba2PrefillDims(
    num_heads=2,
    head_dim=2,
    n_groups=1,
    state_size=2,
    intermediate_size=4,
    conv_dim=8,
    conv_kernel=4,
    chunk_size=CHUNK_SIZE,
    dtype=torch.float32,
    conv_state_dtype=torch.float32,
    ssm_state_dtype=torch.float32,
)
_PARAMS = Mamba2PrefillParams(
    A=torch.zeros(2),
    D=torch.zeros(2),
    dt_bias=torch.zeros(2),
    conv_weight=torch.zeros(8, 4),
    conv_bias=None,
    activation="silu",
)
_SLOTS = 6
_MAX_TOKENS = 64


def _dense_cache():
    return torch.zeros(_SLOTS, _DIMS.conv_dim, _DIMS.conv_kernel - 1)


def _strided_cache():
    # One entry per slot holding more than the conv state, as in unified memory pools.
    entries = torch.zeros(_SLOTS, 40)
    conv_size = _DIMS.conv_dim * (_DIMS.conv_kernel - 1)
    return entries[:, 8 : 8 + conv_size].unflatten(
        1, (_DIMS.conv_dim, _DIMS.conv_kernel - 1)
    )


def _model(model_cls, layers) -> nn.Module:
    # The hooks read only the model's declaration and its decoder layers.
    model = nn.Module()
    model.layers = layers
    model.mamba2_prefill_triton_conv = model_cls.mamba2_prefill_triton_conv
    return model


def _mamba2_backend(**attrs):
    backend = MagicMock(spec=Mamba2AttnBackend)
    for name, value in attrs.items():
        setattr(backend, name, value)
    return backend


def _hybrid_backend(linear_attn_backend):
    backend = MagicMock(spec=HybridLinearAttnBackend)
    backend.linear_attn_backend = linear_attn_backend
    return backend


class _Lifecycle:
    """Calls the startup entry points in serving order on CPU and records the sweeps.

    The after-loading hook is ``ModelRunner.maybe_precompile_model_kernels_after_loading``.
    The kernel warmup is ``BaseRunner._warmup``, which runs once the state pool exists.
    The prefill sweep is recorded, and the pool conv runs for real on a fake kernel that marks the slots it writes.
    """

    def __init__(self, model, caches, *, disagg_mode="null", pool_is_mamba2=True):
        self.model = model
        self.caches = caches
        self.disagg_mode = disagg_mode
        self.pool_is_mamba2 = pool_is_mamba2
        self.events = []
        self.conv_caches = []

    def _sweep_prefill(self, *, dims, params, use_triton_causal_conv, max_tokens):
        self.events.append("prefill")
        return 1

    def _conv_kernel(self, x, weight, bias, *, conv_states, cache_indices, **kwargs):
        self.events.append("conv")
        self.conv_caches.append(conv_states)
        conv_states[cache_indices] += 1
        return x

    def _state_layer_cache(self, layer_id):
        return SimpleNamespace(conv=[self.caches[layer_id]])

    def run(self, warmups=1):
        mamba_backend = _mamba2_backend(state_layer_cache=self._state_layer_cache)
        attn_backend = _hybrid_backend(mamba_backend)
        model_runner = SimpleNamespace(
            device="cuda",
            model=self.model,
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(mamba_chunk_size=CHUNK_SIZE)
            ),
            attn_backend=attn_backend,
        )
        runner = SimpleNamespace(
            model_runner=model_runner,
            _pre_initialize_flashinfer_allreduce_workspace=lambda: None,
            _pre_initialize_fi_a2a_workspace=lambda: None,
            _pre_initialize_dcp_push_combine=lambda: None,
            _pre_initialize_pcie_ipc_workspace=lambda: None,
            _prepare_capture_state=lambda: None,
            _finalize_symm_workspaces=lambda: None,
            _warmup_vision_encoder=lambda: None,
        )
        mamba2 = SimpleNamespace(mamba2_cache_params=None)
        with (
            patch.object(
                mamba2_precompile.torch.cuda, "is_available", return_value=True
            ),
            patch.object(
                mamba2_precompile,
                "_mixer_prefill_inputs",
                return_value=(_DIMS, _PARAMS),
            ),
            patch.object(
                mamba2_precompile, "sweep_mamba2_prefill", self._sweep_prefill
            ),
            patch.object(
                mamba_layer, "causal_conv1d_fn_triton", self._conv_kernel, create=True
            ),
            patch("sglang.srt.configs.hybrid_arch.mamba2_config", return_value=mamba2),
            patch(
                "sglang.srt.runtime_context.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode=self.disagg_mode),
            ),
            patch(
                "sglang.srt.runtime_context.max_prefill_buffer_tokens",
                return_value=_MAX_TOKENS,
            ),
            patch(
                "sglang.srt.runtime_context.get_memory",
                return_value=SimpleNamespace(enable_page_major_kv_layout=False),
            ),
            patch.object(load_model_utils, "current_platform", MagicMock()),
            patch.object(
                base_runner,
                "mamba2_config",
                return_value=mamba2 if self.pool_is_mamba2 else None,
            ),
            patch.object(base_runner, "hybrid_gdn_config", return_value=None),
            patch.object(base_runner, "attach_flashinfer_managed_autotune_cache"),
            patch.object(base_runner, "prepare_megakernel"),
            patch.object(
                base_runner, "should_run_flashinfer_tuning_pass", return_value=False
            ),
            patch.object(mamba2_precompile.torch.cuda, "synchronize"),
            patch.object(mamba2_precompile.torch.cuda, "empty_cache"),
        ):
            ModelRunner.maybe_precompile_model_kernels_after_loading(model_runner)
            for _ in range(warmups):
                self.events.append("warmup")
                # Elastic EP recapture resets this guard and reruns the warmup.
                model_runner._kernel_warmed_up = False
                BaseRunner._warmup(runner)
        return self


def _touched_slots(cache) -> list[int]:
    return [slot for slot in range(cache.size(0)) if cache[slot].any()]


def _granite(*layer_idxs):
    # Granite decoder layers name their id layer_idx and their mixer mamba.
    layers = nn.ModuleList(_Layer("mamba", layer_idx=idx) for idx in layer_idxs)
    return _model(GraniteMoeHybridForCausalLM, layers)


def _nemotron_h(*layer_ids):
    layers = nn.ModuleList(_Layer("mixer", layer_id=idx) for idx in layer_ids)
    return _model(NemotronHForCausalLM, layers)


class TestStartupPrecompile(CustomTestCase):
    # The shared precompile runs from the kernel warmup, not from model-specific hooks.
    def _num_conv_runs(self):
        # The pool sweep runs each layout under the cap with and without initial states.
        return 2 * len(prefill_layouts(CHUNK_SIZE, max_tokens=_MAX_TOKENS))

    def test_sweeps_run_in_the_warmup_not_after_loading(self):
        # Nothing runs before the warmup marker, so the after-loading hook stays empty.
        caches = {0: _strided_cache()}
        run = _Lifecycle(_granite(0), caches).run()
        self.assertEqual(
            run.events, ["warmup", "prefill"] + ["conv"] * self._num_conv_runs()
        )

    def test_rerun_warmup_does_not_sweep_again(self):
        caches = {0: _strided_cache()}
        run = _Lifecycle(_granite(0), caches).run(warmups=2)
        self.assertEqual(
            run.events,
            ["warmup", "prefill"] + ["conv"] * self._num_conv_runs() + ["warmup"],
        )

    def test_granite_layer_idx_picks_its_serving_cache(self):
        # Layer 3 reads the strided cache; caches 0 and 2 belong to no Mamba2 layer.
        caches = {
            0: _strided_cache(),
            1: _dense_cache(),
            2: _strided_cache(),
            3: _strided_cache(),
        }
        _Lifecycle(_granite(1, 3), caches).run()
        self.assertEqual(_touched_slots(caches[3]), [0])
        for layer_id in (0, 1, 2):
            self.assertEqual(_touched_slots(caches[layer_id]), [], layer_id)

    def test_dense_cache_gets_no_conv_work(self):
        caches = {0: _dense_cache(), 1: _dense_cache()}
        run = _Lifecycle(_granite(0, 1), caches).run()
        self.assertEqual(run.events, ["warmup", "prefill"])

    def test_strided_cache_writes_only_reserved_slot_0(self):
        caches = {0: _strided_cache()}
        run = _Lifecycle(_granite(0), caches).run()
        self.assertEqual(_touched_slots(caches[0]), [0])
        # The other slots stay zero in their whole entry, outside the conv view too.
        entries = caches[0]._base
        self.assertEqual(int(entries[1:].count_nonzero()), 0)
        self.assertTrue(all(cache is caches[0] for cache in run.conv_caches))

    def test_pd_decode_worker_skips_both_sweeps(self):
        caches = {0: _strided_cache()}
        run = _Lifecycle(_granite(0), caches, disagg_mode="decode").run()
        self.assertEqual(run.events, ["warmup"])
        self.assertEqual(_touched_slots(caches[0]), [])

    def test_nano_vl_encoder_only_worker_skips_both_sweeps(self):
        caches = {0: _strided_cache()}
        # Nano VL serves a NemotronH language model and forwards its declaration.
        model = _nemotron_h(0)
        nano_vl = SimpleNamespace(
            config=SimpleNamespace(encoder_only=True),
            language_model=SimpleNamespace(
                mamba2_prefill_triton_conv=model.mamba2_prefill_triton_conv
            ),
        )
        declaration = NemotronH_Nano_VL_V2.mamba2_prefill_triton_conv.fget
        model.mamba2_prefill_triton_conv = declaration(nano_vl)
        run = _Lifecycle(model, caches).run()
        self.assertEqual(run.events, ["warmup"])
        nano_vl.config.encoder_only = False
        model.mamba2_prefill_triton_conv = declaration(nano_vl)
        run = _Lifecycle(model, caches).run()
        self.assertEqual(
            run.events, ["warmup", "prefill"] + ["conv"] * self._num_conv_runs()
        )

    def test_non_mamba2_pool_skips_both_sweeps(self):
        caches = {0: _strided_cache()}
        run = _Lifecycle(_granite(0), caches, pool_is_mamba2=False).run()
        self.assertEqual(run.events, ["warmup"])

    def test_nemotron_h_gets_one_shared_sweep(self):
        # NemotronH used to sweep from its own hooks; now only the shared path runs.
        for hook in (
            "precompile_kernels_after_loading",
            "prepare_before_cuda_graph_capture",
        ):
            self.assertFalse(hasattr(NemotronHForCausalLM, hook), hook)
            self.assertFalse(hasattr(NemotronH_Nano_VL_V2, hook), hook)
        caches = {0: _strided_cache(), 2: _strided_cache()}
        run = _Lifecycle(_nemotron_h(0, 2), caches).run()
        self.assertEqual(
            run.events, ["warmup", "prefill"] + ["conv"] * self._num_conv_runs()
        )


class TestConvWrapperDispatch(CustomTestCase):
    # Falcon-H1 states the causal_conv1d_fn wrapper for prefill.
    # With the mixer's strided input and seq_lens_cpu, the wrapper runs Triton even where the compiled conv exists.
    def test_sweep_args_reach_triton_through_the_wrapper(self):
        triton_conv = MagicMock(side_effect=lambda x, *args, **kwargs: x)
        compiled_conv = MagicMock()
        seq_lens = (3, 5)
        query_start_loc = torch.tensor([0, 3, 8], dtype=torch.int32)
        with (
            patch.object(causal_conv1d, "_HAS_CONV1D_KERNEL", True),
            patch.object(causal_conv1d, "_causal_conv1d_fn_triton", triton_conv),
            patch.object(
                causal_conv1d, "causal_conv1d_fwd", compiled_conv, create=True
            ),
            patch.object(
                mamba_layer,
                "causal_conv1d_fn",
                causal_conv1d.causal_conv1d_fn,
                create=True,
            ),
        ):
            _run_prefill_conv(
                dims=_DIMS,
                params=_PARAMS,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                cache_indices=torch.tensor([1, 2], dtype=torch.int32),
                has_initial_states=torch.zeros(2, dtype=torch.bool),
                use_triton_causal_conv=False,
            )
        triton_conv.assert_called_once()
        compiled_conv.assert_not_called()


class TestHookArguments(CustomTestCase):
    # The hook passes the serving configuration to both sweeps.
    # The sweeps themselves are stubbed; the layout and conv tests above cover them.
    def setUp(self):
        self.cache_params = object()
        self.page_major = False

    def _runner(self, model, *, device="cuda", attn_backend=None, chunk_size=None):
        text_config = SimpleNamespace()
        if chunk_size is not None:
            text_config.mamba_chunk_size = chunk_size
        return SimpleNamespace(
            device=device,
            model=model,
            model_config=SimpleNamespace(hf_text_config=text_config),
            attn_backend=attn_backend,
        )

    def _config(self):
        return (
            patch(
                "sglang.srt.configs.hybrid_arch.mamba2_config",
                return_value=SimpleNamespace(mamba2_cache_params=self.cache_params),
            ),
            patch(
                "sglang.srt.runtime_context.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch(
                "sglang.srt.runtime_context.max_prefill_buffer_tokens",
                return_value=4096,
            ),
            patch(
                "sglang.srt.runtime_context.get_memory",
                return_value=SimpleNamespace(
                    enable_page_major_kv_layout=self.page_major
                ),
            ),
        )

    def _eager(self, model_runner, prefill_sweep, conv_sweep=None, cuda=None):
        cuda = cuda or MagicMock()
        conv_sweep = conv_sweep or MagicMock(return_value=0)
        with ExitStack() as stack:
            for patcher in (
                *self._config(),
                patch.object(
                    mamba2_precompile,
                    "precompile_mamba2_prefill_kernels",
                    prefill_sweep,
                ),
                patch.object(
                    mamba2_precompile,
                    "precompile_mamba2_prefill_conv_for_cache",
                    conv_sweep,
                ),
                patch.object(
                    mamba2_precompile.torch.cuda, "synchronize", cuda.synchronize
                ),
                patch.object(
                    mamba2_precompile.torch.cuda, "empty_cache", cuda.empty_cache
                ),
            ):
                stack.enter_context(patcher)
            runs = mamba2_precompile.precompile_mamba2_prefill_for_serving(model_runner)
        return runs, cuda

    def test_passes_the_serving_config(self):
        model = SimpleNamespace(mamba2_prefill_triton_conv=False)
        prefill_sweep = MagicMock(return_value=3)
        conv_sweep = MagicMock(return_value=5)
        # One parent records the sweeps and the cleanup in call order.
        calls = MagicMock()
        calls.attach_mock(prefill_sweep, "prefill")
        calls.attach_mock(conv_sweep, "conv")
        runs, _ = self._eager(
            self._runner(model, chunk_size=CHUNK_SIZE),
            prefill_sweep,
            conv_sweep,
            cuda=calls,
        )
        self.assertEqual(runs, 8)
        prefill_sweep.assert_called_once_with(
            model,
            chunk_size=CHUNK_SIZE,
            cache_params=self.cache_params,
            use_triton_causal_conv=False,
            max_tokens=4096,
        )
        conv_sweep.assert_called_once_with(
            [], chunk_size=CHUNK_SIZE, cache_params=self.cache_params, max_tokens=4096
        )
        # Both sweeps run before the dummy batches are released.
        self.assertEqual(
            [name for name, _, _ in calls.mock_calls if "__" not in name],
            ["prefill", "conv", "synchronize", "empty_cache"],
        )

    def test_page_major_layout_sweeps_the_triton_conv(self):
        self.page_major = True
        model = SimpleNamespace(mamba2_prefill_triton_conv=False)
        sweep = MagicMock(return_value=1)
        self._eager(self._runner(model), sweep)
        self.assertIs(sweep.call_args.kwargs["use_triton_causal_conv"], True)

    def test_chunk_size_defaults_to_64(self):
        model = SimpleNamespace(mamba2_prefill_triton_conv=True)
        sweep = MagicMock(return_value=1)
        self._eager(self._runner(model), sweep)
        self.assertEqual(sweep.call_args.kwargs["chunk_size"], 64)

    def test_model_declaring_triton_sweeps_the_triton_conv(self):
        model = SimpleNamespace(mamba2_prefill_triton_conv=True)
        sweep = MagicMock(return_value=1)
        self._eager(self._runner(model), sweep)
        self.assertIs(sweep.call_args.kwargs["use_triton_causal_conv"], True)

    def test_conv_runs_alone_get_the_cleanup(self):
        model = SimpleNamespace(mamba2_prefill_triton_conv=True)
        runs, cuda = self._eager(
            self._runner(model), MagicMock(return_value=0), MagicMock(return_value=2)
        )
        self.assertEqual(runs, 2)
        self.assertEqual(
            [name for name, _, _ in cuda.mock_calls], ["synchronize", "empty_cache"]
        )

    def test_second_call_on_the_same_runner_does_nothing(self):
        # Zero work still completes the precompile, so the rerun skips too.
        model = SimpleNamespace(mamba2_prefill_triton_conv=True)
        for work in (0, 3):
            with self.subTest(work=work):
                model_runner = self._runner(model)
                prefill_sweep = MagicMock(return_value=work)
                conv_sweep = MagicMock(return_value=work)
                first, _ = self._eager(model_runner, prefill_sweep, conv_sweep)
                second, _ = self._eager(model_runner, prefill_sweep, conv_sweep)
                self.assertEqual((first, second), (2 * work, 0))
                prefill_sweep.assert_called_once()
                conv_sweep.assert_called_once()

    def test_any_failure_leaves_the_runner_unmarked(self):
        # A failed sweep or cleanup must not mark the runner, so a retry sweeps again.
        model = SimpleNamespace(mamba2_prefill_triton_conv=True)
        for failing in ("prefill", "conv", "synchronize", "empty_cache"):
            with self.subTest(failing=failing):
                model_runner = self._runner(model)
                prefill_sweep = MagicMock(return_value=1)
                conv_sweep = MagicMock(return_value=1)
                cuda = MagicMock()
                error = RuntimeError("device lost")
                {
                    "prefill": prefill_sweep,
                    "conv": conv_sweep,
                    "synchronize": cuda.synchronize,
                    "empty_cache": cuda.empty_cache,
                }[failing].side_effect = error
                with self.assertRaisesRegex(RuntimeError, "device lost"):
                    self._eager(model_runner, prefill_sweep, conv_sweep, cuda=cuda)
                retry_sweep = MagicMock(return_value=1)
                runs, _ = self._eager(model_runner, retry_sweep)
                self.assertEqual(runs, 1)
                retry_sweep.assert_called_once()

    def test_no_runs_skip_the_cleanup(self):
        model = SimpleNamespace(mamba2_prefill_triton_conv=True)
        runs, cuda = self._eager(self._runner(model), MagicMock(return_value=0))
        self.assertEqual(runs, 0)
        self.assertEqual(cuda.mock_calls, [])

    def test_sweep_failure_stops_startup(self):
        model = SimpleNamespace(mamba2_prefill_triton_conv=True)
        failing = MagicMock(side_effect=RuntimeError("compile failed"))
        with self.assertRaisesRegex(RuntimeError, "compile failed"):
            self._eager(self._runner(model), failing)
        with self.assertRaisesRegex(RuntimeError, "compile failed"):
            self._eager(self._runner(model), MagicMock(return_value=1), failing)

    def test_non_cuda_runner_skips(self):
        model = SimpleNamespace(mamba2_prefill_triton_conv=True)
        prefill_sweep = MagicMock(return_value=1)
        conv_sweep = MagicMock(return_value=1)
        runs, _ = self._eager(
            self._runner(model, device="cpu"), prefill_sweep, conv_sweep
        )
        self.assertEqual(runs, 0)
        prefill_sweep.assert_not_called()
        conv_sweep.assert_not_called()

    def test_logs_start_and_both_counts(self):
        model = SimpleNamespace(mamba2_prefill_triton_conv=True)
        with self.assertLogs(mamba2_precompile.logger.name, level="INFO") as logs:
            self._eager(
                self._runner(model),
                MagicMock(return_value=2),
                MagicMock(return_value=4),
            )
        messages = [record.getMessage() for record in logs.records]
        self.assertEqual(len(messages), 2)
        self.assertIn("Precompiling Mamba2 prefill kernels", messages[0])
        self.assertIn("(2 prefill runs, 4 conv runs", messages[1])

    def test_dense_pool_logs_zero_conv_runs(self):
        # A dense pool reuses the prefill sweep's conv binaries; the log says so.
        model = SimpleNamespace(mamba2_prefill_triton_conv=True)
        with self.assertLogs(mamba2_precompile.logger.name, level="INFO") as logs:
            self._eager(self._runner(model), MagicMock(return_value=2))
        messages = [record.getMessage() for record in logs.records]
        self.assertEqual(len(messages), 2)
        self.assertIn("(2 prefill runs, 0 conv runs", messages[1])

    def test_cleanup_failure_stops_startup(self):
        model = SimpleNamespace(mamba2_prefill_triton_conv=True)
        for failing in ("synchronize", "empty_cache"):
            cuda = MagicMock()
            getattr(cuda, failing).side_effect = RuntimeError("device lost")
            with (
                self.subTest(failing=failing),
                patch.object(mamba2_precompile.logger, "info") as info,
                self.assertRaisesRegex(RuntimeError, "device lost"),
            ):
                self._eager(self._runner(model), MagicMock(return_value=1), cuda=cuda)
            # Only the start message; no completion is reported.
            self.assertEqual(info.call_count, 1)

    def test_backend_serves_with_the_shared_chunk_size(self):
        chunk_size = Mamba2AttnBackend.mamba_chunk_size.fget
        backend = SimpleNamespace(
            _mamba_chunk_size=None,
            _model_runner=self._runner(None, chunk_size=CHUNK_SIZE),
        )
        self.assertEqual(chunk_size(backend), CHUNK_SIZE)
        backend._model_runner = self._runner(None)
        # The first lookup is cached.
        self.assertEqual(chunk_size(backend), CHUNK_SIZE)
        backend._mamba_chunk_size = None
        self.assertEqual(chunk_size(backend), 64)


class TestCaptureOrder(CustomTestCase):
    # Graph setup builds the eager runner, whose constructor warms up, before any capture.
    def _capture(self, prefill_runner):
        events = []
        model_runner = SimpleNamespace(
            device="cpu",
            server_args=None,
            spec_algorithm=SimpleNamespace(
                is_speculative=lambda: False, is_none=lambda: True
            ),
            max_running_requests=4,
            max_total_num_tokens=16,
            model_config=SimpleNamespace(is_encoder_decoder=False),
            is_draft_worker=False,
            maybe_init_uocr_greedy_graph=lambda: None,
        )

        def base_init(runner, model_runner):
            runner.model_runner = model_runner

        def capture_prefill_graph(*, model_runner, eager_runner):
            events.append("prefill capture")
            return SimpleNamespace(runner=prefill_runner or eager_runner)

        def capture_decode_graph(*, model_runner, prefill_runner):
            events.append("decode capture")
            return SimpleNamespace(runner=None)

        with (
            patch.object(BaseRunner, "__init__", base_init),
            patch.object(
                eager_runner.EagerRunner,
                "warmup",
                lambda runner: events.append("warmup"),
            ),
            patch.object(
                eager_runner.DllmConfig, "from_server_args", return_value=None
            ),
            patch.object(eager_runner, "get_eager_max_batch_size", lambda bs: bs),
            patch.object(eager_runner, "max_prefill_buffer_tokens", return_value=16),
            patch.object(eager_runner, "require_mlp_sync", return_value=False),
            patch.object(eager_runner, "build_eager_registry"),
            patch.object(
                eager_runner,
                "get_exec",
                return_value=SimpleNamespace(
                    mamba=SimpleNamespace(enable_mamba_extra_buffer=False)
                ),
            ),
            patch.object(cuda_graph_setup, "GraphSharedOutput"),
            patch.object(cuda_graph_setup, "refresh_deep_gemm_layout_memory_budget"),
            patch.object(
                cuda_graph_setup, "capture_prefill_graph", capture_prefill_graph
            ),
            patch.object(
                cuda_graph_setup, "capture_decode_graph", capture_decode_graph
            ),
            patch.object(cuda_graph_setup, "finalize_cuda_graph_capture"),
            patch.object(cuda_graph_setup, "current_platform", MagicMock()),
        ):
            cuda_graph_setup.capture_cuda_graphs(model_runner=model_runner)
        return events

    def test_warmup_precedes_capture_with_and_without_a_prefill_graph(self):
        # The warmup runs the sweep (TestStartupPrecompile), so the sweep precedes capture.
        for prefill_runner in (object(), None):
            with self.subTest(graph=prefill_runner is not None):
                self.assertEqual(
                    self._capture(prefill_runner),
                    ["warmup", "prefill capture", "decode capture"],
                )


class TestServingConvCaches(CustomTestCase):
    # The pool sweep pairs each mixer with the conv cache its layer serves from.
    def _caches(self, attn_backend, model):
        model_runner = SimpleNamespace(attn_backend=attn_backend, model=model)
        return mamba2_precompile._mamba2_serving_conv_caches(model_runner)

    def test_two_batch_overlap_backend_uses_its_primary(self):
        cache = torch.zeros(2, 8, 3)
        mamba_backend = _mamba2_backend(
            state_layer_cache=lambda layer_id: SimpleNamespace(conv=[cache])
        )
        tbo = MagicMock(spec=TboAttnBackend)
        tbo.primary = _hybrid_backend(mamba_backend)
        model = nn.ModuleList([_Layer("mixer", layer_id=0)])
        self.assertEqual(self._caches(tbo, model), [(model[0].mixer, cache)])

    def test_pure_ssm_backend_serves_directly(self):
        cache = torch.zeros(2, 8, 3)
        mamba_backend = _mamba2_backend(
            state_layer_cache=lambda layer_id: SimpleNamespace(conv=[cache])
        )
        model = nn.ModuleList([_Layer("mixer", layer_id=0)])
        self.assertEqual(self._caches(mamba_backend, model), [(model[0].mixer, cache)])

    def test_backends_without_mamba2_state_have_no_caches(self):
        model = nn.ModuleList([_Layer("mixer", layer_id=0)])
        self.assertEqual(self._caches(object(), model), [])
        self.assertEqual(self._caches(_hybrid_backend(object()), model), [])

    def test_state_cache_failure_stops_startup(self):
        def state_layer_cache(layer_id):
            raise KeyError(layer_id)

        mamba_backend = _mamba2_backend(state_layer_cache=state_layer_cache)
        model = nn.ModuleList([_Layer("mixer", layer_id=7)])
        with self.assertRaises(KeyError):
            self._caches(_hybrid_backend(mamba_backend), model)


class _Dispatched(Exception):
    pass


class TestServingConvDispatch(CustomTestCase):
    # Each Mamba2 decoder layer passes its model's declared prefill conv to the backend.
    def setUp(self):
        self.convs = []

        def forward(*args, use_triton_causal_conv, **kwargs):
            self.convs.append(use_triton_causal_conv)
            raise _Dispatched

        self.mamba_backend = _mamba2_backend(forward=forward)
        self.hybrid = _hybrid_backend(self.mamba_backend)

    def _convs(self, module, model_cls, backend, run):
        self.convs.clear()
        for declared in (True, False):
            with (
                patch.object(model_cls, "mamba2_prefill_triton_conv", declared),
                patch.object(module, "get_attn_backend", return_value=backend),
                self.assertRaises(_Dispatched),
            ):
                run()
        return self.convs

    def test_nemotron_h(self):
        layer = SimpleNamespace(mixer=_bare_mixer(), layer_id=0)
        run = lambda: NemotronHMambaDecoderLayer._forward_mamba(
            layer, torch.zeros(1, 2), None
        )
        convs = self._convs(nemotron_h, NemotronHForCausalLM, self.hybrid, run)
        self.assertEqual(convs, [True, False])

    def test_granite(self):
        layer = SimpleNamespace(
            mamba=_bare_mixer(),
            layer_idx=0,
            attn_boundary=SimpleNamespace(prepare=lambda h, *args, **kwargs: h),
        )
        run = lambda: GraniteMoeHybridMambaDecoderLayer.forward(
            layer, None, torch.zeros(1, 2), None
        )
        convs = self._convs(
            granitemoehybrid, GraniteMoeHybridForCausalLM, self.hybrid, run
        )
        self.assertEqual(convs, [True, False])

    def test_mamba2(self):
        layer = SimpleNamespace(mixer=_bare_mixer(), layer_id=0, norm=lambda h: h)
        run = lambda: Mamba2DecoderLayer.forward(layer, torch.zeros(1, 2), None)
        convs = self._convs(mamba2_model, Mamba2ForCausalLM, self.mamba_backend, run)
        self.assertEqual(convs, [True, False])

    def test_falcon_h1_target_verify_uses_triton(self):
        for target_verify, expected in ((False, [True, False]), (True, [True, True])):
            forward_mode = SimpleNamespace(
                is_idle=lambda: False, is_target_verify=lambda: target_verify
            )
            layer = SimpleNamespace(
                mamba=_bare_mixer(),
                layer_id=0,
                mup_vector=None,
                attn_boundary=SimpleNamespace(prepare=lambda h, *args, **kwargs: h),
                self_attention=lambda **kwargs: kwargs["hidden_states"],
                attention_in_multiplier=1.0,
                attn_out_multiplier=1.0,
                ssm_in_multiplier=1.0,
            )
            batch = SimpleNamespace(forward_mode=forward_mode)
            run = lambda: FalconH1HybridAttentionDecoderLayer.forward(
                layer, None, torch.zeros(1, 2), batch
            )
            convs = self._convs(falcon_h1, FalconH1ForCausalLM, self.hybrid, run)
            self.assertEqual(convs, expected)


if __name__ == "__main__":
    unittest.main()
