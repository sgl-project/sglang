"""Unit tests for the Mamba2 prefill precompile sweep layouts (no GPU).

The sweep in ``mamba2_precompile`` only removes live-traffic compiles
(issue #51628) if its batch layouts reach every Triton specialization the
prefill kernels can see.
These tests check that coverage on the layouts alone.
The GPU check that nothing compiles after the sweep lives in
``test/registered/kernels/ops/mamba/test_mamba2_prefill_precompile.py``.
It also checks which conv caches need their own causal conv1d compiles,
which runners and models the shared Mamba2 precompile covers, and that
Nano VL encoder-only workers skip the precompile hooks.
"""

import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import torch
from torch import nn

from sglang.srt.layers.attention.mamba.mamba import MambaMixer2
from sglang.srt.layers.attention.mamba.mamba2_precompile import (
    _mamba2_mixer_layer_ids,
    _mamba2_precompile_plan,
    _tracked_requests,
    conv_cache_needs_own_compile,
    prefill_layouts,
)
from sglang.srt.models.falcon_h1 import FalconH1ForCausalLM
from sglang.srt.models.granitemoehybrid import GraniteMoeHybridForCausalLM
from sglang.srt.models.mamba2 import Mamba2ForCausalLM
from sglang.srt.models.nano_nemotron_vl import NemotronH_Nano_VL_V2
from sglang.srt.models.nemotron_h import NemotronHForCausalLM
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


def _bare_mixer() -> MambaMixer2:
    # A real MambaMixer2 instance without weights; only its type matters here.
    mixer = MambaMixer2.__new__(MambaMixer2)
    nn.Module.__init__(mixer)
    return mixer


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

    def test_falcon_h1_sweeps_the_cuda_conv(self):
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
        language_model = SimpleNamespace(mamba2_prefill_triton_conv=True)
        model = NemotronH_Nano_VL_V2.__new__(NemotronH_Nano_VL_V2)
        model.__dict__.update(
            config=SimpleNamespace(encoder_only=True), language_model=language_model
        )
        self.assertIsNone(self._plan(model))
        model.config.encoder_only = False
        self.assertEqual(self._plan(model), (True, 8192))


if __name__ == "__main__":
    unittest.main()
