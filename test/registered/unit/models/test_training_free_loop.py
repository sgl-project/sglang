"""Training-free loop hooks (models/training_free_loop.py) on a toy layer stack
that keeps its residual in forward_batch.residual_stream and a toy KV cache in
forward_batch.kv_cache, and the shared KV-write switch (RadixAttention /
enable_fused_set_kv_buffer)."""

import json
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layer_boundary.residual.access import from_pp
from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.layers.layer_boundary.stage import StageBoundary
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.models.training_free_loop import (
    LoopConfig,
    anchored_euler,
    find_decoder_layers,
    install_training_free_loop,
)
from sglang.srt.runtime_context import get_context, get_flags
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

N_LAYERS = 7


def _config(**overrides):
    config = dict(start=2, end=5, k=2, anchor_beta=0.35, decode_mode="full")
    config.update(overrides)
    return json.dumps(config)


def _batch(mode=ForwardMode.EXTEND):
    return SimpleNamespace(
        forward_mode=mode,
        residual_stream=None,
        kv_cache={},
    )


def _update(idx, x):
    """Layer idx's residual update; the layer maps x to x + _update(idx, x)."""
    return torch.tanh((0.7 + 0.1 * idx) * x) - 0.5 * x


def _half_update(idx, x):
    return 0.5 * _update(idx, x)


class ToyLayer(nn.Module):
    """Pre-norm decoder-layer shaped: reads the complete stream from the
    residual stream, writes it as the residual and leaves its update pending,
    like the layer_boundary stages do. With in_place, the add reuses the
    residual's storage and clobbers the consumed update, as the CUDA
    fused_add_rmsnorm does.

    The layer's "K/V" is its input x, kept in forward_batch.kv_cache[idx]. A
    paged layer attends to what the cache
    holds after its write, as fa3 and the decode kernels do; otherwise it uses
    the fresh x, like a ragged prefill kernel."""

    def __init__(self, idx, log, in_place=False, paged=False):
        super().__init__()
        self.idx, self.log, self.in_place, self.paged = idx, log, in_place, paged
        self.weight = nn.Parameter(torch.tensor(1.0))
        # What layer_boundary.append_stages leaves on a real decoder layer.
        self.boundary = StageBoundary(None, declaration=None)

    def _stage(self, hidden_states, stream, update):
        value, residual = stream.input(hidden_states)
        if residual is None:
            x = value
        elif self.in_place:
            x = residual.add_(value)
            value.fill_(float("nan"))
        else:
            x = value + residual
        stream.write(x)
        return stream.record(self.weight * update(self.idx, x), PLAIN_ADD)

    def _attend(self, hidden_states, stream, forward_batch):
        value, residual = stream.input(hidden_states)
        x = value if residual is None else value + residual
        stream.write(x)
        cache = forward_batch.kv_cache
        cache[self.idx] = x.clone()
        key = cache[self.idx] if self.paged else x
        return stream.record(self.weight * _update(self.idx, key), PLAIN_ADD)

    def forward(self, positions, hidden_states, forward_batch, capture_output=None):
        self.log.append(self.idx)
        stream = residual_batch.stream_of(forward_batch)
        if not self.in_place:
            return self._attend(hidden_states, stream, forward_batch)
        # Two stages, like attention then FFN, so a window of one layer also
        # adds into its input's storage.
        hidden_states = self._stage(hidden_states, stream, _half_update)
        return self._stage(hidden_states, stream, _half_update)


class ToyInner(nn.Module):
    def __init__(self, n, log, in_place=False, paged=False):
        super().__init__()
        self.layers = nn.ModuleList(ToyLayer(i, log, in_place, paged) for i in range(n))
        self.layers_to_capture = []

    def forward(self, positions, x, forward_batch):
        residual_batch.start(forward_batch)
        hidden_states = x
        for layer in self.layers:
            hidden_states = layer(positions, hidden_states, forward_batch)
        out = residual_batch.snapshot(hidden_states, forward_batch)
        residual_batch.clear(forward_batch)
        return out


class ToyModel(nn.Module):
    def __init__(self, n=N_LAYERS, in_place=False, paged=False):
        super().__init__()
        self.log = []
        self.model = ToyInner(n, self.log, in_place, paged)

    def forward(self, positions, x, forward_batch):
        return self.model(positions, x, forward_batch)

    def calls(self):
        return list(self.log)


def _layer(idx, x):
    return x + _update(idx, x)


def _two_stage_layer(idx, x):
    x = x + _half_update(idx, x)
    return x + _half_update(idx, x)


def _reference(x, start, end, k, beta, mode, n=N_LAYERS, _layer=_layer):
    """Algorithm 3 of the paper written out with plain functions."""

    def anchored(x0, g):
        anchor = g(x0)
        x = x0
        for _ in range(k):
            x = x + (g(x) - x) / k
        return beta * anchor + (1 - beta) * x

    for i in range(start):
        x = _layer(i, x)
    if mode == "block":

        def window(y):
            for i in range(start, end):
                y = _layer(i, y)
            return y

        x = anchored(x, window)
    else:
        for i in range(start, end):
            x = anchored(x, lambda y, i=i: _layer(i, y))
    for i in range(end, n):
        x = _layer(i, x)
    return x


def _expected_cache(x, start, end, k, beta, mode, strategy="first"):
    """Every layer's cache entry (its input) after a looped forward: for a
    window layer, its input when the KV rewrite runs the window from x0
    ("first", iteration k=1's) or from the window output ("last"), or, with
    no rewrite ("iteration"), its input on the last iteration k=K."""

    def anchored(x0, g):
        x = x0
        for _ in range(k):
            x = x + (g(x) - x) / k
        return beta * g(x0) + (1 - beta) * x

    def last_input(x0, g):
        # Iteration k=K evaluates g at F^(K-1)(x0).
        x = x0
        for _ in range(k - 1):
            x = x + (g(x) - x) / k
        return x

    def stash_input(x0, out, g):
        if strategy == "first":
            return x0
        if strategy == "last":
            return out
        return last_input(x0, g)

    cache = {}
    for i in range(start):
        cache[i] = x
        x = _layer(i, x)
    if mode == "block":

        def window(y):
            for i in range(start, end):
                y = _layer(i, y)
            return y

        out = anchored(x, window)
        z = stash_input(x, out, window)
        for i in range(start, end):
            cache[i] = z
            z = _layer(i, z)
        x = out
    else:
        for i in range(start, end):
            out = anchored(x, lambda y, i=i: _layer(i, y))
            cache[i] = stash_input(x, out, lambda y, i=i: _layer(i, y))
            x = out
    for i in range(end, N_LAYERS):
        cache[i] = x
        x = _layer(i, x)
    return cache


def _inputs():
    torch.manual_seed(0)
    return torch.arange(4.0).unsqueeze(1), torch.randn(4, 3, dtype=torch.float64)


class TestLoopConfig(CustomTestCase):
    def test_off_when_unset(self):
        for raw in (None, "", "{}"):
            self.assertIsNone(LoopConfig.from_json(raw))

    def test_defaults_and_legacy_keys(self):
        config = LoopConfig.from_json(
            '{"start":1,"end":3,"strategy":"block_anchored","cache_strategy":"first"}'
        )
        self.assertEqual(
            (
                config.k,
                config.mode,
                config.anchor_beta,
                config.decode_mode,
                config.cache_strategy,
            ),
            (2, "block", 0.0, "full", "first"),
        )

    def test_rejects_bad_configs(self):
        for raw in (
            '{"start":3,"end":3}',
            '{"start":1}',
            '{"start":1,"end":2,"k":0}',
            '{"start":1,"end":2,"mode":"loop"}',
            '{"start":1,"end":2,"anchor_beta":1.5}',
            '{"start":1,"end":2,"decode_mode":"first_n"}',
            '{"start":1,"end":2,"cache_strategy":"none"}',
            '{"start":1,"end":2,"kv_mode":"skip_write"}',
            '{"start":1,"end":2,"strategy":"heun"}',
            '{"start":1,"end":2,"typo":1}',
            "[1, 2]",
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                LoopConfig.from_json(raw)

    def test_windows(self):
        block = LoopConfig(start=2, end=5, mode="block")
        layer = LoopConfig(start=2, end=5, mode="layer")
        self.assertEqual(block.windows(), [range(2, 5)])
        self.assertEqual(layer.windows(), [range(2, 3), range(3, 4), range(4, 5)])


class TestAnchoredEuler(CustomTestCase):
    def test_k2_closed_form(self):
        # x0 + 0.675 * d(x0) + 0.325 * d(h1) for k=2, beta=0.35, where g = x + d(x)
        # and h1 = x0 + d(x0) / 2.
        x0 = torch.tensor([0.3, -1.2], dtype=torch.float64)

        def d(x):
            return torch.sin(x)

        h1 = x0 + d(x0) / 2
        got = anchored_euler(x0, x0 + d(x0), lambda x: x + d(x), 2, 0.35)
        torch.testing.assert_close(got, x0 + 0.675 * d(x0) + 0.325 * d(h1))

    def test_beta_one_is_the_plain_model(self):
        x0 = torch.tensor([0.5], dtype=torch.float64)
        first = torch.tensor([2.0], dtype=torch.float64)
        got = anchored_euler(x0, first, lambda x: 3 * x, 3, 1.0)
        torch.testing.assert_close(got, first)


class TestHooks(CustomTestCase):
    def _run(self, raw, mode=ForwardMode.EXTEND, in_place=False, paged=False):
        positions, x = _inputs()
        model = ToyModel(in_place=in_place, paged=paged)
        install_training_free_loop(model, raw)
        batch = _batch(mode)
        out = model(positions, x.clone(), batch)
        return model, batch, out, x

    def test_block_and_layer_match_the_paper(self):
        for loop_mode in ("block", "layer"):
            for k in (2, 3):
                with self.subTest(mode=loop_mode, k=k):
                    _, _, out, x = self._run(_config(mode=loop_mode, k=k))
                    expected = _reference(x, 2, 5, k, 0.35, loop_mode)
                    torch.testing.assert_close(out, expected)

    def test_in_place_residual_add_matches_the_paper(self):
        # The CUDA add+norm writes the sum into the residual's storage, and
        # set_written makes the iteration input the residual.
        for loop_mode in ("block", "layer"):
            for k in (2, 3):
                with self.subTest(mode=loop_mode, k=k):
                    _, _, out, x = self._run(
                        _config(mode=loop_mode, k=k), in_place=True
                    )
                    expected = _reference(
                        x, 2, 5, k, 0.35, loop_mode, _layer=_two_stage_layer
                    )
                    torch.testing.assert_close(out, expected)

    def test_layer_order(self):
        # k=1, k=2, then the KV rewrite.
        block, _, _, _ = self._run(_config(mode="block"))
        layer, _, _, _ = self._run(_config(mode="layer"))
        self.assertEqual(block.calls(), [0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 5, 6])
        self.assertEqual(layer.calls(), [0, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 6])

    def test_single_layer_window_block_equals_layer(self):
        _, _, block, _ = self._run(_config(start=3, end=4, mode="block", k=3))
        _, _, layer, _ = self._run(_config(start=3, end=4, mode="layer", k=3))
        torch.testing.assert_close(block, layer)

    def test_decode_loops_by_default(self):
        raw = json.dumps(dict(start=2, end=5, anchor_beta=0.35))
        model, _, out, x = self._run(raw, ForwardMode.DECODE)
        self.assertEqual(model.calls(), [0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 5, 6])
        torch.testing.assert_close(out, _reference(x, 2, 5, 2, 0.35, "block"))

    def test_paged_attention_reads_its_own_kv(self):
        # Like fa3 / decode kernels: write, then attend to the cache. Every
        # iteration sees its own K/V, as in the paper.
        for loop_mode in ("block", "layer"):
            for k in (2, 3):
                with self.subTest(mode=loop_mode, k=k):
                    expected = _reference(_inputs()[1], 2, 5, k, 0.35, loop_mode)
                    for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
                        raw = _config(mode=loop_mode, k=k)
                        _, _, out, _ = self._run(raw, mode, paged=True)
                        torch.testing.assert_close(out, expected)

    def test_cache_strategies_keep_their_kv(self):
        # "first": each window layer's input on iteration k=1 (the paper's
        # cache=first); "last": its input when the window runs from its output.
        for strategy in ("first", "last"):
            for loop_mode in ("block", "layer"):
                for k in (2, 3):
                    expected = _expected_cache(
                        _inputs()[1], 2, 5, k, 0.35, loop_mode, strategy
                    )
                    raw = _config(mode=loop_mode, k=k, cache_strategy=strategy)
                    for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
                        for paged in (False, True):
                            with self.subTest(
                                strategy=strategy,
                                mode=mode.name,
                                loop_mode=loop_mode,
                                k=k,
                                paged=paged,
                            ):
                                _, batch, out, x = self._run(raw, mode, paged=paged)
                                torch.testing.assert_close(
                                    out, _reference(x, 2, 5, k, 0.35, loop_mode)
                                )
                                self.assertEqual(
                                    sorted(batch.kv_cache), sorted(expected)
                                )
                                for idx, want in expected.items():
                                    torch.testing.assert_close(
                                        batch.kv_cache[idx], want
                                    )

    def test_last_iteration_keeps_the_last_iteration_everywhere(self):
        # No rewrite pass in prefill or decode: every slot keeps iteration
        # k=K's K/V.
        for loop_mode in ("block", "layer"):
            for k in (2, 3):
                raw = _config(mode=loop_mode, k=k, cache_strategy="last_iteration")
                expected = _expected_cache(
                    _inputs()[1], 2, 5, k, 0.35, loop_mode, "iteration"
                )
                for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
                    for paged in (False, True):
                        with self.subTest(
                            loop_mode=loop_mode, k=k, mode=mode.name, paged=paged
                        ):
                            _, batch, out, x = self._run(raw, mode, paged=paged)
                            torch.testing.assert_close(
                                out, _reference(x, 2, 5, k, 0.35, loop_mode)
                            )
                            for idx, want in expected.items():
                                torch.testing.assert_close(batch.kv_cache[idx], want)
        for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
            block, _, _, _ = self._run(_config(cache_strategy="last_iteration"), mode)
            self.assertEqual(block.calls(), [0, 1, 2, 3, 4, 2, 3, 4, 5, 6])

    def test_passthrough_is_the_plain_model(self):
        plain = _reference(_inputs()[1], 0, 0, 1, 0.0, "block")
        for raw, mode in (
            (_config(decode_mode="bypass"), ForwardMode.DECODE),
            (_config(), ForwardMode.MIXED),
            (_config(), ForwardMode.IDLE),
        ):
            with self.subTest(mode=mode.name):
                model, _, out, _ = self._run(raw, mode)
                self.assertEqual(model.calls(), list(range(N_LAYERS)))
                torch.testing.assert_close(out, plain)

    def test_unvalidated_forward_modes_raise(self):
        for mode in (ForwardMode.TARGET_VERIFY, ForwardMode.PREBUILT):
            with self.subTest(mode=mode.name), self.assertRaises(NotImplementedError):
                self._run(_config(), mode)

    def test_off_or_k1_installs_nothing(self):
        for raw in (None, "{}", _config(k=1)):
            with self.subTest(raw=raw):
                model = ToyModel()
                self.assertIsNone(install_training_free_loop(model, raw))
                for layer in model.model.layers:
                    self.assertFalse(layer._forward_hooks)
                    self.assertFalse(layer._forward_pre_hooks)

    def test_module_tree_and_parameter_names_unchanged(self):
        model = ToyModel()
        before = list(model.state_dict())
        install_training_free_loop(model, _config(mode="layer"))
        self.assertEqual(list(model.state_dict()), before)


class TestInstallChecks(CustomTestCase):
    def test_find_decoder_layers(self):
        model = ToyModel()
        base_model, layers, path = find_decoder_layers(model)
        self.assertIs(base_model, model.model)
        self.assertIs(layers, model.model.layers)
        self.assertEqual(path, "model.layers")
        with self.assertRaises(NotImplementedError):
            find_decoder_layers(nn.Linear(2, 2))

    def test_window_past_the_last_layer(self):
        with self.assertRaisesRegex(ValueError, "past the last"):
            install_training_free_loop(ToyModel(n=4), _config())

    def test_window_split_across_pp_ranks(self):
        model = ToyModel()
        model.model.layers[4] = PPMissingLayer()
        with self.assertRaisesRegex(ValueError, "pipeline-parallel"):
            install_training_free_loop(model, _config())

    def test_pp_rank_without_the_window_installs_nothing(self):
        model = ToyModel()
        for i in range(2, 5):
            model.model.layers[i] = PPMissingLayer()
        self.assertIsNone(install_training_free_loop(model, _config()))
        self.assertFalse(model.model._forward_hooks)
        self.assertFalse(model.model._forward_pre_hooks)

    def test_layer_without_stage_boundaries(self):
        # Gemma 2 style: the layer passes (hidden_states, residual) itself.
        model = ToyModel()
        for i in range(2, 5):
            del model.model.layers[i].boundary
        with self.assertRaisesRegex(NotImplementedError, "layer_boundary"):
            install_training_free_loop(model, _config())

    def test_base_model_without_forward_batch(self):
        model = ToyModel()
        model.model.forward = lambda positions, x, batch: x
        with self.assertRaisesRegex(NotImplementedError, "'forward_batch'"):
            install_training_free_loop(model, _config())

    def test_layer_without_the_expected_arguments(self):
        class OddLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.boundary = StageBoundary(None, declaration=None)

            def forward(self, x, batch):
                return x

        model = ToyModel()
        for i in range(2, 5):
            model.model.layers[i] = OddLayer()
        with self.assertRaisesRegex(NotImplementedError, "hidden_states"):
            install_training_free_loop(model, _config())

    def test_aux_hidden_state_capture(self):
        positions, x = _inputs()
        model = ToyModel()
        install_training_free_loop(model, _config())
        model.model.layers_to_capture = [3]
        with self.assertRaisesRegex(NotImplementedError, "aux hidden-state"):
            model(positions, x, _batch())


class PPMissingLayer(nn.Module):
    pass


class BypassInner(ToyInner):
    """Calls one layer through .forward, skipping that layer's hooks."""

    def __init__(self, n, log, bypass):
        super().__init__(n, log)
        self.bypass = bypass

    def forward(self, positions, x, forward_batch):
        residual_batch.start(forward_batch)
        hidden_states = x
        for i, layer in enumerate(self.layers):
            call = layer.forward if i == self.bypass else layer
            hidden_states = call(positions, hidden_states, forward_batch)
        out = residual_batch.snapshot(hidden_states, forward_batch)
        residual_batch.clear(forward_batch)
        return out


class FirstRankInner(ToyInner):
    """Pipeline rank 0: runs its own layers and hands off with to_pp."""

    def forward(self, positions, x, forward_batch):
        residual_batch.start(forward_batch)
        hidden_states = x
        for layer in self.layers:
            if not isinstance(layer, PPMissingLayer):
                hidden_states = layer(positions, hidden_states, forward_batch)
        return residual_batch.to_pp(hidden_states, forward_batch)


class LastRankInner(ToyInner):
    """Pipeline rank 1: receives the handoff the way StageBoundary.from_pp does
    for an ordinary layer (a separate residual is required)."""

    def forward(self, positions, tensors, forward_batch):
        hidden, residual = from_pp(tensors)
        hidden_states, forward_batch.residual_stream = ResidualStream.from_handoff(
            hidden, residual, PLAIN_ADD
        )
        for layer in self.layers:
            if not isinstance(layer, PPMissingLayer):
                hidden_states = layer(positions, hidden_states, forward_batch)
        out = residual_batch.snapshot(hidden_states, forward_batch)
        residual_batch.clear(forward_batch)
        return out


class PerLayerArgInner(ToyInner):
    """Passes layer 3 its own positions tensor."""

    def forward(self, positions, x, forward_batch):
        residual_batch.start(forward_batch)
        hidden_states = x
        for i, layer in enumerate(self.layers):
            pos = positions.clone() if i == 3 else positions
            hidden_states = layer(pos, hidden_states, forward_batch)
        out = residual_batch.snapshot(hidden_states, forward_batch)
        residual_batch.clear(forward_batch)
        return out


class TestRuntimeChecks(CustomTestCase):
    def _model(self, inner):
        model = ToyModel()
        inner.log = model.log
        for layer in inner.layers:
            layer.log = model.log
        model.model = inner
        return model

    def test_bypassed_window_layer_raises(self):
        # The first layer skipped: the window never starts. The last layer
        # skipped: it starts and never finishes. Both would silently not loop.
        for bypass in (2, 4):
            for loop_mode in ("block", "layer"):
                with self.subTest(bypass=bypass, mode=loop_mode):
                    model = self._model(BypassInner(N_LAYERS, [], bypass))
                    install_training_free_loop(model, _config(mode=loop_mode))
                    positions, x = _inputs()
                    with self.assertRaisesRegex(RuntimeError, "did not run"):
                        model(positions, x, _batch())

    def test_bypass_outside_the_window_is_fine(self):
        model = self._model(BypassInner(N_LAYERS, [], 5))
        install_training_free_loop(model, _config())
        positions, x = _inputs()
        model(positions, x, _batch())

    def test_window_ending_at_a_pp_rank_boundary(self):
        # Rank 0 holds layers 0-4 (the window ends at its last layer), rank 1
        # holds 5-6 and installs nothing.
        positions, x = _inputs()
        for loop_mode in ("block", "layer"):
            for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
                with self.subTest(loop_mode=loop_mode, mode=mode.name):
                    rank0 = self._model(FirstRankInner(N_LAYERS, []))
                    rank1 = self._model(LastRankInner(N_LAYERS, []))
                    for i in (5, 6):
                        rank0.model.layers[i] = PPMissingLayer()
                    for i in range(5):
                        rank1.model.layers[i] = PPMissingLayer()
                    raw = _config(mode=loop_mode)
                    self.assertIsNotNone(install_training_free_loop(rank0, raw))
                    self.assertIsNone(install_training_free_loop(rank1, raw))
                    tensors = rank0(positions, x.clone(), _batch(mode))
                    self.assertIn("residual", tensors.tensors)
                    out = rank1(positions, tensors, _batch(mode))
                    torch.testing.assert_close(
                        out, _reference(x, 2, 5, 2, 0.35, loop_mode)
                    )

    def test_direct_base_model_forward_loops(self):
        # The breakable prefill CUDA graph calls the base model's forward
        # directly, skipping module hooks.
        for loop_mode in ("block", "layer"):
            with self.subTest(mode=loop_mode):
                model = ToyModel()
                install_training_free_loop(model, _config(mode=loop_mode))
                positions, x = _inputs()
                out = model.model.forward(positions, x.clone(), _batch())
                torch.testing.assert_close(out, _reference(x, 2, 5, 2, 0.35, loop_mode))

    def test_window_layer_outside_the_base_model_raises(self):
        model = ToyModel()
        install_training_free_loop(model, _config())
        positions, x = _inputs()
        batch = _batch()
        residual_batch.start(batch)
        with self.assertRaisesRegex(NotImplementedError, "outside"):
            model.model.layers[2](positions, x, batch)

    def test_passthrough_needs_no_window(self):
        model = self._model(BypassInner(N_LAYERS, [], 2))
        install_training_free_loop(model, _config(decode_mode="bypass"))
        positions, x = _inputs()
        model(positions, x, _batch(ForwardMode.DECODE))

    def test_block_mode_needs_the_same_arguments(self):
        positions, x = _inputs()
        model = self._model(PerLayerArgInner(N_LAYERS, []))
        install_training_free_loop(model, _config(mode="block"))
        with self.assertRaisesRegex(NotImplementedError, "'positions'"):
            model(positions, x, _batch())
        # Layer mode runs each layer with its own arguments.
        model = self._model(PerLayerArgInner(N_LAYERS, []))
        install_training_free_loop(model, _config(mode="layer"))
        out = model(positions, x.clone(), _batch())
        torch.testing.assert_close(out, _reference(x, 2, 5, 2, 0.35, "layer"))

    def test_exception_drops_per_forward_state(self):
        model = ToyModel()
        loop = install_training_free_loop(model, _config())
        positions, x = _inputs()
        layer = model.model.layers[3]

        def fail(*args, **kwargs):
            raise RuntimeError("boom")

        # Layer 3 is inside the window: the window has started and holds x0.
        layer.forward = fail
        with self.assertRaisesRegex(RuntimeError, "boom"):
            model(positions, x, _batch())
        del layer.forward
        window = loop.windows[0]
        self.assertIsNone(window.x0)
        self.assertIsNone(window.bound)
        self.assertFalse(window.active)
        self.assertFalse(loop.in_forward)
        # The next forward runs normally.
        out = model(positions, x.clone(), _batch())
        torch.testing.assert_close(out, _reference(x, 2, 5, 2, 0.35, "block"))

    def test_unsupported_runtime_configs(self):
        cases = [
            (dict(enable_two_batch_overlap=True), "--enable-two-batch-overlap"),
            (dict(cpu_offload_gb=1), "--cpu-offload-gb"),
            (dict(offload_group_size=2), "--offload-group-size"),
            (
                dict(enable_mixed_chunk=True, chunked_prefill_size=8192),
                "--enable-mixed-chunk",
            ),
            (dict(enable_eplb=True), "--enable-eplb"),
            (dict(enable_torch_compile=True), "--enable-torch-compile"),
        ]
        for fields, flag in cases:
            with self.subTest(flag=flag), get_context().override_server_args(**fields):
                with self.assertRaisesRegex(NotImplementedError, flag):
                    install_training_free_loop(ToyModel(), _config())

    def test_mixed_chunk_without_chunked_prefill_is_fine(self):
        with get_context().override_server_args(
            enable_mixed_chunk=True, chunked_prefill_size=-1
        ):
            self.assertIsNotNone(install_training_free_loop(ToyModel(), _config()))

    def test_dp_attention(self):
        with get_flags().dp.override(enabled=True):
            self.assertTrue(is_dp_attention_enabled())
            with self.assertRaisesRegex(NotImplementedError, "DP attention"):
                install_training_free_loop(ToyModel(), _config())


if __name__ == "__main__":
    unittest.main()
