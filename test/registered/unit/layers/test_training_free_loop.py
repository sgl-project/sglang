"""Training-free loop (layers/utils/training_free_loop.py) run by the looped
layer list make_layers builds (layers/utils/looped_layers.py), on a toy model
whose forward is the plain index loop over its layers. The toy layers keep
their residual in forward_batch.residual_stream and their K/V in
forward_batch.kv_cache."""

import itertools
import os
import random
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.arg_groups.validation_hook import validate_training_free_loop
from sglang.srt.distributed.utils import (
    get_cost_balanced_pp_partition,
    get_even_pp_partition,
    get_pp_indices,
)
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layer_boundary.residual.access import from_pp
from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD
from sglang.srt.layers.layer_boundary.residual.stream import (
    DeclaredSum,
    OwedOutput,
    ResidualStream,
)
from sglang.srt.layers.utils import training_free_loop as training_free_loop_module
from sglang.srt.layers.utils.layer_list import make_layers, make_pp_layers
from sglang.srt.layers.utils.looped_layers import (
    LayerCallContract,
    LayerCallSite,
    LoopedLayerList,
    StackLoop,
    loopable_call_contract,
    plan_local_windows,
    with_loop_windows,
)
from sglang.srt.layers.utils.training_free_loop import (
    LoopConfig,
    TrainingFreeLoop,
    _compute_balanced_loop_pp_layer_partition,
    anchored_euler,
    check_loop_placement,
    loop_layer_costs,
    loop_pp_layer_partition,
    parse_loop_config,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

N_LAYERS = 7
PARTITION_ENV = "SGLANG_PP_LAYER_PARTITION"
CONTRACT = LayerCallContract(per_layer_args=("capture_output",))


def _config(**overrides):
    config = dict(start=2, end=5, k=2, anchor_beta=0.35, decode_mode="full")
    config["cache_strategy"] = "first"
    config.update(overrides)
    return LoopConfig(**config)


def _loop(config):
    return StackLoop(rule=TrainingFreeLoop(config=config), contract=CONTRACT)


def _batch(mode=ForwardMode.EXTEND):
    return SimpleNamespace(forward_mode=mode, residual_stream=None, kv_cache={})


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
    paged layer attends to what the cache holds after its write, as fa3 and
    the decode kernels do; otherwise it uses the fresh x, like a ragged prefill
    kernel. With owed, the output owes a sum the next boundary completes, as under
    tensor parallelism, so the layer returns an OwedOutput handle."""

    def __init__(self, idx, log, in_place=False, paged=False, owed=False):
        super().__init__()
        self.idx, self.log, self.in_place, self.paged = idx, log, in_place, paged
        self.owed = owed
        self.weight = nn.Parameter(torch.tensor(1.0))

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
        declared_sum = (
            DeclaredSum(SumGroup.TP, complete_sum=lambda value: value)
            if self.owed
            else None
        )
        return stream.record(
            self.weight * _update(self.idx, key), PLAIN_ADD, declared_sum=declared_sum
        )

    def forward(self, positions, hidden_states, forward_batch, capture_output=None):
        self.log.append(self.idx)
        stream = residual_batch.stream_of(forward_batch)
        if not self.in_place:
            return self._attend(hidden_states, stream, forward_batch)
        # Two stages, like attention then FFN, so a window of one layer also
        # adds into its input's storage.
        hidden_states = self._stage(hidden_states, stream, _half_update)
        return self._stage(hidden_states, stream, _half_update)


class PPMissingLayer(nn.Module):
    pass


def _layer_list(layers, *, loop, num_hidden_layers, start_layer, end_layer):
    """The container make_layers builds: the plain list, wrapped when a loop
    is configured."""
    modules = nn.ModuleList(layers)
    if loop is None:
        return modules
    return with_loop_windows(
        modules,
        loop,
        num_hidden_layers=num_hidden_layers,
        start_layer=start_layer,
        end_layer=end_layer,
    )


class ToyModel(nn.Module):
    """A base model holding layers ``[start_layer, end_layer)`` of ``n`` (the
    rest are PPMissingLayer), whose forward is the plain index loop. A rank that does not start the stack takes a
    to_pp handoff; one that does not end it returns one."""

    def __init__(
        self,
        config=None,
        n=N_LAYERS,
        start_layer=0,
        end_layer=None,
        in_place=False,
        paged=False,
        by_keyword=False,
        owed=False,
    ):
        super().__init__()
        end_layer = n if end_layer is None else end_layer
        self.n, self.start_layer, self.end_layer = n, start_layer, end_layer
        self.by_keyword = by_keyword
        self.log = []
        self.layers = _layer_list(
            [
                (
                    ToyLayer(i, self.log, in_place, paged, owed)
                    if start_layer <= i < end_layer
                    else PPMissingLayer()
                )
                for i in range(n)
            ],
            loop=None if config is None else _loop(config),
            num_hidden_layers=n,
            start_layer=start_layer,
            end_layer=end_layer,
        )
        self.capture_at = None

    def _call(self, i, positions, hidden_states, forward_batch):
        capture = (lambda _: None) if i == self.capture_at else None
        if self.by_keyword:
            return self.layers[i](
                positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                capture_output=capture,
            )
        return self.layers[i](
            positions, hidden_states, forward_batch, capture_output=capture
        )

    def forward(self, positions, x, forward_batch):
        if self.start_layer == 0:
            residual_batch.start(forward_batch)
            hidden_states = x
        else:
            hidden, residual = from_pp(x)
            hidden_states, forward_batch.residual_stream = ResidualStream.from_handoff(
                hidden, residual, PLAIN_ADD
            )
        for i in range(self.start_layer, self.end_layer):
            hidden_states = self._call(i, positions, hidden_states, forward_batch)
        if self.end_layer < self.n:
            return residual_batch.to_pp(hidden_states, forward_batch)
        out = residual_batch.snapshot(hidden_states, forward_batch)
        residual_batch.clear(forward_batch)
        return out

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


class TestParseLoopConfig(CustomTestCase):
    def test_off(self):
        self.assertIsNone(parse_loop_config(None))
        self.assertIsNone(parse_loop_config('{"start":1,"end":3,"k":1}'))

    def test_defaults(self):
        self.assertEqual(
            parse_loop_config('{"start":1,"end":3}'),
            LoopConfig(
                start=1,
                end=3,
                k=2,
                mode="block",
                anchor_beta=0.0,
                decode_mode="full",
                cache_strategy="last_iteration",
            ),
        )
        # An integer is a valid anchor_beta.
        self.assertEqual(
            parse_loop_config('{"start":1,"end":3,"anchor_beta":1}').anchor_beta, 1.0
        )

    def test_rejects_bad_configs(self):
        for raw in (
            "{}",
            '{"start":1}',
            '{"start":3,"end":3}',
            '{"start":-1,"end":2}',
            '{"start":1,"end":2,"k":0}',
            '{"start":1,"end":2,"k":2.0}',
            '{"start":1,"end":2,"k":true}',
            '{"start":"1","end":2}',
            '{"start":1,"end":2,"mode":"loop"}',
            '{"start":1,"end":2,"anchor_beta":1.5}',
            '{"start":1,"end":2,"anchor_beta":"0.3"}',
            '{"start":1,"end":2,"decode_mode":"first_n"}',
            '{"start":1,"end":2,"cache_strategy":"none"}',
            '{"start":1,"end":2,"typo":1}',
            "[1, 2]",
            "not json",
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_loop_config(raw)

    def test_windows(self):
        block = TrainingFreeLoop(config=LoopConfig(start=2, end=5, mode="block"))
        layer = TrainingFreeLoop(config=LoopConfig(start=2, end=5, mode="layer"))
        self.assertEqual(block.windows(), [(2, 5)])
        self.assertEqual(layer.windows(), [(2, 3), (3, 4), (4, 5)])


class TestAnchoredEuler(CustomTestCase):
    def test_k2_closed_form(self):
        # x0 + 0.675 * d(x0) + 0.325 * d(h1) for k=2, beta=0.35, where g = x + d(x)
        # and h1 = x0 + d(x0) / 2.
        x0 = torch.tensor([0.3, -1.2], dtype=torch.float64)

        def d(x):
            return torch.sin(x)

        h1 = x0 + d(x0) / 2
        got = anchored_euler(
            x0=x0, first=x0 + d(x0), g=lambda x: x + d(x), k=2, anchor_beta=0.35
        )
        torch.testing.assert_close(got, x0 + 0.675 * d(x0) + 0.325 * d(h1))

    def test_beta_one_is_the_plain_model(self):
        x0 = torch.tensor([0.5], dtype=torch.float64)
        first = torch.tensor([2.0], dtype=torch.float64)
        got = anchored_euler(x0=x0, first=first, g=lambda x: 3 * x, k=3, anchor_beta=1)
        torch.testing.assert_close(got, first)


class TestLoop(CustomTestCase):
    def _run(self, config, mode=ForwardMode.EXTEND, **model_kwargs):
        positions, x = _inputs()
        model = ToyModel(config, **model_kwargs)
        batch = _batch(mode)
        out = model(positions, x.clone(), batch)
        return model, batch, out, x

    def test_block_and_layer_match_the_paper(self):
        for loop_mode in ("block", "layer"):
            for k in (2, 3):
                for by_keyword in (False, True):
                    with self.subTest(mode=loop_mode, k=k, by_keyword=by_keyword):
                        _, _, out, x = self._run(
                            _config(mode=loop_mode, k=k), by_keyword=by_keyword
                        )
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

    def test_layer_costs_count_the_passes_each_layer_runs(self):
        """The PP split balances these costs; they must follow the passes
        the loop actually runs, stash pass included."""
        for loop_mode in ("block", "layer"):
            for k in (2, 3):
                for strategy in ("first", "last", "last_iteration"):
                    config = _config(mode=loop_mode, k=k, cache_strategy=strategy)
                    with self.subTest(mode=loop_mode, k=k, strategy=strategy):
                        model, _, _, _ = self._run(config)
                        calls = model.calls()
                        self.assertEqual(
                            [calls.count(idx) for idx in range(N_LAYERS)],
                            loop_layer_costs(config, num_hidden_layers=N_LAYERS),
                        )

    def test_single_layer_window_block_equals_layer(self):
        _, _, block, _ = self._run(_config(start=3, end=4, mode="block", k=3))
        _, _, layer, _ = self._run(_config(start=3, end=4, mode="layer", k=3))
        torch.testing.assert_close(block, layer)

    def test_window_at_the_stack_edges(self):
        for start, end in ((0, 2), (5, 7), (0, 7)):
            for loop_mode in ("block", "layer"):
                with self.subTest(window=(start, end), mode=loop_mode):
                    _, _, out, x = self._run(
                        _config(start=start, end=end, mode=loop_mode)
                    )
                    expected = _reference(x, start, end, 2, 0.35, loop_mode)
                    torch.testing.assert_close(out, expected)

    def test_decode_loops_by_default(self):
        model, _, out, x = self._run(
            LoopConfig(start=2, end=5, anchor_beta=0.35), ForwardMode.DECODE
        )
        self.assertEqual(model.calls(), [0, 1, 2, 3, 4, 2, 3, 4, 5, 6])
        torch.testing.assert_close(out, _reference(x, 2, 5, 2, 0.35, "block"))

    def test_paged_attention_reads_its_own_kv(self):
        # Like fa3 / decode kernels: write, then attend to the cache. Every
        # iteration sees its own K/V, as in the paper.
        for loop_mode in ("block", "layer"):
            for k in (2, 3):
                with self.subTest(mode=loop_mode, k=k):
                    expected = _reference(_inputs()[1], 2, 5, k, 0.35, loop_mode)
                    for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
                        config = _config(mode=loop_mode, k=k)
                        _, _, out, _ = self._run(config, mode, paged=True)
                        torch.testing.assert_close(out, expected)

    def test_cache_strategies_keep_their_kv(self):
        # "first": each window layer's input on iteration k=1 (the paper's
        # cache=first); "last": its input when the window runs from its
        # output; "last_iteration": its input on iteration k=K, no rewrite.
        for strategy, want in (
            ("first", "first"),
            ("last", "last"),
            ("last_iteration", "iteration"),
        ):
            for loop_mode in ("block", "layer"):
                for k in (2, 3):
                    expected = _expected_cache(
                        _inputs()[1], 2, 5, k, 0.35, loop_mode, want
                    )
                    config = _config(mode=loop_mode, k=k, cache_strategy=strategy)
                    for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
                        for paged in (False, True):
                            with self.subTest(
                                strategy=strategy,
                                mode=mode.name,
                                loop_mode=loop_mode,
                                k=k,
                                paged=paged,
                            ):
                                _, batch, out, x = self._run(config, mode, paged=paged)
                                torch.testing.assert_close(
                                    out, _reference(x, 2, 5, k, 0.35, loop_mode)
                                )
                                self.assertEqual(
                                    sorted(batch.kv_cache), sorted(expected)
                                )
                                for idx, want_kv in expected.items():
                                    torch.testing.assert_close(
                                        batch.kv_cache[idx], want_kv
                                    )

    def test_last_iteration_runs_no_rewrite(self):
        for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
            model, _, _, _ = self._run(_config(cache_strategy="last_iteration"), mode)
            self.assertEqual(model.calls(), [0, 1, 2, 3, 4, 2, 3, 4, 5, 6])

    def test_passthrough_is_the_plain_model(self):
        plain = _reference(_inputs()[1], 0, 0, 1, 0.0, "block")
        for config, mode in (
            (_config(decode_mode="bypass"), ForwardMode.DECODE),
            (_config(), ForwardMode.IDLE),
            (None, ForwardMode.EXTEND),
        ):
            with self.subTest(mode=mode.name, config=config):
                model, _, out, _ = self._run(config, mode)
                self.assertEqual(model.calls(), list(range(N_LAYERS)))
                torch.testing.assert_close(out, plain)

    def test_unvalidated_forward_modes_raise(self):
        for mode in (
            ForwardMode.MIXED,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.PREBUILT,
        ):
            with self.subTest(mode=mode.name), self.assertRaises(NotImplementedError):
                self._run(_config(), mode)

    def test_per_layer_arguments_raise(self):
        # A capture hook at the window's first call site or at a later one:
        # the window would apply it to every layer, or drop it.
        for capture_at in (2, 4):
            with self.subTest(capture_at=capture_at):
                positions, x = _inputs()
                model = ToyModel(_config())
                model.capture_at = capture_at
                with self.assertRaisesRegex(NotImplementedError, "capture_output"):
                    model(positions, x, _batch())
        # Outside the windows, or on a forward that does not loop, it is fine.
        for capture_at, mode, config in (
            (5, ForwardMode.EXTEND, _config()),
            (3, ForwardMode.DECODE, _config(decode_mode="bypass")),
        ):
            with self.subTest(capture_at=capture_at, mode=mode.name):
                positions, x = _inputs()
                model = ToyModel(config)
                model.capture_at = capture_at
                model(positions, x, _batch(mode))

    def test_owed_outputs_match_the_paper(self):
        # Under tensor parallelism a layer returns an owed handle; the window
        # passes it to the residual stream like a tensor.
        returned = []
        for loop_mode in ("block", "layer"):
            with self.subTest(mode=loop_mode):
                positions, x = _inputs()
                model = ToyModel(_config(mode=loop_mode), owed=True)
                layer = model.layers.physical(3)
                forward = layer.forward

                def recording(*args, **kwargs):
                    out = forward(*args, **kwargs)
                    returned.append(out)
                    return out

                layer.forward = recording
                out = model(positions, x.clone(), _batch())
                torch.testing.assert_close(out, _reference(x, 2, 5, 2, 0.35, loop_mode))
        self.assertTrue(returned)
        self.assertTrue(all(isinstance(out, OwedOutput) for out in returned))

    def test_a_layer_returning_more_than_hidden_states_raises(self):
        positions, x = _inputs()
        model = ToyModel(_config())
        layer = model.layers.physical(3)
        forward = layer.forward

        def two_outputs(positions, hidden_states, forward_batch, capture_output=None):
            return forward(positions, hidden_states, forward_batch), None

        layer.forward = two_outputs
        with self.assertRaisesRegex(NotImplementedError, "only its hidden states"):
            model(positions, x, _batch())

    def test_window_ending_at_a_pp_rank_boundary(self):
        # Rank 0 holds layers 0-4 (the window ends at its last layer), rank 1
        # holds 5-6 and keeps the plain list.
        positions, x = _inputs()
        for loop_mode in ("block", "layer"):
            for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
                with self.subTest(loop_mode=loop_mode, mode=mode.name):
                    config = _config(mode=loop_mode)
                    rank0 = ToyModel(config, start_layer=0, end_layer=5)
                    rank1 = ToyModel(config, start_layer=5, end_layer=N_LAYERS)
                    self.assertIsInstance(rank0.layers, LoopedLayerList)
                    self.assertIs(type(rank1.layers), nn.ModuleList)
                    tensors = rank0(positions, x.clone(), _batch(mode))
                    self.assertIn("residual", tensors.tensors)
                    out = rank1(positions, tensors, _batch(mode))
                    torch.testing.assert_close(
                        out, _reference(x, 2, 5, 2, 0.35, loop_mode)
                    )


class TestLayerList(CustomTestCase):
    def _layers(self, n=4, start_layer=0, end_layer=4):
        return [
            ToyLayer(i, []) if start_layer <= i < end_layer else PPMissingLayer()
            for i in range(n)
        ]

    def _looped(self):
        return _layer_list(
            self._layers(),
            loop=_loop(_config(start=1, end=3)),
            num_hidden_layers=4,
            start_layer=0,
            end_layer=4,
        )

    def test_plain_list_without_a_local_window(self):
        for loop, start_layer, end_layer in (
            (None, 0, 4),
            (_loop(_config(start=1, end=2)), 2, 4),
        ):
            with self.subTest(loop=loop is not None):
                layers = _layer_list(
                    self._layers(4, start_layer, end_layer),
                    loop=loop,
                    num_hidden_layers=4,
                    start_layer=start_layer,
                    end_layer=end_layer,
                )
                self.assertIs(type(layers), nn.ModuleList)

    def test_physical_structure_is_unchanged(self):
        plain = _layer_list(
            self._layers(), loop=None, num_hidden_layers=4, start_layer=0, end_layer=4
        )
        looped = self._looped()
        self.assertIsInstance(looped, LoopedLayerList)
        self.assertIsInstance(looped, nn.ModuleList)
        self.assertEqual(list(looped.state_dict()), list(plain.state_dict()))
        self.assertEqual(
            [name for name, _ in looped.named_modules()],
            [name for name, _ in plain.named_modules()],
        )
        self.assertEqual(len(looped), 4)
        self.assertEqual([type(m) for m in looped], [ToyLayer] * 4)
        self.assertEqual([m.idx for m in looped], [0, 1, 2, 3])

    def test_indexing_and_slicing(self):
        looped = self._looped()
        self.assertIsInstance(looped[0], ToyLayer)
        self.assertIsInstance(looped[3], ToyLayer)
        self.assertIsInstance(looped[-1], ToyLayer)
        for index in (1, 2, -2):
            with self.subTest(index=index):
                site = looped[index]
                self.assertIsInstance(site, LayerCallSite)
                self.assertNotIsInstance(site, nn.Module)
                self.assertIs(site.physical, looped.physical(index % 4))
        sliced = looped[1:3]
        self.assertIs(type(sliced), nn.ModuleList)
        self.assertEqual([m.idx for m in sliced], [1, 2])

    def test_call_site_attributes_are_the_physical_layers(self):
        looped = self._looped()
        site, layer = looped[2], looped.physical(2)
        self.assertEqual(site.idx, 2)
        self.assertIs(site.weight, layer.weight)
        site.marker = "set through the call site"
        self.assertEqual(layer.marker, "set through the call site")

    def test_a_window_mixing_forward_signatures_raises(self):
        class OtherLayer(nn.Module):
            def forward(self, positions, hidden_states, forward_batch, extra=None):
                return hidden_states

        layers = self._layers()
        layers[2] = OtherLayer()
        with self.assertRaisesRegex(NotImplementedError, "signatures"):
            _layer_list(
                layers,
                loop=_loop(_config(start=1, end=3)),
                num_hidden_layers=4,
                start_layer=0,
                end_layer=4,
            )


class TestPlanLocalWindows(CustomTestCase):
    def test_windows_and_pp_handoff(self):
        windows = TrainingFreeLoop(config=_config(mode="layer")).windows()
        planned = plan_local_windows(
            windows, num_hidden_layers=N_LAYERS, start_layer=0, end_layer=5
        )
        self.assertEqual(
            [(w.start, w.end, w.hands_off_to_pp) for w in planned],
            [(2, 3, False), (3, 4, False), (4, 5, True)],
        )
        (window,) = plan_local_windows(
            [(2, 5)], num_hidden_layers=N_LAYERS, start_layer=0, end_layer=N_LAYERS
        )
        self.assertFalse(window.hands_off_to_pp)

    def test_window_past_the_last_layer(self):
        with self.assertRaisesRegex(ValueError, "past the last"):
            plan_local_windows(
                [(2, 5)], num_hidden_layers=4, start_layer=0, end_layer=4
            )

    def test_window_across_pp_ranks(self):
        for start_layer, end_layer in ((0, 4), (3, N_LAYERS)):
            with self.subTest(rank=(start_layer, end_layer)):
                with self.assertRaisesRegex(ValueError, "pipeline-parallel"):
                    plan_local_windows(
                        [(2, 5)],
                        num_hidden_layers=N_LAYERS,
                        start_layer=start_layer,
                        end_layer=end_layer,
                    )

    def test_rank_without_the_window(self):
        for windows, start_layer, end_layer in (
            ([(2, 5)], 5, N_LAYERS),
            ([(5, 7)], 0, 5),
        ):
            with self.subTest(windows=windows):
                self.assertEqual(
                    plan_local_windows(
                        windows,
                        num_hidden_layers=N_LAYERS,
                        start_layer=start_layer,
                        end_layer=end_layer,
                    ),
                    (),
                )

    def test_placement_over_every_pp_rank(self):
        # 7 layers on 2 ranks: [0, 3) and [3, 7).
        check_loop_placement(_config(start=3, end=5), num_hidden_layers=7, pp_size=2)
        check_loop_placement(_config(start=1, end=3), num_hidden_layers=7, pp_size=2)
        with self.assertRaisesRegex(ValueError, "pipeline-parallel"):
            check_loop_placement(
                _config(start=2, end=5), num_hidden_layers=7, pp_size=2
            )
        with self.assertRaisesRegex(ValueError, "past the last"):
            check_loop_placement(
                _config(start=2, end=8), num_hidden_layers=7, pp_size=1
            )


def _ranges(partition):
    bounds = list(itertools.accumulate(partition, initial=0))
    return list(zip(bounds, bounds[1:]))


def _stage_costs(costs, partition):
    return [sum(costs[start:end]) for start, end in _ranges(partition)]


def _brute_force_max_cost(costs, pp_size, unsplittable, min_stage_layers):
    """The smallest largest stage cost over every allowed split, or None."""
    num_layers = len(costs)
    cuts = [
        b
        for b in range(1, num_layers)
        if not any(start < b < end for start, end in unsplittable)
    ]
    best = None
    for chosen in itertools.combinations(cuts, pp_size - 1):
        partition = [b - a for a, b in zip((0, *chosen), (*chosen, num_layers))]
        if min(partition) < min_stage_layers:
            continue
        worst = max(_stage_costs(costs, partition))
        best = worst if best is None else min(best, worst)
    return best


class TestPPPartition(CustomTestCase):
    def test_even_partition_matches_get_pp_indices(self):
        """The loop sets SGLANG_PP_LAYER_PARTITION only when its split differs
        from this one, so it must stay get_pp_indices' default split."""
        with mock.patch.dict(os.environ):
            os.environ.pop(PARTITION_ENV, None)
            for num_layers in range(1, 97):
                for pp_size in range(1, min(num_layers, 16) + 1):
                    self.assertEqual(
                        _ranges(get_even_pp_partition(num_layers, pp_size)),
                        [
                            get_pp_indices(num_layers, rank, pp_size)
                            for rank in range(pp_size)
                        ],
                        msg=f"{num_layers=} {pp_size=}",
                    )

    def test_uniform_costs_give_the_even_split(self):
        for num_layers in range(1, 65):
            for pp_size in range(1, min(num_layers, 16) + 1):
                self.assertEqual(
                    get_cost_balanced_pp_partition([1] * num_layers, pp_size),
                    get_even_pp_partition(num_layers, pp_size),
                    msg=f"{num_layers=} {pp_size=}",
                )

    def test_optimal_against_brute_force(self):
        rng = random.Random(0)
        for _ in range(300):
            num_layers = rng.randint(2, 14)
            pp_size = rng.randint(1, min(num_layers, 5))
            costs = [rng.choice((1, 1, 1, 2, 3, 5)) for _ in range(num_layers)]
            start = rng.randrange(num_layers)
            unsplittable = [(start, rng.randint(start + 1, num_layers))]
            kwargs = dict(
                unsplittable=unsplittable, min_stage_layers=rng.choice((1, 2))
            )
            expected = _brute_force_max_cost(costs, pp_size, **kwargs)
            with self.subTest(costs=costs, pp_size=pp_size, **kwargs):
                if expected is None:
                    with self.assertRaisesRegex(ValueError, "cannot split"):
                        get_cost_balanced_pp_partition(costs, pp_size, **kwargs)
                    continue
                partition = get_cost_balanced_pp_partition(costs, pp_size, **kwargs)
                self.assertEqual(len(partition), pp_size)
                self.assertEqual(sum(partition), num_layers)
                self.assertGreaterEqual(min(partition), kwargs["min_stage_layers"])
                self.assertEqual(max(_stage_costs(costs, partition)), expected)
                for bound in itertools.accumulate(partition):
                    self.assertFalse(any(s < bound < e for s, e in unsplittable))

    def test_invalid_inputs_raise(self):
        for costs, unsplittable, message in (
            ([1, 0, 1], (), "positive"),
            ([1] * 4, [(2, 5)], "not inside"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    get_cost_balanced_pp_partition(costs, 2, unsplittable=unsplittable)

    def test_default_split_is_the_even_one_when_it_keeps_the_window(self):
        # 32 layers, [8, 12) on 4 ranks: the even 8/8/8/8 split holds the window.
        config = LoopConfig(start=8, end=12, k=4)
        self.assertEqual(
            loop_pp_layer_partition(config, num_hidden_layers=32, pp_size=4),
            (8, 8, 8, 8),
        )

    def test_default_split_is_nearest_to_even_without_cutting_the_window(self):
        # 24 layers, [10, 14) on 2 ranks: the even split cuts at 12.
        config = LoopConfig(start=10, end=14, k=4)
        partition = loop_pp_layer_partition(config, num_hidden_layers=24, pp_size=2)
        self.assertEqual(max(partition), 14)
        self.assertTrue(partition[0] <= 10 or partition[0] >= 14)

    def test_default_keeps_the_even_split_when_balancing_would_shrink_the_kv_pool(self):
        """Balancing looped compute (12/24) left a smaller KV pool than 18/18
        and was slower once the batch did not fit it, so it is only a hint."""
        config = LoopConfig(start=2, end=6, k=4)
        self.assertEqual(
            loop_pp_layer_partition(config, num_hidden_layers=36, pp_size=2), (18, 18)
        )
        self.assertEqual(
            _compute_balanced_loop_pp_layer_partition(
                config, num_hidden_layers=36, pp_size=2
            ),
            (12, 24),
        )
        with self.assertLogs(training_free_loop_module.logger, level="INFO") as logs:
            training_free_loop_module._log_loop_partition(
                config, partition=(18, 18), num_hidden_layers=36
            )
        self.assertTrue(
            any("SGLANG_PP_LAYER_PARTITION=12,24" in m for m in logs.output)
        )

    def test_compute_balanced_split_gives_the_window_stage_fewer_layers(self):
        # The opt-in hint: the even split's window stage costs 4 * 4 + 4 = 20,
        # the balanced one 16.
        config = LoopConfig(start=8, end=12, k=4)
        partition = _compute_balanced_loop_pp_layer_partition(
            config, num_hidden_layers=32, pp_size=4
        )
        costs = loop_layer_costs(config, num_hidden_layers=32)
        self.assertEqual(partition, (8, 4, 10, 10))
        self.assertEqual(_stage_costs(costs, partition), [8, 16, 10, 10])

    def test_layer_mode_may_split_the_range_between_its_windows(self):
        # mode="layer" loops each layer on its own, so only single-layer
        # windows bind; [8, 16) may span ranks.
        config = LoopConfig(start=8, end=16, k=4, mode="layer")
        partition = _compute_balanced_loop_pp_layer_partition(
            config, num_hidden_layers=32, pp_size=4
        )
        costs = loop_layer_costs(config, num_hidden_layers=32)
        self.assertEqual(max(_stage_costs(costs, partition)), 16)
        self.assertTrue(
            any(8 < bound < 16 for bound in itertools.accumulate(partition))
        )


class TestCallContract(CustomTestCase):
    def test_listed_architectures(self):
        self.assertEqual(
            loopable_call_contract(["GptOssForCausalLM"]).per_layer_args,
            ("capture_output",),
        )
        self.assertEqual(
            loopable_call_contract(["Qwen3MoeForCausalLM"]).per_layer_args,
            ("capture_output", "captured_last_layer_outputs"),
        )
        # Mellum reuses GptOssModel with its own decoder layer; Qwen3-VL passes
        # per-layer deepstack additions; DeepSeek layers return tuples.
        for architectures in (
            ["MellumForCausalLM"],
            ["Qwen3VLForConditionalGeneration"],
            ["DeepseekV3ForCausalLM"],
            [],
        ):
            with self.subTest(architectures=architectures):
                with self.assertRaises(NotImplementedError):
                    loopable_call_contract(architectures)


class TestListedArchitectureLayers(CustomTestCase):
    def test_decoder_layers_take_the_contract_arguments(self):
        # A renamed argument would bypass the per-layer check or the binding.
        import inspect

        from sglang.srt.models.gpt_oss import GptOssDecoderLayer
        from sglang.srt.models.llama import LlamaDecoderLayer
        from sglang.srt.models.qwen2 import Qwen2DecoderLayer
        from sglang.srt.models.qwen3 import Qwen3DecoderLayer
        from sglang.srt.models.qwen3_moe import Qwen3MoeDecoderLayer

        for architecture, layer_cls in (
            ("GptOssForCausalLM", GptOssDecoderLayer),
            ("LlamaForCausalLM", LlamaDecoderLayer),
            ("Qwen2ForCausalLM", Qwen2DecoderLayer),
            ("Qwen3ForCausalLM", Qwen3DecoderLayer),
            ("Qwen3MoeForCausalLM", Qwen3MoeDecoderLayer),
        ):
            with self.subTest(architecture=architecture):
                parameters = inspect.signature(layer_cls.forward).parameters
                contract = loopable_call_contract([architecture])
                for name in (
                    "hidden_states",
                    "forward_batch",
                    *contract.per_layer_args,
                ):
                    self.assertIn(name, parameters)


def _model_config(architecture="GptOssForCausalLM", num_hidden_layers=24):
    """The served model's configuration, as far as the loop reads it, handed
    to ServerArgs in place of loading a checkpoint."""
    return SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[architecture]),
        num_hidden_layers=num_hidden_layers,
    )


class TestStartupValidation(CustomTestCase):
    LOOP = '{"start":12,"end":15,"k":2,"anchor_beta":0.35}'

    def _validate(self, model_config=None, partition=None, **fields):
        """Validate with SGLANG_PP_LAYER_PARTITION set to ``partition`` (unset
        for None); returns the variable as validation leaves it."""
        args = ServerArgs(model_path="dummy", **fields)
        args._model_config = model_config or _model_config()
        with mock.patch.dict(os.environ), self._fresh_process():
            os.environ.pop(PARTITION_ENV, None)
            if partition is not None:
                os.environ[PARTITION_ENV] = partition
            validate_training_free_loop(args)
            return os.environ.get(PARTITION_ENV)

    @staticmethod
    def _fresh_process():
        return mock.patch.object(training_free_loop_module, "_loop_set_partition", None)

    def _validate_in_this_process(self, model_config=None, **fields):
        """Validate without resetting SGLANG_PP_LAYER_PARTITION, as a second
        engine started in the same process would."""
        args = ServerArgs(model_path="dummy", **fields)
        args._model_config = model_config or _model_config()
        validate_training_free_loop(args)
        return os.environ.get(PARTITION_ENV)

    def test_off_reads_no_model_config(self):
        self._validate(model_config=SimpleNamespace())
        # k=1 is the plain model, whatever the model.
        self._validate(
            model_config=SimpleNamespace(),
            training_free_loop='{"start":1,"end":2,"k":1}',
        )

    def test_supported(self):
        self._validate(training_free_loop=self.LOOP)
        self._validate(
            training_free_loop=self.LOOP,
            enable_mixed_chunk=True,
            chunked_prefill_size=-1,
        )

    def test_rejects_bad_configs_and_models(self):
        for fields, model_config, message in (
            (dict(training_free_loop='{"start":1}'), None, "end"),
            (
                dict(training_free_loop=self.LOOP),
                _model_config("MellumForCausalLM"),
                "MellumForCausalLM",
            ),
            (dict(training_free_loop='{"start":20,"end":26}'), None, "past the last"),
        ):
            with (
                self.subTest(fields=fields),
                self.assertRaisesRegex((ValueError, NotImplementedError), message),
            ):
                self._validate(model_config=model_config, **fields)

    def test_pp_split_without_a_partition_keeps_the_window_on_one_rank(self):
        """The even split of 24 layers on 2 ranks cuts [10, 14) at layer 12,
        which refused to start; the loop now picks a split that keeps the
        window on one rank and publishes it for every reader of the split."""
        loop = '{"start":10,"end":14}'
        chosen = self._validate(training_free_loop=loop, pp_size=2)
        self.assertEqual(chosen, "10,14")
        with mock.patch.dict(os.environ, {PARTITION_ENV: chosen}):
            self.assertEqual(get_pp_indices(24, 1, 2), (10, 24))

    def test_pp_split_is_left_alone_when_it_is_already_best(self):
        # The even 12/12 split already holds [12, 15) on one rank at the
        # smallest largest stage cost; pp_size 1 and no loop never split.
        for fields in (
            dict(training_free_loop=self.LOOP, pp_size=2),
            dict(training_free_loop='{"start":10,"end":14}'),
            dict(training_free_loop='{"start":10,"end":14,"k":1}', pp_size=2),
            dict(pp_size=2),
        ):
            with self.subTest(fields=fields):
                self.assertIsNone(self._validate(**fields))

    def test_a_later_engine_in_the_process_does_not_inherit_the_loop_split(self):
        """The split the loop published must not read as a user setting for
        the next engine: it is replaced, or dropped when no longer wanted."""
        loop = '{"start":10,"end":14}'
        with mock.patch.dict(os.environ), self._fresh_process():
            os.environ.pop(PARTITION_ENV, None)
            self.assertEqual(
                self._validate_in_this_process(training_free_loop=loop, pp_size=2),
                "10,14",
            )
            self.assertIsNone(self._validate_in_this_process(pp_size=2))
            self.assertIsNone(
                self._validate_in_this_process(training_free_loop=self.LOOP, pp_size=2)
            )
            self.assertEqual(
                self._validate_in_this_process(training_free_loop=loop, pp_size=2),
                "10,14",
            )
            os.environ[PARTITION_ENV] = "8,16"
            self.assertEqual(
                self._validate_in_this_process(training_free_loop=loop, pp_size=2),
                "8,16",
            )

    def test_an_explicit_partition_wins_and_is_still_checked(self):
        loop = '{"start":10,"end":14}'
        self.assertEqual(
            self._validate(training_free_loop=loop, pp_size=2, partition="8,16"),
            "8,16",
        )
        with self.assertRaisesRegex(ValueError, "pipeline-parallel"):
            self._validate(training_free_loop=loop, pp_size=2, partition="12,12")

    def test_infeasible_pp_split_raises(self):
        # Cuts may only fall at layers 1 and 23: at most three stages.
        with self.assertRaisesRegex(ValueError, "cannot split 24 layers into 4"):
            self._validate(training_free_loop='{"start":1,"end":23}', pp_size=4)

    def test_rejects_unsupported_features(self):
        for fields, message in (
            (dict(speculative_algorithm="EAGLE3"), "speculative decoding"),
            (dict(attn_dp_size=2, tp_size=2), "DP attention"),
            (dict(disaggregation_mode="prefill"), "PD disaggregation"),
            (dict(enable_two_batch_overlap=True), "--enable-two-batch-overlap"),
            (dict(cpu_offload_gb=1), "--cpu-offload-gb"),
            (dict(offload_group_size=2), "--offload-group-size"),
            (
                dict(enable_mixed_chunk=True, chunked_prefill_size=8192),
                "--enable-mixed-chunk",
            ),
            (dict(enable_eplb=True), "--enable-eplb"),
            (
                dict(expert_distribution_recorder_mode="stat"),
                "--expert-distribution-recorder-mode",
            ),
            (dict(enable_torch_compile=True), "--enable-torch-compile"),
            (dict(model_impl="transformers"), "--model-impl transformers"),
            (dict(model_impl="mindspore"), "--model-impl mindspore"),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                self._validate(training_free_loop=self.LOOP, **fields)

    def test_layernorm_sp_rejects_a_window_at_the_stack_entry(self):
        with self.assertRaisesRegex(ValueError, "layer 0"):
            self._validate(
                training_free_loop='{"start":0,"end":2}', enable_layernorm_sp=True
            )
        self._validate(training_free_loop=self.LOOP, enable_layernorm_sp=True)


class TestMakeLayers(CustomTestCase):
    def _layer_fn(self, idx, prefix):
        return ToyLayer(idx, [])

    def test_loop_gives_a_looped_list_with_the_same_names(self):
        plain = make_layers(4, self._layer_fn, prefix="model.layers")
        looped = make_layers(
            4,
            self._layer_fn,
            prefix="model.layers",
            loop=_loop(LoopConfig(start=1, end=3)),
        )
        self.assertIs(type(plain), nn.ModuleList)
        self.assertIsInstance(looped, LoopedLayerList)
        self.assertEqual(list(looped.state_dict()), list(plain.state_dict()))

    def test_validates_the_window(self):
        with self.assertRaisesRegex(ValueError, "past the last"):
            make_layers(4, self._layer_fn, loop=_loop(LoopConfig(start=2, end=6)))

    def test_make_pp_layers_reads_the_server_flag(self):
        for raw, looped in (
            (None, False),
            ('{"start":1,"end":3,"k":1}', False),
            ('{"start":1,"end":3,"k":2}', True),
        ):
            with (
                self.subTest(raw=raw),
                published_topology(training_free_loop=raw) as server_args,
            ):
                server_args._model_config = _model_config(num_hidden_layers=4)
                layers, _, _ = make_pp_layers(4, self._layer_fn, prefix="m.layers")
                self.assertEqual(isinstance(layers, LoopedLayerList), looped)


if __name__ == "__main__":
    unittest.main()
