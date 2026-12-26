"""Training-free loop (layers/utils/training_free_loop.py) run by the looped
layer list make_layers builds (layers/utils/looped_layers.py), on a toy model
whose forward is the plain index loop over its layers. The toy layers keep
their residual in forward_batch.residual_stream and their K/V in
forward_batch.kv_cache."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.arg_groups.validation_hook import validate_training_free_loop
from sglang.srt.configs.loop_plan import build_loop_plan
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layer_boundary.residual.access import from_pp
from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD
from sglang.srt.layers.layer_boundary.residual.post_norm import PostNormAdd
from sglang.srt.layers.layer_boundary.residual.stream import (
    DeclaredSum,
    OwedOutput,
    ResidualStream,
)
from sglang.srt.layers.utils.layer_list import make_layers, make_pp_layers
from sglang.srt.layers.utils.looped_layers import (
    BoundLoop,
    LayerCallContract,
    LayerCallSite,
    LoopedLayerList,
    SequentialExecution,
    loopable_call_contract,
    plan_local_windows,
    with_loop_windows,
)
from sglang.srt.layers.utils.training_free_loop import (
    LoopConfig,
    TrainingFreeLoop,
    anchored_euler,
    check_loop_placement,
    loop_has_recurrent_state,
    parse_loop_config,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

N_LAYERS = 7
CONTRACT = LayerCallContract(per_layer_args=("capture_output",))


def _config(**overrides):
    config = dict(start=2, end=5, k=2, anchor_beta=0.35, decode_mode="full")
    config["cache_strategy"] = "first"
    config.update(overrides)
    return LoopConfig(**config)


def _loop(config):
    return TrainingFreeLoop(config=config, contract=CONTRACT)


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
        block = LoopConfig(start=2, end=5, mode="block")
        layer = LoopConfig(start=2, end=5, mode="layer")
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

    def test_prebound_policy_traverses_only_the_configured_core_twice(self):
        plan = build_loop_plan(4, 1, 3, 2)
        bound = BoundLoop(plan)
        layers = LoopedLayerList(self._layers(), [bound])
        self.assertEqual(layers.extra_repr(), "loop core: [1, 3), passes=2")
        trace = layers.run_loop(
            [],
            forward_batch=_batch(),
            run_layer=lambda layer, step, state: state + [(layer.idx, step.pass_idx)],
        )
        self.assertEqual(trace, [(0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (3, 0)])
        with self.assertRaisesRegex(ValueError, "full stack depth"):
            LoopedLayerList(self._layers(), [bound, bound])

    def test_training_free_execution_is_bound_per_local_window(self):
        loop = _loop(_config(start=1, end=3, mode="layer"))
        layers = _layer_list(
            self._layers(end_layer=3),
            loop=loop,
            num_hidden_layers=4,
            start_layer=0,
            end_layer=3,
        )
        self.assertEqual(layers.extra_repr(), "loop windows: [1, 2), [2, 3)")
        self.assertEqual([binding.offset for binding in layers._loops], [1, 2])
        first, last = (binding.execution for binding in layers._loops)
        self.assertIsInstance(first, TrainingFreeLoop)
        self.assertIsInstance(last, TrainingFreeLoop)
        self.assertFalse(first.hands_off_to_pp)
        self.assertTrue(last.hands_off_to_pp)
        self.assertFalse(loop.hands_off_to_pp)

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
        windows = _config(mode="layer").windows()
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


class TestWindowState(CustomTestCase):
    def test_lagged_mix_uses_entry_weights_and_selected_exit(self):
        from sglang.srt.models import deepseek_v4_boundary as boundary

        class Update:
            bind = None

            def post(self, output, rows, *, next):
                return boundary.mhc.HcState(rows + output, rows.squeeze(-1))

        class Layer(nn.Module):
            def forward(self, hidden_states, forward_batch):
                rows = hidden_states.residual
                output = rows + hidden_states.pre.unsqueeze(-1)
                hidden_states.release()
                stream = residual_batch.stream_of(forward_batch)
                stream.write(rows)
                return stream.record(output, Update())

        x0 = torch.arange(4.0).view(1, 4, 1)
        pre = torch.ones(1, 4)
        x = x0
        for _ in range(3):
            last = x
            x = x + (x + 1) / 3
        expected = 0.35 * (2 * x0 + 1) + 0.65 * x
        for strategy, source in (
            ("first", x0),
            ("last", expected),
            ("last_iteration", last),
        ):
            with self.subTest(strategy=strategy):
                loop = TrainingFreeLoop(
                    config=_config(start=0, end=1, k=3, cache_strategy=strategy),
                    contract=LayerCallContract(read_residual=boundary.read_residual),
                )
                layers = _layer_list(
                    [Layer()],
                    loop=loop,
                    num_hidden_layers=1,
                    start_layer=0,
                    end_layer=1,
                )
                batch = _batch()
                state = residual_batch.set_written(boundary.mhc.HcState(x0, pre), batch)
                result = layers[0](state, batch)
                self.assertIs(result, residual_batch.written_residual(batch))
                torch.testing.assert_close(result.residual, expected)
                torch.testing.assert_close(result.pre, source.squeeze(-1))

    def test_recurrent_slots_and_pending_updates(self):
        """Each evaluation sees the same past. Only the selected pass advances it."""

        class Recurrent(nn.Module):
            def forward(self, hidden_states, forward_batch):
                stream = residual_batch.stream_of(forward_batch)
                stream.write(hidden_states)
                history = forward_batch.history
                history[1].add_(hidden_states)
                return stream.record(history[1], PostNormAdd(torch.square))

        def cache_rows(layer, batch):
            yield torch.tensor([1], dtype=torch.int32), (batch.history,)

        for strategy in ("first", "last", "last_iteration"):
            with self.subTest(strategy=strategy):
                loop = TrainingFreeLoop(
                    config=_config(start=0, end=1, k=3, cache_strategy=strategy),
                    contract=LayerCallContract(cache_rows=cache_rows),
                )
                layers = _layer_list(
                    [Recurrent()],
                    loop=loop,
                    num_hidden_layers=1,
                    start_layer=0,
                    end_layer=1,
                )
                batch = _batch(ForwardMode.DECODE)
                batch.history = torch.tensor([9.0, 0.25, 8.0])
                residual_batch.start(batch)
                for _ in range(2):
                    past = batch.history[1].clone()
                    stream = residual_batch.stream_of(batch)
                    stream.write(torch.tensor(0.1))
                    branch = stream.record(torch.tensor(0.2), PostNormAdd(torch.square))
                    result = layers[0](branch, batch)
                    x0 = torch.tensor(0.14)
                    x = x0
                    for _ in range(3):
                        last = x
                        x = x + (past + x).square() / 3
                    expected = 0.35 * (x0 + (past + x0).square()) + 0.65 * x
                    source = {"first": x0, "last": expected, "last_iteration": last}[
                        strategy
                    ]
                    torch.testing.assert_close(result, expected)
                    torch.testing.assert_close(
                        batch.history, torch.tensor([9.0, past + source, 8.0])
                    )

    def test_recurrent_capture_depends_on_physical_window(self):
        cfg = SimpleNamespace(
            architectures=["NemotronHForCausalLM"], hybrid_override_pattern="ME*EM"
        )
        self.assertFalse(loop_has_recurrent_state('{"start":1,"end":4}', cfg))
        self.assertTrue(loop_has_recurrent_state('{"start":1,"end":5}', cfg))
        self.assertTrue(
            loop_has_recurrent_state('{"start":0,"end":2,"mode":"layer"}', cfg)
        )
        self.assertFalse(loop_has_recurrent_state('{"start":0,"end":2,"k":1}', cfg))
        cfg = SimpleNamespace(
            architectures=["InklingForConditionalGeneration"],
            text_config=SimpleNamespace(use_sconv=True),
        )
        self.assertTrue(loop_has_recurrent_state('{"start":1,"end":2}', cfg))
        cfg.text_config.use_sconv = False
        self.assertFalse(loop_has_recurrent_state('{"start":1,"end":2}', cfg))

    def test_inkling_final_loop_reads_the_written_stream(self):
        """A completed ShortConv window has no second operand for a fused read."""
        from sglang.srt.layers.layer_boundary.residual.short_conv import (
            ShortConvRead,
            ShortConvUpdate,
        )
        from sglang.srt.models import inkling

        class Last(nn.Module):
            mlp_sconv = nn.Identity()

            def forward(
                self, hidden_states, positions, forward_batch, *, log_scaling_tau
            ):
                stream = residual_batch.stream_of(forward_batch)
                stream.write(hidden_states)
                update = ShortConvUpdate(lambda x, pos, batch: x, None, None)
                return stream.record(
                    torch.ones_like(hidden_states), update.bind(forward_batch)
                )

        batch = _batch()
        batch.input_ids = batch.positions = torch.arange(2)
        batch.global_num_token_non_padded_cpu = 2

        class Decoder(nn.Module):
            _eager_final_read = inkling.InklingCausalLLM._eager_final_read
            forward = inkling.InklingCausalLLM.forward

        decoder = Decoder()
        decoder.config = SimpleNamespace(log_scaling_n_floor=None)
        decoder._dflash_layers_to_capture = ()
        decoder._final_read = ShortConvRead()
        decoder.norm = nn.RMSNorm(4)
        with (
            patch.object(inkling, "is_in_prefill_graph_scope", return_value=True),
            patch.object(inkling, "is_in_breakable_cuda_graph", return_value=True),
            patch.object(inkling, "get_forward_batch", return_value=batch),
        ):
            for strategy in ("first", "last", "last_iteration"):
                with self.subTest(strategy=strategy):
                    decoder.layers = _layer_list(
                        [Last()],
                        loop=_loop(_config(start=0, end=1, cache_strategy=strategy)),
                        num_hidden_layers=1,
                        start_layer=0,
                        end_layer=1,
                    )
                    x = torch.ones(2, 4)
                    result = decoder(
                        batch.input_ids, batch.positions, batch, input_embeds=x
                    )
                    torch.testing.assert_close(
                        result, decoder.norm(torch.full_like(x, 2.0))
                    )

    def test_discrete_carry_restarts_at_each_pass(self):
        class WithCarry(nn.Module):
            def forward(self, hidden_states, forward_batch, *, prev_topk_indices):
                return residual_batch.set_written(
                    hidden_states + prev_topk_indices, forward_batch
                ), prev_topk_indices + 1

        loop = TrainingFreeLoop(
            config=_config(start=0, end=2, k=4),
            contract=loopable_call_contract(["HYV4ForCausalLM"]),
        )
        layers = _layer_list(
            [WithCarry(), WithCarry()],
            loop=loop,
            num_hidden_layers=2,
            start_layer=0,
            end_layer=2,
        )
        batch = _batch()
        residual_batch.start(batch)
        x = torch.zeros(2, 3, 4)
        carry = 2
        for i in range(2):
            x, carry = layers[i](x, batch, prev_topk_indices=carry)
        self.assertEqual(carry, 4)
        torch.testing.assert_close(x, torch.full_like(x, 5))


class TestListedArchitectureLayers(CustomTestCase):
    def test_decoder_layers_take_the_contract_arguments(self):
        # A renamed argument would bypass the per-layer check or the binding.
        import inspect

        from sglang.srt.models.beam import BeamDecoderLayer
        from sglang.srt.models.deepseek_v4 import DeepseekV4CudaDecoderLayer
        from sglang.srt.models.ergo import ErgoBlock
        from sglang.srt.models.gpt_oss import GptOssDecoderLayer
        from sglang.srt.models.hunyuan_v4 import HYV4DecoderLayer
        from sglang.srt.models.inkling import InklingDecoderLayer
        from sglang.srt.models.llama import LlamaDecoderLayer
        from sglang.srt.models.mimo_v2 import MiMoV2DecoderLayer
        from sglang.srt.models.muse_glimmer import MuseGlimmerDecoderLayer
        from sglang.srt.models.nemotron_h import Layers
        from sglang.srt.models.qwen2 import Qwen2DecoderLayer
        from sglang.srt.models.qwen3 import Qwen3DecoderLayer
        from sglang.srt.models.qwen3_moe import Qwen3MoeDecoderLayer

        for architecture, layer_cls in (
            ("BeamForCausalLM", BeamDecoderLayer),
            ("DeepseekV4ForCausalLM", DeepseekV4CudaDecoderLayer),
            ("ErgoForCausalLM", ErgoBlock),
            ("HYV4ForCausalLM", HYV4DecoderLayer),
            ("InklingForConditionalGeneration", InklingDecoderLayer),
            ("MiMoV2ForCausalLM", MiMoV2DecoderLayer),
            ("MiMoV2FlashForCausalLM", MiMoV2DecoderLayer),
            ("MuseGlimmerForCausalLM", MuseGlimmerDecoderLayer),
            ("MuseGlimmerForConditionalGeneration", MuseGlimmerDecoderLayer),
            *(("NemotronHForCausalLM", layer) for layer in Layers),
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

    def _validate(self, model_config=None, **fields):
        args = ServerArgs(model_path="dummy", **fields)
        args._model_config = model_config or _model_config()
        validate_training_free_loop(args)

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

    def test_deepseek_v41_window_constraints(self):
        from sglang.srt.arg_groups import deepseek_v4_hook

        model = _model_config("DeepseekV4ForCausalLM", num_hidden_layers=40)
        hf = model.hf_config
        hf.model_type = "deepseek_v41"
        hf.engram_layer_ids = [1, 14]
        hf.kv_source_layer_ids = [2, 8, 14, 20]
        hf.index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]
        hf.compress_ratios = [0] * 2 + [2] * 18 + [1] * 20
        with patch.object(
            deepseek_v4_hook, "get_platform", return_value=SimpleNamespace(is_cuda=True)
        ):
            self._validate(model, training_free_loop='{"start":36,"end":40}')
            self._validate(
                model, training_free_loop='{"start":35,"end":40,"mode":"layer"}'
            )
            for raw, reason in (
                ('{"start":1,"end":2}', "Engram"),
                ('{"start":8,"end":9}', "ratio-2"),
                ('{"start":35,"end":40}', "index source"),
            ):
                with self.assertRaisesRegex(ValueError, reason):
                    self._validate(model, training_free_loop=raw)
            hf.model_type = "deepseek_v4"
            with self.assertRaisesRegex(ValueError, "DeepSeek-V4.1"):
                self._validate(model, training_free_loop=self.LOOP)

    def test_rejects_bad_configs_and_models(self):
        for fields, model_config, message in (
            (dict(training_free_loop='{"start":1}'), None, "end"),
            (
                dict(training_free_loop=self.LOOP),
                _model_config("MellumForCausalLM"),
                "MellumForCausalLM",
            ),
            (dict(training_free_loop='{"start":20,"end":26}'), None, "past the last"),
            (
                dict(training_free_loop='{"start":10,"end":14}', pp_size=2),
                None,
                "pipeline-parallel",
            ),
        ):
            with (
                self.subTest(fields=fields),
                self.assertRaisesRegex((ValueError, NotImplementedError), message),
            ):
                self._validate(model_config=model_config, **fields)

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

    def test_custom_execution_controls_only_the_core(self):
        class BlendPasses:
            def execute(self, *, plan, state, forward_batch, run_pass):
                first = run_pass(state, 0)
                second = run_pass(state, 1)
                return first + forward_batch.scale * second

        layers = make_layers(
            4,
            self._layer_fn,
            loop=BoundLoop(build_loop_plan(4, 1, 3, 2), BlendPasses()),
        )
        plain = make_layers(4, self._layer_fn)
        self.assertEqual(list(layers.state_dict()), list(plain.state_dict()))
        self.assertIs(type(layers), LoopedLayerList)
        self.assertIs(type(layers[1:]), nn.ModuleList)
        self.assertIs(layers[-1], layers.physical(3))

        def run_layer(layer, step, x):
            trace.append((layer.idx, step.step_id))
            return x + layer.weight + step.pass_idx

        for scale in (2, 0):
            trace = []
            out = layers.run_loop(
                torch.tensor(0.0),
                forward_batch=SimpleNamespace(scale=scale),
                run_layer=run_layer,
            )
            self.assertEqual(out.item(), 3 + scale * 5 + 1)
            self.assertEqual(trace, [(0, 0), (1, 1), (2, 2), (1, 3), (2, 4), (3, 5)])

    def test_disjoint_windows_bind_once_and_replay_their_own_physical_layers(self):
        bindings = []

        class Replay:
            contract = LayerCallContract()

            def bind_window(self, window):
                bindings.append((window.start, window.end))
                return self

            def windows(self):
                return [(1, 3), (4, 6)]

            def should_loop(self, forward_batch):
                return forward_batch.repeat

            def execute(self, *, plan, state, forward_batch, run_pass):
                return run_pass(run_pass(state, 0), 0)

        class Record(nn.Module):
            def __init__(self, idx, prefix):
                super().__init__()
                self.idx = idx

            def forward(self, hidden_states, forward_batch):
                forward_batch.trace.append(self.idx)
                return hidden_states + self.idx

        with patch(
            "sglang.srt.layers.utils.looped_layers.build_loop_plan",
            wraps=build_loop_plan,
        ) as build:
            layers = make_layers(7, Record, loop=Replay())
            self.assertIs(type(layers), LoopedLayerList)
            self.assertEqual(build.call_count, 2)
            for repeat in (True, False, True):
                batch = SimpleNamespace(repeat=repeat, trace=[])
                result = torch.tensor(0.0)
                for index in range(len(layers)):
                    result = layers[index](result, batch)
                expected = (
                    [0, 1, 2, 1, 2, 3, 4, 5, 4, 5, 6] if repeat else list(range(7))
                )
                self.assertEqual(batch.trace, expected)
                self.assertEqual(result.item(), sum(expected))
            self.assertEqual(build.call_count, 2)
            self.assertEqual(bindings, [(1, 3), (4, 6)])

    def test_pass_boundaries_are_local_to_each_forward(self):
        def restart(state, batch):
            return state + [batch.marker]

        layers = make_layers(
            1,
            self._layer_fn,
            loop=BoundLoop(build_loop_plan(1, 0, 1, 3), SequentialExecution(restart)),
        )

        def run(marker):
            return layers.run_loop(
                [],
                forward_batch=SimpleNamespace(marker=marker),
                run_layer=lambda layer, step, state: state + [step.pass_idx],
            )

        self.assertEqual(run("a"), [0, "a", 1, "a", 2])
        self.assertEqual(run("b"), [0, "b", 1, "b", 2])

    def test_invalid_pass_cannot_alias_the_last_pass(self):
        class InvalidPass:
            def execute(self, *, plan, state, forward_batch, run_pass):
                return run_pass(state, -1)

        layers = make_layers(
            1,
            self._layer_fn,
            loop=BoundLoop(build_loop_plan(1, 0, 1, 2), InvalidPass()),
        )
        with self.assertRaisesRegex(ValueError, "Invalid loop pass"):
            layers.run_loop(
                None, forward_batch=_batch(), run_layer=lambda *args: self.fail()
            )

    def test_native_plan_rejects_incompatible_stacks(self):
        loop = BoundLoop(build_loop_plan(4, 1, 3, 2))
        with published_topology(training_free_loop='{"start":1,"end":3,"k":2}') as args:
            args._model_config = _model_config(num_hidden_layers=4)
            with self.assertRaisesRegex(ValueError, "training-free"):
                make_pp_layers(4, self._layer_fn, loop=loop)
        with self.assertRaisesRegex(NotImplementedError, "pipeline"):
            make_layers(4, self._layer_fn, loop=loop, pp_rank=0, pp_size=2)
        with self.assertRaisesRegex(ValueError, "depth"):
            make_layers(3, self._layer_fn, loop=loop)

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
