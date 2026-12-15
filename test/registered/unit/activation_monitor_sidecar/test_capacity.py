"""Startup sizing matches packed store accounting for each supported layout."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang_activation_monitor_sidecar.__main__ import log_capacity, main
from sglang_activation_monitor_sidecar.store import PrefixStore

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestCapacity(unittest.TestCase):
    def test_capacity_matches_actual_accounting_and_multiple_probes(self):
        layouts = [
            {},  # MLP passthrough
            {"memory": ((13,), torch.float32), "raw_scores": ((3,), torch.float32)},
            {
                "features": ((7,), torch.bfloat16),
                "keys": ((2, 3), torch.bfloat16),
                "values": ((2, 3), torch.bfloat16),
                "memory": ((13,), torch.float32),
            },
            {
                "sum_u": ((3,), torch.float64),
                "sum_v": ((3,), torch.float64),
                "sum_uv": ((3, 3), torch.float64),
            },
        ]
        for fraction in (0.0, 0.5, 1.0):
            for shapes in ([s] for s in layouts):
                self.check_layout(shapes, fraction)
            self.check_layout(layouts, fraction)

    def check_layout(self, layouts, fraction):
        scorers = [SimpleNamespace(state_shapes=s, outputs=[1, 2, 3]) for s in layouts]
        store = PrefixStore(1 << 20, protected_fraction=fraction)
        self.assertEqual(store.max_bytes, 1 << 20)
        self.assertEqual(store.bytes, 0)
        states = tuple(
            {
                n: torch.zeros((1, *shape), dtype=dtype)
                for n, (shape, dtype) in s.items()
            }
            for s in layouts
        )
        scores = tuple(torch.zeros(1, 3) for _ in layouts)
        capacity = store.capacity_tokens(scorers)
        store.put_batch(b"root", ((1, 1),), 0, [123], states, scores)
        self.assertEqual(capacity, store.max_bytes // store.bytes)
        self.assertEqual(
            PrefixStore(store.bytes - 1, protected_fraction=fraction).capacity_tokens(
                scorers
            ),
            0,
        )
        self.assertEqual(
            PrefixStore(0, protected_fraction=fraction).capacity_tokens(scorers), 0
        )

    def test_small_budgets_and_protected_allowance_match_actual_retained_capacity(self):
        scorer = SimpleNamespace(state_shapes={}, outputs=[1])
        origins = tuple((1, index + 1) for index in range(7))
        for fraction in (0.0, 0.5, 1.0):
            row_bytes = 8 + 512 + (64 if fraction else 0)
            for budget in (
                0,
                1,
                row_bytes - 1,
                row_bytes,
                2 * row_bytes - 1,
                2 * row_bytes,
            ):
                with self.subTest(fraction=fraction, budget=budget):
                    store = PrefixStore(budget, protected_fraction=fraction)
                    self.assertEqual(store.bytes, 0)
                    capacity = store.capacity_tokens([scorer])
                    self.assertEqual(capacity, budget // row_bytes)
                    store.put_batch(
                        b"root",
                        origins,
                        0,
                        list(range(7)),
                        ({},),
                        (torch.arange(7).reshape(7, 1).float(),),
                        page_size=1,
                    )
                    self.assertEqual(store.max_bytes, budget)
                    self.assertEqual(len(store.rows), capacity)
                    self.assertEqual(store.bytes, capacity * row_bytes)
                    self.assertLessEqual(store.bytes, budget)
                    self.assertLessEqual(
                        len(store._protected), int(capacity * fraction)
                    )

    def test_cli_budget_and_fraction_defaults_and_overrides(self):
        scorer = SimpleNamespace(
            compatibility_id="probe", history_window=0, state_shapes={}, outputs=[1]
        )
        cases = (
            ([], 8 << 30, 1 << 30, 0.5, 2 << 30),
            (["--state-store-bytes", str(8 << 30)], 8 << 30, 0, 0.5, 2 << 30),
            (["--state-store-bytes", str(10 << 30)], 9 << 30, 1 << 30, 0.5, 2 << 30),
            (
                ["--input-score-cache-bytes", "0", "--request-state-bytes", "4096"],
                9 << 30,
                0,
                0.5,
                4096,
            ),
            (
                ["--state-store-bytes", "0", "--state-store-protected-fraction", "0"],
                0,
                0,
                0.0,
                2 << 30,
            ),
            (
                [
                    "--state-store-bytes",
                    "2048",
                    "--state-store-protected-fraction",
                    "1",
                    "--input-score-cache-bytes",
                    "512",
                ],
                1536,
                512,
                1.0,
                2 << 30,
            ),
        )
        for options, budget, archive, fraction, request_budget in cases:
            with (
                self.subTest(options=options),
                patch(
                    "sglang_activation_monitor_sidecar.scorers.build_scorer",
                    return_value=scorer,
                ),
                patch(
                    "sglang_activation_monitor_sidecar.service.create_app"
                ) as create_app,
                patch("uvicorn.run") as run,
            ):
                main(["--monitor", "probe=unused", *options])
                service = create_app.call_args.args[0]
                self.assertEqual(service.request_limit, request_budget)
                store = service.store
                self.assertEqual(store.score_blocks.budget, archive)
                self.assertEqual(store.max_bytes, budget)
                self.assertEqual(store.protected_fraction, fraction)
                self.assertEqual(store.bytes, 0)
                run.assert_called_once()

    def test_invalid_protected_fractions_rejected_before_loading_weights(self):
        for fraction in ("-0.1", "1.1", "nan", "inf", "-inf"):
            with (
                self.subTest(fraction=fraction),
                self.assertRaises(SystemExit) as error,
            ):
                main(
                    [
                        "--monitor",
                        "probe=unused",
                        f"--state-store-protected-fraction={fraction}",
                    ]
                )
            self.assertEqual(error.exception.code, 2)

    def test_logs_capacity_and_warns_only_below_configured_capacity(self):
        service = SimpleNamespace(
            store=PrefixStore(5200),
            scorers={"mlp": SimpleNamespace(state_shapes={}, outputs=[1])},
        )
        for expected, warn in ((11, True), (10, False), (9, False), (None, True)):
            with self.assertLogs(
                "sglang_activation_monitor_sidecar.__main__", level="INFO"
            ) as logs:
                log_capacity(service, expected)
            self.assertIn("10 tokens (5200 bytes)", logs.output[0])
            self.assertEqual(any("WARNING" in entry for entry in logs.output), warn)

    def test_negative_engine_capacity_rejected_before_loading_weights(self):
        with self.assertRaises(SystemExit) as error:
            main(["--monitor", "probe=unused", "--engine-cacheable-tokens", "-1"])
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
