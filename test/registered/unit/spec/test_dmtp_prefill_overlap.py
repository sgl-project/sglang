"""Prefill stream ownership, fallback and per-chunk join contracts."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.dmtp_worker import DMTPWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MODULE = "sglang.srt.speculative.dmtp_worker"


class TestDMTPPrefillOverlap(CustomTestCase):
    def test_serial_and_base_worker_preserve_order(self):
        for cls in (DFlashWorkerV2, DMTPWorkerV2):
            worker = object.__new__(cls)
            worker._prefill_kv_stream = None
            events = []
            worker._append_target_hidden_to_draft_kv_by_loc = (
                lambda **kw: events.append(("append", kw["target_hidden"]))
            )
            with worker._prefill_kv_append(None, target_hidden=7):
                events.append(("mtp", 7))
            self.assertEqual(events, [("append", 7), ("mtp", 7)])

    def test_every_chunk_joins_even_on_failure(self):
        worker = object.__new__(DMTPWorkerV2)
        worker.device = "cuda"
        events = []
        side = Mock()
        main = Mock()
        done = Mock()
        side.wait_stream.side_effect = lambda s: events.append("wait_main")
        done.record.side_effect = lambda s: events.append("record_done")
        main.wait_event.side_effect = lambda e: events.append("join")
        worker._prefill_kv_stream = side
        worker._prefill_kv_done = done

        @contextmanager
        def stream(s):
            self.assertIs(s, side)
            yield

        worker._append_target_hidden_to_draft_kv_by_loc = lambda **kw: events.append(
            "append"
        )
        with (
            patch(f"{MODULE}.torch.cuda.current_stream", return_value=main),
            patch(f"{MODULE}.torch.cuda.stream", stream),
        ):
            for chunk in range(3):
                with worker._prefill_kv_append(None):
                    events.append("mtp")
            with self.assertRaisesRegex(RuntimeError, "native failure"):
                with worker._prefill_kv_append(None):
                    raise RuntimeError("native failure")
            worker._append_target_hidden_to_draft_kv_by_loc = Mock(
                side_effect=RuntimeError("append failure")
            )
            with self.assertRaisesRegex(RuntimeError, "append failure"):
                with worker._prefill_kv_append(None):
                    self.fail("must not run MTP after a failed append")
        self.assertEqual(
            events[:15], ["wait_main", "append", "mtp", "record_done", "join"] * 3
        )
        self.assertEqual(done.record.call_count, 5)
        self.assertEqual(main.wait_event.call_count, 5)
        main.wait_event.assert_called_with(done)
        done.record.assert_called_with(side)

    def test_unsupported_paths_do_not_create_stream(self):
        class Model:
            pass

        class Attention:
            pass

        for case in (
            "off",
            "cpu",
            "hip",
            "unknown",
            "quantized",
            "tp_fc",
            "fused",
            "qkv",
            "eligible",
        ):
            with self.subTest(case=case):
                model = Model()
                model.quantizable = case == "quantized"
                model.fc = torch.nn.Linear(2, 2, dtype=torch.bfloat16)
                model.fc_tp_columns = [0] if case == "tp_fc" else None
                attn = Attention()
                attn.qkv_proj = object()
                model.layers = [SimpleNamespace(self_attn=attn)]
                worker = object.__new__(DMTPWorkerV2)
                worker.device = "cpu" if case == "cpu" else "cuda"
                worker.draft_model = object() if case == "unknown" else model
                worker._use_fused_kv_materialize = case == "fused"
                with (
                    patch.dict(
                        "os.environ",
                        {
                            "SGLANG_OPT_DMTP_PREFILL_OVERLAP": (
                                "0" if case == "off" else "1"
                            )
                        },
                    ),
                    patch(f"{MODULE}.DFlash2DraftModel", Model),
                    patch(f"{MODULE}.DFlashHCAttention", Attention),
                    patch(
                        f"{MODULE}.torch.version.hip", "test" if case == "hip" else None
                    ),
                    patch(
                        f"{MODULE}.can_dflash_slice_qkv_weight",
                        return_value=(case != "qkv", "test"),
                    ),
                    patch(f"{MODULE}.get_stream") as stream,
                    patch(f"{MODULE}.torch.cuda.Event") as event,
                ):
                    worker._init_prefill_kv()
                if case == "eligible":
                    stream.assert_called_once_with("dmtp_prefill_kv")
                    event.assert_called_once_with()
                else:
                    stream.assert_not_called()
                    event.assert_not_called()
                    self.assertIsNone(worker._prefill_kv_stream)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_views_survive_and_join_before_read(self):
        worker = object.__new__(DMTPWorkerV2)
        worker.device = "cuda"
        worker._prefill_kv_stream = torch.cuda.Stream()
        worker._prefill_kv_done = torch.cuda.Event()
        output = torch.empty((128, 64), device="cuda", dtype=torch.bfloat16)
        for chunk in range(3):
            base = torch.full(
                (128, 128), chunk + 1, device="cuda", dtype=torch.bfloat16
            )
            view = base[:, ::2]
            expected = view.clone() * 2

            def append(**kwargs):
                self.assertEqual(torch.cuda.current_stream(), worker._prefill_kv_stream)
                output.copy_(kwargs["target_hidden"] * 2)

            worker._append_target_hidden_to_draft_kv_by_loc = append
            main = torch.cuda.current_stream()
            with worker._prefill_kv_append(None, target_hidden=view):
                self.assertEqual(torch.cuda.current_stream(), main)
                native = view + 3
            del base, view
            observed = output.clone()
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
            self.assertTrue(torch.all(native == chunk + 4))


if __name__ == "__main__":
    unittest.main()
