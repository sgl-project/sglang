"""Unit tests for prefill CUDA graph wrapper helpers."""

import unittest
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.graph_utils import _zero_padded_tokens
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    build_prefill_registry,
)
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
    _resolve_transformer_layer_model,
    get_prefill_num_tokens_to_capture,
)
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_pp_buffers_and_registry():
    base = torch.zeros(3, dtype=torch.int64)
    buffers = SimpleNamespace(
        **{name: base.clone() for name in ("input_ids", "positions", "out_cache_loc")},
        pp_proxy_tensors={
            key: torch.zeros((3, 2)) for key in ("hidden_states", "residual")
        },
    )
    registry = build_prefill_registry(
        device=base.device,
        max_bs=1,
        max_num_token=len(base),
        cache_loc_dtype=torch.int64,
        share_pool=False,
        source=buffers,
    )
    return buffers, registry


class TestPrefillCudaGraphRunnerHelpers(CustomTestCase):
    def test_full_prefill_prepares_device_metadata_before_attention(self):
        """Full capture records init_forward_metadata_in_graph for every replay."""
        metadata = torch.zeros(2, dtype=torch.int64)
        output = torch.zeros(2, dtype=torch.int64)
        recorded_ops = []
        batch = SimpleNamespace(
            input_ids=torch.tensor([7, 11]),
            positions=torch.tensor([0, 1]),
            seq_lens=torch.tensor([3, 5]),
            global_dp_buffer_len=2,
            global_num_tokens_cpu=[2],
            dp_padding_mode=SimpleNamespace(is_max_len=lambda: True),
        )

        def record_metadata_update(fb):
            def op():
                metadata.copy_(fb.seq_lens)

            recorded_ops.append(op)
            op()

        def record_attention(ids, positions, fb):
            def op():
                output.copy_(ids + metadata)

            recorded_ops.append(op)
            op()
            return output

        backend = SimpleNamespace(init_forward_metadata_in_graph=record_metadata_update)
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._is_full_backend = True
        runner.enable_cp_bcg_capture = False
        runner.model_runner = SimpleNamespace(attn_backend=backend)
        runner.layer_model = SimpleNamespace(forward=record_attention)
        runner._prefill_forward_context = lambda fb: nullcontext()
        runner._capture_pp_proxy_tensors = lambda count: None
        runner._get_layer_model_positions = lambda fb: fb.positions
        runner._uses_eager_prefill_tail = lambda: True
        runner._pack_qwen_bcg_hc_output = lambda out: out
        module = "sglang.srt.model_executor.runner.prefill_cuda_graph_runner"
        with (
            patch(module + ".set_dp_buffer_len"),
            patch(module + ".set_is_extend_in_batch"),
        ):
            # Capture records metadata init before attention into the graph.
            torch.testing.assert_close(
                runner._run_forward(batch, 2), torch.tensor([10, 16])
            )
            assert len(recorded_ops) == 2

            # Replay mutates static buffers in place and replays recorded ops
            # without re-entering Python _run_forward.
            batch.seq_lens.add_(2)
            metadata.zero_()
            for op in recorded_ops:
                op()
            torch.testing.assert_close(output, torch.tensor([12, 18]))

            # Breakable capture retains metadata prepared by its own lifecycle
            # and does not invoke init_forward_metadata_in_graph.
            recorded_ops.clear()
            runner._is_full_backend = False
            metadata.fill_(19)
            torch.testing.assert_close(
                runner._run_forward(batch, 2), torch.tensor([26, 30])
            )
            assert len(recorded_ops) == 1

    def test_attention_padding_respects_cuda_moe_and_quantization(self):
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._is_full_backend = True
        runner.attention_layers = []
        runner.moe_fusions = []
        runner.dsa_indexers = None
        runner.mha_companion_layers = None
        for cuda, moe_layers, quant_config, quantization, zero_tail in (
            (True, [], None, None, False),
            (True, [None, None], None, None, False),
            (True, [None, object()], None, None, True),
            (True, [], object(), None, True),
            (True, [], None, "fp8", True),
            (False, [], None, None, True),
            (False, [None, object()], None, None, True),
        ):
            with self.subTest(
                cuda=cuda,
                moe_layers=moe_layers,
                quant_config=quant_config,
                quantization=quantization,
            ):
                runner.model_runner = SimpleNamespace(
                    attn_backend=object(),
                    model_config=SimpleNamespace(quantization=quantization),
                )
                runner.quant_config = quant_config
                runner.moe_layers = moe_layers
                output = torch.ones(4, 2)
                with (
                    patch(
                        "sglang.srt.model_executor.runner.prefill_cuda_graph_runner.is_cuda",
                        return_value=cuda,
                    ),
                    runner._prefill_forward_context(
                        SimpleNamespace(
                            moe_num_token_non_padded=lambda: None,
                            moe_dp_real_rows=lambda: None,
                            forward_mode=ForwardMode.EXTEND,
                        ),
                        num_tokens=4,
                        raw_num_tokens=2,
                    ),
                ):
                    _zero_padded_tokens(output, 2)
                torch.testing.assert_close(output[:2], torch.ones(2, 2))
                torch.testing.assert_close(
                    output[2:], torch.zeros(2, 2) if zero_tail else torch.ones(2, 2)
                )

    def test_capture_buckets_keep_tp_shards_equal(self):
        override = get_context().override_server_args(
            enable_two_batch_overlap=False,
        )
        override.install()
        self.addCleanup(override.restore)
        for attn_tp_size, dense_tp_size, expected in (
            (8, 1, [8, 16, 24, 32]),
            (4, 1, [4, 8, 12, 16, 20, 24, 28, 32]),
            (1, 1, [4, 8, 12, 16, 20, 24, 28, 32]),
            (8, None, [4, 8, 12, 16, 20, 24, 28, 32]),
        ):
            with (
                self.subTest(attn_tp_size=attn_tp_size, dense_tp_size=dense_tp_size),
                get_parallel().override(
                    tp_size=8,
                    moe_ep_size=1,
                    moe_dp_size=1,
                    moe_tp_size=8,
                    attn_tp_size=attn_tp_size,
                    attn_dp_size=8 // attn_tp_size,
                    attn_cp_size=1,
                    num_dp_ranks=8 // attn_tp_size,
                    attn_dp_enabled=attn_tp_size < 8,
                    moe_dense_tp_size=dense_tp_size,
                    disable_attn_tp_gather=False,
                    enable_dp_lm_head=True,
                ),
                get_flags().moe.override(a2a_backend=MoeA2ABackend.NONE),
            ):
                buckets = get_prefill_num_tokens_to_capture(list(range(4, 33, 4)))
                self.assertEqual(buckets, expected)
                if dense_tp_size == 1:
                    replay_tokens = PrefillCudaGraphRunner._pad_to_bucket(28, buckets)
                    shards = torch.arange(replay_tokens).tensor_split(attn_tp_size)
                    self.assertEqual(len({shard.numel() for shard in shards}), 1)

    def test_capture_ceiling_rounds_up_for_sequence_sharding(self):
        override = get_context().override_server_args(enable_two_batch_overlap=False)
        override.install()
        self.addCleanup(override.restore)
        with (
            get_parallel().override(
                tp_size=8,
                moe_ep_size=1,
                moe_dp_size=1,
                moe_tp_size=8,
                attn_tp_size=8,
                attn_dp_size=1,
                attn_cp_size=1,
                num_dp_ranks=1,
                attn_dp_enabled=False,
                moe_dense_tp_size=1,
                disable_attn_tp_gather=False,
            ),
            get_flags().moe.override(a2a_backend=MoeA2ABackend.NONE),
        ):
            buckets = get_prefill_num_tokens_to_capture([4, 12, 28])
            self.assertEqual(buckets, [8, 16, 32])
            self.assertEqual(PrefillCudaGraphRunner._pad_to_bucket(28, buckets), 32)

    def test_cp_pp_replay_clears_previous_larger_shard(self):
        # A graph reads its whole CP-local bucket, even when the next PP
        # message carries fewer rows or omits an auxiliary field.
        buffers = SimpleNamespace(
            pp_proxy_tensors={
                "hidden_states": torch.full((8, 2), 41.0),
                "residual": torch.full((8, 3, 2), 42.0),
                "dspark_hidden_states": torch.full((8, 4), 43.0),
            }
        )
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.buffers = buffers
        runner.prefill_cp_bcg_input = SimpleNamespace(bucket_local_tokens={8: 4})
        for rows in (4, 1):
            with self.subTest(received_rows=rows):
                received = PPProxyTensors(
                    {"hidden_states": torch.full((rows, 2), float(rows))}
                )
                if rows == 4:
                    for name in ("residual", "dspark_hidden_states"):
                        received.tensors[name] = torch.full_like(
                            buffers.pp_proxy_tensors[name][:rows], 7.0
                        )
                for name, value in received.tensors.items():
                    buffers.pp_proxy_tensors[name][:rows].copy_(value)
                runner._zero_stale_cp_pp_proxy_rows(received, 8)
                replay_input = buffers.pp_proxy_tensors["hidden_states"][:4]
                torch.testing.assert_close(
                    replay_input[:rows], received["hidden_states"]
                )
                self.assertTrue(torch.all(replay_input[rows:] == 0))
                for name in ("residual", "dspark_hidden_states"):
                    expected = 7.0 if rows == 4 else 0.0
                    self.assertTrue(
                        torch.all(buffers.pp_proxy_tensors[name][:4] == expected)
                    )
        # Clearing a local graph bucket must not modify unrelated capacity.
        self.assertTrue(torch.all(buffers.pp_proxy_tensors["hidden_states"][4:] == 41))

    def test_pp_proxy_stable_buffers_accept_full_and_hidden_only_contracts(self):
        buffers, registry = _make_pp_buffers_and_registry()
        full_proxy = PPProxyTensors(
            {
                "hidden_states": torch.full((3, 2), 2.0),
                "residual": torch.full((3, 2), 3.0),
            }
        )
        values = torch.arange(3)
        fill = partial(
            registry.fill_from,
            SimpleNamespace(input_ids=values, positions=values, out_cache_loc=values),
            raw_bs=1,
            padded_bs=1,
            raw_num_tokens=3,
            padded_num_tokens=3,
        )
        fill(pp_proxy_tensors=full_proxy)

        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.buffers = buffers
        runner.model_runner = SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=False)
        )
        capture_proxy = runner._capture_pp_proxy_tensors(3)
        torch.testing.assert_close(capture_proxy.tensors, full_proxy.tensors)
        self.assertEqual(
            capture_proxy["hidden_states"].data_ptr(),
            buffers.pp_proxy_tensors["hidden_states"].data_ptr(),
        )

        hidden_only_proxy = PPProxyTensors({"hidden_states": torch.full((3, 2), 4.0)})
        fill(pp_proxy_tensors=hidden_only_proxy)
        torch.testing.assert_close(
            buffers.pp_proxy_tensors["hidden_states"][:3],
            hidden_only_proxy["hidden_states"],
        )

    def test_nextn_layer_resolution_and_draft_input_embeds_slot_clamping(self):
        nb = SimpleNamespace(decoder=SimpleNamespace(self_attn=object()))
        self.assertIs(_resolve_transformer_layer_model(SimpleNamespace(model=nb)), nb)
        with self.assertRaises(RuntimeError):
            _resolve_transformer_layer_model(SimpleNamespace(model=SimpleNamespace(decoder=object())))  # fmt: skip
        emb = torch.nn.Embedding.from_pretrained(
            torch.tensor([[10.0, 10.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
        )
        buf = torch.full((5, 2), 99.0)
        slot = SimpleNamespace(slice_for=lambda _b, n: buf[:n])
        mr = SimpleNamespace(is_draft_worker=True, model=SimpleNamespace(get_input_embeddings=lambda: emb))  # fmt: skip
        r = SimpleNamespace(_input_embeds_arg_idx=3, buffer_registry=SimpleNamespace(get_slot=lambda _: slot), model_runner=mr)  # fmt: skip
        fill = PrefillCudaGraphRunner._fill_input_embeds_slot
        txt_ids = torch.tensor([2, -5, 10**12, 999, -999])
        fill(r, (txt_ids,), {}, 5, 3)
        torch.testing.assert_close(buf, torch.tensor([[2.0] * 2, [10.0] * 2, [10.0] * 2, [0.0] * 2, [0.0] * 2]))  # fmt: skip
        mm, ids = torch.tensor([[5.0, 6.0], [7.0, 8.0], [0.0, 0.0]]), torch.tensor([10**12, 10**12 + 1, 2, 999, 999])  # fmt: skip
        lm = SimpleNamespace(forward=None, embed_tokens=emb)
        mr.pp_group, mr.model.forward = SimpleNamespace(is_first_rank=True), lambda i, p, b, **_k: lm.forward(i, p, b)  # fmt: skip
        r.__dict__.update(is_dsv41_model=False, _qwen_bcg_hc_sidechannel=False, _use_draft_input_embeds=False, _attention_breaks=(), layer_model=lm, backend=SimpleNamespace(replay=lambda *_a, **_k: buf.clone()), _prefill_forward_context=lambda *_a, **_k: nullcontext(), _fill_input_embeds_slot=partial(fill, r), _restore_qwen_bcg_hc_output=lambda o: o)  # fmt: skip
        r.buffer_registry.has_slot = lambda n: n == "input_embeds"
        for mr.model in (mr.model, SimpleNamespace(model=lm, forward=mr.model.forward)):
            for r._is_full_backend in (False, True):
                buf.fill_(99.0)
                tl, ts = (SimpleNamespace(input_ids=txt_ids, positions=torch.arange(5), attn_tp_sequence_sharded=False, mm_input_embeds=None, forward_mode=ForwardMode.EXTEND, contains_mm_inputs=lambda: False) for _ in (0, 1))  # fmt: skip
                PrefillCudaGraphRunner._execute_body_capture(r, PrefillCudaGraphRunner._eager_tail_batch(r, tl, ts), ts, 5, 3, None)  # fmt: skip
                torch.testing.assert_close(buf, torch.tensor([[2.0] * 2, [10.0] * 2, [10.0] * 2, [0.0] * 2, [0.0] * 2]))  # fmt: skip
                buf.fill_(99.0)
                lv, st = (SimpleNamespace(input_ids=ids, positions=torch.arange(5), attn_tp_sequence_sharded=False, mm_input_embeds=m, forward_mode=ForwardMode.EXTEND, contains_mm_inputs=lambda: True, extend_start_loc=torch.tensor([0]), extend_seq_lens=torch.tensor([3])) for m in (mm, None))  # fmt: skip
                PrefillCudaGraphRunner._execute_body_capture(r, PrefillCudaGraphRunner._eager_tail_batch(r, lv, st), st, 5, 3, None)  # fmt: skip
                torch.testing.assert_close(buf, torch.tensor([[5.0, 6.0], [7.0, 8.0], [2.0, 2.0], [0.0] * 2, [0.0] * 2]))  # fmt: skip
        r.layer_model = SimpleNamespace(forward=None)
        mr.model = SimpleNamespace(model=r.layer_model)
        with self.assertRaises(AssertionError):
            fill(r, (txt_ids,), {}, 5, 3)

    def test_cuda_graph_backend_precedence_and_warnings(self):
        import logging

        import msgspec

        from sglang.srt.arg_groups.cuda_graph_hook import parse_cuda_graph_config
        from sglang.srt.arg_groups.overrides import resolution_result
        from sglang.srt.model_executor.cuda_graph_config import Backend as B

        p0, d0 = (
            {"disable_prefill_cuda_graph": True},
            {"disable_decode_cuda_graph": True},
        )
        d1 = {**d0, "cuda_graph_backend_decode": B.FULL}
        cases = (
            (p0, "prefill", B.DISABLED, None),
            ({**p0, "cuda_graph_backend_prefill": B.BREAKABLE}, "prefill", B.BREAKABLE, "--cuda-graph-backend-prefill=breakable"),
            ({**d1, "cuda_graph_config": {"decode": {"backend": B.DISABLED}}}, "decode", B.DISABLED, None),
            ({**d0, "cuda_graph_config": {"decode": {"backend": B.FULL}}}, "decode", B.FULL, "--cuda-graph-config decode.backend=full"),
        )  # fmt: skip
        for fields, phase, exp, warn_s in cases:
            sa = ServerArgs(model_path="dummy")
            for k, v in fields.items():
                msgspec.Struct.__setattr__(sa, k, v)
            if warn_s is None:
                parse_cuda_graph_config(sa)
            else:
                with self.assertLogs("sglang.srt.arg_groups.cuda_graph_hook", level=logging.WARNING) as cm:  # fmt: skip
                    parse_cuda_graph_config(sa)
                self.assertTrue(any(warn_s in m for m in cm.output))
            self.assertEqual(getattr(resolution_result(sa, "cuda_graph_config"), phase).backend, exp)  # fmt: skip


if __name__ == "__main__":
    unittest.main()
