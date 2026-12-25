"""Unit tests for prefill CUDA graph wrapper helpers."""

import unittest
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.model_executor.runner.prefill_cuda_graph_runner as prefill
from sglang.srt.layers.attention.graph_utils import _zero_padded_tokens
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    build_prefill_registry,
)
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
    get_prefill_num_tokens_to_capture,
)
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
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

    def _check_bcg_eager_tail(self, live_embeds):
        live_batch = SimpleNamespace(mm_input_embeds=live_embeds)
        static_batch = SimpleNamespace(
            input_ids=None,
            positions=None,
            mm_input_embeds=None,
        )

        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner._is_full_backend = False
        runner.is_dsv41_model = False
        runner._qwen_bcg_hc_sidechannel = False
        runner._qwen_bcg_mtp_draft = True
        runner._input_embeds_arg_idx = None
        runner.buffer_registry = SimpleNamespace(has_slot=lambda _name: False)
        runner.backend = SimpleNamespace(replay=lambda *_args, **_kwargs: None)
        runner.layer_model = SimpleNamespace(forward=lambda *_args, **_kwargs: None)
        runner.model_runner = SimpleNamespace(
            model=SimpleNamespace(
                forward=lambda _ids, _positions, batch, **_kwargs: batch.mm_input_embeds
            )
        )
        runner._prefill_forward_context = lambda *_args, **_kwargs: nullcontext()

        output = runner._execute_body_capture(
            live_batch,
            static_batch,
            static_num_tokens=1 if live_embeds is not None else 8,
            raw_num_tokens=1,
            shape_key=object(),
        )

        self.assertIs(output, live_embeds)

    def test_mtp_prefill_graph_uses_projected_body_input(self):
        """The draft body must receive the current MTP projection on replay."""

        class DraftBody:
            def forward(self, input_ids, positions, batch, inputs_embeds=None):
                return (
                    input_ids[:, None].float()
                    if inputs_embeds is None
                    else inputs_embeds
                )

        body = DraftBody()

        class DraftModel:
            prefill_graph_body_input_embeds = True

            def forward(self, input_ids, positions, batch):
                projected = input_ids[:, None].float() + batch.spec_info.hidden_states
                return body.forward(input_ids, positions, batch, projected)

        model = DraftModel()
        spec = SimpleNamespace(is_eagle=lambda: True, is_eagle3=lambda: False)
        model_runner = SimpleNamespace(
            model=model,
            model_config=SimpleNamespace(
                is_multimodal=False,
                hf_config=SimpleNamespace(
                    model_type="qwen3_next", architectures=["Qwen3NextForCausalLMMTP"]
                ),
                hidden_size=2,
            ),
            attn_backend=SimpleNamespace(dllm_attention=None),
            lora_manager=None,
            is_generation=True,
            is_draft_worker=True,
            spec_algorithm=spec,
            req_to_token_pool=SimpleNamespace(size=4, row_width=16),
            dtype=torch.float32,
            pp_group=SimpleNamespace(is_first_rank=True),
            get_pp_proxy_topk_size=lambda: None,
            get_pp_proxy_residual_num_blocks=lambda: None,
            get_pp_proxy_dspark_hidden_size=lambda: 0,
            attn_tp_sequence_sharded=lambda _: False,
        )
        prefill_config = SimpleNamespace(
            backend=prefill.Backend.BREAKABLE,
            bs=[4],
            max_context_size=None,
            max_seq_len=16,
        )
        graph_config = SimpleNamespace(prefill=prefill_config)
        exec_config = SimpleNamespace(
            graph=SimpleNamespace(cuda_graph_config=graph_config)
        )
        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)

        def init_base(self, model_runner):
            self.model_runner = model_runner
            self.device = torch.device("cpu")
            self.pp_size = 1
            self.return_hidden_states_mode = prefill.CaptureHiddenMode.NULL

        class RegistryReady(Exception):
            pass

        def init_registry(**kwargs):
            kwargs["share_pool"] = False
            runner.buffer_registry = build_prefill_registry(**kwargs)
            raise RegistryReady

        with (
            patch.object(prefill.BaseCudaGraphRunner, "__init__", init_base),
            patch.object(
                prefill,
                "get_schedule",
                return_value=SimpleNamespace(enable_mixed_chunk=False),
            ),
            patch.object(prefill, "get_exec", return_value=exec_config),
            patch.object(
                prefill,
                "get_parallel",
                return_value=SimpleNamespace(attn_dp_enabled=False),
            ),
            patch.object(prefill, "is_qwen4_exp", return_value=False),
            patch.object(
                prefill, "get_prefill_num_tokens_to_capture", side_effect=lambda x: x
            ),
            patch.object(prefill, "_resolve_deepstack_replay_width", return_value=0),
            patch.object(
                PrefillCudaGraphRunner, "_is_mamba_track_enabled", return_value=False
            ),
            patch.object(prefill.PrefillInputBuffers, "share_buffers"),
            patch.object(prefill, "enable_num_token_non_padded", return_value=False),
            patch.object(prefill, "require_gathered_buffer", return_value=False),
            patch.object(prefill, "is_dsa_enable_prefill_cp", return_value=False),
            patch.object(prefill, "is_mla_cp_enabled", return_value=False),
            patch.object(prefill, "build_prefill_registry", side_effect=init_registry),
            self.assertRaises(RegistryReady),
        ):
            runner.__init__(model_runner)

        self.assertTrue(runner.buffer_registry.has_slot("input_embeds"))
        static_input = runner.buffer_registry.get_slot("input_embeds").slice_for(1, 4)
        capture_batch = SimpleNamespace(input_embeds=static_input)
        capture_kwargs = prefill._build_layer_model_forward_kwargs(
            body, capture_batch, None
        )
        self.assertIs(capture_kwargs["inputs_embeds"], static_input)

        runner.layer_model = body
        runner._input_embeds_arg_idx = 3
        runner._is_full_backend = False
        runner._qwen_bcg_hc_sidechannel = False
        runner.backend = SimpleNamespace(
            replay=lambda *_args, **_kwargs: static_input.clone()
        )
        runner._prefill_forward_context = lambda *_args, **_kwargs: nullcontext()
        for value in (3.0, 7.0):
            batch = SimpleNamespace(
                input_ids=torch.tensor([1, 2, 3, 4]),
                positions=None,
                mm_input_embeds=None,
                spec_info=SimpleNamespace(hidden_states=torch.full((4, 2), value)),
            )
            expected = model.forward(batch.input_ids, batch.positions, batch)
            actual = runner._execute_body_capture(batch, batch, 4, 4, object())
            torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
