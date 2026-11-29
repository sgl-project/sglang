import copy
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.nn import functional as F

from sglang.srt.utils.device import is_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")


class TestJetCacheResolution(CustomTestCase):
    @unittest.skipUnless(is_npu(), "Requires an Ascend NPU")
    def test_npu_jet_uses_its_own_attention_backend(self):
        from sglang.srt.configs.jet_nemotron import JetNemotronConfig
        from sglang.srt.configs.jet_vlm import JetVLMConfig
        from sglang.srt.configs.qwen3_next import Qwen3NextConfig
        from sglang.srt.hardware_backend.npu.attention.ascend_gdn_backend import (
            AscendGDNAttnBackend,
        )
        from sglang.srt.hardware_backend.npu.attention.ascend_jet_block_backend import (
            AscendJetBlockAttnBackend,
        )
        from sglang.srt.layers.attention import attention_registry

        for config, backend_cls in (
            (
                JetNemotronConfig(layer_types=["jet", "attn"]),
                AscendJetBlockAttnBackend,
            ),
            (
                JetVLMConfig(text_config={"layer_types": ["jet", "attn"]}),
                AscendJetBlockAttnBackend,
            ),
            (
                Qwen3NextConfig(num_hidden_layers=2, full_attention_interval=2),
                AscendGDNAttnBackend,
            ),
        ):
            with self.subTest(config=type(config).__name__):
                runner = SimpleNamespace(
                    model_config=SimpleNamespace(
                        hf_config=config, hf_text_config=config.get_text_config()
                    ),
                    use_mla_backend=False,
                    is_draft_worker=False,
                    prefill_attention_backend_str="ascend",
                    decode_attention_backend_str="ascend",
                )
                with (
                    patch(
                        "sglang.srt.layers.attention.linear.utils.resolve_linear_attn_backends"
                    ),
                    patch(
                        "sglang.srt.layers.attention.hybrid_linear_attn_backend.check_cuda_graph_backend",
                        return_value=False,
                    ),
                    patch.object(
                        attention_registry, "_create_linear_attention_backend"
                    ) as create_backend,
                ):
                    backend = attention_registry.attn_backend_wrapper(runner, Mock())
                create_backend.assert_called_once_with(runner, backend_cls)
                self.assertIs(backend.linear_attn_backend, create_backend.return_value)
                self.assertEqual(backend.full_attn_layers, [1])

    def test_npu_jet_selects_extra_buffer_without_disabling_overlap(self):
        from sglang.srt.arg_groups import overrides
        from sglang.srt.arg_groups.mamba_hook import validate_mamba_extra_buffer
        from sglang.srt.runtime_context import override_platform

        for architecture in (
            "JetNemotronForCausalLM",
            "JetVLMForConditionalGeneration",
        ):
            view = SimpleNamespace(
                _model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=[architecture])
                ),
                disable_radix_cache=False,
                disable_overlap_schedule=False,
                linear_attn_backend="triton",
                mamba_radix_cache_strategy="auto",
                page_size=128,
                mamba_track_interval=128,
                speculative_num_draft_tokens=None,
                chunked_prefill_size=None,
            )
            hf_config = view._model_config.hf_config
            with self.subTest(architecture=architecture):
                with override_platform(is_npu=True):
                    self.assertTrue(
                        overrides.supports_mamba_cache_extra_buffer(view, hf_config)
                    )
                    self.assertEqual(
                        overrides._mamba_radix_cache_resolution(view),
                        {
                            "uses_mamba_radix_cache": True,
                            "mamba_radix_cache_strategy": "extra_buffer",
                        },
                    )
                    with patch.object(
                        view, "mamba_radix_cache_strategy", "extra_buffer"
                    ):
                        validate_mamba_extra_buffer(
                            view, hf_config, mamba_cache_chunk_size_of=lambda: 128
                        )
                for is_npu, backend in ((False, "triton"), (True, "flashinfer")):
                    with (
                        override_platform(is_npu=is_npu),
                        patch.object(view, "linear_attn_backend", backend),
                        patch.object(
                            view, "mamba_radix_cache_strategy", "extra_buffer"
                        ),
                        self.assertRaisesRegex(AssertionError, "not supported"),
                    ):
                        validate_mamba_extra_buffer(
                            view, hf_config, mamba_cache_chunk_size_of=lambda: 128
                        )


@unittest.skipUnless(is_npu(), "Requires an Ascend NPU")
class TestJetDynamicConvolution(CustomTestCase):
    def test_ragged_outputs_and_final_states_match_sequence_reference(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_jet_block_backend import (
            AscendJetBlockAttnBackend,
        )
        from sglang.srt.models.jet_nemotron import DynamicShortConvolution

        torch.manual_seed(2026)
        module = DynamicShortConvolution.__new__(DynamicShortConvolution)
        nn.Module.__init__(module)
        module.hidden_size = 8
        module.kernel_size = 4
        module.kernel_generator = nn.Linear(6, 32)
        device_module = copy.deepcopy(module).npu()

        for lengths in ([1, 5, 2], [1, 1, 1], [128, 129]):
            with self.subTest(lengths=lengths):
                x = torch.randn(sum(lengths), 8)
                generator_input = torch.randn(sum(lengths), 6)
                history = torch.randn(len(lengths), 8, 3)
                kernels = module.kernel_generator(generator_input).reshape(-1, 8, 4)
                outputs, final_states = [], []
                start = 0
                for row, length in enumerate(lengths):
                    sequence = torch.cat((history[row].T, x[start : start + length]))
                    for token in range(length):
                        outputs.append(
                            F.silu(
                                (
                                    sequence[token : token + 4].T
                                    * kernels[start + token]
                                ).sum(-1)
                            )
                        )
                    final_states.append(sequence[-3:].T)
                    start += length
                with torch.no_grad():
                    actual = AscendJetBlockAttnBackend._eager_convolution(
                        device_module,
                        x.npu(),
                        conv_state=history.npu(),
                        generator_input=generator_input.npu(),
                        seq_lens=torch.tensor(lengths, device="npu"),
                    )
                for result, reference in zip(actual, (outputs, final_states)):
                    torch.testing.assert_close(
                        result.cpu(), torch.stack(reference), rtol=1e-4, atol=1e-4
                    )

    def test_decode_graph_refreshes_slots_and_checkpoint_mask(self):
        from sglang.kernels.ops.attention.fla.fused_recurrent import (
            fused_recurrent_gated_delta_rule_update,
        )
        from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
            track_mamba_states_if_needed,
        )
        from sglang.srt.hardware_backend.npu.attention.ascend_jet_block_backend import (
            AscendJetBlockAttnBackend,
        )
        from sglang.srt.models.jet_nemotron import DynamicShortConvolution

        torch.manual_seed(42)
        module = DynamicShortConvolution.__new__(DynamicShortConvolution)
        nn.Module.__init__(module)
        module.hidden_size = 8
        module.kernel_size = 4
        module.kernel_generator = nn.Linear(6, 32)
        module = module.npu()
        conv = torch.randn(9, 3, 8, device="npu")
        ssm = torch.randn(9, 2, 4, 4, device="npu")
        x = torch.randn(4, 8, device="npu")
        generator = torch.randn(4, 6, device="npu")
        q, k = torch.randn(2, 4, 2, 4, device="npu").unbind(0)
        g = -torch.rand(4, 2, device="npu")
        beta = torch.rand(4, 2, device="npu")
        slots = torch.full((4,), -1, dtype=torch.int32, device="npu")
        destinations = torch.zeros_like(slots)
        track = torch.zeros_like(slots, dtype=torch.bool)

        def forward():
            values = AscendJetBlockAttnBackend._decode_graph_convolution(
                module, x, generator, conv.transpose(1, 2), slots
            )
            output = fused_recurrent_gated_delta_rule_update(
                q=q.unsqueeze(1),
                k=k.unsqueeze(1),
                v=values.reshape(4, 1, 2, 4),
                g=g.unsqueeze(1),
                beta=beta.unsqueeze(1),
                initial_state_source=ssm,
                initial_state_indices=slots,
            )
            track_mamba_states_if_needed(conv, ssm, slots, track, destinations, 4)
            return output.squeeze(1)

        with torch.no_grad():
            forward()
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, auto_dispatch_capture=True):
                output = forward()
            for live_slots, tracked_row, track_slot in (
                ([1, 3, 5], 1, 7),
                ([5, 2], 0, 8),
            ):
                count = len(live_slots)
                expected_conv = conv.clone()
                expected_ssm = ssm.clone()
                real_slots = torch.tensor(live_slots, dtype=torch.int32, device="npu")
                slots.fill_(-1)
                slots[:count].copy_(real_slots)
                destinations.zero_()
                destinations[tracked_row] = track_slot
                track.zero_()
                track[tracked_row] = True
                x.normal_()
                generator.normal_()
                values, new_state = module(
                    x[:count],
                    conv_state=expected_conv[real_slots.long()].transpose(1, 2),
                    generator_input=generator[:count],
                    seq_lens=torch.ones(count, dtype=torch.long, device="npu"),
                )
                expected_conv[real_slots.long()] = new_state.transpose(1, 2)
                expected = fused_recurrent_gated_delta_rule_update(
                    q=q[:count].unsqueeze(0),
                    k=k[:count].unsqueeze(0),
                    v=values.reshape(1, count, 2, 4),
                    g=g[:count].unsqueeze(0),
                    beta=beta[:count].unsqueeze(0),
                    initial_state_source=expected_ssm,
                    initial_state_indices=real_slots,
                    cu_seqlens=torch.arange(count + 1, dtype=torch.int32, device="npu"),
                ).squeeze(0)
                expected_conv[track_slot].copy_(expected_conv[live_slots[tracked_row]])
                expected_ssm[track_slot].copy_(expected_ssm[live_slots[tracked_row]])
                graph.replay()
                torch.npu.synchronize()
                torch.testing.assert_close(output[:count].cpu(), expected.cpu())
                torch.testing.assert_close(conv.cpu(), expected_conv.cpu())
                torch.testing.assert_close(ssm.cpu(), expected_ssm.cpu())


@unittest.skipUnless(is_npu(), "Requires an Ascend NPU")
class TestJetRecurrentCheckpoints(CustomTestCase):
    def test_checkpoint_restore_matches_uninterrupted_recurrence(self):
        from sglang.kernels.ops.mamba.jet_recurrent import jet_recurrent_update
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            MambaAttnBackendBase,
        )
        from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata

        torch.manual_seed(42)
        lengths = [5, 4, 4]
        chunk_size = 2
        active = [0, 2, 3]
        destinations = [4, 5, -1]
        heads, key_dim, value_dim = 2, 96, 256
        q = torch.randn(1, sum(lengths), heads, key_dim, dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn(1, sum(lengths), heads, value_dim, dtype=torch.bfloat16)
        g = -torch.rand(1, sum(lengths), heads)
        beta = torch.rand(1, sum(lengths), heads, dtype=torch.bfloat16)
        original = torch.randn(6, heads, value_dim, key_dim) * 0.1
        pool = original.npu()
        starts = torch.tensor([0, 5, 9, 13], dtype=torch.int32, device="npu")
        active_slots = torch.tensor(active, dtype=torch.int32, device="npu")
        track_chunk_idx = torch.tensor([1, -1, -1], dtype=torch.int32, device="npu")
        metadata = ForwardMetadata(
            query_start_loc=starts,
            mamba_cache_indices=active_slots,
            has_mamba_track_mask=True,
            track_ssm_h_src=torch.tensor([1], device="npu"),
            track_ssm_h_batch_src=torch.tensor([0], device="npu"),
            track_ssm_h_dst=torch.tensor(destinations[:1], device="npu"),
            track_ssm_final_src=torch.tensor(active[1:2], device="npu"),
            track_ssm_final_dst=torch.tensor(destinations[1:2], device="npu"),
            track_chunk_idx=track_chunk_idx,
        )
        h_track_buf = pool.new_empty((len(lengths), heads, value_dim, key_dim))
        h_track_buf.fill_(123)
        output = jet_recurrent_update(
            q.npu(),
            k.npu(),
            v.npu(),
            g.npu(),
            beta.npu(),
            initial_state_source=pool,
            initial_state_indices=active_slots,
            cu_seqlens=starts,
            use_qk_l2norm_in_kernel=True,
            h_track_buf=h_track_buf,
            track_chunk_idx=track_chunk_idx,
            track_chunk_size=chunk_size,
        )
        torch.testing.assert_close(pool[4:].cpu(), original[4:])
        self.assertTrue((h_track_buf[1:] == 123).all().item())
        MambaAttnBackendBase._track_mamba_state_extend(
            None, None, None, pool, metadata, h_track_buf=h_track_buf
        )
        expected_pool = original.clone()
        expected_output = torch.empty_like(v)
        start = 0
        for row, length in enumerate(lengths):
            state = original[active[row]].clone()
            for token in range(length):
                idx = start + token
                qt, kt = q[0, idx].float(), k[0, idx].float()
                qt = qt / torch.sqrt(qt.square().sum(-1, keepdim=True) + 1e-6)
                kt = kt / torch.sqrt(kt.square().sum(-1, keepdim=True) + 1e-6)
                state = state * g[0, idx].exp()[:, None, None]
                delta = v[0, idx].float() - (state * kt[:, None, :]).sum(-1)
                state = (
                    state
                    + (delta * beta[0, idx].float()[:, None])[:, :, None]
                    * kt[:, None, :]
                )
                expected_output[0, idx] = (
                    state * (qt / math.sqrt(key_dim))[:, None, :]
                ).sum(-1)
                if row == 0 and token + 1 == chunk_size:
                    expected_pool[destinations[0]] = state
            expected_pool[active[row]] = state
            if row == 1:
                expected_pool[destinations[1]] = state
            start += length
        torch.testing.assert_close(output.cpu(), expected_output, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(pool.cpu(), expected_pool, rtol=2e-3, atol=2e-3)
        # Resume row zero from its middle-prefix snapshot. Its suffix must
        # match the original forward, including the final recurrent state.
        resumed = jet_recurrent_update(
            q[:, 2:5].contiguous().npu(),
            k[:, 2:5].contiguous().npu(),
            v[:, 2:5].contiguous().npu(),
            g[:, 2:5].contiguous().npu(),
            beta[:, 2:5].contiguous().npu(),
            initial_state_source=pool,
            initial_state_indices=torch.tensor([4], dtype=torch.int32, device="npu"),
            cu_seqlens=torch.tensor([0, 3], dtype=torch.int32, device="npu"),
            use_qk_l2norm_in_kernel=True,
        )
        torch.testing.assert_close(resumed.cpu(), output[:, 2:5].cpu())
        torch.testing.assert_close(pool[4].cpu(), pool[0].cpu())


@unittest.skipUnless(is_npu(), "Requires an Ascend NPU")
class TestJetPagedSlidingWindow(CustomTestCase):
    def test_backend_paths_include_the_leftmost_key(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
            AscendAttnMaskBuilder,
            ForwardMetadata,
        )
        from sglang.srt.hardware_backend.npu.attention.ascend_jet_block_backend import (
            _AscendJetBlockFullAttnBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        page_size, context_len, window = 128, 1300, 1152
        heads, kv_heads, head_dim = 12, 2, 128
        extend_len = 11
        num_pages = (context_len + page_size - 1) // page_size
        pages = torch.arange(num_pages - 1, -1, -1, dtype=torch.int32)
        key = torch.zeros(
            num_pages, page_size, kv_heads, head_dim, dtype=torch.bfloat16
        )
        value = torch.zeros_like(key)
        # Equal query/key scores give a uniform average over the visible keys.
        # Put a value on each side of the left boundary to catch either error.
        leftmost = context_len - 1 - window
        for position, marker in ((leftmost, window + 1), (leftmost - 1, window * 2)):
            page, offset = divmod(position, page_size)
            value[pages[page], offset] = marker
        key, value = key.npu(), value.npu()

        backend = _AscendJetBlockFullAttnBackend.__new__(_AscendJetBlockFullAttnBackend)
        backend.token_to_kv_pool = SimpleNamespace(
            get_key_buffer=lambda _: key, get_value_buffer=lambda _: value
        )
        backend.ascend_attn_mask_builder = AscendAttnMaskBuilder.__new__(
            AscendAttnMaskBuilder
        )
        backend.ascend_attn_mask_builder.device = torch.device("npu")
        backend.fia_mask = backend.ascend_attn_mask_builder.generate_mask_flag(
            2048
        ).npu()
        backend.page_size = page_size
        backend.use_fia = True
        backend.use_mla = False
        backend.is_hybrid_swa = False
        backend.enable_torch_compile = False
        backend.dense_mla_dcp_target = False
        backend.is_dllm_model = False
        seq_lens = torch.tensor([context_len], dtype=torch.int32)
        backend.forward_metadata = ForwardMetadata(
            block_tables=pages[None].npu(),
            seq_lens=seq_lens.npu(),
            seq_lens_cpu_int=seq_lens,
            seq_lens_cpu_list=[context_len],
            seq_lens_list_cumsum=[extend_len],
        )
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=heads,
            tp_k_head_num=kv_heads,
            tp_v_head_num=kv_heads,
            qk_head_dim=head_dim,
            v_head_dim=head_dim,
            scaling=head_dim**-0.5,
            sliding_window_size=window,
            is_cross_attention=False,
        )
        decode = SimpleNamespace(batch_size=1)
        extend = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.EXTEND,
            attn_cp_metadata=None,
            global_num_token_non_padded_cpu=extend_len,
        )
        query = torch.zeros(
            extend_len, heads * head_dim, dtype=torch.bfloat16, device="npu"
        )
        # BF16 rounds the boundary marker before the average.
        marker = torch.tensor(window + 1, dtype=torch.bfloat16).float()
        expected = (marker / (window + 1)).expand(heads * head_dim)
        for forward, q, batch, graph_mode in (
            (backend.forward_decode, query[-1:], decode, False),
            (backend.forward_extend, query, extend, False),
            (backend.forward_decode, query[-1:], decode, True),
        ):
            backend.graph_mode = graph_mode
            backend.forward_metadata.seq_lens_cpu_int = None if graph_mode else seq_lens
            with self.subTest(graph_mode=graph_mode, forward=forward.__name__):
                output = forward(q, None, None, layer, batch, save_kv_cache=False)
                torch.testing.assert_close(
                    output[-1].cpu().float(), expected, rtol=0.02, atol=0.002
                )

    def test_kv_write_uses_window_subpool_locations(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_jet_block_backend import (
            _AscendJetBlockFullAttnBackend,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        backend = _AscendJetBlockFullAttnBackend.__new__(_AscendJetBlockFullAttnBackend)
        backend.runner_ids = SimpleNamespace(window_storage="swa")
        window_loc = torch.tensor([4])
        backend.forward_metadata = SimpleNamespace(swa_out_cache_loc=window_loc)
        write = Mock()
        backend.token_to_kv_pool = SimpleNamespace(set_kv_buffer=write)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, out_cache_loc=torch.tensor([9])
        )
        layer, key, value = object(), torch.zeros(1), torch.ones(1)

        backend._save_jet_kv(layer, batch, key, value)

        write.assert_called_once()
        _, loc, _, _ = write.call_args.args
        self.assertIs(loc.loc, batch.out_cache_loc)
        self.assertIs(loc.window_locs["swa"], window_loc)

    def test_fia_window_matches_reference_with_cached_prefix(self):
        import torch_npu

        torch.manual_seed(21)
        page_size, context_len, window = 128, 1300, 1152
        heads, kv_heads, head_dim = 12, 2, 128
        pages = torch.randperm(11)
        key_pool = torch.randn(11, page_size, kv_heads, head_dim, dtype=torch.bfloat16)
        value_pool = torch.randn_like(key_pool)
        key = key_pool[pages].reshape(-1, kv_heads, head_dim)[:context_len]
        value = value_pool[pages].reshape(-1, kv_heads, head_dim)[:context_len]
        mask = torch.ones(2048, 2048, dtype=torch.bool).triu(1).npu()
        for query_len in (11, 128, context_len):
            with self.subTest(query_len=query_len):
                query = torch.randn(query_len, heads, head_dim, dtype=torch.bfloat16)
                output, _ = torch_npu.npu_fused_infer_attention_score_v2(
                    query=query.npu(),
                    key=key_pool.reshape(11, page_size, -1).npu(),
                    value=value_pool.reshape(11, page_size, -1).npu(),
                    block_table=pages[None].to(dtype=torch.int32, device="npu"),
                    block_size=page_size,
                    input_layout="TND",
                    num_query_heads=heads,
                    num_key_value_heads=kv_heads,
                    actual_seq_qlen=[query_len],
                    actual_seq_kvlen=[context_len],
                    atten_mask=mask,
                    sparse_mode=4,
                    pre_tokens=window,
                    next_tokens=0,
                    softmax_scale=head_dim**-0.5,
                )
                q_positions = torch.arange(context_len - query_len, context_len)[
                    :, None
                ]
                k_positions = torch.arange(context_len)[None, :]
                allowed = (k_positions <= q_positions) & (
                    k_positions >= q_positions - window
                )
                expected = F.scaled_dot_product_attention(
                    query.float().transpose(0, 1)[None],
                    key.float()
                    .repeat_interleave(heads // kv_heads, dim=1)
                    .transpose(0, 1)[None],
                    value.float()
                    .repeat_interleave(heads // kv_heads, dim=1)
                    .transpose(0, 1)[None],
                    attn_mask=allowed,
                )[0].transpose(0, 1)
                torch.testing.assert_close(
                    output.cpu().float(), expected, rtol=2e-2, atol=2e-3
                )


@unittest.skipUnless(is_npu(), "Requires an Ascend NPU")
class TestJetInputLogprobs(CustomTestCase):
    def test_input_topk_uses_native_npu_log_softmax(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_jet_block_backend import (
            _JetInputLogprobProcessor,
        )

        torch.manual_seed(19)
        logits = torch.randn(4, 151936)
        metadata = SimpleNamespace(
            sample_indices_cpu=[3],
            input_logprob_indices_cpu=[0, 1, 2],
            extend_return_top_logprob=True,
            extend_token_ids_logprob=False,
            top_logprobs_nums=[3],
            extend_logprob_pruned_lens_cpu=[3],
            extend_input_logprob_token_ids_gpu=torch.tensor([1, 2, 3], device="npu"),
        )
        processor = _JetInputLogprobProcessor(vocab_size=logits.shape[-1])
        with patch(
            "sglang.srt.layers.logprob_processor.graph_pool_borrow_largest_run",
            side_effect=AssertionError,
        ):
            result, sampled = processor.forward(
                logits.npu(),
                sample_indices=torch.tensor([3], device="npu"),
                input_logprob_indices=torch.tensor([0, 1, 2], device="npu"),
                token_to_seq_idx=[0, 0, 0, 0],
                lm_head=None,
                get_logits_fn=lambda states, *_args, **_kwargs: states,
                logits_metadata=metadata,
            )
        reference = logits.log_softmax(-1)
        torch.testing.assert_close(
            result.token_logprobs.cpu(),
            reference[torch.arange(3), torch.tensor([1, 2, 3])],
        )
        expected_values, expected_indices = reference[:3].topk(3, dim=-1)
        torch.testing.assert_close(
            torch.tensor(result.top_logprobs_val[0]), expected_values
        )
        self.assertEqual(result.top_logprobs_idx[0], expected_indices.tolist())
        torch.testing.assert_close(sampled.cpu(), logits[3:4])


if __name__ == "__main__":
    unittest.main()
