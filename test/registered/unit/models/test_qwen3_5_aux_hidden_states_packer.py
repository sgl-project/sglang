"""Unit tests for Qwen3.5/Qwen3.8 AuxHiddenStatePacker, LogitsProcessor, and BCG buffer reuse."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.configs.qwen3_5 import Qwen3_5TextConfig
from sglang.srt.layers.aux_hidden_states import (
    AuxHiddenStateList,
    AuxHiddenStatePacker,
    pack_aux_hidden_states,
)
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.model_runner_components.misc_utils import (
    resolve_aux_hidden_states_width,
)
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)
from sglang.srt.model_executor.runner_utils.buffers import PrefillInputBuffers
from sglang.srt.models import qwen3_5, qwen3_5_text
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _StubQwen3_5Layer(nn.Module):
    """Minimal decoder layer mirroring Qwen3_5 residual capture semantics.

    Captures a borrowed, subsequently mutated residual tensor before mutating it
    in place, verifying that AuxHiddenStatePacker snapshots values directly into
    its packed column slice without cloning.
    """

    @staticmethod
    def stage_facts(config, layer_id):
        return ()

    def __init__(self, config, layer_id: int, **kwargs) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.delta = float(layer_id + 1) * 0.125

    def forward(
        self,
        positions,
        hidden_states: torch.Tensor,
        forward_batch,
        captured_last_layer_outputs=None,
        **kwargs,
    ) -> torch.Tensor:
        if captured_last_layer_outputs is not None:
            captured_last_layer_outputs.capture(hidden_states, owned=False)
        # Mutate in place to verify prior captures own independent storage.
        hidden_states.add_(self.delta)
        return hidden_states


class _SubclassedQwen3_5(qwen3_5.Qwen3_5ForCausalLM):
    """Subclass overriding forward (like InternS2MobiusForCausalLM) must not advertise packed aux."""

    def forward(self, *args, **kwargs):
        return super().forward(*args, **kwargs)


def _build_qwen3_5_backbone(
    *,
    num_layers: int = 8,
    hidden_size: int = 32,
    dtype: torch.dtype = torch.bfloat16,
    pp_size: int = 1,
    pp_rank: int = 0,
    cls=qwen3_5.Qwen3_5ForCausalLM,
):
    config = Qwen3_5TextConfig(
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        rms_norm_eps=1e-6,
        full_attention_interval=2,
        layer_types=["linear_attention", "full_attention"] * (num_layers // 2),
    )
    stub_types = {
        "attention": _StubQwen3_5Layer,
        "linear_attention": _StubQwen3_5Layer,
    }
    embed = nn.Embedding(config.vocab_size, hidden_size, dtype=dtype)
    torch.manual_seed(0)
    with torch.no_grad():
        embed.weight.copy_(torch.randn_like(embed.weight))

    pp_group = SimpleNamespace(
        world_size=pp_size,
        rank_in_group=pp_rank,
        is_first_rank=(pp_rank == 0),
        is_last_rank=(pp_rank == pp_size - 1),
    )
    with (
        published_topology(tp_size=1, pp_size=pp_size, ranks={"world_rank": pp_rank}),
        get_parallel().override(
            pp_group=pp_group, tp_group=SimpleNamespace(world_size=1)
        ),
        patch.object(cls, "decoder_layer_types", stub_types),
        patch.object(cls, "_build_embed_tokens", return_value=embed),
        patch.object(qwen3_5, "_use_mnnvl_cutedsl_fusion", return_value=False),
    ):
        model = cls(config)
    model.norm = nn.Identity()
    return model, config


def _make_forward_batch(
    *,
    num_tokens: int,
    aux_hidden_states_buffer: torch.Tensor | None = None,
    forward_mode: ForwardMode = ForwardMode.EXTEND,
):
    return SimpleNamespace(
        forward_mode=forward_mode,
        aux_hidden_states_buffer=aux_hidden_states_buffer,
        residual_stream=None,
    )


class TestQwen3_5AuxHiddenStatesPacker(CustomTestCase):
    def test_packed_aux_matches_list_cat_bit_exact_without_clones(self):
        """Captured layers pack directly in ascending layer order, bit-exact for BF16 & FP32."""
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                model, config = _build_qwen3_5_backbone(
                    num_layers=8, hidden_size=32, dtype=dtype
                )
                capture_layers = [1, 3, 5, 7]
                model.set_dflash_layers_to_capture(capture_layers)
                self.assertTrue(model.packs_aux_hidden_states)
                self.assertEqual(
                    model.get_aux_hidden_states_width(),
                    len(capture_layers) * config.hidden_size,
                )

                input_ids = torch.tensor([1, 5, 9, 13, 21, 33], dtype=torch.long)
                positions = torch.arange(input_ids.numel(), dtype=torch.long)
                inputs = model.embed_tokens(input_ids)

                # Reference: compute each layer's pre-layer residual independently.
                ref_captures = AuxHiddenStateList()
                cur = inputs.clone()
                for idx, layer in enumerate(model.layers):
                    if idx in capture_layers:
                        ref_captures.capture(cur, owned=False)
                    cur = cur + layer.delta
                expected_aux = pack_aux_hidden_states(ref_captures)

                fb = _make_forward_batch(num_tokens=input_ids.numel())
                with (
                    patch.object(residual_batch, "start"),
                    patch.object(
                        residual_batch, "final_norm", side_effect=lambda h, *a, **kw: h
                    ),
                    patch.object(
                        torch.Tensor,
                        "clone",
                        side_effect=AssertionError("unexpected aux clone"),
                    ),
                ):
                    hidden, packed_aux = model.forward(
                        input_ids, positions, fb, input_embeds=inputs
                    )

                self.assertIsInstance(packed_aux, torch.Tensor)
                self.assertTrue(torch.equal(packed_aux, expected_aux))
                self.assertTrue(torch.equal(hidden, cur))

    def test_no_capture_returns_plain_hidden_states(self):
        model, _ = _build_qwen3_5_backbone(num_layers=4, hidden_size=16)
        self.assertFalse(model.packs_aux_hidden_states)
        self.assertEqual(model.get_aux_hidden_states_width(), 0)
        input_ids = torch.tensor([0, 1, 2], dtype=torch.long)
        positions = torch.arange(3, dtype=torch.long)
        fb = _make_forward_batch(num_tokens=3)
        with (
            patch.object(residual_batch, "start"),
            patch.object(
                residual_batch, "final_norm", side_effect=lambda h, *a, **kw: h
            ),
        ):
            out = model.forward(input_ids, positions, fb)
        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(out.shape, (3, 16))

    def test_reconfiguring_capture_layers_clears_stale_flags(self):
        model, config = _build_qwen3_5_backbone(num_layers=6, hidden_size=16)
        model.set_dflash_layers_to_capture([1, 3, 5])
        self.assertEqual(model.get_aux_hidden_states_width(), 3 * config.hidden_size)
        model.set_eagle3_layers_to_capture([2, 4])
        self.assertEqual(model.get_aux_hidden_states_width(), 2 * config.hidden_size)
        marked = [
            i
            for i, layer in enumerate(model.layers)
            if getattr(layer, "_is_layer_to_capture", False)
        ]
        self.assertEqual(marked, [2, 4])

    def test_writes_directly_into_shared_forward_batch_buffer(self):
        model, config = _build_qwen3_5_backbone(
            num_layers=6, hidden_size=16, dtype=torch.bfloat16
        )
        model.set_dflash_layers_to_capture([1, 3, 5])
        shared = torch.full(
            (10, 3 * config.hidden_size), float("nan"), dtype=torch.bfloat16
        )

        input_ids = torch.tensor([2, 4, 6, 8], dtype=torch.long)
        positions = torch.arange(4, dtype=torch.long)
        fb = _make_forward_batch(num_tokens=4, aux_hidden_states_buffer=shared[:4])
        with (
            patch.object(residual_batch, "start"),
            patch.object(
                residual_batch, "final_norm", side_effect=lambda h, *a, **kw: h
            ),
        ):
            _, packed_aux = model.forward(input_ids, positions, fb)

        self.assertEqual(packed_aux.data_ptr(), shared.data_ptr())
        self.assertEqual(packed_aux.shape, (4, 3 * config.hidden_size))
        self.assertTrue(shared[4:].isnan().all())

        # Zero-token idle batch works cleanly with 0-row buffer view.
        empty_ids = torch.empty((0,), dtype=torch.long)
        empty_pos = torch.empty((0,), dtype=torch.long)
        fb_empty = _make_forward_batch(
            num_tokens=0,
            aux_hidden_states_buffer=shared[:0],
            forward_mode=ForwardMode.IDLE,
        )
        with (
            patch.object(residual_batch, "start"),
            patch.object(
                residual_batch, "final_norm", side_effect=lambda h, *a, **kw: h
            ),
        ):
            hidden_empty, aux_empty = model.forward(empty_ids, empty_pos, fb_empty)
        self.assertEqual(hidden_empty.shape, (0, config.hidden_size))
        self.assertEqual(aux_empty.shape, (0, 3 * config.hidden_size))

    def test_pp_last_rank_and_subclassed_forward_safety(self):
        # PP > 1 last rank captures only local layers and disables shared decode buffer.
        model_pp, config = _build_qwen3_5_backbone(
            num_layers=8, hidden_size=16, pp_size=2, pp_rank=1
        )
        model_pp.set_eagle3_layers_to_capture([2, 4, 6])
        self.assertEqual(model_pp._num_local_layers_to_capture, 2)
        self.assertFalse(model_pp.packs_aux_hidden_states)
        self.assertEqual(model_pp.get_aux_hidden_states_width(), 0)

        # Subclass overriding forward must not advertise packed aux width.
        sub, _ = _build_qwen3_5_backbone(
            num_layers=4, hidden_size=16, cls=_SubclassedQwen3_5
        )
        sub.set_dflash_layers_to_capture([1, 3])
        self.assertFalse(sub.packs_aux_hidden_states)
        self.assertEqual(sub.get_aux_hidden_states_width(), 0)

    def test_resolve_aux_hidden_states_width_protocol_on_wrappers(self):
        backbone, config = _build_qwen3_5_backbone(num_layers=6, hidden_size=32)
        backbone.set_dflash_layers_to_capture([1, 3, 5])
        expected_width = 3 * config.hidden_size

        # Verify wrapper classes expose get_aux_hidden_states_width matching protocol.
        for wrapper_cls in (
            qwen3_5.Qwen3_5ForConditionalGeneration,
            qwen3_5.Qwen3_5MoeForConditionalGeneration,
            qwen3_5_text.Qwen3_5ForCausalLM,
            qwen3_5_text.Qwen3_5MoeForCausalLM,
        ):
            self.assertTrue(hasattr(wrapper_cls, "get_aux_hidden_states_width"))

        self.assertEqual(
            resolve_aux_hidden_states_width(
                model=backbone,
                spec_algorithm=SpeculativeAlgorithm.DFLASH,
                is_draft_worker=False,
            ),
            expected_width,
        )
        self.assertEqual(
            resolve_aux_hidden_states_width(
                model=backbone,
                spec_algorithm=SpeculativeAlgorithm.DFLASH,
                is_draft_worker=True,
            ),
            0,
        )
        self.assertEqual(
            resolve_aux_hidden_states_width(
                model=backbone,
                spec_algorithm=SpeculativeAlgorithm.EAGLE3,
                is_draft_worker=False,
            ),
            0,
        )


class TestLogitsProcessorPackedAuxModes(CustomTestCase):
    def _run_pruning_and_store(
        self,
        *,
        hidden_states: torch.Tensor,
        aux_hidden_states,
        metadata: LogitsMetadata,
    ):
        (
            pruned_states,
            pruned_before_norm,
            aux_pruned_states,
            sample_indices,
            _,
            _,
        ) = LogitsProcessor._get_pruned_states(
            None, hidden_states, None, aux_hidden_states, metadata
        )
        stored = LogitsProcessor._get_hidden_states_to_store(
            None,
            hidden_states,
            None,
            aux_hidden_states,
            pruned_states,
            pruned_before_norm,
            aux_pruned_states,
            sample_indices,
            metadata,
        )
        return stored, aux_pruned_states

    def test_extend_full_and_last_modes_mixed_lengths_and_logprobs(self):
        torch.manual_seed(7)
        hidden = torch.randn(9, 16, dtype=torch.bfloat16)
        captures = [torch.randn(9, 16, dtype=torch.bfloat16) for _ in range(5)]
        packed = torch.cat(captures, dim=-1)

        # Mixed-length batch [2, 3, 4], without and with input logprobs.
        for return_logprob in (False, True):
            meta_full = LogitsMetadata(
                forward_mode=ForwardMode.EXTEND,
                capture_hidden_mode=CaptureHiddenMode.FULL,
                extend_return_logprob=return_logprob,
                extend_seq_lens=torch.tensor([2, 3, 4], dtype=torch.int64),
                extend_seq_lens_cpu=[2, 3, 4],
                extend_logprob_start_lens_cpu=[0, 1, 4],
            )
            stored_packed, aux_pruned = self._run_pruning_and_store(
                hidden_states=hidden, aux_hidden_states=packed, metadata=meta_full
            )
            stored_list, _ = self._run_pruning_and_store(
                hidden_states=hidden, aux_hidden_states=captures, metadata=meta_full
            )
            # FULL mode returns packed tensor directly with zero pruning work.
            self.assertIs(stored_packed, packed)
            self.assertIsNone(aux_pruned)
            self.assertTrue(torch.equal(stored_packed, stored_list))

            meta_last = LogitsMetadata(
                forward_mode=ForwardMode.EXTEND,
                capture_hidden_mode=CaptureHiddenMode.LAST,
                extend_return_logprob=return_logprob,
                extend_seq_lens=torch.tensor([2, 3, 4], dtype=torch.int64),
                extend_seq_lens_cpu=[2, 3, 4],
                extend_logprob_start_lens_cpu=[0, 1, 4],
            )
            last_packed, _ = self._run_pruning_and_store(
                hidden_states=hidden, aux_hidden_states=packed, metadata=meta_last
            )
            last_list, _ = self._run_pruning_and_store(
                hidden_states=hidden, aux_hidden_states=captures, metadata=meta_last
            )
            self.assertEqual(last_packed.shape, (3, 5 * 16))
            self.assertTrue(torch.equal(last_packed, last_list))
            self.assertTrue(torch.equal(last_packed, packed[torch.tensor([1, 4, 8])]))

            meta_null = LogitsMetadata(
                forward_mode=ForwardMode.EXTEND,
                capture_hidden_mode=CaptureHiddenMode.NULL,
                extend_return_logprob=return_logprob,
                extend_seq_lens=torch.tensor([2, 3, 4], dtype=torch.int64),
                extend_seq_lens_cpu=[2, 3, 4],
                extend_logprob_start_lens_cpu=[0, 1, 4],
            )
            stored_null, aux_pruned_null = self._run_pruning_and_store(
                hidden_states=hidden, aux_hidden_states=packed, metadata=meta_null
            )
            self.assertIsNone(stored_null)
            self.assertIsNone(aux_pruned_null)

    def test_verify_and_decode_full_mode_returns_packed_directly(self):
        hidden = torch.randn(16, 8, dtype=torch.bfloat16)
        captures = [torch.randn(16, 8, dtype=torch.bfloat16) for _ in range(5)]
        packed = torch.cat(captures, dim=-1)
        for mode in (ForwardMode.TARGET_VERIFY, ForwardMode.DECODE):
            meta = LogitsMetadata(
                forward_mode=mode,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )
            stored, aux_pruned = self._run_pruning_and_store(
                hidden_states=hidden, aux_hidden_states=packed, metadata=meta
            )
            self.assertIs(stored, packed)
            self.assertIsNone(aux_pruned)


class TestPrefillAuxBufferAndBcgZeroCopy(CustomTestCase):
    def test_prefill_input_buffers_allocates_optional_aux_hidden_states(self):
        bufs_off = PrefillInputBuffers.create(
            device=torch.device("cpu"),
            max_bs=4,
            max_num_tokens=16,
            cache_loc_dtype=torch.int64,
            is_multimodal=False,
            hidden_size=8,
            dtype=torch.bfloat16,
            enable_mamba_track=False,
            aux_hidden_states_width=0,
        )
        self.assertIsNone(bufs_off.aux_hidden_states)

        bufs_on = PrefillInputBuffers.create(
            device=torch.device("cpu"),
            max_bs=4,
            max_num_tokens=16,
            cache_loc_dtype=torch.int64,
            is_multimodal=False,
            hidden_size=8,
            dtype=torch.bfloat16,
            enable_mamba_track=False,
            aux_hidden_states_width=40,
        )
        self.assertIsNotNone(bufs_on.aux_hidden_states)
        self.assertEqual(bufs_on.aux_hidden_states.shape, (16, 40))
        self.assertEqual(bufs_on.aux_hidden_states.dtype, torch.bfloat16)

    def test_bcg_aliases_preallocated_aux_buffer_and_skips_self_copy(self):
        aux_buf = torch.zeros((16, 40), dtype=torch.bfloat16)
        runner = SimpleNamespace(
            model_runner=SimpleNamespace(token_to_kv_pool=None),
            device_module=torch.cuda,
            buffers=SimpleNamespace(aux_hidden_states=aux_buf),
        )
        runner.cuda_graph_preallocated_output_buffer = lambda out: (
            PrefillCudaGraphRunner.cuda_graph_preallocated_output_buffer(runner, out)
        )
        with (
            published_topology(tp_size=1),
            get_parallel().override(tp_group=SimpleNamespace(world_size=1)),
        ):
            backend = BreakableCudaGraphBackend(runner)

        hidden_out = torch.full((8, 8), 3.0, dtype=torch.bfloat16)
        aux_slice = aux_buf[:8]
        aux_slice.fill_(7.0)

        full_buf = backend._alloc_full_buffer((hidden_out, aux_slice), 16)
        self.assertEqual(full_buf[0].shape, (16, 8))
        self.assertNotEqual(full_buf[0].data_ptr(), hidden_out.data_ptr())
        self.assertIs(full_buf[1], aux_buf)

        # Unrelated tensor is NOT aliased.
        other = torch.zeros((8, 40), dtype=torch.bfloat16)
        self.assertIsNone(runner.cuda_graph_preallocated_output_buffer(other))

        # _copy_output_to_buffer copies hidden_out but skips self-copy on aux_slice.
        copied_ptrs = []
        orig_copy_ = torch.Tensor.copy_

        def track_copy(self_t, src, *args, **kwargs):
            copied_ptrs.append((self_t.data_ptr(), src.data_ptr()))
            return orig_copy_(self_t, src, *args, **kwargs)

        with patch.object(torch.Tensor, "copy_", track_copy):
            backend._copy_output_to_buffer((hidden_out, aux_slice), full_buf, 8)

        self.assertEqual(len(copied_ptrs), 1)
        self.assertEqual(copied_ptrs[0][0], full_buf[0].data_ptr())
        self.assertTrue(torch.equal(full_buf[0][:8], hidden_out))
        self.assertTrue(
            torch.equal(full_buf[1][:8], torch.full((8, 40), 7.0, dtype=torch.bfloat16))
        )


class TestAuxPackerWideCopyEdgeCases(CustomTestCase):
    def test_packer_wide_and_fallback_widths_bit_exact(self):
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        for dev in devices:
            for hidden_size in (3, 4, 8, 16, 32):
                for dtype in (torch.bfloat16, torch.float16, torch.float32):
                    with self.subTest(device=dev, hidden_size=hidden_size, dtype=dtype):
                        xs = [
                            torch.randn(7, hidden_size, dtype=dtype, device=dev)
                            for _ in range(5)
                        ]
                        packer = AuxHiddenStatePacker(5)
                        for x in xs:
                            packer.capture(x, owned=False)
                        packed = packer.finalize()
                        self.assertTrue(torch.equal(packed, torch.cat(xs, dim=-1)))

            # Non-contiguous input view + all uint16 bit patterns + float64 sNaN patterns.
            raw = (
                torch.arange(65536, dtype=torch.int32, device=dev)
                .to(torch.uint16)
                .view(1024, 64)
            )
            snan64 = torch.tensor(
                [0x7FF0000000000001, -0x000FFFFFFFFFFFFF],
                dtype=torch.int64,
                device=dev,
            ).view(torch.uint16)
            raw[0, :8] = snan64
            raw_bf16 = raw.view(torch.bfloat16)
            p = AuxHiddenStatePacker(3)
            p.capture(raw_bf16)
            p.capture(raw_bf16.flip(0))
            # Non-contiguous column view (stride != width).
            p.capture(raw_bf16[:, :64])
            out = p.finalize()
            expected = torch.cat([raw_bf16, raw_bf16.flip(0), raw_bf16], dim=-1)
            self.assertTrue(
                torch.equal(out.view(torch.uint16), expected.view(torch.uint16))
            )


if __name__ == "__main__":
    unittest.main()
