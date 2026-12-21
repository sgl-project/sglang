import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention.dsa import utils as dsa_utils
from sglang.srt.layers.cp import base as cp_base
from sglang.srt.layers.cp.utils import is_cp_active, prepare_cp_forward
from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import eager_runner as er
from sglang.srt.models.deepseek_nextn import DeepseekModelNextN
from sglang.srt.models.glm4_moe import GlmMoeDsaForCausalLMNextN
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestDraftMetadataPadding(CustomTestCase):
    def run_decode(self, *, sail=True, draft=True, replan=True):
        fb = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=1,
            input_ids=torch.zeros(1, dtype=torch.long),
            req_pool_indices=torch.zeros(1, dtype=torch.long),
            seq_lens=torch.ones(1, dtype=torch.long),
            out_cache_loc=torch.zeros(1, dtype=torch.long),
            seq_lens_sum=1,
        )
        fb.mark_forward_metadata_ready(replan_equivalent=replan)
        fb.batch_size = 8
        fb.input_ids = torch.zeros(8, dtype=torch.long)
        fb.positions = torch.zeros(8, dtype=torch.long)
        fb.req_pool_indices = torch.zeros(8, dtype=torch.long)
        fb.seq_lens = torch.ones(8, dtype=torch.long)
        active = SimpleNamespace(init_forward_metadata=Mock())
        default = SimpleNamespace(init_forward_metadata=Mock())
        output = object()
        model = SimpleNamespace(forward=Mock(return_value=output))
        mr = SimpleNamespace(
            is_draft_worker=draft,
            attn_backend=default,
            model=model,
            _pp_kwargs=lambda _: {},
            device_timer=None,
        )
        runner = SimpleNamespace(
            model_runner=mr,
            load_batch=lambda batch, _: batch,
        )
        with (
            patch.object(er, "get_platform", lambda: SimpleNamespace(is_sail=sail)),
            patch.object(er, "device_timer_ctx", lambda *_: contextlib.nullcontext()),
            forward_context(ForwardContext(attn_backend=active)),
        ):
            result = er.EagerRunner._execute_decode(runner, fb)
        self.assertIs(result, output)
        return fb, active.init_forward_metadata, default.init_forward_metadata

    def test_sail_draft_replans_active_step_after_padding(self):
        fb, active, default = self.run_decode()
        active.assert_called_once_with(fb)
        self.assertEqual(active.call_args.args[0].seq_lens.shape[0], 8)
        default.assert_not_called()

    def test_non_sail_keeps_default_backend(self):
        fb, active, default = self.run_decode(sail=False)
        default.assert_called_once_with(fb)
        active.assert_not_called()

    def test_target_keeps_default_backend(self):
        fb, active, default = self.run_decode(draft=False)
        default.assert_called_once_with(fb)
        active.assert_not_called()

    def test_non_equivalent_wrapper_plan_is_preserved(self):
        _, active, default = self.run_decode(replan=False)
        active.assert_not_called()
        default.assert_not_called()

    def _run_dsa_extend(
        self, *, draft=True, boundary=False, sharing=False, draft_backend="dsa"
    ):
        tokens, padded_tokens = 4001, 4032
        fb = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.arange(tokens),
            positions=torch.arange(tokens),
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([tokens]),
            seq_lens_sum=tokens,
            out_cache_loc=torch.arange(tokens),
            extend_seq_lens=torch.tensor([tokens]),
            extend_seq_lens_cpu=[tokens],
            extend_prefix_lens_cpu=[0],
            global_num_tokens_cpu=[padded_tokens],
            dp_padding_mode=DpPaddingMode.MAX_LEN,
        )
        if draft and boundary and draft_backend != "dsa":
            # Simulate a batch carrying metadata from its CP-enabled target.
            fb.attn_cp_metadata = object()
        backend = SimpleNamespace(prefill_attention_backend_str=draft_backend)

        def plan(batch):
            # Exercise the real DSA row-selection and padding decisions at the
            # backend boundary without launching attention kernels.
            backend.metadata_at_plan = batch.attn_cp_metadata
            backend.cp_active = is_cp_active(batch)
            backend.interleave = dsa_utils.can_dsa_prefill_cp_interleave(batch)
            rows = torch.arange(1, tokens + 1, dtype=torch.int32)
            if backend.interleave:
                rows = cp_base.get_cp_strategy().shard_local_tokens(rows)
            backend.rows = dsa_utils.pad_dsa_cache_seqlens(batch, rows)

        backend.init_forward_metadata = plan
        backend.resolve_prefill_shared_read_ends = lambda _: None
        model = SimpleNamespace(forward=lambda *a, **kw: backend.rows)
        if boundary:
            model.prepare_cp_inputs = (
                GlmMoeDsaForCausalLMNextN.prepare_cp_inputs.__get__(model)
            )
            model.cp_prefill_attention_backends = (
                GlmMoeDsaForCausalLMNextN.cp_prefill_attention_backends
            )
        mr = SimpleNamespace(
            is_draft_worker=draft,
            prefill_attention_backend_str="dsa",
            attn_backend=backend,
            model=model,
            _extend_forward_kwargs=lambda *a: {},
            device_timer=None,
            device="cpu",
        )
        runner = SimpleNamespace(
            model_runner=mr,
            load_batch=lambda batch, _: batch,
            # The CP model boundary needs device collectives; metadata planning
            # above is real, while the model body is replaced with its result.
            _execute_extend_cp=lambda batch, kwargs: backend.rows,
        )
        with (
            get_context().override_server_args(
                tp_size=16,
                attn_cp_size=16,
                enable_prefill_cp=True,
                cp_strategy="interleave",
                attention_backend="dsa",
                device="cpu",
            ),
            get_parallel().override(
                attn_cp_rank=0,
                attn_dcp_size=1,
                enable_cp_tp_group_sharing=sharing,
            ),
            patch.object(cp_base, "_STRATEGY", None),
            # Only checkpoint architecture discovery is stubbed. CP topology,
            # strategy eligibility, runner fallback and DSA padding run normally.
            patch.object(
                dsa_utils,
                "process_model_config",
                return_value=SimpleNamespace(
                    hf_config=SimpleNamespace(
                        architectures=["GlmMoeDsaForCausalLM"],
                        index_topk=2048,
                    )
                ),
            ),
            patch.object(er, "device_timer_ctx", lambda *_: contextlib.nullcontext()),
            forward_context(ForwardContext(attn_backend=backend)),
        ):
            self.assertTrue(is_cp_active(fb))
            result = er.EagerRunner._execute_extend(runner, fb)
            self.assertEqual(get_parallel().attn_cp_size, 16)
            self.assertIsNotNone(cp_base.get_cp_strategy())
        return fb, backend, result

    def test_long_draft_prefill_keeps_full_dsa_rows(self):
        """CP16 target topology must not shard an unsharded EAGLE prefill draft.

        A CP-unaware draft crashed on missing CP metadata; a null guard alone
        also leaves incorrect CP row selection and padding on this same path.
        """
        fb, backend, rows = self._run_dsa_extend()
        self.assertIsNone(fb.attn_cp_metadata)
        self.assertFalse(backend.cp_active)
        self.assertFalse(backend.interleave)
        self.assertEqual(rows.shape[0], 4032)
        torch.testing.assert_close(rows[:4001], torch.arange(1, 4002, dtype=rows.dtype))
        self.assertEqual(rows[4001:].count_nonzero().item(), 0)

    def test_target_and_cp_capable_drafts_keep_local_dsa_rows(self):
        for options in ({"draft": False}, {"boundary": True}, {"sharing": True}):
            with self.subTest(**options):
                fb, backend, rows = self._run_dsa_extend(**options)
                self.assertIsNotNone(fb.attn_cp_metadata)
                self.assertTrue(backend.cp_active)
                self.assertTrue(backend.interleave)
                self.assertEqual(rows.shape[0], 256)
                expected = torch.arange(1, 4002, 16, dtype=rows.dtype)
                torch.testing.assert_close(rows[: expected.numel()], expected)
                self.assertEqual(rows[expected.numel() :].count_nonzero().item(), 0)

    def test_glm_nextn_unsupported_draft_backend_keeps_full_rows(self):
        """A draft with global query offsets must keep the full token batch."""
        for sharing in (False, True):
            with self.subTest(sharing=sharing):
                # Target and cached runner names are DSA, but the installed
                # draft-extend backend is Triton.
                fb, backend, rows = self._run_dsa_extend(
                    boundary=True, draft_backend="triton", sharing=sharing
                )
                self.assertTrue(fb.cp_disabled)
                self.assertIsNone(backend.metadata_at_plan)
                self.assertIsNone(fb.attn_cp_metadata)
                self.assertFalse(backend.cp_active)
                self.assertFalse(backend.interleave)
                self.assertEqual(rows.shape[0], 4032)
                torch.testing.assert_close(
                    rows[:4001], torch.arange(1, 4002, dtype=rows.dtype)
                )
                self.assertEqual(rows[4001:].count_nonzero().item(), 0)

    def test_glm_nextn_prefill_shards_embeddings_and_target_states_together(self):
        """Long GLM drafts must use CP without mixing token rows.

        Exercise the real model hook and runner boundary with ragged CP8 rows;
        only the decoder and device collective are replaced with CPU stand-ins.
        """
        tokens, hidden_size = 17, 2
        embeddings = (
            torch.arange(tokens * hidden_size).reshape(tokens, hidden_size).float()
        )
        target_states = embeddings + 100
        observations = []

        class DraftBody(torch.nn.Module):
            embed_input_ids = DeepseekModelNextN.embed_input_ids

            def __init__(self):
                super().__init__()
                self.embed_tokens = torch.nn.Embedding.from_pretrained(embeddings)

            def forward(self, input_ids, positions, batch, input_embeds):
                output = input_embeds + batch.spec_info.hidden_states
                observations.append(
                    (
                        input_ids,
                        positions,
                        input_embeds,
                        batch.spec_info.hidden_states,
                        output,
                    )
                )
                return output

        model = GlmMoeDsaForCausalLMNextN.__new__(GlmMoeDsaForCausalLMNextN)
        torch.nn.Module.__init__(model)
        model.model = DraftBody()
        model.pp_group = SimpleNamespace(is_last_rank=True)
        model.lm_head = None
        model.logits_processor = lambda ids, hidden, head, batch, aux: (ids, hidden)
        runner = SimpleNamespace(model_runner=SimpleNamespace(model=model))
        for rank, provided_embeds in ((0, False), (7, False), (0, True), (7, True)):
            input_embeds = embeddings + 10 if provided_embeds else embeddings
            fb = ForwardBatch(
                forward_mode=ForwardMode.EXTEND,
                batch_size=2,
                input_ids=torch.arange(tokens),
                positions=torch.cat((torch.arange(9), torch.arange(8))),
                req_pool_indices=torch.tensor([0, 1]),
                seq_lens=torch.tensor([9, 8]),
                seq_lens_sum=tokens,
                out_cache_loc=torch.arange(tokens),
                extend_seq_lens=torch.tensor([9, 8]),
                extend_seq_lens_cpu=[9, 8],
                extend_prefix_lens_cpu=[0, 0],
                spec_info=SimpleNamespace(hidden_states=target_states),
            )
            with (
                self.subTest(rank=rank, provided_embeds=provided_embeds),
                get_context().override_server_args(
                    tp_size=8,
                    attn_cp_size=8,
                    enable_prefill_cp=True,
                    cp_strategy="interleave",
                    device="cpu",
                ),
                get_parallel().override(attn_cp_rank=rank),
                patch.object(cp_base, "_STRATEGY", None),
                patch.object(er.torch.cuda, "current_stream", return_value=None),
                patch.object(
                    er,
                    "cp_gather_after_forward",
                    return_value=input_embeds + target_states,
                ) as gather,
            ):
                prepare_cp_forward(fb)
                # The outer NextN forward accepts this kwarg; its body does not.
                kwargs = {"pp_proxy_tensors": None}
                if provided_embeds:
                    kwargs["input_embeds"] = input_embeds
                ids, hidden = er.EagerRunner._execute_extend_cp(runner, fb, kwargs)
                local = observations[-1]
                for actual, full in zip(
                    local[:4], (fb.input_ids, fb.positions, input_embeds, target_states)
                ):
                    expected = torch.zeros_like(actual)
                    rows = full[rank::8]
                    expected[: rows.shape[0]] = rows
                    torch.testing.assert_close(actual, expected)
                    self.assertEqual(actual.shape[0], 8)
                gather.assert_called_once()
                self.assertIs(gather.call_args.args[0], local[4])
                self.assertIs(gather.call_args.args[1], fb)
                self.assertIs(fb.spec_info.hidden_states, target_states)
                self.assertIs(ids, fb.input_ids)
                torch.testing.assert_close(hidden, input_embeds + target_states)


if __name__ == "__main__":
    unittest.main()
