"""Logical-stage seams with real residual bookkeeping and CPU tensor operators."""

import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.distributed.vpp_layout import VPPLayout
from sglang.srt.layers import engram
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layer_boundary.residual.stream import DeclaredSum
from sglang.srt.layers.utils import PPMissingLayer
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.vpp_stage import execute_vpp_stage
from sglang.srt.models import deepseek_v4
from sglang.srt.models import deepseek_v4_boundary as boundary
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.runtime_context import get_forward, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _hasher():
    layout = SimpleNamespace(
        max_ngram_size=2, layer_ids=[1, 5], primes=[[[11]], [[13]]]
    )
    with patch.object(
        engram, "build_compressed_token_map", return_value=(list(range(8)), 8)
    ):
        hasher = engram.EngramHasher(layout, None, 0, 8)
    hasher.init_history(2, "cpu")
    return hasher


def _batch(ids=(1, 2, 3), slot=0):
    ids = torch.tensor(ids)
    return SimpleNamespace(
        input_ids=ids,
        positions=torch.arange(ids.numel()),
        input_ids_global=None,
        forward_mode=ForwardMode.EXTEND,
        residual_stream=None,
        req_pool_indices=torch.tensor([slot]),
        extend_start_loc=torch.tensor([0]),
        extend_seq_lens=torch.tensor([ids.numel()]),
        extend_seq_lens_cpu=[ids.numel()],
        engram_history=None,
        out_cache_loc=None,
        global_num_tokens_cpu=None,
        input_embeds=None,
        replace_embeds=None,
        attn_tp_sequence_sharded=True,
    )


class _Engram(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.layer_hash_index = index

    def forward(self, residual, hashes, batch, **kwargs):
        return residual + hashes[:, 0, None, None]


class _Layer(nn.Module):
    boundary_pre_from_prev = True
    hc_cfg = mhc.HcConfig(2, 4, 1e-5, 1e-6, 4, True, False)

    def __init__(self, layer_id, lagged):
        super().__init__()
        self.layer_id = layer_id
        self.lagged = lagged
        self.completion = None
        self.next_layer = None
        self.engram = (
            _Engram([1, 5].index(layer_id)) if layer_id in (1, 5) and lagged else None
        )

    def forward(self, hidden_states, forward_batch, allow_cross_layer_fusion, **kwargs):
        stream = residual_batch.stream_of(forward_batch)
        stream.check(hidden_states)
        state = boundary.materialize(hidden_states, forward_batch)
        pre = state.pre if self.lagged else None
        # The next layer numerically depends on the lagged weights: dropping
        # hc_pre at a seam changes the result, even if all layers still execute.
        weight = 0 if pre is None else pre[:, :, None]
        rows = state.residual.shape[0] if self.lagged else state.shape[0]
        value = torch.ones(rows, 2, 4) * (self.layer_id + 1) + weight
        update = boundary.HcUpdate(self, False)
        update.post = lambda value, state, **kw: (
            mhc.HcState(
                state.residual + value, torch.full((rows, 2), float(self.layer_id + 1))
            )
            if self.lagged
            else state + value
        )
        update.update = update.post
        if allow_cross_layer_fusion:
            # A fused producer reads the next layer's parameters. At a stage
            # seam construction deliberately left no next local boundary.
            _ = self.next_layer.layer_id
        return stream.record(
            value,
            update,
            declared_sum=(
                DeclaredSum(SumGroup.MOE_OUTPUT, self.completion)
                if self.completion is not None
                else None
            ),
        )


def _model(rank, *, lagged=True, model_type="deepseek_v41"):
    model = deepseek_v4.DeepseekV4Model.__new__(deepseek_v4.DeepseekV4Model)
    nn.Module.__init__(model)
    model.vpp_layout = VPPLayout(8, 2)
    model.vpp_stages = model.vpp_layout.stages_for_rank(rank)
    model.layers = nn.ModuleList(
        [
            _Layer(i, lagged)
            if i in model.vpp_layout.layer_ids_for_rank(rank)
            else PPMissingLayer()
            for i in range(8)
        ]
    )
    for stage in model.vpp_stages:
        for i in range(stage.start_layer, stage.end_layer - 1):
            # Avoid registering the next decoder as a child nn.Module.
            model.layers[i].next_layer = SimpleNamespace(layer_id=i + 1)
    model.config = SimpleNamespace(
        model_type=model_type,
        kv_source_layer_ids=[],
        index_source_layer_ids=[],
        compress_ratios=[0] * 8,
        candidate_source_layer_id=-1,
    )
    model.hc_mult, model.hidden_size = 2, 4
    model.hc_pre_from_prev_sublayer = lagged
    model.engram_hasher = _hasher() if lagged else None
    model.dspark_layers_to_capture = None
    model.decoder_replay_tail = model.late_layer_start = None
    model._can_run_tbo = lambda batch: False
    model.embed_tokens = lambda ids: ids[:, None].float().expand(-1, 4)
    model.norm = lambda value: value * 2
    model.hc_head = lambda value, *args: value.sum(1)
    model.hc_head_fn = model.hc_head_scale = model.hc_head_base = None
    return model


@contextmanager
def _operators():
    """Substitute accelerator compute only; keep the model and residual protocol."""
    with ExitStack() as stack:
        stack.enter_context(published_topology(pp_size=2))
        stack.enter_context(get_parallel().override(attn_dp_size=1, attn_cp_size=1))
        stack.enter_context(patch.object(deepseek_v4, "_is_cuda", True))
        stack.enter_context(
            patch.object(
                deepseek_v4,
                "get_attn_backend",
                return_value=SimpleNamespace(
                    forward_metadata=SimpleNamespace(late_layer_tail=None)
                ),
            )
        )
        stack.enter_context(
            patch.object(deepseek_v4, "get_token_to_kv_pool", return_value=None)
        )
        stack.enter_context(
            patch.object(
                deepseek_v4,
                "get_req_to_token_pool",
                return_value=SimpleNamespace(req_to_token=None),
            )
        )
        stack.enter_context(
            patch.object(deepseek_v4, "check_cuda_graph_backend", return_value=False)
        )
        stack.enter_context(
            patch.object(
                deepseek_v4,
                "get_global_expert_distribution_recorder",
                return_value=SimpleNamespace(
                    with_current_layer=lambda _: nullcontext()
                ),
            )
        )
        stack.enter_context(
            patch.object(
                deepseek_v4,
                "get_attn_tp_context",
                return_value=SimpleNamespace(
                    input_scattered=False, maybe_input_scattered=lambda _: nullcontext()
                ),
            )
        )
        stack.enter_context(
            patch(
                "sglang.kernels.ops.layernorm.mhc.hc_broadcast",
                side_effect=lambda value, mult: (
                    value[:, None, :].expand(-1, mult, -1).clone()
                ),
            )
        )
        stack.enter_context(
            patch(
                "sglang.kernels.ops.layernorm.mhc.mhc_combine",
                side_effect=lambda value, pre, mult, dtype: (
                    value.view(-1, mult, 4) * pre[:, :, None]
                ).sum(1),
            )
        )
        stack.enter_context(
            patch(
                "sglang.srt.layers.moe.mega_gate.mega_gate_forward_scope",
                side_effect=lambda _: nullcontext(),
            )
        )
        yield


class TestVPPStage(CustomTestCase):
    def test_final_stage_logits_use_compact_tail_ids_and_lengths(self):
        """Final output must align compact hidden rows with the matching input IDs."""
        with _operators():
            core, batch = _model(1), _batch()
            core.late_layer_start = 5
            batch.capture_hidden_mode = None
            batch.return_logprob = False
            tail = SimpleNamespace(
                rows=lambda value: value[1:],
                positions=batch.positions[1:],
                extend_seq_lens=torch.tensor([2]),
                extend_seq_lens_cpu=[2],
                token_indices=torch.tensor([1, 2]),
                global_token_indices=None,
                real_rows_count=None,
            )
            metadata = SimpleNamespace(late_layer_tail=tail)
            backend = SimpleNamespace(
                forward_metadata=metadata,
                tail_forward_metadata=metadata,
                enter_late_layer_tail=lambda batch: (metadata,),
                exit_late_layer_tail=lambda saved, batch: None,
            )
            model = deepseek_v4.DeepseekV4ForCausalLM.__new__(
                deepseek_v4.DeepseekV4ForCausalLM
            )
            nn.Module.__init__(model)
            model.model = core
            model.capture_aux_hidden_states = False
            model.lm_head = None
            seen = {}

            def logits(ids, hidden, head, metadata, aux, **kwargs):
                seen.update(ids=ids, hidden=hidden, metadata=metadata)
                return SimpleNamespace()

            model.logits_processor = logits
            hashes = _hasher()(batch.input_ids, batch)[1:]
            proxy = PPProxyTensors(
                {
                    "hidden_states": torch.zeros(2, 8),
                    "hc_pre": torch.ones(2, 2),
                    "vpp_engram_hash_ids": hashes,
                    "vpp_late_layer_tail": True,
                }
            )
            with (
                patch.object(deepseek_v4, "get_attn_backend", return_value=backend),
                patch.object(
                    deepseek_v4.LogitsMetadata,
                    "from_forward_batch",
                    return_value=SimpleNamespace(),
                ),
            ):
                result = model.forward_vpp_stage(
                    3, batch.input_ids, batch.positions, batch, pp_proxy_tensors=proxy
                )
            torch.testing.assert_close(seen["ids"], batch.input_ids[1:])
            self.assertEqual(seen["hidden"].shape[0], 2)
            self.assertEqual(seen["metadata"].extend_seq_lens_cpu, [2])
            self.assertEqual(seen["metadata"].extend_logprob_start_lens_cpu, [2])
            torch.testing.assert_close(
                result.hidden_states_token_indices, torch.tensor([1, 2])
            )

    def test_tail_writes_full_source_before_compaction_and_matches_full_rows(self):
        """Later stages consume compact rows after all source KV rows are written."""
        with _operators():
            batch = _batch()
            batch.capture_hidden_mode = None
            batch.return_logprob = False
            models = [_model(rank) for rank in range(2)]
            proxy = None
            for stage in range(4):
                proxy = models[stage % 2].forward_vpp_stage(
                    stage,
                    batch.input_ids,
                    batch.positions,
                    batch,
                    pp_proxy_tensors=proxy,
                )
            expected = tuple(value[1:] for value in proxy)

            models = [_model(rank) for rank in range(2)]
            events = []
            tail = SimpleNamespace(
                rows=lambda value: value[1:],
                positions=batch.positions[1:],
                extend_seq_lens=torch.tensor([2]),
                extend_seq_lens_cpu=[2],
            )
            full_metadata = SimpleNamespace(late_layer_tail=None)
            tail_metadata = SimpleNamespace(late_layer_tail=tail)
            backend = SimpleNamespace(
                forward_metadata=full_metadata,
                tail_forward_metadata=tail_metadata,
            )

            def enter(batch):
                events.append("enter")
                backend.forward_metadata = tail_metadata
                return full_metadata

            def exit(saved, batch):
                self.assertIs(saved, full_metadata)
                backend.forward_metadata = saved
                events.append("exit")

            def write(*, x, positions, **kwargs):
                self.assertIs(backend.forward_metadata, full_metadata)
                self.assertEqual(x.shape[0], 3)
                torch.testing.assert_close(positions, batch.positions)
                events.append("write")

            backend.enter_late_layer_tail = enter
            backend.exit_late_layer_tail = exit
            backend.write_tail_source_kv = write
            for model in models:
                model.late_layer_start = 5
                model.tail_writes_source_kv = True
            models[0].layers[5].boundary_mhc_fusions = False
            models[0].layers[5].attn_hc = None
            models[0].layers[5].self_attn = SimpleNamespace(layer_id=5)
            with (
                patch.object(deepseek_v4, "get_attn_backend", return_value=backend),
                patch.object(
                    mhc, "combine", side_effect=lambda hc, state: state.residual.sum(1)
                ),
            ):
                proxy = None
                for stage in range(4):
                    proxy = models[stage % 2].forward_vpp_stage(
                        stage,
                        batch.input_ids,
                        batch.positions,
                        batch,
                        pp_proxy_tensors=proxy,
                    )
                    self.assertIs(backend.forward_metadata, full_metadata)
                    self.assertIsNone(batch.residual_stream)
                    if stage == 2:
                        self.assertTrue(proxy["vpp_late_layer_tail"])
                        self.assertEqual(proxy["hidden_states"].shape[0], 2)
                        self.assertEqual(proxy["vpp_engram_hash_ids"].shape[0], 2)
                for actual, wanted in zip(proxy, expected):
                    torch.testing.assert_close(actual, wanted)
                self.assertEqual(events, ["write", "enter", "exit", "enter", "exit"])
                # An exception after the tail switch must still restore metadata.
                with patch.object(
                    models[0].layers[5],
                    "forward",
                    side_effect=RuntimeError("tail failed"),
                ):
                    first = models[0].forward_vpp_stage(
                        0, batch.input_ids, batch.positions, batch
                    )
                    second = models[1].forward_vpp_stage(
                        1,
                        batch.input_ids,
                        batch.positions,
                        batch,
                        pp_proxy_tensors=first,
                    )
                    with self.assertRaisesRegex(RuntimeError, "tail failed"):
                        models[0].forward_vpp_stage(
                            2,
                            batch.input_ids,
                            batch.positions,
                            batch,
                            pp_proxy_tensors=second,
                        )
                    self.assertIs(backend.forward_metadata, full_metadata)
                    self.assertIsNone(batch.residual_stream)

    def test_compact_tail_handoff_rejects_missing_or_wrong_boundary(self):
        with _operators():
            model, batch = _model(1), _batch()
            model.late_layer_start = 5
            tail = SimpleNamespace(
                rows=lambda value: value[1:], positions=batch.positions[1:]
            )
            for stage, tensors, prepared_tail, error in (
                (3, {}, tail, "requires a compact"),
                (1, {"vpp_late_layer_tail": True}, tail, "Unexpected compact"),
                (3, {"vpp_late_layer_tail": True}, None, "Unexpected compact"),
            ):
                with (
                    self.subTest(stage=stage, error=error),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    model._forward_vpp_stage_impl(
                        model.vpp_layout.stage(stage),
                        batch.input_ids,
                        batch.positions,
                        batch,
                        None,
                        PPProxyTensors(tensors),
                        prepared_tail,
                        lambda: None,
                    )

    def test_first_stage_uses_supplied_embeddings_and_rejects_a_handoff(self):
        """Input embeddings belong to logical stage zero, including dtype conversion."""
        with _operators():
            core, batch = _model(0), _batch()
            model = deepseek_v4.DeepseekV4ForCausalLM.__new__(
                deepseek_v4.DeepseekV4ForCausalLM
            )
            nn.Module.__init__(model)
            model.model = core
            model.vpp_layout, model.vpp_stages = core.vpp_layout, core.vpp_stages
            model.capture_aux_hidden_states = False
            batch.input_embeds = torch.arange(12.0).view(3, 4) + 0.1
            backend = SimpleNamespace(init_forward_metadata=lambda batch: None)
            result = execute_vpp_stage(
                model=model,
                attn_backend=backend,
                forward_batch=batch,
                stage_id=0,
                pp_proxy_tensors=None,
                device_timer=None,
            )
            hashes = _hasher()(batch.input_ids, batch)
            expected = (
                batch.input_embeds.bfloat16().float()[:, None, :]
                + 4
                + hashes[:, 0, 0, None, None]
            ).expand(-1, 2, -1)
            torch.testing.assert_close(result["hidden_states"], expected.flatten(1))
            with self.assertRaisesRegex(ValueError, "does not accept"):
                core.forward_vpp_stage(
                    0,
                    batch.input_ids,
                    batch.positions,
                    batch,
                    pp_proxy_tensors=result,
                )
            with (
                patch.object(core, "vpp_layout", None),
                self.assertRaisesRegex(ValueError, "requires a VPP layout"),
            ):
                core.forward_vpp_stage(0, batch.input_ids, batch.positions, batch)
            with (
                patch.object(deepseek_v4, "_is_cuda", False),
                self.assertRaisesRegex(NotImplementedError, "requires CUDA"),
            ):
                core.forward_vpp_stage(0, batch.input_ids, batch.positions, batch)

    def test_stage_exit_completes_owed_sum_before_publishing_handoff(self):
        """A deferred producer sum must finish exactly once before IPC."""
        with _operators():
            model, batch = _model(0), _batch()
            completed = []

            def complete(value):
                completed.append(value.clone())
                return value * 2

            model.layers[1].completion = complete
            hashes = _hasher()(batch.input_ids, batch)
            result = model.forward_vpp_stage(0, batch.input_ids, batch.positions, batch)
            expected = (
                batch.input_ids[:, None, None].float() + 7 + hashes[:, 0, 0, None, None]
            ).expand(-1, 2, 4)
            torch.testing.assert_close(result["hidden_states"], expected.flatten(1))
            self.assertEqual(len(completed), 1)
            self.assertIsNone(batch.residual_stream)

    def test_interleaved_handoff_preserves_lagged_weights_and_engram_history(self):
        """A physical last rank is not necessarily the last logical stage."""
        for lagged, model_type in ((True, "deepseek_v41"), (False, "deepseek_v4")):
            with self.subTest(lagged=lagged), _operators():
                models = [
                    _model(rank, lagged=lagged, model_type=model_type)
                    for rank in range(2)
                ]
                batch = _batch()
                expected = (
                    batch.input_ids[:, None, None].float().expand(-1, 2, 4).clone()
                )
                hashes = _hasher()(batch.input_ids, batch) if lagged else None
                proxy = None
                for stage_id in range(4):
                    # Independent arithmetic oracle across all eight layers.
                    for i in range(2 * stage_id, 2 * stage_id + 2):
                        if lagged and i in (1, 5):
                            expected += hashes[:, [1, 5].index(i), 0, None, None]
                        expected += i + 1 + (i if lagged else 0)
                    model = models[stage_id % 2]
                    proxy = model.forward_vpp_stage(
                        stage_id,
                        batch.input_ids,
                        batch.positions,
                        batch,
                        pp_proxy_tensors=proxy,
                    )
                    self.assertIsNone(batch.residual_stream)
                    if stage_id < 3:
                        self.assertIsInstance(proxy, PPProxyTensors)
                        torch.testing.assert_close(
                            proxy["hidden_states"], expected.flatten(1)
                        )
                        if lagged:
                            torch.testing.assert_close(
                                proxy["hc_pre"],
                                torch.full((3, 2), float(2 * stage_id + 2)),
                            )
                            torch.testing.assert_close(
                                proxy["vpp_engram_hash_ids"], hashes
                            )
                    else:
                        normed, before_head = proxy
                        torch.testing.assert_close(before_head, expected.flatten(1))
                        torch.testing.assert_close(
                            normed, expected.sum(1) * (16 if lagged else 2)
                        )
                if lagged:
                    # History is committed at stage zero on rank zero only.
                    torch.testing.assert_close(
                        models[0].engram_hasher.history[0],
                        torch.tensor([3], dtype=torch.int32),
                    )
                    self.assertEqual(models[1].engram_hasher.history.sum().item(), 0)

    def test_interleaved_batches_keep_their_own_hashes(self):
        """A second batch's hash/history must not overwrite a retained handoff."""
        with _operators():
            models = [_model(rank) for rank in range(2)]
            a, b = _batch(), _batch((4, 5, 6), slot=1)
            proxies = {}
            for stage_id in range(3):
                for label, batch in (("a", a), ("b", b)):
                    proxies[label] = models[stage_id % 2].forward_vpp_stage(
                        stage_id,
                        batch.input_ids,
                        batch.positions,
                        batch,
                        pp_proxy_tensors=proxies.get(label),
                    )
            for label, batch in (("a", a), ("b", b)):
                expected = _hasher()(batch.input_ids, batch)
                torch.testing.assert_close(
                    proxies[label]["vpp_engram_hash_ids"], expected
                )
            self.assertFalse(
                torch.equal(
                    proxies["a"]["hidden_states"], proxies["b"]["hidden_states"]
                )
            )

    def test_invalid_handoff_and_unsupported_execution_fail_closed(self):
        with _operators():
            model, batch = _model(1), _batch()
            good = {
                "hidden_states": torch.zeros(3, 8),
                "hc_pre": torch.ones(3, 2),
                "vpp_engram_hash_ids": torch.zeros(3, 2, 1, dtype=torch.int64),
            }
            for key, replacement, error in (
                ("hidden_states", torch.zeros(3, 2, 4), "hidden_states"),
                ("hc_pre", None, "hc_pre"),
                ("hc_pre", torch.ones(3, 1), "hc_pre"),
                ("vpp_engram_hash_ids", None, "hash ids"),
            ):
                with (
                    self.subTest(key=key, replacement=replacement),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    model.forward_vpp_stage(
                        1,
                        batch.input_ids,
                        batch.positions,
                        batch,
                        pp_proxy_tensors=PPProxyTensors(good | {key: replacement}),
                    )
                self.assertIsNone(batch.residual_stream)
            for stage_id, proxy, embeds, error in (
                (0, None, None, "not owned"),
                (1, None, None, "requires a pipeline handoff"),
                (
                    1,
                    PPProxyTensors(good),
                    torch.zeros(3, 4),
                    "requires a pipeline handoff",
                ),
            ):
                with (
                    self.subTest(stage_id=stage_id),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    model.forward_vpp_stage(
                        stage_id, batch.input_ids, batch.positions, batch, embeds, proxy
                    )
            for attr, value, error in (
                ("dspark_layers_to_capture", [1], "auxiliary"),
                ("decoder_replay_tail", object(), "replay"),
                ("_can_run_tbo", lambda batch: True, "two-batch"),
            ):
                with (
                    patch.object(model, attr, value),
                    self.assertRaisesRegex(NotImplementedError, error),
                ):
                    model.forward_vpp_stage(
                        1,
                        batch.input_ids,
                        batch.positions,
                        batch,
                        pp_proxy_tensors=PPProxyTensors(good),
                    )
            with (
                get_forward().scoped(sp_active=True),
                self.assertRaisesRegex(NotImplementedError, "full token rows"),
            ):
                model.forward_vpp_stage(
                    1,
                    batch.input_ids,
                    batch.positions,
                    batch,
                    pp_proxy_tensors=PPProxyTensors(good),
                )
            for dp, cp in ((2, 1), (1, 2)):
                with (
                    get_parallel().override(
                        tp_size=dp * cp,
                        moe_tp_size=dp * cp,
                        attn_dp_size=dp,
                        attn_cp_size=cp,
                    ),
                    self.assertRaisesRegex(NotImplementedError, "DP1/CP1"),
                ):
                    model.forward_vpp_stage(
                        1,
                        batch.input_ids,
                        batch.positions,
                        batch,
                        pp_proxy_tensors=PPProxyTensors(good),
                    )

    def test_layer_exception_releases_pending_producer_before_reuse(self):
        """A failed layer cannot retain producer state on the batch's next pass."""
        with _operators():
            model, batch = _model(0), _batch()
            with patch.object(
                model.layers[1], "forward", side_effect=RuntimeError("layer failed")
            ):
                with self.assertRaisesRegex(RuntimeError, "layer failed"):
                    model.forward_vpp_stage(0, batch.input_ids, batch.positions, batch)
            self.assertIsNone(batch.residual_stream)
            result = model.forward_vpp_stage(0, batch.input_ids, batch.positions, batch)
            self.assertIsInstance(result, PPProxyTensors)
            self.assertIsNone(batch.residual_stream)

    def test_runner_replans_each_retained_batch_and_logits_only_at_final_stage(self):
        """Metadata from B cannot be reused when A resumes on the same rank."""
        with _operators():
            core = _model(1)
            model = deepseek_v4.DeepseekV4ForCausalLM.__new__(
                deepseek_v4.DeepseekV4ForCausalLM
            )
            nn.Module.__init__(model)
            model.model = core
            model.vpp_layout, model.vpp_stages = core.vpp_layout, core.vpp_stages
            model.capture_aux_hidden_states = False
            model.pp_group = SimpleNamespace(is_last_rank=True)
            model.logits_processor = lambda ids, hidden, head, metadata, aux, **kwargs: (
                hidden @ head
            )
            model.lm_head = torch.ones(4, 3)
            a, b = _batch(), _batch((4, 5, 6), slot=1)
            active = SimpleNamespace(batch=None)

            def init(batch):
                active.batch = batch
                batch.freqs_cis_c4 = batch.freqs_cis_c128 = torch.ones(1)

            backend = SimpleNamespace(init_forward_metadata=init)
            original = core.layers[2].forward

            def check_batch(*args, forward_batch, **kwargs):
                self.assertIs(active.batch, forward_batch)
                self.assertFalse(hasattr(forward_batch, "freqs_cis_c4"))
                return original(*args, forward_batch=forward_batch, **kwargs)

            with patch.object(core.layers[2], "forward", side_effect=check_batch):
                for batch in (a, b, a):
                    hashes = _hasher()(batch.input_ids, batch)
                    proxy = PPProxyTensors(
                        {
                            "hidden_states": torch.zeros(3, 8),
                            "hc_pre": torch.ones(3, 2),
                            "vpp_engram_hash_ids": hashes,
                        }
                    )
                    result = execute_vpp_stage(
                        model=model,
                        attn_backend=backend,
                        forward_batch=batch,
                        stage_id=1,
                        pp_proxy_tensors=proxy,
                        device_timer=None,
                    )
                    self.assertIsInstance(result, PPProxyTensors)
                    self.assertFalse(batch.attn_tp_sequence_sharded)
            hashes = _hasher()(a.input_ids, a)
            proxy = PPProxyTensors(
                {
                    "hidden_states": torch.zeros(3, 8),
                    "hc_pre": torch.ones(3, 2),
                    "vpp_engram_hash_ids": hashes,
                }
            )
            logits = execute_vpp_stage(
                model=model,
                attn_backend=backend,
                forward_batch=a,
                stage_id=3,
                pp_proxy_tensors=proxy,
                device_timer=None,
            )
            # Layers 6/7 add (7+1)+(8+7)=23 to each stream,
            # then head weights 8, norm x2, and a four-column LM projection.
            torch.testing.assert_close(logits, torch.full((3, 3), 23.0 * 2 * 8 * 2 * 4))
            for mode, count, error in (
                (ForwardMode.DECODE, None, "prefill"),
                (ForwardMode.MIXED, None, "prefill"),
                (ForwardMode.EXTEND, [3], "MLP sync"),
            ):
                a.forward_mode, a.global_num_tokens_cpu = mode, count
                with self.assertRaisesRegex(NotImplementedError, error):
                    execute_vpp_stage(
                        model=model,
                        attn_backend=backend,
                        forward_batch=a,
                        stage_id=1,
                        pp_proxy_tensors=proxy,
                        device_timer=None,
                    )


if __name__ == "__main__":
    unittest.main()
