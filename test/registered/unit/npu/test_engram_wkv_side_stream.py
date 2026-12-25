"""NPU unit tests for Engram stream dependencies with the real prefetch/forward path."""

import contextlib
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.modules import engram_offload
from sglang.srt.layers import engram as engram_mod
from sglang.srt.layers.engram import Engram
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_v4 import _DeepseekV4EngramPrefetchMixin
from sglang.srt.speculative.dspark_components import dspark_verify
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class _StubWkv(torch.nn.Module):
    def __init__(self, project):
        super().__init__()
        self._project = project

    def forward(self, rows):
        return self._project(rows), None


class _EngramPrefetchHost(_DeepseekV4EngramPrefetchMixin):
    def __init__(
        self,
        engram_layout,
        layers,
        engram_hasher,
        late_layer_start=None,
    ):
        self.engram_layout = engram_layout
        self.layers = layers
        self.engram_hasher = engram_hasher
        self.late_layer_start = late_layer_start


class _Stream:
    def __init__(self, npu, name):
        self.npu = npu
        self.name = name
        self.tail = f"{name}:start"

    def submit(self, op):
        self.tail = f"{self.name}:{op}"
        self.npu.ops.append(self.tail)

    def wait_event(self, event):
        self.submit(f"wait({event})")

    def wait_stream(self, other):
        self.wait_event(other.tail)

    def record_event(self):
        return self.tail


class _FakeNpu:
    def __init__(self):
        self.main = self.current = _Stream(self, "main")
        self.created = []
        self.ops = []
        self.records = []

    def Stream(self):
        stream = _Stream(self, f"side{len(self.created)}")
        self.created.append(stream)
        return stream

    def current_stream(self, device=None):
        return self.current

    @contextlib.contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous


class TestEngramWkvSideStream(CustomTestCase):
    def setUp(self):
        super().setUp()
        npu = self.npu = _FakeNpu()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        enter = stack.enter_context
        enter(patch.object(torch, "npu", npu, create=True))
        enter(patch.object(engram_mod, "current_device_stream", npu.current_stream))
        enter(
            patch.object(
                torch.Tensor,
                "record_stream",
                lambda t, stream: npu.records.append((tuple(t.shape), stream.name)),
            )
        )
        enter(envs.SGLANG_NPU_ENGRAM_OFFLOAD_PREFETCH.override(True))
        enter(envs.SGLANG_NPU_ENGRAM_WKV_SIDE_STREAM.override(True))
        enter(envs.SGLANG_NPU_ENGRAM_WKV_SHARE_GATHER_STREAM.override(False))
        tables = [
            engram_offload.EngramOffloadTable(
                16, torch.empty(0, dtype=torch.uint8), 16, 0, 128
            )
            for _ in range(3)
        ]
        self.layout = engram_mod.EngramLayout(
            max_ngram_size=3,
            layer_ids=(0, 1, 14),
            num_embeddings=(16, 16, 16),
            primes=(
                ((7, 11), (13, 17)),
                ((7, 11), (13, 17)),
                ((7, 11), (13, 17)),
            ),
            n_heads=2,
            head_dim=128,
        )
        self.manager = engram_offload.EngramOffloadManager(
            None, 1, 0, 128, tables, [0], aicpu=False
        )
        self.ids = torch.arange(8).view(2, 4)
        self.batch = SimpleNamespace(
            engram_staged_rows=None, forward_mode=ForwardMode.DECODE
        )

        def gate(x, kv, *args, **kwargs):
            npu.current.submit("gate")
            return x + kv

        enter(patch.object(engram_mod, "engram_gate", gate))

    def layer(self, index=0):
        def gather(ids):
            self.npu.current.submit(f"gather{index}")
            return ids.unsqueeze(-1).float()

        def project(rows):
            self.npu.current.submit(f"wkv{index}")
            return rows * 2

        with (
            patch.object(
                engram_offload, "get_engram_offload_manager", return_value=self.manager
            ),
            patch.object(engram_offload, "is_npu_arch22", return_value=False),
        ):
            backend = engram_offload.NpuEngramOffloadBackend(
                self.layout, dim=128, layer_id=index
            )
        backend._finalized = True
        backend._buffers = SimpleNamespace(capacity=16)
        backend._gather_now = gather
        backend.install_params = lambda _embed: None
        config = SimpleNamespace(rms_norm_eps=1e-6, hidden_size=4, hc_mult=1)
        engram_cfg = SimpleNamespace(
            placement=engram_mod.EngramPlacement.CPU,
            host_uva=False,
            lookup=engram_mod.EngramLookup.ALL_REDUCE,
        )
        with (
            patch.object(
                engram_mod,
                "get_parallel",
                return_value=SimpleNamespace(tp_size=1, tp_rank=0),
            ),
            patch.object(engram_mod, "resolve_engram_config", return_value=engram_cfg),
            patch.object(
                engram_mod,
                "_get_model_ops",
                return_value=SimpleNamespace(
                    make_engram_offload_backend=lambda *a: backend
                ),
            ),
            patch.object(
                engram_mod, "ReplicatedLinear", lambda *a, **kw: _StubWkv(project)
            ),
        ):
            return Engram(config, index, self.layout)

    def forward_layer(self, layer, ids):
        result = layer(
            torch.ones_like(ids, dtype=torch.float32),
            ids,
            self.batch,
            input_ids=ids[:, 0],
        )
        torch.testing.assert_close(result, ids.float() * 2 + 1)

    def test_two_layers_join_only_their_own_projection(self):
        first, second = self.layer(), self.layer(1)
        for layer in (first, second):
            self.assertTrue(layer.prefetch(self.ids, self.batch))
            self.assertIsNone(layer.embed._offload_backend._pending)
        self.assertEqual(len(self.npu.created), 2)
        self.assertEqual(
            self.npu.ops,
            [
                "side0:wait(main:start)",
                "side0:gather0",
                "side1:wait(side0:gather0)",
                "side1:wkv0",
                "side0:wait(main:start)",
                "side0:gather1",
                "side1:wait(side0:gather1)",
                "side1:wkv1",
            ],
        )
        for layer in (first, second):
            self.forward_layer(layer, self.ids)
            self.assertIsNone(layer._kv_pending)
        self.assertEqual(
            self.npu.ops[-4:],
            [
                "main:wait(side1:wkv0)",
                "main:gate",
                "main:wait(side1:wkv1)",
                "main:gate",
            ],
        )
        self.assertEqual(
            self.npu.records,
            [
                ((2, 4, 1), "side1"),
                ((2, 4, 1), "side1"),
                ((2, 4), "main"),
                ((2, 4), "main"),
            ],
        )

    def test_shared_stream_needs_no_self_wait(self):
        layer = self.layer()
        with envs.SGLANG_NPU_ENGRAM_WKV_SHARE_GATHER_STREAM.override(True):
            layer.prefetch(self.ids, self.batch)
            self.forward_layer(layer, self.ids)
        self.assertEqual(len(self.npu.created), 1)
        self.assertEqual(
            self.npu.ops,
            [
                "side0:wait(main:start)",
                "side0:gather0",
                "side0:wkv0",
                "main:wait(side0:wkv0)",
                "main:gate",
            ],
        )

    def test_capture_has_event_dependencies_without_record_stream(self):
        layer = self.layer()
        backend = layer.embed._offload_backend
        gather = backend._gather_now

        def track_rows(ids):
            rows = gather(ids)
            refs.append(weakref.ref(rows))
            return rows

        refs = []
        with (
            patch.object(backend, "_gather_now", track_rows),
            patch.object(
                engram_offload, "is_device_stream_capturing", return_value=True
            ),
            patch.object(engram_mod, "is_device_stream_capturing", return_value=True),
        ):
            layer.prefetch(self.ids, self.batch)
            # A second gather must not be able to reuse the first WKV input.
            second = self.layer(1)
            second.prefetch(self.ids, self.batch)
            self.assertIsNotNone(refs[0]())
            self.forward_layer(layer, self.ids)
            self.assertIsNone(refs[0]())
            self.forward_layer(second, self.ids)
        self.assertEqual(self.npu.records, [])
        self.assertIn("side1:wait(side0:gather0)", self.npu.ops)
        self.assertIn("main:wait(side1:wkv0)", self.npu.ops)

    def test_disabled_or_nonlocal_keeps_gather_only(self):
        for enabled, local in [(False, True), (True, False)]:
            layer = self.layer()
            self.manager.local_mte = local
            with envs.SGLANG_NPU_ENGRAM_WKV_SIDE_STREAM.override(enabled):
                self.assertTrue(layer.prefetch(self.ids, self.batch))
                self.forward_layer(layer, self.ids)
            self.assertEqual(
                self.npu.ops[-3:],
                [
                    "main:wait(side0:gather0)",
                    "main:wkv0",
                    "main:gate",
                ],
            )

    def test_aicpu_mapped_and_disabled_prefetch_do_not_opt_in(self):
        backend = self.layer().embed._offload_backend
        self.assertTrue(backend.side_stream_enabled())
        with envs.SGLANG_NPU_ENGRAM_OFFLOAD_PREFETCH.override(False):
            self.assertFalse(backend.side_stream_enabled())
        backend._mapped_bases = object()
        self.assertFalse(backend.side_stream_enabled())
        backend._mapped_bases = None
        backend._manager = engram_offload.EngramOffloadManager(
            None, 1, 0, 128, [], [0], aicpu=True
        )
        self.assertFalse(backend.side_stream_enabled())

    def test_fallback_and_empty_rows(self):
        layer = self.layer()
        self.batch.engram_staged_rows = object()
        self.assertFalse(layer.prefetch(self.ids, self.batch))
        self.batch.engram_staged_rows = None
        ids = self.ids[:0]
        self.assertFalse(layer.prefetch(ids, self.batch))
        self.forward_layer(layer, ids)
        self.assertEqual(self.npu.ops, ["main:gather0"])
        layer.embed._offload_backend._buffers.capacity = 1
        self.assertFalse(layer.prefetch(self.ids, self.batch))
        self.forward_layer(layer, self.ids)
        self.assertEqual(self.npu.created, [])
        self.assertEqual(self.npu.ops[-3:], ["main:gather0", "main:wkv0", "main:gate"])

    def test_shape_mismatch_joins_before_reusing_buffers(self):
        layer = self.layer()
        layer.prefetch(self.ids, self.batch)
        self.forward_layer(layer, self.ids[:1])
        self.assertIsNone(layer._kv_pending)
        self.assertEqual(
            self.npu.ops[-4:],
            [
                "main:wait(side1:wkv0)",
                "main:gather0",
                "main:wkv0",
                "main:gate",
            ],
        )

    def test_eager_verify_commits_only_accepted_tokens(self):
        hasher_layout = engram_mod.EngramLayout(
            max_ngram_size=4,
            layer_ids=(0,),
            num_embeddings=(16,),
            primes=(((7,), (11,), (13,)),),
            n_heads=1,
            head_dim=128,
        )
        with patch.object(
            engram_mod, "build_compressed_token_map", return_value=([0, 1, 2, 3], 4)
        ):
            hasher = engram_mod.EngramHasher(
                hasher_layout, tokenizer=None, pad_id=0, compressed_vocab_size=4
            )
        hasher.history = torch.tensor([[10, 11, 12], [13, 14, 15]])
        hasher.offload_stream = self.manager.prefetch_stream()
        self.npu.main.submit("accept")
        done = dspark_verify.launch_engram_commit(
            hasher,
            hasher.commit_after_verify,
            self.ids,
            torch.tensor([1, 0]),
            torch.tensor([2, 1]),
        )
        self.assertEqual(done, "side0:wait(main:accept)")
        self.assertEqual(hasher.history.tolist(), [[11, 12, 4], [15, 0, 1]])

    def test_static_verify_waits_for_accept_and_joins_after_kv(self):
        hasher = SimpleNamespace(
            history=torch.zeros(2, 3), offload_stream=self.manager.prefetch_stream()
        )

        def accept(*, candidates, logits, draft_tokens, seq_lens):
            self.npu.current.submit("accept")
            return torch.tensor([2, 0])

        def inject(**kwargs):
            self.npu.current.submit("kv")
            self.assertEqual(kwargs["commit_lens"].tolist(), [2, 0])

        commit_ctx = SimpleNamespace(
            resolve_engram_hasher=lambda: hasher,
            kv_injector=SimpleNamespace(
                draft_kv_ring=None,
                swa_ring_size=None,
                inject_target_hidden=inject,
            ),
        )
        epi = dspark_verify.DsparkVerifyEpilogue(
            max_bs=2,
            verify_num_draft_tokens=4,
            device="cpu",
            tp_sync=None,
            commit_ctx=commit_ctx,
            post_fold=False,
        )
        epi._folds_static_commit_cache = True
        epi._draft_folds_static_commit_cache = False
        epi.verify_lens_buf = torch.tensor([4, 0])
        epi.inject_gate_buf = torch.tensor([1])
        epi._accept = accept
        fb = SimpleNamespace(
            batch_size=2,
            input_ids=self.ids.reshape(-1),
            req_pool_indices=torch.arange(2),
            seq_lens=torch.tensor([4, 4]),
            out_cache_loc=torch.zeros(8, dtype=torch.int64),
            positions=torch.zeros(8, dtype=torch.int64),
        )
        out = SimpleNamespace(
            next_token_logits=torch.zeros(8, 4), hidden_states=torch.zeros(8, 4)
        )

        def commit(history, ids, slots, lens, **kwargs):
            self.npu.current.submit("commit")
            self.assertIs(history, hasher.history)
            self.assertEqual(lens.tolist(), [2, 0])
            self.assertEqual(kwargs["live_rows"].tolist(), [4, 0])
            self.assertIs(kwargs["gate"], epi.inject_gate_buf)

        with patch.object(dspark_verify, "engram_commit_history", commit):
            epi._static_epilogue(out, fb)
        self.assertEqual(
            self.npu.ops,
            [
                "main:accept",
                "side0:wait(main:accept)",
                "side0:commit",
                "main:kv",
                "main:wait(side0:commit)",
            ],
        )
        self.assertFalse(epi.folds_engram_commit)

    def model(self):
        def hash_ids(ids, batch):
            self.npu.current.submit("hash")
            return ids[:, None, None].expand(-1, 1, 4).clone()

        engram_hasher = Mock(side_effect=hash_ids)
        engram_hasher.offload_stream = self.manager.prefetch_stream()
        return _EngramPrefetchHost(
            SimpleNamespace(layer_ids=[0]),
            [SimpleNamespace(engram=self.layer())],
            engram_hasher,
        )

    def test_decode_verify_and_extend_fork_once(self):
        model = self.model()
        for mode in (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.EXTEND,
            ForwardMode.MIXED,
        ):
            self.npu.ops.clear()
            self.batch.forward_mode = mode
            ids = model._prepare_engram(torch.arange(2), self.batch, False, 2)
            self.assertEqual(
                self.npu.ops[1:],
                [
                    "side0:hash",
                    "side0:gather0",
                    "side1:wait(side0:gather0)",
                    "side1:wkv0",
                ],
            )
            self.forward_layer(model.layers[0].engram, ids[:, 0])

    def test_cp_extend_hashes_full_prompt_before_slicing_and_padding(self):
        model = self.model()
        self.batch.forward_mode = ForwardMode.EXTEND
        self.batch.input_ids = torch.arange(6)
        self.batch.attn_cp_metadata = SimpleNamespace(total_seq_lens=5)
        parallel = SimpleNamespace(attn_cp_rank=1, attn_cp_size=2)
        with patch("sglang.srt.models.deepseek_v4.get_parallel", return_value=parallel):
            ids = model._prepare_engram(torch.tensor([1, 3]), self.batch, True, 3)
        self.assertEqual(model.engram_hasher.call_args.args[0].tolist(), list(range(5)))
        self.assertEqual(ids[:, 0, 0].tolist(), [1, 3, 0])
        self.forward_layer(model.layers[0].engram, ids[:, 0])

    def test_deferred_late_layer_prefetch_starts_only_when_requested(self):
        model = self.model()
        first = model.layers[0].engram
        late = self.layer(14)
        model.engram_layout = SimpleNamespace(layer_ids=[0, 14])
        model.layers = (
            [SimpleNamespace(engram=first)]
            + [SimpleNamespace(engram=None) for _ in range(13)]
            + [SimpleNamespace(engram=late)]
        )
        model.engram_hasher = Mock(
            side_effect=lambda ids, batch: (
                self.npu.current.submit("hash"),
                ids[:, None, None].expand(-1, 15, 4).clone(),
            )[1]
        )
        model.engram_hasher.offload_stream = self.manager.prefetch_stream()
        self.batch.forward_mode = ForwardMode.EXTEND
        self.npu.ops.clear()

        ids = model._prepare_engram(
            torch.arange(2),
            self.batch,
            False,
            2,
            defer_late_layers=True,
        )
        self.assertEqual(
            self.npu.ops,
            [
                "side0:wait(main:start)",
                "side0:hash",
                "side0:gather0",
                "side1:wait(side0:gather0)",
                "side1:wkv0",
            ],
        )
        self.assertFalse(any("gather14" in op for op in self.npu.ops))

        model._launch_deferred_engram_prefetch(
            ids, self.batch, model.engram_hasher.offload_stream
        )
        self.assertEqual(
            self.npu.ops[-4:],
            [
                "side0:wait(main:start)",
                "side0:gather14",
                "side1:wait(side0:gather14)",
                "side1:wkv14",
            ],
        )

    def test_bounded_tail_uses_live_rows(self):
        model = self.model()
        model.late_layer_start = 0
        self.batch.forward_mode = ForwardMode.EXTEND
        ids = model._prepare_engram(torch.arange(2), self.batch, False, 2)
        self.assertEqual(self.npu.ops, ["main:hash"])
        self.forward_layer(model.layers[0].engram, ids[1:, 0])

    def test_breakable_graph_keeps_hash_at_the_graph_break(self):
        model = self.model()
        self.batch.forward_mode = ForwardMode.EXTEND
        model.engram_hasher.new_hash_ids.return_value = self.ids
        with (
            patch(
                "sglang.srt.models.deepseek_v4.is_in_breakable_cuda_graph",
                return_value=True,
            ),
            patch(
                "sglang.srt.models.deepseek_v4.bcg_deepseek_v4_engram_hash_ids"
            ) as hash_op,
        ):
            model._prepare_engram(torch.arange(2), self.batch, False, 2)
        hash_op.assert_called_once()
        self.assertFalse(self.npu.ops)

    def test_inline_fallback_joins_hash(self):
        model = self.model()
        layer = model.layers[0].engram
        layer.embed._offload_backend._buffers.capacity = 1
        ids = model._prepare_engram(torch.arange(2), self.batch, False, 2)
        self.assertEqual(self.npu.ops[-1], "main:wait(side0:hash)")
        self.assertEqual(self.npu.records, [((2, 1, 4), "main")])
        self.forward_layer(layer, ids[:, 0])


if __name__ == "__main__":
    unittest.main()
