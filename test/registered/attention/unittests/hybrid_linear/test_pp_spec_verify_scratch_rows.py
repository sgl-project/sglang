"""Verify scratch rows under SGLANG_ENABLE_PP_SPEC for Mamba2, LFM2 and Lightning.

With PP speculative decoding the post-verify commit reads the speculative
scratch at each request's request-table row, so verify must write it there
rather than at the request's batch position. A writer that keeps batch
positions commits another row's (or unwritten) state for every request whose
row differs from its position.
"""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.environ import envs
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.linear.short_conv_backend import (
    ShortConvAttnBackend,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import (
    ForwardMetadata,
    ForwardStateSlots,
)
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.lfm2 import (
    register_shortconv_verify_buffers,
    shortconv_target_verify,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.attention_unittest.attention_methods.lightning_attention import (
    LightningAttentionCase,
    build_lightning_attention_fixture,
    lightning_fixture_inputs,
    run_lightning_forward,
)
from sglang.test.kits.attention_unittest.attention_methods.mamba2_attention import (
    DEFAULT_CONV_KERNEL,
    DEFAULT_HEAD_DIM,
    DEFAULT_HIDDEN_SIZE,
    DEFAULT_MAMBA_CHUNK_SIZE,
    DEFAULT_N_GROUPS,
    DEFAULT_NUM_HEADS,
    DEFAULT_STATE_SIZE,
    Mamba2AttentionCase,
    build_mamba2_attention_fixture,
    mamba2_fixture_inputs,
    run_mamba2_forward,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_target_verify_runner import (
    _prepare_spec_verify_batch,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-b", runner_config="1-gpu-small-amd")

_DRAFT_TOKENS = 3
_POOL_SIZE = 4  # request rows 1..4; scratch row 0 belongs to no request
# Two live requests whose rows differ from their batch positions, then a padded
# entry (request row 0, no state slot), as a padded graph batch carries it.
_ROWS = (3, 1, 0)
_SLOTS = (1, 2, -1)
_LIVE = 2
_LAST_STEPS = (2, 1)
# Rows of a graph capture, which a replay with `_ROWS` must not write.
_CAPTURE_ROWS = (2, 4, 0)
_UNHELD_ROWS = (2, 4)


def _fill_nan(tensor):
    # Deduplicated conv windows are overlapping views; fill their storage.
    base = tensor._base if tensor._base is not None else tensor
    base.fill_(float("nan"))


class _Harness:
    """One verify writer over a pool with `_POOL_SIZE` request rows."""

    def scratch(self) -> list:
        """The scratch tensors the writer fills, indexed [layer, row, ...]."""
        raise NotImplementedError

    def verify(self):
        raise NotImplementedError

    def committed(self) -> list:
        raise NotImplementedError

    def commit(self):
        hybrid = object.__new__(HybridLinearAttnBackend)
        hybrid.linear_attn_backend = self.backend
        slots = torch.tensor(_SLOTS[:_LIVE], dtype=torch.int64, device="cuda")
        hybrid.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=torch.tensor(
                _LAST_STEPS, dtype=torch.int64, device="cuda"
            ),
            mamba_track_indices=None,
            mamba_steps_to_track=None,
            model=None,
            req_pool_indices=self.req_pool_indices[:_LIVE],
            state_slots=ForwardStateSlots(working=slots),
        )

    def states(self) -> list:
        return [t.clone() for t in self.committed()]

    def restore(self, states):
        for dst, src in zip(self.committed(), states):
            dst.copy_(src)


class _FixtureHarness(_Harness):
    def _bind_rows(self, fixture):
        batch = fixture.forward_batch
        rows = torch.tensor(_ROWS, dtype=torch.int64, device="cuda")
        mapping = fixture.runner.req_to_token_pool.req_index_to_mamba_index_mapping
        mapping[rows] = torch.tensor(_SLOTS, dtype=mapping.dtype, device="cuda")
        batch.req_pool_indices = rows.to(batch.req_pool_indices.dtype)
        self.req_pool_indices = batch.req_pool_indices
        self.backend = fixture.backend
        self.pool = fixture.runner.req_to_token_pool.mamba_pool
        self.fixture = fixture
        with forward_context(ForwardContext(attn_backend=fixture.backend)):
            fixture.backend.init_forward_metadata(batch)

    def committed(self):
        return [self.pool.mamba_cache.temporal, self.pool.mamba_cache.conv[0]]

    def scratch(self):
        spec = self.pool.get_speculative_mamba2_params_all_layers()
        out = [spec.intermediate_ssm]
        out += [w for w in spec.intermediate_conv_window if w.numel() > 0]
        return out


class _Mamba2(_FixtureHarness):
    CASE = Mamba2AttentionCase(
        name="pp_spec_verify_rows_mamba2",
        backend="triton",
        forward_mode=ForwardMode.TARGET_VERIFY,
        num_heads=DEFAULT_NUM_HEADS,
        head_dim=DEFAULT_HEAD_DIM,
        state_size=DEFAULT_STATE_SIZE,
        n_groups=DEFAULT_N_GROUPS,
        conv_kernel=DEFAULT_CONV_KERNEL,
        mamba_chunk_size=DEFAULT_MAMBA_CHUNK_SIZE,
        hidden_size=DEFAULT_HIDDEN_SIZE,
        page_size=16,
        prefix_lens=(4, 7, 1),
        extend_lens=(_DRAFT_TOKENS,) * 3,
    )

    def __init__(self, testcase):
        fixture = build_mamba2_attention_fixture(
            testcase, self.CASE, runner_batch_size=_POOL_SIZE
        )
        _prepare_spec_verify_batch(
            self.CASE, fixture.forward_batch, topk=1, device="cuda", spec_kind="eagle"
        )
        # A served verify batch carries no extend token count, so Mamba2 runs
        # it as decodes with draft tokens rather than as prefills.
        fixture.forward_batch.extend_num_tokens = None
        self._bind_rows(fixture)
        self.inputs = mamba2_fixture_inputs(fixture)

    def verify(self):
        with forward_context(ForwardContext(attn_backend=self.backend)):
            run_mamba2_forward(self.fixture, self.fixture.forward_batch, self.inputs)


class _Lightning(_FixtureHarness):
    CASE = LightningAttentionCase(
        name="pp_spec_verify_rows_lightning",
        backend="triton",
        forward_mode=ForwardMode.TARGET_VERIFY,
        num_heads=2,
        page_size=16,
        prefix_lens=(4, 7, 1),
        extend_lens=(_DRAFT_TOKENS,) * 3,
    )

    def __init__(self, testcase):
        fixture = build_lightning_attention_fixture(
            testcase, self.CASE, runner_batch_size=_POOL_SIZE
        )
        _prepare_spec_verify_batch(
            self.CASE, fixture.forward_batch, topk=1, device="cuda", spec_kind="eagle"
        )
        self._bind_rows(fixture)
        self.inputs = lightning_fixture_inputs(fixture)

    def committed(self):
        return [self.pool.mamba_cache.temporal]

    def scratch(self):
        spec = self.pool.get_speculative_mamba2_params_all_layers()
        return [spec.intermediate_ssm]

    def verify(self):
        with forward_context(ForwardContext(attn_backend=self.backend)):
            run_lightning_forward(self.fixture, self.fixture.forward_batch, self.inputs)


class _Lfm2(_Harness):
    """LFM2's depthwise short conv through ShortConvAttnBackend's handle."""

    DIM = 64

    def __init__(self, testcase):
        del testcase
        shape = Mamba2StateShape.create(
            tp_world_size=1,
            intermediate_size=self.DIM,
            n_groups=0,
            num_heads=1,
            head_dim=1,
            state_size=0,
            conv_kernel=3,
        )
        req_pool = HybridReqToTokenPool(
            size=_POOL_SIZE,
            mamba_size=_POOL_SIZE,
            mamba_spec_state_size=_POOL_SIZE,
            row_width=16,
            device="cuda",
            enable_memory_saver=False,
            cache_params=Mamba2CacheParams(shape=shape, layers=[0]),
            mamba_layer_ids=[0],
            enable_mamba_extra_buffer=False,
            speculative_num_draft_tokens=_DRAFT_TOKENS,
        )
        self.pool = req_pool.mamba_pool
        slots = torch.tensor(_SLOTS, dtype=torch.int64, device="cuda")
        backend = object.__new__(ShortConvAttnBackend)
        backend.req_to_token_pool = req_pool
        backend.state_pool = self.pool
        backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(part_view=lambda part: None)
        )
        backend.state_layer_cache = self.pool.mamba2_layer_cache
        backend.forward_metadata = ForwardMetadata(
            query_start_loc=None, mamba_cache_indices=slots
        )
        backend._cache_indices = slots
        backend._has_initial_state = None
        backend._slot_ids_cpu = None
        backend._has_prefix_cpu = None
        self.backend = backend

        gen = torch.Generator(device="cuda").manual_seed(0)
        conv = nn.Module()
        register_shortconv_verify_buffers(conv)
        conv.cuda()
        conv.conv_weight = torch.randn(
            self.DIM, 3, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        conv.conv_bias = None
        self.conv = conv
        self.bx = torch.randn(
            len(_ROWS) * _DRAFT_TOKENS,
            self.DIM,
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen,
        )
        conv_state = self.pool.mamba_cache.conv[0]
        conv_state.copy_(torch.randn(conv_state.shape, generator=gen, device="cuda"))
        self.req_pool_indices = torch.tensor(_ROWS, dtype=torch.int64, device="cuda")
        self.forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            req_pool_indices=self.req_pool_indices,
        )

    def committed(self):
        return [self.pool.mamba_cache.conv[0]]

    def scratch(self):
        spec = self.pool.get_speculative_mamba2_params_all_layers()
        return list(spec.intermediate_conv_window)

    def verify(self):
        meta = self.backend.conv_state_metadata(0, self.forward_batch)
        shortconv_target_verify(self.conv, self.bx, meta, _DRAFT_TOKENS, "LFM2")


_HARNESSES = {"mamba2": _Mamba2, "lfm2": _Lfm2, "lightning": _Lightning}


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestPPSpecVerifyScratchRows(CustomTestCase):
    def _reference(self, make):
        """Committed states with batch-position scratch rows (PP spec off)."""
        h = make(self)
        with torch.no_grad():
            h.verify()
            h.commit()
        return h.states()

    def _assert_pp_rows(self, h, reference):
        for scratch in h.scratch():
            for row in _UNHELD_ROWS:
                self.assertTrue(
                    torch.isnan(scratch[:, row]).all(),
                    f"verify wrote scratch row {row}, which no live request holds",
                )
        with envs.SGLANG_ENABLE_PP_SPEC.override(True), torch.no_grad():
            h.commit()
        for actual, expected in zip(h.committed(), reference):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_commit_reads_the_rows_verify_wrote(self):
        """Verify writes each request's scratch at its request row, and the
        padded entry at row 0, so the PP commit reproduces the state a
        batch-position verify and commit produce."""
        for name, make in _HARNESSES.items():
            with self.subTest(writer=name):
                reference = self._reference(make)
                h = make(self)
                for scratch in h.scratch():
                    _fill_nan(scratch)
                with envs.SGLANG_ENABLE_PP_SPEC.override(True), torch.no_grad():
                    h.verify()
                self._assert_pp_rows(h, reference)

    def test_graph_replay_writes_the_replayed_rows(self):
        """A captured verify takes its scratch rows from the request rows it
        replays with, not from the rows it was captured with."""
        for name, make in _HARNESSES.items():
            with self.subTest(writer=name):
                reference = self._reference(make)
                h = make(self)
                initial = h.states()
                final_rows = h.req_pool_indices.clone()
                h.req_pool_indices.copy_(torch.tensor(_CAPTURE_ROWS, device="cuda"))
                graph = torch.cuda.CUDAGraph()
                with envs.SGLANG_ENABLE_PP_SPEC.override(True), torch.no_grad():
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        h.verify()  # warmup
                    torch.cuda.current_stream().wait_stream(stream)
                    with torch.cuda.graph(graph):
                        h.verify()
                torch.cuda.synchronize()
                h.restore(initial)
                for scratch in h.scratch():
                    _fill_nan(scratch)
                h.req_pool_indices.copy_(final_rows)
                graph.replay()
                torch.cuda.synchronize()
                self._assert_pp_rows(h, reference)


if __name__ == "__main__":
    unittest.main()
