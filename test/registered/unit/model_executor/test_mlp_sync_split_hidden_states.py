"""Split auxiliary captures retain token rows through DP padding and trim."""

import sys
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.distributed import parallel_state
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.layers.aux_hidden_states import (
    pack_aux_hidden_states,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.srt.speculative.eagle_info import EagleDraftExtendInput, EagleDraftInput
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _captures(rows):
    # Different widths and dtypes make capture order and per-tensor padding visible.
    return (
        torch.arange(rows * 3, dtype=torch.float64).reshape(rows, 3),
        torch.arange(rows * 5, dtype=torch.int64).reshape(rows, 5) + 100,
        torch.arange(rows * 2, dtype=torch.float32).reshape(rows, 2) + 200,
    )


def _representation(kind, captures):
    if kind == "tensor":
        return captures[0]
    return tuple(captures) if kind == "tuple" else list(captures)


def _assert_captures(actual, expected, kind, rows):
    if kind == "tensor":
        assert isinstance(actual, torch.Tensor)
        actual, expected = (actual,), expected[:1]
    else:
        assert type(actual) is (tuple if kind == "tuple" else list)
    assert len(actual) == len(expected)
    for value, capture in zip(actual, expected, strict=True):
        assert value.shape == (rows, *capture.shape[1:])
        assert value.dtype == capture.dtype
        assert value.device == capture.device
        torch.testing.assert_close(value[: capture.shape[0]], capture[:rows])
        if rows > capture.shape[0]:
            torch.testing.assert_close(
                value[capture.shape[0] :],
                capture.new_zeros(rows - capture.shape[0], *capture.shape[1:]),
            )


def _batch(mode=ForwardMode.EXTEND, rows=5, bs=2, spec=None):
    return ForwardBatch(
        forward_mode=mode,
        batch_size=bs,
        input_ids=torch.arange(rows),
        positions=torch.arange(rows),
        req_pool_indices=torch.arange(bs),
        seq_lens=torch.ones(bs, dtype=torch.int64),
        out_cache_loc=torch.arange(rows),
        seq_lens_sum=rows,
        spec_info=spec,
    )


def _runner():
    runner = MagicMock()
    runner.attn_backend.get_cpu_graph_seq_len_fill_value.return_value = 1
    runner.attn_backend.get_cuda_graph_seq_len_fill_value.return_value = 1
    return runner


@pytest.mark.parametrize("kind", ["tuple", "list", "tensor"])
@pytest.mark.parametrize("draft_type", [EagleDraftInput, EagleDraftExtendInput])
def test_padding_preserves_each_capture(kind, draft_type):
    captures = _captures(5)
    source = _representation(kind, captures)
    spec = draft_type(hidden_states=source)
    batch = _batch(spec=spec)

    batch._pad_inputs_to_size(_runner(), num_tokens=8, bs=3)

    assert batch.hidden_states_backup is source
    _assert_captures(spec.hidden_states, captures, kind, 8)
    # The original owned captures and their row counts are not changed in place.
    _assert_captures(source, captures, kind, 5)


@pytest.mark.parametrize("draft_type", [EagleDraftInput, EagleDraftExtendInput])
def test_padding_preserves_none(draft_type):
    spec = draft_type(hidden_states=None)
    batch = _batch(spec=spec)
    batch._pad_inputs_to_size(_runner(), num_tokens=8, bs=3)
    assert batch.hidden_states_backup is None
    assert spec.hidden_states is None
    assert batch.positions.shape[0] == 8


CASES = [
    "decode",
    "idle",
    "extend",
    "draft-decode",
    "verify",
    "draft-extend",
    "draft-extend-v2",
    "spec-extend",
    "spec-idle",
]


def _trim_batch(case):
    spec = None
    mode = ForwardMode.EXTEND
    bs, rows = 2, 2
    if case == "decode":
        mode = ForwardMode.DECODE
    elif case == "idle":
        mode, bs, rows = ForwardMode.IDLE, 0, 0
    elif case == "extend":
        rows = 4
    elif case == "draft-decode":
        mode, rows = ForwardMode.DECODE, 4
        spec = EagleDraftInput()
    elif case == "verify":
        mode, rows = ForwardMode.TARGET_VERIFY, 4
        spec = SpecInput(SpecInputType.EAGLE_VERIFY)
        spec.num_tokens_per_req = 2
    elif case == "draft-extend":
        spec = EagleDraftExtendInput(
            num_correct_drafts=torch.zeros(5, dtype=torch.int64),
            num_accept_tokens=torch.ones(5, dtype=torch.int64),
        )
    elif case == "draft-extend-v2":
        mode, rows = ForwardMode.DRAFT_EXTEND_V2, 4
        spec = EagleDraftExtendInput(num_tokens_per_req=2)
    elif case == "spec-extend":
        spec = EagleDraftInput()
    elif case == "spec-idle":
        mode, bs, rows = ForwardMode.IDLE, 0, 0
        spec = EagleDraftInput()
    batch = _batch(mode, bs=5, spec=spec)
    batch._original_batch_size = bs
    batch._original_num_tokens = rows
    # Prefix lengths must not become an output token count.
    batch.seq_lens_sum = 99
    return batch, rows


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("kind", ["tuple", "tensor"])
def test_trim_keeps_branch_rows_and_restores_input(case, kind):
    batch, rows = _trim_batch(case)
    source = _representation(kind, _captures(rows))
    if batch.spec_info is not None:
        batch.hidden_states_backup = source
        batch.spec_info.hidden_states = _representation(kind, _captures(5))
    captures = _captures(5)
    output = LogitsProcessorOutput(
        next_token_logits=torch.arange(35).reshape(5, 7),
        hidden_states=_representation(kind, captures),
        last_hidden_states=torch.arange(20).reshape(5, 4),
    )
    last = output.last_hidden_states
    logits = output.next_token_logits

    batch.post_forward_mlp_sync_batch(output)

    _assert_captures(output.hidden_states, captures, kind, rows)
    torch.testing.assert_close(output.last_hidden_states, last[:rows])
    torch.testing.assert_close(output.next_token_logits, logits[:rows])
    if batch.spec_info is not None:
        assert batch.spec_info.hidden_states is source
    if case == "draft-decode":
        assert batch.positions.shape[0] == rows


@pytest.mark.parametrize("case", CASES)
def test_trim_preserves_none(case):
    batch, rows = _trim_batch(case)
    if batch.spec_info is not None:
        batch.hidden_states_backup = torch.zeros(rows, 3)
    output = LogitsProcessorOutput(next_token_logits=torch.ones(5, 7))
    batch.post_forward_mlp_sync_batch(output)
    assert output.hidden_states is None
    assert output.last_hidden_states is None
    assert output.next_token_logits.shape[0] == rows


@pytest.mark.parametrize("recorded_tokens", [None, 3], ids=["unpadded", "padded"])
def test_draft_decode_without_hidden_input_uses_token_metadata(recorded_tokens):
    spec = EagleDraftInput(hidden_states=None)
    batch = _batch(ForwardMode.DECODE, spec=spec)
    batch.hidden_states_backup = None
    batch._original_num_tokens = recorded_tokens
    output = LogitsProcessorOutput(next_token_logits=torch.ones(5, 7))

    batch.post_forward_mlp_sync_batch(output)

    rows = 5 if recorded_tokens is None else recorded_tokens
    assert batch.positions.shape[0] == rows
    assert output.next_token_logits.shape[0] == rows
    assert output.hidden_states is None
    assert spec.hidden_states is None


@pytest.mark.parametrize("kind", ["tuple", "list"])
def test_prepare_and_post_forward_restore_zero_row_idle_captures(kind):
    source = _representation(kind, _captures(0))
    spec = EagleDraftInput(hidden_states=source, num_tokens_per_req=1)
    batch = _batch(ForwardMode.IDLE, rows=0, bs=0, spec=spec)
    batch.global_num_tokens_cpu = [0, 4]
    batch.global_num_tokens_for_logprob_cpu = [0, 4]
    batch.global_num_tokens_gpu = torch.zeros(2, dtype=torch.int32)
    runner = _runner()
    runner.is_draft_worker = True
    runner.attn_tp_sequence_sharded.return_value = False
    group = GroupCoordinator.__new__(GroupCoordinator)
    group.world_size = 1
    group.rank_in_group = 0
    override = get_context().override_server_args(
        tp_size=2,
        attn_dp_size=2,
        cuda_graph_config=CudaGraphConfig(prefill=PhaseConfig(bs=[])),
    )
    override.install()
    try:
        with (
            get_flags().dp.override(enabled=True),
            get_parallel().override(tp_rank=0, attn_tp_rank=0, attn_dp_rank=0),
            patch.object(parallel_state, "_TP", group),
            parallel_state.patch_tensor_parallel_group(group, owns_attention=True),
            patch("sglang.srt.model_executor.forward_batch_info._is_cpu", True),
        ):
            batch.prepare_mlp_sync_batch(runner)
    finally:
        override.restore()

    _assert_captures(spec.hidden_states, _captures(0), kind, 4)
    assert batch.batch_size == 4
    output = LogitsProcessorOutput(
        next_token_logits=torch.ones(4, 7),
        hidden_states=_representation(kind, _captures(4)),
        last_hidden_states=torch.ones(4, 6),
    )
    batch.post_forward_mlp_sync_batch(output)
    assert batch.forward_mode == ForwardMode.IDLE
    assert batch.batch_size == 0
    assert spec.hidden_states is source
    _assert_captures(output.hidden_states, _captures(4), kind, 0)
    assert output.last_hidden_states.shape == (0, 6)


@pytest.mark.parametrize("kind", ["tuple", "list"])
@pytest.mark.parametrize("count", [0, 1], ids=["empty", "one-capture"])
def test_empty_and_single_capture_collections_keep_their_kind(kind, count):
    source = _representation(kind, _captures(5)[:count])
    spec = EagleDraftExtendInput(hidden_states=source)
    batch = _batch(spec=spec)
    batch._pad_inputs_to_size(_runner(), num_tokens=8, bs=2)
    _assert_captures(spec.hidden_states, _captures(5)[:count], kind, 8)
    output = LogitsProcessorOutput(
        next_token_logits=torch.ones(8, 7),
        hidden_states=spec.hidden_states,
        last_hidden_states=torch.ones(8, 4),
    )
    batch.post_forward_mlp_sync_batch(output)
    _assert_captures(output.hidden_states, _captures(5)[:count], kind, 2)
    assert output.last_hidden_states.shape == (2 if count else 0, 4)
    assert spec.hidden_states is source


def test_none_mapper_does_not_call_tensor_transform():
    from sglang.srt.layers.aux_hidden_states import map_aux_hidden_states

    def transform(tensor):
        pytest.fail("None must not call a tensor transform")

    assert map_aux_hidden_states(None, transform) is None


@pytest.mark.parametrize("count", [1, 3])
def test_existing_packer_accepts_tuple_for_tensor_only_fallback(count):
    captures = tuple(torch.full((2, 4), float(i)) for i in range(count))
    actual = pack_aux_hidden_states(captures)
    torch.testing.assert_close(actual, torch.cat(captures, dim=-1))
    if count == 1:
        assert actual is captures[0]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
