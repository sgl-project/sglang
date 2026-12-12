"""Unit tests for token embedding override support.

Covers:
- PositionalEmbeds dataclass (embed_types.py)
- convert_embeds_to_tensors (utils.py)
- TokenizerManager._resolve_embed_overrides (tokenizer_manager.py)
- positional_embed_overrides on GenerateReqInput/EmbeddingReqInput (io_struct.py)
- Score mixin override resolution (tokenizer_manager_score_mixin.py)
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.constants import MIS_DELIMITER_TOKEN_ID
from sglang.srt.managers.embed_types import (
    PositionalEmbeds,
)
from sglang.srt.managers.io_struct import EmbeddingReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.managers.tokenizer_manager_score_mixin import (
    TokenizerManagerScoreMixin,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HIDDEN_DIM = 4


def _vec(val: float = 1.0) -> torch.Tensor:
    """Create a 1-D tensor of size HIDDEN_DIM."""
    return torch.full((HIDDEN_DIM,), val, dtype=torch.float32)


# ========================================================================
# PositionalEmbeds
# ========================================================================


class TestPositionalEmbeds(CustomTestCase):
    def setUp(self):
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")


# ========================================================================
# validate_positional_embed_overrides
# ========================================================================


# ========================================================================
# TokenizerManager._resolve_embed_overrides
# ========================================================================


class TestResolveEmbedOverrides(CustomTestCase):
    def setUp(self):
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def test_basic_resolution(self):
        embeds = [_vec(1), _vec(2)]
        pe = TokenizerManager._resolve_embed_overrides(
            input_ids=[10, 50, 20, 50, 30],
            token_id=50,
            embeds=embeds,
        )
        self.assertIsInstance(pe, PositionalEmbeds)
        self.assertEqual(pe.positions, [1, 3])
        self.assertEqual(pe.embeds.shape, (2, HIDDEN_DIM))


# ========================================================================
# io_struct: positional_embed_overrides on GenerateReqInput
# ========================================================================


# ========================================================================
# io_struct: embed override fields on EmbeddingReqInput
# ========================================================================


class TestEmbeddingReqInputEmbedOverride(CustomTestCase):
    def setUp(self):
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def test_override_fields_in_getitem(self):
        """embed_override_token_id, embed_overrides, and positional_embed_overrides
        are correctly sliced in __getitem__."""
        pe0 = PositionalEmbeds(embeds=[_vec(1)], positions=[0])
        pe1 = PositionalEmbeds(embeds=[_vec(2)], positions=[1])
        req = EmbeddingReqInput(
            input_ids=[[50, 10], [20, 50]],
            sampling_params=[{}, {}],
            embed_override_token_id=50,
            embed_overrides=[[_vec(1)], [_vec(2)]],
            positional_embed_overrides=[pe0, pe1],
        )
        req.normalize_batch_and_arguments()
        item0 = req[0]
        item1 = req[1]
        self.assertEqual(item0.embed_override_token_id, 50)
        self.assertEqual(len(item0.embed_overrides), 1)
        self.assertEqual(item0.positional_embed_overrides, pe0)
        self.assertEqual(item1.positional_embed_overrides, pe1)


# ========================================================================
# Score mixin: _resolve_overrides_for_sequence
# ========================================================================


class _FakeServerArgs:
    """Minimal stub for server_args."""

    def __init__(self, enable_mis=False):
        self.enable_mis = enable_mis


class _FakeMixin(TokenizerManagerScoreMixin):
    """Minimal stub to call mixin methods without a full TokenizerManager."""

    def __init__(self, enable_mis=False):
        self.server_args = _FakeServerArgs(enable_mis)
        self.tokenizer = None
        self.is_generation = True
        self.model_config = SimpleNamespace(token_id_vocab_size=128)


class TestResolveOverridesForSequence(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        self.mixin = _FakeMixin()

    def test_none_embeds_returns_empty(self):
        embeds, positions = self.mixin._resolve_overrides_for_sequence(
            token_ids=[10, 50, 20],
            embeds=None,
            embed_override_token_id=50,
        )
        self.assertEqual(embeds, [])
        self.assertEqual(positions, [])

    def test_basic_resolution(self):
        e1, e2 = _vec(1), _vec(2)
        embeds, positions = self.mixin._resolve_overrides_for_sequence(
            token_ids=[50, 10, 50],
            embeds=[e1, e2],
            embed_override_token_id=50,
        )
        self.assertEqual(len(embeds), 2)
        self.assertEqual(positions, [0, 2])

    def test_with_offset(self):
        embeds, positions = self.mixin._resolve_overrides_for_sequence(
            token_ids=[10, 50],
            embeds=[_vec()],
            embed_override_token_id=50,
            position_offset=100,
        )
        self.assertEqual(positions, [101])


# ========================================================================
# Score mixin: _build_token_id_inputs
# ========================================================================

DELIM_TOKEN = MIS_DELIMITER_TOKEN_ID


class TestBuildTokenIdInputs(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        self.mixin = _FakeMixin(enable_mis=True)

    # --- single-item mode, no embeds ---

    def test_single_item_no_embeds(self):
        _, input_ids, positional_embed_overrides, _ = self.mixin._build_token_id_inputs(
            query=[1, 2],
            items=[[3, 4], [5, 6]],
            item_first=False,
            use_multi_item_scoring=False,
            embed_override_token_id=None,
            query_embed_overrides=None,
            item_embed_overrides=None,
        )
        self.assertEqual(input_ids, [[1, 2, 3, 4], [1, 2, 5, 6]])
        self.assertIsNone(positional_embed_overrides)

    # --- multi-item mode, no embeds ---

    def test_multi_item_no_embeds(self):
        _, input_ids, positional_embed_overrides, _ = self.mixin._build_token_id_inputs(
            query=[1, 2],
            items=[[3, 4], [5, 6]],
            item_first=False,
            use_multi_item_scoring=True,
            embed_override_token_id=None,
            query_embed_overrides=None,
            item_embed_overrides=None,
        )
        # query<D>item1<D>item2<D>
        self.assertEqual(
            input_ids, [[1, 2, DELIM_TOKEN, 3, 4, DELIM_TOKEN, 5, 6, DELIM_TOKEN]]
        )
        self.assertIsNone(positional_embed_overrides)

    # --- single-item mode, with embeds ---

    def test_single_item_query_embeds(self):
        """Query placeholder overrides are resolved per item."""
        _, input_ids, positional_embed_overrides, _ = self.mixin._build_token_id_inputs(
            query=[50, 10],
            items=[[20, 30], [40, 50]],
            item_first=False,
            use_multi_item_scoring=False,
            embed_override_token_id=50,
            query_embed_overrides=[_vec(1)],
            item_embed_overrides=None,
        )
        self.assertEqual(input_ids, [[50, 10, 20, 30], [50, 10, 40, 50]])
        self.assertIsNotNone(positional_embed_overrides)
        self.assertEqual(len(positional_embed_overrides), 2)
        # Each item gets its own PositionalEmbeds with query override at pos 0
        self.assertEqual(positional_embed_overrides[0].positions, [0])
        self.assertEqual(positional_embed_overrides[1].positions, [0])

    def test_single_item_item_embeds(self):
        """Per-item overrides with correct position offsets."""
        _, input_ids, positional_embed_overrides, _ = self.mixin._build_token_id_inputs(
            query=[10, 20],
            items=[[50, 30]],
            item_first=False,
            use_multi_item_scoring=False,
            embed_override_token_id=50,
            query_embed_overrides=None,
            item_embed_overrides=[[_vec(2)]],
        )
        self.assertEqual(input_ids, [[10, 20, 50, 30]])
        self.assertIsNotNone(positional_embed_overrides)
        # item placeholder at index 0 of item, offset by query length 2
        self.assertEqual(positional_embed_overrides[0].positions, [2])

    def test_single_item_no_override_positions_returns_none_injection(self):
        """When no items have placeholders, positional_embed_overrides should be None."""
        _, input_ids, positional_embed_overrides, _ = self.mixin._build_token_id_inputs(
            query=[10, 20],
            items=[[30, 40]],
            item_first=False,
            use_multi_item_scoring=False,
            embed_override_token_id=50,
            query_embed_overrides=None,
            item_embed_overrides=[None],
        )
        self.assertIsNone(positional_embed_overrides)

    # --- multi-item mode, with embeds ---

    def test_multi_item_with_query_and_item_embeds(self):
        """Multi-item mode resolves query overrides once and item overrides per item."""
        _, input_ids, positional_embed_overrides, _ = self.mixin._build_token_id_inputs(
            query=[50, 10],
            items=[[20, 50], [30, 40]],
            item_first=False,
            use_multi_item_scoring=True,
            embed_override_token_id=50,
            query_embed_overrides=[_vec(1)],
            item_embed_overrides=[[_vec(2)], None],
        )
        # query<D>item1<D>item2<D> = [50,10, DELIM, 20,50, DELIM, 30,40, DELIM]
        self.assertEqual(len(input_ids), 1)
        self.assertIsNotNone(positional_embed_overrides)
        self.assertEqual(
            len(positional_embed_overrides), 1
        )  # single PositionalEmbeds for combined sequence
        pe = positional_embed_overrides[0]
        # query override at pos 0, item[0] override at pos 4 (query_len=2 + delim=1 + idx=1)
        self.assertIn(0, pe.positions)
        self.assertIn(4, pe.positions)
        self.assertEqual(pe.embeds.shape[0], 2)


# ========================================================================
# Score mixin: _build_token_id_inputs stacked path
# ========================================================================


def _stacked(n_rows: int, val: float = 1.0) -> torch.Tensor:
    return torch.full((n_rows, HIDDEN_DIM), val, dtype=torch.float32)


class TestBuildTokenIdInputsStacked(CustomTestCase):
    def setUp(self):
        self.mixin = _FakeMixin()

    def test_single_item_stacked_none_slot(self):
        stacked = _stacked(2, 5.0)
        _, input_ids, pe_overrides, _ = self.mixin._build_token_id_inputs(
            query=[50, 10],
            items=[[20, 50], [30, 40]],
            item_first=False,
            use_multi_item_scoring=False,
            embed_override_token_id=50,
            query_embed_overrides=None,
            item_embed_overrides=None,
            stacked_query_item_embed_overrides=[stacked, None],
        )
        self.assertEqual(input_ids, [[50, 10, 20, 50], [50, 10, 30, 40]])
        self.assertEqual(len(pe_overrides), 2)
        self.assertIs(pe_overrides[0].embeds, stacked)
        self.assertEqual(pe_overrides[0].positions, [0, 3])
        self.assertIsNone(pe_overrides[1])

    def test_multi_item_stacked_used_as_is(self):
        # One fused sequence; placeholders: query pos 0, item[0] pos 4
        # (query_len 2 + delim 1 + idx 1). item[1] has no placeholder.
        stacked = _stacked(2, 9.0)
        _, input_ids, pe_overrides, delim = self.mixin._build_token_id_inputs(
            query=[50, 10],
            items=[[20, 50], [30, 40]],
            item_first=False,
            use_multi_item_scoring=True,
            embed_override_token_id=50,
            query_embed_overrides=None,
            item_embed_overrides=None,
            stacked_query_item_embed_overrides=[stacked],
        )
        self.assertEqual(
            input_ids, [[50, 10, DELIM_TOKEN, 20, 50, DELIM_TOKEN, 30, 40, DELIM_TOKEN]]
        )
        self.assertEqual(len(pe_overrides), 1)
        self.assertEqual(pe_overrides[0].positions, [0, 4])
        self.assertIs(pe_overrides[0].embeds, stacked)


# ========================================================================
# Score mixin: score_request validation
# ========================================================================


if __name__ == "__main__":
    unittest.main()
