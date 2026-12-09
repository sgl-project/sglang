# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Variable-width shared-context attention on the host: which batches get its
layout and replay, and the stream-K plan."""

import collections
import contextlib
import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.beam_shared_context_variable_width import (
    BEAMS_PER_TILE,
    HEADER_FIELDS,
    TILE_FIELDS,
)
from sglang.kernels.ops.attention.beam_shared_context_variable_width_stream_k import (
    build_stream_k_plan,
    work_units,
)
from sglang.srt.beam_search import (
    beam_decode_cuda_graph_runner,
    forward_inputs,
    shared_context_attention,
    trie_output_head,
)
from sglang.srt.beam_search.batch_tail import BeamTailEntry
from sglang.srt.beam_search.beam_decode_cuda_graph_runner import (
    BeamGraphInputs,
    TrieLevelsInput,
)
from sglang.srt.beam_search.forward_inputs import build_beam_forward_inputs
from sglang.srt.beam_search.shared_context_attention_variable_width import (
    StreamKGrid,
    VariableWidthSharedContextInput,
    build_variable_width_metadata,
)
from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels.beam_shared_context_variable_width import (
    ALWAYS_SPLIT,
    NEVER_SPLIT,
    stream_k_split_cost,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_TRIE_CONFIG = TrieOutputHeadConfig(
    tensor_path="/unused/trie_output_head.safetensors",
    token_start=8,
    codebook_size=4,
    num_codebooks=2,
)


def _model_runner(compact_head=True):
    """The model runner fields the forward-input builders and the beam graph
    inputs read."""
    return SimpleNamespace(
        beam_trie_compact_enabled=compact_head,
        lora_manager=None,
        model_config=SimpleNamespace(context_len=8),
        device=torch.device("cpu"),
        max_decode_logits_rows=lambda: 600,
    )


@contextlib.contextmanager
def _shared_context_server():
    """The settings of a server with shared-context attention on and supported,
    running SGLANG_BEAM_SHARED_CONTEXT_KERNEL=variable_width."""
    with contextlib.ExitStack() as stack:
        overrides = (
            (envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION, True),
            (envs.SGLANG_BEAM_SHARED_CONTEXT_KERNEL, "variable_width"),
            (envs.SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH, None),
        )
        for setting, value in overrides:
            stack.enter_context(setting.override(value))
        stack.enter_context(
            patch.object(
                shared_context_attention, "supports_shared_context", return_value=True
            )
        )
        for module in (trie_output_head, forward_inputs, beam_decode_cuda_graph_runner):
            stack.enter_context(
                patch.object(module, "get_beam_trie_config", return_value=_TRIE_CONFIG)
            )
        yield


# An entry of _decode_batch's `widths` for a group with no member rows left.
FINISHED_GROUP = 0


def _decode_batch(widths, prompt_len=7, decode_len=2):
    """A decode batch of one request per entry of `widths`: a beam width, or
    FINISHED_GROUP (the leader of a beam group that has no member rows left).

    Rows are laid out as the scheduler does: one row per request, in order, then
    each live beam group's member rows.
    """
    reqs, entries, leader_lens, member_lens = [], [], [], []
    for row, width in enumerate(widths):
        group = SimpleNamespace(prompt_len=prompt_len, num_generated=decode_len - 1)
        reqs.append(SimpleNamespace(beam_group=group))
        leader_lens.append(prompt_len + decode_len)
        if width != FINISHED_GROUP:
            num_members = width - 1
            start = len(member_lens)
            entries.append(
                BeamTailEntry(
                    group=group, leader_idx=row, start=start, end=start + num_members
                )
            )
            member_lens.extend([prompt_len + decode_len] * num_members)
    seq_lens = torch.tensor(leader_lens + member_lens, dtype=torch.int64)
    return SimpleNamespace(
        reqs=reqs,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
        beam_tail=SimpleNamespace(num_base_rows=len(reqs), entries=entries),
        forward_mode=SimpleNamespace(is_decode=lambda: True),
        device=torch.device("cpu"),
    )


def _variable_width_graph_inputs(max_rows, *, trie_head=True):
    return BeamGraphInputs(
        trie_levels_input=(
            TrieLevelsInput(max_rows=max_rows, device="cpu") if trie_head else None
        ),
        shared_context_input=VariableWidthSharedContextInput(
            max_rows=max_rows, device="cpu", stream_k_grid=None
        ),
        logits_in_lm_head_dtype=False,
    )


def _read_layout(layout):
    """What a layout buffer without a stream-K plan holds: (real rows, tiles)."""
    num_tiles, num_real_rows = layout[:HEADER_FIELDS].tolist()
    tiles = layout[HEADER_FIELDS : HEADER_FIELDS + TILE_FIELDS * num_tiles]
    return num_real_rows, tiles.view(num_tiles, TILE_FIELDS).tolist()


def _rows_in_tiles(layout):
    """The row of every beam of every tile of a layout, tile by tile."""
    _, tiles = _read_layout(layout)
    rows = []
    for leader_row, first_member_row, num_members, _, first_beam in tiles:
        beam_width = num_members + 1
        for beam in range(first_beam, min(first_beam + BEAMS_PER_TILE, beam_width)):
            rows.append(leader_row if beam == 0 else first_member_row + beam - 1)
    return rows


class TestVariableWidthBeamGraphInputs(CustomTestCase):
    def test_any_widths_load_into_a_larger_graph(self):
        """Variable-width graphs take a batch of any widths and of fewer rows than
        they hold. Loaded over a larger earlier batch's layout, the batch's tiles
        must cover each of its rows exactly once."""
        with _shared_context_server():
            inputs = _variable_width_graph_inputs(max_rows=600)
            self.assertTrue(inputs.can_capture(431))
            captured = inputs.prepare_capture_inputs(512)
            runner = _model_runner()
            inputs.load_replay_inputs(
                build_beam_forward_inputs(_decode_batch((300, 300)), runner)
            )
            beam = build_beam_forward_inputs(_decode_batch((2, 129, 300)), runner)
            self.assertEqual(beam.trie_levels.shape[0], 431)
            self.assertTrue(inputs.can_replay(beam, graph_size=512))
            inputs.load_replay_inputs(beam)

            layout = captured.attention_metadata.layout
            num_real_rows, tiles = _read_layout(layout)
            leader_rows = {leader_row for leader_row, _, _, _, _ in tiles}
            self.assertEqual((num_real_rows, len(leader_rows)), (431, 3))
            self.assertEqual(sorted(_rows_in_tiles(layout)), list(range(431)))

    def test_dense_head_batch_replays_without_trie_levels(self):
        """With the compact trie head off, a beam batch carries its variable-width
        layout and no trie levels; a graph captured without levels replays it."""
        with _shared_context_server():
            inputs = _variable_width_graph_inputs(max_rows=600, trie_head=False)
            captured = inputs.prepare_capture_inputs(512)
            self.assertIsNone(captured.trie_levels)
            beam = build_beam_forward_inputs(
                _decode_batch((2, 129, 300)), _model_runner(compact_head=False)
            )
            self.assertIsNone(beam.trie_levels)
            self.assertTrue(inputs.can_replay(beam, graph_size=512))
            inputs.load_replay_inputs(beam)
            self.assertEqual(
                sorted(_rows_in_tiles(captured.attention_metadata.layout)),
                list(range(431)),
            )

    def test_variable_width_graph_takes_no_ordinary_attention_batch(self):
        """A batch that the layout builder turned away (here: a finished group's
        leader is still in it) carries no layout; replaying it would attend the
        previous batch's groups."""
        with _shared_context_server():
            inputs = _variable_width_graph_inputs(max_rows=600)
            inputs.prepare_capture_inputs(512)
            beam = build_beam_forward_inputs(
                _decode_batch((129, FINISHED_GROUP, 300)), _model_runner()
            )
            self.assertIsNotNone(beam.trie_levels)
            self.assertIsNone(beam.attention_metadata)
            self.assertFalse(inputs.can_replay(beam, graph_size=512))

    def test_layout_buffer_holds_the_most_tiles_of_the_largest_graph(self):
        """A graph's rows hold the most tiles when every group has two beams. The
        layout of that batch, with a stream-K plan before its tiles, fills the
        buffer that the graphs captured."""
        max_rows = 64
        grid = StreamKGrid(q_heads=1, num_ctas=7)
        shared_context_input = VariableWidthSharedContextInput(
            max_rows=max_rows, device="cpu", stream_k_grid=grid
        )
        graph_layout = shared_context_input.prepare_capture_inputs(max_rows).layout
        metadata = build_variable_width_metadata(
            _decode_batch((2,) * (max_rows // 2)), stream_k_grid=grid
        )
        self.assertEqual(len(metadata.layout), len(graph_layout))
        shared_context_input.load_replay_inputs(metadata)
        self.assertEqual(graph_layout.tolist(), metadata.layout.tolist())


# Tokens of a prompt block in the stream-K kernel.
PROMPT_BLOCK = 64


class TestStreamKPlan(CustomTestCase):
    def test_plan_attends_every_work_unit_once_and_merges_what_it_splits(self):
        """What the stream-K kernels rely on, for any batch, grid and way to place
        the ranges:
        - the parts of a (tile, head) cover its work units once and in order;
        - a (tile, head) in a single part is written directly;
        - a split one is merged once, from the CTA with its first part to the CTA
          with its last;
        - the merge kernel reads each part from the slot its CTA wrote.
        """
        # (prompt blocks, decode steps) of each tile.
        batches = {
            "one request": [(32, 2)] * 2,
            "eight requests": [(32, 2)] * 16,
            "uneven tiles": [(1, 1), (11, 3), (1, 5), (32, 1), (8, 2), (3, 1)],
            "one tiny tile": [(1, 1)],
        }
        # None: the plan chooses how to place the ranges, as in serving.
        for (name, tiles), q_heads, num_ctas, split_cost_units in itertools.product(
            batches.items(),
            (1, 16),
            (1, 3, 7, 64, 188),
            (None, NEVER_SPLIT, ALWAYS_SPLIT),
        ):
            with contextlib.ExitStack() as stack:
                stack.enter_context(
                    self.subTest(
                        batch=name,
                        q_heads=q_heads,
                        num_ctas=num_ctas,
                        split=split_cost_units,
                    )
                )
                if split_cost_units is not None:
                    stack.enter_context(stream_k_split_cost(split_cost_units))
                split_tile_qheads = self._check_plan(
                    tiles, q_heads=q_heads, num_ctas=num_ctas
                )
                if split_cost_units == NEVER_SPLIT:
                    self.assertEqual(split_tile_qheads, 0)
                if split_cost_units == ALWAYS_SPLIT and num_ctas == 188:
                    self.assertGreater(split_tile_qheads, 0)

    def _check_plan(self, tiles, *, q_heads, num_ctas):
        """Check one plan as the kernels read it; returns its number of split
        (tile, head) pairs."""
        # Of each (tile, head), in the plan's order.
        num_work_units = [
            blocks + steps for blocks, steps in tiles for _ in range(q_heads)
        ]
        plan = build_stream_k_plan(
            work_units_per_tile=[
                work_units(prompt_len=PROMPT_BLOCK * blocks, decode_len=steps)
                for blocks, steps in tiles
            ],
            q_heads=q_heads,
            num_ctas=num_ctas,
        ).tolist()
        self.assertEqual(len(plan), num_ctas)

        # Per (tile, head), its parts in CTA order:
        # (cta, work start, work end, partial, slot).
        parts = collections.defaultdict(list)
        # Per merged (tile, head): the CTAs whose slots the merge kernel reads.
        merges = {}
        # CTAs with an empty range; each marks its slot 2 * cta empty.
        empty_ctas = set()
        for cta, row in enumerate(plan):
            start_tile, start_head, start_work, end_tile, end_head, end_work = row[:6]
            merge_end = row[6]
            first_tile_qhead = start_tile * q_heads + start_head
            end_tile_qhead = end_tile * q_heads + end_head
            is_empty = first_tile_qhead == end_tile_qhead and start_work == end_work
            if is_empty:
                empty_ctas.add(cta)
            stop_tile_qhead = (
                first_tile_qhead if is_empty else end_tile_qhead + (end_work > 0)
            )
            for tile_qhead in range(first_tile_qhead, stop_tile_qhead):
                work_start = start_work if tile_qhead == first_tile_qhead else 0
                stops_early = tile_qhead == end_tile_qhead
                parts[tile_qhead].append(
                    (
                        cta,
                        work_start,
                        end_work if stops_early else num_work_units[tile_qhead],
                        work_start > 0 or stops_early,
                        2 * cta + (0 if work_start > 0 else 1),
                    )
                )
            starts_tile_qhead = (start_tile, start_head) != (end_tile, end_head) or (
                start_work == 0
            )
            if end_work > 0 and starts_tile_qhead:
                self.assertNotIn(end_tile_qhead, merges)
                merges[end_tile_qhead] = list(range(cta, merge_end))

        written_slots = [2 * cta for cta in empty_ctas]
        for tile_qhead, num_units in enumerate(num_work_units):
            tile_qhead_parts = parts[tile_qhead]
            starts = [start for _, start, _, _, _ in tile_qhead_parts]
            ends = [end for _, _, end, _, _ in tile_qhead_parts]
            self.assertEqual(starts, [0, *ends[:-1]])
            self.assertEqual(ends[-1], num_units)
            self.assertTrue(all(start < end for start, end in zip(starts, ends)))
            if len(tile_qhead_parts) == 1:
                self.assertFalse(tile_qhead_parts[0][3])
                self.assertNotIn(tile_qhead, merges)
                continue
            self.assertTrue(all(partial for _, _, _, partial, _ in tile_qhead_parts))
            part_slots = {cta: slot for cta, _, _, _, slot in tile_qhead_parts}
            written_slots += part_slots.values()
            merged_ctas = merges[tile_qhead]
            self.assertEqual(
                merged_ctas,
                list(range(tile_qhead_parts[0][0], tile_qhead_parts[-1][0] + 1)),
            )
            # The merge kernel reads slot 2 * c + 1 of the first of them, slot 2 * c
            # of the others; one without a part has an empty range.
            for cta in merged_ctas:
                slot = 2 * cta + (1 if cta == merged_ctas[0] else 0)
                if cta in part_slots:
                    self.assertEqual(slot, part_slots[cta])
                else:
                    self.assertIn(cta, empty_ctas)
        self.assertEqual(len(written_slots), len(set(written_slots)))
        return len(merges)


if __name__ == "__main__":
    unittest.main()
