from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import (
    List,
    Optional,
    Tuple,
)

import numpy as np
import torch

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.constants import MIS_DELIMITER_TOKEN_ID
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.logprob_processor import RaggedRows
from sglang.srt.managers.io_struct import build_flat_top_logprobs_arrays
from sglang.srt.managers.req import Req
from sglang.srt.model_executor.forward_batch_info import extend_scoring_positions
from sglang.srt.runtime_context import get_exec

logger = logging.getLogger(__name__)


def _joined_rows(spans: list, dtype=None) -> np.ndarray:
    """The rows of ``[rows, k]`` CPU spans as one new array, without the last
    (the sampling token's). Always a copy: a span is a view of its forward's
    host buffer, which holds the whole batch's rows, and the request keeps
    the array until its output is sent. NumPy joins them: ``torch.cat`` on
    CPU tensors can stall on its intra-op thread pool (tens of milliseconds
    for a few megabytes on a many-core host)."""
    return np.concatenate([span.numpy() for span in spans], dtype=dtype)[:-1]


def _top_logprob_rows(chunk: list) -> list:
    """One forward's top-logprob entry for a request as rows: its
    ``[rows, k]`` spans when ``finalize_input_logprobs`` kept them, else the
    rows it gave."""
    if chunk and isinstance(chunk[0], torch.Tensor):
        return [row for span in chunk for row in span.tolist()]
    return chunk


@dataclass(kw_only=True, slots=True, frozen=True)
class SchedulerLogprobResultProcessor:
    model_config: ModelConfig

    def _process_input_token_logprobs(
        self, req: Req, input_token_logprobs: List
    ) -> None:
        """Process input token logprobs values and indices."""
        uses_scoring_positions = self._uses_scoring_positions(req)

        # Process logprob values - handle position-based scoring vs regular requests
        if uses_scoring_positions:
            # Position-based scoring: use all logprobs as-is
            req.logprob.input_token_logprobs_val = input_token_logprobs
        else:
            # Regular request: add None at start, remove last (sampling token)
            req.logprob.input_token_logprobs_val = [None] + input_token_logprobs[:-1]

        # Process logprob indices based on scoring type
        if uses_scoring_positions:
            # Position-based scores come from input_token_ids_logprobs, not input_token_logprobs.
            # But the shared pipeline requires input_token_logprobs_idx to be the same
            # length as input_token_logprobs_val (validated at line 816). We fill with
            # MIS_DELIMITER_TOKEN_ID as a dummy — score_request() ignores this field.
            position_count = len(self._scoring_positions(req))
            input_token_logprobs_idx = [MIS_DELIMITER_TOKEN_ID] * position_count
        else:
            # Regular request: include all tokens from logprob_start_len onwards
            input_token_logprobs_idx = req.origin_input_ids[req.logprob_start_len :]

        # Clip padded hash values from image tokens to prevent detokenization errors
        req.logprob.input_token_logprobs_idx = [
            x if x < self.model_config.token_id_vocab_size - 1 else 0
            for x in input_token_logprobs_idx
        ]

    def _process_input_top_logprobs(self, req: Req) -> None:
        """Process input top logprobs."""
        if req.logprob.top_logprobs_num <= 0:
            return

        uses_scoring_positions = self._uses_scoring_positions(req)

        flat = (
            req.return_flat_raw_top_logprobs
            and not uses_scoring_positions
            and self._assemble_flat_input_top_logprobs(req)
        )
        if not flat:
            # Initialize arrays - position-based scoring starts empty, others start with None
            req.logprob.input_top_logprobs_val = (
                [] if uses_scoring_positions else [None]
            )
            req.logprob.input_top_logprobs_idx = (
                [] if uses_scoring_positions else [None]
            )

            # Extend arrays with temp values
            for val, idx in zip(
                req.temp_input_top_logprobs_val,
                req.temp_input_top_logprobs_idx,
                strict=True,
            ):
                req.logprob.input_top_logprobs_val.extend(_top_logprob_rows(val))
                req.logprob.input_top_logprobs_idx.extend(_top_logprob_rows(idx))

            # Remove last token (sampling token) for non position-based scoring requests
            if not uses_scoring_positions:
                req.logprob.input_top_logprobs_val.pop()
                req.logprob.input_top_logprobs_idx.pop()

        if req.temp_input_top_logprobs_weights:
            # The same rows as above: one per input position after the first,
            # without the sampling token's.
            req.logprob.input_top_logprobs_weights = _joined_rows(
                req.temp_input_top_logprobs_weights, np.float32
            )

        if req.temp_input_logprob_columns:
            req.logprob.input_logprob_columns = {
                name: _joined_rows(spans)
                for name, spans in req.temp_input_logprob_columns.items()
            }
            req.temp_input_logprob_columns = None

        # Clean up temp storage
        req.temp_input_top_logprobs_idx = None
        req.temp_input_top_logprobs_val = None
        req.temp_input_top_logprobs_weights = None

    @staticmethod
    def _assemble_flat_input_top_logprobs(req: Req) -> bool:
        """The flat arrays of a request's prompt top logprobs straight from
        the forwards' ``[rows, k]`` spans (``finalize_input_logprobs`` kept
        them): what ``_flatten_input_top_logprobs`` builds from the nested
        rows, without a list per row. False, with nothing set, when a forward
        gave rows instead or there are no rows."""
        val_spans, idx_spans = [], []
        for val, idx in zip(
            req.temp_input_top_logprobs_val,
            req.temp_input_top_logprobs_idx,
            strict=True,
        ):
            if not all(isinstance(span, torch.Tensor) for span in (*val, *idx)):
                return False
            val_spans.extend(val)
            idx_spans.extend(idx)
        if not val_spans:
            return False
        # The leading None position, and no row for the sampling token.
        req.logprob.input_top_logprobs_val_flat = _joined_rows(val_spans, np.float32)
        req.logprob.input_top_logprobs_idx_flat = _joined_rows(idx_spans, np.int32)
        req.logprob.input_top_logprobs_flat_null_prefix = 1
        req.logprob.input_top_logprobs_val = []
        req.logprob.input_top_logprobs_idx = []
        return True

    def _flatten_input_top_logprobs(self, req: Req) -> None:
        """Replace the nested input top logprob rows with flat arrays for
        requests that opted into return_flat_raw_top_logprobs, so the batch
        output ships two ndarrays instead of num_positions * k python lists.
        """
        if req.logprob.top_logprobs_num <= 0:
            return
        try:
            (
                req.logprob.input_top_logprobs_val_flat,
                req.logprob.input_top_logprobs_idx_flat,
                req.logprob.input_top_logprobs_flat_null_prefix,
            ) = build_flat_top_logprobs_arrays(
                req.logprob.input_top_logprobs_val,
                req.logprob.input_top_logprobs_idx,
                req.logprob.top_logprobs_num,
            )
        except ValueError as e:
            # Unrepresentable rows (e.g. multi-item scoring): keep the nested
            # format, mirroring the tokenizer manager fallback.
            logger.warning(
                "Falling back to nested input top logprobs for rid=%s: %s",
                req.rid,
                e,
            )
            return
        req.logprob.input_top_logprobs_val = []
        req.logprob.input_top_logprobs_idx = []

    def _process_input_token_ids_logprobs(self, req: Req) -> None:
        """Process input token IDs logprobs."""
        if not req.logprob.scores_input_token_ids:
            return

        uses_scoring_positions = self._uses_scoring_positions(req)

        # Initialize arrays - position-based scoring starts empty, others start with None
        req.logprob.input_token_ids_logprobs_val = (
            [] if uses_scoring_positions else [None]
        )
        req.logprob.input_token_ids_logprobs_idx = (
            [] if uses_scoring_positions else [None]
        )

        # Process temp values - convert tensors to lists and extend arrays
        for val, idx in zip(
            req.temp_input_token_ids_logprobs_val,
            req.temp_input_token_ids_logprobs_idx,
            strict=True,
        ):
            if isinstance(val, torch.Tensor) and val.ndim == 1:
                # The MIS gather copied heterogeneous rows as a single tensor.
                val_list = RaggedRows(val, [len(row) for row in idx]).tolist()
            else:
                val_list = val.tolist() if isinstance(val, torch.Tensor) else val
            req.logprob.input_token_ids_logprobs_val.extend(
                val_list if isinstance(val_list, list) else [val_list]
            )
            req.logprob.input_token_ids_logprobs_idx.extend(idx)

        # Remove last token (sampling token) for non position-based scoring requests
        if not uses_scoring_positions:
            req.logprob.input_token_ids_logprobs_val.pop()
            req.logprob.input_token_ids_logprobs_idx.pop()

        # Clean up temp storage
        req.temp_input_token_ids_logprobs_idx = None
        req.temp_input_token_ids_logprobs_val = None

    def _calculate_relevant_tokens_len(self, req: Req) -> int:
        """Calculate the expected length of logprob arrays based on whether position-based scoring is used.

        For position-based scoring (MIS delimiters or setwise anchors), only those
        positions have logprobs. For regular requests, all positions from
        logprob_start_len onwards have logprobs.
        """
        positions = self._scoring_positions(req)

        if positions is not None:
            return len(positions)
        else:
            return len(req.origin_input_ids[req.logprob_start_len :])

    def calculate_num_input_logprobs(
        self,
        req: Req,
        extend_input_len: int,
        extend_logprob_start_len: int,
        prefix_len: int,
    ) -> int:
        """Calculate the number of input logprobs based on whether position-based scoring is used.

        For position-based scoring (MIS delimiters or setwise anchors), only those
        positions have logprobs. For regular requests, all positions in the range
        have logprobs.
        """
        positions = self._scoring_positions(req)

        if positions is None:
            return extend_input_len - extend_logprob_start_len
        if req.token_indices_to_pool is not None:
            # Forward's prefix_len: overlap scheduling advances req.prefix_len first.
            return len(
                extend_scoring_positions(
                    positions,
                    prefix_len=prefix_len,
                    extend_logprob_start_len=extend_logprob_start_len,
                    extend_len=extend_input_len,
                )
            )
        # MIS passes the original delimiter indices to the forward.
        return sum(extend_logprob_start_len <= i < extend_input_len for i in positions)

    def _scoring_positions(self, req: Req):
        """Position-based scoring readout indices for a prefill-only request, else None.

        Both MIS (delimiter positions, --enable-mis) and setwise scoring
        (token_indices_to_pool, per-anchor readout) compute label-token logprobs
        at a fixed set of positions instead of at every input token; the logprob
        bookkeeping below is identical for the two.
        """
        if not req.is_prefill_only:
            return None
        # Setwise anchors take precedence over MIS delimiters: a fused setwise
        # request carries both, and its logprobs are read at the anchors.
        if req.token_indices_to_pool is not None:
            return req.token_indices_to_pool
        if (
            get_exec().features.enable_mis
            and req.multi_item_delimiter_indices is not None
        ):
            return req.multi_item_delimiter_indices
        return None

    def _uses_scoring_positions(self, req: Req) -> bool:
        """Whether the request uses position-based scoring (MIS or setwise).

        In this mode only the scoring positions receive logprobs, so the shared
        logprob pipeline skips the None prefix and last-token pop.
        """
        return self._scoring_positions(req) is not None

    def add_input_logprob_return_values(
        self,
        i: int,
        req: Req,
        output: LogitsProcessorOutput,
        logprob_pt: int,
        num_input_logprobs: int,
        last_prefill_chunk: bool,  # If True, it means prefill is finished.
    ):
        """Incrementally add input logprobs to `req`.

        Args:
            i: The request index in a batch.
            req: The request. Input logprobs inside req are modified as a
                consequence of the API
            logprob_pt: Pointer into the prefill ids processed.
            output: Logit processor output that's used to compute input logprobs
            last_prefill_chunk: True if it is the last prefill (when chunked).
                Some of input logprob operation should only happen at the last
                prefill (e.g., computing input token logprobs).
        """
        assert output.input_token_logprobs is not None
        if req.input_token_logprobs is None:
            req.input_token_logprobs = []
        if req.temp_input_top_logprobs_val is None:
            req.temp_input_top_logprobs_val = []
        if req.temp_input_top_logprobs_idx is None:
            req.temp_input_top_logprobs_idx = []
        if req.temp_input_top_logprobs_weights is None:
            req.temp_input_top_logprobs_weights = []
        if req.temp_input_token_ids_logprobs_val is None:
            req.temp_input_token_ids_logprobs_val = []
        if req.temp_input_token_ids_logprobs_idx is None:
            req.temp_input_token_ids_logprobs_idx = []

        if req.logprob.input_token_logprobs_val is not None:
            # The input logprob has been already computed. It only happens
            # upon retract.
            if req.logprob.top_logprobs_num > 0:
                assert req.logprob.input_token_logprobs_val is not None
            return

        # Important for the performance.
        assert isinstance(output.input_token_logprobs, tuple)
        input_token_logprobs: Tuple[int] = output.input_token_logprobs
        input_token_logprobs = input_token_logprobs[
            logprob_pt : logprob_pt + num_input_logprobs
        ]
        req.input_token_logprobs.extend(input_token_logprobs)

        if req.logprob.top_logprobs_num > 0:
            req.temp_input_top_logprobs_val.append(output.input_top_logprobs_val[i])
            req.temp_input_top_logprobs_idx.append(output.input_top_logprobs_idx[i])
            if req.logprob.input_candidate_selector is not None:
                columns = (
                    output.input_logprob_columns[i]
                    if output.input_logprob_columns is not None
                    else {}
                )
                weights = (
                    output.input_top_logprobs_weights[i]
                    if output.input_top_logprobs_weights is not None
                    else []
                )
                if not weights and not columns and num_input_logprobs:
                    raise RuntimeError(
                        "The forward returned no candidate weights or prompt columns "
                        "for a request with an input candidate selector"
                    )
                req.temp_input_top_logprobs_weights.extend(weights)
                if columns:
                    if req.temp_input_logprob_columns is None:
                        req.temp_input_logprob_columns = {}
                    for name, spans in columns.items():
                        req.temp_input_logprob_columns.setdefault(name, []).extend(
                            spans
                        )

        if req.logprob.scores_input_token_ids:
            rows = output.input_token_ids_logprobs_val[i]
            if not last_prefill_chunk and isinstance(rows, torch.Tensor):
                # The copy is complete. Keep only this request's rows between
                # chunks, since a view holds the entire pinned batch buffer.
                rows = rows.tolist()
            req.temp_input_token_ids_logprobs_val.append(rows)
            req.temp_input_token_ids_logprobs_idx.append(
                output.input_token_ids_logprobs_idx[i]
            )

        if last_prefill_chunk:
            input_token_logprobs = req.input_token_logprobs
            req.input_token_logprobs = None
            assert req.logprob.input_token_logprobs_val is None
            assert req.logprob.input_token_logprobs_idx is None
            assert req.logprob.input_top_logprobs_val is None
            assert req.logprob.input_top_logprobs_idx is None

            # Process all input logprob types using helper functions
            self._process_input_token_logprobs(req, input_token_logprobs)
            self._process_input_top_logprobs(req)

            self._process_input_token_ids_logprobs(req)

            if req.return_logprob:
                relevant_tokens_len = self._calculate_relevant_tokens_len(req)
                assert len(req.logprob.input_token_logprobs_val) == relevant_tokens_len
                assert len(req.logprob.input_token_logprobs_idx) == relevant_tokens_len
                flat_val = req.logprob.input_top_logprobs_val_flat
                if req.logprob.top_logprobs_num > 0 and flat_val is not None:
                    flat_idx = req.logprob.input_top_logprobs_idx_flat
                    null_prefix = req.logprob.input_top_logprobs_flat_null_prefix
                    assert null_prefix + len(flat_val) == relevant_tokens_len
                    assert flat_idx.shape == flat_val.shape
                elif req.logprob.top_logprobs_num > 0:
                    assert (
                        len(req.logprob.input_top_logprobs_val) == relevant_tokens_len
                    )
                    assert (
                        len(req.logprob.input_top_logprobs_idx) == relevant_tokens_len
                    )
                if req.logprob.top_logprobs_num > 0:
                    # A selector's weights have no entry for the leading None.
                    weights = req.logprob.input_top_logprobs_weights
                    assert weights is None or len(weights) == relevant_tokens_len - 1
                    if req.logprob.input_logprob_columns is not None:
                        assert all(
                            len(column) == relevant_tokens_len - 1
                            for column in req.logprob.input_logprob_columns.values()
                        )
                if req.logprob.scores_input_token_ids:
                    assert (
                        len(req.logprob.input_token_ids_logprobs_val)
                        == relevant_tokens_len
                    )
                    assert (
                        len(req.logprob.input_token_ids_logprobs_idx)
                        == relevant_tokens_len
                    )

            # After the length checks: the flat arrays replace the nested rows.
            if (
                req.return_flat_raw_top_logprobs
                and req.logprob.input_top_logprobs_val_flat is None
            ):
                self._flatten_input_top_logprobs(req)

    def add_logprob_return_values(
        self,
        i: int,
        req: Req,
        pt: int,
        next_token_ids: List[int],
        num_input_logprobs: int,
        output: LogitsProcessorOutput,
    ):
        """Attach logprobs to the return values."""
        self.append_output_token_logprobs(
            req,
            next_token_ids[i],
            (
                output.next_token_logprobs[i]
                if output.next_token_logprobs is not None
                else None
            ),
            row=i,
            top_logprobs_val=output.next_token_top_logprobs_val,
            top_logprobs_idx=output.next_token_top_logprobs_idx,
            token_ids_logprobs_val=output.next_token_token_ids_logprobs_val,
            token_ids_logprobs_idx=output.next_token_token_ids_logprobs_idx,
        )

        # Only add input logprobs if there are input tokens to process
        # Note: For prefill-only requests with default logprob_start_len, this will be 0,
        # meaning we only compute output logprobs (which is the intended behavior)
        # A last chunk without scoring positions still finalizes the earlier chunks'.
        if num_input_logprobs > 0 or req.input_token_logprobs is not None:
            self.add_input_logprob_return_values(
                i,
                req,
                output,
                pt,
                num_input_logprobs,
                last_prefill_chunk=True,
            )
        else:
            self._initialize_empty_logprob_containers(req)

        return num_input_logprobs

    @staticmethod
    def append_output_token_logprobs(
        req: Req,
        token_id: int,
        logprob: Optional[float],
        *,
        row: int = 0,
        top_logprobs_val: Optional[list] = None,
        top_logprobs_idx: Optional[list] = None,
        token_ids_logprobs_val: Optional[list] = None,
        token_ids_logprobs_idx: Optional[list] = None,
    ) -> None:
        """Append one output token's logprobs; list arguments are read at `row`,
        and None (a backend may leave a field unset) appends nothing."""
        if logprob is not None:
            req.logprob.output_token_logprobs_val.append(logprob)
            req.logprob.output_token_logprobs_idx.append(token_id)
        if req.logprob.top_logprobs_num > 0 and top_logprobs_val is not None:
            req.logprob.output_top_logprobs_val.append(top_logprobs_val[row])
            req.logprob.output_top_logprobs_idx.append(top_logprobs_idx[row])
        if (
            req.logprob.token_ids_logprob is not None
            and token_ids_logprobs_val is not None
        ):
            logprobs_val = token_ids_logprobs_val[row]
            if isinstance(logprobs_val, torch.Tensor):
                logprobs_val = logprobs_val.tolist()
            req.logprob.output_token_ids_logprobs_val.append(logprobs_val)
            req.logprob.output_token_ids_logprobs_idx.append(
                token_ids_logprobs_idx[row]
            )

    def _initialize_empty_logprob_containers(self, req: Req) -> None:
        """
        Initialize logprob fields to empty lists if unset.

        This is needed for prefill-only requests where the normal initialization
        flow might be bypassed, but downstream code expects these fields to be lists.
        """
        if req.logprob.input_token_logprobs_val is None:
            req.logprob.input_token_logprobs_val = []
        if req.logprob.input_token_logprobs_idx is None:
            req.logprob.input_token_logprobs_idx = []
        if req.logprob.input_top_logprobs_val is None:
            req.logprob.input_top_logprobs_val = []
        if req.logprob.input_top_logprobs_idx is None:
            req.logprob.input_top_logprobs_idx = []
        if req.logprob.input_token_ids_logprobs_val is None:
            req.logprob.input_token_ids_logprobs_val = []
        if req.logprob.input_token_ids_logprobs_idx is None:
            req.logprob.input_token_ids_logprobs_idx = []
