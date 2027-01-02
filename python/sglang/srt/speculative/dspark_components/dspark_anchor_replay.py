from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_FLUSH_EVERY_STEPS = 16


class AnchorReplayRecorder:
    """Rollout Anchor Replay (RAR) data collection for draft co-training.

    A speculative block always starts from an *anchor*: the last position
    committed by the previous verify step. Every rejection makes the rejected
    position the next anchor, so real rollout anchors cluster at the
    high-entropy positions instead of spreading uniformly over the sequence.
    Training a draft on uniformly sampled anchors spends most of the
    supervision on easy, already-accepted positions; RAR instead trains on the
    anchors that actually occurred during rollout.

    This recorder logs, per request and verify step, the anchor position, the
    number of accepted draft tokens, and the resulting rejection position, so a
    co-training job can reconstruct the exact anchor set to sample from. It is
    opt-in through ``SGLANG_DSPARK_ANCHOR_REPLAY_PATH`` and writes one JSON
    object per verify step (JSONL), keyed by request id.

    Positions are 0-based indices into the full request sequence
    (prompt + generated tokens). For one verify step:

    * ``anchor_pos = prefix_len - 1`` -- the last committed token, the draft's
      input.
    * ``num_correct_drafts`` -- how many of the proposed draft tokens the target
      accepted (excludes the bonus token).
    * ``reject_pos = prefix_len + num_correct_drafts`` -- the first rejected
      draft position. When ``num_correct_drafts == draft_window`` nothing was
      rejected and this is simply the position of the bonus token.
    * ``next_anchor_pos = prefix_len + accept_len - 1`` -- the last position
      this step committed, i.e. the anchor the next verify step starts from. It
      equals the next line's ``anchor_pos`` for the same request (unless the
      request was retracted and re-prefilled).
    """

    def __init__(
        self,
        *,
        path: str,
        gamma: int,
        flush_every: int = _FLUSH_EVERY_STEPS,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w")
        self.gamma = int(gamma)
        self._flush_every = int(flush_every)
        self._steps_since_flush = 0
        logger.info(
            "DSpark anchor replay recorder enabled: path=%s gamma=%d", path, gamma
        )

    def record(
        self,
        *,
        forward_ct: int,
        rids: List[str],
        prefix_lens: torch.Tensor,
        draft_tokens: torch.Tensor,
        num_correct_drafts: torch.Tensor,
        accept_lens: torch.Tensor,
        cap_trim_lens: torch.Tensor,
        bonus_tokens: torch.Tensor,
        verify_lens: Optional[torch.Tensor] = None,
    ) -> None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return

        prefixes = prefix_lens.tolist()
        drafts = draft_tokens.tolist()
        correct = num_correct_drafts.tolist()
        accepts = accept_lens.tolist()
        cap_trims = cap_trim_lens.tolist()
        bonuses = bonus_tokens.tolist()
        windows = verify_lens.tolist() if verify_lens is not None else None

        for row, rid in enumerate(rids):
            prefix = int(prefixes[row])
            if prefix <= 0:
                continue
            window = self.gamma if windows is None else int(windows[row]) - 1
            num_correct = int(correct[row])
            accept_len = int(accepts[row])
            record = {
                "rid": rid,
                "fct": int(forward_ct),
                "anchor_pos": prefix - 1,
                "draft_window": window,
                "num_correct_drafts": num_correct,
                "reject_pos": prefix + num_correct,
                "next_anchor_pos": prefix + accept_len - 1,
                "accept_len": accept_len,
                "cap_trim": int(cap_trims[row]),
                "bonus_token": int(bonuses[row]),
                "draft_tokens": [int(t) for t in drafts[row]],
            }
            self._file.write(json.dumps(record) + "\n")

        self._steps_since_flush += 1
        if self._steps_since_flush >= self._flush_every:
            self.flush()

    def flush(self) -> None:
        if self._file is not None:
            self._file.flush()
        self._steps_since_flush = 0


def anchor_replay_enabled() -> bool:
    return bool(envs.SGLANG_DSPARK_ANCHOR_REPLAY_PATH.get())


def create_anchor_replay_recorder(
    *, gamma: int, tp_rank: int
) -> Optional[AnchorReplayRecorder]:
    if tp_rank != 0 or not anchor_replay_enabled():
        return None

    return AnchorReplayRecorder(
        path=envs.SGLANG_DSPARK_ANCHOR_REPLAY_PATH.get(),
        gamma=gamma,
    )
