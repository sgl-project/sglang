"""L63: keep token tile 32 a tuning candidate for the NVFP4 trtllm-gen routed MoE at LO..HI rows.

SGLANG_Q38_MOE_TILE32_ROWS=LO:HI (unset = off). At those row counts FlashInfer's valid-config query drops tile 32
(at 832 rows it offers 64-256 only); the tile-32 configs are borrowed from a smaller row count where the
library offers them. The kernels take the tile from the tactic (routing pads per tactic tile), so a
borrowed config runs as at its own row count; finalized output was bitwise equal to the default in the
832-row microbench. Markers: L63_T32_ADD (candidates added), L63_T32_PICK (tactic chosen at run time).
"""
import logging
import os

log = logging.getLogger(__name__)
_LO, _HI = (int(v) for v in os.environ["SGLANG_Q38_MOE_TILE32_ROWS"].split(":"))
_TILE = 32
_ADDED, _PICKED = set(), {}
# valid-config query (num_tokens = the tuned rows) -> borrowed tile-32 tactics; the decode pin loader counts them valid
BORROWED: dict = {}


def _tile(t):
    # Tactics come back as (tile_n, config) sequences, not always list/tuple (FFI arrays).
    try:
        return int(t[0])
    except (TypeError, IndexError, KeyError):
        return None


def _borrow_rows(rows, has_tile):
    # Largest smaller row count whose own list already offers tile 32.
    for f in (0.85, 0.75, 0.65, 0.55, 0.45, 0.35):
        n = max(1, int(rows * f))
        if has_tile(n):
            return n
    return None


def _install():
    from flashinfer.autotuner import AutoTuner
    from flashinfer.fused_moe.backends.trtllm import MoERunner
    from flashinfer.fused_moe.core import MoeRunnerInputs

    orig_valid = MoERunner.get_valid_tactics

    def get_valid_tactics(self, inputs, profile):
        valid = orig_valid(self, inputs, profile)
        rows = MoeRunnerInputs.from_list(inputs).hidden_states.shape[0]
        if not valid or not _LO <= rows <= _HI or any(_tile(t) == _TILE for t in valid):
            if valid and _LO <= rows <= _HI and ("skip", rows) not in _ADDED:
                _ADDED.add(("skip", rows))
                log.info("L63_T32_SKIP rows=%d has_tile32=%s first=%r type=%s", rows, any(_tile(t) == _TILE for t in valid), valid[0], type(valid[0]).__name__)
            return valid
        key = next((list(k) for (oid, k) in MoERunner.valid_tactics_dict if oid == id(self.moe_op) and k[12] == rows), None)
        if key is None:
            log.info("L63_T32_NOKEY rows=%d", rows)
            return valid

        def query(n):
            key[12] = n
            return self.moe_op.trtllm_get_valid_moe_configs(*key)

        src = _borrow_rows(rows, lambda n: any(_tile(t) == _TILE for t in query(n)))
        if src is None:
            if ("none", rows) not in _ADDED:
                _ADDED.add(("none", rows))
                log.info("L63_T32_NOSRC rows=%d first=%r", rows, valid[0])
            return valid
        extra = [t for t in query(src) if _tile(t) == _TILE]
        merged = list(valid) + extra
        BORROWED[tuple(key[:12]) + (rows,) + tuple(key[13:])] = extra
        if rows not in _ADDED:
            _ADDED.add(rows)
            log.info("L63_T32_ADD rows=%d from_rows=%d added=%d total=%d", rows, src, len(extra), len(merged))
        return merged

    MoERunner.get_valid_tactics = get_valid_tactics

    orig_choose = AutoTuner.choose_one

    def choose_one(self, custom_op, runners, tuning_config, inputs, **kw):
        out = orig_choose(self, custom_op, runners, tuning_config, inputs, **kw)
        if "fp4_block_scale_moe" in custom_op and not getattr(self, "is_tuning_mode", False):
            try:
                rows = MoeRunnerInputs.from_list(inputs).hidden_states.shape[0]
            except Exception:
                rows = -1
            try:
                tac = [int(v) for v in out[1]]
            except TypeError:
                tac = out[1]
            if _PICKED.get(rows) != tac:  # log each change, so a pre-tuning default does not hide the tuned pick
                _PICKED[rows] = tac
                log.info("L63_T32_PICK rows=%d tactic=%s op=%s", rows, tac, custom_op)
        return out

    AutoTuner.choose_one = choose_one

    orig_fact = MoERunner.get_factorized_tactic_space

    def get_factorized_tactic_space(self, inputs):
        rows = MoeRunnerInputs.from_list(inputs).hidden_states.shape[0]
        if ("fact", rows) not in _ADDED:
            _ADDED.add(("fact", rows))
            log.info("L63_T32_FACT rows=%d (factorized space queried; not widened)", rows)
        return orig_fact(self, inputs)

    MoERunner.get_factorized_tactic_space = get_factorized_tactic_space
    log.info("L63_T32_ON rows=%d:%d", _LO, _HI)


_install()
