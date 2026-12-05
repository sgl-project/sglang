"""Flatten ragged (nested, variable-length) structures into flat value buffers
plus per-position length vectors — the columnar wire layout used by the embedded
Rust server's egress path (see ``rust_server/server.py``).

The ``*Columns`` classes flatten one batch column-family each: ``fill`` the
batch, then read the header contribution (length vectors) and data contribution
(raw ``array`` buffers). A family no request carries data for stays empty, the
wire's "absent".
"""

from __future__ import annotations

from array import array
from itertools import chain, compress
from typing import List


def flatten_hidden(hs):
    """Flatten one request's hidden states into a flat ``val`` buffer plus a
    per-row ``lens`` vector (one row per output position). Each top-level element
    becomes a single row; the Rust side reshapes back to ``list[list[float]]``,
    matching ``meta_info["hidden_states"]``'s common per-position-vector shape.
    """
    vals: List[float] = []
    lens: List[int] = []
    if not hs:
        return vals, lens
    for row in hs:
        if isinstance(row, (int, float)):
            vals.append(float(row))
            lens.append(1)
        elif not row:
            lens.append(0)
        elif isinstance(row[0], (int, float)):
            start = len(vals)
            try:
                vals.extend(map(float, row))
                lens.append(len(vals) - start)
            except TypeError:
                del vals[start:]
                flat = _flatten_floats(row)
                vals.extend(flat)
                lens.append(len(flat))
        else:
            flat = _flatten_floats(row)
            vals.extend(flat)
            lens.append(len(flat))
    return vals, lens


def _flatten_floats(x):
    """Recursively flatten a (possibly nested) float structure into a flat list
    of floats — handles the ``float | list[float]`` union inside a hidden-state
    chunk."""
    if isinstance(x, (int, float)):
        return [float(x)]
    if not x:
        return []
    if isinstance(x[0], (int, float)):
        try:
            return list(map(float, x))
        except TypeError:
            pass
    out: List[float] = []
    for e in x:
        out.extend(_flatten_floats(e))
    return out


_NAN = float("nan")


def _rows_with_data(cells, batch_size):
    """The rows whose cell is non-empty. A falsy cell carries nothing: length 0,
    no elements."""
    if not any(cells):  # the common all-empty family, without a row index each
        return []
    return list(compress(range(batch_size), cells))


def _scatter(rows, values, batch_size):
    """``values[k]`` at position ``rows[k]`` of a ``batch_size`` list, 0 elsewhere."""
    if len(rows) == batch_size:
        return values
    out = [0] * batch_size
    for row, value in zip(rows, values):
        out[row] = value
    return out


def _select(cells, rows, batch_size):
    """The cells at ``rows`` (all of them when every row is selected)."""
    return cells if len(rows) == batch_size else [cells[row] for row in rows]


class FlatPairColumns:
    """A flat val/idx column pair (e.g. per-token logprob values + token ids):
    per-request element counts in the header, concatenated f32 + i32 buffers in
    the data. ``first_none_to_nan`` maps a leading ``None`` cell element to NaN
    (the input-logprob first-prompt-token sentinel)."""

    def __init__(self, name, vals, idxs, first_none_to_nan=False):
        self.name = name
        self.vals = vals
        self.idxs = idxs
        self.first_none_to_nan = first_none_to_nan
        self.v = array("f")
        self.i = array("i")
        self.lens = []

    def columns(self):
        return ((f"{self.name}_val", self.vals), (f"{self.name}_idx", self.idxs))

    def fill(self, batch_size):
        # Only the rows with data are visited; a family with none stays empty.
        rows = _rows_with_data(self.vals, batch_size)
        if not rows:
            return
        vals = _select(self.vals, rows, batch_size)
        idxs = _select(self.idxs, rows, batch_size) if self.idxs else []
        lens = list(map(len, vals))
        # Parity assert: only the val lengths are recorded in `lens`, but both
        # buffers are filled, so a longer idx cell silently pushes every LATER
        # column's offset out by the difference. The decoder cannot catch it —
        # the data buffer only grows, so the receiver's bounds check still
        # passes and it hands the client another column's bytes reinterpreted
        # as logprobs, with a 200.
        assert list(map(len, idxs)) == lens, (
            f"{self.name}: idx lengths {list(map(len, idxs))} != val lengths {lens}"
        )
        # `fromlist` sizes the buffer once; `extend` grows it per element.
        if len(rows) == 1:
            # One row, e.g. a prefill's input logprobs over a long prompt:
            # skip the flattening copy.
            vv = vals[0]
            if self.first_none_to_nan and vv[0] is None:
                self.v.append(_NAN)
                vv = vv[1:]
            self.v.fromlist(vv)
            self.i.fromlist(idxs[0])
        else:
            flat = list(chain.from_iterable(vals))
            if self.first_none_to_nan:
                start = 0
                for n in lens:
                    if flat[start] is None:
                        flat[start] = _NAN
                    start += n
            self.v.fromlist(flat)
            self.i.fromlist(list(chain.from_iterable(idxs)))
        self.lens = _scatter(rows, lens, batch_size)

    def header_cols(self):
        return [self.lens]

    def data_cols(self):
        return [self.v.tobytes(), self.i.tobytes()]


class RaggedPairColumns:
    """A per-position ragged val/idx column pair (e.g. top-k / token-ids
    logprobs): per-request position counts + a flat per-position length stream
    in the header, concatenated f32/i32 buffers in the data. A falsy position
    (``None`` / empty) is a null position: length 0, no elements.

    ``flat`` optionally gives, per request, rows the scheduler already
    assembled as arrays: ``(vals, idxs, null_prefixes)``, where a request's
    ``vals[r]`` is a float32 ``[rows, k]`` array (``idxs[r]`` int32) after
    ``null_prefixes[r]`` null positions, or ``None`` for a request whose rows
    are nested. Their bytes go out as they are."""

    def __init__(self, name, vals, idxs, flat=None):
        self.name = name
        self.vals = vals
        self.idxs = idxs
        self.flat = flat
        self.v = array("f")
        self.i = array("i")
        self.pos = []
        self.req = []
        self.v_chunks = []
        self.i_chunks = []

    def columns(self):
        return ((f"{self.name}_val", self.vals), (f"{self.name}_idx", self.idxs))

    def fill(self, batch_size):
        if self.flat is not None and any(v is not None for v in self.flat[0]):
            self._fill_with_arrays(batch_size)
            return
        # Only the rows with data are visited; a family with none stays empty.
        rows = _rows_with_data(self.vals, batch_size)
        if not rows:
            return
        vals = _select(self.vals, rows, batch_size)
        idxs = _select(self.idxs, rows, batch_size) if self.idxs else []
        req = list(map(len, vals))
        # idx must mirror val exactly: the wire pairs both buffers by the one
        # per-position length stream, so divergence shifts or drops token ids
        # downstream.
        assert list(map(len, idxs)) == req, (
            f"{self.name}: idx positions {list(map(len, idxs))} != val positions {req}"
        )
        pos_v = list(chain.from_iterable(vals))
        pos_i = list(chain.from_iterable(idxs))
        pos = [len(p) if p else 0 for p in pos_v]
        assert [len(p) if p else 0 for p in pos_i] == pos, (
            f"{self.name}: idx lengths differ from val lengths by position"
        )
        self.v.fromlist(list(chain.from_iterable(filter(None, pos_v))))
        self.i.fromlist(list(chain.from_iterable(filter(None, pos_i))))
        self.pos = pos
        self.req = _scatter(rows, req, batch_size)

    def _fill_with_arrays(self, batch_size):
        """``fill`` for a batch where some request's rows are arrays: request
        by request, in batch order, each array's bytes as one data chunk."""
        vals_flat, idxs_flat, null_prefixes = self.flat
        assert len(vals_flat) == len(idxs_flat) == len(null_prefixes) == batch_size
        self.req = [0] * batch_size
        for row in range(batch_size):
            val_arr = vals_flat[row]
            if val_arr is not None:
                idx_arr = idxs_flat[row]
                rows, k = val_arr.shape
                assert val_arr.dtype.char == "f" and idx_arr.dtype.char == "i", (
                    f"{self.name}: arrays of {val_arr.dtype} / {idx_arr.dtype}"
                )
                assert idx_arr.shape == val_arr.shape, (
                    f"{self.name}: idx shape {idx_arr.shape} != val shape {val_arr.shape}"
                )
                self.pos += [0] * null_prefixes[row]
                self.pos += [k] * rows
                self.v_chunks.append(val_arr.tobytes())
                self.i_chunks.append(idx_arr.tobytes())
                self.req[row] = null_prefixes[row] + rows
            elif self.vals and self.vals[row]:
                pos_v, pos_i = self.vals[row], self.idxs[row]
                pos = [len(p) if p else 0 for p in pos_v]
                assert [len(p) if p else 0 for p in pos_i] == pos, (
                    f"{self.name}: idx lengths differ from val lengths by position"
                )
                self.pos += pos
                self.v_chunks.append(
                    array("f", chain.from_iterable(filter(None, pos_v))).tobytes()
                )
                self.i_chunks.append(
                    array("i", chain.from_iterable(filter(None, pos_i))).tobytes()
                )
                self.req[row] = len(pos_v)

    def header_cols(self):
        return [self.req, self.pos]

    def data_cols(self):
        if self.v_chunks:
            return self.v_chunks + self.i_chunks
        return [self.v.tobytes(), self.i.tobytes()]


class OptionalArrayColumn:
    """One optional float32 array per request (e.g. input candidate weights):
    each request's element count in the header (``None`` for a request
    without one), the arrays' bytes in the data. A batch where no request has
    one leaves both empty."""

    def __init__(self, name, cells):
        self.name = name
        self.cells = cells
        self.lens = []
        self.chunks = []

    def fill(self, batch_size):
        if not self.cells or all(cell is None for cell in self.cells):
            return
        assert len(self.cells) == batch_size, (
            f"{self.name}: {len(self.cells)} entries for a batch of {batch_size}"
        )
        for cell in self.cells:
            if cell is None:
                self.lens.append(None)
                continue
            assert cell.dtype.char == "f", f"{self.name}: an array of {cell.dtype}"
            self.lens.append(cell.size)
            self.chunks.append(cell.tobytes())

    def data_cols(self):
        return self.chunks


class NestedRowColumns:
    """A nested-rows float column (e.g. hidden states): per-request row counts +
    per-row length stream in the header, one concatenated f32 buffer in the
    data."""

    def __init__(self, name, rows):
        self.name = name
        self.rows = rows
        self.v = array("f")
        self.pos = []
        self.req = []

    def columns(self):
        return ((self.name, self.rows),)

    def fill(self, batch_size):
        # Only the rows with data are visited; a family with none stays empty.
        rows = _rows_with_data(self.rows, batch_size)
        if not rows:
            return
        req = []
        for row in rows:
            hv, hlens = flatten_hidden(self.rows[row])
            self.v.fromlist(hv)
            self.pos.extend(hlens)
            req.append(len(hlens))
        self.req = _scatter(rows, req, batch_size)

    def header_cols(self):
        return [self.req, self.pos]

    def data_cols(self):
        return [self.v.tobytes()]
