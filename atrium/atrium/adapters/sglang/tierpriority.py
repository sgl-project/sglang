# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Completed tier runs in one value/SID index; readers never change victim order or retain pages."""

import numpy as np

from .tierruns import Parked, Run, segments
from .tierordernative import native_module


def _rank(value):
    return tuple(_rank(x) if type(x) in (tuple, list) else x for x in value)


class RankedParked(Parked):
    def __init__(self, read_once=None):
        super().__init__(read_once)
        self.serial = 0
        self.owners, self.ends = {}, {}
        self.native = native_module()
        self.index = self.native.order()

    def value(self, run, value):
        self.serial += 1
        key = (_rank(value), -run.s0, self.serial)
        next_run = self.native.update(self.index, run, key, run.s0, run.n)
        self._unlink(run)
        self._link(run, next_run)

    def _add(self, run):
        self.at[run.s0] = run

    def land(self, s0, pages, now, value=(), owner=None):
        super().land(s0, pages, now)
        run = self.at[s0]
        self.ends[s0 + len(pages)] = run
        if owner is not None:
            self.owners[run] = owner
        self.value(run, value)

    def _split(self, x):
        run = self.native.find(self.index, int(x))
        if run is None or not run.s0 < x < run.s0 + run.n:
            return
        k = x - run.s0
        upper = Run(x, run.n - k, run.pages[k:], run.t)
        run.n, run.pages = k, run.pages[:k]
        self._add(upper)
        self._link(upper, run)
        self.ends[run.s0 + run.n], self.ends[upper.s0 + upper.n] = run, upper
        if run in self.owners:
            self.owners[upper] = self.owners[run]
        self.native.resize(self.index, run, run.n)
        self.value(upper, self.native.value(self.index, run))

    def _remove(self, run):
        self.native.remove(self.index, run)
        self.ends.pop(run.s0 + run.n, None)
        self.owners.pop(run, None)
        del self.at[run.s0]

    def _pieces(self, a, n):
        self._split(a)
        self._split(a + n)
        return self.native.span(self.index, int(a), int(n))

    def held_in(self, ranges):
        out = []
        for a, n in ranges.tolist():
            for run in self.native.span(self.index, a, n):
                lo, hi = max(a, run.s0), min(a + n, run.s0 + run.n)
                if out and sum(out[-1]) == lo:
                    out[-1][1] += hi - lo
                else:
                    out.append([lo, hi - lo])
        return np.asarray(out, np.int64).reshape(-1, 2)

    def pages_of(self, ids):
        return self.map_ranges(segments(ids).tolist())

    def map_ranges(self, ranges):
        """One scheduler pick resolves its immutable SID ranges; no deferred rebuild or read-state mutation."""
        ranges = tuple((int(a), int(n)) for a, n in ranges)
        pages = np.empty(sum(n for _, n in ranges), np.int64)
        self.native.map(self.index, ranges, pages)
        return pages

    def prefix(self, ranges, lo, hi):
        return self.native.prefix(self.index, ranges, lo, hi)

    def map_source(self, ranges, lo, hi):
        pages = np.empty(hi - lo, np.int64)
        self.native.source_map(self.index, ranges, lo, hi, pages)
        return pages

    def lead(self, a, n):
        return self.native.lead(self.index, int(a), int(n))

    def owners_in(self, ranges):
        out = {}
        for a, n in ranges.tolist():
            for run in self._pieces(a, n):
                owner = self.owners.get(run)
                if owner is not None:
                    out[owner] = out.get(owner, 0) + run.n
        return out

    def take_lowest(self, ranges):
        """The pages of ``ranges`` (each the end of a run, as ``cheapest`` gives them), cut from their runs in one
        index pass, and the count each owner lost."""
        _, pages, owners = self._take(np.ascontiguousarray(ranges, np.int64), 0)
        return pages, (), owners

    def reclaim(self, count, each=None):
        """``cheapest(count)`` and ``take_lowest`` of it in one index pass: (its ranges, their pages, owners). ``each``:
        a list that gets each row's owner (None: a run without one), in row order."""
        return self._take(None, count, each)

    def _take(self, ranges, count, each=None):
        done, got, touched = self.native.take(self.index, ranges, count)
        rows, parts, owners = [np.frombuffer(done, np.int64).reshape(-1, 2)], [np.frombuffer(got, np.int64)], {}
        while True:
            for run, n, removed in touched:
                owner = self.owners.get(run)
                if each is not None:
                    each.append(owner)
                if owner is not None:
                    owners[owner] = owners.get(owner, 0) + n
                self.n -= n
                if removed:  # (the index dropped it)
                    self._unlink(run)
                    self.ends.pop(run.s0 + run.n, None)
                    self.owners.pop(run, None)
                    del self.at[run.s0]
                else:
                    del self.ends[run.s0 + run.n]
                    run.n -= n
                    run.pages = run.pages[:-n]
                    self.ends[run.s0 + run.n] = run
            k = sum(len(r) for r in rows)
            if ranges is None or k == len(ranges):
                break
            rg = ranges[k:k + 1]  # (a follower without stage 0's run end: what it holds of [a, a + n) goes)
            for owner, n in self.owners_in(rg).items():
                owners[owner] = owners.get(owner, 0) + n
            rows.append(rg)
            parts.append(self.free(rg)[0])
            done, got, touched = self.native.take(self.index, ranges[k + 1:], 0)
            rows.append(np.frombuffer(done, np.int64).reshape(-1, 2))
            parts.append(np.frombuffer(got, np.int64))
        pages = parts[0] if len(parts) == 1 else np.concatenate(parts)
        return (rows[0] if len(rows) == 1 else np.concatenate(rows)), pages, owners

    def publish(self, ranges, value):
        for a, n in ranges.tolist():
            for run in self._pieces(a, n):
                self.value(run, value)

    def cheapest(self, n):
        return np.frombuffer(self.native.select(self.index, n), np.int64).reshape(-1, 2)

    def at_most(self, rg, value):
        """The leading rows of ``rg`` (``cheapest``'s ranges, lowest first) whose pages rank at or below ``value``."""
        bound, k = _rank(value), 0
        for a in rg[:, 0].tolist():
            if self.native.value(self.index, self.native.find(self.index, a)) > bound:
                break
            k += 1
        return rg[:k]
