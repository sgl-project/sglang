"""The DeepSeek-V4.1 verify-step index kernels on SM90 select what an exact fp64
model selects up to the kernels' error bound (``_World.exact``), under CUDA graph
replay with new contexts, page tables, shared pages and padding rows, at the
context limit, with an odd KV page count and with keys whose block exponents
spread past the E4M3 range; and a call cut into parts gives the rows of smaller
calls bit for bit."""

import unittest

import torch

from sglang.kernels.ops.attention.dsv4 import indexer_decode_sm90 as K
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-large")

# req_to_token width: the longest context plus the decode headroom of a
# DSpark block 3 (get_req_to_token_row_width)
COLS = (1 << 20) + 263
SLOT_BYTES = 68
LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def candidate_blocks(published, page_table, rows_per_request):
    """[rows, 2048] candidate block ids per row, ascending, -1 padded, from the published lists. Syncs."""
    split = rows_per_request == 6
    # the first row of every group of 4: rows 0 1 2 3 | 2 3 4 5 of a 6-row request
    first = (
        torch.arange(0, page_table.shape[0], 6 if split else 4)[:, None]
        + torch.tensor([0, 2] if split else [0])
    ).flatten()
    groups = [
        (ids[:n], row)
        for p, part in zip(published, first.split(K._MAX_GROUP_ROWS // 4))
        for ids, n, row in zip(p.ids, p.counts.tolist(), part.tolist())
    ]
    out = torch.full(
        (4 * len(groups), K.CANDIDATE_BLOCKS), -1, dtype=torch.int32, device="cuda"
    )
    for g, (entries, row) in enumerate(groups):
        block, member = entries & 0xFFFFFF, entries >> 24
        # The list is in position order and a request's own pages come first in its row, so an entry's page is the
        # first match.
        pages, inverse = (block // 8).unique(return_inverse=True)
        at = (page_table[row][None] == pages[:, None]).byte()
        assert at.any(1).all(), f"group {g}: a page outside the request"
        logical = at.argmax(1)[inverse].int() * 8 + block % 8
        assert (logical.diff() > 0).all(), f"group {g}: not in position order"
        for r in range(4):
            b = logical[(member >> r & 1).bool()]
            out[4 * g + r, : b.numel()] = b
    if not split:
        return out
    out = out.view(-1, 8, K.CANDIDATE_BLOCKS)
    assert torch.equal(out[:, 2:4], out[:, 4:6]), "the two groups of a request disagree"
    return out[:, [0, 1, 2, 3, 6, 7]].flatten(0, 1).contiguous()


class _World:
    """Random FP4 index-K pools and requests laid out like the served pools: 256-token KV pages, 64-slot index-K pages."""

    def __init__(
        self, lens, pool_pages, seed=0, shared=False, nr=4, cols=COLS, wide=False
    ):
        dev = self.dev = torch.device("cuda")
        g = self.g = torch.Generator(dev).manual_seed(seed)
        self.n, self.nr, self.wide = len(lens), nr, wide
        self.r2t = torch.zeros((self.n + 1, cols), dtype=torch.int32, device=dev)
        self.pool_pages = pool_pages
        self.tables = {r: self.table(pool_pages * (4 // r)) for r in (1, 2)}
        self.req = torch.arange(1, self.n + 1, device=dev).repeat_interleave(nr)
        self.pos = torch.zeros(nr * self.n, dtype=torch.int64, device=dev)
        self.set(lens, shared)

    def table(self, pages):
        t = torch.empty((pages, 4352), dtype=torch.uint8, device=self.dev)
        t[:, :4096] = torch.randint(
            0, 256, (pages, 4096), dtype=torch.uint8, device=self.dev, generator=self.g
        )
        if not self.wide:
            t[:, 4096:] = torch.randint(
                118,
                124,
                (pages, 256),
                dtype=torch.uint8,
                device=self.dev,
                generator=self.g,
            )
            return t
        # every key has one block 13 exponents below its largest: the kernels
        # raise it to 2^-12 of the largest, and the other key of a thread's pair
        # must decode unchanged
        e = torch.randint(
            114,
            128,
            (pages, 64, 4),
            dtype=torch.uint8,
            device=self.dev,
            generator=self.g,
        )
        key = torch.arange(64, device=self.dev)
        e[:, key, key % 4] = 114
        e[:, key, (key + 1) % 4] = 127
        t[:, 4096:] = e.view(pages, 256)
        return t

    def set(self, lens, shared=False):
        """New contexts and a new page mapping, in place: what admission, eviction and swap-in do between replays."""
        self.lens, nr = lens, self.nr
        perm = torch.randperm(self.pool_pages, device=self.dev, generator=self.g)
        used = 0
        for i, n in enumerate(lens):
            pages = -(-(n + nr) // 256) if n else 1
            # shared: every request starts with the same prefix pages
            own = perm[:pages] if shared else perm[used : used + pages]
            assert own.numel() == pages, "pool too small"
            used += pages
            self.r2t[i + 1].zero_()
            self.r2t[i + 1, : pages * 256] = (
                (own[:, None] * 256 + torch.arange(256, device=self.dev))
                .flatten()
                .int()
            )
            self.pos[nr * i : nr * i + nr] = (
                torch.arange(nr, device=self.dev) + n - 1 if n else 0
            )
            # padding group: request row 0, position 0
            self.req[nr * i : nr * i + nr] = i + 1 if n else 0

    def page_table(self, ratio):
        """The runtime's: one entry per 256-token KV page of req_to_token, widened to 64-slot index-K pages as
        expand_index_page_table does."""
        kv = self.r2t[self.req][:, ::256] // 256
        per = 256 // ratio // 64
        sub = torch.arange(per, dtype=torch.int32, device=self.dev)
        return (kv[:, :, None] * per + sub).flatten(1)

    def query(self, seed):
        g = torch.Generator(self.dev).manual_seed(seed)
        R = self.nr * self.n
        code = torch.randint(0, 16, (R, 32, 128), device=self.dev, generator=g)
        lut = torch.tensor(LUT + [-x for x in LUT], device=self.dev)
        exp = torch.randint(-3, 1, (R, 32, 4, 1), device=self.dev, generator=g)
        q = (lut[code].view(R, 32, 4, 32) * torch.exp2(exp.float())).view(R, 32, 128)
        w = torch.randn((R, 32), device=self.dev, generator=g) * 0.02
        return q.to(torch.bfloat16), w.to(torch.bfloat16)

    def exact(self, q, w, ratio, row):
        """fp64 scores of the row's visible positions, their slots, and how far the kernels' scores may be from them.

        The bound per position: the two E4M3 pieces of the linear half (each piece's residual is at most 16 / 448 of
        its input, so 0.5 * (1 / 28)^2 * max|sum_h w_h q_h| * sum|k|), the blocks 12 or more exponents below their
        key's largest (exact: the kernels take them as 2^-12 of it, codes +-0.5 as 0), and an allowance of 2^-15 of
        sum |q k| per head dot for the FP8 tensor-core accumulation. The queries here are exact in E4M3."""
        n = int(self.pos[row] + 1) // ratio
        slots = self.r2t[self.req[row], : n * ratio : ratio].long() // ratio
        t = self.tables[ratio]
        page, off = slots // 64, slots % 64
        pay = t[page[:, None], off[:, None] * 64 + torch.arange(64, device=self.dev)]
        pay = pay.long()
        exp = t[
            page[:, None], 4096 + off[:, None] * 4 + torch.arange(4, device=self.dev)
        ]
        exp = exp.double() - 127
        lut = torch.tensor(
            LUT + [-x for x in LUT], dtype=torch.float64, device=self.dev
        )
        codes = torch.stack((lut[pay & 15], lut[pay >> 4]), -1).view(n, 4, 32)
        k = (codes * torch.exp2(exp)[:, :, None]).view(n, 128)
        # a block 12 or more exponents below its key's largest: 2^-12 of it, codes +-0.5 as 0
        low = exp < exp.amax(1, keepdim=True) - 11
        raised = torch.where(low, exp.amax(1, keepdim=True) - 12, exp)
        kept = codes * ~(low[:, :, None] & (codes.abs() == 0.5))
        kk = (kept * torch.exp2(raised)[:, :, None]).view(n, 128)
        qr, wr = q[row].double(), w[row].double()
        s = wr @ (qr @ k.T).clamp_min(0)
        aw = wr.abs() @ qr.abs()
        lmax = float((wr[:, None] * qr).sum(0).abs().max())
        err = (
            (kk - k).abs() @ aw
            + 2**-16 * (kk.abs() @ aw)
            + (0.5 / 28**2 + 2**-16) * lmax * kk.abs().sum(1)
        )
        return s, slots, err


def _judge_cut(case, values, err, taken, msg):
    """No value left out beats a taken one by more than the two error bounds."""
    left = torch.ones_like(values, dtype=torch.bool)
    left[taken] = False
    if left.any():
        case.assertLessEqual(
            float((values - err)[left].max()),
            float((values + err)[taken].min()),
            msg,
        )


def _judge_published(case, s, err, blocks, row):
    """The source's candidates: every block, or the newest and the best 2047 by block maximum."""
    nb = -(-s.numel() // 8)
    got = blocks[blocks >= 0].long()
    if nb <= K.CANDIDATE_BLOCKS:
        case.assertTrue(
            torch.equal(got.sort().values, torch.arange(nb, device=got.device)),
            f"row {row}: not every block",
        )
        return
    case.assertEqual(got.unique().numel(), K.CANDIDATE_BLOCKS, f"row {row}")
    case.assertTrue(((got >= 0) & (got < nb)).all(), f"row {row}: block outside")
    case.assertTrue((got == nb - 1).any(), f"row {row}: newest block missing")
    bmax = torch.full((nb * 8,), -torch.inf, dtype=s.dtype, device=s.device)
    bmax[: s.numel()] = s
    berr = torch.zeros((nb * 8,), dtype=s.dtype, device=s.device)
    berr[: s.numel()] = err
    bmax = bmax.view(nb, 8).amax(1)[: nb - 1]
    berr = berr.view(nb, 8).amax(1)[: nb - 1]
    _judge_cut(case, bmax, berr, got[got != nb - 1], f"row {row}: blocks")


def _judge(case, world, q, w, ratio, out, blocks=None, published=None):
    """The selection rule: right count, own slots, no bad pick or miss beyond the kernels' error bound.

    ``blocks``: the candidates a consumer selects among; ``published``: the candidates a source published."""
    for row in range(out.shape[0]):
        s, slots, err = world.exact(q, w, ratio, row)
        if published is not None:
            _judge_published(case, s, err, published[row], row)
        got = out[row][out[row] >= 0].long()
        if blocks is not None:
            own = blocks[row][blocks[row] >= 0].long()
            mask = torch.zeros(
                -(-s.numel() // 8) + 1, dtype=torch.bool, device=s.device
            )
            mask[own] = True
            keep = mask[torch.arange(s.numel(), device=s.device) // 8]
            s, slots, err = s[keep], slots[keep], err[keep]
        k = min(512, s.numel())
        case.assertEqual(got.numel(), k, f"row {row}")
        case.assertTrue((out[row][k:] == -1).all())
        if not k:
            continue
        order = slots.argsort()
        at = order[torch.searchsorted(slots[order], got).clamp_max(slots.numel() - 1)]
        case.assertTrue(
            (slots[at] == got).all(), f"row {row}: slot outside its context"
        )
        case.assertEqual(at.unique().numel(), k, f"row {row}: slot twice")
        cut = s.topk(k).indices[-1]
        case.assertGreaterEqual(
            float((s + err)[at].min()), float(s[cut] - err[cut]), f"row {row}"
        )
        _judge_cut(case, s, err, at, f"row {row}: a better slot left out")


def w_q(q):
    """Another layer's query for the consumer."""
    return q.roll(1, 1)


@unittest.skipUnless(SM90, "needs an SM90 GPU")
class TestFourRows(CustomTestCase):
    NR = 4

    @classmethod
    def setUpClass(cls):
        K.prepare(cls.NR)

    def args(self, world, ratio, rows=slice(None)):
        return dict(
            req=world.req[rows],
            pos=world.pos[rows],
            req_to_token=world.r2t,
            table=world.tables[ratio],
            page_table=self.pt[ratio][rows],
            rows_per_request=self.NR,
        )

    def step(self, world, q, w, rows=slice(None)):
        q, w = q[rows], w[rows]
        outs = [
            torch.zeros((q.shape[0], 512), dtype=torch.int32, device=q.device)
            for _ in range(3)
        ]
        K.dsv41_indexer_decode_full(
            q=q, weights=w, out=outs[0], **self.args(world, 2, rows)
        )
        pub = K.dsv41_indexer_decode_source(
            q=q, weights=w, out=outs[1], **self.args(world, 1, rows)
        )
        K.dsv41_indexer_decode_consume(
            published=pub, q=w_q(q), weights=w, out=outs[2], **self.args(world, 1, rows)
        )
        return outs, pub

    def check(self, world, q, w, outs, pub):
        # syncs: never inside a capture
        blocks = candidate_blocks(pub, self.pt[1], self.NR)
        _judge(self, world, q, w, 2, outs[0])
        _judge(self, world, q, w, 1, outs[1], published=blocks)
        _judge(self, world, w_q(q), w, 1, outs[2], blocks)

    def new_world(self, lens, pool_pages, **kw):
        world = _World(lens, pool_pages, nr=self.NR, **kw)
        self.pt = {r: world.page_table(r) for r in (1, 2)}
        return world

    def run_world(self, lens, pool_pages, **kw):
        world = self.new_world(lens, pool_pages, **kw)
        q, w = world.query(1)
        self.check(world, q, w, *self.step(world, q, w))
        return world, q, w

    def test_eager(self):
        self.run_world([1, 7, 0, 511, 513, 4097, 16383, 16385, 40000, 90001], 1000)

    def test_full_batch_of_64_requests(self):
        self.run_world([700 * i for i in range(64)], 6000)

    def test_context_limit(self):
        """A request at the context limit: its verify rows reach column 16384 of the 16392 the runtime's page table has."""
        world, *_ = self.run_world([1 << 20, 300], 4200)
        self.assertEqual(self.pt[1].shape[1], 4 * -(-COLS // 256))

    def test_odd_kv_page_count(self):
        """--context-length 200000: 783 KV pages, so the ratio-2 page table is 2 mod 4 index-K pages wide."""
        world, *_ = self.run_world([200000, 150001, 7], 1400, cols=200000 + 263, seed=3)
        self.assertEqual(self.pt[2].shape[1] % 4, 2)

    def test_wide_exponent_spread(self):
        """Keys with a block 13 exponents below their largest decode as such, the other key of the pair unchanged."""
        self.run_world([70000, 600, 20001], 400, wide=True, seed=5)

    def test_shared_prefix_pages(self):
        world, *_ = self.run_world([60000, 60000, 45000, 30000], 400, shared=True)
        self.assertEqual(world.r2t[1, 0], world.r2t[3, 0])

    def test_parts_equal_smaller_calls(self):
        """65 / 96 requests run in parts: every row as in calls of 32 requests, eager and replayed; the exact model at 96."""
        for n in (65, 96):
            with self.subTest(requests=n):
                # request 0: a padding group
                world = self.new_world(
                    [(977 * i) % 60000 for i in range(n)], 13000, seed=n
                )
                q, w = world.query(1)
                outs, pub = self.step(world, q, w)
                if n == 96:
                    self.check(world, q, w, outs, pub)
                blocks = candidate_blocks(pub, self.pt[1], self.NR)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    again, _ = self.step(world, q, w)
                graph.replay()
                for a, b in zip(outs, again):
                    self.assertTrue(torch.equal(a, b))
                for s in range(0, n, 32):
                    at = slice(self.NR * s, self.NR * min(s + 32, n))
                    small, p = self.step(world, q, w, at)
                    self.assertEqual(len(p), 1)
                    for got, want in zip(outs, small):
                        self.assertTrue(torch.equal(got[at], want), f"requests {s}..")
                    own = candidate_blocks(p, self.pt[1][at], self.NR)
                    self.assertTrue(torch.equal(blocks[at], own))
                del graph, again, outs, pub
                world = None  # the tables of one size at a time

    def test_graph_replay_follows_the_live_inputs(self):
        world = self.new_world([30000, 900, 70000, 20000], 1000)
        q, w = world.query(1)
        self.step(world, q, w)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs, pub = self.step(world, q, w)
        for i, (lens, shared) in enumerate(
            (
                ([64, 100000, 0, 33333], False),
                ([50000, 50000, 50001, 0], True),
                ([5, 0, 0, 0], False),
            )
        ):
            world.set(lens, shared)
            for r in (1, 2):
                self.pt[r].copy_(world.page_table(r))
            q2, w2 = world.query(10 + i)
            q.copy_(q2), w.copy_(w2)
            graph.replay()
            self.check(world, q, w, outs, pub)
            first = [o.clone() for o in outs]
            graph.replay()
            for x, y in zip(first, outs):
                self.assertTrue(torch.equal(x, y))  # repeatable including the order


@unittest.skipUnless(SM90, "needs an SM90 GPU")
class TestSixRows(TestFourRows):
    """The same cases with 6 rows per request (two 4-row groups per request)."""

    NR = 6

    def test_rows_equal_those_of_the_four_row_kernels(self):
        """Rows 0-3 and rows 2-5 of every request against 4-row calls on the same inputs: same positions, same order.

        Both groups of a request write rows 2 and 3, so the two must agree in every layer kind."""
        # 509 and 16381: only the second group passes the 512-position and the 2048-block cut
        world, q, w = self.run_world([70000, 3, 509, 16381, 20001], 800)
        K.prepare(4)
        six, _ = self.step(world, q, w)
        rows = torch.arange(q.shape[0], device=q.device).view(-1, 6)
        for first in (0, 2):
            at = rows[:, first : first + 4].flatten()
            with self.subTest(rows=f"{first}-{first + 3}"):
                four = [torch.zeros_like(o[at]) for o in six]
                args = {
                    r: self.args(world, r, at) | dict(rows_per_request=4)
                    for r in (1, 2)
                }
                K.dsv41_indexer_decode_full(
                    q=q[at], weights=w[at], out=four[0], **args[2]
                )
                pub = K.dsv41_indexer_decode_source(
                    q=q[at], weights=w[at], out=four[1], **args[1]
                )
                K.dsv41_indexer_decode_consume(
                    published=pub, q=w_q(q)[at], weights=w[at], out=four[2], **args[1]
                )
                for got, want in zip(four, six):
                    self.assertTrue(torch.equal(got, want[at]))


if __name__ == "__main__":
    unittest.main()
