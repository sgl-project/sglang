"""N-gram drafts from a request's own tokens for the DFlash verify block.

Text a request repeats is a second source of drafts. Its tokens (of a long
prompt the newest ``_KEEP``) are kept on the device with a hash chain over
their ``_GRAM``-grams. For every slot of the block, the ``_CANDIDATES`` newest
earlier occurrences of the gram ending just before it are compared with the
text ending there (``_MATCH_CAP`` tokens at most). At the first slot where all
continue with the same token, not the draft model's, the rest of the block is
copied from behind the longest one if their shared lengths sum to ``_NEED``
(twice that right behind the anchor, where the draft model saw only verified
text) or the slot's last token has that one follower wherever the kept prompt
holds it.

Only drafts change: the target model verifies every token and the committed
tokens are its own. Replies are not always token-identical to drafting off:
other drafts change which tokens are verified in one block. Nothing is shared
between requests and nothing is learned. Opt-in with
``SGLANG_DFLASH_NGRAM_DRAFT=1``; nothing is built otherwise.
"""

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs

_COLS = tl.constexpr(1 << 16)  # tokens kept per request, and as many hash buckets
_MAX_ROWS = 64  # a request's row is its slot modulo this
_GRAM = tl.constexpr(4)  # tokens that locate an occurrence
_CANDIDATES = tl.constexpr(4)  # occurrences compared
_MATCH_CAP = tl.constexpr(32)  # tokens compared per occurrence
_NEED = tl.constexpr(16)  # summed shared length that replaces a draft
_KEEP = 1 << 15  # of them the prompt's newest; the rest is for the reply
_MULT = tl.constexpr(
    -7046029254386353131
)  # 2**64 / golden ratio as int64: products wrap
_WIDTH = tl.constexpr(1024)  # tokens per kernel program at prefill


@triton.jit
def _bucket(text, last, ok):
    """Bucket of the gram that ends at ``text[last]``."""
    key = tl.zeros_like(last).to(tl.int64)
    for u in tl.static_range(_GRAM):
        key = key * _MULT + tl.load(text + last - u, mask=ok & (last >= u), other=0)
    return ((key * _MULT) >> 48) & (_COLS - 1)


@triton.jit(
    do_not_specialize=["n", "cut", "i", "slot", "row"],
    do_not_specialize_on_alignment=["follow"],
)
def _fill_kernel(
    n, cut, follow, i, slot, row, owner, mark, length, skip, ctx, head, keys, one
):
    """A prefill, ``n`` tokens in the row and ``cut`` left out: grams hashed, the row's buckets emptied."""
    p = tl.program_id(0) * _WIDTH + tl.arange(0, _WIDTH)
    tl.store(keys + p, _bucket(ctx + row * _COLS, p, p < n).to(tl.int16), mask=p < n)
    tl.store(head + row * _COLS + p, tl.full((_WIDTH,), -1, tl.int32))
    tl.store(one + row * _COLS + p, tl.full((_WIDTH,), -1 << 31, tl.int32))
    if tl.program_id(0) == 0:
        tl.store(ctx + row * _COLS + n, tl.load(follow + i).to(tl.int32))
        tl.store(length + row, n + 1)
        tl.store(skip + row, cut)
        tl.store(owner + row, slot)
        tl.store(mark + row, -1)


@triton.jit(do_not_specialize=["n", "row"])
def _chain_kernel(keys, at, n, row, head, prev, ctx, one):
    """Grams of ``n`` tokens sorted by bucket, oldest first: link each to the one before it."""
    p = tl.program_id(0) * _WIDTH + tl.arange(0, _WIDTH)
    # ``one``: a token's largest follower; half a row on, minus its smallest.
    two = p + 1 < n
    pair = (
        one
        + row * _COLS
        + tl.load(ctx + row * _COLS + p, mask=two, other=0) % (_COLS // 2)
    )
    after = tl.load(ctx + row * _COLS + p + 1, mask=two, other=0)
    tl.atomic_max(pair, after, mask=two)
    tl.atomic_max(pair + _COLS // 2, -after, mask=two)
    m = n - _GRAM + 1
    ok = p < m
    key = tl.load(keys + p, mask=ok, other=0)
    pos = tl.load(at + p, mask=ok, other=0) + _GRAM - 1
    same = ok & (p > 0)
    same = same & (tl.load(keys + p - 1, mask=same, other=0) == key)
    before = tl.load(at + p - 1, mask=same, other=0) + _GRAM - 1
    tl.store(prev + row * _COLS + pos, tl.where(same, before, -1).to(tl.int32), mask=ok)
    newest = ok & (
        (p + 1 >= m) | (tl.load(keys + p + 1, mask=p + 1 < m, other=0) != key)
    )
    tl.store(
        head + row * _COLS + (key.to(tl.int32) & (_COLS - 1)),
        pos.to(tl.int32),
        mask=newest,
    )


@triton.jit(
    do_not_specialize=["done", "last", "now", "replace"],
    do_not_specialize_on_alignment=["slots", "prefix", "draft", "out", "commit"],
)
def _step_kernel(
    slots,
    prefix,
    draft,
    out,
    commit,
    done,
    last,
    now,
    replace,
    owner,
    mark,
    length,
    skip,
    ctx,
    head,
    prev,
    one,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One request: take in what its last step (``mark``: step and place in it) committed, then replace its drafts."""
    b = tl.program_id(0)
    slot = tl.load(slots + b)
    row = slot % ROWS
    mine = (slot >= 0) & (tl.load(owner + row, mask=slot >= 0, other=-1) == slot)
    text = ctx + row * _COLS
    size = tl.load(length + row, mask=mine, other=0)
    seen = tl.load(mark + row, mask=mine, other=-1)
    old = seen % _COLS
    had = mine & (seen >= 0) & (seen // _COLS == last) & (old < done)
    count = tl.load(commit + old, mask=had, other=0).to(tl.int64)
    for s in tl.static_range(BLOCK):
        token = tl.load(out + old * BLOCK + s, mask=had, other=0)
        tl.store(text + size + s, token.to(tl.int32), mask=had & (s < count))
    for s in tl.static_range(BLOCK):
        tail = size - 1 + s
        put = had & (s < count)
        newest = head + row * _COLS + _bucket(text, tail, put)
        tl.store(
            prev + row * _COLS + tail, tl.load(newest, mask=put, other=-1), mask=put
        )
        tl.store(newest, tail.to(tl.int32), mask=put)
    size += count
    size = tl.where(size + BLOCK < _COLS, size, 0)
    tl.store(length + row, size, mask=had)
    end = tl.load(prefix + b).to(tl.int64) - tl.load(skip + row, mask=mine, other=0)
    live = mine & (size == end + 1)
    live = live & (
        tl.load(text + end, mask=live, other=-1) == tl.load(draft + b * BLOCK)
    )
    tl.store(mark + row, tl.where(live, now.to(tl.int64) * _COLS + b, -1), mask=mine)
    drafts = draft + b * BLOCK + 1
    for s in tl.static_range(BLOCK - 1):
        tl.store(text + end + 1 + s, tl.load(drafts + s).to(tl.int32), mask=live)
    back = tl.arange(0, _MATCH_CAP)
    at = -1
    source = 0
    for t in tl.static_range(BLOCK - 1):
        tail = end + t
        j = tl.load(
            head + row * _COLS + _bucket(text, tail, live), mask=live, other=-1
        ).to(tl.int64)
        ending = tl.load(text + tail - back, mask=live & (back <= tail), other=-1)
        total = 0
        best = 0
        token = -1
        divided = False
        for _ in tl.static_range(_CANDIDATES):
            ok = (j >= 0) & (j < end)
            same = tl.load(text + j - back, mask=ok & (back <= j), other=-2) == ending
            shared = tl.min(tl.where(same, _MATCH_CAP, back), axis=0).to(tl.int64)
            ok = ok & (shared >= _GRAM)
            follows = tl.load(text + j + 1, mask=ok, other=-1).to(tl.int64)
            divided = divided | (ok & (total > 0) & (follows != token))
            token = tl.where(ok & (total == 0), follows, token)
            best = tl.maximum(best, tl.where(ok, shared * _COLS + j, 0))
            total += tl.where(ok, shared, 0)
            j = tl.load(prev + row * _COLS + j, mask=(j >= 0) & (j < end), other=-1).to(
                tl.int64
            )
        pair = (
            one + row * _COLS + tl.load(text + tail, mask=live, other=0) % (_COLS // 2)
        )
        lone = (tl.load(pair, mask=live, other=-1) == token) & (
            tl.load(pair + _COLS // 2, mask=live, other=0) == -token
        )
        fire = (
            (at < 0)
            & ((total >= (2 * _NEED if t == 0 else _NEED)) | lone)
            & (not divided)
        )
        fire = fire & (token != tl.load(drafts + t))
        at = tl.where(fire, t, at)
        source = tl.where(fire, best % _COLS, source)
    for s in tl.static_range(BLOCK - 1):
        use = (at >= 0) & (s >= at) & (replace != 0)
        copied = tl.load(text + source + 1 + s - at, mask=use, other=0)
        tl.store(drafts + s, copied.to(tl.int64), mask=use)


class NgramDrafts:
    def __init__(self, block_size, num_slots, device):
        self.block = int(block_size)
        self.rows = min(int(num_slots), _MAX_ROWS)
        self.ctx = torch.zeros(
            (self.rows, _COLS.value), dtype=torch.int32, device=device
        )
        self.prev = torch.full_like(self.ctx, -1)
        self.head = torch.full_like(self.ctx, -1)
        self.one = torch.full_like(self.ctx, -1 << 31)
        self.length = torch.zeros((self.rows,), dtype=torch.int64, device=device)
        self.owner = torch.full_like(self.length, -1)
        self.mark = torch.full_like(self.length, -1)
        self.skip = torch.zeros_like(self.length)
        self.keys = self.ctx[0, :_KEEP].short()
        self.staged = self.ctx[:, :_KEEP].cpu().pin_memory()
        self._done = None
        self._step = 0
        self._launch = None

    def _load(self, slot, ids, n, follow, i):
        """The row of ``slot``: the newest of the ``n`` tokens ``ids``, then ``follow[i]``."""
        row = slot % self.rows
        m = min(n, _KEEP)
        staged = self.staged[row, :m].copy_(
            torch.frombuffer(ids, dtype=torch.int64)[n - m :]
        )
        self.ctx[row, :m].copy_(staged, non_blocking=True)
        _fill_kernel[(_COLS.value // _WIDTH.value,)](
            m,
            n - m,
            follow,
            i,
            slot,
            row,
            self.owner,
            self.mark,
            self.length,
            self.skip,
            self.ctx,
            self.head,
            self.keys,
            self.one,
        )
        keys, at = torch.sort(self.keys[_GRAM.value - 1 : m], stable=True)
        _chain_kernel[(m // _WIDTH.value + 1,)](
            keys, at, m, row, self.head, self.prev, self.ctx, self.one
        )

    def note_prefill(self, reqs, next_token_ids):
        """Rebuild the rows of ``reqs``; ``next_token_ids[i]`` follows request i's tokens."""
        follow = next_token_ids.long()
        for i, req in enumerate(reqs):
            slot = getattr(req, "kv", req).req_pool_idx
            ids = req.full_untruncated_fill_ids
            n = req.extend_end
            if slot is None or slot < 0 or n < max(len(ids), 1):
                continue
            self._load(slot, ids, n, follow, i)

    def propose(
        self, req_pool_indices, prefix_lens, draft_tokens, replace=True, need=None
    ):
        """Replace drafts in place (``replace=False``: only update the rows); ``need`` is unused."""
        out, commit = self._done or (draft_tokens, self.ctx)
        done = commit.shape[0] if self._done else 0
        self._done = None
        last, self._step = self._step, self._step % (1 << 30) + 1
        bs, block = draft_tokens.shape
        if (
            bs
            and block == self.block
            and draft_tokens.dtype == torch.int64
            and draft_tokens.is_contiguous()
        ):
            args = (
                req_pool_indices.long(),
                prefix_lens.long(),
                draft_tokens,
                out,
                commit,
                done,
                last,
                self._step,
                int(bool(replace)),
                self.owner,
                self.mark,
                self.length,
                self.skip,
                self.ctx,
                self.head,
                self.prev,
                self.one,
                self.rows,
                self.block,
            )
            if self._launch is None:
                self._launch = _step_kernel[(bs,)](*args, num_warps=1)
            else:
                self._launch[(bs, 1, 1)](*args)

    def note_commit(self, out_tokens, commit_lens):
        """Taken into the rows at the next ``propose``; both tensors must last until then."""
        if out_tokens.shape[1] == self.block:
            self._done = (out_tokens.long().contiguous(), commit_lens.int())


def build_prompt_lookup(*, block_size, num_slots, device):
    """The hook object, kernels compiled, or None when switched off or not on CUDA."""
    off = not envs.SGLANG_DFLASH_NGRAM_DRAFT.get()
    if off or torch.device(device).type != "cuda" or block_size < 2 or num_slots < 1:
        return None
    drafts = NgramDrafts(block_size, num_slots, device)
    block = torch.zeros((1, drafts.block), dtype=torch.int64, device=device)
    drafts._load(0, bytearray(8), 1, block[0], 0)
    drafts.propose(block[0, :1], block[0, :1] + drafts.block, block)
    drafts.owner[0] = -1
    return drafts
