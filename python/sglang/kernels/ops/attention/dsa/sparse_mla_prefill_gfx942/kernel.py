"""The FlyDSL kernel of ``sparse_mla_prefill_gfx942``.

A wave serves one query row alone, 16 keys (a tile) at a time, so there is no barrier
and no LDS storage. Per tile, all on the 16x16x16 BF16 MFMA (288 columns a half):

* scores ``S = K Q^T``, 36 MFMAs over the 512 latent and 64 rope columns;
* ``V^T = K I``, 32 MFMAs: an identity operand transposes the latent columns exactly,
  into the layout the next product reads;
* ``O += V^T P^T``, 32 MFMAs, one tile behind.

MFMA layout: ``lane % 16`` is the operand's row (a key, a head or a column) and
``g = lane // 16`` its contracted entries ``4 g ..``. A chunk is 32 columns; the lane
holds columns ``8 g ..`` of it, the low four for one MFMA and the high four for the next.

The order of issue is written out by hand, because it is what makes the kernel fast. A
tile's keys load while the tile before it multiplies, its lane permutes go between the
MFMAs, and the softmax goes between the transposes, which do not wait for it.

A row can attend a second bank of keys: its tiles follow those of the first in the same
softmax.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import rocdl
from flydsl.expr.typing import Int32, Int64, T

from . import LATENT, ROPE, TILE

WAVES = 4  # rows a workgroup: one wave a SIMD, for its 512 vector registers
N_XCD = 8
LATENT_CHUNKS = LATENT // 32
CHUNKS = (LATENT + ROPE) // 32
ACCS = 2 * LATENT_CHUNKS  # f32 accumulators: 16 columns x 16 heads each
SCORE_ACCS = 4  # partial sums of the scores, so that their MFMAs do not chain
LOG2E = 1.4426950408889634
# The softmax reference of a head moves up only when a tile's maximum is this far (in
# powers of two) above it, which rescales the head's accumulators.
REBASE = 8.0
# Lane permutes issued by MFMA n: 1.25 n. Measured on MI300X, as are the next two.
PERMUTES_PER_4_MFMAS = 5
FIRST_KEY_LOAD = 16  # the issue slot of the next tile's first key load
KEY_LOAD_EVERY = 2  # and the slots from one to the next

_STREAM = fx.Stream(None)


def _global(at):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<1>"), Int64(at).ir_value())


# 16 bytes a lane at a 64-bit address: a KV pool can be larger than 4 GiB.
def _load16(at):
    return fx.Vector(llvm.load(T.vec(4, T.i32), _global(at), alignment=16))


def _store16(words, at):
    v = fx.Vector.from_elements(words, Int32)
    llvm.store(v.ir_value(), _global(at), alignment=16)


# a and b are 4 BF16 a lane in two words, acc is 4 f32.
def _mfma(a, b, acc):
    ab = [a.bitcast(fx.Int16), b.bitcast(fx.Int16)]
    return fx.Vector(
        rocdl.mfma_f32_16x16x16bf16_1k(T.vec(4, T.f32), [*ab, acc, 0, 0, 0])
    )


def _half(words, h):
    return fx.Vector.from_elements([words[2 * h], words[2 * h + 1]], Int32)


def _zero4():
    return fx.Vector.filled(4, 0.0, fx.Float32)


def _exp2(x):
    return fx.Float32(fx.exp2(x, fastmath=fx.FastMathFlags.afn))


# The BF16 of an f32 (ties to even) in the high half of a word.
def _bf16_high(v):
    bits = fx.Float32(v).bitcast(Int32)
    return bits + 0x7FFF + ((bits >> 16) & 1)


# The high halves of two words, a's in the low half of the result.
def _high_halves(a, b):
    return Int32(rocdl.perm_b32(Int32(b), Int32(a), Int32(0x07060302)))


def _pack4(w):
    pairs = [_high_halves(w[0], w[1]), _high_halves(w[2], w[3])]
    return fx.Vector.from_elements(pairs, Int32)


def _mask(cond):
    return Int64(rocdl.ballot(T.i64, cond.ir_value()))


def _fence():
    # Keeps LLVM's scheduler from undoing the order of issue.
    rocdl.sched_barrier(0)


# The slots of tile k. Past the last tile this reads the last one again; those keys are
# never loaded.
def _slots(a, k):
    k = fx.min(k, a["tiles"] - 1)
    row = a["idx_row"]
    if a["two_banks"]:
        in_b = k >= a["tiles_a"]
        row = in_b.select(a["idx_b_row"], row)
        k = in_b.select(k - a["tiles_a"], k)
    at = row + Int64(k) * (4 * TILE)
    return Int32(llvm.load(T.i32, _global(at), alignment=4))


# The address of this lane's 16 bytes of the first chunk of its key in tile k, and the mask
# of the lanes that have a key (-1 is none: it reads slot 0 and is masked out of the scores).
def _keys_at(a, k, slot):
    row = (slot >= 0).select(slot, Int32(0))
    kv = a["kv"]
    if a["two_banks"]:
        kv = (k >= a["tiles_a"]).select(a["kv_b"], kv)
    at = kv + Int64(row) * a["kv_stride"] + Int64(16 * a["key_part"])
    return at, _mask(slot >= 0)


# What a tile hands to the next one: the softmax reference m and sum l of each head, the
# tile's probabilities p, the next tile's key mask, the slots of the one after it, the
# next tile's keys, the output accumulators and the tile's V^T.
def _flat(m, l, p, keys_ok, slot, keys, acc, vt):
    return [m, l, p, keys_ok, slot, *keys, *acc, *vt]


def _unflat(state):
    m, l, p, keys_ok, slot = state[:5]
    rest = [fx.Vector(v) for v in state[5:]]
    return (
        *(fx.Float32(m), fx.Float32(l), fx.Vector(p), Int64(keys_ok), Int32(slot)),
        *(rest[:CHUNKS], rest[CHUNKS : CHUNKS + ACCS], rest[CHUNKS + ACCS :]),
    )


def _begin(a, row, lane):
    r, g = lane % 16, lane // 16
    head = fx.min(r, a["heads"] - 1)  # rows past the last head repeat it, unstored
    a["g"], a["out_head"] = g, r
    # A key's 64 bytes of a chunk load in four neighbouring lanes, which the memory
    # pipeline merges; permute_from brings them into the MFMA's order.
    a["key_part"], a["permute_from"] = lane % 4, 4 * r + g
    for bank in ("idx", "idx_b")[: 1 + a["two_banks"]]:
        at = a[bank] + Int64(row) * a[bank + "_stride"]
        a[bank + "_row"] = at + Int64(4 * (lane // 4))
    a["q"] = []
    for name, chunks in (("q_nope", LATENT_CHUNKS), ("q_rope", CHUNKS - LATENT_CHUNKS)):
        at = a[name] + Int64(row) * a[name + "_row"] + Int64(head) * a[name + "_head"]
        a["q"] += [_load16(at + Int64(16 * g) + 64 * c) for c in range(chunks)]
    one, zero = fx.Float32(1.0), fx.Float32(0.0)
    eye = [(r == 4 * g + e).select(one, zero) for e in range(4)]
    eye = fx.Vector.from_elements(eye, fx.Float32).to(fx.BFloat16)
    a["eye"] = eye.bitcast(Int32)
    a["none"] = fx.Float32(float("-inf"))
    a["log2_scale"] = fx.Float32(a["scale"]) * LOG2E
    slot0, slot1 = _slots(a, Int32(0)), _slots(a, Int32(1))
    at, keys_ok = _keys_at(a, Int32(0), slot0)
    keys = [_load16(at + 64 * c) for c in range(CHUNKS)]
    nil = fx.Vector.filled(2, 0, Int32)
    acc = [_zero4() for _ in range(ACCS)]
    return _flat(a["none"], zero, nil, keys_ok, slot1, keys, acc, [nil] * ACCS)


def _scaled(acc, by):
    return [
        fx.Vector.from_elements([x[i] * by for i in range(4)], fx.Float32) for x in acc
    ]


@flyc.jit
def _rebase(a, top, m, l, acc):
    grow = top > m + REBASE
    if _mask(grow) != 0:
        new = grow.select(top, m)
        by = (m == a["none"]).select(fx.Float32(0.0), _exp2(m - new))
        acc = _scaled(acc, by)
        l = l * by
        m = new
    return m, l, acc


# The softmax of a tile as steps to issue one at a time; s holds the partial scores.
# Leaves m, l, p and acc in z.
def _softmax_steps(a, z, s, keys_ok):
    def total():
        z["score"] = (s[0] + s[1]) + (s[2] + s[3])

    def log2_scores():
        # keys_ok has a bit a lane in load order: key n is lanes 4 n .. 4 n + 3.
        ok = Int32(keys_ok >> Int64(16 * a["g"]))
        x = [
            ((ok & (1 << (4 * i))) != 0).select(
                z["score"][i] * a["log2_scale"], a["none"]
            )
            for i in range(4)
        ]
        z["x"] = x
        z["top"] = fx.max(fx.max(x[0], x[1]), fx.max(x[2], x[3]))
        z["other"] = z["top"].shuffle_xor(16, 64)

    def max_of_two():
        z["top"] = fx.max(z["top"], z["other"])
        z["other"] = z["top"].shuffle_xor(32, 64)

    def max_of_tile():
        z["top"] = fx.max(z["top"], z["other"])

    def rebase():
        z["m"], z["l"], z["acc"] = _rebase(a, z["top"], z["m"], z["l"], z["acc"])

    def exponentials():
        no_key = z["m"] == a["none"]
        z["e"] = [no_key.select(fx.Float32(0.0), _exp2(x - z["m"])) for x in z["x"]]

    def probabilities():
        e = z["e"]
        z["l"] = z["l"] + ((e[0] + e[1]) + (e[2] + e[3]))
        z["p"] = _pack4([_bf16_high(v) for v in e])

    return [
        total,
        log2_scores,
        max_of_two,
        max_of_tile,
        rebase,
        exponentials,
        probabilities,
    ]


# One tile: the output product of the tile before it, then its own scores and V^T, with
# the next tile's keys (more) loading meanwhile.
def _tile(a, k, state, more):
    m, l, p, keys_ok, slot, keys, acc, vt = _unflat(state)
    next_keys, next_ok, next_slot = list(keys), keys_ok, slot
    if more:
        next_at, next_ok = _keys_at(a, k + 1, slot)
        next_slot = _slots(a, k + 2)
    _fence()
    done = {"loads": 0, "slots": 0, "permutes": 0, "mfmas": 0}
    moved = [[None] * 4 for _ in range(CHUNKS)]

    def load_key():
        c = done["loads"]
        next_keys[c] = _load16(next_at + 64 * c)
        done["loads"] += 1

    def end_slot():
        late = done["slots"] - FIRST_KEY_LOAD
        done["slots"] += 1
        due = late >= 0 and late % KEY_LOAD_EVERY == 0
        if more and due and done["loads"] < CHUNKS:
            load_key()
        _fence()

    # Permutes up to what the pace asks for, and at least the first `least`.
    def permute(least=0):
        done["mfmas"] += 1
        due = -(-PERMUTES_PER_4_MFMAS * done["mfmas"] // 4)
        while done["permutes"] < min(4 * CHUNKS, max(due, least)):
            c, d = divmod(done["permutes"], 4)
            moved[c][d] = fx.shuffle_idx(Int32(keys[c][d]), a["permute_from"], 64)
            done["permutes"] += 1

    for i in range(ACCS):
        permute()
        acc[i] = _mfma(vt[i], p, acc[i])
        end_slot()
    s = [_zero4() for _ in range(SCORE_ACCS)]
    for c in range(CHUNKS):
        for h in range(2):
            permute(least=4 * (c + 1))
            j = (2 * c + h) % SCORE_ACCS
            s[j] = _mfma(_half(moved[c], h), _half(a["q"][c], h), s[j])
        end_slot()
    z = {"m": m, "l": l, "acc": acc}
    steps = _softmax_steps(a, z, s, keys_ok)
    wide = [None] * ACCS  # V^T in f32, exact: its BF16 are the high halves
    for c in range(LATENT_CHUNKS):
        for h in range(2):
            wide[2 * c + h] = _mfma(_half(moved[c], h), a["eye"], _zero4())
        _fence()
        for i in range(2 * c - 2, 2 * c):
            if i >= 0:
                vt[i] = _pack4(wide[i].bitcast(Int32))
        if c < len(steps):
            steps[c]()
        end_slot()
    while more and done["loads"] < CHUNKS:
        load_key()
    for i in (ACCS - 2, ACCS - 1):
        vt[i] = _pack4(wide[i].bitcast(Int32))
    return _flat(z["m"], z["l"], z["p"], next_ok, next_slot, next_keys, z["acc"], vt)


def _end(a, row, state):
    _, l, p, _, _, _, acc, vt = _unflat(state)
    acc = [_mfma(vt[i], p, acc[i]) for i in range(ACCS)]
    for off in (16, 32):
        l = l + l.shuffle_xor(off, 64)
    # A row without any key gives zeros, as in the Triton kernel.
    by = (l > 0.0).select(fx.Float32(1.0) / l, fx.Float32(0.0))
    kept = None
    if a["two_banks"]:  # a padding row gives zeros too, even from NaN queries
        at = _global(a["valid"] + Int64(row))
        valid = Int32(llvm.zext(T.i32, llvm.load(T.i8, at, alignment=1)))
        kept = valid != 0

    def scaled(v):
        v = v * by
        return v if kept is None else kept.select(v, fx.Float32(0.0))

    out = []
    for c in range(LATENT_CHUNKS):
        lo, hi = (
            [_bf16_high(scaled(acc[2 * c + h][i])) for i in range(4)] for h in (0, 1)
        )
        w0, w1 = _pack4(lo), _pack4(hi)
        out.append([w0[0], w0[1], w1[0], w1[1]])
    return out


def _store(at, out):
    for c, words in enumerate(out):
        _store16(words, at + 64 * c)


@flyc.jit
def _row(a, row, lane):
    init = _begin(a, row, lane)
    last = a["tiles"] - 1
    for k, state in range(Int32(0), last, Int32(1), init=init):
        res = yield _tile(a, Int32(k), state, True)
    out = _end(a, row, _tile(a, last, list(res), False))
    if a["out_head"] < a["heads"]:
        head = Int64(row) * Int64(a["heads"]) + Int64(a["out_head"])
        _store(a["out"] + head * (2 * LATENT) + Int64(16 * a["g"]), out)


def build(two_banks: bool):
    """launch(q_nope, q_rope, kv, idx, kv_b, idx_b, valid, out, byte strides ..., rows,
    heads, tiles_a, tiles, scale, groups, stream): the tensors are addresses, valid is a
    byte a row, out is packed BF16 [rows, heads, 512]. Tiles from tiles_a on are those of
    bank b. Without two_banks the kernel reads none of kv_b, idx_b and valid."""

    name = "sparse_mla_prefill_gfx942" + ("_two_banks" if two_banks else "")

    @flyc.kernel(name=name, known_block_size=[64 * WAVES, 1, 1])
    def kernel(
        q_nope: Int64,
        q_rope: Int64,
        kv: Int64,
        idx: Int64,
        kv_b: Int64,
        idx_b: Int64,
        valid: Int64,
        out: Int64,
        q_nope_row: Int64,
        q_nope_head: Int64,
        q_rope_row: Int64,
        q_rope_head: Int64,
        kv_stride: Int64,
        idx_stride: Int64,
        idx_b_stride: Int64,
        rows: Int32,
        heads: Int32,
        tiles_a: Int32,
        tiles: Int32,
        scale: fx.Float32,
    ):
        a = {
            "two_banks": two_banks,
            "q_nope": q_nope,
            "q_rope": q_rope,
            "kv": kv,
            "idx": idx,
            "kv_b": kv_b,
            "idx_b": idx_b,
            "valid": valid,
            "out": out,
            "q_nope_row": q_nope_row,
            "q_nope_head": q_nope_head,
            "q_rope_row": q_rope_row,
            "q_rope_head": q_rope_head,
            "kv_stride": kv_stride,
            "idx_stride": idx_stride,
            "idx_b_stride": idx_b_stride,
            "heads": heads,
            "tiles_a": tiles_a,
            "tiles": tiles,
            "scale": scale,
        }
        lane = fx.thread_idx.x % 64
        wave = Int32(rocdl.readfirstlane(T.i32, Int32(fx.thread_idx.x // 64)))
        # Workgroups go round the XCDs. Neighbouring rows read mostly the same keys, so
        # each XCD, which has an L2 of its own, gets a contiguous run of them.
        groups = (rows + (WAVES - 1)) // WAVES
        xcd, nth = fx.block_idx.x % N_XCD, fx.block_idx.x // N_XCD
        first = xcd * (groups // N_XCD) + fx.min(xcd, groups % N_XCD)
        row = (first + nth) * WAVES + wave
        if row < rows:
            _row(a, row, lane)

    @flyc.jit
    def launch(
        q_nope: Int64,
        q_rope: Int64,
        kv: Int64,
        idx: Int64,
        kv_b: Int64,
        idx_b: Int64,
        valid: Int64,
        out: Int64,
        q_nope_row: Int64,
        q_nope_head: Int64,
        q_rope_row: Int64,
        q_rope_head: Int64,
        kv_stride: Int64,
        idx_stride: Int64,
        idx_b_stride: Int64,
        rows: Int32,
        heads: Int32,
        tiles_a: Int32,
        tiles: Int32,
        scale: fx.Float32,
        groups: Int32,
        stream: fx.Stream = _STREAM,
    ):
        kernel(
            *(
                q_nope,
                q_rope,
                kv,
                idx,
                kv_b,
                idx_b,
                valid,
                out,
                q_nope_row,
                q_nope_head,
            ),
            *(
                q_rope_row,
                q_rope_head,
                kv_stride,
                idx_stride,
                idx_b_stride,
                rows,
                heads,
            ),
            *(tiles_a, tiles, scale),
        ).launch(grid=(Int64(groups), 1, 1), block=(64 * WAVES, 1, 1), stream=stream)

    launch.compile_hints = {
        "waves_per_eu": 1,
        "llvm_options": {"vectorize-slp": False},
    }
    return launch
