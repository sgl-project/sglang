# SPDX-License-Identifier: Apache-2.0
"""Option bits of the wide launches (``gfx950.layer.kda_layer(opt=)``, ``gfx950.dsa_post.dsa_post(opt=)``;
wide.py: ``SGLANG_AMD_MONO_K31_WIDE_OPT``): bits 1, 2, 4 and 2048 for buckets of up to ``OPT_SMALL_ROWS`` rows, bits
8, 16, 32, 256 and 512 for the buckets past them, bits 64, 1024 and 8192 for every bucket (4096: 33 .. ``OPT_SMALL_ROWS`` rows); the outputs are the same. A bit that does
not apply to a bucket is dropped from its build: the kernel is the one built without it."""

OPT_SDOWN_PLACE = (
    1  # shared down tasks from CTA m on: not behind the route rows of CTAs 0 .. m - 1
)
OPT_TOPK_SLIM = 2  # a route row's top-k on 3 words a candidate and the 14 real wires of the lane sort
OPT_SMALL_ROWS = 64
OPT_KDA_AHEAD = 4  # a KDA head's f_b rows and state issued before the in_proj task its CTA runs first
OPT_TOPK_SLIM_WIDE = 8  # OPT_TOPK_SLIM for the buckets past OPT_SMALL_ROWS rows
# more (request, head) tasks than CTAs: the heads that would run second on a CTA run first instead, on in_proj
# column tiles split in two row halves over the CTAs in_proj left idle (kda_layer only)
OPT_HEADS_EARLY = 16
# wide.py's tile configs: row tiles cut to the bucket (wide.FIT_*; same K pieces, same sums); the bit selects
# configs, the launches themselves do not read it
OPT_ROW_FIT = 32
# a seam's Gram entries among the bank snapshots come from the row's cache when an earlier seam of the step
# exchanged them (``attnres.attnres_row(gcache=)``; the caller says how many snapshots: ``gram_cached=``)
OPT_GRAM_CACHE = 64
# wide.py's tile configs: narrower MoE front column tiles at 97 .. 128 rows (wide.FIT_FRONT; same row tile, same K
# slices, same sums: more tasks, each with less weight to read a K step)
OPT_FRONT_COLS = 256
# the tail of an aux16 sort build at OPT_SMALL_ROWS + 1 .. moe_front.GROUP_MAX_ROWS rows on group CTAs
# (``moe_front.route_group``): four rows' top-k a CTA, one a wave, from sorted lists in LDS, started on the router
# tiles alone; the rows' copies on the CTA's other waves; the sort made by the groups together; the shared down
# tasks on the CTAs past the groups (not behind route rows). Same picks, weights and outputs; the sort is the
# order-free one (an expert's pairs in the order their atomics land), as ``sort_rows`` past 64 rows
OPT_TAIL_GROUPS = 512
# a tile GEMM's waves make no MFMA for a 16-row unit wholly past the bucket's rows, and a thread's x pieces past its
# first are neither loaded nor stored for such rows (``tile_mma.mma_tile``'s ``pad_skip``; x rows past the bucket
# read 0 and their outputs are masked: every other sum is made as before). For the stages on one row tile
# (``tile_mma.pad_units``): 36 .. 48 rows fill three of a 64-row tile's four units, 66 .. 80 rows five of a 96-row
# tile's six; on a tile of more than 64 rows the x pieces alone are worth it for any row past the bucket
OPT_PAD_SKIP = 1024
# OPT_TAIL_GROUPS for the aux16 sort builds of up to OPT_SMALL_ROWS rows (in place of bits 1 and 2 there). The
# one-CTA sort of these buckets orders an expert's pairs by row, so the groups keep an expert's rows as a 64-bit
# mask (device atomic ORs) and a pair's rank is the count of its expert's rows below its own: the same sort buffer
OPT_TAIL_GROUPS_SMALL = 2048
# wide.py's tile configs: narrower MoE front column tiles at 33 .. OPT_SMALL_ROWS rows (wide.FIT_FRONT_SMALL; as
# OPT_FRONT_COLS: same row tile, same K slices, same sums)
OPT_FRONT_COLS_SMALL = 4096
# group builds (OPT_TAIL_GROUPS / OPT_TAIL_GROUPS_SMALL) whose front is one row tile: the router columns of the MoE
# front on their own narrow column tiles (``moe_front.ROUTER_TILE``; same row tile, same K slices, same sums), the
# other tiles from the first latent column on. A group's top-k waits for the router tiles alone, and a narrow tile's
# K loop is shorter (a 60-row router GEMM alone: 9.9 us on 64 x 96 tiles, 6.2 on 64 x 32): the picks start earlier
OPT_ROUTER_TILES = 8192

# what a server runs: every bit (each leaves the launches' outputs bit for bit the same). SGLANG_AMD_MONO_K31_WIDE_OPT
# replaces the word, for debugging: 0 is the launches before the bits
WIDE_OPT = (
    OPT_SDOWN_PLACE
    | OPT_TOPK_SLIM
    | OPT_KDA_AHEAD
    | OPT_TOPK_SLIM_WIDE
    | OPT_HEADS_EARLY
    | OPT_ROW_FIT
    | OPT_GRAM_CACHE
    | OPT_FRONT_COLS
    | OPT_TAIL_GROUPS
    | OPT_PAD_SKIP
    | OPT_TAIL_GROUPS_SMALL
    | OPT_FRONT_COLS_SMALL
    | OPT_ROUTER_TILES
)
