"""KDA target verify of an EAGLE draft tree (topk > 1) with the ReplaySSM ring.

Three pieces, each against the chain path it generalizes:

* ``KdaTreeSchedule`` walks every tree so each node starts from its parent's state
  with one saved state;
* the gfx950 FlyDSL tree kernel gives, for every node, what the chain kernel gives
  for the node's root path, bit for bit: output, ring entries and conv windows;
* the ReplaySSM fold along an accepted path equals the chain fold of those tokens.
"""

import random

import pytest
import torch

from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import (
    commit_kda_replayssm_spec_all_layers,
)
from sglang.kernels.ops.attention.linear.kda_tree_schedule import (
    SCHEDULE_MAX_NODES,
    KdaTreeSchedule,
)
from sglang.kernels.ops.attention.linear.kda_verify_gfx950_flydsl import (
    kda_verify_gfx950,
    kda_verify_gfx950_available,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# the tree kernel is a gfx950 kernel
register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")

if not torch.cuda.is_available():
    pytest.skip(
        "the KDA tree verify kernels need a GPU.",
        allow_module_level=True,
    )

_DEVICE = "cuda"


def _is_gfx950():
    return bool(torch.version.hip) and torch.cuda.get_device_properties(
        0
    ).gcnArchName.startswith("gfx950")


def _random_parents(rng, batch, n, topk, pick="any"):
    """Per request, the parent of each of ``n`` nodes (-1 for the root); a node has
    at most ``topk`` children and a parent's index is below its children's."""
    trees = []
    for _ in range(batch):
        parents = [-1]
        for i in range(1, n):
            free = [j for j in range(i) if parents.count(j) < topk]
            if pick == "deep":
                free = free[-2:]
            elif pick == "wide":
                free = free[:2]
            parents.append(rng.choice(free) if topk > 1 else i - 1)
        trees.append(parents)
    return trees


def _tree_tables(trees, n):
    """EAGLE's tree tables: a node's first child and its next sibling."""
    next_token = [[-1] * n for _ in trees]
    next_sibling = [[-1] * n for _ in trees]
    for r, parents in enumerate(trees):
        last_child = {}
        for i in range(1, n):
            p = parents[i]
            if p in last_child:
                next_sibling[r][last_child[p]] = i
            else:
                next_token[r][p] = i
            last_child[p] = i
    as_tensor = lambda rows: torch.tensor(rows, device=_DEVICE, dtype=torch.int32)
    return as_tensor(next_token), as_tensor(next_sibling)


def _root_path(parents, node):
    path = [node]
    while parents[path[0]] >= 0:
        path.insert(0, parents[path[0]])
    return path


@pytest.mark.parametrize("n", [6, SCHEDULE_MAX_NODES])
@pytest.mark.parametrize("topk", [1, 2, 3, 4])
def test_schedule_walks_every_tree(n, topk):
    rng = random.Random(1000 * n + topk)
    batch = 16
    for trial in range(12):
        trees = _random_parents(rng, batch, n, topk, ("any", "deep", "wide")[trial % 3])
        next_token, next_sibling = _tree_tables(trees, n)
        # two more rows than the tree tables cover: padding rows are chains
        words = (
            KdaTreeSchedule(batch + 2, n, _DEVICE)
            .fill(next_token, next_sibling, batch + 2, topk)
            .cpu()
            .tolist()
        )
        for r in range(batch + 2):
            parents = trees[r] if r < batch else [i - 1 for i in range(n)]
            nodes, parent_word, flags = (w & 0xFFFFFFFF for w in words[r])
            children = [parents.count(i) for i in range(n)]
            state, saved, seen = -1, None, []
            for s in range(n):
                node = (nodes >> (4 * s)) & 15
                restore = (flags >> s) & 1
                save = (flags >> (8 + s)) & 1
                peek = (flags >> (16 + s)) & 1
                if restore:
                    # the kernel only emits a restore at these steps
                    assert saved is not None and 3 <= s <= n - 2
                    state = saved
                assert state == parents[node], (parents, s)
                seen.append(node)
                if peek:
                    # a leaf with a sibling still to come leaves the state alone
                    assert children[node] == 0 and 1 <= s <= n - 2 and not save
                else:
                    state = node
                if save:
                    assert s <= n - 5
                    saved = state
            assert seen[0] == 0 and sorted(seen) == list(range(n))
            assert [(parent_word >> (4 * i)) & 15 for i in range(n)] == [
                p if p >= 0 else 15 for p in parents
            ]


# (draft tokens, topk, requests, state dtype, V tile)
_TREE_KERNEL_CASES = [
    (6, 2, 8, torch.bfloat16, None),
    (6, 2, 3, torch.float32, None),
    (6, 1, 8, torch.bfloat16, None),
    (6, 3, 9, torch.float32, None),
    (8, 3, 6, torch.bfloat16, None),
    (6, 2, 2, torch.bfloat16, 32),
]


@pytest.mark.skipif(not _is_gfx950(), reason="gfx950 FlyDSL kernel")
@pytest.mark.parametrize("case", _TREE_KERNEL_CASES)
def test_gfx950_tree_kernel_matches_chain_kernel_on_root_paths(case):
    assert kda_verify_gfx950_available()
    T, topk, B, state_dtype, block_v = case
    H = HV = 16
    K = V = 128
    W = 4
    dim = 2 * H * K + HV * V
    L = 16
    gen = torch.Generator(device=_DEVICE).manual_seed(T * 100 + topk * 10 + B)
    rng = random.Random(T * 100 + topk * 10 + B)

    def rnd(*shape, dtype=torch.bfloat16, scale=1.0):
        x = torch.randn(*shape, device=_DEVICE, generator=gen)
        return (x * scale).to(dtype)

    conv_weight = rnd(dim, W, dtype=torch.float32, scale=0.3)
    A_log = rnd(HV, dtype=torch.float32, scale=0.5)
    dt_bias = rnd(HV * K, dtype=torch.float32, scale=0.5)

    def rings(lines):
        zeros = lambda *shape, dtype: torch.zeros(*shape, device=_DEVICE, dtype=dtype)
        return [
            zeros(lines, HV, L, V, dtype=torch.bfloat16),
            zeros(lines, H, L, K, dtype=torch.bfloat16),
            zeros(lines, HV, L, K, dtype=torch.float32),
            zeros(lines, HV, L, dtype=torch.float32),
        ]

    def run(mixed, a, b, cache_idx, windows, lines, ring, schedule=None):
        return kda_verify_gfx950(
            mixed_qkv=mixed,
            conv_weight=conv_weight,
            conv_state=conv_pool.transpose(-1, -2),
            conv_state_indices=cache_idx,
            intermediate_conv_window=windows.transpose(-1, -2),
            intermediate_state_indices=lines,
            a2=a,
            b2=b,
            A_log=A_log,
            dt_bias=dt_bias,
            ssm_states=ssm,
            cache_indices=cache_idx,
            scale=K**-0.5,
            T=T,
            num_q_heads=H,
            num_v_heads=HV,
            lower_bound=-5.0,
            replayssm_rawv=ring[0],
            replayssm_rawk=ring[1],
            replayssm_g=ring[2],
            replayssm_beta=ring[3],
            ring_indices=lines,
            block_v=block_v,
            tree_schedule=schedule,
        )

    slots = B + 2
    mixed = rnd(B * T, dim, scale=0.5)
    a = rnd(B * T, HV * K, scale=0.5)
    b = rnd(B * T, HV)
    conv_pool = rnd(slots, W - 1, dim)
    ssm = rnd(slots, HV, V, K, dtype=state_dtype, scale=0.2)
    cache_idx = torch.arange(1, B + 1, device=_DEVICE, dtype=torch.int32)

    trees = _random_parents(rng, B, T, topk)
    next_token, next_sibling = _tree_tables(trees, T)
    schedule = KdaTreeSchedule(B, T, _DEVICE).fill(next_token, next_sibling, B, topk)
    windows = torch.zeros(slots, T, W - 1, dim, device=_DEVICE, dtype=torch.bfloat16)
    ring = rings(slots)
    out = run(mixed, a, b, cache_idx, windows, cache_idx, ring, schedule)
    assert out is not None

    # Reference: one chain per node. Its tokens are the node's root path, then the
    # node repeated; the node is the chain's token at its depth.
    paths = [(r, i, _root_path(trees[r], i)) for r in range(B) for i in range(T)]
    rows = torch.tensor(
        [r * T + (path + [i] * T)[t] for r, i, path in paths for t in range(T)],
        device=_DEVICE,
    )
    ref_cache = torch.tensor(
        [r + 1 for r, _, _ in paths], device=_DEVICE, dtype=torch.int32
    )
    ref_lines = torch.arange(len(paths), device=_DEVICE, dtype=torch.int32)
    ref_windows = torch.zeros(
        len(paths), T, W - 1, dim, device=_DEVICE, dtype=torch.bfloat16
    )
    ref_ring = rings(len(paths))
    ref = run(
        mixed[rows].contiguous(),
        a[rows].contiguous(),
        b[rows].contiguous(),
        ref_cache,
        ref_windows,
        ref_lines,
        ref_ring,
    )
    torch.cuda.synchronize()

    assert torch.isfinite(out.float()).all()
    for line, (r, i, path) in enumerate(paths):
        depth = len(path) - 1
        assert torch.equal(out[r * T + i], ref[line * T + depth]), (r, i, path)
        for mine, theirs in zip(ring, ref_ring):
            assert torch.equal(mine[r + 1, :, i], theirs[line, :, depth]), (r, i)
        assert torch.equal(windows[r + 1, i], ref_windows[line, depth]), (r, i)


# (layers, requests, draft tokens, ring length, state dtype)
_FOLD_PATH_CASES = [
    (3, 9, 6, 8, torch.bfloat16),
    (2, 5, 8, 8, torch.float32),
    (1, 1, 6, 16, torch.bfloat16),
]


@pytest.mark.parametrize("case", _FOLD_PATH_CASES)
@pytest.mark.parametrize("track", [False, True])
def test_fold_along_accepted_path_matches_chain_fold(case, track):
    layers, B, T, L, state_dtype = case
    H = HV = 4
    K = V = 64
    # state slots, then a track slot of its own for every request
    state_slots = B + 3
    slots = state_slots + B
    gen = torch.Generator(device=_DEVICE).manual_seed(layers * 100 + B)
    rng = random.Random(layers * 100 + B)
    randn = lambda *shape: torch.randn(*shape, device=_DEVICE, generator=gen)
    rand = lambda *shape: torch.rand(*shape, device=_DEVICE, generator=gen)

    h0 = (randn(layers, slots, HV, V, K) * 0.2).to(state_dtype)
    rawv = randn(layers, slots, HV, L, V).to(torch.bfloat16)
    rawk = randn(layers, slots, H, L, K).to(torch.bfloat16)
    gk = -rand(layers, slots, HV, L, K)
    beta = rand(layers, slots, HV, L)
    state_idx = torch.randperm(state_slots, device=_DEVICE)[:B].to(torch.int32)
    if B > 1:
        state_idx[-1] = -1  # a padding row
    lens = [rng.randint(0 if B > 1 else 2, T) for _ in range(B)]
    accept_lens = torch.tensor(lens, device=_DEVICE, dtype=torch.int32)
    # an accepted path: the root, then ascending nodes
    paths = [
        ([0] + sorted(rng.sample(range(1, T), max(n - 1, 0))) + [-1] * T)[:T]
        for n in lens
    ]
    accept_index = torch.tensor(
        [[b * T + node if node >= 0 else -1 for node in paths[b]] for b in range(B)],
        device=_DEVICE,
        dtype=torch.int64,
    )
    track_idx = torch.tensor(
        [state_slots + b if b % 2 else -1 for b in range(B)],
        device=_DEVICE,
        dtype=torch.int32,
    )
    # the node whose state the track slot snapshots, -1 for none
    track_node = torch.tensor(
        [
            paths[b][rng.randrange(lens[b])] if lens[b] and b % 2 else -1
            for b in range(B)
        ],
        device=_DEVICE,
        dtype=torch.int64,
    )

    def fold(state, rings, steps, **path):
        commit_kda_replayssm_spec_all_layers(
            state,
            *rings,
            state_idx,
            accept_lens,
            L,
            H,
            track_idx if track else None,
            steps if track else None,
            null_block_id=-1,
            **path,
        )

    # tree: the ring keeps node i at step i, the fold follows the path
    tree_state = h0.clone()
    fold(
        tree_state,
        (rawv, rawk, gk, beta),
        track_node,
        accept_index=accept_index,
        draft_token_num=T,
    )

    # chain: the same tokens moved to steps 0.., folded as a chain
    chain_rings = [x.clone() for x in (rawv, rawk, gk, beta)]
    track_step = track_node.clone()
    for b in range(B):
        slot = int(state_idx[b])
        if slot < 0:
            continue
        for t in range(lens[b]):
            node = paths[b][t]
            for moved, ring in zip(chain_rings, (rawv, rawk, gk, beta)):
                moved[:, slot, :, t] = ring[:, slot, :, node]
            if int(track_node[b]) == node:
                track_step[b] = t
    chain_state = h0.clone()
    fold(chain_state, chain_rings, track_step)
    torch.cuda.synchronize()

    assert torch.equal(tree_state, chain_state)
    assert not torch.equal(tree_state, h0)
