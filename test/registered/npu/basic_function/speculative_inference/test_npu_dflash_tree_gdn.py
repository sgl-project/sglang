# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")


@unittest.skipUnless(
    hasattr(torch, "npu") and torch.npu.is_available(), "requires Ascend"
)
class TestDFlashTreeGDN(CustomTestCase):
    def test_sparse_replay_all_endpoints(self):
        from sglang.srt.hardware_backend.npu.attention import ascend_gdn_tree as tree

        if not tree.is_npu_arch35():
            self.skipTest("Sparse tree replay requires Ascend architecture 35")
        for n in (8, 9, 16):
            with self.subTest(n=n):
                self._check_sparse_replay(tree, n)

    def _check_sparse_replay(self, tree, n):
        torch.manual_seed(53)
        branch = [0, 1, 2, 1, 4, 0, 6, 3, 8, 9, 3, 11, 10, 0, 12]
        parents = [branch[: n - 1], list(range(n - 1)), [0] * (n - 1)]
        heads = [[-1] * n for _ in parents]
        paths = []
        for row, links in enumerate(parents):
            paths.append([[0]])
            for child, parent in enumerate(links, 1):
                heads[row][parent] = child
                paths[row].append(paths[row][parent] + [child])

        def ids(x):
            return torch.tensor(x, dtype=torch.int32, device="npu")

        def rand(*shape):
            return torch.randn(*shape).bfloat16().to("npu")

        work, track = ids([3, 1, 5]), ids([4, 2, 0])
        before = rand(6, 48, 128, 128)
        dense = rand(4, n, 48, 128, 128)
        sparse = torch.empty_like(dense)
        prefix = before.clone()
        args = [
            F.normalize(rand(3 * n, 16, 128).float(), dim=-1).bfloat16()
            for _ in range(2)
        ]
        args.extend(
            [
                rand(3 * n, 48, 128),
                -torch.rand(3 * n, 48, device="npu"),
                torch.rand(3 * n, 48, device="npu"),
                prefix,
            ]
        )
        meta = (work, ids(parents), ids([n - 1] * 3), 3 * n)
        expected = tree.tree_recurrent(*args, dense, *meta)
        children = ids(heads)
        actual = tree.tree_recurrent(*args, sparse, *meta, first_child=children)
        self.assertTrue(torch.equal(actual.cpu(), expected.cpu()))
        cache = SimpleNamespace(
            temporal=prefix.unsqueeze(0),
            intermediate_ssm=sparse.unsqueeze(0),
            conv=[rand(1, 6, n + 2, 128)],
            intermediate_conv_window=[rand(1, 4, n, 128, 3)],
        )
        for node in range(n):
            prefix.copy_(before)
            selected = [p[node] for p in paths]
            last = ids([len(p) - 1 for p in selected])
            path = ids([p + [0] * (n - len(p)) for p in selected]).long()
            tree.commit_sparse_tree(cache, work, track, path, children, last, last - 1)
            result = before.cpu()
            for row, sequence in enumerate(selected):
                result[[3, 1, 5][row]] = dense[row, node].cpu()
                if len(sequence) > 1:
                    result[[4, 2, 0][row]] = dense[row, sequence[-2]].cpu()
            self.assertTrue(torch.equal(prefix.cpu(), result), node)

    def test_bf16_wide_tiles_match_original(self):
        from sglang.srt.hardware_backend.npu.attention import ascend_gdn_tree as tree

        if not tree.is_npu_arch35():
            self.skipTest("Wide GDN tiles require Ascend architecture 35")

        torch.manual_seed(123)
        for rows in (1, 4):
            with self.subTest(rows=rows):
                n = 9
                tokens = rows * n
                parents = torch.tensor(
                    [[0, 1, 2, 1, 4, 0, 6, 3]] * rows, dtype=torch.int32, device="npu"
                )
                counts = torch.full((rows,), n - 1, dtype=torch.int32, device="npu")
                if rows > 1:
                    counts[-1] = 0
                    counts[-2] = 2
                slots = torch.arange(rows, dtype=torch.int32, device="npu")
                q, k = [
                    F.normalize(torch.randn(tokens, 16, 128), dim=-1)
                    .bfloat16()
                    .to("npu")
                    for _ in range(2)
                ]
                v = torch.randn(tokens, 48, 128).bfloat16().to("npu")
                g = -torch.rand(tokens, 48).to("npu")
                beta = torch.rand(tokens, 48).to("npu")
                prefix = torch.randn(rows, 48, 128, 128).bfloat16().to("npu")
                states = prefix.new_full((rows, n, 48, 128, 128), 7)
                args = (
                    q,
                    k,
                    v,
                    g,
                    beta,
                    prefix,
                    states,
                    slots,
                    parents,
                    counts,
                    tokens,
                )
                with patch.object(tree, "is_npu_arch35", return_value=False):
                    expected = tree.tree_recurrent(*args).cpu()
                    snapshots = states.cpu()
                states.fill_(7)
                actual = tree.tree_recurrent(*args)
                torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
                torch.testing.assert_close(states.cpu(), snapshots, atol=0, rtol=0)

    def test_bf16_conv_tiles_match_original(self):
        from sglang.srt.hardware_backend.npu.attention import ascend_gdn_tree as tree

        if not tree.is_npu_arch35():
            self.skipTest("Wide tree convolution requires Ascend architecture 35")

        torch.manual_seed(123)
        channels, rows, n = 10240, 4, 9
        parents = torch.tensor(
            [[0, 1, 0, 3, 4, 1, 6, 5]] * rows, dtype=torch.int32, device="npu"
        )
        counts = torch.tensor([8, 4, 0, 8], dtype=torch.int32, device="npu")
        slots = torch.tensor([1, 3, 0, -1], dtype=torch.int32, device="npu")
        x = torch.randn(rows * n, channels).bfloat16().to("npu")
        weight = torch.randn(4, channels).bfloat16().to("npu")
        conv = torch.randn(rows, 7, channels).bfloat16().to("npu")
        windows = x.new_full((rows, n, channels, 3), 7)
        args = (x, weight, None, conv, windows, slots, parents, counts)
        with patch.object(tree, "is_npu_arch35", return_value=False):
            expected = tree.tree_conv(*args).cpu()
            snapshots = windows.cpu()
        windows.fill_(7)
        actual = tree.tree_conv(*args)
        torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
        torch.testing.assert_close(windows.cpu(), snapshots, atol=0, rtol=0)
        windows.fill_(7)
        raw = tree.tree_conv(*args, raw=True)
        torch.testing.assert_close(raw.cpu(), expected, atol=0, rtol=0)
        saved = windows.cpu().view(rows, n, 3, channels)
        torch.testing.assert_close(saved[:, :, 0], snapshots[..., -1], atol=0, rtol=0)
        self.assertTrue((saved[:, :, 1:] == 7).all())
        sizes = (2048, 2048, 6144)
        parts = tree.tree_conv(*args, raw=True, split=sizes)
        for part, reference in zip(parts, expected.split(sizes, dim=-1)):
            self.assertTrue(part.is_contiguous())
            torch.testing.assert_close(part.cpu(), reference, atol=0, rtol=0)
        with patch.object(tree, "is_npu_arch35", return_value=False):
            fallback = tree.tree_conv(*args, raw=True, split=sizes)
        self.assertTrue(torch.equal(torch.cat(fallback, dim=-1).cpu(), expected))

    def test_raw_windows_checkpoint_and_slot_reuse(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_gdn_tree import (
            commit_tree_windows,
        )
        from sglang.srt.speculative.dflash_tree_commit import compact_tree

        c, n = 513, 6

        def tensor(values):
            return torch.tensor(values, dtype=torch.int64, device="npu")

        path = tensor([[0, 2, 4, 5, 0, 0], [0, 3, 0, 0, 0, 0], [0] * n])
        work, track = tensor([3, 1, 5]), tensor([4, 2, 0])
        last, checkpoint = tensor([3, 1, 0]), tensor([1, 0, -1])
        raw = torch.randn(2, 4, n, c, 3).bfloat16()
        original = torch.randn(2, 6, 8, c).bfloat16()
        windows = raw.to("npu")
        conv = original.to("npu")
        expected = original.clone()
        for row, slot, dest, nodes in (
            (0, 3, 3, [0, 2, 4, 5]),
            (0, 3, 4, [0, 2]),
            (1, 1, 1, [0, 3]),
            (1, 1, 2, [0]),
            (2, 5, 5, [0]),
        ):
            taps = raw.view(2, 4, n, 3, c)[:, row, nodes, 0]
            expected[:, dest, -3:] = torch.cat((original[:, slot, -3:], taps), dim=1)[
                :, -3:
            ]
        for slots, steps in ((track, checkpoint), (work, last)):
            commit_tree_windows(conv, windows, slots, steps, raw_path=(path, work))
        self.assertTrue(torch.equal(conv.cpu(), expected))
        conv.copy_(original)
        cache = SimpleNamespace(
            intermediate_ssm=conv.new_zeros((2, 4, n, 2, 8, 8)),
            temporal=conv.new_zeros((2, 6, 2, 8, 8)),
            intermediate_conv_window=[windows],
            conv=[conv],
        )
        kv = conv.new_zeros((2, 3, n, 1, 32))
        pool = SimpleNamespace(k_buffer=kv, v_buffer=kv.clone())
        locations = torch.arange(3 * n, device="npu").view(3, n)
        self.assertTrue(
            compact_tree(
                pool,
                locations,
                conv.new_zeros((3 * n, 32)),
                path,
                (last + 1).int(),
                (cache, work, track, checkpoint),
                raw_windows=True,
            )
        )
        self.assertTrue(torch.equal(conv.cpu(), expected))

    def test_branch_snapshots_and_padded_replay(self):
        from sglang.srt.hardware_backend.npu.attention import (
            ascend_hybrid_linear_attn_backend as hybrid,
        )
        from sglang.srt.hardware_backend.npu.attention.ascend_gdn_tree import (
            tree_conv,
            tree_recurrent,
        )
        from sglang.srt.speculative.dflash_tree_commit import TreeCommit

        torch.manual_seed(42)
        rows, n, history, channels = 3, 5, 3, 65
        nk, nv, dk, dv = 2, 4, 128, 128
        tokens = rows * n
        parents = torch.tensor(
            [[0, 0, 1, 2], [0, 1, 2, 3], [-9] * 4], dtype=torch.int32, device="npu"
        )
        counts = torch.tensor([4, 4, 0], dtype=torch.int32, device="npu")
        slots = torch.tensor([3, 1, 0], dtype=torch.int32, device="npu")

        def rand(*shape):
            return torch.randn(*shape).to("npu")

        conv = rand(2, 5, history + n - 1, channels)
        windows = rand(2, rows, n, channels, history)
        prefix = rand(5, nv, dv, dk)
        states = rand(rows, n, nv, dv, dk)
        original = [t.cpu() for t in (conv, prefix, windows, states)]
        x = rand(tokens, channels)
        weight = rand(history + 1, channels)
        bias = rand(channels)
        q = F.normalize(rand(tokens, nk, dk), dim=-1)
        k = F.normalize(rand(tokens, nk, dk), dim=-1)
        v = rand(tokens, nv, dv)
        g = -rand(tokens, nv).abs()
        beta = rand(tokens, nv).sigmoid()

        def verify():
            y = tree_conv(x, weight, bias, conv[1], windows[1], slots, parents, counts)
            z = tree_recurrent(
                q, k, v, g, beta, prefix, states, slots, parents, counts, tokens + 2
            )
            return y, z

        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            verify()
        torch.npu.current_stream().wait_stream(stream)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            y, z = verify()

        # Reuse captured pointers with changed ancestry and a shorter second tree.
        parents[0].copy_(torch.tensor([0, 0, 2, 1], device="npu"))
        counts[1] = 2
        windows.copy_(original[2])
        states.copy_(original[3])
        graph.replay()
        expected_y = torch.zeros_like(y, device="cpu")
        expected_z = torch.zeros_like(z, device="cpu")
        expected_windows = original[2].clone()
        expected_states = original[3].clone()
        for row, slot in enumerate([3, 1]):
            for node in range(int(counts[row]) + 1):
                t = row * n + node
                if node:
                    parent = int(parents[row, node - 1])
                    prev = expected_windows[1, row, parent].T
                    state = expected_states[row, parent]
                else:
                    prev = original[0][1, slot, -history:]
                    state = original[1][slot]
                taps = torch.cat([prev, x[t : t + 1].cpu()])
                expected_y[t] = F.silu((taps * weight.cpu()).sum(0) + bias.cpu())
                expected_windows[1, row, node] = taps[1:].T
                key = k[t].cpu().repeat_interleave(nv // nk, dim=0)
                query = q[t].cpu().repeat_interleave(nv // nk, dim=0)
                state = state * g[t].cpu().exp()[:, None, None]
                residual = v[t].cpu() - (state @ key[..., None]).squeeze(-1)
                state += (residual * beta[t].cpu()[:, None])[..., None] * key[:, None]
                expected_states[row, node] = state
                expected_z[t] = (state @ query[..., None]).squeeze(-1) / dk**0.5

        for actual, expected in (
            (conv, original[0]),
            (prefix, original[1]),
            (windows, expected_windows),
            (states, expected_states),
            (y, expected_y),
            (z, expected_z),
        ):
            torch.testing.assert_close(actual.cpu(), expected, atol=2e-5, rtol=2e-5)

        # Commit a non-contiguous branch, a root-only acceptance, and a distinct
        # checkpoint ancestor. Negative steps and padded rows must leave slots intact.
        # The backend stores raw taps for the committed path, while the full
        # windows above provide an independent reference for each endpoint.
        tree_conv(
            x, weight, bias, conv[1], windows[1], slots, parents, counts, raw=True
        )
        cache = SimpleNamespace(
            conv=[conv[1:]],
            intermediate_conv_window=[windows[1:]],
            temporal=prefix.unsqueeze(0),
            intermediate_ssm=states.unsqueeze(0),
        )
        pool = SimpleNamespace(get_speculative_mamba2_params_all_layers=lambda: cache)
        backend = SimpleNamespace(linear_attn_backend=SimpleNamespace(state_pool=pool))
        track = torch.tensor([4, 2], device="npu")
        # After replay the first path is 0 -> 1 -> 4. Its last step is 2,
        # not the physical node ID 4. The second request accepts only its root.
        path = torch.tensor([[0, 1, 4, 0, 0], [0] * n], device="npu")
        kv = conv.new_zeros((1, 2, n, 1, 32))
        commit = TreeCommit(
            path=path,
            children=torch.tensor(
                [[2, 4, 3, -1, -1], [1, 2, -1, -1, -1]], dtype=torch.int32, device="npu"
            ),
            locations=torch.arange(2 * n, device="npu").view(2, n),
            hidden=conv.new_zeros((2 * n, 32)),
            lengths=torch.tensor([3, 1], dtype=torch.int32, device="npu"),
            kv_pool=SimpleNamespace(k_buffer=kv, v_buffer=kv.clone()),
            fuse=True,
        )
        hybrid.AscendHybridLinearAttnBackend.update_mamba_state_after_mtp_verify(
            backend,
            last_correct_step_indices=commit.lengths.long() - 1,
            mamba_track_indices=track,
            mamba_steps_to_track=torch.tensor([1, -1], device="npu"),
            model=None,
            state_slots=SimpleNamespace(working=slots[:2], track=track),
            tree_commit=commit,
        )
        expected_prefix = original[1].clone()
        expected = original[0].clone()
        for slot, row, node in ((3, 0, 4), (1, 1, 0), (4, 0, 1)):
            expected_prefix[slot] = expected_states[row, node]
            expected[1, slot, -history:] = expected_windows[1, row, node].T
        torch.testing.assert_close(conv.cpu(), expected)
        torch.testing.assert_close(prefix.cpu(), expected_prefix, atol=2e-5, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
