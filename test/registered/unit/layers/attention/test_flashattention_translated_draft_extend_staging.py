import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="extra-a", runner_config="1-gpu-small-amd")


def _page_runner_ids(req_to_token, page_size, full_v2p, swa_v2p):
    """A unified `RunnerIds` over page tables: a virtual token id maps to its
    page's physical page, and an unbound page (-1) to the sink."""

    def through(v2p):
        def write(ids):
            pages = v2p[ids // page_size].clamp(min=0).to(ids.dtype)
            return pages * page_size + ids % page_size

        return write

    runner_ids = RunnerIds.__new__(RunnerIds)
    runner_ids._role_sub_pools = {}
    runner_ids.req_to_token = req_to_token
    runner_ids.page_size = page_size
    runner_ids.device = req_to_token.device
    runner_ids.is_translating = True
    runner_ids.defer_read_translate = False
    runner_ids._rows = torch.arange(req_to_token.shape[0], device=req_to_token.device)
    runner_ids._spaces = {
        IdSpaceKind.FULL: IdSpace(
            key="full", write=through(full_v2p), read_v2p=full_v2p
        )
    }
    if swa_v2p is not None:
        runner_ids._spaces[IdSpaceKind.SLIDING_WINDOW] = IdSpace(
            key="swa", write=through(swa_v2p), read_v2p=swa_v2p
        )
    return runner_ids


@unittest.skipUnless(torch.cuda.is_available(), "the table kernels run on CUDA")
class TestTranslatedDraftExtendStaging(CustomTestCase):
    """A translating backend stages its draft-extend tables once per draft
    cycle, from the cycle's plan, instead of rebuilding them before every
    step's replay. The staged tables must be exactly what the per-step
    rebuild produced: lengths, prefix sums, physical page tables and the
    sliding-window write ids."""

    BS, RAW_BS, WIDTH, PAGES = 4, 3, 3, 6

    def _setup(self, ps, use_swa):
        device = "cuda"
        rows, pages = 5, self.PAGES
        req_to_token = torch.zeros((rows, pages * ps), dtype=torch.int64, device=device)
        for row in range(1, rows):
            req_to_token[row] = torch.arange(
                row * pages * ps, (row + 1) * pages * ps, device=device
            )
        num_virtual_pages = rows * pages
        full = torch.arange(num_virtual_pages, device=device, dtype=torch.int32)
        full = full.flip(0).contiguous()
        full[0] = 0
        swa = None
        if use_swa:
            swa = torch.arange(num_virtual_pages, device=device, dtype=torch.int32)
            swa[pages + 1] = -1  # an unbound sliding-window page reads the sink
        runner_ids = _page_runner_ids(req_to_token, ps, full, swa)
        # Request 0 is the padded lane's sink row.
        req_pool_indices = torch.tensor([2, 4, 1, 0], device=device)
        # Every live lane holds its whole window; lane 3 is the padded one.
        seq_lens = torch.tensor([ps + 3, 2 * ps + 3, 4, 1], device=device)
        extend = torch.full((self.BS,), self.WIDTH, dtype=torch.int32, device=device)
        window = torch.cat(
            [
                req_to_token[int(r), int(n) - self.WIDTH : int(n)]
                for r, n in zip(
                    req_pool_indices[: self.RAW_BS], seq_lens[: self.RAW_BS]
                )
            ]
        )
        return runner_ids, req_pool_indices, seq_lens, extend, window, full, swa

    def _plan(self, runner_ids, req_pool_indices, seq_lens, window):
        return IterationIds(
            source=runner_ids,
            req_pool_indices=req_pool_indices[: self.RAW_BS],
            seq_lens=seq_lens[: self.RAW_BS],
            seq_lens_cpu=None,
            write_virtual=window,
        )

    def _backend(self, runner_ids, ps, use_swa):
        device = "cuda"
        b = FlashAttentionBackend.__new__(FlashAttentionBackend)
        b.topk = 1
        b.page_size = ps
        b.max_kv_len = self.PAGES * ps
        b.needs_cpu_seq_lens = False
        b.use_sliding_window_kv_pool = use_swa
        b.req_to_token = runner_ids.req_to_token
        b.runner_ids = runner_ids
        b.draft_extend_metadata = {
            "cache_seqlens": torch.full(
                (self.BS,), -9, dtype=torch.int32, device=device
            ),
            # The prefix sums' leading zero is never rewritten, as allocated.
            "cu_seqlens_q": torch.zeros(self.BS + 1, dtype=torch.int32, device=device),
            "cu_seqlens_k": torch.zeros(self.BS + 1, dtype=torch.int32, device=device),
            "page_table": torch.full(
                (self.BS, self.PAGES), -99, dtype=torch.int32, device=device
            ),
            "strided_indices": torch.arange(0, self.PAGES * ps, ps, device=device),
        }
        if use_swa:
            b.draft_extend_metadata["swa_page_table"] = torch.full(
                (self.BS, self.PAGES), -99, dtype=torch.int32, device=device
            )
            b.cuda_graph_swa_out_cache_loc = torch.full(
                (self.BS * self.WIDTH + 2,), -99, dtype=torch.int64, device=device
            )
        b._bind_metadata_buffers(
            self.BS,
            self.BS * self.WIDTH,
            None,
            ForwardMode.DRAFT_EXTEND_V2,
            SimpleNamespace(num_tokens_per_req=self.WIDTH),
            torch.device(device),
        )
        return b

    def _staging_batch(self, plan, req_pool_indices, seq_lens, extend, window):
        """What the runner's `_stage_metadata` hands a staging backend."""
        out_cache_loc = torch.zeros(
            self.BS * self.WIDTH, dtype=torch.int64, device="cuda"
        )
        out_cache_loc[: window.numel()] = window
        return SimpleNamespace(
            batch_size=self.BS,
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            ragged_verify_layout=None,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            extend_seq_lens=extend,
            out_cache_loc=out_cache_loc,
            mamba_track_indices=None,
            out_cache_loc_virtual=window,
            iteration_ids=plan,
            iteration_cols=None,
        )

    def _expected(self, runner_ids, req_pool_indices, seq_lens, window, full, swa, ps):
        lengths = seq_lens.cpu().int()
        expected = {
            "cache_seqlens": lengths,
            "cu_seqlens_k": torch.cat(
                (torch.zeros(1, dtype=torch.int32), lengths.cumsum(0).int())
            ),
            "cu_seqlens_q": torch.arange(
                0, (self.BS + 1) * self.WIDTH, self.WIDTH, dtype=torch.int32
            ),
        }
        tokens = runner_ids.req_to_token.cpu()
        for name, mapping in (("page_table", full), ("swa_page_table", swa)):
            if mapping is None:
                continue
            table = torch.zeros((self.BS, self.PAGES), dtype=torch.int32)
            for lane in range(self.RAW_BS):
                row = int(req_pool_indices[lane])
                live = (int(lengths[lane]) + ps - 1) // ps
                for page in range(min(self.PAGES, live)):
                    virtual = int(tokens[row, page * ps]) // ps
                    table[lane, page] = max(0, int(mapping.cpu()[virtual]))
            expected[name] = table
        if swa is not None:
            writes = torch.zeros(self.BS * self.WIDTH, dtype=torch.int64)
            writes[: window.numel()] = (
                runner_ids.space(IdSpaceKind.SLIDING_WINDOW).write(window).cpu()
            )
            expected["swa_out_cache_loc"] = writes
        return expected

    def _tables(self, backend):
        metadata = backend.draft_extend_metadata[self.BS]
        tables = {
            "cache_seqlens": metadata.cache_seqlens_int32,
            "cu_seqlens_k": metadata.cu_seqlens_k,
            "cu_seqlens_q": metadata.cu_seqlens_q,
            "page_table": metadata.page_table,
        }
        if backend.use_sliding_window_kv_pool:
            tables["swa_page_table"] = metadata.swa_page_table
            tables["swa_out_cache_loc"] = metadata.swa_out_cache_loc
        return {name: t.cpu() for name, t in tables.items()}

    def _assert_tables(self, actual, expected):
        for name, want in expected.items():
            got = actual[name]
            if name.endswith("page_table"):
                # Columns past a lane's live pages are never read.
                torch.testing.assert_close(
                    got[: self.RAW_BS], want[: self.RAW_BS], rtol=0, atol=0, msg=name
                )
            else:
                torch.testing.assert_close(got, want, rtol=0, atol=0, msg=name)

    def test_staging_matches_the_per_step_rebuild(self):
        for ps in (1, 128):
            for use_swa in (False, True):
                with self.subTest(page_size=ps, use_swa=use_swa):
                    runner_ids, rpi, lens, extend, window, full, swa = self._setup(
                        ps, use_swa
                    )
                    expected = self._expected(
                        runner_ids, rpi, lens, window, full, swa, ps
                    )

                    staged = self._backend(runner_ids, ps, use_swa)
                    self.assertTrue(staged.supports_draft_extend_metadata_staging)
                    self.assertFalse(staged.draft_extend_metadata_captured_in_graph())
                    plan = self._plan(runner_ids, rpi, lens, window)
                    staged.stage_draft_extend_metadata(
                        self._staging_batch(plan, rpi, lens, extend, window)
                    )
                    torch.cuda.synchronize()
                    self._assert_tables(self._tables(staged), expected)

                    # The rebuild each step's replay used to run, on its own plan.
                    rebuilt = self._backend(runner_ids, ps, use_swa)
                    replay_view = self._staging_batch(
                        self._plan(runner_ids, rpi, lens, window),
                        rpi,
                        lens,
                        extend,
                        window,
                    )
                    replay_view.seq_lens_cpu = None
                    replay_view.encoder_lens = None
                    replay_view.spec_info = SimpleNamespace(
                        extend_seq_lens_tensor=extend,
                        extend_seq_lens_cpu=None,
                        num_tokens_per_req=self.WIDTH,
                    )
                    rebuilt._init_full_cg_decode_metadata(replay_view, in_capture=False)
                    torch.cuda.synchronize()
                    self._assert_tables(self._tables(rebuilt), expected)

    def test_captured_steps_read_each_cycles_staging(self):
        """A captured step reads the staged buffers in place; its in-graph hook
        records nothing, so a replay sees whatever the cycle staged, including
        after compaction moves pages."""
        ps, use_swa = 128, True
        runner_ids, rpi, lens, extend, window, full, swa = self._setup(ps, use_swa)
        backend = self._backend(runner_ids, ps, use_swa)
        metadata = backend.draft_extend_metadata[self.BS]
        reads = {
            name: torch.zeros_like(t)
            for name, t in (
                ("page_table", metadata.page_table),
                ("swa_page_table", metadata.swa_page_table),
                ("cache_seqlens", metadata.cache_seqlens_int32),
                ("swa_out_cache_loc", metadata.swa_out_cache_loc),
            )
        }
        sources = {
            "page_table": metadata.page_table,
            "swa_page_table": metadata.swa_page_table,
            "cache_seqlens": metadata.cache_seqlens_int32,
            "swa_out_cache_loc": metadata.swa_out_cache_loc,
        }
        capture_view = SimpleNamespace(
            forward_mode=ForwardMode.DRAFT_EXTEND_V2, batch_size=self.BS
        )

        def step():
            backend.init_forward_metadata_in_graph(capture_view)
            for name, out in reads.items():
                out.copy_(sources[name])

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            step()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            step()
        for cycle in range(3):
            if cycle == 1:
                # Compaction moves pages; the window's sliding-window page binds.
                full[: self.PAGES * 5] = torch.roll(full[: self.PAGES * 5], 3)
                swa[self.PAGES + 1] = 17
            elif cycle == 2:
                # A shorter batch: the padded lane grows, a live one shrinks.
                lens[1] = ps + 1
                window = torch.cat(
                    [
                        runner_ids.req_to_token[int(r), int(n) - self.WIDTH : int(n)]
                        for r, n in zip(rpi[: self.RAW_BS], lens[: self.RAW_BS])
                    ]
                )
            plan = self._plan(runner_ids, rpi, lens, window)
            backend.stage_draft_extend_metadata(
                self._staging_batch(plan, rpi, lens, extend, window)
            )
            graph.replay()
            torch.cuda.synchronize()
            expected = self._expected(runner_ids, rpi, lens, window, full, swa, ps)
            got = {name: out.cpu() for name, out in reads.items()}
            for name in ("page_table", "swa_page_table"):
                torch.testing.assert_close(
                    got[name][: self.RAW_BS],
                    expected[name][: self.RAW_BS],
                    rtol=0,
                    atol=0,
                )
            torch.testing.assert_close(
                got["cache_seqlens"], expected["cache_seqlens"], rtol=0, atol=0
            )
            torch.testing.assert_close(
                got["swa_out_cache_loc"], expected["swa_out_cache_loc"], rtol=0, atol=0
            )


if __name__ == "__main__":
    unittest.main()
