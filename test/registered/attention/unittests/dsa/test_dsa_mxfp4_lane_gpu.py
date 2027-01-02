"""GPU (gfx950): the GLM-5.3 MXFP4 attention lane on a real pool.

Rows are written into a DSA ``MLATokenToKVPool`` holding uint8 [slots, 1, 400]
``mxfp4_ds_mla`` rows by its ``set_mla_kv_buffer`` (the upstream writer) and read back
by the HIP kernels through ``GLM53MXFP4AttentionLane``; every output is compared with
an FP64 oracle on the torch-decoded stored bytes (rtol .03, atol .005, relative
L2 .005). Covers eager decode above the graph workspace and a long extend over a chunk-written prefix,
at both served shapes: TP4 (16 local heads) and TP2 (32 local heads).
"""

import unittest
from types import SimpleNamespace as NS
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

TOPK = 2048
SM = 576**-0.5
E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


def _gfx950():
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    return "gfx950" in torch.cuda.get_device_properties(0).gcnArchName


def _decode(kv_cache):
    """FP64 NoPE [slots, 512] and RoPE [slots, 64] of uint8 [slots, 1, 400] rows."""
    rows = kv_cache.view(kv_cache.shape[0], 400)
    payload, scales = rows[:, :256], rows[:, 256:272]
    lut = torch.tensor(E2M1, dtype=torch.float64, device=rows.device)
    lo, hi = (payload & 15).long(), (payload >> 4).long()
    v = torch.stack([lut[lo], lut[hi]], -1).reshape(rows.shape[0], 512)
    v = v * torch.pow(2.0, scales.double() - 127).repeat_interleave(32, -1)
    return v, rows[:, 272:].contiguous().view(torch.bfloat16).double()


def _oracle(pool, q, qr, idx, rows):
    kv, rope = _decode(pool.get_key_buffer(0))
    outs = []
    for r in rows:
        ids = idx[r][idx[r] >= 0].long()
        k = torch.cat([kv[ids], rope[ids]], -1)
        s = torch.cat([q[r], qr[r]], -1).double() @ k.T * SM
        outs.append(torch.softmax(s, -1) @ k[:, :512])
    return torch.stack(outs)


def _check(test, out, ref, what):
    d = out.double() - ref
    rel = float(d.norm() / ref.norm())
    ok = bool((d.abs() <= 0.005 + 0.03 * ref.abs()).all()) and rel <= 0.005
    test.assertTrue(ok, f"{what}: relL2={rel:.3e}")


@unittest.skipUnless(_gfx950(), "needs a gfx950 (MI355) GPU")
class TestDSAMXFP4LaneGPU(CustomTestCase):
    """TP2 shape: 32 local heads, run by the serving entry as two 16-head halves."""

    HEADS = 32
    TP = 2

    def setUp(self):
        from sglang.srt.layers.attention import dsa_backend
        from sglang.srt.layers.attention.dsa import mxfp4_glm_backend as lane_mod
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
        from sglang.srt.runtime_context import get_parallel

        cm = get_parallel().override(attn_dcp_size=1)
        cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)
        self.g = torch.Generator(device="cuda").manual_seed(0)
        self.slots = 16384
        # The lane reads only the latent rows; the DSA indexer pool is not needed.
        self.pool = MLATokenToKVPool(
            size=self.slots,
            page_size=64,
            dtype=torch.uint8,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            layer_num=1,
            device="cuda",
            enable_memory_saver=False,
            use_dsa=True,
            override_kv_cache_dim=400,
        )
        self.assertTrue(self.pool.dsa_kv_cache_store_mxfp4)

        class UnwiredBackend(dsa_backend.DeepseekSparseAttnBackend):
            """The backend without its model runner; only the fields the lane reads."""

            def __init__(self):
                pass

        backend = UnwiredBackend()
        backend.__dict__.update(
            device=torch.device("cuda"),
            num_q_heads=self.HEADS,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            kv_cache_dim=self.pool.kv_cache_dim,
            kv_cache_dtype=torch.uint8,
            hisparse_coordinator=None,
            attn_dcp_size=1,
            dsa_shards_index_k=False,
            dsa_index_kpool=1,
            physical_page_size=64,
            dsa_index_topk=TOPK,
            dsa_prefill_impl="mxfp4_ds_mla",
            dsa_decode_impl="mxfp4_ds_mla",
            token_to_kv_pool=self.pool,
            req_to_token=torch.zeros((64, 8), dtype=torch.int32, device="cuda"),
        )
        with (
            mock.patch.object(
                lane_mod, "get_parallel", return_value=NS(attn_tp_size=self.TP)
            ),
            mock.patch.object(
                lane_mod,
                "get_exec",
                return_value=NS(overlap=NS(enable_two_batch_overlap=False)),
            ),
        ):
            self.lane = lane_mod.GLM53MXFP4AttentionLane.create(
                backend, is_hip=True, is_gfx95=True
            )
        self.layer = NS(layer_id=0, scaling=SM)

    def store(self, loc):
        n = loc.shape[0]
        # Unit-scale rows with per-block scales spread over ~e^+-1, the magnitude of
        # the kernel test fixture; the bounds are absolute near zero.
        scale = torch.exp(
            torch.randn((n, 16, 1), generator=self.g, device="cuda") * 0.5
        )
        nope = torch.randn((n, 16, 32), generator=self.g, device="cuda") * scale * 0.5
        nope = nope.view(n, 512).bfloat16()
        rope = (torch.randn((n, 64), generator=self.g, device="cuda") * 0.5).bfloat16()
        self.pool.set_mla_kv_buffer(
            self.layer, loc, nope.view(n, 1, 512), rope.view(n, 1, 64)
        )
        return nope, rope

    def queries(self, n):
        q = torch.randn((n, self.HEADS, 512), generator=self.g, device="cuda") * 0.5
        qr = torch.randn((n, self.HEADS, 64), generator=self.g, device="cuda") * 0.5
        return q.bfloat16(), qr.bfloat16()

    def random_indices(self, n, written):
        score = torch.rand((n, written.shape[0]), generator=self.g, device="cuda")
        idx = written[score.topk(TOPK, dim=1).indices].to(torch.int32).contiguous()
        idx[1, 700:] = -1  # a short row
        return idx

    def test_stored_rows_are_read_back_by_both_kernels(self):
        loc = torch.randperm(self.slots - 1, generator=self.g, device="cuda")[:6000] + 1
        _, rope = self.store(loc)
        rows = self.pool.get_key_buffer(0)[loc, 0]
        self.assertTrue(
            torch.equal(rows[:, 272:].contiguous().view(torch.bfloat16), rope)
        )
        n = 6
        q, qr = self.queries(n)
        idx = self.random_indices(n, loc)
        ref = _oracle(self.pool, q, qr, idx, range(n))
        prefill = self.lane.forward_prefill(q, qr, idx, self.layer)[0]
        _check(self, prefill, ref, "prefill")
        decode = self.lane.forward_decode(q, qr, idx, self.layer, None)
        _check(self, decode, ref, "decode")

    def test_eager_decode_and_prefill_above_the_graph_workspace(self):
        self.lane.init_graph_state(max_num_tokens=8)
        rows = self.lane.decode_out.shape[0]
        self.assertEqual(rows, 64)  # max(graph tokens, request rows)
        loc = torch.arange(1, 8193, device="cuda")
        self.store(loc)
        for n in (8, 40, rows):
            q, qr = self.queries(n)
            idx = self.random_indices(n, loc)
            out = self.lane.forward_decode(q, qr, idx, self.layer, None)
            sample = [0, 1, n // 2, n - 1]
            _check(
                self,
                out[sample],
                _oracle(self.pool, q, qr, idx, sample),
                f"decode n={n}",
            )
        n = rows + 36  # wider than the prefill workspace: allocates its own output
        q, qr = self.queries(n)
        idx = self.random_indices(n, loc)
        out = self.lane.forward_prefill(q, qr, idx, self.layer)[0]
        self.assertNotEqual(out.data_ptr(), self.lane.prefill_out.data_ptr())
        sample = [0, 1, n - 1]
        _check(
            self, out[sample], _oracle(self.pool, q, qr, idx, sample), "prefill wide"
        )
        q, qr = self.queries(rows + 1)
        with self.assertRaisesRegex(ValueError, "too small"):
            self.lane.forward_decode(
                q, qr, self.random_indices(rows + 1, loc), self.layer, None
            )

    def test_long_extend_over_a_chunk_written_prefix(self):
        """Prefix of 4096 tokens written in two 2048-token chunks to scattered pages,
        then a 3000-token extend whose rows attend causally to prefix and chunk."""
        prefix, chunk = 4096, 3000
        pages = (
            torch.randperm(self.slots // 64 - 1, generator=self.g, device="cuda") + 1
        )
        slot_of = (pages[:, None] * 64 + torch.arange(64, device="cuda")).view(-1)
        slot_of = slot_of[: prefix + chunk]
        for start in (0, 2048, prefix):
            end = min(
                start + 2048 if start < prefix else prefix + chunk, prefix + chunk
            )
            self.store(slot_of[start:end])
        q, qr = self.queries(chunk)
        pos = prefix + torch.arange(chunk, device="cuda")
        score = torch.rand((chunk, prefix + chunk), generator=self.g, device="cuda")
        score[torch.arange(prefix + chunk, device="cuda")[None, :] > pos[:, None]] = -1
        score[torch.arange(chunk, device="cuda"), pos] = 2  # every row sees itself
        idx = slot_of[score.topk(TOPK, dim=1).indices].to(torch.int32).contiguous()
        out = self.lane.forward_prefill(q, qr, idx, self.layer)[0]
        sample = [0, 1, 1024, 2047, 2048, chunk - 1]
        _check(self, out[sample], _oracle(self.pool, q, qr, idx, sample), "extend")


class TestDSAMXFP4LaneGPUTP4(TestDSAMXFP4LaneGPU):
    """TP4 shape: 16 local heads, one kernel launch per call."""

    HEADS = 16
    TP = 4

    def queries(self, n):
        q = torch.randn((n, 16, 512), generator=self.g, device="cuda") * 0.5
        qr = torch.randn((n, 16, 64), generator=self.g, device="cuda") * 0.5
        return q.bfloat16(), qr.bfloat16()


if __name__ == "__main__":
    unittest.main()
