"""The packed Ulysses Q/K/V input exchange must be bit-identical to the
unpacked path. The collective is emulated in-process with exact
``all_to_all_single`` chunk semantics (rank r's j-th chunk goes to rank j's
r-th chunk); the pack kernel and unpack views run unmodified on the
accelerator."""

import contextlib
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.layers.attention.parallel import usp as usp_mod
from sglang.srt.utils import get_device
from sglang.test.test_utils import CustomTestCase

_USP = "sglang.multimodal_gen.runtime.layers.attention.parallel.usp"


# The FlashInfer Ulysses check runs first and only needs a group handle. Built
# once: the compiled test calls this inside the traced code.
_NO_SP_GROUP = SimpleNamespace(ulysses_group=None)


def _no_sp_group():
    return _NO_SP_GROUP


@contextlib.contextmanager
def _emulated_ulysses_a2a(a2a_fn, world: int):
    """Run USP input exchanges through an in-process collective without SP init."""
    with (
        patch(f"{_USP}._usp_all_to_all_single", a2a_fn),
        patch(f"{_USP}.get_ulysses_parallel_world_size", return_value=world),
        patch(f"{_USP}.get_sp_group", return_value=SimpleNamespace(ulysses_group=None)),
        patch(f"{_USP}.flashinfer_ulysses.exchange", return_value=None),
        patch(f"{_USP}.flashinfer_ulysses.exchange_qkv", return_value=None),
        patch(f"{_USP}._ipc_ready_group", return_value=None),
    ):
        yield


@unittest.skipIf(
    not (torch.cuda.is_available() or torch.xpu.is_available()),
    "requires CUDA or XPU",
)
class TestA2AStagingBuffer(CustomTestCase):
    def setUp(self):
        super().setUp()
        # Indexed: the staging-buffer cache key holds device.index.
        device_module = torch.get_device_module()
        self.device = torch.device(get_device(device_module.current_device()))
        usp_mod._A2A_STAGING_BUFFERS.clear()

    def tearDown(self):
        usp_mod._A2A_STAGING_BUFFERS.clear()
        super().tearDown()

    def test_cache_capacity_is_bounded_across_shapes(self):
        device = self.device
        role = "test_role"
        shapes = ((2, 3), (4, 5), (5, 4), (1, 7), (3, 11), (2, 4))

        with torch.no_grad():
            for shape in shapes:
                actual = usp_mod._a2a_staging_buffer(
                    role, shape, torch.bfloat16, device
                )
                self.assertEqual(actual.shape, shape)
                self.assertTrue(actual.is_contiguous())

        key = (role, torch.bfloat16, device.index)
        self.assertEqual(list(usp_mod._A2A_STAGING_BUFFERS), [key])
        self.assertEqual(
            usp_mod._A2A_STAGING_BUFFERS[key].numel(),
            max(math.prod(shape) for shape in shapes),
        )
        retained_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in usp_mod._A2A_STAGING_BUFFERS.values()
        )
        self.assertEqual(
            retained_bytes,
            max(math.prod(shape) for shape in shapes)
            * torch.empty((), dtype=torch.bfloat16).element_size(),
        )
        self.assertLess(
            retained_bytes,
            sum(math.prod(shape) for shape in shapes)
            * torch.empty((), dtype=torch.bfloat16).element_size(),
        )

    def test_smaller_shape_reuses_larger_backing_buffer(self):
        device = self.device

        with torch.no_grad():
            large = usp_mod._a2a_staging_buffer(
                "test_role", (8, 16), torch.float16, device
            )
            small = usp_mod._a2a_staging_buffer(
                "test_role", (2, 7), torch.float16, device
            )

        self.assertEqual(large.untyped_storage().data_ptr(), small.data_ptr())
        self.assertEqual(small.shape, (2, 7))

    def test_input_exchange_result_survives_next_exchange(self):
        """K/V exchanged one after the other with one head per rank (GQA at the
        full Ulysses degree): V's exchange must not overwrite the K result.
        """
        world, s_local, d = 8, 16, 64

        def staging_a2a(x, role=None):
            # The NCCL path receives into the role's staging buffer.
            out = usp_mod._a2a_staging_buffer(role, x.shape, x.dtype, x.device)
            return out.copy_(x)

        for head_dim in (1, 2):
            shape = (1, world, s_local, d) if head_dim == 1 else (1, s_local, world, d)
            k, v = (
                torch.randn(shape, dtype=torch.bfloat16, device=self.device)
                for _ in range(2)
            )
            with (
                torch.no_grad(),
                _emulated_ulysses_a2a(staging_a2a, world),
            ):
                k_out = usp_mod._usp_input_all_to_all(k, head_dim=head_dim)
                k_before = k_out.clone()
                usp_mod._usp_input_all_to_all(v, head_dim=head_dim)
            self.assertTrue(torch.equal(k_out, k_before), f"head_dim={head_dim}")

    def test_role_and_dtype_are_separate_cache_keys(self):
        device = self.device

        with torch.no_grad():
            usp_mod._a2a_staging_buffer("input", (8,), torch.float16, device)
            usp_mod._a2a_staging_buffer("output", (8,), torch.float16, device)
            usp_mod._a2a_staging_buffer("input", (8,), torch.bfloat16, device)

        self.assertEqual(len(usp_mod._A2A_STAGING_BUFFERS), 3)

    def test_bypass_paths_do_not_replace_cached_storage(self):
        device = self.device

        with torch.no_grad():
            cached = usp_mod._a2a_staging_buffer(
                "test_role", (8,), torch.float16, device
            )
        key = ("test_role", torch.float16, device.index)
        cached_storage = usp_mod._A2A_STAGING_BUFFERS[key]

        with torch.enable_grad():
            grad_buffer = usp_mod._a2a_staging_buffer(
                "test_role", (16,), torch.float16, device
            )
        with (
            torch.no_grad(),
            patch(f"{_USP}.torch.compiler.is_compiling", return_value=True),
        ):
            compile_buffer = usp_mod._a2a_staging_buffer(
                "test_role", (16,), torch.float16, device
            )
        with (
            torch.no_grad(),
            patch.object(
                torch.get_device_module(device),
                "is_current_stream_capturing",
                return_value=True,
            ),
        ):
            capture_buffer = usp_mod._a2a_staging_buffer(
                "test_role", (16,), torch.float16, device
            )
        with torch.no_grad():
            cpu_buffer = usp_mod._a2a_staging_buffer(
                "cpu", (8,), torch.float16, torch.device("cpu")
            )

        self.assertEqual(list(usp_mod._A2A_STAGING_BUFFERS), [key])
        self.assertIs(usp_mod._A2A_STAGING_BUFFERS[key], cached_storage)
        self.assertEqual(cached.numel(), 8)
        self.assertEqual(grad_buffer.device.type, device.type)
        self.assertEqual(compile_buffer.device.type, device.type)
        self.assertEqual(capture_buffer.device.type, device.type)
        self.assertEqual(cpu_buffer.device.type, "cpu")


@unittest.skipIf(
    not (torch.cuda.is_available() or torch.xpu.is_available()),
    "requires CUDA or XPU",
)
class TestPackedQKVInputA2A(CustomTestCase):
    def _run_all_ranks(self, fn, world):
        sends, recvs = [], None

        def fake_a2a(x, role=None):
            if recvs is None:  # recording pass
                sends.append(x.detach().clone())
                return torch.empty_like(x)
            return recvs.pop(0).reshape(x.shape)

        with _emulated_ulysses_a2a(fake_a2a, world):
            for r in range(world):
                fn(r)
            recvs = [
                torch.cat([s.flatten().chunk(world)[r] for s in sends])
                for r in range(world)
            ]
            return [fn(r) for r in range(world)]  # replay pass

    def test_packed_matches_unpacked_bitwise(self):
        for world, b, s_global, h_global, d in ((4, 1, 128, 8, 64), (2, 2, 48, 6, 32)):
            torch.manual_seed(1234)
            s_local, h_local = s_global // world, h_global // world
            full = [
                torch.randn(
                    b, s_global, h_global, d, dtype=torch.bfloat16, device=get_device()
                )
                for _ in range(3)
            ]
            shards = [
                tuple(t[:, r * s_local : (r + 1) * s_local].contiguous() for t in full)
                for r in range(world)
            ]
            packed = self._run_all_ranks(
                lambda r: usp_mod._usp_input_all_to_all_qkv(*shards[r]), world
            )
            for r in range(world):
                for i in range(3):
                    spec = full[i][:, :, r * h_local : (r + 1) * h_local].contiguous()
                    self.assertTrue(
                        torch.equal(packed[r][i], spec), f"rank{r} qkv[{i}]"
                    )
                    self.assertTrue(packed[r][i].is_contiguous())

    def test_packed_path_issues_one_collective(self):
        """The unpacked fallback is also bit-exact, so the equivalence test above
        passes either way; only the collective count proves the packed path ran.
        """
        world, b, s_global, h_global, d = 4, 1, 128, 8, 64
        shard = tuple(
            torch.randn(
                b,
                s_global // world,
                h_global,
                d,
                dtype=torch.bfloat16,
                device=get_device(),
            )
            for _ in range(3)
        )
        collectives = 0

        def counting_a2a(x, role=None):
            nonlocal collectives
            collectives += 1
            return torch.empty_like(x)

        with (
            torch.no_grad(),
            _emulated_ulysses_a2a(counting_a2a, world),
        ):
            self.assertTrue(usp_mod._can_use_packed_qkv_a2a_4d(*shard, world))
            usp_mod._usp_input_all_to_all_qkv(*shard)

        self.assertEqual(collectives, 1)


@unittest.skipIf(
    not (torch.cuda.is_available() or torch.xpu.is_available()),
    "requires CUDA or XPU",
)
class TestPackedQKVUnderCompile(CustomTestCase):
    """Under torch.compile the pack kernel and staging buffers are replaced by
    tensor ops; the exchange must stay one collective and stay bit-exact."""

    def _shards(self, world, b=1, s_global=128, h_global=8, d=64):
        return tuple(
            torch.randn(
                b,
                s_global // world,
                h_global,
                d,
                dtype=torch.bfloat16,
                device=get_device(),
            )
            for _ in range(3)
        )

    def test_compile_branch_matches_unpacked_bitwise(self):
        for world, b, s_global, h_global, d in ((4, 1, 128, 8, 64), (2, 2, 48, 6, 32)):
            torch.manual_seed(1234)
            s_local, h_local = s_global // world, h_global // world
            full = [
                torch.randn(
                    b, s_global, h_global, d, dtype=torch.bfloat16, device=get_device()
                )
                for _ in range(3)
            ]
            shards = [
                tuple(t[:, r * s_local : (r + 1) * s_local].contiguous() for t in full)
                for r in range(world)
            ]
            with (
                patch(f"{_USP}.torch.compiler.is_compiling", return_value=True),
                patch(f"{_USP}.get_sp_group", _no_sp_group),
            ):
                packed = TestPackedQKVInputA2A._run_all_ranks(
                    self,
                    lambda r: usp_mod._usp_input_all_to_all_qkv(*shards[r]),
                    world,
                )
            for r in range(world):
                for i in range(3):
                    spec = full[i][:, :, r * h_local : (r + 1) * h_local].contiguous()
                    self.assertTrue(
                        torch.equal(packed[r][i], spec), f"rank{r} qkv[{i}]"
                    )

    def test_compile_branch_issues_one_collective_without_staging(self):
        world = 4
        shard = self._shards(world)
        roles = []

        def counting_a2a(x, role=None):
            roles.append(role)
            return torch.empty_like(x)

        with (
            torch.no_grad(),
            patch(f"{_USP}.torch.compiler.is_compiling", return_value=True),
            patch(f"{_USP}._usp_all_to_all_single", counting_a2a),
            patch(f"{_USP}.get_ulysses_parallel_world_size", return_value=world),
            patch(f"{_USP}.get_sp_group", _no_sp_group),
        ):
            self.assertTrue(usp_mod._can_use_packed_qkv_a2a_4d(*shard, world))
            usp_mod._usp_input_all_to_all_qkv(*shard)

        # one collective, received into a fresh buffer (no staging role)
        self.assertEqual(roles, [None])

    def test_packed_exchange_is_one_graph(self):
        world = 4
        shard = self._shards(world)

        def identity_a2a(x, role=None):
            return x.clone()

        with (
            torch.no_grad(),
            patch(f"{_USP}._usp_all_to_all_single", identity_a2a),
            # plain callables: Dynamo does not trace into unittest.mock objects
            patch(f"{_USP}.get_ulysses_parallel_world_size", lambda: world),
            patch(f"{_USP}.get_sp_group", _no_sp_group),
        ):
            compiled = torch.compile(
                usp_mod._usp_input_all_to_all_qkv, fullgraph=True, backend="eager"
            )
            out = compiled(*shard)
            with patch(f"{_USP}.torch.compiler.is_compiling", return_value=True):
                ref = usp_mod._usp_input_all_to_all_qkv(*shard)

        for o, r in zip(out, ref):
            self.assertTrue(torch.equal(o, r))


@unittest.skipIf(
    not (torch.cuda.is_available() or torch.xpu.is_available()),
    "requires CUDA or XPU",
)
class TestPackedQKVRowViewPredicate(CustomTestCase):
    """`_packed_qkv_row_view_is_free` decides which path the a2a takes.

    It is the whole safety argument for accepting strided input: the pack
    kernel reads q/k/v through explicit row/head strides, so only head_size
    needs unit stride, but `view(b * s_local, h, d)` still has to be free. If
    the predicate admits a layout where that view would copy, the kernel reads
    the wrong rows and attention is silently wrong -- no exception.
    """

    H, D, WORLD = 8, 64, 4

    def _merged_qkv_chunk(self, b, s):
        """q/k/v as chunks of one packed projection, the FLUX.2 layout.

        Non-contiguous, unit stride on head_size, batch/seq mergeable -- the
        case this PR exists to accept.
        """
        inner = self.H * self.D
        hidden = torch.randn(b, s, 3 * inner, device=get_device(), dtype=torch.bfloat16)
        q, k, v = hidden.chunk(3, dim=-1)
        return tuple(t.unflatten(-1, (self.H, self.D)) for t in (q, k, v))

    def test_strided_merged_projection_is_accepted(self):
        q, k, v = self._merged_qkv_chunk(1, 32)
        self.assertFalse(q.is_contiguous(), "setup: q must be strided")
        self.assertTrue(usp_mod._packed_qkv_row_view_is_free(q))
        self.assertTrue(usp_mod._can_use_packed_qkv_a2a_4d(q, k, v, self.WORLD))
        # the row view the pack kernel takes must genuinely not copy
        rows = q.shape[0] * q.shape[1]
        self.assertEqual(q.view(rows, self.H, self.D).data_ptr(), q.data_ptr())

    def test_batched_sequence_slice_is_rejected(self):
        """b > 1 sliced along seq: stride(0) still spans the unsliced rows, so
        merging batch and seq would copy. Must stay on the unpacked path."""
        full = torch.randn(
            2, 64, self.H, self.D, device=get_device(), dtype=torch.bfloat16
        )
        sl = full[:, 32:]
        self.assertEqual(sl.stride(-1), 1, "setup: head_size is unit stride")
        self.assertNotEqual(sl.stride(0), sl.shape[1] * sl.stride(1))
        self.assertFalse(usp_mod._packed_qkv_row_view_is_free(sl))
        self.assertFalse(usp_mod._can_use_packed_qkv_a2a_4d(sl, sl, sl, self.WORLD))

    def test_contiguous_still_accepted(self):
        """No regression for the layouts that already qualified."""
        t = torch.randn(
            1, 32, self.H, self.D, device=get_device(), dtype=torch.bfloat16
        )
        self.assertTrue(t.is_contiguous())
        self.assertTrue(usp_mod._packed_qkv_row_view_is_free(t))
        self.assertTrue(usp_mod._can_use_packed_qkv_a2a_4d(t, t, t, self.WORLD))

    def test_non_unit_head_stride_is_rejected(self):
        """head_size must be unit-stride; the kernel cannot express a gap."""
        wide = torch.randn(
            1, 32, self.H, 2 * self.D, device=get_device(), dtype=torch.bfloat16
        )
        t = wide[..., ::2]
        self.assertNotEqual(t.stride(-1), 1)
        self.assertFalse(usp_mod._packed_qkv_row_view_is_free(t))


if __name__ == "__main__":
    unittest.main()
