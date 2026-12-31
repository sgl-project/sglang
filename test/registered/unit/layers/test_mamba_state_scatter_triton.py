from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_ppu_ci,
    register_xpu_ci,
)

register_cuda_ci(est_time=13, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd-mi35x")
register_xpu_ci(est_time=20, suite="extra-test-1-gpu-xpu")
register_ppu_ci(est_time=15, suite="extra-test-1-gpu-ppu")

import unittest

import torch

try:
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        _conv_multi_can_pack,
        _conv_multi_eligible,
        _conv_multi_is_contiguous,
        _require_entry_contiguous,
        fused_conv_window_scatter_multi,
        fused_conv_window_scatter_with_mask,
        fused_mamba_state_scatter_with_mask,
        scatter_mamba_states_after_mtp_verify,
    )

    _FUSED_IMPORT_ERROR = None
except Exception as e:  # pragma: no cover
    _conv_multi_can_pack = None
    _conv_multi_is_contiguous = None
    _require_entry_contiguous = None
    fused_conv_window_scatter_multi = None
    fused_conv_window_scatter_with_mask = None
    fused_mamba_state_scatter_with_mask = None
    scatter_mamba_states_after_mtp_verify = None
    _FUSED_IMPORT_ERROR = e

from sglang.srt.mem_cache.layout.token_major import (
    build_mamba_entry_views,
    mamba_entry_bytes,
)
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.utils import get_device
from sglang.srt.utils.device import get_device_module
from sglang.test.test_utils import CustomTestCase

# Backends the multi-type scatter is verified against; extend as others gain Triton.
TRITON_DEVICES = ("cuda", "xpu")


def _triton_device():
    # get_device() raises when the host has no accelerator; the layout-contract
    # cases below still run on the CPU suite.
    try:
        device = get_device()
    except RuntimeError:
        return None
    return device if device in TRITON_DEVICES else None


DEVICE = _triton_device()


def _ref_scatter(dst, src, dst_indices, src_indices, step_indices):
    """Reference implementation using PyTorch advanced indexing."""
    # dst: [L, C, E]
    # src: [L, S, D, E]
    dst[:, dst_indices] = src[:, src_indices, step_indices].to(dst.dtype, copy=False)


def _ref_update_like(
    ssm_states,
    intermediate_ssm,
    conv_states,
    intermediate_conv,
    *,
    state_indices_tensor,
    step_indices_raw,
    mamba_track_indices=None,
    mamba_steps_to_track=None,
):
    """Reference implementation using PyTorch advanced indexing for correctness verification."""
    total_requests = step_indices_raw.shape[0]
    intermediate_state_indices = torch.arange(
        total_requests, dtype=torch.int32, device=step_indices_raw.device
    )

    valid_mask = step_indices_raw >= 0
    dst_state_indices = state_indices_tensor[valid_mask].to(torch.int64)
    src_state_indices = intermediate_state_indices[valid_mask].to(torch.int64)
    last_steps = step_indices_raw[valid_mask].to(torch.int64)

    # Only scatter if there are valid indices (but don't early return -
    # mamba_track_indices processing is independent)
    if dst_state_indices.numel() > 0:
        _ref_scatter(
            ssm_states,
            intermediate_ssm,
            dst_state_indices,
            src_state_indices,
            last_steps,
        )
        _ref_scatter(
            conv_states,
            intermediate_conv,
            dst_state_indices,
            src_state_indices,
            last_steps,
        )

    if mamba_track_indices is not None:
        assert mamba_steps_to_track is not None
        track_mask = mamba_steps_to_track >= 0
        if not track_mask.any():
            return
        dst_track_indices = mamba_track_indices[track_mask].to(torch.int64)
        src_track_indices = intermediate_state_indices[track_mask].to(torch.int64)
        track_steps = mamba_steps_to_track[track_mask].to(torch.int64)

        _ref_scatter(
            ssm_states,
            intermediate_ssm,
            dst_track_indices,
            src_track_indices,
            track_steps,
        )
        _ref_scatter(
            conv_states,
            intermediate_conv,
            dst_track_indices,
            src_track_indices,
            track_steps,
        )


def _fused_update_like(
    ssm_states,
    intermediate_ssm,
    conv_states,
    intermediate_conv,
    *,
    state_indices_tensor,
    step_indices_raw,
    mamba_track_indices=None,
    mamba_steps_to_track=None,
):
    """Matches the fully fused logic that avoids index_select and nonzero calls."""
    # Use fully fused kernel that handles masking internally
    fused_mamba_state_scatter_with_mask(
        ssm_states,
        intermediate_ssm,
        state_indices_tensor,
        step_indices_raw,
    )
    fused_mamba_state_scatter_with_mask(
        conv_states,
        intermediate_conv,
        state_indices_tensor,
        step_indices_raw,
    )

    if mamba_track_indices is not None:
        assert mamba_steps_to_track is not None
        fused_mamba_state_scatter_with_mask(
            ssm_states,
            intermediate_ssm,
            mamba_track_indices,
            mamba_steps_to_track,
        )
        fused_mamba_state_scatter_with_mask(
            conv_states,
            intermediate_conv,
            mamba_track_indices,
            mamba_steps_to_track,
        )


class TestMambaStateScatterCorrectness(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
    def test_fused_matches_reference(self):
        """Test that fused_mamba_state_scatter_with_mask matches the reference."""
        if fused_mamba_state_scatter_with_mask is None:
            self.skipTest(
                f"fused_mamba_state_scatter_with_mask import failed: {_FUSED_IMPORT_ERROR}"
            )

        torch.manual_seed(42)
        device = torch.device("cuda")

        # Keep sizes moderate so this test is quick.
        L = 8
        B = 32
        C = 49
        D = 5
        ssm_elems = 1024
        conv_elems = 512

        ssm_states0 = torch.randn(
            (L, C, ssm_elems), device=device, dtype=torch.bfloat16
        )
        conv_states0 = torch.randn(
            (L, C, conv_elems), device=device, dtype=torch.bfloat16
        )
        intermediate_ssm = torch.randn(
            (L, B, D, ssm_elems), device=device, dtype=torch.bfloat16
        )
        intermediate_conv = torch.randn(
            (L, B, D, conv_elems), device=device, dtype=torch.bfloat16
        )

        # unique cache lines (no duplicates) to avoid nondeterministic write order
        state_indices_tensor = torch.randperm(C, device=device, dtype=torch.int64)[
            :B
        ].to(torch.int32)

        step_indices_raw = torch.randint(0, D, (B,), device=device, dtype=torch.int64)
        # set ~10% invalid
        invalid = torch.rand((B,), device=device) < 0.1
        step_indices_raw[invalid] = -1

        # Optional track update
        mamba_track_indices = torch.randperm(C, device=device, dtype=torch.int64)[:B]
        mamba_steps_to_track = torch.randint(
            0, D, (B,), device=device, dtype=torch.int64
        )
        track_invalid = torch.rand((B,), device=device) < 0.7
        mamba_steps_to_track[track_invalid] = -1

        ssm_ref = ssm_states0.clone()
        conv_ref = conv_states0.clone()
        ssm_fused = ssm_states0.clone()
        conv_fused = conv_states0.clone()

        _ref_update_like(
            ssm_ref,
            intermediate_ssm,
            conv_ref,
            intermediate_conv,
            state_indices_tensor=state_indices_tensor,
            step_indices_raw=step_indices_raw,
            mamba_track_indices=mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
        )
        _fused_update_like(
            ssm_fused,
            intermediate_ssm,
            conv_fused,
            intermediate_conv,
            state_indices_tensor=state_indices_tensor,
            step_indices_raw=step_indices_raw,
            mamba_track_indices=mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
        )

        torch.testing.assert_close(ssm_fused, ssm_ref)
        torch.testing.assert_close(conv_fused, conv_ref)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA-compatible device required.")
    def test_shared_scatter_bounds_and_partial_tiles_are_graph_safe(self):
        # Only row zero is valid; every rejected address must leave dst untouched.
        device = "cuda"
        dst_indices = torch.tensor([1, -1, 3, 0, 0, 0, 0], device=device)
        src_indices = torch.tensor([0, 0, 0, -1, 2, 0, 0], device=device)
        steps = torch.tensor([1, 0, 0, 0, 0, -1, 2], device=device)
        for scatter_fn, src_shape in (
            (fused_mamba_state_scatter_with_mask, (1, 2, 2, 37, 3)),
            (fused_conv_window_scatter_with_mask, (1, 2, 2, 37, 3)),
        ):
            with self.subTest(scatter=scatter_fn.__name__):
                src = torch.arange(444, device=device, dtype=torch.float32).reshape(
                    src_shape
                )
                dst = torch.full((1, 3, 37, 3), -7.0, device=device)
                expected = dst.clone()
                expected[:, 1] = src[:, 0, 1]
                scatter_fn(dst, src, dst_indices, steps, src_indices)
                torch.testing.assert_close(dst, expected, rtol=0, atol=0)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    scatter_fn(dst, src, dst_indices, steps, src_indices)
                dst.fill_(-7)
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(dst, expected, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
    def test_conv_window_scatter_raw_indices_match_cast_path(self):
        """int64 and int32 indices read uncast, scratch rows implicit or given, land
        the rows the cast path lands."""
        torch.manual_seed(11)
        device = torch.device("cuda")
        layers, slots, dim, km1, B, D = 3, 9, 40, 3, 5, 4
        shared = torch.randn((layers, B, dim, D + km1 - 1), device=device)
        src = shared.as_strided(
            (layers, B, D, dim, km1),
            (shared.stride(0), shared.stride(1), 1, shared.stride(2), 1),
        )
        before = torch.randn((layers, slots, dim, km1), device=device)
        step = torch.randint(0, D, (B,), device=device, dtype=torch.int64)
        step[1] = -1
        dst_idx = torch.randperm(slots, device=device)[:B]
        rows = torch.randperm(B, device=device)
        for dst_dtype in (torch.int64, torch.int32):
            for src_rows in (None, rows, rows.to(torch.int32)):
                results = []
                for raw in (False, True):
                    dst = before.clone()
                    fused_conv_window_scatter_with_mask(
                        dst, src, dst_idx.to(dst_dtype), step, src_rows, raw_indices=raw
                    )
                    results.append(dst)
                self.assertFalse(torch.equal(results[0], before))
                self.assertTrue(torch.equal(results[0], results[1]))


def _make_envelope_views(device="cpu"):
    """Envelope-strided conv/temporal views, exactly as the unified state view /
    the page-major MambaPool serve them ((num_layers, max_slots, *inner) with
    slot stride = the multi-layer entry envelope). Mirrors
    test_flashkda_strided_state_access.py's setup."""
    layers, slots = 2, 16
    temporal_shape = (2, 4, 4)  # (H, V, K)
    conv_shapes = ((8, 3),)  # (dim, K-1) as fused_conv_window_scatter expects
    conv_dtype = torch.bfloat16
    temporal_dtype = torch.float32
    entry = mamba_entry_bytes(
        layer_num=layers,
        conv_state_shapes=conv_shapes,
        conv_dtype=conv_dtype,
        temporal_state_shape=temporal_shape,
        temporal_dtype=temporal_dtype,
    )
    raw = torch.zeros(slots * entry, dtype=torch.uint8, device=device)
    conv_views, temporal = build_mamba_entry_views(
        raw,
        layer_num=layers,
        conv_state_shapes=conv_shapes,
        conv_dtype=conv_dtype,
        temporal_state_shape=temporal_shape,
        temporal_dtype=temporal_dtype,
        max_slots=slots,
    )
    return conv_views, temporal


class TestMambaStateScatterEnvelopeDst(unittest.TestCase):
    """End-to-end: both scatter wrappers accept the unified pool's
    envelope-strided dst views and address slots through the real strides
    (bug regression: the wrappers used to raise 'dst tensor must be
    contiguous' on these views)."""

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
    def test_fused_scatter_envelope_strided_dst(self):
        if fused_mamba_state_scatter_with_mask is None:
            self.skipTest(f"import failed: {_FUSED_IMPORT_ERROR}")

        torch.manual_seed(7)
        device = torch.device("cuda")
        conv_views, temporal = _make_envelope_views(device=device)
        layers, slots = temporal.shape[0], temporal.shape[1]
        temporal_shape = tuple(temporal.shape[2:])  # (H, V, K)
        dim, km1 = conv_views[0].shape[2], conv_views[0].shape[3]

        B, D = 5, 3
        temporal[:] = torch.randn_like(temporal)
        conv_views[0][:] = torch.randn_like(conv_views[0])
        temporal_before = temporal.clone()
        conv_before = conv_views[0].clone()

        # Dense SSM scatter: contiguous per-step src (the intermediate cache).
        src_ssm = torch.randn(
            (layers, B, D) + temporal_shape, device=device, dtype=temporal.dtype
        )
        # Conv-window scatter: overlapping as_strided src over a shared
        # [dim, D+K-2] buffer per (layer, slot) — window t = shared[:, t:t+K-1].
        shared = torch.randn(
            (layers, B, dim, D + km1 - 1), device=device, dtype=conv_views[0].dtype
        )
        src_conv = shared.as_strided(
            (layers, B, D, dim, km1),
            (
                shared.stride(0),
                shared.stride(1),
                1,  # step: window slides by one position
                shared.stride(2),
                1,  # within-window
            ),
        )

        dst_indices = torch.randperm(slots, device=device, dtype=torch.int64)[:B].to(
            torch.int32
        )
        step_indices = torch.randint(0, D, (B,), device=device, dtype=torch.int64)
        step_indices[0] = -1  # one rejected row must be skipped

        fused_mamba_state_scatter_with_mask(
            temporal, src_ssm, dst_indices, step_indices
        )
        fused_conv_window_scatter_with_mask(
            conv_views[0], src_conv, dst_indices, step_indices
        )

        # Reference via advanced indexing (layout-agnostic).
        valid = step_indices >= 0
        d = dst_indices[valid].long()
        s = torch.arange(B, device=device)[valid]
        t = step_indices[valid]
        expect_temporal = temporal_before.clone()
        expect_temporal[:, d] = src_ssm[:, s, t]
        expect_conv = conv_before.clone()
        expect_conv[:, d] = src_conv[:, s, t]

        torch.testing.assert_close(temporal, expect_temporal)
        torch.testing.assert_close(conv_views[0], expect_conv)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
    def test_scatter_from_request_entry_scratch(self):
        """A verify scratch that is one part of a multi-part, multi-layer request
        entry (rows strided by the entry, layers by the part) scatters through
        its strides; a negative source row is skipped by both scatters."""
        from sglang.srt.mem_cache.kv.decl import TensorPartDecl
        from sglang.srt.mem_cache.kv.layout.parts import TensorEntryLayout

        torch.manual_seed(11)
        device = torch.device("cuda")
        conv_views, temporal = _make_envelope_views(device=device)
        layers, slots = temporal.shape[0], temporal.shape[1]
        state_shape = tuple(temporal.shape[2:])
        conv_shape = tuple(conv_views[0].shape[2:])
        D, units, B = 3, 9, 5
        layout = TensorEntryLayout(
            (
                TensorPartDecl(
                    name="ssm",
                    shape=(D, *state_shape),
                    dtype=temporal.dtype,
                    layer_ids=tuple(range(layers)),
                ),
                TensorPartDecl(
                    name="conv",
                    shape=(D, *conv_shape),
                    dtype=conv_views[0].dtype,
                    layer_ids=tuple(range(layers)),
                ),
                TensorPartDecl(name="cursor", shape=(), dtype=torch.int32),
            )
        )
        raw = torch.empty(units * layout.entry_bytes, dtype=torch.uint8, device=device)
        parts = layout.views(raw, units)
        src_ssm, src_conv = parts["ssm"], parts["conv"]
        src_ssm.copy_(torch.randn_like(src_ssm))
        src_conv.copy_(torch.randn_like(src_conv))
        self.assertFalse(src_ssm.is_contiguous())

        dst_indices = torch.randperm(slots, device=device)[:B].to(torch.int32)
        step_indices = torch.tensor([2, 0, -1, 1, 2], device=device)
        src_rows = torch.tensor([7, 2, 4, -1, 5], device=device, dtype=torch.int32)
        temporal_before = temporal.clone()
        conv_before = conv_views[0].clone()

        fused_mamba_state_scatter_with_mask(
            temporal, src_ssm, dst_indices, step_indices, src_rows
        )
        fused_conv_window_scatter_with_mask(
            conv_views[0], src_conv, dst_indices, step_indices, src_rows
        )

        valid = (step_indices >= 0) & (src_rows >= 0)
        d = dst_indices[valid].long()
        s = src_rows[valid].long()
        t = step_indices[valid]
        expect_temporal = temporal_before.clone()
        expect_temporal[:, d] = src_ssm[:, s, t]
        expect_conv = conv_before.clone()
        expect_conv[:, d] = src_conv[:, s, t]
        self.assertTrue(torch.equal(temporal, expect_temporal))
        self.assertTrue(torch.equal(conv_views[0], expect_conv))

        with self.assertRaisesRegex(ValueError, "src entry dims"):
            fused_mamba_state_scatter_with_mask(
                temporal,
                src_ssm.transpose(-1, -2),
                dst_indices,
                step_indices,
                src_rows,
            )


@unittest.skipUnless(
    DEVICE is not None,
    f"multi-type conv scatter needs one of {TRITON_DEVICES}",
)
class TestFusedConvWindowScatterMulti(CustomTestCase):
    """Multi-type conv scatter must place every conv type correctly; it reaches
    them through a host-built device-pointer table (issue #35047)."""

    def _run(self, num_types, n2):
        # n2 sizes the optional second (interval-crossing track) index set.
        torch.manual_seed(11)
        dev = DEVICE
        layers, slots, batch, steps, dim, km1 = 2, 16, 5, 3, 8, 3
        pairs = []
        for t in range(num_types):
            elems = dim * (t + 1)
            pairs.append(
                (
                    torch.randn(
                        (layers, slots, elems, km1), dtype=torch.bfloat16, device=dev
                    ),
                    torch.randn(
                        (layers, batch, steps, elems, km1),
                        dtype=torch.bfloat16,
                        device=dev,
                    ),
                )
            )

        g = torch.Generator(device=dev).manual_seed(5)
        # One permutation split across the two sets: their dst slots must be
        # disjoint, else the two writes to a shared slot race.
        perm = torch.randperm(slots, device=dev, generator=g).to(torch.int64)
        dst1, dst2 = perm[:batch], perm[batch : batch + n2]

        def _steps(n):
            step = torch.randint(
                0, steps, (n,), device=dev, dtype=torch.int64, generator=g
            )
            step[0] = -1  # one rejected row per set must be skipped
            return step

        step1 = _steps(batch)
        if n2:
            step2 = _steps(n2)
        else:
            dst2, step2 = None, None

        expect = [dst.clone() for dst, _ in pairs]
        for exp, (_, src) in zip(expect, pairs):
            for dsts, stps in ((dst1, step1), (dst2, step2)):
                if stps is None:
                    continue
                valid = stps >= 0
                # src row = the row's position within its own index set
                rows = torch.arange(stps.numel(), device=dev)[valid]
                exp[:, dsts[valid]] = src[:, rows, stps[valid]]

        fused_conv_window_scatter_multi(pairs, dst1, step1, dst2, step2)
        get_device_module().synchronize()
        for i, (exp, (got, _)) in enumerate(zip(expect, pairs)):
            torch.testing.assert_close(got, exp, msg=f"conv type {i} mismatch")

    def test_channel_contiguous_dst(self):
        """XPU keeps conv states as [win, dim] storage viewed as [dim, win]."""
        torch.manual_seed(13)
        layers, slots, batch, steps, dim, km1 = 2, 16, 5, 3, 24, 3
        dst = torch.randn(
            layers, slots, km1, dim, dtype=torch.bfloat16, device=DEVICE
        ).transpose(-1, -2)
        src = torch.randn(
            layers, batch, steps, dim, km1, dtype=torch.bfloat16, device=DEVICE
        )
        dst_idx = torch.randperm(slots, device=DEVICE)[:batch]
        step_idx = torch.randint(0, steps, (batch,), device=DEVICE)
        step_idx[0] = -1
        valid = step_idx >= 0
        expect = dst.clone()
        expect[:, dst_idx[valid]] = src[:, valid.nonzero().flatten(), step_idx[valid]]

        got_single = dst.clone().transpose(-1, -2).contiguous().transpose(-1, -2)
        fused_conv_window_scatter_with_mask(got_single, src, dst_idx, step_idx)
        got_multi = dst.clone().transpose(-1, -2).contiguous().transpose(-1, -2)
        self.assertTrue(_conv_multi_eligible([(got_multi, src)]))
        fused_conv_window_scatter_multi([(got_multi, src)], dst_idx, step_idx)
        get_device_module().synchronize()
        torch.testing.assert_close(got_single, expect, rtol=0, atol=0)
        torch.testing.assert_close(got_multi, expect, rtol=0, atol=0)

    def test_multi_mixed_dst_layout_with_overlapping_source(self):
        layers, slots, batch, steps, dim, win = 2, 12, 4, 3, 8, 3
        indices = torch.tensor([2, 4, 6, 8], device=DEVICE)
        accepted = torch.tensor([0, 1, -1, 2], device=DEVICE)
        pairs = []
        expected = []
        for channel_contiguous in (False, True):
            dst = torch.randn(
                layers, slots, dim, win, device=DEVICE, dtype=torch.bfloat16
            )
            if channel_contiguous:
                dst = dst.transpose(-1, -2).contiguous().transpose(-1, -2)
            shared = torch.randn(
                layers,
                batch,
                dim,
                steps + win - 1,
                device=DEVICE,
                dtype=torch.bfloat16,
            )
            src = shared.unfold(-1, win, 1).transpose(2, 3)
            ref = dst.clone()
            valid = accepted >= 0
            ref[:, indices[valid]] = src[:, valid.nonzero().flatten(), accepted[valid]]
            pairs.append((dst, src))
            expected.append(ref)
        self.assertTrue(_conv_multi_eligible(pairs))
        fused_conv_window_scatter_multi(pairs, indices, accepted)
        for (dst, _), ref in zip(pairs, expected):
            torch.testing.assert_close(dst, ref, rtol=0, atol=0)

    def test_strided_envelope_commit_and_track(self):
        """Outer strides must not disable fusion or overwrite adjacent state."""
        layers, slots, batch, steps = 3, 16, 5, 4
        shapes = [(3, 8), (3, 16), (3, 32)]
        entry = layers * sum(a * b for a, b in shapes) * 2 + 64
        raw = torch.full((slots * entry,), 0x55, dtype=torch.uint8, device=DEVICE)
        conv, _ = build_mamba_entry_views(
            raw,
            layer_num=layers,
            conv_state_shapes=shapes,
            conv_dtype=torch.bfloat16,
            temporal_state_shape=(0, 0, 0),
            temporal_dtype=torch.float32,
            max_slots=slots,
            entry_bytes=entry,
        )
        ref_raw = raw.clone()
        ref, _ = build_mamba_entry_views(
            ref_raw,
            layer_num=layers,
            conv_state_shapes=shapes,
            conv_dtype=torch.bfloat16,
            temporal_state_shape=(0, 0, 0),
            temporal_dtype=torch.float32,
            max_slots=slots,
            entry_bytes=entry,
        )
        sources = [
            torch.randn(
                layers, batch, steps, *shape, device=DEVICE, dtype=torch.bfloat16
            )
            for shape in shapes
        ]
        dst1 = torch.tensor([1, 3, 5, 7, 9], device=DEVICE, dtype=torch.int32)
        dst2 = torch.tensor([2, 4, 6], device=DEVICE, dtype=torch.int32)
        step1 = torch.tensor([0, -1, 2, 3, 1], device=DEVICE, dtype=torch.int32)
        step2 = torch.tensor([1, 2, -1], device=DEVICE, dtype=torch.int32)
        pairs = list(zip(conv, sources))
        self.assertTrue(_conv_multi_eligible(pairs))
        # dst (dim, win) strides are carried in the descriptor.
        self.assertTrue(
            _conv_multi_eligible(
                [(conv[0].transpose(2, 3), sources[0].transpose(3, 4))]
            )
        )
        for dsts, stps in [(dst1, step1), (dst2, step2)]:
            valid = stps >= 0
            rows = torch.arange(stps.numel(), device=DEVICE)[valid]
            for target, src in zip(ref, sources):
                target[:, dsts[valid].long()] = src[:, rows, stps[valid].long()]
        fused_conv_window_scatter_multi(pairs, dst1, step1, dst2, step2)
        torch.testing.assert_close(raw, ref_raw, rtol=0, atol=0)

    def test_cached_descriptor_tracks_destination_strides(self):
        """Rebinding the same storage with new outer strides must refresh metadata."""
        layers, slots, dim, win = 2, 16, 8, 3
        entry = dim * win
        raw = torch.zeros(
            layers * slots * 2 * entry, device=DEVICE, dtype=torch.bfloat16
        )
        source = torch.randn(
            layers, 2, 3, dim, win, device=DEVICE, dtype=torch.bfloat16
        )
        indices = torch.tensor([3, 7], device=DEVICE, dtype=torch.int32)
        steps = torch.tensor([0, 2], device=DEVICE, dtype=torch.int32)
        for factor in [1, 2]:
            raw.zero_()
            strides = (slots * 2 * entry, factor * entry, win, 1)
            dst = raw.as_strided((layers, slots, dim, win), strides)
            ref_raw = raw.clone()
            ref = ref_raw.as_strided(dst.shape, strides)
            ref[:, indices.long()] = source[
                :, torch.arange(2, device=DEVICE), steps.long()
            ]
            fused_conv_window_scatter_multi([(dst, source)], indices, steps)
            torch.testing.assert_close(raw, ref_raw, rtol=0, atol=0)

    def test_single_type(self):
        self._run(num_types=1, n2=0)

    def test_multi_type(self):
        self._run(num_types=3, n2=0)

    def test_multi_type_with_track_set(self):
        self._run(num_types=2, n2=4)

    def test_multi_block_windows(self):
        """Multi-block dense (packed and unpacked) and overlapping windows across 3 conv types."""
        dev = DEVICE
        layers, slots, batch, n2, steps, km1 = 2, 16, 5, 3, 4, 3
        g = torch.Generator(device=dev).manual_seed(17)
        perm = torch.randperm(slots, device=dev, generator=g).to(torch.int64)
        dst1, dst2 = perm[:batch], perm[batch : batch + n2]
        step1 = torch.tensor([0, -1, 2, 3, 1], device=dev, dtype=torch.int64)
        step2 = torch.tensor([3, 1, -1], device=dev, dtype=torch.int64)

        cases = (
            ("dense_packed", (256, 1024, 2048), False, False, True),
            ("dense_unpacked", (256, 513, 1024), False, False, False),
            ("overlap", (256, 512, 1024), True, False, False),
            ("channel_contiguous_dst", (256, 512, 1024), False, True, False),
        )
        for name, dims, overlap, channel_contiguous_dst, expect_pack in cases:
            with self.subTest(case=name):
                pairs = []
                for dim in dims:
                    if channel_contiguous_dst:
                        dst = torch.randn(
                            (layers, slots, km1, dim), dtype=torch.bfloat16, device=dev
                        ).transpose(-1, -2)
                    else:
                        dst = torch.randn(
                            (layers, slots, dim, km1), dtype=torch.bfloat16, device=dev
                        )
                    if overlap:
                        shared = torch.randn(
                            (layers, batch, dim, steps + km1 - 1),
                            dtype=torch.bfloat16,
                            device=dev,
                        )
                        src = shared.as_strided(
                            (layers, batch, steps, dim, km1),
                            (
                                shared.stride(0),
                                shared.stride(1),
                                1,
                                shared.stride(2),
                                1,
                            ),
                        )
                    else:
                        src = torch.randn(
                            (layers, batch, steps, dim, km1),
                            dtype=torch.bfloat16,
                            device=dev,
                        )
                    pairs.append((dst, src))

                self.assertEqual(
                    _conv_multi_can_pack(pairs, _conv_multi_is_contiguous(pairs)),
                    expect_pack,
                )
                expect = [dst.clone() for dst, _ in pairs]
                for exp, (_, src) in zip(expect, pairs):
                    for dsts, stps in ((dst1, step1), (dst2, step2)):
                        valid = stps >= 0
                        rows = torch.arange(stps.numel(), device=dev)[valid]
                        exp[:, dsts[valid]] = src[:, rows, stps[valid]]

                fused_conv_window_scatter_multi(pairs, dst1, step1, dst2, step2)
                get_device_module().synchronize()
                for i, (exp, (got, _)) in enumerate(zip(expect, pairs)):
                    torch.testing.assert_close(
                        got, exp, rtol=0, atol=0, msg=f"{name} conv type {i} mismatch"
                    )

    def test_unaligned_window_views(self):
        """Non-8-byte-aligned base pointers and padded row strides fall back cleanly."""
        dev = DEVICE
        layers, slots, batch, steps, dim, km1 = 2, 12, 4, 3, 512, 3
        elem = dim * km1  # 1536, divisible by 4
        dst_idx = torch.tensor([1, 4, 7, 10], device=dev, dtype=torch.int32)
        step_idx = torch.tensor([2, -1, 0, 1], device=dev, dtype=torch.int32)

        # Case 1: non-8-byte-aligned base pointers (+2 bytes offset in BF16 storage).
        raw_dst = torch.full(
            (layers * slots * elem + 2,), -3.0, dtype=torch.bfloat16, device=dev
        )
        raw_src = torch.randn(
            (layers * batch * steps * elem + 2,), dtype=torch.bfloat16, device=dev
        )
        dst = raw_dst[1 : 1 + layers * slots * elem].view(layers, slots, dim, km1)
        src = raw_src[1 : 1 + layers * batch * steps * elem].view(
            layers, batch, steps, dim, km1
        )
        self.assertNotEqual(dst.data_ptr() % 8, 0)
        self.assertNotEqual(src.data_ptr() % 8, 0)
        self.assertFalse(
            _conv_multi_can_pack([(dst, src)], _conv_multi_is_contiguous([(dst, src)]))
        )
        ref_raw_dst = raw_dst.clone()
        ref_dst = ref_raw_dst[1 : 1 + layers * slots * elem].view(
            layers, slots, dim, km1
        )
        valid = step_idx >= 0
        rows = torch.arange(batch, device=dev)[valid]
        ref_dst[:, dst_idx[valid].long()] = src[:, rows, step_idx[valid].long()]
        fused_conv_window_scatter_multi([(dst, src)], dst_idx, step_idx)
        get_device_module().synchronize()
        torch.testing.assert_close(raw_dst, ref_raw_dst, rtol=0, atol=0)

        # Case 2: 8-byte-aligned base pointers with odd (non-multiple-of-4) row/step strides.
        pad_elem = elem + 1
        raw_dst2 = torch.full(
            (layers, slots, pad_elem), -5.0, dtype=torch.bfloat16, device=dev
        )
        raw_src2 = torch.randn(
            (layers, batch, steps, pad_elem), dtype=torch.bfloat16, device=dev
        )
        dst2 = raw_dst2.as_strided(
            (layers, slots, dim, km1),
            (raw_dst2.stride(0), raw_dst2.stride(1), km1, 1),
        )
        src2 = raw_src2.as_strided(
            (layers, batch, steps, dim, km1),
            (raw_src2.stride(0), raw_src2.stride(1), raw_src2.stride(2), km1, 1),
        )
        self.assertEqual(dst2.data_ptr() % 8, 0)
        self.assertNotEqual(dst2.stride(1) % 4, 0)
        self.assertNotEqual(src2.stride(2) % 4, 0)
        self.assertFalse(
            _conv_multi_can_pack(
                [(dst2, src2)], _conv_multi_is_contiguous([(dst2, src2)])
            )
        )
        ref_raw_dst2 = raw_dst2.clone()
        ref_dst2 = ref_raw_dst2.as_strided(dst2.shape, dst2.stride())
        ref_dst2[:, dst_idx[valid].long()] = src2[:, rows, step_idx[valid].long()]
        fused_conv_window_scatter_multi([(dst2, src2)], dst_idx, step_idx)
        get_device_module().synchronize()
        torch.testing.assert_close(raw_dst2, ref_raw_dst2, rtol=0, atol=0)


@unittest.skipUnless(
    DEVICE is not None,
    f"verify scatter needs one of {TRITON_DEVICES}",
)
class TestScatterAfterVerifyZeroWidthConv(CustomTestCase):
    def test_zero_width_conv_pool(self):
        """A model without conv state (Lightning attention) must commit an MTP verify."""
        caches = MambaPool.SpeculativeState(
            conv=[torch.empty(2, 8, 0, 0, dtype=torch.bfloat16, device=DEVICE)],
            temporal=torch.empty(2, 8, 0, device=DEVICE),
            intermediate_ssm=torch.empty(2, 2, 3, 0, device=DEVICE),
            intermediate_conv_window=[
                torch.empty(2, 2, 3, 0, 0, dtype=torch.bfloat16, device=DEVICE)
            ],
        )
        scatter_mamba_states_after_mtp_verify(
            mamba_caches=caches,
            state_indices_tensor=torch.tensor([1, 5], device=DEVICE),
            last_correct_step_indices=torch.tensor([0, 2], device=DEVICE),
            mamba_track_indices=None,
            mamba_steps_to_track=None,
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
