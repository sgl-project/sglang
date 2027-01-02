"""Unit tests for the opt-in selective per-rank safetensors pread loader."""

from __future__ import annotations

import json
import os
import struct
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.model_loader import selective_safetensors as selective_safetensors_mod
from sglang.srt.model_loader.selective_safetensors import (
    _SAFETENSORS_DTYPE_MAP,
    SafetensorMeta,
    SelectiveLoadContext,
    build_rank_ownership_policy,
    parse_safetensors_header,
    selective_safetensors_weights_iterator,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_TORCH_TO_ST_DTYPE = {v: k for k, v in _SAFETENSORS_DTYPE_MAP.items()}


def _write_safetensors(path: str, tensors: dict[str, torch.Tensor]) -> None:
    """Write a standard ``.safetensors`` file without external dependencies."""
    header: dict[str, dict] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, tensor in tensors.items():
        t = tensor.detach().cpu().contiguous()
        nbytes = t.numel() * t.element_size()
        raw = bytes(t.reshape(-1).view(torch.uint8).tolist()) if nbytes > 0 else b""
        header[name] = {
            "dtype": _TORCH_TO_ST_DTYPE[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)


class _PPMissingLayer(nn.Module):
    pass


_PPMissingLayer.__name__ = "PPMissingLayer"


class _DummyMoE(nn.Module):
    def __init__(
        self,
        *,
        layer_id: int,
        ep_rank: int,
        ep_size: int,
        num_experts: int,
        moe_tp_rank: int = 0,
        moe_tp_size: int = 1,
        inter_size: int = 8,
        hidden_size: int = 4,
        global_input_scale: bool = False,
        include_bias: bool = False,
        include_swizzled: bool = False,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.moe_ep_rank = ep_rank
        self.moe_ep_size = ep_size
        self.global_num_experts = num_experts
        self.num_local_experts = num_experts // ep_size
        self.moe_tp_rank = moe_tp_rank
        self.moe_tp_size = moe_tp_size
        self.use_presharded_weights = False
        self.moe_runner_config = SimpleNamespace(is_gated=True)
        shard_inter = inter_size // moe_tp_size
        self.w13_weight = nn.Parameter(
            torch.zeros(self.num_local_experts, 2 * shard_inter, hidden_size)
        )
        self.w2_weight = nn.Parameter(
            torch.zeros(self.num_local_experts, hidden_size, shard_inter)
        )
        if global_input_scale:
            self.w13_input_scale = nn.Parameter(torch.ones(num_experts))
            self.w13_input_scale._sglang_require_global_experts = True
            self.w2_input_scale = nn.Parameter(torch.ones(num_experts))
            self.w2_input_scale._sglang_require_global_experts = True
        if include_bias:
            self.w13_weight_bias = nn.Parameter(
                torch.zeros(self.num_local_experts, 2 * shard_inter)
            )
        if include_swizzled:
            self.w13_weight_scale = nn.Parameter(
                torch.ones(self.num_local_experts, 2 * shard_inter, 1)
            )
            self.w13_blockscale_swizzled = nn.Parameter(
                torch.zeros(self.num_local_experts, 2 * shard_inter, 1)
            )


class _DummyPPModel(nn.Module):
    def __init__(
        self,
        *,
        start_layer: int,
        end_layer: int,
        num_hidden_layers: int,
        ep_rank: int = 0,
        ep_size: int = 1,
        num_experts: int = 4,
        moe_tp_rank: int = 0,
        moe_tp_size: int = 1,
        inter_size: int = 8,
        hidden_size: int = 4,
        global_input_scale: bool = False,
        include_bias: bool = False,
        include_swizzled: bool = False,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=num_hidden_layers, tie_word_embeddings=False
        )
        self.model = nn.Module()
        self.model.start_layer = start_layer
        self.model.end_layer = end_layer
        self.model.embed_tokens = (
            nn.Embedding(8, 4) if start_layer == 0 else _PPMissingLayer()
        )
        self.model.layers = nn.ModuleList(
            [
                (
                    _DummyMoE(
                        layer_id=i,
                        ep_rank=ep_rank,
                        ep_size=ep_size,
                        num_experts=num_experts,
                        moe_tp_rank=moe_tp_rank,
                        moe_tp_size=moe_tp_size,
                        inter_size=inter_size,
                        hidden_size=hidden_size,
                        global_input_scale=global_input_scale,
                        include_bias=include_bias,
                        include_swizzled=include_swizzled,
                    )
                    if start_layer <= i < end_layer
                    else _PPMissingLayer()
                )
                for i in range(num_hidden_layers)
            ]
        )
        self.model.norm = (
            nn.LayerNorm(4) if end_layer == num_hidden_layers else _PPMissingLayer()
        )
        self.lm_head = (
            nn.Linear(4, 8, bias=False)
            if end_layer == num_hidden_layers
            else _PPMissingLayer()
        )


class TestSelectiveSafetensorsPread(unittest.TestCase):
    def test_parse_header_and_all_dtypes_bit_exact(self):
        tensors: dict[str, torch.Tensor] = {}
        for idx, (st_name, dtype) in enumerate(_SAFETENSORS_DTYPE_MAP.items()):
            if dtype == torch.bool:
                t = torch.tensor([[True, False], [False, True]], dtype=dtype)
            elif dtype.is_floating_point:
                vals = torch.tensor([[0.5, 1.0], [1.5, 2.0]], dtype=torch.float32)
                if st_name == "F8_E8M0":
                    t = torch.tensor([[1, 2], [4, 8]], dtype=torch.uint8).view(dtype)
                else:
                    t = vals.to(dtype)
            else:
                t = torch.tensor([[idx + 1, idx + 2], [idx + 3, idx + 4]], dtype=dtype)
            tensors[f"t_{st_name}"] = t
        tensors["scalar_f32"] = torch.tensor(3.25, dtype=torch.float32)
        tensors["empty_f16"] = torch.empty((0, 4), dtype=torch.float16)

        with tempfile.TemporaryDirectory() as tmpdir:
            shard = os.path.join(tmpdir, "all_dtypes.safetensors")
            _write_safetensors(shard, tensors)

            model = nn.Module()
            policy = build_rank_ownership_policy(model)
            ctx = SelectiveLoadContext(policy=policy, strict=False)
            loaded = dict(
                selective_safetensors_weights_iterator(
                    [shard], ctx, max_workers=1, enable_tqdm=False
                )
            )
            self.assertTrue(ctx.stats.completed)
            self.assertEqual(set(loaded), set(tensors))
            for name, expected in tensors.items():
                got = loaded[name]
                self.assertEqual(got.dtype, expected.dtype)
                self.assertEqual(got.shape, expected.shape)
                self.assertEqual(
                    got.reshape(-1).view(torch.uint8).tolist(),
                    expected.reshape(-1).view(torch.uint8).tolist(),
                )

    def test_parse_header_rejects_corrupt_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            too_small = os.path.join(tmpdir, "small.safetensors")
            with open(too_small, "wb") as f:
                f.write(b"123")
            with self.assertRaises(ValueError):
                parse_safetensors_header(too_small)

            bad_len = os.path.join(tmpdir, "bad_len.safetensors")
            with open(bad_len, "wb") as f:
                f.write(struct.pack("<Q", 0))
            with self.assertRaises(ValueError):
                parse_safetensors_header(bad_len)

            bad_offset = os.path.join(tmpdir, "bad_off.safetensors")
            hdr = json.dumps(
                {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 999]}}
            ).encode("utf-8")
            with open(bad_offset, "wb") as f:
                f.write(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 8)
            with self.assertRaises(ValueError):
                parse_safetensors_header(bad_offset)

            bad_size = os.path.join(tmpdir, "bad_size.safetensors")
            hdr2 = json.dumps(
                {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}
            ).encode("utf-8")
            with open(bad_size, "wb") as f:
                f.write(struct.pack("<Q", len(hdr2)) + hdr2 + b"\x00" * 4)
            with self.assertRaises(ValueError):
                parse_safetensors_header(bad_size)

    def test_pp_ep_global_input_scale_and_w13_dim0_slicing(self):
        # Middle PP rank: owns layers [1, 2) out of 3, EP rank 1/2 (experts 2, 3),
        # and moe_tp rank 1/2 (rows [4, 8) of 8x4 w1/w3).
        model = _DummyPPModel(
            start_layer=1,
            end_layer=2,
            num_hidden_layers=3,
            ep_rank=1,
            ep_size=2,
            num_experts=4,
            moe_tp_rank=1,
            moe_tp_size=2,
            inter_size=8,
            hidden_size=4,
            global_input_scale=True,
        )
        policy = build_rank_ownership_policy(model)
        w1_e2 = torch.arange(32, dtype=torch.float32).reshape(8, 4)
        w2_e2 = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        w1_padded = torch.arange(40, dtype=torch.float32).reshape(10, 4)

        tensors = {
            "model.embed_tokens.weight": torch.ones(8, 4),
            "lm_head.weight": torch.ones(8, 4),
            "model.norm.weight": torch.ones(4),
            "model.layers.0.mlp.experts.2.gate_proj.weight": torch.ones(8, 4),
            "model.layers.2.mlp.experts.2.gate_proj.weight": torch.ones(8, 4),
            "model.layers.3.mlp.experts.2.gate_proj.weight": torch.ones(8, 4),
            # Non-local expert 0 on owned layer 1: weight skipped, input_scale kept!
            "model.layers.1.mlp.experts.0.gate_proj.weight": torch.ones(8, 4),
            "model.layers.1.mlp.experts.0.gate_proj.input_scale": torch.tensor(0.25),
            # Owned expert 2 on owned layer 1: w1 sliced dim-0, w2 full, padded full.
            "model.layers.1.mlp.experts.2.gate_proj.weight": w1_e2,
            "model.layers.1.mlp.experts.2.down_proj.weight": w2_e2,
            "model.layers.1.mlp.experts.3.up_proj.weight": w1_padded,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            shard = os.path.join(tmpdir, "pp_ep.safetensors")
            _write_safetensors(shard, tensors)
            ctx = SelectiveLoadContext(policy=policy, strict=False)
            loaded = dict(
                selective_safetensors_weights_iterator(
                    [shard], ctx, max_workers=1, enable_tqdm=False
                )
            )
            self.assertEqual(
                set(loaded),
                {
                    "model.layers.1.mlp.experts.0.gate_proj.input_scale",
                    "model.layers.1.mlp.experts.2.gate_proj.weight",
                    "model.layers.1.mlp.experts.2.down_proj.weight",
                    "model.layers.1.mlp.experts.3.up_proj.weight",
                },
            )
            sliced = loaded["model.layers.1.mlp.experts.2.gate_proj.weight"]
            self.assertEqual(sliced.shape, (4, 4))
            self.assertTrue(torch.equal(sliced, w1_e2[4:8]))
            self.assertEqual(getattr(sliced, "_sglang_presliced_dim0", None), (1, 2))
            # w2 (column-sharded) and mismatched/padded w1 stay read_full.
            self.assertTrue(
                torch.equal(
                    loaded["model.layers.1.mlp.experts.2.down_proj.weight"], w2_e2
                )
            )
            self.assertIsNone(
                getattr(
                    loaded["model.layers.1.mlp.experts.2.down_proj.weight"],
                    "_sglang_presliced_dim0",
                    None,
                )
            )
            self.assertTrue(
                torch.equal(
                    loaded["model.layers.1.mlp.experts.3.up_proj.weight"], w1_padded
                )
            )
            self.assertEqual(ctx.stats.tensors_sliced, 1)
            self.assertEqual(ctx.stats.tensors_skipped, 7)
            self.assertLess(ctx.stats.tensor_bytes_read, ctx.stats.tensor_bytes_total)

    def test_vision_encoder_only_and_mtp_draft_filtering(self):
        vlm_skip = nn.Module()
        vlm_skip._skip_vision = True
        vlm_skip.vision_tower = None
        vlm_skip.mm_projector = None
        vlm_skip.language_model = nn.Module()
        p_skip = build_rank_ownership_policy(vlm_skip, draft_model_idx=1)
        meta = SafetensorMeta("x", "F32", torch.float32, (2, 2), 0, 16, 64)
        self.assertEqual(
            p_skip.decide("vision_tower.w", meta)[0], "skip:vision_skipped"
        )
        self.assertEqual(
            p_skip.decide("model.mtp.layers.0.w", meta)[0], "skip:mtp_other_draft"
        )
        self.assertEqual(p_skip.decide("model.mtp.layers.1.w", meta)[0], "read_full")

        enc_only = nn.Module()
        enc_only.language_model = None
        p_enc = build_rank_ownership_policy(enc_only)
        self.assertEqual(p_enc.decide("vision_tower.w", meta)[0], "read_full")
        self.assertEqual(
            p_enc.decide("model.layers.0.w", meta)[0], "skip:encoder_only_non_vision"
        )

    def test_nextn_eagle_policy_and_deferred_embed_head(self):
        nextn = nn.Module()
        nextn.config = SimpleNamespace(num_hidden_layers=4, tie_word_embeddings=False)
        nextn.model = nn.Module()
        nextn.model.embed_tokens = nn.Embedding(8, 4)
        nextn.model.decoder = _DummyMoE(layer_id=0, ep_rank=0, ep_size=2, num_experts=4)
        nextn.lm_head = nn.Linear(4, 8, bias=False)
        nextn._initialize_nextn_conf = lambda is_nextn=True: SimpleNamespace(
            nextn_layer_id=4
        )

        policy = build_rank_ownership_policy(nextn)
        meta = SafetensorMeta("x", "F32", torch.float32, (2, 2), 0, 16, 64)
        self.assertEqual(
            policy.decide("model.layers.0.self_attn.q.weight", meta)[0],
            "skip:pp_layer_out_of_range",
        )
        self.assertEqual(
            policy.decide("model.layers.4.mlp.experts.0.gate_proj.weight", meta)[0],
            "read_full",
        )
        self.assertEqual(
            policy.decide("model.layers.4.mlp.experts.3.gate_proj.weight", meta)[0],
            "skip:ep_non_local_expert",
        )
        self.assertEqual(
            policy.decide("model.layers.4.shared_head.head.weight", meta)[0],
            "skip:pp_missing_lm_head",
        )
        ctx = SelectiveLoadContext(policy=policy)
        ctx.stats.completed = True
        # Target-shared embed_tokens and lm_head are deferred, so completeness passes.
        ctx.verify_completeness(
            nextn, {"model.decoder.w13_weight", "model.decoder.w2_weight"}
        )

    def test_completeness_fail_closed_aliases_and_swizzled(self):
        model = _DummyPPModel(
            start_layer=0,
            end_layer=1,
            num_hidden_layers=1,
            include_bias=True,
            include_swizzled=True,
        )
        # Alias a parameter attribute to verify id(param) recognition.
        model.model.tied_norm_weight = model.model.norm.weight

        policy = build_rank_ownership_policy(model)
        ctx = SelectiveLoadContext(policy=policy)
        # Incomplete iterator must fail.
        with self.assertRaisesRegex(RuntimeError, "did not finish draining"):
            ctx.verify_completeness(model, set())

        ctx.stats.completed = True
        ctx.stats.tensors_skipped = 2
        # load_weights() returning None when tensors were skipped must fail closed.
        with self.assertRaisesRegex(RuntimeError, "returned None"):
            ctx.verify_completeness(model, None)

        all_required = {
            "model.embed_tokens.weight",
            "model.layers.0.w13_weight",
            "model.layers.0.w2_weight",
            "model.layers.0.w13_weight_scale",
            "model.norm.weight",
            "model.norm.bias",
            "lm_head.weight",
        }
        # Absent w13_weight_bias, derived w13_blockscale_swizzled, and tied alias pass.
        ctx.verify_completeness(model, all_required)

        # Dropping a required parameter must fail closed.
        with self.assertRaisesRegex(RuntimeError, "completeness check FAILED"):
            ctx.verify_completeness(model, all_required - {"lm_head.weight"})

        # Derived swizzled param must NOT be waived if its source scale was not loaded.
        with self.assertRaisesRegex(RuntimeError, "w13_blockscale_swizzled"):
            ctx.verify_completeness(
                model, all_required - {"model.layers.0.w13_weight_scale"}
            )

    def test_mixed_quant_optional_scale_waiver_per_layer(self):
        """Mixed-quant checkpoints waive absent optional scales per layer/kind."""
        model = nn.Module()
        model.model = nn.Module()
        model.model.layers = nn.ModuleDict(
            {
                "0": nn.ModuleDict(
                    {
                        "self_attn": nn.ModuleDict(
                            {
                                "q_proj": nn.Module(),
                            }
                        )
                    }
                ),
                "3": nn.ModuleDict(
                    {
                        "mlp": nn.ModuleDict(
                            {
                                "experts": nn.Module(),
                            }
                        )
                    }
                ),
            }
        )
        q_proj = model.model.layers["0"]["self_attn"]["q_proj"]
        q_proj.weight = nn.Parameter(torch.zeros(4, 4))
        q_proj.input_scale = nn.Parameter(torch.ones(1))
        experts = model.model.layers["3"]["mlp"]["experts"]
        experts.w13_weight = nn.Parameter(torch.zeros(2, 4, 4))
        experts.w13_input_scale = nn.Parameter(torch.ones(2))

        ckpt_tensors = {
            "model.layers.0.self_attn.q_proj.weight": torch.ones(4, 4),
            "model.layers.3.mlp.experts.0.gate_proj.weight": torch.ones(4, 4),
            "model.layers.3.mlp.experts.0.gate_proj.input_scale": torch.tensor(1.0),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            shard = os.path.join(tmpdir, "mixed.safetensors")
            _write_safetensors(shard, ckpt_tensors)
            policy = build_rank_ownership_policy(model)
            ctx = SelectiveLoadContext(policy=policy)
            list(
                selective_safetensors_weights_iterator(
                    [shard], ctx, max_workers=1, enable_tqdm=False
                )
            )
            # Layer 3 expert input_scale was in checkpoint, but layer 0 attention
            # q_proj.input_scale was NOT -> layer 0 input_scale is waived cleanly!
            loaded_ok = {
                "model.layers.0.self_attn.q_proj.weight",
                "model.layers.3.mlp.experts.w13_weight",
                "model.layers.3.mlp.experts.w13_input_scale",
            }
            ctx.verify_completeness(model, loaded_ok)

            # Dropping layer 3 expert w13_input_scale must fail closed (in ckpt).
            with self.assertRaisesRegex(RuntimeError, "w13_input_scale"):
                ctx.verify_completeness(
                    model, loaded_ok - {"model.layers.3.mlp.experts.w13_input_scale"}
                )

            # If layer 0 DOES contain another .input_scale in ckpt, missing
            # layer 0 q_proj.input_scale MUST fail closed.
            ctx.stats.ckpt_optional_scales_seen.add((0, ".input_scale"))
            with self.assertRaisesRegex(RuntimeError, "q_proj.input_scale"):
                ctx.verify_completeness(model, loaded_ok)

    def test_multithread_sliding_window_parity(self):
        model = _DummyPPModel(start_layer=0, end_layer=1, num_hidden_layers=2)
        policy = build_rank_ownership_policy(model)
        with tempfile.TemporaryDirectory() as tmpdir:
            s0 = os.path.join(tmpdir, "s0.safetensors")
            s1 = os.path.join(tmpdir, "s1.safetensors")
            s2 = os.path.join(tmpdir, "s2.safetensors")
            _write_safetensors(s0, {"model.embed_tokens.weight": torch.randn(8, 4)})
            # s1 contains only out-of-range layer 1 -> empty shard skipped completely.
            _write_safetensors(
                s1, {"model.layers.1.mlp.experts.0.gate_proj.weight": torch.randn(8, 4)}
            )
            _write_safetensors(
                s2, {"model.layers.0.mlp.experts.0.gate_proj.weight": torch.randn(8, 4)}
            )
            files = [s0, s1, s2]

            ctx1 = SelectiveLoadContext(policy=policy, strict=False)
            d1 = dict(
                selective_safetensors_weights_iterator(
                    files, ctx1, max_workers=1, enable_tqdm=False
                )
            )
            ctx2 = SelectiveLoadContext(policy=policy, strict=False)
            d2 = dict(
                selective_safetensors_weights_iterator(
                    files,
                    ctx2,
                    max_workers=2,
                    max_inflight_bytes=128,
                    enable_tqdm=False,
                )
            )
            self.assertEqual(set(d1), set(d2))
            for k in d1:
                self.assertTrue(torch.equal(d1[k], d2[k]))
            self.assertEqual(ctx2.stats.files_skipped_empty, 1)

    def test_multithread_budget_releases_after_yielding_current_shard(self):
        model = _DummyPPModel(start_layer=0, end_layer=2, num_hidden_layers=2)
        policy = build_rank_ownership_policy(model)
        with tempfile.TemporaryDirectory() as tmpdir:
            s0 = os.path.join(tmpdir, "s0.safetensors")
            s1 = os.path.join(tmpdir, "s1.safetensors")
            s2 = os.path.join(tmpdir, "s2.safetensors")
            # Equal-sized shards with two tensors each so mid-shard and
            # last-tensor yield boundaries are both exercised.
            tensors_by_shard = [
                (
                    s0,
                    {
                        "model.layers.0.mlp.experts.0.gate_proj.weight": torch.randn(
                            8, 4
                        ),
                        "model.layers.0.mlp.experts.0.up_proj.weight": torch.randn(
                            8, 4
                        ),
                    },
                ),
                (
                    s1,
                    {
                        "model.layers.0.mlp.experts.1.gate_proj.weight": torch.randn(
                            8, 4
                        ),
                        "model.layers.0.mlp.experts.1.up_proj.weight": torch.randn(
                            8, 4
                        ),
                    },
                ),
                (
                    s2,
                    {
                        "model.layers.1.mlp.experts.0.gate_proj.weight": torch.randn(
                            8, 4
                        ),
                        "model.layers.1.mlp.experts.0.up_proj.weight": torch.randn(
                            8, 4
                        ),
                    },
                ),
            ]
            expected: dict[str, torch.Tensor] = {}
            for path, shard_tensors in tensors_by_shard:
                _write_safetensors(path, shard_tensors)
                expected.update(shard_tensors)

            shard_sizes = {p: os.path.getsize(p) for p, _ in tensors_by_shard}
            one_shard_budget = max(shard_sizes.values())
            orig_load = selective_safetensors_mod._load_shard_selective_pread

            # 1) Exact one-shard budget: never prefetch next shard while the
            #    current shard is still yielding, and complete without deadlock.
            started: list[str] = []
            live_bytes = 0
            peak_live_bytes = 0
            lock = threading.Lock()

            def _recording_load(path, *args, **kwargs):
                nonlocal live_bytes, peak_live_bytes
                with lock:
                    started.append(path)
                    live_bytes += shard_sizes[path]
                    peak_live_bytes = max(peak_live_bytes, live_bytes)
                return orig_load(path, *args, **kwargs)

            ctx = SelectiveLoadContext(policy=policy, strict=False)
            with patch.object(
                selective_safetensors_mod,
                "_load_shard_selective_pread",
                side_effect=_recording_load,
            ):
                it = selective_safetensors_weights_iterator(
                    [s0, s1, s2],
                    ctx,
                    max_workers=2,
                    max_inflight_bytes=one_shard_budget,
                    enable_tqdm=False,
                )
                loaded: dict[str, torch.Tensor] = {}
                # 1st tensor of shard 0 (mid-yield): shard 1 must not start.
                k0, v0 = next(it)
                loaded[k0] = v0
                time.sleep(0.02)
                self.assertEqual(started, [s0])

                # 2nd (last) tensor of shard 0: current shard still owns its
                # budget until the iterator advances past shard 0.
                k1, v1 = next(it)
                loaded[k1] = v1
                time.sleep(0.02)
                self.assertEqual(started, [s0])
                with lock:
                    live_bytes -= shard_sizes[s0]

                # Advancing past shard 0 releases s0's budget and loads s1,
                # while keeping s2 blocked until s1 finishes yielding.
                k2, v2 = next(it)
                loaded[k2] = v2
                time.sleep(0.02)
                self.assertEqual(started, [s0, s1])
                k3, v3 = next(it)
                loaded[k3] = v3
                with lock:
                    live_bytes -= shard_sizes[s1]

                for k, v in it:
                    loaded[k] = v

            self.assertEqual(started, [s0, s1, s2])
            self.assertLessEqual(peak_live_bytes, one_shard_budget)
            self.assertTrue(ctx.stats.completed)
            self.assertEqual(set(loaded), set(expected))
            for k, t in expected.items():
                self.assertTrue(torch.equal(loaded[k], t))

            # 2) Sub-shard budget (< 1 shard): still makes forward progress
            #    without deadlock and loads strictly one shard at a time.
            sub_started: list[str] = []

            def _sub_load(path, *args, **kwargs):
                sub_started.append(path)
                return orig_load(path, *args, **kwargs)

            ctx_sub = SelectiveLoadContext(policy=policy, strict=False)
            with patch.object(
                selective_safetensors_mod,
                "_load_shard_selective_pread",
                side_effect=_sub_load,
            ):
                it_sub = selective_safetensors_weights_iterator(
                    [s0, s1, s2],
                    ctx_sub,
                    max_workers=2,
                    max_inflight_bytes=1,
                    enable_tqdm=False,
                )
                first_k, first_v = next(it_sub)
                time.sleep(0.02)
                self.assertEqual(sub_started, [s0])
                loaded_sub = {first_k: first_v, **dict(it_sub)}

            self.assertEqual(sub_started, [s0, s1, s2])
            self.assertEqual(set(loaded_sub), set(expected))

            # 3) Two-shard budget: s1 prefetches concurrently while s0 yields,
            #    but s2 waits until s0 finishes yielding and releases its budget.
            two_started: list[str] = []
            s1_started = threading.Event()

            def _two_load(path, *args, **kwargs):
                with lock:
                    two_started.append(path)
                if path == s1:
                    s1_started.set()
                return orig_load(path, *args, **kwargs)

            ctx_two = SelectiveLoadContext(policy=policy, strict=False)
            with patch.object(
                selective_safetensors_mod,
                "_load_shard_selective_pread",
                side_effect=_two_load,
            ):
                it_two = selective_safetensors_weights_iterator(
                    [s0, s1, s2],
                    ctx_two,
                    max_workers=2,
                    max_inflight_bytes=shard_sizes[s0] + shard_sizes[s1],
                    enable_tqdm=False,
                )
                first_k, first_v = next(it_two)
                self.assertTrue(s1_started.wait(timeout=5.0))
                time.sleep(0.02)
                with lock:
                    self.assertEqual(set(two_started), {s0, s1})
                    self.assertEqual(len(two_started), 2)
                loaded_two = {first_k: first_v, **dict(it_two)}

            self.assertEqual(set(two_started), {s0, s1, s2})
            self.assertEqual(len(two_started), 3)
            self.assertEqual(set(loaded_two), set(expected))

    def test_loader_validated_weights_and_default_off(self):
        from sglang.srt.environ import envs
        from sglang.srt.model_loader.loader import (
            DefaultModelLoader,
            _load_validated_weights,
        )

        self.assertFalse(envs.SGLANG_SELECTIVE_SAFETENSORS_PREAD.default)

        class _FakeModel(nn.Module):
            def __init__(self, fail_load: bool = False) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(2, 2))
                self.missing = nn.Parameter(torch.zeros(2, 2))
                self._fail_load = fail_load

            def load_weights(self, weights):
                if self._fail_load:
                    raise ValueError("boom")
                return {"weight"}

        # 1) Missing param raises AND pops _sglang_selective_load_ctxs cleanly.
        m1 = _FakeModel()
        ctx1 = SelectiveLoadContext(policy=build_rank_ownership_policy(m1))
        ctx1.stats.completed = True
        m1._sglang_selective_load_ctxs = [ctx1]
        with self.assertRaisesRegex(RuntimeError, "missing"):
            _load_validated_weights(m1, [])
        self.assertFalse(hasattr(m1, "_sglang_selective_load_ctxs"))

        # 2) Exception in load_weights still cleans up _sglang_selective_load_ctxs.
        m2 = _FakeModel(fail_load=True)
        ctx2 = SelectiveLoadContext(policy=build_rank_ownership_policy(m2))
        m2._sglang_selective_load_ctxs = [ctx2]
        with self.assertRaisesRegex(ValueError, "boom"):
            _load_validated_weights(m2, [])
        self.assertFalse(hasattr(m2, "_sglang_selective_load_ctxs"))

        # 3) Prefetch=True + disable_mmap=False + PREAD=1 keeps DEFAULT_NUM_THREADS.
        load_cfg = SimpleNamespace(
            load_format="auto",
            model_loader_extra_config={},
            draft_model_idx=None,
        )
        loader = DefaultModelLoader(load_cfg)
        src = SimpleNamespace(
            model_or_path="/tmp/fake",
            revision=None,
            prefix="",
            fall_back_to_pt=False,
            allow_patterns_overrides=None,
            safetensors_index_file=None,
            model_config=None,
        )
        resolved = SimpleNamespace(
            hf_folder="/tmp/fake",
            weight_files=["/tmp/fake/a.safetensors"],
            use_safetensors=True,
        )
        fake_runtime_model = SimpleNamespace(
            weight_loader_disable_mmap=False,
            weight_loader_prefetch_checkpoints=True,
            weight_loader_prefetch_num_threads=4,
            weight_loader_drop_cache_after_load=False,
        )
        captured = {}

        def _fake_selective_iter(*args, **kwargs):
            captured["max_workers"] = kwargs["max_workers"]
            return iter(()), SimpleNamespace()

        sel_target = (
            "sglang.srt.model_loader.loader."
            "selective_pread_safetensors_weights_iterator"
        )
        with (
            patch(
                "sglang.srt.model_loader.loader.get_model",
                return_value=fake_runtime_model,
            ),
            patch(sel_target, side_effect=_fake_selective_iter) as mock_sel,
            patch.object(
                envs.SGLANG_SELECTIVE_SAFETENSORS_PREAD, "get", return_value=True
            ),
        ):
            list(
                loader._get_weights_iterator(
                    src, resolved_source=resolved, model=nn.Module()
                )
            )
        self.assertEqual(mock_sel.call_count, 1)
        self.assertEqual(
            captured["max_workers"], DefaultModelLoader.DEFAULT_NUM_THREADS
        )

        # 4) Default-OFF makes zero calls to selective pread.
        with (
            patch(
                "sglang.srt.model_loader.loader.get_model",
                return_value=fake_runtime_model,
            ),
            patch(sel_target, side_effect=_fake_selective_iter) as mock_sel_off,
            patch(
                "sglang.srt.model_loader.loader.safetensors_weights_iterator",
                return_value=iter(()),
            ) as mock_stock,
            patch.object(
                envs.SGLANG_SELECTIVE_SAFETENSORS_PREAD, "get", return_value=False
            ),
        ):
            m_off = nn.Module()
            list(
                loader._get_weights_iterator(src, resolved_source=resolved, model=m_off)
            )
        self.assertEqual(mock_sel_off.call_count, 0)
        self.assertEqual(mock_stock.call_count, 1)
        self.assertFalse(hasattr(m_off, "_sglang_selective_load_ctxs"))

    def test_glm_nextn_ptpc_preserves_presliced_dim0(self):
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.models.glm4_moe import GlmMoeDsaForCausalLMNextN

        class _FakeNextN(GlmMoeDsaForCausalLMNextN):
            def __init__(self):
                nn.Module.__init__(self)
                self.config = SimpleNamespace(num_hidden_layers=40)
                self.quant_config = object()

        class _FakeFusedMoE(FusedMoE):
            def __init__(self):
                nn.Module.__init__(self)
                self.moe_tp_rank = 1
                self.moe_tp_size = 2
                self.use_padded_loading = False
                self.use_presharded_weights = False
                self.quant_method = None
                self.scheme = None
                self.moe_runner_config = SimpleNamespace(is_gated=True)

        nextn = _FakeNextN()

        torch.manual_seed(0)
        full_w = torch.randn((4, 8), dtype=torch.bfloat16) + 1.5
        half_rank1 = full_w[2:4].clone()
        half_rank1._sglang_presliced_dim0 = (1, 2)
        down_w = torch.randn((8, 4), dtype=torch.bfloat16)

        with patch(
            "sglang.srt.models.glm4_moe.should_apply_glm_nextn_moe_ptpc",
            return_value=True,
        ):
            full_out = dict(
                nextn._maybe_quant_glm_nextn_moe_to_ptpc(
                    [("model.layers.40.mlp.experts.0.gate_proj.weight", full_w)]
                )
            )
            sliced_out = dict(
                nextn._maybe_quant_glm_nextn_moe_to_ptpc(
                    [
                        ("model.layers.40.mlp.experts.0.gate_proj.weight", half_rank1),
                        ("model.layers.40.mlp.experts.0.down_proj.weight", down_w),
                    ]
                )
            )

        w_key = "model.layers.40.mlp.experts.0.gate_proj.weight"
        s_key = "model.layers.40.mlp.experts.0.gate_proj.weight_scale"
        d_key = "model.layers.40.mlp.experts.0.down_proj.weight"
        self.assertEqual(
            getattr(sliced_out[w_key], "_sglang_presliced_dim0", None), (1, 2)
        )
        self.assertEqual(
            getattr(sliced_out[s_key], "_sglang_presliced_dim0", None), (1, 2)
        )
        self.assertIsNone(getattr(sliced_out[d_key], "_sglang_presliced_dim0", None))

        # Feed into FusedMoE._load_w13 at TP=2 rank=1 and assert zero double-slicing.
        moe = _FakeFusedMoE()

        w13_buf = torch.zeros((4, 8), dtype=torch.float8_e4m3fn)
        s13_buf = torch.zeros((4,), dtype=torch.float32)
        moe._load_w13(
            expert_data=w13_buf,
            shard_dim=0,
            shard_id="w1",
            loaded_weight=sliced_out[w_key],
        )
        moe._load_w13(
            expert_data=s13_buf,
            shard_dim=0,
            shard_id="w1",
            loaded_weight=sliced_out[s_key],
        )
        self.assertTrue(
            torch.equal(
                w13_buf[:2].view(torch.uint8), full_out[w_key][2:4].view(torch.uint8)
            )
        )
        self.assertTrue(torch.equal(s13_buf[:2], full_out[s_key][2:4]))

    def test_sliced_only_none_rejected_and_online_fp8_scales_waived(self):
        # 1) TP-only slicing with 0 skipped tensors still fails closed when
        #    load_weights() returns None.
        m_tp = nn.Module()
        m_tp.w = nn.Parameter(torch.empty((4, 4)))
        ctx_tp = SelectiveLoadContext(policy=build_rank_ownership_policy(m_tp))
        ctx_tp.stats.completed = True
        ctx_tp.stats.tensors_skipped = 0
        ctx_tp.stats.tensors_sliced = 2
        with self.assertRaisesRegex(RuntimeError, "sliced 2"):
            ctx_tp.verify_completeness(m_tp, None)

        # 2) Online FP8 quantization (is_checkpoint_fp8_serialized=False) waives
        #    derived weight_scale params when paired weights loaded, while
        #    serialized FP8 checkpoints still fail closed if scales are missing.
        for serialized, should_pass in ((False, True), (True, False)):
            m_fp8 = nn.Module()
            exp = nn.Module()
            exp.quant_method = SimpleNamespace(
                quant_config=SimpleNamespace(is_checkpoint_fp8_serialized=serialized)
            )
            exp.w13_weight = nn.Parameter(torch.empty((2, 4, 4)))
            exp.w2_weight = nn.Parameter(torch.empty((2, 4, 4)))
            exp.w13_weight_scale = nn.Parameter(torch.empty((2,)))
            exp.w2_weight_scale = nn.Parameter(torch.empty((2,)))
            m_fp8.experts = exp
            ctx = SelectiveLoadContext(policy=build_rank_ownership_policy(m_fp8))
            ctx.stats.completed = True
            loaded = {"experts.w13_weight", "experts.w2_weight"}
            if should_pass:
                ctx.verify_completeness(m_fp8, loaded)
            else:
                with self.assertRaisesRegex(RuntimeError, "missing=2"):
                    ctx.verify_completeness(m_fp8, loaded)

    def test_eplb_redundant_experts_uses_logical_expert_count(self):
        # 4 logical routed experts + 2 EPLB redundant replicas = 6 physical routed slots,
        # plus 1 fused shared expert (checkpoint logical expert id 4).
        logical_to_phys = {0: [0, 4], 1: [1], 2: [2, 5], 3: [3]}

        class _FakeEplbMeta:
            num_logical_experts = 4

        class _FakeEplbMoE(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer_id = 0
                self.uses_expert_location = True
                self._num_global_routed = 6  # physical routed count > logical count
                self.num_fused_shared_experts = 1
                self._has_fused_shared = True
                self.moe_ep_rank = 0
                self.moe_ep_size = 2
                self.num_local_experts = 4  # 3 local routed + 1 shared
                self.w13_weight = nn.Parameter(torch.empty((4, 8, 4)))
                self.w2_weight = nn.Parameter(torch.empty((4, 4, 4)))

            def _weight_loader_expert_ids(self, param, expert_id: int):
                if expert_id == 4:
                    yield 3  # fused shared slot on rank 0
                    return
                if expert_id < 0 or expert_id >= 4:
                    raise IndexError(f"logical expert {expert_id} out of range")
                for phys in logical_to_phys[expert_id]:
                    if 0 <= phys < 3:
                        yield phys

        class _FakeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(num_hidden_layers=1)
                self.model = nn.Module()
                layer0 = nn.Module()
                layer0.mlp = nn.Module()
                layer0.mlp.experts = _FakeEplbMoE()
                self.model.layers = nn.ModuleList([layer0])

        m = _FakeModel()
        with patch(
            "sglang.srt.eplb.expert_location.get_global_expert_location_metadata",
            return_value=_FakeEplbMeta(),
        ):
            policy = build_rank_ownership_policy(m)

        # Rank 0 owns physical routed 0,1,2 -> logical 0,1,2 + fused shared 4 (not logical 3).
        self.assertEqual(policy.layer_moe[0].owned_experts, frozenset({0, 1, 2, 4}))

    def test_non_lite_glm4_nextn_ownership_and_completeness(self):
        from sglang.srt.models.glm4_moe import Glm4MoeForCausalLM

        class _FakeGlm4NextN(nn.Module):
            _get_nextn_layer_id = Glm4MoeForCausalLM._get_nextn_layer_id

            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(
                    num_hidden_layers=40,
                    num_nextn_predict_layers=1,
                )
                self.model = nn.Module()
                self.model.embed_tokens = nn.Module()
                self.model.embed_tokens.weight = nn.Parameter(torch.empty((8, 4)))
                self.model.decoder = nn.Module()
                self.model.decoder.w13_weight = nn.Parameter(torch.empty((2, 8, 4)))
                self.model.decoder.w2_weight = nn.Parameter(torch.empty((2, 4, 4)))
                self.lm_head = nn.Module()
                self.lm_head.weight = nn.Parameter(torch.empty((8, 4)))

        nextn = _FakeGlm4NextN()
        self.assertFalse(hasattr(nextn, "_initialize_nextn_conf"))
        policy = build_rank_ownership_policy(nextn)
        meta = SafetensorMeta(
            name="x",
            dtype_str="BF16",
            torch_dtype=torch.bfloat16,
            shape=(4, 4),
            data_begin=0,
            data_end=32,
            data_base=16,
        )
        self.assertEqual(policy.start_layer, 40)
        self.assertEqual(policy.end_layer, 41)
        self.assertIsNone(policy.num_hidden_layers)
        self.assertEqual(
            policy.decide("model.layers.40.mlp.experts.0.gate_proj.weight", meta)[0],
            "read_full",
        )
        self.assertEqual(
            policy.decide("model.layers.39.mlp.experts.0.gate_proj.weight", meta)[0],
            "skip:pp_layer_out_of_range",
        )
        self.assertEqual(
            policy.decide("model.layers.40.shared_head.head.weight", meta)[0],
            "skip:pp_missing_lm_head",
        )
        self.assertEqual(
            policy.decide("model.layers.40.embed_tokens.weight", meta)[0],
            "skip:pp_missing_embed",
        )
        ctx = SelectiveLoadContext(policy=policy)
        ctx.stats.completed = True
        ctx.verify_completeness(
            nextn, {"model.decoder.w13_weight", "model.decoder.w2_weight"}
        )


if __name__ == "__main__":
    unittest.main()
