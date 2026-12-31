"""Ascend NPU DFlash/DFlash2 ModelSlim QuaRot coordinate adaptation invariants.

Guards:
- Target/draft QuaRot detection (sidecar, inline HF quantization_config, Hub cache/fetch,
  and path containment) never silently misaligns an already-rotated draft.
- Load-time FC folding, borrowed embedding unrotation, standalone mask rotation, and
  target-only lm_head rotation preserve mathematical equivalence in the draft basis.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import Qwen3Config

from sglang.srt.hardware_backend.npu.dflash_quarot import (
    DFlashQuaRotConfig,
    build_dflash_quarot_config,
    dflash_quarot_scope,
    fold_dflash_quarot_fc,
    get_dflash_quarot_config,
    load_dflash_quarot_matrix,
    parse_dflash_quarot_mode,
    validate_dflash_quarot_draft_loader,
)
from sglang.srt.models.dflash import DFlash2DraftModel, DFlashDraftModel
from sglang.srt.speculative.dflash_worker_v2 import (
    _DflashDraftSampler,
    build_draft_noise_embedding,
    rotate_hidden_for_eager_sampling_head,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_npu_ci(est_time=5, suite="extra-a-test-npu")


def _random_orthogonal(dim: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    mat = torch.randn((dim, dim), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat)
    return q.contiguous()


def _make_model_config(
    model_path: str | Path,
    *,
    revision: str | None = None,
    quantization: str | None = None,
    hf_config=None,
    hf_text_config=None,
):
    return SimpleNamespace(
        model_path=str(model_path),
        revision=revision,
        quantization=quantization,
        hf_config=hf_config,
        hf_text_config=hf_text_config,
    )


def _make_target_mocks(
    model_dir: Path,
    *,
    hidden_size: int = 16,
    is_modelslim: bool = True,
    description: dict | None = None,
):
    target_model_config = _make_model_config(
        model_dir,
        hf_text_config=SimpleNamespace(hidden_size=hidden_size),
    )
    if is_modelslim:
        quant_config = SimpleNamespace(
            get_name=lambda: "modelslim",
            quant_description=description if description is not None else {},
        )
    else:
        quant_config = None
    target_model = SimpleNamespace(quant_config=quant_config)
    return target_model_config, target_model


def _make_real_dflash_model(
    *,
    hidden_size: int = 16,
    vocab_size: int = 64,
    num_target_layers: int = 2,
    has_own_lm_head: bool = False,
    selector: bool = False,
    mask_embedding: bool = False,
    use_own_embed: bool = False,
    quarot_q: torch.Tensor | None = None,
    quarot_config: DFlashQuaRotConfig | None = None,
):
    dflash_cfg = {"target_layer_ids": list(range(num_target_layers))}
    if selector:
        dflash_cfg["selector_rank"] = 4
        dflash_cfg["selector_top_k"] = 4
    if mask_embedding:
        dflash_cfg["mask_embedding"] = True
    config = Qwen3Config(
        hidden_size=hidden_size,
        num_hidden_layers=1,
        vocab_size=vocab_size,
        has_own_lm_head=has_own_lm_head,
        dflash_config=dflash_cfg,
    )
    model_cls = DFlash2DraftModel if selector else DFlashDraftModel
    with patch.object(DFlashDraftModel, "decoder_layer_cls") as layer_cls:
        layer = nn.Module()
        layer.self_attn = nn.Identity()
        layer_cls.return_value = layer
        model = model_cls(config)
    if use_own_embed:
        model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
    else:
        model.embed_tokens = None
    if quarot_config is not None:
        model._dflash_quarot_config = quarot_config
    if quarot_q is not None:
        model.register_buffer("_quarot_q", quarot_q, persistent=False)
    return model


class TestNpuDFlashQuaRot(CustomTestCase):
    def setUp(self):
        self.enterContext(published_topology())

    def test_config_is_frozen_msgspec_struct(self):
        cfg = DFlashQuaRotConfig("/tmp/q.safetensors", 16, "/tmp/target")
        self.assertIsInstance(cfg, msgspec.Struct)
        self.assertEqual(cfg.mode, "auto")
        with self.assertRaises(AttributeError):
            cfg.mode = "on"

    def test_parse_mode(self):
        self.assertEqual(parse_dflash_quarot_mode(None), "auto")
        self.assertEqual(parse_dflash_quarot_mode("auto"), "auto")
        for truthy in ("1", "true", "True", "yes", "on", "force"):
            self.assertEqual(parse_dflash_quarot_mode(truthy), "on")
        for falsy in ("0", "false", "False", "no", "off"):
            self.assertEqual(parse_dflash_quarot_mode(falsy), "off")
        with self.assertRaises(ValueError):
            parse_dflash_quarot_mode("maybe")

    def test_scope_sets_and_resets_contextvar(self):
        self.assertIsNone(get_dflash_quarot_config())
        cfg = DFlashQuaRotConfig("/tmp/q.safetensors", 16, "/tmp/target")
        with dflash_quarot_scope(cfg):
            self.assertIs(get_dflash_quarot_config(), cfg)
        self.assertIsNone(get_dflash_quarot_config())

    def test_validate_loader(self):
        validate_dflash_quarot_draft_loader(load_format="auto")
        validate_dflash_quarot_draft_loader(load_format="safetensors")
        validate_dflash_quarot_draft_loader(load_format="fastsafetensors")
        with self.assertRaises(ValueError):
            validate_dflash_quarot_draft_loader(load_format="dummy")
        with self.assertRaises(ValueError):
            validate_dflash_quarot_draft_loader(
                load_format="auto", weight_cache_mode="ipc"
            )

    def test_build_config_auto_explicit_and_empty_optional_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            target_dir = Path(tmp) / "target"
            (target_dir / "optional").mkdir(parents=True)
            q = _random_orthogonal(16, seed=7)
            q_path = target_dir / "optional" / "quarot.safetensors"
            save_file({"global_rotation": q}, str(q_path))

            # Case 1: explicit rotation_map entry
            desc_explicit = {
                "is_rot_used": True,
                "optional": {
                    "quarot": {
                        "rotation_map": {
                            "global_rotation": "optional/quarot.safetensors"
                        }
                    }
                },
            }
            cfg, model = _make_target_mocks(target_dir, description=desc_explicit)
            res = build_dflash_quarot_config(
                device="npu:0", mode="auto", target_model_config=cfg, target_model=model
            )
            self.assertIsNotNone(res)
            self.assertEqual(Path(res.rotation_path), q_path.resolve())
            self.assertEqual(res.hidden_size, 16)

            # Case 2: empty optional: {} fallback (official GLM-5.3-w8a8 layout)
            desc_empty_opt = {"is_rot_used": True, "optional": {}}
            cfg2, model2 = _make_target_mocks(target_dir, description=desc_empty_opt)
            res2 = build_dflash_quarot_config(
                device="npu", mode="auto", target_model_config=cfg2, target_model=model2
            )
            self.assertIsNotNone(res2)
            self.assertEqual(Path(res2.rotation_path), q_path.resolve())

            # Case 3: disabled on non-NPU or mode=off
            self.assertIsNone(
                build_dflash_quarot_config(
                    device="cuda:0",
                    mode="auto",
                    target_model_config=cfg2,
                    target_model=model2,
                )
            )
            self.assertIsNone(
                build_dflash_quarot_config(
                    device="npu:0",
                    mode="off",
                    target_model_config=cfg2,
                    target_model=model2,
                )
            )

            # Case 4a: auto-skip (with warning) when draft declares is_rot_used=True
            # without an inspectable global_rotation artifact
            draft_dir = Path(tmp) / "draft_rot"
            draft_dir.mkdir()
            (draft_dir / "quant_model_description.json").write_text(
                json.dumps({"is_rot_used": True}), encoding="utf-8"
            )
            draft_cfg = _make_model_config(draft_dir)
            self.assertIsNone(
                build_dflash_quarot_config(
                    device="npu:0",
                    mode="auto",
                    target_model_config=cfg2,
                    target_model=model2,
                    draft_model_config=draft_cfg,
                )
            )

            # Case 4b: auto-skip when draft has the same global_rotation matrix
            draft_aligned_dir = Path(tmp) / "draft_rot_aligned"
            (draft_aligned_dir / "optional").mkdir(parents=True)
            (draft_aligned_dir / "quant_model_description.json").write_text(
                json.dumps({"is_rot_used": True}), encoding="utf-8"
            )
            save_file(
                {"global_rotation": q},
                str(draft_aligned_dir / "optional" / "quarot.safetensors"),
            )
            self.assertIsNone(
                build_dflash_quarot_config(
                    device="npu:0",
                    mode="auto",
                    target_model_config=cfg2,
                    target_model=model2,
                    draft_model_config=_make_model_config(draft_aligned_dir),
                )
            )

            # Case 4c: raise when draft declares is_rot_used=True with a different
            # global_rotation basis than the target
            draft_mismatch_dir = Path(tmp) / "draft_rot_mismatch"
            (draft_mismatch_dir / "optional").mkdir(parents=True)
            (draft_mismatch_dir / "quant_model_description.json").write_text(
                json.dumps({"is_rot_used": True}), encoding="utf-8"
            )
            q_other = _random_orthogonal(16, seed=99)
            save_file(
                {"global_rotation": q_other},
                str(draft_mismatch_dir / "optional" / "quarot.safetensors"),
            )
            with self.assertRaises(ValueError):
                build_dflash_quarot_config(
                    device="npu:0",
                    mode="auto",
                    target_model_config=cfg2,
                    target_model=model2,
                    draft_model_config=_make_model_config(draft_mismatch_dir),
                )

            # Case 4d: resolve HF Hub draft model ID via snapshot_download(local_files_only=True)
            with patch(
                "huggingface_hub.snapshot_download",
                return_value=str(draft_aligned_dir),
            ) as mock_snap:
                self.assertIsNone(
                    build_dflash_quarot_config(
                        device="npu:0",
                        mode="auto",
                        target_model_config=cfg2,
                        target_model=model2,
                        draft_model_config=_make_model_config(
                            "org/rotated-draft-hub-id",
                            revision="main",
                        ),
                    )
                )
                mock_snap.assert_called_once_with(
                    "org/rotated-draft-hub-id",
                    revision="main",
                    local_files_only=True,
                )

            # Case 4e: absent referenced draft rotation file is treated as unverified
            draft_missing_rot_dir = Path(tmp) / "draft_rot_missing_file"
            draft_missing_rot_dir.mkdir()
            (draft_missing_rot_dir / "quant_model_description.json").write_text(
                json.dumps(
                    {
                        "is_rot_used": True,
                        "optional": {
                            "quarot": {
                                "rotation_map": {
                                    "global_rotation": "optional/missing.safetensors"
                                }
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNone(
                build_dflash_quarot_config(
                    device="npu:0",
                    mode="auto",
                    target_model_config=cfg2,
                    target_model=model2,
                    draft_model_config=_make_model_config(draft_missing_rot_dir),
                )
            )

            # Case 5: reject path traversal
            desc_escape = {
                "is_rot_used": True,
                "optional": {
                    "quarot": {"rotation_map": {"global_rotation": "../evil.safetensors"}}
                },
            }
            (Path(tmp) / "evil.safetensors").write_bytes(q_path.read_bytes())
            cfg_esc, model_esc = _make_target_mocks(target_dir, description=desc_escape)
            with self.assertRaises(ValueError):
                build_dflash_quarot_config(
                    device="npu:0",
                    mode="on",
                    target_model_config=cfg_esc,
                    target_model=model_esc,
                )

    def test_inline_hf_quantization_config_rotation_metadata_without_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            target_dir = Path(tmp) / "target"
            (target_dir / "optional").mkdir(parents=True)
            q = _random_orthogonal(16, seed=17)
            q_other = _random_orthogonal(16, seed=71)
            save_file(
                {"global_rotation": q},
                str(target_dir / "optional" / "quarot.safetensors"),
            )
            target_cfg, target_model = _make_target_mocks(
                target_dir, description={"is_rot_used": True, "optional": {}}
            )

            inline_rot_quant = {
                "quant_method": "modelslim",
                "is_rot_used": True,
                "optional": {
                    "quarot": {
                        "rotation_map": {
                            "global_rotation": "rot/custom_quarot.safetensors"
                        }
                    }
                },
            }

            # 1. Local already-rotated draft declaring inline quantization_config
            # with NO quant_model_description.json sidecar: auto skips cleanly.
            draft_inline_aligned = Path(tmp) / "draft_inline_aligned"
            (draft_inline_aligned / "rot").mkdir(parents=True)
            save_file(
                {"global_rotation": q},
                str(draft_inline_aligned / "rot" / "custom_quarot.safetensors"),
            )
            aligned_hf = Qwen3Config(
                hidden_size=16, quantization_config=inline_rot_quant
            )
            self.assertIsNone(
                build_dflash_quarot_config(
                    device="npu:0",
                    mode="auto",
                    target_model_config=target_cfg,
                    target_model=target_model,
                    draft_model_config=_make_model_config(
                        draft_inline_aligned,
                        quantization="modelslim",
                        hf_config=aligned_hf,
                    ),
                )
            )

            # 2. Local inline rotated draft with mismatched global_rotation raises.
            draft_inline_mismatch = Path(tmp) / "draft_inline_mismatch"
            (draft_inline_mismatch / "rot").mkdir(parents=True)
            save_file(
                {"global_rotation": q_other},
                str(draft_inline_mismatch / "rot" / "custom_quarot.safetensors"),
            )
            with self.assertRaises(ValueError):
                build_dflash_quarot_config(
                    device="npu:0",
                    mode="auto",
                    target_model_config=target_cfg,
                    target_model=target_model,
                    draft_model_config=_make_model_config(
                        draft_inline_mismatch,
                        quantization="modelslim",
                        hf_config=aligned_hf,
                    ),
                )

            # 3. Local inline rotated draft without the referenced rotation file
            # is treated as unverified (auto skips rather than assuming unrotated).
            draft_inline_missing = Path(tmp) / "draft_inline_missing"
            draft_inline_missing.mkdir()
            self.assertIsNone(
                build_dflash_quarot_config(
                    device="npu:0",
                    mode="auto",
                    target_model_config=target_cfg,
                    target_model=target_model,
                    draft_model_config=_make_model_config(
                        draft_inline_missing,
                        quantization="modelslim",
                        hf_config=aligned_hf,
                    ),
                )
            )

            # 4. Incomplete inline stub (only quant_method="modelslim") still
            # falls back to quant_model_description.json sidecar.
            draft_stub_with_sidecar = Path(tmp) / "draft_stub_sidecar"
            (draft_stub_with_sidecar / "optional").mkdir(parents=True)
            (draft_stub_with_sidecar / "quant_model_description.json").write_text(
                json.dumps({"is_rot_used": True}), encoding="utf-8"
            )
            save_file(
                {"global_rotation": q},
                str(draft_stub_with_sidecar / "optional" / "quarot.safetensors"),
            )
            stub_hf = Qwen3Config(
                hidden_size=16, quantization_config={"quant_method": "modelslim"}
            )
            self.assertIsNone(
                build_dflash_quarot_config(
                    device="npu:0",
                    mode="auto",
                    target_model_config=target_cfg,
                    target_model=target_model,
                    draft_model_config=_make_model_config(
                        draft_stub_with_sidecar,
                        quantization="modelslim",
                        hf_config=stub_hf,
                    ),
                )
            )

    def test_fold_fc_mathematical_equivalence_full_and_tp_sliced(self):
        with tempfile.TemporaryDirectory() as tmp:
            h, k = 32, 3
            q = _random_orthogonal(h, seed=42)
            q_path = Path(tmp) / "quarot.safetensors"
            save_file({"global_rotation": q}, str(q_path))
            cfg = DFlashQuaRotConfig(str(q_path), h, tmp)

            gen = torch.Generator().manual_seed(123)
            fc_w = torch.randn((h, k * h), generator=gen, dtype=torch.bfloat16)
            hs = [
                torch.randn((5, h), generator=gen, dtype=torch.bfloat16)
                for _ in range(k)
            ]
            # Unrotated target context features vs rotated (h_i @ Q)
            unrot_concat = torch.cat(hs, dim=-1)
            rot_concat = torch.cat(
                [(x.float() @ q).to(torch.bfloat16) for x in hs], dim=-1
            )

            # Full FC folding
            folded = fold_dflash_quarot_fc(fc_w, cfg)
            self.assertEqual(folded.shape, fc_w.shape)
            self.assertEqual(folded.dtype, torch.bfloat16)
            ref = torch.nn.functional.linear(unrot_concat.float(), fc_w.float())
            got = torch.nn.functional.linear(rot_concat.float(), folded.float())
            self.assertLess((got - ref).abs().max().item(), 0.08)

            # TP-column-sliced FC folding (e.g., 1/4 rows)
            sliced = fc_w[8:16].contiguous()
            folded_slice = fold_dflash_quarot_fc(sliced, cfg)
            self.assertEqual(folded_slice.shape, (8, k * h))
            got_slice = torch.nn.functional.linear(
                rot_concat.float(), folded_slice.float()
            )
            self.assertLess((got_slice - ref[:, 8:16]).abs().max().item(), 0.08)

    def test_embed_unrotate_and_compute_candidates_rotate_only_lm_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            h = 16
            q = _random_orthogonal(h, seed=99)
            q_path = Path(tmp) / "quarot.safetensors"
            save_file({"global_rotation": q}, str(q_path))
            cfg = DFlashQuaRotConfig(str(q_path), h, tmp)
            q_bf16 = load_dflash_quarot_matrix(cfg, device="cpu", dtype=torch.bfloat16)

            model = _make_real_dflash_model(
                hidden_size=h, selector=True, quarot_q=q_bf16
            )
            model.lm_head = object()

            # Embed round-trip: (e @ Q) -> unrotate_target_embeds -> e
            e = torch.randn((4, h), dtype=torch.bfloat16)
            e_rot = (e.float() @ q).to(torch.bfloat16)
            e_unrot = model.unrotate_target_embeds(e_rot)
            self.assertLess((e_unrot.float() - e.float()).abs().max().item(), 0.05)

            # compute_candidates passes hidden @ Q to candidate_topk without mutating hidden
            captured = {}

            def fake_topk(hidden_arg, lm_head_arg, top_k_arg, **kwargs):
                captured["hidden"] = hidden_arg.clone()
                return (
                    torch.zeros((hidden_arg.shape[0], top_k_arg), dtype=torch.long),
                    torch.zeros((hidden_arg.shape[0], top_k_arg), dtype=torch.float32),
                    None,
                )

            draft_h = torch.randn((6, h), dtype=torch.bfloat16)
            draft_h_orig = draft_h.clone()
            with patch(
                "sglang.srt.models.dflash.candidate_topk", side_effect=fake_topk
            ):
                model.compute_candidates(draft_h)
            self.assertTrue(torch.equal(draft_h, draft_h_orig))
            expected_rot = torch.matmul(draft_h, q_bf16)
            self.assertTrue(torch.allclose(captured["hidden"], expected_rot))

    def test_build_config_honors_download_dir_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom_snapshot = Path(tmp) / "custom_cache" / "target_snap"
            (custom_snapshot / "optional").mkdir(parents=True)
            default_snapshot = Path(tmp) / "default_cache" / "target_snap"
            default_snapshot.mkdir(parents=True)

            q = _random_orthogonal(16, seed=13)
            q_path = custom_snapshot / "optional" / "quarot.safetensors"
            save_file({"global_rotation": q}, str(q_path))

            desc = {
                "is_rot_used": True,
                "optional": {
                    "quarot": {
                        "rotation_map": {
                            "global_rotation": "optional/quarot.safetensors"
                        }
                    }
                },
            }
            target_cfg = _make_model_config(
                "org/quarot-target-hub-id",
                revision="rev1",
                hf_text_config=SimpleNamespace(hidden_size=16),
            )
            target_model = SimpleNamespace(
                quant_config=SimpleNamespace(
                    get_name=lambda: "modelslim",
                    quant_description=desc,
                )
            )
            custom_cache_dir = str(Path(tmp) / "custom_cache")

            def fake_snapshot_download(repo_id, **kwargs):
                if kwargs.get("cache_dir") == custom_cache_dir:
                    return str(custom_snapshot)
                return str(default_snapshot)

            with patch(
                "huggingface_hub.snapshot_download",
                side_effect=fake_snapshot_download,
            ) as mock_snap:
                cfg = build_dflash_quarot_config(
                    device="npu:0",
                    mode="auto",
                    target_model_config=target_cfg,
                    target_model=target_model,
                    download_dir=custom_cache_dir,
                )

            self.assertIsNotNone(cfg)
            self.assertEqual(Path(cfg.rotation_path), q_path.resolve())
            mock_snap.assert_called_once_with(
                "org/quarot-target-hub-id",
                revision="rev1",
                local_files_only=True,
                cache_dir=custom_cache_dir,
            )

    def test_sampling_head_rotates_only_for_borrowed_target_head(self):
        h, vocab = 8, 6
        q = _random_orthogonal(h, seed=21)
        weight = torch.randn((vocab, h), dtype=torch.float32)
        hidden = torch.randn((3, h), dtype=torch.float32)
        lm_head = SimpleNamespace(weight=weight)

        # Borrowed target head: eager helper rotates hidden states by Q.
        borrowed_draft = _make_real_dflash_model(
            hidden_size=h, vocab_size=vocab, has_own_lm_head=False, quarot_q=q
        )
        rot_hidden = rotate_hidden_for_eager_sampling_head(
            borrowed_draft,
            hidden_states=hidden,
            lm_head=lm_head,
            sampling_lm_head=lm_head,
        )
        torch.testing.assert_close(rot_hidden, hidden @ q)

        # Graph sampler with quarot_q produces identical greedy argmax over positions 1:.
        sampler = _DflashDraftSampler(
            weight=weight,
            block_size=4,
            num_org=vocab,
            org_vocab_start=0,
            max_bs=4,
            quarot_q=q,
        )
        block_hidden = torch.randn((4, h), dtype=torch.float32)
        sampler(block_hidden)
        expected_borrowed = torch.argmax(
            torch.matmul(block_hidden[1:] @ q, weight.T), dim=-1
        )
        self.assertTrue(torch.equal(sampler.out[:3], expected_borrowed))

        # Draft-owned head: hidden states stay in unrotated draft basis.
        own_draft = _make_real_dflash_model(
            hidden_size=h, vocab_size=vocab, has_own_lm_head=True, quarot_q=q
        )
        own_hidden = rotate_hidden_for_eager_sampling_head(
            own_draft,
            hidden_states=hidden,
            lm_head=lm_head,
            sampling_lm_head=lm_head,
        )
        self.assertTrue(torch.equal(own_hidden, hidden))

    def test_standalone_mask_embedding_preserves_draft_basis_under_quarot(self):
        h = 16
        q = _random_orthogonal(h, seed=31)
        anchor_unrot = torch.randn((2, h), dtype=torch.float32)
        target_table = anchor_unrot @ q  # rotated target embedding table
        learned_mask = torch.randn((h,), dtype=torch.float32)

        draft_model = _make_real_dflash_model(
            hidden_size=h, mask_embedding=True, use_own_embed=False, quarot_q=q
        )
        with torch.no_grad():
            draft_model.mask_embedding.copy_(learned_mask)

        block_ids = torch.tensor([[0, 99, 99], [1, 99, 99]], dtype=torch.long)
        noise_embedding = build_draft_noise_embedding(
            draft_model=draft_model,
            full_embed_gpu=target_table,
            noise_embed_scale=1.0,
            block_ids=block_ids,
            draft_block_size=3,
            embed_module=None,
        )
        # DFlashDraftModel.forward() unrotates the full input_embeds tensor when
        # borrowing target embeddings (embed_tokens is None).
        recovered = draft_model.unrotate_target_embeds(
            noise_embedding.view(-1, h)
        ).view(2, 3, h)
        torch.testing.assert_close(recovered[:, 0, :], anchor_unrot, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(
            recovered[:, 1:, :],
            learned_mask.view(1, 1, h).expand(2, 2, h),
            atol=1e-4,
            rtol=1e-4,
        )

        # When the draft owns embed_tokens, forward() does not unrotate, so
        # standalone mask_embedding must remain unrotated as well.
        own_embed_draft = _make_real_dflash_model(
            hidden_size=h, mask_embedding=True, use_own_embed=True, quarot_q=q
        )
        with torch.no_grad():
            own_embed_draft.mask_embedding.copy_(learned_mask)
        own_noise = build_draft_noise_embedding(
            draft_model=own_embed_draft,
            full_embed_gpu=anchor_unrot,
            noise_embed_scale=1.0,
            block_ids=block_ids,
            draft_block_size=3,
            embed_module=None,
        )
        torch.testing.assert_close(
            own_noise[:, 1:, :],
            learned_mask.view(1, 1, h).expand(2, 2, h),
            atol=1e-6,
            rtol=1e-6,
        )

    def test_cold_cache_hub_draft_fetches_rotation_metadata_and_handles_incomplete_snapshot(
        self,
    ):
        from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError

        with tempfile.TemporaryDirectory() as tmp:
            target_dir = Path(tmp) / "target"
            (target_dir / "optional").mkdir(parents=True)
            q = _random_orthogonal(16, seed=55)
            q_other = _random_orthogonal(16, seed=77)
            save_file(
                {"global_rotation": q},
                str(target_dir / "optional" / "quarot.safetensors"),
            )
            desc = {"is_rot_used": True, "optional": {}}
            target_cfg, target_model = _make_target_mocks(target_dir, description=desc)

            # Simulate a cold-cache Hub snapshot containing only config.json.
            config_only_snap = Path(tmp) / "draft_config_only"
            config_only_snap.mkdir()
            (config_only_snap / "config.json").write_text("{}", encoding="utf-8")

            # Remote rotated aligned files staged in another temp dir.
            remote_aligned = Path(tmp) / "remote_aligned"
            (remote_aligned / "optional").mkdir(parents=True)
            (remote_aligned / "quant_model_description.json").write_text(
                json.dumps({"is_rot_used": True}), encoding="utf-8"
            )
            save_file(
                {"global_rotation": q},
                str(remote_aligned / "optional" / "quarot.safetensors"),
            )

            # Remote rotated mismatched files.
            remote_mismatch = Path(tmp) / "remote_mismatch"
            (remote_mismatch / "optional").mkdir(parents=True)
            (remote_mismatch / "quant_model_description.json").write_text(
                json.dumps({"is_rot_used": True}), encoding="utf-8"
            )
            save_file(
                {"global_rotation": q_other},
                str(remote_mismatch / "optional" / "quarot.safetensors"),
            )

            hub_draft_cfg = _make_model_config(
                "org/cold-cache-draft", revision="rev-cold"
            )

            # 1. Cold-cache rotated & aligned Hub draft: first fetches
            # quant_model_description.json into the snapshot, then fetches
            # optional/quarot.safetensors, and skips auto-adaptation instead of
            # assuming unrotated.
            aligned_snap = Path(tmp) / "draft_cold_aligned"
            aligned_snap.mkdir()
            (aligned_snap / "config.json").write_text("{}", encoding="utf-8")

            def fake_fetch_aligned(*, repo_id, filename, **kwargs):
                dst = aligned_snap / filename
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes((remote_aligned / filename).read_bytes())
                return str(dst)

            with (
                patch(
                    "huggingface_hub.snapshot_download",
                    return_value=str(aligned_snap),
                ),
                patch(
                    "huggingface_hub.hf_hub_download",
                    side_effect=fake_fetch_aligned,
                ) as mock_dl,
            ):
                self.assertIsNone(
                    build_dflash_quarot_config(
                        device="npu:0",
                        mode="auto",
                        target_model_config=target_cfg,
                        target_model=target_model,
                        draft_model_config=hub_draft_cfg,
                    )
                )
                self.assertEqual(
                    [c.kwargs["filename"] for c in mock_dl.call_args_list],
                    ["quant_model_description.json", "optional/quarot.safetensors"],
                )

            # 2. Cold-cache rotated & mismatched Hub draft raises ValueError.
            mismatch_snap = Path(tmp) / "draft_cold_mismatch"
            mismatch_snap.mkdir()
            (mismatch_snap / "config.json").write_text("{}", encoding="utf-8")

            def fake_fetch_mismatch(*, repo_id, filename, **kwargs):
                dst = mismatch_snap / filename
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes((remote_mismatch / filename).read_bytes())
                return str(dst)

            with (
                patch(
                    "huggingface_hub.snapshot_download",
                    return_value=str(mismatch_snap),
                ),
                patch(
                    "huggingface_hub.hf_hub_download",
                    side_effect=fake_fetch_mismatch,
                ),
            ):
                with self.assertRaises(ValueError):
                    build_dflash_quarot_config(
                        device="npu:0",
                        mode="auto",
                        target_model_config=target_cfg,
                        target_model=target_model,
                        draft_model_config=hub_draft_cfg,
                    )

            # 3. Cold-cache unrotated Hub draft (remote 404 EntryNotFoundError)
            # confirms unrotated and enables QuaRot adaptation.
            with (
                patch(
                    "huggingface_hub.snapshot_download",
                    return_value=str(config_only_snap),
                ),
                patch(
                    "huggingface_hub.hf_hub_download",
                    side_effect=EntryNotFoundError("not on hub"),
                ),
            ):
                cfg = build_dflash_quarot_config(
                    device="npu:0",
                    mode="auto",
                    target_model_config=target_cfg,
                    target_model=target_model,
                    draft_model_config=hub_draft_cfg,
                )
                self.assertIsNotNone(cfg)

            # 4. Incomplete Hub snapshot when Hub is unreachable/offline is
            # classified as unverified: auto skips safely, explicit on overrides.
            with (
                patch(
                    "huggingface_hub.snapshot_download",
                    return_value=str(config_only_snap),
                ),
                patch(
                    "huggingface_hub.hf_hub_download",
                    side_effect=LocalEntryNotFoundError("offline"),
                ),
            ):
                self.assertIsNone(
                    build_dflash_quarot_config(
                        device="npu:0",
                        mode="auto",
                        target_model_config=target_cfg,
                        target_model=target_model,
                        draft_model_config=hub_draft_cfg,
                    )
                )
                self.assertIsNotNone(
                    build_dflash_quarot_config(
                        device="npu:0",
                        mode="on",
                        target_model_config=target_cfg,
                        target_model=target_model,
                        draft_model_config=hub_draft_cfg,
                    )
                )

            # 5. Complete offline Hub snapshot (weights present, no description)
            # still enables auto adaptation offline.
            complete_offline_snap = Path(tmp) / "draft_complete_offline"
            complete_offline_snap.mkdir()
            (complete_offline_snap / "config.json").write_text("{}", encoding="utf-8")
            save_file(
                {"dummy": torch.zeros((2, 2))},
                str(complete_offline_snap / "model.safetensors"),
            )
            with (
                patch(
                    "huggingface_hub.snapshot_download",
                    return_value=str(complete_offline_snap),
                ),
                patch(
                    "huggingface_hub.hf_hub_download",
                    side_effect=LocalEntryNotFoundError("offline"),
                ),
            ):
                self.assertIsNotNone(
                    build_dflash_quarot_config(
                        device="npu:0",
                        mode="auto",
                        target_model_config=target_cfg,
                        target_model=target_model,
                        draft_model_config=hub_draft_cfg,
                    )
                )

    def test_bare_dflash_model_post_load_and_helpers_without_quarot_attrs(self):
        model = _make_real_dflash_model(hidden_size=4)
        delattr(model, "_dflash_quarot_config")
        model._buffers.pop("_quarot_q", None)
        model.post_load_weights()
        x = torch.randn((2, 4), dtype=torch.float32)
        self.assertTrue(torch.equal(model.unrotate_target_embeds(x), x))
        self.assertTrue(torch.equal(model.rotate_hidden_for_target_lm_head(x), x))

    def test_uncached_hub_target_rotation_fetches_or_skips_in_auto_mode(self):
        from huggingface_hub.utils import LocalEntryNotFoundError

        with tempfile.TemporaryDirectory() as tmp:
            # Hub target snapshot has cached shards, but optional/quarot.safetensors
            # has not been downloaded into the snapshot yet.
            target_snap = Path(tmp) / "target_snap_cached_shards"
            target_snap.mkdir()
            save_file(
                {"dummy": torch.zeros((2, 2))},
                str(target_snap / "model-00001-of-00001.safetensors"),
            )

            remote_target = Path(tmp) / "remote_target"
            (remote_target / "optional").mkdir(parents=True)
            q = _random_orthogonal(16, seed=61)
            save_file(
                {"global_rotation": q},
                str(remote_target / "optional" / "quarot.safetensors"),
            )

            desc_explicit = {
                "is_rot_used": True,
                "optional": {
                    "quarot": {
                        "rotation_map": {
                            "global_rotation": "optional/quarot.safetensors"
                        }
                    }
                },
            }
            target_cfg = _make_model_config(
                "org/quarot-target-hub",
                revision="rev-t",
                hf_text_config=SimpleNamespace(hidden_size=16),
            )
            target_model = SimpleNamespace(
                quant_config=SimpleNamespace(
                    get_name=lambda: "modelslim",
                    quant_description=desc_explicit,
                )
            )

            # 1. Online: fetches the uncached target rotation artifact cleanly.
            def fake_fetch_target(*, repo_id, filename, **kwargs):
                dst = target_snap / filename
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes((remote_target / filename).read_bytes())
                return str(dst)

            with (
                patch(
                    "huggingface_hub.snapshot_download",
                    return_value=str(target_snap),
                ),
                patch(
                    "huggingface_hub.hf_hub_download",
                    side_effect=fake_fetch_target,
                ) as mock_dl,
            ):
                cfg = build_dflash_quarot_config(
                    device="npu:0",
                    mode="auto",
                    target_model_config=target_cfg,
                    target_model=target_model,
                    download_dir=str(Path(tmp) / "custom_cache"),
                )
            self.assertIsNotNone(cfg)
            self.assertEqual(
                Path(cfg.rotation_path),
                (target_snap / "optional" / "quarot.safetensors").resolve(),
            )
            mock_dl.assert_called_once_with(
                repo_id="org/quarot-target-hub",
                filename="optional/quarot.safetensors",
                revision="rev-t",
                local_files_only=False,
                cache_dir=str(Path(tmp) / "custom_cache"),
            )

            # 2. Offline/unavailable when uncached: auto skips instead of raising
            # FileNotFoundError, while explicit mode="on" raises FileNotFoundError.
            target_snap_offline = Path(tmp) / "target_snap_offline"
            target_snap_offline.mkdir()
            save_file(
                {"dummy": torch.zeros((2, 2))},
                str(target_snap_offline / "model-00001-of-00001.safetensors"),
            )
            with (
                patch(
                    "huggingface_hub.snapshot_download",
                    return_value=str(target_snap_offline),
                ),
                patch(
                    "huggingface_hub.hf_hub_download",
                    side_effect=LocalEntryNotFoundError("offline"),
                ),
            ):
                self.assertIsNone(
                    build_dflash_quarot_config(
                        device="npu:0",
                        mode="auto",
                        target_model_config=target_cfg,
                        target_model=target_model,
                    )
                )
                with self.assertRaises(FileNotFoundError):
                    build_dflash_quarot_config(
                        device="npu:0",
                        mode="on",
                        target_model_config=target_cfg,
                        target_model=target_model,
                    )

    def test_post_load_weights_preserves_quarot_buffer_storage_in_place(self):
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _direct_weight_update_error,
        )

        with tempfile.TemporaryDirectory() as tmp:
            h = 16
            q1 = _random_orthogonal(h, seed=101)
            q2 = _random_orthogonal(h, seed=202)
            q_path = Path(tmp) / "quarot.safetensors"
            save_file({"global_rotation": q1}, str(q_path))
            cfg = DFlashQuaRotConfig(str(q_path), h, tmp)

            plain_model = _make_real_dflash_model(hidden_size=h)
            self.assertIsNone(_direct_weight_update_error(plain_model))

            class _GuardedDraft(DFlashDraftModel):
                _direct_weight_update_error = "subclass direct update guard"

            cfg_sub = Qwen3Config(
                hidden_size=h,
                num_hidden_layers=1,
                vocab_size=64,
                dflash_config={"target_layer_ids": [0, 1]},
            )
            with patch.object(DFlashDraftModel, "decoder_layer_cls") as layer_cls:
                layer = nn.Module()
                layer.self_attn = nn.Identity()
                layer_cls.return_value = layer
                guarded_sub = _GuardedDraft(cfg_sub)
            self.assertEqual(
                _direct_weight_update_error(guarded_sub),
                "subclass direct update guard",
            )

            model = _make_real_dflash_model(hidden_size=h, quarot_config=cfg)
            model.post_load_weights()
            first_q = model._quarot_q
            self.assertIsNotNone(first_q)
            self.assertIsNotNone(_direct_weight_update_error(model))
            first_ptr = first_q.data_ptr()

            # Simulate re-entering post_load_weights() after an online tensor
            # update: the registered buffer object and storage address stay fixed.
            save_file({"global_rotation": q2}, str(q_path))
            model.post_load_weights()
            self.assertIs(model._quarot_q, first_q)
            self.assertEqual(model._quarot_q.data_ptr(), first_ptr)
            torch.testing.assert_close(
                model._quarot_q, q2.to(dtype=first_q.dtype), atol=1e-4, rtol=1e-4
            )

    def test_quantized_fc_draft_disables_auto_quarot_and_rejects_forced_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            h, k = 16, 2
            q = _random_orthogonal(h, seed=83)
            q_path = Path(tmp) / "quarot.safetensors"
            save_file({"global_rotation": q}, str(q_path))

            def _make_quant_fc_draft(mode: str):
                model = _make_real_dflash_model(
                    hidden_size=h,
                    num_target_layers=k,
                    quarot_config=DFlashQuaRotConfig(str(q_path), h, tmp, mode=mode),
                )
                model._fc_is_quantized = True
                model.fc = nn.Module()
                model.fc.weight = nn.Parameter(
                    torch.zeros((h, k * h), dtype=torch.int8),
                    requires_grad=False,
                )
                return model

            int8_weight = torch.randint(-10, 10, (h, k * h), dtype=torch.int8)

            # In auto mode: quantized INT8 fc.weight loads without raising, and
            # QuaRot adaptation is cleanly disabled (no partial _quarot_q).
            auto_model = _make_quant_fc_draft(mode="auto")
            auto_model.load_weights([("fc.weight", int8_weight)])
            self.assertIsNone(auto_model._dflash_quarot_config)
            self.assertIsNone(auto_model._quarot_q)
            self.assertTrue(torch.equal(auto_model.fc.weight.data, int8_weight))

            # In explicit on mode: quantized fc.weight fails fast with ValueError.
            on_model = _make_quant_fc_draft(mode="on")
            with self.assertRaises(ValueError):
                on_model.load_weights([("fc.weight", int8_weight)])


if __name__ == "__main__":
    unittest.main()
