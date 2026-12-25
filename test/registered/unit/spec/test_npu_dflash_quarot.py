"""Unit tests for Ascend NPU DFlash/DFlash2 ModelSlim QuaRot adaptation."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from torch import nn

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
from sglang.srt.models.dflash import DFlash2DraftModel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _random_orthogonal(dim: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    mat = torch.randn((dim, dim), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat)
    return q.contiguous()


def _make_target_mocks(
    model_dir: Path,
    *,
    hidden_size: int = 16,
    is_modelslim: bool = True,
    description: dict | None = None,
):
    target_model_config = SimpleNamespace(
        model_path=str(model_dir),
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


class TestNpuDFlashQuaRot(CustomTestCase):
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
            draft_cfg = SimpleNamespace(model_path=str(draft_dir))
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
                    draft_model_config=SimpleNamespace(model_path=str(draft_aligned_dir)),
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
                    draft_model_config=SimpleNamespace(model_path=str(draft_mismatch_dir)),
                )

            # Case 4d: resolve HF Hub draft model ID via snapshot_download(local_files_only=True)
            from unittest.mock import patch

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
                        draft_model_config=SimpleNamespace(
                            model_path="org/rotated-draft-hub-id",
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
                    draft_model_config=SimpleNamespace(
                        model_path=str(draft_missing_rot_dir)
                    ),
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

            model = DFlash2DraftModel.__new__(DFlash2DraftModel)
            nn.Module.__init__(model)
            model.register_buffer("_quarot_q", q_bf16, persistent=False)
            model.embed_tokens = None
            model.hot_head_weight = None
            model.merge_candidates_fused = False
            model.draft_config = SimpleNamespace(
                is_mla=False, output_multiplier=1.0, final_logit_softcapping=None
            )
            model.candidate_selector = SimpleNamespace(top_k=4)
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


if __name__ == "__main__":
    unittest.main()
