"""CPU contract tests. No model assets, CUDA initialization, or SGLang server."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import wan_probe as probe
from torch import nn
from wan_probe_data import ProbeError, Store, arguments, canonical, digest, record

HERE = Path(__file__).resolve().parent


class Vision(nn.Module):
    def forward(self, x):
        return NS(hidden_states=[x, None])


class CLIPVisionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_model = Vision()

    def forward(self, x):
        return self.vision_model(x)


class Add(nn.Module):
    def __init__(self, offset):
        super().__init__()
        self.bias = nn.Parameter(
            torch.ones(1, dtype=torch.bfloat16), requires_grad=False
        )
        self.offset = offset

    def forward(self, x):
        return x + self.bias + self.offset


class WanImageEmbedding(nn.Module):
    def __init__(self, arm, fault):
        super().__init__()
        self.norm1 = nn.Identity()
        self.ff = Add(3 if arm == "B" else 1)
        self.norm2 = nn.Identity()
        self.fault = fault

    def forward(self, x):
        y = self.norm2(self.ff(self.norm1(x)))
        return y + 1 if self.fault == "raw" else y


class Conditioning(nn.Module):
    def __init__(self, arm, fault):
        super().__init__()
        self.image_embedder = WanImageEmbedding(arm, fault)
        self.fault = fault

    def forward(self, x):
        y = self.image_embedder(x)
        return None, None, None, x if self.fault == "discard" else y


class WanTransformer3DModel(nn.Module):
    sp_size = 2

    def __init__(self, arm, fault):
        super().__init__()
        self.condition_embedder = Conditioning(arm, fault)

    def forward(self, hidden_states, encoder_hidden_states_image, **kw):
        return (
            hidden_states + self.condition_embedder(encoder_hidden_states_image[0])[3]
        )


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(
            self.stack.enter_context(tempfile.TemporaryDirectory(dir=HERE))
        )
        self.small = (1, 2, 3)

    def setup_fixture(self):
        def cpu_geometry(t, shape, dtype):
            probe.require(
                tuple(t.shape) == shape and t.dtype == dtype and t.device.type == "cpu",
                "bad test operand",
            )

        self.stack.enter_context(
            patch.multiple(
                probe,
                CLIP=self.small,
                ADAPTER=self.small,
                LATENT=self.small,
                VIDEO_SIZE=2,
                geometry=cpu_geometry,
                runtime=lambda arm: {"torch": "new" if arm == "B" else "old"},
                config=lambda s: probe.POLICY,
                request=lambda b: {"seed": b.seed},
                verify_step=lambda b, i: self.assertEqual(b.step, i),
            )
        )

    def arm(self, arm, rank=0, fault=None):
        worker = probe.Worker(Store(self.root, arm, rank))
        b = NS(
            request_id="synthetic-not-retained",
            seed=123 if fault == "seed" else 42,
            image_embeds=[],
        )
        server = NS(pipeline_config=NS(postprocess_image=lambda o: o.hidden_states[-2]))
        model = WanTransformer3DModel(arm, fault)
        image = torch.arange(6, dtype=torch.float32).reshape(1, 3, 2).transpose(1, 2)
        image += 10 * rank + (10 if arm == "B" else 0)
        for name in probe.STAGES:
            s = type(name, (), {})()

            def original(stage, batch, server):
                if name == "ImageEncodingStage":
                    y = server.pipeline_config.postprocess_image(
                        stage.image_encoder(image)
                    )
                    batch.image_embeds.append(y)
                if name == "DenoisingStage":
                    cast = batch.image_embeds[0].bfloat16()
                    for i in range(99 if fault == "short" else 100):
                        b.step = i
                        fields = dict(
                            hidden_states=torch.full_like(cast, i),
                            timestep=torch.tensor([i // 2]),
                            guidance=torch.tensor([5]),
                            encoder_hidden_states_image=[cast],
                            encoder_hidden_states=torch.full_like(cast, i % 2),
                            encoder_attention_mask=[
                                torch.ones(1, 2, dtype=torch.int64)
                            ],
                            encoder_hidden_states_mask=[
                                torch.ones(1, 2, dtype=torch.bool)
                            ],
                            encoder_hidden_states_2=None,
                        )
                        if fault == "missing_arg":
                            del fields["guidance"]
                        batch.latents = stage._predict_noise(
                            current_model=model, **fields
                        )
                    if fault == "extra":
                        model.condition_embedder.image_embedder(cast)
                if name == "DecodingStage":
                    output = stage.decode(
                        batch.latents,
                        server,
                        vae_dtype=torch.float32,
                        on_frames=(lambda chunk: None) if rank == 0 else None,
                    )
                    return NS(output=output)
                return batch

            if name == "ImageEncodingStage":
                s.image_encoder, s.text_encoder = CLIPVisionModel(), None
            if name == "DenoisingStage":
                s.transformer = model
                s._predict_noise = lambda current_model, **kw: current_model(**kw)
            if name == "DecodingStage":

                def decode(latents, server_args, *, vae_dtype, on_frames=None):
                    if on_frames is None:
                        return torch.zeros(1, 3, 25, 2, 2)
                    if fault == "whole_clip":
                        on_frames(torch.zeros(1, 3, 25, 2, 2))
                        return None
                    for j in range(6 if fault == "chunks" else 7):
                        on_frames(torch.zeros(1, 3, 4 if j else 1, 2, 2))

                s.decode = decode
            worker.run(original, s, b, server)
        return self.trace(arm, rank)

    def trace(self, arm, rank=0):
        return json.loads((self.root / "arms" / arm / f"r{rank}.json").read_text())

    def test_joint_donor_both_ranks_and_all_arguments(self):
        self.setup_fixture()
        for r in (0, 1):
            b, a, d = [self.arm(arm, r) for arm in ("B", "A", "D")]
            self.assertTrue(all(t["complete"] for t in (a, b, d)))
            self.assertEqual(d["stages"], list(probe.STAGES))
            self.assertEqual(
                d["old_on_b"],
                {"verified_calls": 100, "h200_reference_applicable": False},
            )
            self.assertNotEqual(b["clip"]["native"], a["clip"]["native"])
            self.assertEqual(d["clip"]["native"], a["clip"]["native"])
            self.assertEqual(d["clip"]["effective"], b["clip"]["native"])
            self.assertEqual(d["final_latent"], d["decoder_input"])
            self.assertEqual(d["final_latent"], b["final_latent"])
            self.assertEqual(len(d["chunks"]), 0 if r else 7)
            self.assertEqual(d["assembled"] is None, r == 0)
            for arm, control in (("A", a), ("B", b)):
                # Run the same tiny model without hooks; check both identity controls bit for bit.
                model = WanTransformer3DModel(arm, None)
                image = (
                    torch.arange(6, dtype=torch.float32)
                    .reshape(1, 3, 2)
                    .transpose(1, 2)
                )
                image += 10 * r + (10 if arm == "B" else 0)
                cast = image.bfloat16()
                self.assertEqual(record(image), control["clip"]["effective"])
                for i, c in enumerate(control["calls"]):
                    plain = model(torch.full_like(cast, i), [cast])
                    self.assertEqual(record(plain), c["prediction"])
            for i, call in enumerate(d["calls"]):
                self.assertEqual(call["index"], i)
                self.assertEqual(call["args_sha256"], digest(canonical(call["args"])))
                self.assertEqual(call["args"], b["calls"][i]["args"])
                self.assertEqual(call["prediction"], b["calls"][i]["prediction"])
                self.assertNotEqual(
                    call["adapter"]["native"], call["adapter"]["effective"]
                )
                self.assertEqual(
                    call["adapter"]["input"], b["calls"][i]["adapter"]["input"]
                )
                self.assertEqual(
                    call["adapter"]["effective"], b["calls"][i]["adapter"]["native"]
                )
            self.assertNotIn("synthetic-not-retained", canonical(d).decode())
        self.assertNotEqual(self.trace("B", 0)["clip"], self.trace("B", 1)["clip"])

    def test_registration_and_witnesses_fail_closed(self):
        self.setup_fixture()
        for i, fault in enumerate(
            ("missing_arg", "raw", "short", "extra", "chunks", "discard")
        ):
            with self.subTest(fault=fault):
                parent = self.root
                self.root = parent / str(i)
                self.root.mkdir(mode=0o700)
                with self.assertRaises(ProbeError):
                    self.arm("A", fault=fault)
                self.assertFalse(self.trace("A")["complete"])
                self.assertEqual(self.trace("A")["status"], "failed")
                self.root = parent

    def test_donor_authentication_and_request_gate(self):
        self.setup_fixture()
        for fault in ("seed", "sha", "stride", "missing_control", "registered_old"):
            with self.subTest(fault=fault):
                parent = self.root
                self.root = parent / fault
                self.root.mkdir(mode=0o700)
                b = self.arm("B")
                if fault != "missing_control":
                    self.arm("A")
                d = self.root / "arms" / "B"
                if fault == "sha":
                    p = d / "r0.adapter.bin"
                    p.write_bytes(bytes(p.stat().st_size))
                if fault == "stride":
                    for key in ("native", "effective"):
                        b["clip"][key]["strides"][0] += 1
                    (d / "r0.json").write_bytes(canonical(b))
                cast = (
                    b["clip"]["cast"]["sha256"]
                    if fault == "registered_old"
                    else probe.H200_CAST
                )
                with (
                    patch.object(probe, "H200_CAST", cast),
                    self.assertRaises((ProbeError, FileNotFoundError)),
                ):
                    self.arm("D", fault=fault)
                self.assertFalse(self.trace("D")["complete"])
                self.root = parent

    def test_whole_clip_stream_not_tied_to_historical_chunking(self):
        self.setup_fixture()
        a = self.arm("A", fault="whole_clip")
        self.assertTrue(a["complete"])
        self.assertEqual([c["shape"][2] for c in a["chunks"]], [25])

    def test_wrong_world_size_leaves_failed_receipt(self):
        worker = probe.Worker(Store(self.root, "A", 0), world_size=1)
        with self.assertRaises(ProbeError):
            worker.run(None, object(), None, None)
        self.assertFalse(self.trace("A")["complete"])
        self.assertEqual(self.trace("A")["world_size"], 1)
        self.assertEqual(self.trace("A")["status"], "failed")

    def test_storage_and_raw_bits(self):
        t = torch.arange(6).reshape(2, 3).T.to(torch.bfloat16)
        a = record(t)
        self.assertEqual(a["sha256"], record(t.contiguous())["sha256"])
        self.assertNotEqual(a["strides"], record(t.contiguous())["strides"])
        self.assertEqual(record(t[0][:1])["shape"], [1])
        self.assertNotEqual(arguments((t,)), arguments([t]))
        with self.assertRaises(ProbeError):
            arguments(object())
        store = Store(self.root, "B", 0)
        y, effective = store.returned("clip", t, a)
        self.assertEqual(effective, a)
        self.assertNotEqual(y.data_ptr(), t.data_ptr())
        self.assertEqual(
            (store.directory / "r0.clip.bin").stat().st_mode & 0o777, 0o600
        )
        with self.assertRaises(FileExistsError):
            Store(self.root, "B", 0)
        with self.assertRaises(ProbeError):
            Store(Path("."), "A", 0)
        self.root.chmod(0o755)
        with self.assertRaises(ProbeError):
            Store(self.root, "A", 0)

    def test_sitecustomize_lazy_install_and_warmup(self):
        env = dict(
            os.environ, PYTHONPATH=str(HERE), WAN_ARM="D", WAN_ROOT=str(self.root)
        )
        completed = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys,sitecustomize; assert sitecustomize.Finder is type(sys.meta_path[0]); "
                "assert 'torch' not in sys.modules and 'wan_probe' not in sys.modules",
            ],
            env=env,
            check=False,
            capture_output=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        spec = importlib.util.spec_from_file_location("hook", HERE / "sitecustomize.py")
        hook = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hook)

        class PipelineStage:
            def __call__(self, batch, server_args):
                return batch

        hook.install(PipelineStage)
        wrapped = PipelineStage.__call__
        hook.install(PipelineStage)
        self.assertIs(wrapped, PipelineStage.__call__)
        b = NS(is_warmup=True)
        with patch.object(
            probe, "measure", side_effect=AssertionError("warmup observed")
        ):
            self.assertIs(PipelineStage()(b, None), b)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_loader_patches_target_only_when_enabled(self):
        # Supply only the target module; run the real Python site initialization and import machinery.
        (self.root / "base.py").write_text(
            "class PipelineStage:\n    def __call__(self, batch, server_args): return batch\n"
        )
        script = dedent("""
            import importlib, os, sys, types
            path = sys.argv[1]
            target = "sglang.multimodal_gen.runtime.pipelines_core.stages.base"
            parts = target.split(".")
            for n in range(1, len(parts)):
                name = ".".join(parts[:n])
                mod = sys.modules[name] = types.ModuleType(name)
                mod.__path__ = [path]
            cls = importlib.import_module(target).PipelineStage
            assert hasattr(cls.__call__, "_wan720_probe") == ("WAN_ARM" in os.environ)
            batch = types.SimpleNamespace(is_warmup=True)
            assert cls()(batch, None) is batch
            assert "wan_probe" not in sys.modules and "torch" not in sys.modules
        """)
        env = {k: v for k, v in os.environ.items() if k not in ("WAN_ROOT", "WAN_ARM")}
        env["PYTHONPATH"] = str(HERE)
        for options in ({}, {"WAN_ARM": "B", "WAN_ROOT": str(self.root)}):
            subprocess.run(
                [sys.executable, "-B", "-c", script, str(self.root)],
                env=env | options,
                check=True,
            )

    def test_request_and_step_gates(self):
        text = "fixture text"
        b = NS(
            seed=42,
            seeds=[42],
            generator=[torch.Generator().manual_seed(42)],
            prompt=[text],
            negative_prompt=["negative"],
            height=960,
            width=960,
            fps=24,
            num_frames=25,
            guidance_scale=5.0,
            num_outputs_per_prompt=1,
            num_inference_steps=50,
            do_classifier_free_guidance=True,
            condition_image=NS(size=(960, 960), mode="RGB", tobytes=lambda: b"rgb"),
        )
        with patch.object(probe, "PROMPT", digest(text.encode())):
            measured = probe.request(b)
            self.assertEqual(measured["image_sha256"], digest(b"rgb"))
            self.assertEqual(measured["generator_device"], "cpu")
            self.assertNotIn(text, canonical(measured).decode())
            for k, v in (
                ("seed", 0),
                ("seeds", [0]),
                ("width", 832),
                ("prompt", ["other"]),
                ("num_inference_steps", 49),
                ("generator", [torch.Generator().manual_seed(0)]),
            ):
                with patch.object(b, k, v), self.assertRaises(ProbeError):
                    probe.request(b)
        ctx = NS(forward_batch=b, current_timestep=49)
        path = "sglang.multimodal_gen.runtime.managers.forward_context"
        with patch.dict(sys.modules, {path: NS(get_forward_context=lambda: ctx)}):
            b.is_cfg_negative = True
            probe.verify_step(b, 99)
            with self.assertRaises(ProbeError):
                probe.verify_step(b, 98)
            with self.assertRaises(ProbeError):
                probe.verify_step(b, 97)


if __name__ == "__main__":
    unittest.main()
