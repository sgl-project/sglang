"""Measured native HQ worker only (see sitecustomize.py)."""

import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from hq_compare import finish, read, require


def sha(t):
    # Same logical-byte convention as lab/drift_probe.py, without its import-time environment.
    t = t.detach().reshape(-1)
    if t.stride(0) != 1:
        t = t.clone(memory_format=torch.contiguous_format)
    return hashlib.sha256(t.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


AV = ("latents", "audio_latents")
GEMMA = (
    "prompt_embeds",
    "negative_prompt_embeds",
    "prompt_attention_mask",
    "negative_attention_mask",
)
TEXT = GEMMA + ("audio_prompt_embeds", "negative_audio_prompt_embeds")
PHASE = {"LTX2AVDenoisingStage": "s1", "LTX2RefinementStage": "s2"}


class Trace:
    def __init__(self, out, donor=None, select=""):
        self.out, self.donor, self.select = out, donor, select
        self.rows = {}
        self.blobs = out / "blobs"
        self.blobs.mkdir()
        self.log = (out / "trace.jsonl").open("x", buffering=1)
        self.reference = read_trace(donor) if donor else {}

    def tensor(self, key, x, control=False, optional=False):
        if key in self.rows:
            raise ValueError("duplicate measured event: " + key)
        # The single-image HQ fixture uses a tensor or a singleton list.
        if isinstance(x, list) and len(x) == 1:
            y = self.tensor(key, x[0], control, optional)
            return x if y is x[0] else [y]
        if x is None and optional:
            desc = None
        else:
            if not isinstance(x, torch.Tensor):
                raise TypeError(f"{key}: expected Tensor, got {type(x)}")
            cpu = x.detach().to("cpu").contiguous()
            desc = {
                "sha": sha(cpu),
                "shape": list(x.shape),
                "dtype": str(x.dtype),
                "stride": list(x.stride()),
            }
            # Keep only logical values, not a potentially much larger view storage.
            blob = self.blobs / (
                desc["sha"]
                + "-"
                + str(cpu.dtype)
                + "-"
                + "x".join(map(str, cpu.shape))
                + ".pt"
            )
            if not blob.exists():
                if (
                    cpu.storage_offset()
                    or cpu.untyped_storage().nbytes()
                    != cpu.numel() * cpu.element_size()
                ):
                    cpu = cpu.clone()
                torch.save(cpu, blob)
            desc["blob"] = blob.name
        effective = desc
        if key == self.select:
            src = self.reference[key]["native"]
            if not control or not desc or not src:
                raise ValueError("not a transplantable tensor: " + key)
            for field in ("shape", "dtype", "stride"):
                if src[field] != desc[field]:
                    raise ValueError(f"{key}: incompatible {field}")
            ref = torch.load(
                self.donor / "blobs" / src["blob"],
                weights_only=True,
                map_location="cpu",
            )
            if (
                list(ref.shape) != desc["shape"]
                or ref.dtype != x.dtype
                or sha(ref) != src["sha"]
            ):
                raise ValueError("bad donor blob: " + key)
            # Never mutate a tensor that may alias a cache, or skip its RNG draw.
            x = torch.empty_strided(
                x.size(), x.stride(), dtype=x.dtype, device=x.device
            ).copy_(ref)
            if sha(x) != src["sha"]:
                raise ValueError("ineffective replacement: " + key)
            effective = src
        row = dict(
            key=key,
            native=desc,
            effective=effective,
            control=bool(control and desc),
            replaced=key == self.select,
        )
        self.rows[key] = row
        print(json.dumps(row), file=self.log)
        return x

    def fields(self, prefix, obj, fields, control=False):
        for f in fields:
            x = getattr(obj, f)
            y = self.tensor(prefix + "." + f, x, control, optional="mask" in f)
            if y is not x:
                setattr(obj, f, y)


def read_trace(folder):
    rows = {}
    for line in (folder / "trace.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["key"] in rows:
            raise ValueError("duplicate on-disk event")
        rows[row["key"]] = row
    return rows


def wrap(stack, obj, method, wrapper):
    # Wrap the already-bound method; works for instance, class and static methods.
    orig = getattr(obj, method)
    stack.enter_context(
        patch.object(obj, method, lambda *a, **kw: wrapper(orig, *a, **kw))
    )


def denoise(stack, t, s, stage, b):
    t.fields(s + ".input", b, (*AV, "image_latent"), True)
    # Stage 2 uses positive-only text. Record negatives only where consumed.
    # Native 2.3 deliberately passes no text mask to the DiT. The connector's
    # input masks above are real operands; its output masks are observations only.
    fields = (
        tuple(k for k in TEXT if "mask" not in k)
        if s == "s1"
        else ("prompt_embeds", "audio_prompt_embeds")
    )
    t.fields(s + ".text", b, fields, True)
    step_i, calls, renoise_n = -1, 0, 0

    def prepare(orig, batch, server_args):
        # For refinement this point is AFTER the two noise draws and their mixes.
        t.fields(s + ".mixed", batch, AV)
        ctx = orig(batch, server_args)
        t.fields(s + ".loop", ctx, (*AV, "clean_latent", "denoise_mask"))
        t.tensor(s + ".sigmas", ctx.sigmas_host)
        return ctx

    def step_fn(orig, ctx, step, batch, server_args):
        nonlocal step_i, calls
        step_i, calls = int(step.step_index), 0
        result = orig(ctx, step, batch, server_args)
        t.fields(f"{s}.{step_i}.out", ctx, AV)
        return result

    def model(orig, ctx, step, model_kwargs):
        nonlocal calls
        if step_i == 0:
            prefix = f"{s}.dit0.{calls}"
            # Inspect dispatched operands, including masks omitted intentionally by HQ.
            if model_kwargs.get("cached_prompt_kv") is not None:
                raise RuntimeError("unexpected KV-only path: add a consumed K/V tap")
            for f in (
                "hidden_states",
                "audio_hidden_states",
                "encoder_hidden_states",
                "audio_encoder_hidden_states",
                "encoder_attention_mask",
                "audio_encoder_attention_mask",
            ):
                t.tensor(
                    prefix + "." + f,
                    model_kwargs[f] if "mask" not in f else model_kwargs.get(f),
                    optional="mask" in f,
                )
        if s == "s1" and step_i == 0 and calls == 0:
            from first_dit import capture

            peer = t.out.parent / "A" / "dit" if t.out.name == "B" else None
            with capture(step.current_model, t.out / "dit", peer):
                result = orig(ctx, step, model_kwargs)
        else:
            result = orig(ctx, step, model_kwargs)
        if step_i == 0:
            for label, x in zip(("video", "audio"), result[:2], strict=True):
                t.tensor(prefix + ".pred." + label, x)
        calls += 1
        return result

    def sde(orig, reference_tensor, ctx, *, substep, batch=None, is_audio=False):
        x = orig(reference_tensor, ctx, substep=substep, batch=batch, is_audio=is_audio)
        return t.tensor(
            f"{s}.{step_i}.{'sub' if substep else 'step'}.{'audio' if is_audio else 'video'}",
            x,
            True,
        )

    def renoise(orig, reference_tensor, generator):
        nonlocal renoise_n
        label = ("video", "audio")[renoise_n]
        renoise_n += 1
        x = orig(reference_tensor, generator)
        return t.tensor("s2.renoise." + label, x, True)

    wrap(stack, stage, "_prepare_denoising_loop", prepare)
    wrap(stack, stage, "_run_denoising_step", step_fn)
    wrap(stack, stage, "_ltx2_call_current_model", model)
    wrap(stack, stage, "_ltx2_res2s_noise_like", sde)
    if s == "s2":
        wrap(stack, stage, "_ltx2_renoise_like", renoise)


trace = None
images = 0
cache_events = []


def call_stage(stage, batch, server_args, forward):
    global trace, images
    if batch.is_warmup:
        return forward(batch, server_args)
    out = Path(os.environ["HQ_TRACE_DIR"])
    cls = type(stage).__name__
    if trace is None:
        if (
            cls != "InputValidationStage"
            or server_args.pipeline_class_name != "LTX2TwoStageHQPipeline"
        ):
            raise RuntimeError("unexpected first measured stage/pipeline")
        mode = os.environ["HQ_TRACE_MODE"]
        donor = os.getenv("HQ_REPLAY_DIR")
        selector = os.getenv("HQ_REPLAY_KEY", "draw.video") if mode == "replay" else ""
        require(
            (mode == "capture" and not donor and not os.getenv("HQ_REPLAY_KEY"))
            or (mode == "replay" and donor and selector),
            "invalid HQ trace/replay environment",
        )
        if donor:
            require(
                read(Path(donor) / "summary.json")["mode"] == "capture",
                "need completed native donor",
            )
        require(
            out.is_absolute() and not out.is_symlink(),
            "need a private absolute arm directory",
        )
        out.mkdir(mode=0o700, parents=True, exist_ok=True)
        require(
            not list(out.iterdir()) and not (out.stat().st_mode & 0o077),
            "need fresh 0700 HQ_TRACE_DIR",
        )
        trace = Trace(out, Path(donor) if donor else None, selector)
        keys = (
            "seed",
            "width",
            "height",
            "num_frames",
            "fps",
            "num_inference_steps",
            "guidance_scale",
            "quality",
            "prompt",
            "negative_prompt",
        )
        req = {k: getattr(batch, k) for k in keys}
        for k in ("prompt", "negative_prompt"):
            v = req[k]
            if isinstance(v, list) and len(v) == 1:
                v = v[0]
            req[k] = hashlib.sha256(v.encode()).hexdigest()
        (out / "request.json").write_text(json.dumps(req))
        gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
        require(
            "H100" in gpu.name and torch.cuda.device_count() == 1,
            "one visible H100 required",
        )
        (out / "worker.json").write_text(
            json.dumps(
                dict(
                    torch=str(torch.__version__),
                    cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(),
                    gpu=gpu.name,
                    uuid=str(gpu.uuid),
                    pid=os.getpid(),
                    libraries=sorted(
                        {
                            l.split()[-1]
                            for l in Path("/proc/self/maps").read_text().splitlines()
                            if any(
                                n in l for n in ("libcublas", "libcudnn", "libcuda.so")
                            )
                        }
                    ),
                )
            )
        )
    t = trace
    with (out / "stages").open("a") as f:
        print(cls, file=f)
    with ExitStack() as stack:
        if cls == "LTX2TextConnectorStage":
            t.fields("connector.in", batch, GEMMA, True)
        if cls == "LTX2AVLatentPreparationStage":
            from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2 import (
                latent_preparation_av,
            )

            streams = iter(("video", "audio"))

            def draw(orig, *args, **kwargs):
                return t.tensor("draw." + next(streams), orig(*args, **kwargs), True)

            wrap(stack, latent_preparation_av, "randn_tensor", draw)
        if cls == "LTX2ImageEncodingStage":
            images += 1

            def encode(orig, video_condition, server_args):
                return orig(
                    t.tensor(f"image{images}.pixels", video_condition, True),
                    server_args,
                )

            wrap(stack, stage, "_condition_encode", encode)
        if cls in PHASE:
            denoise(stack, t, PHASE[cls], stage, batch)
        if cls == "LTX2UpsampleStage":
            t.fields("up.in", batch, AV, True)
            module = stage.spatial_upsampler

            def pre(m, args):
                return (t.tensor("up.net.in", args[0], True),)

            stack.callback(module.register_forward_pre_hook(pre).remove)
            stack.callback(
                module.register_forward_hook(
                    lambda m, a, y: t.tensor("up.net.out", y)
                ).remove
            )
        if cls == "LTX2AVDecodingStage":
            t.fields("decode.in", batch, AV, True)
            chunks = []
            from sglang.multimodal_gen.runtime.pipelines_core.stages.encode_while_decoding import (
                EncodeWhileDecoding,
            )

            orig = EncodeWhileDecoding.__call__

            def frames(obj, frames):
                chunks.append(frames.detach().to("cpu", copy=True))
                return orig(obj, frames)

            stack.enter_context(patch.object(EncodeWhileDecoding, "__call__", frames))

            def decoded(orig, batch, server_args, on_frames=None):
                y = orig(batch, server_args, on_frames=on_frames)
                if not chunks:
                    chunks.append(y.detach().to("cpu", copy=True))
                return y

            wrap(stack, stage, "_decode_video", decoded)
        result = forward(batch, server_args)
        if cls == "LTX2TextConnectorStage":
            t.fields("connector.out", result, TEXT)
        if cls == "LTX2AVLatentPreparationStage":
            t.fields("initial", result, AV)
        if cls == "LTX2ImageEncodingStage":
            t.fields(f"image{images}.out", result, ("image_latent",))
        if cls in PHASE or cls == "LTX2UpsampleStage":
            t.fields((PHASE.get(cls) or "up") + ".out", result, AV)
        if cls == "LTX2AVDecodingStage":
            t.tensor(
                "decode.rgb",
                chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=2),
            )
            t.tensor("decode.pcm", result.audio)
            (out / "cache.json").write_text(json.dumps(cache_events))
            finish(out, os.environ["HQ_TRACE_MODE"], t.select, t.donor)
        return result
