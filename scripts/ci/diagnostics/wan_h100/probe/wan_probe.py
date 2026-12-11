"""Worker-only instrumentation of one normal Wan2.1 I2V 720P measurement."""

import os
from contextlib import ExitStack
from unittest.mock import patch

import torch
import torch.distributed as dist
from wan_probe_data import (
    CASE,
    SCHEMA,
    ProbeError,
    Store,
    arguments,
    canonical,
    digest,
    record,
    require,
)

MODEL = "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers"
POLICY = dict(
    model_path=MODEL,
    num_gpus=2,
    sp_degree=2,
    ulysses_degree=2,
    tp_size=1,
    ring_degree=1,
    enable_cfg_parallel=False,
    enable_torch_compile=False,
)
STAGES = (
    "InputValidationStage",
    "TextEncodingStage",
    "ImageEncodingStage",
    "ImageVAEEncodingStage",
    "LatentPreparationStage",
    "TimestepPreparationStage",
    "DenoisingStage",
    "DecodingStage",
)
PROMPT = "a8973557be42c0883bff97032409cd2de1a8b3f4dfeb1d9534f1b69c1d12635c"
H200_CAST = "ec5fbc0c812077df1db707ad6e8b4d6da5a5267bf65dc635b7fee04967d7dc5c"
H200_OLD = "87a530768f009a397df0c257298e274cff69bd07653d86b4c93e8589e2a08bac"
CLIP = (1, 257, 1280)
ADAPTER = (1, 257, 5120)
LATENT = (1, 16, 7, 120, 120)
BF16 = torch.bfloat16
VIDEO_SIZE = 960
MODEL_ARGS = {
    "hidden_states",
    "timestep",
    "guidance",
    "encoder_hidden_states_image",
    "encoder_attention_mask",
    "encoder_hidden_states_mask",
    "encoder_hidden_states",
}
WORKER = None


def geometry(t, shape, dtype):
    require(
        isinstance(t, torch.Tensor)
        and tuple(t.shape) == shape
        and t.dtype == dtype
        and t.is_cuda
        and t.device.index == torch.cuda.current_device(),
        "unexpected CUDA operand",
    )


def runtime(arm):
    name = torch.cuda.get_device_name()
    version = str(torch.__version__)
    require(
        "H100" in name
        and version == ("2.15.0+cu134" if arm == "B" else "2.14.1+cu130"),
        "wrong worker hardware or torch stack",
    )
    return dict(
        torch=version,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        device_name=name,
    )


def config(server):
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_sp_world_size,
    )

    policy = {k: getattr(server, k) for k in POLICY}
    require(
        policy == POLICY and get_sp_world_size() == 2,
        "wrong model or parallel topology",
    )
    pc = server.pipeline_config
    require(
        type(pc).__name__ == "WanI2V720PConfig" and pc.flow_shift == 5.0,
        "wrong pipeline config",
    )
    return dict(**policy, pipeline_config=type(pc).__name__, flow_shift=pc.flow_shift)


def prompt_hash(x):
    if isinstance(x, list) and len(x) == 1:
        x = x[0]
    require(isinstance(x, str), "expected one text input")
    return digest(x.encode())


def verify_step(batch, index):
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        get_forward_context,
    )

    ctx = get_forward_context()
    require(
        ctx.forward_batch is batch
        and ctx.current_timestep == index // 2
        and batch.is_cfg_negative == bool(index % 2),
        "unexpected CFG call order",
    )


def request(batch):
    expected = dict(
        width=960,
        height=960,
        num_frames=25,
        fps=24,
        num_inference_steps=50,
        guidance_scale=5.0,
        num_outputs_per_prompt=1,
        do_classifier_free_guidance=True,
    )
    values = {k: getattr(batch, k) for k in expected}
    seed = batch.seed
    require(
        values == expected and seed in (42, [42]) and batch.seeds == [42],
        "unexpected request/seed",
    )
    seeds = [g.initial_seed() for g in batch.generator]
    require(
        seeds == [42] and prompt_hash(batch.prompt) == PROMPT,
        "wrong generator seed or prompt",
    )
    img = batch.condition_image
    require(img.size == (960, 960) and img.mode == "RGB", "unexpected request image")
    return dict(
        **values,
        seed=seed,
        seeds=list(batch.seeds),
        generator_seeds=seeds,
        generator_device=batch.generator[0].device.type,
        prompt_sha256=PROMPT,
        negative_prompt_sha256=prompt_hash(batch.negative_prompt),
        image_sha256=digest(img.tobytes()),
    )


class Worker:
    def __init__(self, store, world_size=2):
        self.store = store
        self.arm = store.arm
        self.request_id = None
        self.trace = dict(
            schema=SCHEMA,
            case=CASE,
            arm=self.arm,
            rank=store.rank,
            world_size=world_size,
            status="running",
            complete=False,
            stage=None,
            stages=[],
            calls=[],
            chunks=[],
            assembled=None,
            old_on_b=None,
            operations={"clip": 0, "adapter": 0},
        )
        self.save()

    def save(self):
        self.store.checkpoint(self.trace)

    def check_controls(self, key):
        if self.arm == "D":
            require(
                all(ref[key] == self.trace[key] for ref in self.store.refs.values()),
                "A/B control mismatch: " + key,
            )

    def run(self, original, stage, batch, server):
        t = self.trace
        name = type(stage).__name__
        try:
            require(t["world_size"] == 2, "expected exactly two distributed ranks")
            n = len(t["stages"])
            require(
                t["status"] == "running" and n < len(STAGES) and STAGES[n] == name,
                "duplicate or unexpected measured stage",
            )
            t["stage"] = name
            self.save()
            if n == 0:
                self.request_id = batch.request_id
                require(self.request_id, "missing request identity")
                t["runtime"] = runtime(self.arm)
                t["config"] = config(server)
                if self.arm == "D":
                    self.store.controls()
                    self.check_controls("config")
                    require(
                        t["runtime"] == self.store.refs["A"]["runtime"],
                        "D is not old stack",
                    )
                    t["old_on_b"] = dict(
                        verified_calls=0, h200_reference_applicable=None
                    )
            require(batch.request_id == self.request_id, "different measured request")

            def invoke():
                return original(stage, batch, server)

            if name == "ImageEncodingStage":
                result = self.image(stage, batch, server.pipeline_config, invoke)
            elif name == "DenoisingStage":
                result = self.denoise(stage, batch, invoke)
            elif name == "DecodingStage":
                result = self.decode(stage, invoke)
            else:
                result = invoke()
            if n == 0:
                t["request"] = request(result)
                self.check_controls("request")
            t["stages"].append(name)
            if name == STAGES[-1]:
                require(
                    t["operations"] == {"clip": 1, "adapter": 100},
                    "incomplete intervention ledger",
                )
                t.update(complete=True, status="complete")
            self.save()
            return result
        except BaseException as exc:
            t.update(complete=False, status="failed", error=type(exc).__name__)
            if isinstance(exc, ProbeError):
                t["reason"] = str(exc)
            self.save()
            raise

    def image(self, stage, batch, pc, invoke):
        encoder = stage.image_encoder
        require(
            type(encoder).__name__ == "CLIPVisionModel"
            and stage.text_encoder is None
            and batch.image_embeds == [],
            "unexpected image encoding route",
        )
        observed = []
        native_post = pc.postprocess_image

        def vision(mod, args, output):
            require(not observed, "extra CLIP execution")
            observed.append(output.hidden_states[-2])

        def selected(outputs):
            y = native_post(outputs)
            require(
                len(observed) == 1 and "clip" not in self.trace and y is observed[0],
                "missing or repeated native CLIP selection",
            )
            geometry(y, CLIP, torch.float32)
            meta = record(y)
            self.trace["clip"] = dict(native=meta, effective=None, cast=None)
            if self.arm == "D":
                require(
                    meta == self.store.refs["A"]["clip"]["native"],
                    "D native CLIP differs from A",
                )
            ret, effective = self.store.returned("clip", y, meta)
            self.trace["clip"] = dict(
                native=meta, effective=effective, cast=record(ret.to(BF16))
            )
            self.trace["operations"]["clip"] += 1
            return ret

        with (
            encoder.vision_model.register_forward_hook(vision),
            patch.object(pc, "postprocess_image", selected),
        ):
            result = invoke()
        require(
            len(result.image_embeds) == 1
            and record(result.image_embeds[0]) == self.trace["clip"]["effective"],
            "selected CLIP not returned by native stage",
        )
        return result

    def denoise(self, stage, batch, invoke):
        t = self.trace
        require(
            len(batch.image_embeds) == 1
            and record(batch.image_embeds[0]) == t["clip"]["effective"],
            "denoiser did not receive selected CLIP",
        )
        native_predict = stage._predict_noise
        model = stage.transformer
        require(
            type(model).__name__ == "WanTransformer3DModel" and model.sp_size == 2,
            "wrong denoiser",
        )
        adapter = model.condition_embedder.image_embedder
        require(type(adapter).__name__ == "WanImageEmbedding", "wrong image adapter")
        counts = {"model": 0, "adapter": 0}

        def count(mod, args):
            counts["model" if mod is model else "adapter"] += 1

        def predict(current_model, *args, **kw):
            i = len(t["calls"])
            require(
                i < 100 and current_model is model, "extra prediction or changed model"
            )
            call = {"index": i}
            t["pending"] = call
            chain = []
            effective_tensor = None
            consumed = False

            def enter(mod, pos, kwargs):
                verify_step(batch, i)
                require(not pos and "args" not in call, "unexpected model invocation")
                require(
                    MODEL_ARGS
                    <= kwargs.keys()
                    <= MODEL_ARGS | {"encoder_hidden_states_2"}
                    and kwargs.get("encoder_hidden_states_2") is None
                    and all(kwargs[k] is not None for k in MODEL_ARGS),
                    "unexpected model argument schema",
                )
                fields = dict(pos=list(pos), kw=kwargs)
                call["args"] = arguments(fields)
                call["args_sha256"] = digest(canonical(call["args"]))
                image = call["args"]["kw"]["encoder_hidden_states_image"]
                require(image == [t["clip"]["cast"]], "wrong DiT CLIP argument")

            def child(mod, args, output):
                steps = (adapter.norm1, adapter.ff, adapter.norm2)
                j = len(chain)
                require(
                    "args" in call and j < 3 and mod is steps[j] and len(args) == 1,
                    "unexpected native adapter execution",
                )
                if j == 0:
                    require(
                        record(args[0]) == t["clip"]["cast"], "wrong native norm input"
                    )
                else:
                    require(args[0] is chain[-1], "broken native adapter chain")
                chain.append(output)

            def returned(mod, args, kwargs, y):
                nonlocal effective_tensor
                require(
                    len(args) == 1
                    and not kwargs
                    and len(chain) == 3
                    and "adapter" not in call,
                    "missing or repeated adapter",
                )
                geometry(args[0], CLIP, BF16)
                geometry(y, ADAPTER, BF16)
                inp, native = record(args[0]), record(y)
                call["adapter"] = dict(input=inp, native=native, effective=None)
                require(
                    inp == t["clip"]["cast"] and native == record(chain[-1].to(BF16)),
                    "unverified native adapter result",
                )
                chain.clear()
                if i == 0:
                    weights = {k: record(v) for k, v in mod.named_parameters()}
                    require(weights, "missing native adapter parameters")
                    t["adapter_weights_sha256"] = digest(canonical(weights))
                    self.check_controls("adapter_weights_sha256")
                else:
                    require(
                        native == t["calls"][0]["adapter"]["native"],
                        "native adapter drift on fixed input",
                    )
                if self.arm == "D":
                    require(
                        inp == self.store.refs["B"]["calls"][i]["adapter"]["input"],
                        "old adapter did not execute on B input",
                    )
                    same_input = inp["sha256"] == H200_CAST
                    require(
                        not same_input or native["sha256"] == H200_OLD,
                        "registered old-on-B mismatch",
                    )
                    t["old_on_b"]["h200_reference_applicable"] = same_input
                    if inp == self.store.refs["A"]["calls"][i]["adapter"]["input"]:
                        require(
                            native
                            == self.store.refs["A"]["calls"][i]["adapter"]["native"],
                            "old adapter mismatch on identical A operand",
                        )
                replacement, effective = self.store.returned("adapter", y, native, i)
                call["adapter"]["effective"] = effective
                effective_tensor = replacement
                t["operations"]["adapter"] += 1
                return replacement

            def conditioning(mod, args, output):
                nonlocal consumed
                require(
                    not consumed
                    and effective_tensor is not None
                    and isinstance(output, tuple)
                    and len(output) == 4
                    and output[3] is effective_tensor,
                    "effective adapter was not consumed",
                )
                consumed = True

            def exit_model(mod, args, y):
                require(
                    consumed and "prediction" not in call,
                    "missing adapter or extra prediction",
                )
                geometry(y, LATENT, BF16)
                call["prediction"] = record(y)

            with ExitStack() as hooks:
                hooks.enter_context(
                    current_model.register_forward_pre_hook(enter, with_kwargs=True)
                )
                for child_mod in (adapter.norm1, adapter.ff, adapter.norm2):
                    hooks.enter_context(child_mod.register_forward_hook(child))
                hooks.enter_context(
                    adapter.register_forward_hook(returned, with_kwargs=True)
                )
                hooks.enter_context(
                    current_model.condition_embedder.register_forward_hook(conditioning)
                )
                hooks.enter_context(current_model.register_forward_hook(exit_model))
                pred = native_predict(current_model, *args, **kw)
            require("prediction" in call, "native model hooks did not fire")
            t["calls"].append(t.pop("pending"))
            if self.arm == "D":
                t["old_on_b"]["verified_calls"] += 1
            if i % 10 == 0 or i == 99:
                self.save()
            return pred

        with (
            model.register_forward_pre_hook(count),
            adapter.register_forward_pre_hook(count),
            patch.object(stage, "_predict_noise", predict),
        ):
            result = invoke()
        require(
            len(t["calls"]) == 100 and counts == {"model": 100, "adapter": 100},
            "unexpected model/adapter execution count",
        )
        geometry(result.latents, LATENT, BF16)
        t["final_latent"] = record(result.latents)
        return result

    def decode(self, stage, invoke):
        t = self.trace
        native_decode = stage.decode
        streaming = None
        frame_count = 0

        def decode(latents, server_args, *, vae_dtype, on_frames=None):
            nonlocal streaming
            require(streaming is None, "extra decode")
            streaming = on_frames is not None
            t["decoder_input"] = record(latents)
            require(
                t["decoder_input"] == t["final_latent"],
                "decoder input differs from final latent",
            )
            self.save()

            def frames(chunk):
                nonlocal frame_count
                require(
                    isinstance(chunk, torch.Tensor) and chunk.ndim == 5,
                    "invalid pre-codec tensor",
                )
                count = chunk.shape[2]
                require(
                    0 < count <= 25 - frame_count, "unexpected pre-codec frame count"
                )
                geometry(chunk, (1, 3, count, VIDEO_SIZE, VIDEO_SIZE), torch.float32)
                frame_count += count
                t["chunks"].append(record(chunk))
                self.save()
                return on_frames(chunk)

            return native_decode(
                latents,
                server_args,
                vae_dtype=vae_dtype,
                on_frames=frames if streaming else None,
            )

        with patch.object(stage, "decode", decode):
            result = invoke()
        require(streaming is not None, "native decode was not observed")
        if result.output is not None:
            video = result.output
            require(
                isinstance(video, torch.Tensor)
                and tuple(video.shape) == (1, 3, 25, VIDEO_SIZE, VIDEO_SIZE)
                and video.dtype == torch.float32,
                "unexpected assembled output",
            )
            t["assembled"] = record(video)
        require(
            frame_count == (25 if streaming else 0)
            and (streaming or t["assembled"] is not None),
            "incomplete decode coverage",
        )
        return result


def measure(original, stage, batch, server):
    global WORKER
    require(dist.is_initialized(), "distributed worker has no rank")
    rank = dist.get_rank()
    if WORKER is None:
        WORKER = Worker(
            Store(os.environ["WAN_ROOT"], os.environ["WAN_ARM"], rank),
            dist.get_world_size(),
        )
    require(WORKER.store.rank == rank, "worker changed rank")
    return WORKER.run(original, stage, batch, server)
