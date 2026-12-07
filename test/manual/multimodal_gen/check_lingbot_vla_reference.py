# SPDX-License-Identifier: Apache-2.0
"""Record actions in Robbyant's environment; verify them against a running server."""

import argparse
import tempfile
from pathlib import Path

import numpy as np

BASE_CAMERAS = ("camera_top", "camera_wrist_left", "camera_wrist_right")
ROBOTWIN_CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def record(args):
    # Run from the upstream checkout with PYTHONPATH=. and QWEN3VL_PATH set.
    import torch
    from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server
    from lingbotvla.data.vla_data.transform import prepare_images, prepare_language
    from torchvision.transforms.v2 import Resize

    base = args.policy == "base"
    keys = BASE_CAMERAS if base else ROBOTWIN_CAMERAS
    dim = 55 if base else 14
    bf16 = args.dtype == "bf16"
    dtype = torch.bfloat16 if bf16 else torch.float32
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        weights = args.weights.resolve()
        if base:
            # The standalone Base snapshot lacks the deployment wrapper's
            # training-directory layout. Use the upstream real-robot recipe.
            root = Path(tmp)
            (root / "lingbotvla_cli.yaml").symlink_to(
                Path("configs/vla/real_robot/real_robot.yaml").resolve(strict=True)
            )
            link = root / "checkpoints/step/hf_ckpt"
            link.parent.mkdir(parents=True)
            link.symlink_to(weights, target_is_directory=True)
            weights = link
        ref = LingbotVLAv2Server(
            str(weights),
            robot_norm_path="assets/norm_stats/robotwin.json",
            use_bf16=bf16,
            use_fp32=not bf16,
        )
        if not base:
            ref.reset("robotwin")
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            images = {
                k: rng.integers(256, size=(64, 64, 3), dtype=np.uint8) for k in keys
            }
            state = rng.uniform(-0.5, 0.5, dim)
            noise = rng.standard_normal((50, 55), dtype=np.float32)
            task = "Stack the two blocks."
            if base:
                # Base has canonical state/actions, not RoboTwin joint units.
                data = dict(
                    state=torch.tensor(state, dtype=torch.float32),
                    prompt=[task],
                    image={
                        k: Resize(256)(
                            torch.from_numpy(v).permute(2, 0, 1).float().contiguous()
                        )
                        for k, v in images.items()
                    },
                )
                pixels, mask, _, grid = prepare_images(
                    ref.processor.image_processor,
                    data,
                    image_keys=keys,
                    return_image_grid_thw=True,
                )
                tokens, lang_mask = prepare_language(
                    ref.config, ref.language_tokenizer, data
                )
                obs = dict(
                    images=pixels,
                    img_masks=mask,
                    lang_tokens=tokens,
                    lang_masks=lang_mask,
                    state=data["state"],
                    image_grid_thw=grid,
                )
            else:
                obs = ref._prepare_model_input(
                    {
                        **{f"observation.images.{k}": v for k, v in images.items()},
                        "observation.state": state,
                        "task": task,
                    }
                )
            obs["actions"] = (
                ref.vla.model.sample_actions(
                    obs["images"][None].cuda().to(dtype),
                    obs["img_masks"][None].cuda(),
                    obs["lang_tokens"][None].cuda(),
                    obs["lang_masks"][None].cuda(),
                    obs["state"][None].cuda().to(dtype),
                    noise=torch.from_numpy(noise)[None].cuda().to(dtype),
                    image_grid_thw=obs["image_grid_thw"].cuda().long(),
                )[0]
                .float()
                .cpu()
            )
            obs["state"] = obs["state"].float()
            actions = np.asarray(
                obs["actions"]
                if base
                else ref.vla.feature_transform.unapply(obs)["action"]
            )
            if actions.shape != (50, dim) or not np.isfinite(actions).all():
                raise ValueError("Invalid reference actions")
            np.savez(
                args.output / f"{args.policy}-{args.dtype}-{seed}.npz",
                **images,
                state=state,
                noise=noise,
                prompt=task,
                actions=actions,
                dtype=args.dtype,
                policy=args.policy,
            )


def check(args):
    import requests

    url = args.url.rstrip("/") + "/v1/actions"
    meta = requests.get(f"{url}/metadata", timeout=10)
    meta.raise_for_status()
    meta = meta.json()
    for path in args.fixtures:
        with np.load(path, allow_pickle=False) as data:
            keys = BASE_CAMERAS if str(data["policy"]) == "base" else ROBOTWIN_CAMERAS
            if (
                set(keys) != set(meta["input"]["image_keys"])
                or str(data["dtype"]) != meta["runtime"]["materialize_dtype"]
            ):
                raise ValueError(
                    f"{path}: checkpoint or precision does not match the server"
                )
            obs = {
                "images": {k: data[k].tolist() for k in keys},
                "state": data["state"].tolist(),
                "noise": data["noise"].tolist(),
            }
            response = requests.post(
                f"{url}/generations",
                json={"input": {"task": str(data["prompt"]), "observation": obs}},
                timeout=180,
            )
            response.raise_for_status()
            got = np.asarray(response.json()["data"][0]["action"]["values"])
            expected = data["actions"]
            if (
                got.shape != expected.shape
                or not np.isfinite(got).all()
                or not np.isfinite(expected).all()
            ):
                raise ValueError(f"{path}: invalid actions")
            diff = np.abs(got - expected)
            print(
                f"{path.name}: MAE={diff.mean():.8g}, max_abs={diff.max():.8g}",
                flush=True,
            )
            if not (diff.mean() <= args.max_mae and diff.max() <= args.max_abs):
                raise AssertionError(f"{path.name}: reference tolerance exceeded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    writer = commands.add_parser("record")
    writer.add_argument("policy", choices=("base", "robotwin"))
    writer.add_argument("weights", type=Path)
    writer.add_argument("output", type=Path)
    writer.add_argument("--dtype", choices=("bf16", "fp32"), default="fp32")
    writer.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    reader = commands.add_parser("check")
    reader.add_argument("fixtures", type=Path, nargs="+")
    reader.add_argument("--url", default="http://127.0.0.1:30000")
    reader.add_argument("--max-mae", type=float, required=True)
    reader.add_argument("--max-abs", type=float, required=True)
    args = parser.parse_args()
    (record if args.mode == "record" else check)(args)
