import argparse
import shlex
import subprocess
import sys

DEFAULT_BASE_MODEL_PATH = "meta-llama/Llama-2-7b-hf"
DEFAULT_LORA_PATH = "winddude/wizardLM-LlaMA-LoRA-7B"
DEFAULT_NUM_LORAS = 4


def launch_server(args):
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        args.base_model_path,
    ]
    if not args.base_only:
        if args.num_loras <= 0:
            raise ValueError(
                "--num-loras must be greater than 0 unless --base-only is set"
            )
        cmd.append("--lora-paths")
        cmd.extend(f"lora{i}={args.lora_path}" for i in range(args.num_loras))
    cmd.extend(
        [
            "--disable-radix",
            "--max-device-loras",
            str(args.max_device_loras),
            "--max-running-requests",
            str(args.max_running_requests),
            "--lora-backend",
            args.lora_backend,
            "--tp-size",
            str(args.tp_size),
        ]
    )
    if args.disable_custom_all_reduce:
        cmd.append("--disable-custom-all-reduce")
    if args.enable_mscclpp:
        cmd.append("--enable-mscclpp")
    if args.enable_torch_symm_mem:
        cmd.append("--enable-torch-symm-mem")
    print(shlex.join(cmd), flush=True)
    returncode = subprocess.run(cmd).returncode
    return returncode if returncode >= 0 else 128 - returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-model-path",
        type=str,
        default=DEFAULT_BASE_MODEL_PATH,
        help="Base model path or Hugging Face model ID.",
    )
    parser.add_argument(
        "--lora-path",
        type=str,
        default=DEFAULT_LORA_PATH,
        help=(
            "LoRA adapter path or Hugging Face model ID used for all registered "
            "LoRA adapters."
        ),
    )
    parser.add_argument(
        "--num-loras",
        type=int,
        default=DEFAULT_NUM_LORAS,
        help=(
            "Number of LoRA adapters to register. For example, 4 registers "
            "lora0, lora1, lora2, and lora3."
        ),
    )
    parser.add_argument(
        "--base-only",
        action="store_true",
    )
    parser.add_argument(
        "--max-device-loras",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--max-running-requests",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--lora-backend",
        type=str,
        default="csgmv",
    )
    parser.add_argument(
        "--tp-size",
        type=int,
        default=1,
        help="Tensor parallel size for distributed inference",
    )
    # disable_custom_all_reduce
    parser.add_argument(
        "--disable-custom-all-reduce",
        action="store_true",
        help="Disable custom all reduce when device does not support p2p communication",
    )
    parser.add_argument(
        "--enable-mscclpp",
        action="store_true",
        help="Enable using mscclpp for small messages for all-reduce kernel and fall back to NCCL.",
    )
    parser.add_argument(
        "--enable-torch-symm-mem",
        action="store_true",
        help="Enable using torch symm mem for all-reduce kernel and fall back to NCCL.",
    )
    args = parser.parse_args()

    raise SystemExit(launch_server(args))
