import argparse
import threading

from sglang.cli.utils import get_git_commit_hash
from sglang.version import __version__


def version(args, extra_argv):
    print(f"sglang version: {__version__}")
    print(f"git revision: {get_git_commit_hash()[:7]}")


COOKBOOK_URL = "https://docs.sglang.io/cookbook"
COOKBOOK_EPILOG = (
    f"Deploying a specific model? Its cookbook page at {COOKBOOK_URL} carries the "
    "recommended command for it: GPU count, parallelism, quantization and the "
    "flags that matter for that model."
)


def main():
    parser = argparse.ArgumentParser(
        epilog=COOKBOOK_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # complex sub commands
    subparsers = parser.add_subparsers(dest="subcommand", required=True)
    subparsers.add_parser(
        "serve",
        help="Launch an SGLang server.",
        add_help=False,
    )
    subparsers.add_parser(
        "generate",
        help="Run inference on a multimodal model.",
        add_help=False,
    )

    # simple commands
    subparsers.add_parser(
        "version",
        help="Show the version information.",
    )
    list_parser = subparsers.add_parser(
        "list",
        help="List the models the Cookbook has commands for.",
    )
    list_parser.add_argument(
        "keyword", nargs="?", help="Show only models whose name has it, e.g. qwen."
    )

    args, extra_argv = parser.parse_known_args()

    if args.subcommand in ("serve", "generate"):
        from sglang.multimodal_gen.runtime.utils.process import init_gpu_drivers

        # After the import of torch, the commands ask the drivers for the GPUs.
        # Non-daemon: an early exit waits until the drivers have started.
        threading.Thread(target=init_gpu_drivers).start()

    if args.subcommand == "serve":
        from sglang.cli.serve import serve

        serve(args, extra_argv)
    elif args.subcommand == "generate":
        from sglang.cli.generate import generate

        generate(args, extra_argv)
    elif args.subcommand == "version":
        version(args, extra_argv)
    elif args.subcommand == "list":
        if extra_argv:
            list_parser.error(f"unrecognized arguments: {' '.join(extra_argv)}")
        from sglang.cli.catalog import list_models

        list_models(args.keyword)


if __name__ == "__main__":
    main()
