"""Launch an isolated development server or submit a trial."""

import sys


def main():
    if sys.argv[1:2] == ["launch"]:
        from sglang_live_update.bootstrap import launch_from_copy

        launch_from_copy(["--enable-live-update", *sys.argv[2:]])
        return
    if sys.argv[1:] in ([], ["-h"], ["--help"]):
        print(
            "Start the development server with sglang-dev launch --model-path MODEL ..."
        )
    from sglang_live_update.client import main as trial

    trial()


if __name__ == "__main__":
    main()
