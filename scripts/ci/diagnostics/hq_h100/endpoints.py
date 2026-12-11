"""Compare complete RGB/PCM streams using one decoder for captures and CI oracles."""

import argparse
import hashlib
import json
import runpy
import subprocess
import zipfile
from pathlib import Path

REFERENCES = {
    "A": (
        "15905063678",
        "a8ad0ec296530d280d2491821b6c34910fa9896f4770a8855456becc2487fa56",
        "15a24135f37e602906564a9e5d81f38f6cee3b0272908b4417ccc5a2b8ad01c9",
    ),
    "B": (
        "16116087389",
        "56ec792b2646e079c3ee8d463cdf0bf473af7158101e97ef143affc2d0e58c95",
        "27e7ca4283257e702bf0a55821748908fafcfaecb1ba77218d3e0248ea29594f",
    ),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def extract(root):
    for arm, (artifact, archive_hash, video_hash) in REFERENCES.items():
        archive = root / f"{artifact}.zip"
        if digest(archive) != archive_hash:
            raise ValueError(f"{arm}: unexpected archive digest")
        member = f"generated/ltx_2_3_hq_pipeline-request-1-{video_hash[:16]}.mp4"
        with zipfile.ZipFile(archive) as z:
            if (
                z.namelist().count(member) != 1
                or z.getinfo(member).file_size > 8_000_000
            ):
                raise ValueError(f"{arm}: missing, repeated or oversized member")
            data = z.read(member)
        if hashlib.sha256(data).hexdigest() != video_hash:
            raise ValueError(f"{arm}: unexpected media digest")
        (root / f"oracle-{arm}.mp4").write_bytes(data)


def stream(path, *args):
    return (
        subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-threads",
                "1",
                "-i",
                str(path),
                *args,
                "-f",
                "hash",
                "-hash",
                "sha256",
                "pipe:1",
            ],
            text=True,
        )
        .strip()
        .removeprefix("SHA256=")
    )


def fingerprint(path):
    return {
        "container": digest(path),
        "rgb": stream(path, "-map", "0:v:0", "-pix_fmt", "rgb24", "-c:v", "rawvideo"),
        "pcm": stream(path, "-map", "0:a:0", "-c:a", "pcm_f32le"),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--extract", action="store_true")
    args = p.parse_args()
    root = args.root
    if args.extract:
        extract(root)
        return
    result = {}
    for arm in ("A", "B"):
        ref = root / f"oracle-{arm[0]}.mp4"
        actual = root / "endpoints" / f"{arm}.mp4"
        expected = fingerprint(ref)
        found = fingerprint(actual) if actual.is_file() else {}
        result[arm] = {
            "reference": expected,
            "actual": found,
            "match": bool(found)
            and found == expected
            and found["container"] == REFERENCES[arm][2],
        }
    output = root / "report" / "endpoints.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print({arm: r["match"] for arm, r in result.items()})
    if not all(r["match"] for r in result.values()):
        raise SystemExit(
            "Endpoint mismatch: do not attribute a stage difference to the historical failure"
        )
    if (root / "report" / "cross.json").is_file():
        media = runpy.run_path(str(Path(__file__).parent / "probe" / "hq_compare.py"))[
            "media"
        ]
        output = root / "endpoints"
        residuals = {
            f"{left}-vs-{right}": media(output / f"{left}.mp4", output / f"{right}.mp4")
            for left, right in (("A", "B"), ("A-from-B", "A"), ("A-from-B", "B"))
        }
        (root / "report" / "cross-media.json").write_text(
            json.dumps(residuals, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
