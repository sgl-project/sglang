"""Private trace comparison. Only bounded hash summaries go into report/."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

PINS = {
    "A": "bba821131e513e5707b2d72159a27e0bef80bb33",
    "B": "6125e76622e6a01e89fce33c5e0c85de1ce3675e",
}
MP4 = {
    "A": "15a24135f37e602906564a9e5d81f38f6cee3b0272908b4417ccc5a2b8ad01c9",
    "B": "27e7ca4283257e702bf0a55821748908fafcfaecb1ba77218d3e0248ea29594f",
}
AV = ("latents", "audio_latents")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rows(path):
    events = [
        json.loads(line) for line in (path / "trace.jsonl").read_text().splitlines()
    ]
    r = {e["key"]: e for e in events}
    require(len(r) == len(events), "duplicate trace key")
    return r


def finish(path, mode, selected, donor):
    stages = (
        "InputValidationStage TextEncodingStage LTX2TextConnectorStage LTX2HalveResolutionStage "
        "LTX2LoRASwitchStage LTX2SigmaPreparationStage TimestepPreparationStage LTX2AVLatentPreparationStage "
        "LTX2ImageEncodingStage LTX2AVDenoisingStage LTX2UpsampleStage LTX2LoRASwitchStage "
        "LTX2ImageEncodingStage LTX2RefinementStage LTX2AVDecodingStage"
    ).split()
    require(
        (path / "stages").read_text().splitlines() == stages,
        "expected exactly one measured HQ request",
    )
    req = read(path / "request.json")
    expected = dict(
        seed=42,
        width=1920,
        height=1088,
        num_frames=24,
        fps=24,
        num_inference_steps=15,
        guidance_scale=3.0,
        quality="exact",
        prompt="a8973557be42c0883bff97032409cd2de1a8b3f4dfeb1d9534f1b69c1d12635c",
        negative_prompt="3b57a0df38897410505431c481fdc9b8e4b6e86d18b1c425a1bc26ab96067379",
    )
    require(req == expected, "measured request differs from CI request 1: " + str(req))
    cache = read(path / "cache.json")
    require(
        sorted(e[2] for e in cache if e[:2] == [True, "store"])
        == [385351680, 385360896]
        and cache.count([False, "hit"]) == 1,
        "warmup stores / measured Gemma hit differ: " + str(cache),
    )
    r = rows(path)
    keys = [
        "image1.pixels",
        "image2.pixels",
        "up.net.in",
        "up.net.out",
        "decode.rgb",
        "decode.pcm",
        "s2.renoise.video",
        "s2.renoise.audio",
        "draw.video",
        "draw.audio",
    ]
    for s, n, nonterminal, calls in (("s1", 15, 14, 6), ("s2", 3, 3, 2)):
        keys += [f"{s}.loop.{k}" for k in ("clean_latent", "denoise_mask")] + [
            s + ".sigmas"
        ]
        keys += [
            f"{s}.{i}.{kind}.{stream}"
            for i in range(nonterminal)
            for kind in ("sub", "step")
            for stream in ("video", "audio")
        ]
        keys += [f"{s}.{i}.out.{k}" for i in range(n) for k in AV]
        keys += [
            f"{s}.dit0.{i}.{k}"
            for i in range(calls)
            for k in (
                "encoder_hidden_states",
                "audio_encoder_hidden_states",
                "pred.video",
                "pred.audio",
            )
        ]
    for prefix in (
        "s1.mixed",
        "s2.mixed",
        "initial",
        "s1.out",
        "up.in",
        "up.out",
        "s2.out",
        "decode.in",
    ):
        keys += [prefix + "." + k for k in AV]
    require(
        all(k in r and r[k]["native"] for k in keys),
        "missing actual operands: "
        + str([k for k in keys if not r.get(k, {}).get("native")]),
    )
    for key, shape in {
        "initial.latents": [1, 1530, 128],
        "initial.audio_latents": [1, 25, 128],
        "image1.out.image_latent": [1, 510, 128],
        "image2.out.image_latent": [1, 2040, 128],
        "up.out.latents": [1, 6120, 128],
        "decode.rgb": [1, 3, 17, 1088, 1920],
    }.items():
        require(r[key]["native"]["shape"] == shape, "unexpected HQ geometry: " + key)
    require(
        [k for k in r if r[k]["replaced"]] == ([selected] if selected else []),
        "wrong replay count",
    )
    if selected:
        require(
            r[selected]["effective"] == rows(donor)[selected]["native"],
            "wrong effective operand",
        )
    summary = dict(
        mode=mode,
        key=selected,
        donor_trace=digest(donor / "trace.jsonl") if donor else None,
        stages=len(stages),
        events=len(r),
        hashes={
            name: digest(path / name)
            for name in (
                "worker.json",
                "request.json",
                "stages",
                "trace.jsonl",
                "cache.json",
            )
        },
    )
    with (path / "summary.json").open("x") as f:
        json.dump(summary, f, sort_keys=True)


def compare(left, right, *, identity=False):
    a, b = rows(left), rows(right)
    require(
        list(a) == list(b),
        "event sequence changed; inspect both traces before comparing",
    )
    delta = [k for k in a if a[k]["effective"] != b[k]["effective"]]
    native = [k for k in a if a[k]["native"] != b[k]["native"]]
    if identity:
        require(
            not delta and not native,
            f"B->B tensors not identical: {delta[:3]}, {native[:3]}",
        )
    return {
        "events": len(a),
        "different_effective": delta,
        "different_native": native,
        "different_transplantable": [
            k for k in native if a[k]["control"] and b[k]["control"]
        ],
    }


def media(left, right):
    import numpy as np

    def decode(path, *args):
        return subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-i",
                str(path),
                *args,
                "pipe:1",
            ]
        )

    videos, audios = [], []
    for p in (left, right):
        streams = json.loads(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(p)]
            )
        )["streams"]
        (v,) = [s for s in streams if s["codec_type"] == "video"]
        (a,) = [s for s in streams if s["codec_type"] == "audio"]
        require(
            (v["width"], v["height"], a["channels"], int(a["sample_rate"]))
            == (1920, 1088, 2, 48000),
            "wrong video/audio stream format",
        )
        videos.append(
            np.frombuffer(
                decode(p, "-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "rawvideo"),
                np.uint8,
            ).reshape(17, 1088, 1920, 3)
        )
        audios.append(
            np.frombuffer(decode(p, "-map", "0:a:0", "-f", "f32le"), "<f4").astype(
                "float64"
            )
        )
    x, y = audios
    require(x.shape == y.shape and x.size > 0, "audio lengths differ")
    return {
        "rgb_mae_0_255": [
            float(abs(a.astype("int16") - b).mean()) for a, b in zip(*videos)
        ],
        "pcm_samples_interleaved": int(x.size),
        "pcm_equal": bool(np.array_equal(x, y)),
        "pcm_rmse": float(np.mean((x - y) ** 2) ** 0.5),
        "pcm_correlation": float(np.corrcoef(x, y)[0, 1]),
    }


def publish(root, name, data):
    report = root / "report"
    report.mkdir(mode=0o700, exist_ok=True)
    require(not report.is_symlink(), "report directory cannot be a symlink")
    doc = report / (name + ".json")
    content = json.dumps(data, sort_keys=True, indent=2) + "\n"
    if doc.exists():
        require(
            not doc.is_symlink() and doc.read_text() == content,
            "changed report: " + doc.name,
        )
    else:
        with doc.open("x") as f:
            f.write(content)


def command(mode, root):
    require(mode in ("plan", "gate-bb", "cross"), "expected plan, gate-bb or cross")
    os.umask(0o077)
    dirs = {n: root / "private" / n for n in ("A", "B", "BB", "AB")}

    def arm(n):
        p = dirs[n]
        s = read(p / "summary.json")
        require(
            s["mode"] == ("capture" if n in ("A", "B") else "replay"),
            "wrong mode: " + n,
        )
        for f in ("trace.jsonl", "worker.json", "request.json", "stages", "cache.json"):
            require(digest(p / f) == s["hashes"][f], "changed arm file: " + f)
        w = read(p / "worker.json")
        ver = "2.14.1+cu130" if n in ("A", "AB") else "2.15.0+cu134"
        require(
            w["torch"] == ver and w["gpu"] == "NVIDIA H100 80GB HBM3",
            "wrong H100/stack: " + n,
        )
        import uuid

        uuid.UUID(w["uuid"].lower().removeprefix("gpu-"))
        return s, w

    a, wa = arm("A")
    b, wb = arm("B")

    def matched(s, w):
        require(
            w["uuid"] == wb["uuid"]
            and s["hashes"]["request.json"] == b["hashes"]["request.json"],
            "board/request mismatch",
        )

    matched(a, wa)
    ra, rb = rows(dirs["A"]), rows(dirs["B"])
    result = compare(dirs["A"], dirs["B"])

    def first(keys, left, right):
        if not keys:
            return None
        k = keys[0]

        def h(r):
            v = r[k]["effective"]
            return (
                None
                if v is None
                else {f: v[f] for f in ("sha", "dtype", "shape", "stride")}
            )

        return {"key": k, "left": h(left), "right": h(right)}

    eligible = [
        k
        for k in result["different_transplantable"]
        if all(
            ra[k]["native"][f] == rb[k]["native"][f]
            for f in ("shape", "dtype", "stride")
        )
        and ra[k]["native"]["sha"] != rb[k]["native"]["sha"]
    ]
    key = eligible[0] if eligible else "draw.video"
    plan = dict(
        schema=1,
        scope="tensor boundaries only; endpoint oracle is separate",
        board_sha256=hashlib.sha256(wb["uuid"].encode()).hexdigest(),
        old_torch=wa["torch"],
        new_torch=wb["torch"],
        events=len(ra),
        A=a["hashes"],
        B=b["hashes"],
        first=first(result["different_effective"], ra, rb),
        replay_key=key,
        crossover_eligible=bool(eligible),
    )
    publish(root, "plan", plan)
    if mode == "plan":
        print(key)
        return

    def replay(n, base):
        s, w = arm(n)
        matched(s, w)
        require(
            s["key"] == key and s["donor_trace"] == b["hashes"]["trace.jsonl"],
            "wrong donor or selector",
        )
        r = rows(dirs[n])
        require(
            [k for k in r if r[k]["replaced"]] == [key]
            and r[key]["effective"] == rb[key]["native"],
            "unverified substitution",
        )
        if n == "AB":
            ref = rows(dirs[base])
            for k in ref:
                require(
                    r[k]["native"] == ref[k]["native"],
                    "native divergence before intervention: " + k,
                )
                if k == key:
                    break
        return s, r

    bb, rbb = replay("BB", "B")
    delta = compare(dirs["B"], dirs["BB"])
    bad = delta["different_native"] or delta["different_effective"]
    publish(
        root,
        "gate-bb",
        dict(
            passed=not bad,
            first_different_key=bad[0] if bad else None,
            replay_key=key,
            B=b["hashes"],
            BB=bb["hashes"],
        ),
    )
    require(not bad, "failed B->B trace identity; stop")
    if mode == "gate-bb":
        return
    require(eligible, "no differing compatible operand; do not cross")
    ab, rab = replay("AB", "A")
    vs_a = compare(dirs["A"], dirs["AB"])
    vs_b = compare(dirs["B"], dirs["AB"])
    publish(
        root,
        "cross",
        dict(
            replay_key=key,
            native=rab[key]["native"]["sha"],
            effective=rab[key]["effective"]["sha"],
            AB=ab["hashes"],
            first_vs_A=first(vs_a["different_effective"], ra, rab),
            first_vs_B=first(vs_b["different_effective"], rb, rab),
            final={
                k: {
                    n: r[k]["effective"]["sha"]
                    for n, r in (("A", ra), ("B", rb), ("AB", rab))
                }
                for k in (
                    "decode.in.latents",
                    "decode.in.audio_latents",
                    "decode.rgb",
                    "decode.pcm",
                )
            },
        ),
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: hq_compare.py {plan|gate-bb|cross} HQ_DIAG_ROOT")
    command(sys.argv[1], Path(sys.argv[2]).resolve())
