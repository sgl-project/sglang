"""Compare complete, same-board worker traces without exporting the request or media."""

import hashlib
import json
import re

from record import CASE, HIST, digest, load, require


def fingerprint(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def series(a, b):
    require(len(a) == len(b) and a, "incomplete series")
    misses = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    return dict(
        total=len(a),
        matches=len(a) - len(misses),
        first_miss=next(iter(misses), None),
        misses=misses,
    )


def without(x, keys):
    return {k: v for k, v in x.items() if k not in keys}


def read(root, arm):
    w = root / "arms" / arm
    public = load(root / "report" / (arm + ".json"))
    env = load(w / "env.json")
    require(
        public["arm"] == env["arm"] == arm
        and public["checkout"] == env["checkout"]
        and public["warmup"]
        and public["measured"],
        "missing native execution",
    )
    if arm in HIST:
        require(public["mp4"] == HIST[arm], "native MP4 mismatch")
    ranks = []
    for rank in (0, 1):
        f = w / f"r{rank}.json"
        require(digest(f) == public["rank_files"][str(rank)], "worker receipt changed")
        t = load(f)
        require(
            (t["schema"], t["case"], t["arm"], t["rank"], t["world_size"])
            == ("wan720.worker.v1", CASE, arm, rank, 2)
            and t["complete"] is True
            and t["status"] == "complete"
            and t["final_latent"] == t["decoder_input"]
            and (t["chunks"] or t["assembled"]),
            "incomplete worker",
        )
        require(
            t["runtime"]["torch"] == env["torch"]
            and t["runtime"]["cuda"] == env["cuda"]
            and re.fullmatch(r"[0-9a-f]{64}", t["adapter_weights_sha256"]),
            "unexpected worker environment",
        )
        require(
            [c["index"] for c in t["calls"]] == list(range(100)),
            "missing or reordered CFG call",
        )
        for c in t["calls"]:
            kw = c["args"]["kw"]
            require(
                c["args_sha256"] == fingerprint(c["args"])
                and "hidden_states" in kw
                and "timestep" in kw
                and "encoder_hidden_states" in kw
                and kw["encoder_hidden_states_image"] == [c["adapter"]["input"]]
                and c["adapter"]["input"] == t["clip"]["cast"],
                "invalid call arguments",
            )
            if arm in HIST:
                require(
                    c["adapter"]["native"] == c["adapter"]["effective"]
                    and t["clip"]["native"] == t["clip"]["effective"],
                    "non-identity native control",
                )
        ranks.append(t)
    require(
        ranks[0]["request"] == ranks[1]["request"]
        and ranks[0]["config"] == ranks[1]["config"],
        "rank request mismatch",
    )
    return env, ranks


def pair(a, b, donor):
    for k in ("request", "config", "stages", "adapter_weights_sha256"):
        require(a[k] == b[k], "arm mismatch: " + k)
    for x, y in zip(a["calls"], b["calls"], strict=True):
        kwx, kwy = x["args"]["kw"], y["args"]["kw"]
        ignored = {"hidden_states"}
        if not donor:
            ignored.add("encoder_hidden_states_image")
        require(
            x["args"]["pos"] == y["args"]["pos"]
            and set(kwx) == set(kwy)
            and without(kwx, ignored) == without(kwy, ignored),
            "non-intervened DiT argument changed",
        )
        if x["index"] < 2:
            require(
                kwx["hidden_states"] == kwy["hidden_states"],
                "initial latent or image-latent changed",
            )
        require(
            without(x["prediction"], {"sha256"})
            == without(y["prediction"], {"sha256"}),
            "prediction layout",
        )
        if donor:
            require(
                x["adapter"]["effective"] == y["adapter"]["effective"],
                "wrong adapter intervention",
            )
    require(
        (a["assembled"] is None) == (b["assembled"] is None)
        and len(a["chunks"]) == len(b["chunks"]),
        "decoder topology",
    )
    return dict(
        arguments=series(
            [c["args_sha256"] for c in a["calls"]],
            [c["args_sha256"] for c in b["calls"]],
        ),
        predictions=series(
            [c["prediction"] for c in a["calls"]], [c["prediction"] for c in b["calls"]]
        ),
        final_latent_equal=a["final_latent"] == b["final_latent"],
        decoder_input_equal=a["decoder_input"] == b["decoder_input"],
        decoded=series(
            a["chunks"] + ([a["assembled"]] if a["assembled"] else []),
            b["chunks"] + ([b["assembled"]] if b["assembled"] else []),
        ),
    )


def controls(root):
    ea, a = read(root, "A")
    eb, b = read(root, "B")
    require(
        ea["side"] == "A"
        and eb["side"] == "B"
        and ea["torch"] != eb["torch"]
        and ea["checkout"] == eb["checkout"]
        and ea["board_sha256"] == eb["board_sha256"],
        "different hardware or checkout",
    )
    for x, y in zip(a, b, strict=True):
        pair(x, y, False)
    return ea, a, eb, b


def conclude(root):
    ea, a, eb, b = controls(root)
    ed, d = read(root, "D")
    require(
        without(ed, {"arm"}) == without(ea, {"arm"}),
        "intervention not on historical old stack",
    )
    result = {}
    for r, (x, y, z) in enumerate(zip(a, b, d, strict=True)):
        require(
            z["runtime"] == x["runtime"]
            and z["old_on_b"]["verified_calls"] == 100
            and z["clip"]["native"] == x["clip"]["native"]
            and z["clip"]["effective"] == y["clip"]["effective"],
            "donor provenance failed",
        )
        result[str(r)] = {
            "A_vs_B": pair(x, y, False),
            "D_vs_B": pair(z, y, True),
            "clip_changed": x["clip"]["native"] != y["clip"]["native"],
            "old_adapter_on_B_vs_B": series(
                [c["adapter"]["native"] for c in z["calls"]],
                [c["adapter"]["native"] for c in y["calls"]],
            ),
            "h200_reference_applicable": z["old_on_b"]["h200_reference_applicable"],
        }
    paths = [v["D_vs_B"] for v in result.values()]
    fixed = all(v["decoder_input_equal"] for v in paths)
    return dict(
        ranks=result,
        hardware_pair=ea["board_sha256"],
        checkout=ea["checkout"],
        torch={"A": ea["torch"], "B": eb["torch"]},
        complete_denoise_recovery=fixed
        and all(
            not v["arguments"]["misses"]
            and not v["predictions"]["misses"]
            and v["final_latent_equal"]
            for v in paths
        ),
        fixed_latent_decode_comparable=fixed,
        fixed_latent_decode_equal=all(not v["decoded"]["misses"] for v in paths)
        if fixed
        else None,
        historical_mp4_replayed=HIST,
        donor_mp4=load(root / "report/D.json")["mp4"],
    )
