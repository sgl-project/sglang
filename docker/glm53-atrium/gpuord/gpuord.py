#!/usr/bin/env python3
# gpuord.py PROBE_JSON WORK_JSON [--min-gain PCT] [--json OUT]: choose the stage -> GPU order of one PP4 prefill server.
# stage j runs on physical GPU order[j]; the pipeline period is max_j work_j / speed[order[j]]; pick the order that minimises it.
# Keeps the identity order when the probe failed, a GPU has no speed, the chips' spread is inside the probe's noise,
# or the predicted gain is below --min-gain. Prints `GPUORD order=a,b,c,d pred_gain_pct=x reason=...`; never fails.
import itertools, json, os, socket, sys

def choose(speed, work, noise_rel=None, min_gain_pct=0.3, sockets=None):
    n = len(work); ident = tuple(range(n))
    if not speed or len(speed) != n or any(s is None or s <= 0 for s in speed):
        return ident, 0.0, "no-speed"
    m = sum(speed) / n; spread = (max(speed) - min(speed)) / m
    per = lambda o: max(w / speed[g] for w, g in zip(work, o))
    base = per(ident)
    # ties: fewest moved stages, then fewest stages off their socket
    key = lambda o: (round(per(o), 9), sum(a != b for a, b in zip(o, ident)),
                     sum(sockets[a] != sockets[b] for a, b in zip(o, ident)) if sockets else 0)
    best = min(itertools.permutations(range(n)), key=key)
    gain = 100 * (base / per(best) - 1)
    if noise_rel is not None and spread < 3 * noise_rel:
        return ident, 0.0, f"spread {100*spread:.2f} % < 3 x probe noise {100*noise_rel:.2f} %"
    if gain < min_gain_pct:
        return ident, gain, f"gain {gain:.2f} % < {min_gain_pct} %"
    return best, gain, f"spread {100*spread:.2f} %, noise {100*(noise_rel or 0):.2f} %"

def main(argv):
    probe, workf = argv[0], argv[1]; mg = float(argv[argv.index("--min-gain") + 1]) if "--min-gain" in argv else 0.3
    out = argv[argv.index("--json") + 1] if "--json" in argv else None
    n, speed, noise, work = 4, None, None, None
    try:
        work = json.load(open(workf))["work_ms_ghz"]; n = len(work)
        p = json.load(open(probe)); g = p["per_gpu"]; noise = p.get("noise_rel")
        speed = [g[str(i)]["speed"] for i in range(n)]
        o, gain, why = choose(speed, work, noise, mg)
    except Exception as e:
        o, gain, why = tuple(range(n)), 0.0, f"probe-or-work-unreadable:{type(e).__name__}:{e}"
    rec = dict(host=socket.gethostname().split(".")[0], order=list(o), pred_gain_pct=round(gain, 2), reason=why, speed=speed,
               noise_rel=noise, work_ms_ghz=work, work_file=workf, probe=probe)
    if out:
        try:
            tmp = out + ".tmp"; json.dump(rec, open(tmp, "w")); os.replace(tmp, out)
        except Exception as e:
            why += f"; not written: {type(e).__name__}: {e}"
    print(f"GPUORD host={rec['host']} order={','.join(map(str, o))} pred_gain_pct={gain:.2f} reason={why.replace(' ', '_')} speed={speed}", flush=True)

if __name__ == "__main__":
    main(sys.argv[1:])
