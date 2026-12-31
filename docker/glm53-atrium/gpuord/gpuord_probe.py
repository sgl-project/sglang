#!/usr/bin/env python3
# gpuord_probe.py [--secs S] [--out F] [--gpus 0,1,2,3]: speed of each GPU of this node at its power cap.
# One worker per physical GPU, all four at once (as the server runs): a BF16 + FP4 GEMM mix in a loop; speed = blocks / s.
# Prints one JSON line `GPUORD_PROBE {...}`; never raises to its caller (a failed GPU gets speed null).
import argparse, json, os, signal, subprocess, sys, time

def worker(gpu, secs, go_file, out_file, kinds="bf16,fp8"):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import torch
    r = {"gpu": gpu, "kinds": [], "err": None, "marks": []}
    try:
        torch.cuda.set_device(0)
        d = torch.device("cuda", 0)
        a = torch.randn(8192, 8192, device=d, dtype=torch.bfloat16); b = torch.randn(8192, 8192, device=d, dtype=torch.bfloat16)
        c = torch.empty(8192, 8192, device=d, dtype=torch.bfloat16)
        ops = [lambda: torch.matmul(a, b, out=c)]; r["kinds"].append("bf16 8192^3")
        if "fp8" in kinds:
            try:
                a8 = torch.randn(16384, 8192, device=d).to(torch.float8_e4m3fn); b8 = torch.randn(8192, 8192, device=d).to(torch.float8_e4m3fn)
                one = torch.ones((), device=d)
                g8 = lambda: torch._scaled_mm(a8, b8.t(), scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
                g8(); ops += [g8, g8]; r["kinds"].append("fp8 16384x8192x8192 x2")
            except Exception as e:
                r.setdefault("fp8_errs", []).append(f"{type(e).__name__}: {str(e)[:160]}")
        try:
            if "fp4" not in kinds: raise RuntimeError("fp4 not asked")
            import flashinfer
            M, N, K = 16384, 8192, 8192
            x = torch.randn(M, K, device=d, dtype=torch.bfloat16); w = torch.randn(N, K, device=d, dtype=torch.bfloat16)
            gx = (448 * 6) / x.float().abs().amax(); gw = (448 * 6) / w.float().abs().amax()
            xq, xs = flashinfer.fp4_quantize(x, gx, 16, False, True); wq, ws = flashinfer.fp4_quantize(w, gw, 16, False, True)
            alpha = 1.0 / (gx * gw); y = torch.empty(M, N, device=d, dtype=torch.bfloat16)
            for be in ("cutlass", "cudnn", "trtllm", "auto"):
                try:
                    f = lambda be=be: flashinfer.mm_fp4(xq, wq.T, xs, ws.T, alpha, torch.bfloat16, y, block_size=16, backend=be)
                    f(); torch.cuda.synchronize()
                    ref = (x.float() @ w.float().T)[:64, :64]; rel = ((y[:64, :64].float() - ref).norm() / ref.norm()).item()
                    if rel < 0.3:
                        ops += [f, f]; r["kinds"].append(f"nvfp4 {M}x{N}x{K} x2 ({be}, rel err {rel:.3f})"); break
                except Exception as e:
                    r.setdefault("fp4_errs", []).append(f"{be}: {type(e).__name__}: {str(e)[:120]}")
        except Exception as e:
            r.setdefault("fp4_errs", []).append(f"{type(e).__name__}: {str(e)[:160]}")
        blk = lambda: [o() for o in ops]
        for _ in range(3): blk()
        torch.cuda.synchronize(); t = time.time(); blk(); torch.cuda.synchronize(); dt = time.time() - t
        reps = max(1, int(0.1 / max(dt, 1e-4))); r["block_ms_cold"] = 1e3 * dt; r["reps"] = reps
        open(out_file + ".ready", "w").close()
        t_wait = time.time()
        while not os.path.exists(go_file):
            if time.time() - t_wait > 300: raise TimeoutError("no go from the parent")
            time.sleep(0.005)
        t0 = time.time(); n = 0
        while time.time() - t0 < secs:
            for _ in range(reps): blk()
            torch.cuda.synchronize(); n += reps; r["marks"].append((round(time.time() - t0, 4), n))
    except Exception as e:
        r["err"] = f"{type(e).__name__}: {str(e)[:300]}"
        open(out_file + ".ready", "w").close()
    json.dump(r, open(out_file, "w"))

def smi_sampler(gpus, secs, out):
    q = "timestamp,index,clocks.sm,power.draw,temperature.gpu,utilization.gpu"
    return subprocess.Popen(["timeout", str(secs), "nvidia-smi", f"--id={','.join(map(str, gpus))}", f"--query-gpu={q}",
                             "--format=csv,noheader,nounits", "-lms", "250"], stdout=open(out, "w"), stderr=subprocess.DEVNULL)

def rate(marks, a, b):
    m = [x for x in marks if a <= x[0] <= b]
    return (m[-1][1] - m[0][1]) / (m[-1][0] - m[0][0]) if len(m) >= 2 and m[-1][0] > m[0][0] else None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--secs", type=float, default=20); ap.add_argument("--out", default="/tmp/gpuord-probe")
    ap.add_argument("--gpus", default="0,1,2,3"); ap.add_argument("--worker", nargs=3); ap.add_argument("--kinds", default="bf16,fp8")
    a = ap.parse_args()
    if a.worker: return worker(int(a.worker[0]), a.secs, a.worker[1], a.worker[2], a.kinds)
    os.makedirs(a.out, exist_ok=True); gpus = [int(g) for g in a.gpus.split(",")]
    go = f"{a.out}/go"; t_start = time.time()
    if os.path.exists(go): os.remove(go)
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    ps = []
    def stop(*_):
        for p in ps: p.kill()
        sys.exit(3)
    signal.signal(signal.SIGTERM, stop)
    ps += [subprocess.Popen([sys.executable, os.path.abspath(__file__), "--secs", str(a.secs), "--kinds", a.kinds, "--worker", str(g), go, f"{a.out}/w{g}.json"],
                           env=env) for g in gpus]
    while not all(os.path.exists(f"{a.out}/w{g}.json.ready") for g in gpus) and time.time() - t_start < 300 and all(p.poll() is None for p in ps):
        time.sleep(0.05)
    smi = smi_sampler(gpus, int(a.secs) + 3, f"{a.out}/smi.csv"); open(go, "w").close()
    for p in ps: p.wait(timeout=a.secs + 120)
    smi.wait()
    W = {}
    for g in gpus:
        try: W[g] = json.load(open(f"{a.out}/w{g}.json"))
        except Exception as e: W[g] = {"err": f"no result: {e}", "marks": []}
    clk = {g: [] for g in gpus}
    for l in open(f"{a.out}/smi.csv", errors="ignore"):
        f = [x.strip() for x in l.split(",")]
        try: clk[int(f[1])].append((float(f[2]), float(f[3]), float(f[5])))
        except Exception: pass
    res = {"secs": a.secs, "gpus": gpus, "kinds": W[gpus[0]].get("kinds"), "per_gpu": {}}
    for g in gpus:
        mk = W[g].get("marks", []); busy = [c for c in clk[g] if c[2] >= 90]
        win = {f"{lo:g}-{hi:g}": rate(mk, lo, hi) for lo, hi in ((0, 10), (0, 20), (0, 40), (2, 12), (5, a.secs), (a.secs / 2, a.secs))}
        q = a.secs / 4
        res["per_gpu"][g] = {"err": W[g].get("err"), "kinds": W[g].get("kinds"), "fp4_errs": W[g].get("fp4_errs"),
                             "speed": rate(mk, min(2, a.secs / 5), a.secs), "win": win,
                             "quarters": [rate(mk, i * q, (i + 1) * q) for i in range(4)],
                             "clock_mhz": sum(c[0] for c in busy) / len(busy) if busy else None,
                             "power_w": sum(c[1] for c in busy) / len(busy) if busy else None}
    # noise: per quarter, each GPU's rate relative to the 4-GPU mean of that quarter (removes common drift); spread of those
    try:
        rel = {g: [] for g in gpus}
        for i in range(4):
            v = {g: res["per_gpu"][g]["quarters"][i] for g in gpus}
            m = sum(v.values()) / len(v)
            for g in gpus: rel[g].append(v[g] / m)
        import statistics as st
        res["noise_rel"] = max(st.pstdev(rel[g]) for g in gpus) / 2  # stdev of the mean of 4 quarters
    except Exception:
        res["noise_rel"] = None
    res["wall_s"] = round(time.time() - t_start, 1)
    json.dump(res, open(f"{a.out}/probe.json", "w"), indent=1)
    print("GPUORD_PROBE " + json.dumps({"speed": {g: res["per_gpu"][g]["speed"] for g in gpus}, "clock_mhz": {g: res["per_gpu"][g]["clock_mhz"] for g in gpus},
                                        "noise_rel": res["noise_rel"], "kinds": res["kinds"], "wall_s": res["wall_s"]}), flush=True)

if __name__ == "__main__":
    try: main()
    except Exception as e: print(f"GPUORD_PROBE_FAILED {type(e).__name__}: {e}", flush=True)
