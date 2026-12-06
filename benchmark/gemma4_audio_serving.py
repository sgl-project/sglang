"""Closed-loop Gemma 4 audio chat benchmark on LibriSpeech test-clean.

Point --data at an openslr/librispeech_asr dataset snapshot containing
clean/test/*.parquet. Only clips at most 29.5 seconds are selected, sorted by ID.
Run the server with radix and multimodal embedding caches disabled, then run:
    python benchmark/gemma4_audio_serving.py --data DATA_DIR --conc 8 --n 128 \
        --out results.json

Dependencies: aiohttp, pyarrow, soundfile, jiwer. Each run warms eight clips,
then reports per-request transcripts, WER and streaming TTFT. Repeat the same
command against baseline and candidate servers with the same model revision.
"""

import argparse
import asyncio
import base64
import glob
import io
import json
import re
import time

import aiohttp
import pyarrow.parquet as pq
import soundfile as sf


def load(data, n):
    rows = []
    for f in sorted(glob.glob(f"{data}/clean/test/*.parquet")):
        for r in pq.read_table(f, columns=["audio", "text", "id"]).to_pylist():
            i = sf.info(io.BytesIO(r["audio"]["bytes"]))
            if i.frames / i.samplerate <= 29.5:
                rows.append((r["id"], r["audio"]["bytes"], r["text"]))
    rows.sort(key=lambda x: x[0])
    return rows[:n]


def norm(s):
    return re.sub(r"[^a-z0-9' ]+", " ", s.lower().replace("’", "'")).split()


async def one(s, a, clip, res):
    cid, b, ref = clip
    body = dict(
        model=a.model,
        temperature=0,
        max_tokens=a.max_tokens,
        stream=True,
        chat_template_kwargs={"enable_thinking": False},
        messages=[
            dict(
                role="user",
                content=[
                    dict(
                        type="input_audio",
                        input_audio=dict(
                            data=base64.b64encode(b).decode(), format="wav"
                        ),
                    ),
                    dict(
                        type="text",
                        text="Transcribe this audio verbatim. Output only the transcript.",
                    ),
                ],
            )
        ],
    )
    t0 = time.perf_counter()
    ttft = None
    out = []
    ok = True
    try:
        async with s.post(f"{a.url}/v1/chat/completions", json=body) as r:
            async for line in r.content:
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                d = line[5:].strip()
                if d == b"[DONE]":
                    break
                dd = json.loads(d)
                delta = dd["choices"][0]["delta"].get("content") or ""
                if delta and ttft is None:
                    ttft = time.perf_counter() - t0
                out.append(delta)
            ok = r.status == 200
    except Exception as e:
        ok = False
        out = [str(e)]
    res.append(
        dict(
            id=cid,
            ok=ok,
            ttft=ttft and ttft * 1e3,
            e2e=(time.perf_counter() - t0) * 1e3,
            text="".join(out),
            ref=ref,
        )
    )


async def run(a):
    clips = load(a.data, a.n)
    res = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
        await asyncio.gather(*[one(s, a, c, []) for c in clips[:8]])
        sem = asyncio.Semaphore(a.conc)

        async def go(c):
            async with sem:
                await one(s, a, c, res)

        t0 = time.perf_counter()
        await asyncio.gather(*[go(c) for c in clips])
        wall = time.perf_counter() - t0
    oks = [r for r in res if r["ok"] and r["ttft"]]
    tt = sorted(r["ttft"] for r in oks)
    q = lambda p: tt[min(len(tt) - 1, int(p * len(tt)))]
    import jiwer

    refs = [" ".join(norm(r["ref"])) for r in oks]
    hyps = [" ".join(norm(r["text"])) for r in oks]
    summ = dict(
        conc=a.conc,
        n=len(res),
        ok=len(oks),
        req_s=len(oks) / wall,
        ttft_mean=sum(tt) / len(tt),
        ttft_p50=q(0.5),
        ttft_p99=q(0.99),
        e2e_mean=sum(r["e2e"] for r in oks) / len(oks),
        wer=jiwer.wer(refs, hyps),
        sample=oks[0]["text"][:120] if oks else "",
        errors=[r["text"][:150] for r in res if not r["ok"]][:2],
    )
    print("RESULT", json.dumps(summ))
    json.dump(dict(summary=summ, results=res), open(a.out, "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="google/gemma-4-E4B-it")
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--conc", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--out", required=True)
    asyncio.run(run(ap.parse_args()))
