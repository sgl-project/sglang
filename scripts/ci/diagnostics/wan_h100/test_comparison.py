import json
import tempfile
import unittest
from pathlib import Path

import compare_traces as cmp


def dump(path, obj):
    path.write_text(json.dumps(obj))


def meta(value):
    return dict(
        sha256=cmp.fingerprint(value), shape=[1], dtype="torch.bfloat16", strides=[1]
    )


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "report").mkdir()
        for a in ("A", "B", "D"):
            w = self.root / "arms" / a
            w.mkdir(parents=True)
            upgrade = a == "B"
            mp4 = cmp.HIST.get(a, cmp.HIST["A"])
            env = dict(
                arm=a,
                side="B" if upgrade else "A",
                torch="new" if upgrade else "old",
                cuda="12",
                checkout="same",
                board_sha256="same",
            )
            dump(w / "env.json", env)
            native = meta("A" if a != "B" else "B")
            returned = meta("A" if a == "A" else "B")
            kw = dict(
                encoder_hidden_states_image=[returned],
                encoder_hidden_states=meta("text"),
                hidden_states=meta("noise"),
                timestep=meta(1000),
            )
            args = dict(pos=[], kw=kw)
            hashes = {}
            for rank in (0, 1):
                t = dict(
                    schema="wan720.worker.v1",
                    case=cmp.CASE,
                    arm=a,
                    rank=rank,
                    world_size=2,
                    complete=True,
                    status="complete",
                    config={},
                    request={},
                    stages=["denoise", "decode"],
                    final_latent=returned,
                    decoder_input=returned,
                    chunks=[native] if rank == 0 else [],
                    assembled=None if rank == 0 else native,
                    runtime=dict(torch=env["torch"], cuda="12"),
                    adapter_weights_sha256=meta("weight")["sha256"],
                    clip=dict(native=native, effective=returned, cast=returned),
                    old_on_b=dict(verified_calls=100, h200_reference_applicable=False)
                    if a == "D"
                    else None,
                    calls=[
                        dict(
                            index=i,
                            args=args,
                            args_sha256=cmp.fingerprint(args),
                            prediction=returned,
                            adapter=dict(
                                input=returned, native=native, effective=returned
                            ),
                        )
                        for i in range(100)
                    ],
                )
                f = w / f"r{rank}.json"
                dump(f, t)
                hashes[str(rank)] = cmp.digest(f)
            dump(
                self.root / "report" / f"{a}.json",
                dict(
                    arm=a,
                    historical=cmp.HIST.get(a),
                    warmup=True,
                    measured=True,
                    mp4=mp4,
                    checkout="same",
                    rank_files=hashes,
                ),
            )

    def mutate(self, fn, arm="D", rank=1):
        f = self.root / "arms" / arm / f"r{rank}.json"
        t = cmp.load(f)
        fn(t)
        dump(f, t)
        p = self.root / "report" / f"{arm}.json"
        r = cmp.load(p)
        r["rank_files"][str(rank)] = cmp.digest(f)
        dump(p, r)

    def test_decode_residual(self):
        result = cmp.conclude(self.root)
        self.assertTrue(result["complete_denoise_recovery"])
        self.assertFalse(result["fixed_latent_decode_equal"])

    def test_late_prediction_mismatch(self):
        self.mutate(lambda t: t["calls"][84].update(prediction=meta("other")))
        r = cmp.conclude(self.root)
        self.assertFalse(r["complete_denoise_recovery"])
        self.assertEqual(r["ranks"]["1"]["D_vs_B"]["predictions"]["misses"], [84])

    def test_bad_donor_rejected(self):
        self.mutate(lambda t: t["calls"][50]["adapter"].update(effective=meta("other")))
        with self.assertRaises(ValueError):
            cmp.conclude(self.root)

    def test_missing_prediction_rejected(self):
        self.mutate(lambda t: t["calls"].pop(50), "B")
        with self.assertRaises(ValueError):
            cmp.controls(self.root)

    def test_bad_historical_video_rejected(self):
        p = self.root / "report/B.json"
        r = cmp.load(p)
        r["mp4"] = cmp.HIST["A"]
        dump(p, r)
        with self.assertRaises(ValueError):
            cmp.controls(self.root)

    def test_intervened_text_rejected(self):
        def change(t):
            c = t["calls"][67]
            c["args"]["kw"]["encoder_hidden_states"] = meta("incorrect text")
            c["args_sha256"] = cmp.fingerprint(c["args"])

        self.mutate(change)
        with self.assertRaises(ValueError):
            cmp.conclude(self.root)
