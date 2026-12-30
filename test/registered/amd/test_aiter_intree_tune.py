"""In-tree aiter rows and DeepSeek-V4's aiter patches apply only while aiter lacks them."""

import importlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import pandas as pd

from sglang.srt.arg_groups.cuda_graph_hook import (
    generate_prefill_cuda_graph_batch_sizes,
)
from sglang.srt.models.deepseek_common.amd import aiter_intree_tune as it
from sglang.srt.utils import aiter_tuned_tables as tables
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")
register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

try:
    import aiter.jit
    from aiter.jit.core import AITER_CONFIGS

    _HAS_AITER = True
except Exception:  # noqa: BLE001
    _HAS_AITER = False


def _gfx950() -> bool:
    import torch

    return (
        _HAS_AITER
        and bool(torch.version.hip)
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    )


class TestApplyRows(CustomTestCase):
    def test_rows_apply_only_while_aiter_lacks_them(self):
        """A row replaces aiter's only over its base kernel and adds only a missing shape,
        so aiter's merged or re-tuned rows win and no key repeats."""
        table = tables.A8W8_BLOCKSCALE_BPRESHUFFLE
        key = {"gfx": "gfx950", "cu_num": 256, "N": 2048, "K": 7168}
        ck = {"libtype": "ck", "kernelId": 7, "splitK": 0, "kernelName": "ck7"}
        ours = {"libtype": "triton", "kernelId": 0, "splitK": 0, "kernelName": "triton"}
        newer = {"libtype": "asm", "kernelId": 16, "splitK": 1, "kernelName": "newer"}
        base = {"base_" + c: v for c, v in ck.items()}
        aiter_rows = pd.DataFrame(
            [
                {**key, "M": 1, **ck},  # pre-PR -> replaced
                {**key, "M": 2, **ours},  # aiter merged the row
                {**key, "M": 3, **newer},  # aiter re-tuned the shape
                {**key, "M": 5, **ck},  # aiter has a row for an addition's key
            ]
        )
        intree = pd.DataFrame(
            [{**key, "M": m, **ours, **base} for m in (1, 2, 3, 4)]
            + [{**key, "M": m, **ours} for m in (5, 6)]
        )
        out, stats = tables.apply_intree_rows(
            aiter_rows, intree, table.key_cols, table.kernel_cols
        )
        self.assertEqual(
            stats,
            {
                tables.APPLIED: 1,
                tables.UPSTREAM: 1,
                tables.SUPERSEDED: 2,
                tables.MISSING: 1,
                tables.ADDED: 1,
            },
        )
        self.assertEqual(out["M"].tolist(), [1, 2, 3, 5, 6])
        self.assertEqual(
            out["kernelName"].tolist(), ["triton", "triton", "newer", "ck7", "triton"]
        )


def _write_rows(tmp, name, rows):
    path = os.path.join(tmp, name)
    pd.DataFrame(rows).to_csv(path, index=False)
    return [path]


class TestHipblasltRows(CustomTestCase):
    def test_another_rocm_skips_the_hipblaslt_rows(self):
        """ROCm 10's hipBLASLt rejects ROCm 7.2's solution indices at graph capture."""
        row = {"M": 1, "N": 50016, "K": 6144, "splitK": 0, "kernelName": ""}
        with tempfile.TemporaryDirectory() as tmp:
            csvs = _write_rows(
                tmp,
                "bf16.csv",
                [
                    {**row, "libtype": "hipblaslt", "solidx": 7, "rocm": "7.2"},
                    {**row, "M": 2, "libtype": "torch", "solidx": 0, "rocm": None},
                ],
            )
            for rocm, kept in (((7, 2, 26015), [1, 2]), ((10, 0, 0), [2])):
                with (
                    self.subTest(rocm=rocm),
                    mock.patch(
                        "sglang.srt.utils.device.get_hip_version", return_value=rocm
                    ),
                ):
                    out = tables.read_intree_rows(tables.GEMM_BF16, csvs)
                    self.assertEqual(out["M"].tolist(), kept)


class TestInTreeCsvFormat(CustomTestCase):
    """Without aiter: keys are unique per table across its files, and a hipBLASLt row names
    the ROCm major.minor its solution index belongs to (the loader drops a row whose rocm
    does not match the runtime's, so a malformed tag silently disables it everywhere)."""

    def test_keys_unique_and_rocm_tags_well_formed(self):
        for table in tables.TABLES:
            csvs = table.csv_paths()
            if not csvs:
                continue
            with self.subTest(table.name):
                rows = pd.concat(
                    [pd.read_csv(p, dtype={"rocm": str}) for p in csvs],
                    ignore_index=True,
                )
                keys = tables.row_keys(rows, table.key_cols)
                self.assertEqual(len(keys), len(set(keys)))
                if "libtype" not in rows.columns or "rocm" not in rows.columns:
                    continue
                hipblaslt = rows["libtype"] == "hipblaslt"
                tags = rows.loc[hipblaslt, "rocm"]
                self.assertTrue(
                    tags.fillna("").str.fullmatch(r"[1-9]\d*\.\d+").all(),
                    sorted(set(tags.fillna("<empty>"))),
                )
                self.assertTrue(rows.loc[~hipblaslt, "rocm"].isna().all())


def _aiter_commit() -> str:
    try:
        version = importlib.metadata.version("amd-aiter")
    except importlib.metadata.PackageNotFoundError:
        return ""
    match = re.search(r"\+g([0-9a-f]+)", version)
    return match.group(1) if match else ""


# the aiter the in-tree rows were checked against
_TABLES_AITER = "acf8fdf93"


@unittest.skipUnless(_HAS_AITER, "aiter not installed")
class TestInTreeTables(CustomTestCase):
    """On the pinned aiter a re-tuned (superseded) or dropped (missing) shape means the
    in-tree rows need updating."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sglang_intree_tables_test_")
        self._tempdir = tempfile.tempdir
        tempfile.tempdir = self.tmp
        self._env = {t.env: os.environ.pop(t.env, None) for t in tables.TABLES}
        type(AITER_CONFIGS).get_config_file.cache_clear()

    def tearDown(self):
        for env, value in self._env.items():
            os.environ.pop(env, None)
            if value is not None:
                os.environ[env] = value
        tempfile.tempdir = self._tempdir
        type(AITER_CONFIGS).get_config_file.cache_clear()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_rows_are_unique_and_resolve_on_the_pinned_aiter(self):
        pinned = _aiter_commit().startswith(_TABLES_AITER)
        for table in tables.TABLES:
            csvs = table.csv_paths()
            if not csvs:
                continue
            with self.subTest(table.name):
                rows = tables.read_intree_rows(table, csvs)
                self.assertFalse(rows.duplicated(subset=list(table.key_cols)).any())
                stats, path = tables.install_intree_table(
                    table, csvs, out_dir=os.path.join(self.tmp, "out")
                )
                self.assertEqual(path, getattr(AITER_CONFIGS, table.attr))
                if pinned:
                    # a key aiter repeats counts as missing, so this also rules it out
                    self.assertEqual(
                        stats[tables.SUPERSEDED] + stats[tables.MISSING], 0, stats
                    )

    def _ck_module(self, folder, *kernels):
        """A stand-in for aiter's built CK module: the loader only looks for the names."""
        os.makedirs(folder, exist_ok=True)
        module = tables.A8W8_BLOCKSCALE_BPRESHUFFLE.ck_module
        path = os.path.join(folder, module + ".so")
        with open(path, "wb") as f:
            f.write(b"\x7fELF\0" + b"".join(k.encode() + b"\0" for k in kernels))
        return path

    def _kept_ck_rows(self, package, jit_dir, env=None, rebuild=0, arch_rebuild=False):
        """M of the rows kept when aiter's jit package is the folder ``package`` and aiter
        builds in ``jit_dir``. The module is found by Python's own import lookup."""
        from aiter.jit import core

        table = tables.A8W8_BLOCKSCALE_BPRESHUFFLE
        ck = {"N": 3072, "K": 6144, "libtype": "ck", "kernelId": 1, "splitK": 0}
        gfx942 = {**ck, "gfx": "gfx942", "cu_num": 304}
        csvs = _write_rows(
            self.tmp,
            "rows.csv",
            [
                {**gfx942, "M": 1, "kernelName": "ck_v3"},
                {**gfx942, "M": 2, "kernelName": "ck_v"},
                {**ck, "gfx": "gfx950", "cu_num": 256, "M": 3, "kernelName": "ck_v"},
                {**gfx942, "M": 4, "kernelName": "asm", "libtype": "asm"},
            ],
        )
        env = {"GPU_ARCHS": "gfx942", "CU_NUM": "304", **(env or {})}
        importlib.invalidate_caches()
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.dict(sys.modules),
            mock.patch.object(sys, "path", [*sys.path]),
            mock.patch.object(aiter.jit, "__path__", [package]),
            mock.patch.object(core, "get_user_jit_dir", return_value=jit_dir),
            mock.patch.object(core, "AITER_REBUILD", rebuild),
            mock.patch.object(core, "rebuilded_list", []),
            mock.patch.object(core, "_needs_arch_rebuild", return_value=arch_rebuild),
        ):
            sys.modules.pop(f"aiter.jit.{table.ck_module}", None)
            sys.modules.pop(table.ck_module, None)
            if "AITER_JIT_DIR" in env:
                sys.path.insert(0, jit_dir)  # as aiter does at import
            return tables.read_intree_rows(table, csvs)["M"].tolist()

    def test_ck_rows_follow_the_module_aiter_imports(self):
        """aiter raises on a CK kernel its module lacks. It imports by name, so the module can
        be the packaged one while aiter builds in ~/.aiter/jit; a row of any GPU counts."""
        package, cache = (os.path.join(self.tmp, d) for d in ("package", "cache"))
        self._ck_module(package, "ck_v3")
        os.makedirs(cache)
        self.assertEqual(self._kept_ck_rows(package, cache), [1, 4])
        # a rebuild lands in the cache, and aiter still imports the packaged module
        self.assertEqual(self._kept_ck_rows(package, cache, rebuild=1), [1, 4])
        self._ck_module(cache, "ck_v")
        self.assertEqual(self._kept_ck_rows(package, cache), [1, 4])
        env = {"AITER_JIT_DIR": cache}
        self.assertEqual(self._kept_ck_rows(package, cache, env), [2, 3, 4])

    def test_no_ck_row_passes_when_the_module_cannot_be_read(self):
        """An unreadable module is not one that aiter will compile."""
        open(self._ck_module(self.tmp), "wb").close()
        self.assertEqual(self._kept_ck_rows(self.tmp, self.tmp), [4])

    def test_ck_rows_of_a_module_aiter_will_build_match_its_targets(self):
        """aiter compiles the kernels of the rows for GPU_ARCHS and CU_NUM, but looks a GEMM
        up with its GPU's own compute units."""
        old, empty = (os.path.join(self.tmp, d) for d in ("old", "empty"))
        self._ck_module(old, "ck_v3")
        os.makedirs(empty)
        for kwargs in ({"rebuild": 1}, {"arch_rebuild": True}):
            with self.subTest(**kwargs):
                self.assertEqual(self._kept_ck_rows(old, old, **kwargs), [1, 2, 4])
        for env, kept in (
            ({}, [1, 2, 4]),
            ({"CU_NUM": "80"}, [4]),
            ({"GPU_ARCHS": "gfx950", "CU_NUM": "256"}, [3, 4]),
        ):
            with self.subTest(**env):
                self.assertEqual(self._kept_ck_rows(empty, empty, env), kept)

    def test_a_child_process_drops_the_rows_it_cannot_run(self):
        """A child inherits the parent's table in AITER_CONFIG_*, which aiter also keeps as
        its default file. It must not keep the parent's rows, nor lose another CSV's."""
        table = tables.A8W8_BLOCKSCALE_BPRESHUFFLE
        ck = {"gfx": "gfx942", "cu_num": 304, "N": 3072, "K": 6144, "splitK": 0}
        ck |= {"libtype": "ck", "kernelId": 1, "us": 1.0, "tflops": 1.0, "bw": 1.0}
        ck["errRatio"] = 0.0
        rows = [
            {**ck, "M": m, "kernelName": n} for m, n in ((77001, "a"), (77002, "b"))
        ]
        first = _write_rows(self.tmp, "first.csv", rows[:1])
        second = _write_rows(self.tmp, "second.csv", rows[1:])
        built, out = (os.path.join(self.tmp, d) for d in ("built", "out"))
        self._ck_module(built, "a", "b")
        with (
            mock.patch.dict(sys.modules),
            mock.patch.object(aiter.jit, "__path__", [built]),
            mock.patch("aiter.jit.core.get_user_jit_dir", return_value=built),
        ):
            sys.modules.pop(f"aiter.jit.{table.ck_module}", None)
            tables.install_intree_table(table, first, out)
            _, inherited = tables.install_intree_table(table, second, out)
        self.assertEqual(os.environ[table.env], inherited)
        child = """
import sys
from unittest import mock
import aiter.jit
from aiter.jit.core import AITER_CONFIGS
from aiter.ops import gemm_op_a8w8 as gemm
from sglang.srt.utils import aiter_tuned_tables as tables
built, csv, out = sys.argv[1:]
table = tables.A8W8_BLOCKSCALE_BPRESHUFFLE
with (
    mock.patch.object(aiter.jit, "__path__", [built]),
    mock.patch("aiter.jit.core.get_user_jit_dir", return_value=built),
):
    tables.install_intree_table(table, [csv], out)
with (
    mock.patch.object(gemm, "get_gfx", return_value="gfx942"),
    mock.patch.object(gemm, "get_cu_num", return_value=304),
    mock.patch.object(gemm, "get_padded_m", side_effect=lambda m, n, k, gl: m),
):
    path = getattr(AITER_CONFIGS, table.attr)
    found = [gemm.get_CKGEMM_config(m, 3072, 6144, path) for m in (77001, 77002)]
print("FOUND", [c and c["kernelName"] for c in found])
"""
        for held, found in ((("a",), ["a", None]), ((), [None, None])):
            with self.subTest(held=held):
                built = os.path.dirname(
                    self._ck_module(os.path.join(self.tmp, "child"), *held)
                )
                run = subprocess.run(
                    [sys.executable, "-c", child, built, second[0], out],
                    capture_output=True,
                    text=True,
                )
                self.assertIn(f"FOUND {found}", run.stdout, run.stderr[-2000:])

    def test_a_users_table_is_left_alone(self):
        table = tables.A8W8_BLOCKSCALE_BPRESHUFFLE
        user = os.path.join(self.tmp, "mine.csv")
        shutil.copy(getattr(AITER_CONFIGS, table.attr), user)
        with (
            mock.patch.dict(os.environ, {table.env: user}),
            mock.patch.object(tables, "_report", None),
            mock.patch.object(tables, "TABLES", (table,)),
            mock.patch("sglang.srt.utils.aiter.use_aiter", return_value=True),
        ):
            report = tables.install_aiter_tuned_tables()
            self.assertEqual(os.environ[table.env], user)
        self.assertEqual(report, {table.name: f"user {table.env}"})

    def test_inkling2_small_prefill_sizes_have_exact_rows(self):
        """aiter pads an M with no row to a neighbouring M and runs that kernel, so each
        default prefill size needs its own row for Inkling-2-Small's TP8 GEMMs."""
        from aiter import tuned_gemm

        # on the ROCm whose solution indices the rows carry
        with mock.patch(
            "sglang.srt.utils.device.get_hip_version", return_value=(7, 2, 0)
        ):
            tables.install_intree_table(
                tables.GEMM_BF16,
                tables.GEMM_BF16.csv_paths(),
                out_dir=os.path.join(self.tmp, "out"),
            )
        tuned_gemm.get_GEMM_A16W16_config_.cache_clear()
        self.addCleanup(tuned_gemm.get_GEMM_A16W16_config_.cache_clear)
        rows = tuned_gemm.get_GEMM_A16W16_config_()
        sizes = generate_prefill_cuda_graph_batch_sizes(16384)
        # global layers give qkvr three rows per token
        qkvr_sizes = sorted({*sizes, *(3 * s for s in sizes)})
        gemms = {"qkvr": (1896, 4608, qkvr_sizes), "wo_ud": (4608, 768, sizes)}
        bf16 = "torch.bfloat16"
        missing = [
            (name, m)
            for name, (n, k, ms) in gemms.items()
            for m in ms
            if ("gfx950", 256, m, n, k, False, bf16, bf16, False, False) not in rows
        ]
        self.assertEqual(missing, [])

    def test_bpreshuffle_gemm_takes_a_column_major_x_scale(self):
        """The gfx950 bpreshuffle GEMM takes a column-major x_scale at N=7168 K=768
        for every M; at M=177..192 it raised "view size is not compatible"."""
        import torch
        from aiter.jit.utils.chip_info import get_cu_num, get_gfx
        from aiter.ops.shuffle import shuffle_weight

        if (get_gfx(), get_cu_num()) != ("gfx950", 256):
            self.skipTest("the row is tuned for gfx950 with 256 CUs")
        table = tables.A8W8_BLOCKSCALE_BPRESHUFFLE
        tables.install_intree_table(
            table, table.csv_paths(), out_dir=os.path.join(self.tmp, "out")
        )
        n, k = 7168, 768
        fp8 = aiter.dtypes.fp8
        torch.manual_seed(0)
        w = (torch.randn(n, k, device="cuda") * 0.05).to(fp8)
        w_scale = torch.rand(n // 128, k // 128, device="cuda") + 0.5
        w_ref = w.float() * w_scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
        w_shuffled = shuffle_weight(w, (16, 16))
        for m in (176, 177, 184, 192, 193):
            with self.subTest(m=m):
                x = torch.randn(m, k, device="cuda").to(fp8)
                x_scale = (torch.rand(k // 128, m, device="cuda") + 0.5).t()
                out = aiter.gemm_a8w8_blockscale_bpreshuffle(
                    x, w_shuffled, x_scale, w_scale, dtype=torch.bfloat16
                )
                ref = (x.float() * x_scale.repeat_interleave(128, 1)) @ w_ref.t()
                rel = (out.float() - ref).norm() / ref.norm()
                self.assertLess(rel.item(), 0.02)

    @unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
    def test_deepseek_v4_tp8_rows_run_their_own_kernels(self):
        """aiter drops a row it cannot run (an Opus stage it rejects, a FlyDSL name outside
        its catalog) for its heuristic, without an error: every applied DeepSeek-V4 row
        must resolve to its own kernels."""
        import aiter.fused_moe as fm
        import aiter.tuned_gemm as tg

        for table, csv_name, check in (
            (tables.FMOE, "deepseek_v4_tp8.csv", self._check_fmoe_row),
            (tables.GEMM_BF16, "deepseek_v4.csv", self._check_router_gemm_row),
        ):
            csv_path = os.path.join(tables.CONFIG_DIR, table.name, csv_name)
            tables.install_intree_table(
                table, table.csv_paths(), out_dir=os.path.join(self.tmp, "out")
            )
            resolved = pd.read_csv(getattr(AITER_CONFIGS, table.attr))
            resolved_kernels = {
                key: tables.norm_kernel(row, table.kernel_cols)
                for key, (_, row) in zip(
                    tables.row_keys(resolved, table.key_cols), resolved.iterrows()
                )
            }
            rows = tables.read_intree_rows(table, [csv_path])
            self.assertGreater(len(rows), 0, csv_name)
            for key, (_, row) in zip(
                tables.row_keys(rows, table.key_cols), rows.iterrows()
            ):
                # every in-tree key reaches the merged table, run by our kernel or aiter's
                # newer one: a key-format mismatch would otherwise skip every row silently
                self.assertIn(key, resolved_kernels, (table.name, key))
                # rows aiter superseded (possibly all of them) are aiter's business
                if resolved_kernels.get(key) == tables.norm_kernel(
                    row, table.kernel_cols
                ):
                    with self.subTest(table=table.name, row=key):
                        check(fm, tg, row)
        fm.cfg_2stages = None
        tg.get_GEMM_A16W16_config_.cache_clear()

    def _check_fmoe_row(self, fm, tg, row):
        import torch
        from aiter import ActivationType, QuantType, dtypes
        from aiter.ops.flydsl.moe_common import GateMode

        fm.cfg_2stages = None
        md = fm.get_2stage_cfgs(
            *(
                int(row[c])
                for c in ("token", "model_dim", "inter_dim", "expert", "topk")
            ),
            torch.bfloat16,
            dtypes.fp8,
            dtypes.fp4x2,
            QuantType.per_1x32,
            True,
            ActivationType.Silu,
            False,
            0,
            0,
            True,
            GateMode.INTERLEAVE,  # DeepSeek-V4's gate/up layout
            opus_weights_shuffled=True,
            input_dtype=torch.bfloat16,
        )
        self.assertEqual(md.stage1.keywords["kernelName"], row["kernelName1"])
        self.assertEqual(md.stage2.keywords["kernelName"], row["kernelName2"])
        self.assertEqual(md.block_m, int(row["block_m"]))

    def _check_router_gemm_row(self, fm, tg, row):
        tg.get_GEMM_A16W16_config_.cache_clear()
        cfg = tg.get_GEMM_A16W16_tuned_config(
            int(row["M"]), 384, 7168, False, "torch.bfloat16", "torch.bfloat16"
        )
        self.assertEqual(cfg["libtype"], row["libtype"])
        self.assertEqual(int(cfg["solidx"]), int(row["solidx"]))
        if row["libtype"] == "flydsl":
            self.assertEqual(cfg["kernelName"], row["kernelName"])


class TestTritonJson(CustomTestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sglang_intree_json_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _ours(self, name):
        with open(os.path.join(it._INTREE_TRITON_DIR, name)) as f:
            return json.load(f)

    def test_select(self):
        names = sorted(it.INTREE_TRITON_JSON)
        self.assertEqual(len(names), 3)
        stock = {"M_LEQ_1": {"BLOCK_SIZE_M": 8}}
        digests = {
            n: (pr, it._json_digest(stock))
            for n, (pr, _) in it.INTREE_TRITON_JSON.items()
        }
        contents = {
            names[0]: stock,  # pre-PR -> in-tree applies
            names[1]: self._ours(names[1]),  # aiter merged the PR
            # names[2] absent: aiter dropped / renamed the file
        }
        for n, obj in contents.items():
            with open(os.path.join(self.tmp, n), "w") as f:
                json.dump(obj, f, indent=1)
        report = it.IntreeReport()
        with mock.patch.dict(it.INTREE_TRITON_JSON, digests):
            overrides = it.select_triton_overrides(self.tmp, report)
        self.assertEqual(
            report.triton_json,
            {
                names[0]: tables.APPLIED,
                names[1]: tables.UPSTREAM,
                names[2]: tables.MISSING,
            },
        )
        self.assertEqual(
            overrides, {os.path.join(self.tmp, names[0]): self._ours(names[0])}
        )
        # re-tuned upstream differently -> aiter wins
        with open(os.path.join(self.tmp, names[0]), "w") as f:
            json.dump({"M_LEQ_1": {"BLOCK_SIZE_M": 64}}, f)
        report = it.IntreeReport()
        with mock.patch.dict(it.INTREE_TRITON_JSON, digests):
            self.assertEqual(it.select_triton_overrides(self.tmp, report), {})
        self.assertEqual(report.triton_json[names[0]], tables.SUPERSEDED)


def _stock_gfx950_policy(m, hidden_size, w_preshuffle_bf16=False, res_preshuffle=False):
    from aiter.ops.mhc import _mhc_fused_config_gfx950_256

    return _mhc_fused_config_gfx950_256(m, hidden_size, 256)


@unittest.skipUnless(_HAS_AITER, "aiter not installed")
class TestMhcTileM16(CustomTestCase):
    def test_policy(self):
        self.assertTrue(it.mhc_needs_tile_m16(_stock_gfx950_policy, "gfx950"))
        self.assertFalse(it.mhc_needs_tile_m16(_stock_gfx950_policy, "gfx942"))
        patched = it.make_mhc_tile_m16_config(_stock_gfx950_policy)
        self.assertFalse(it.mhc_needs_tile_m16(patched, "gfx950"))  # i.e. "upstream"
        saw_32 = False
        for m in list(range(1, 1025, 7)) + [1024, 1025, 2048, 4096]:
            for bf16 in (False, True):
                old = _stock_gfx950_policy(m, 7168, bf16)
                new = patched(m, 7168, w_preshuffle_bf16=bf16, res_preshuffle=False)
                saw_32 |= old[1] == 32 and not bf16 and m <= 1024
                want_m = 16 if (not bf16 and m <= 1024) else old[1]
                self.assertEqual(new, (old[0], want_m, old[2], old[3]), (m, bf16))
        self.assertTrue(saw_32)

    def test_wraps_an_aiter_without_preshuffled_layouts(self):
        """An aiter whose mHC config takes only (m, hidden_size) raised TypeError."""
        patched = it.make_mhc_tile_m16_config(lambda m, h: _stock_gfx950_policy(m, h))
        self.assertEqual(patched(8, 7168)[1], 16)
        self.assertEqual(patched(4096, 7168), _stock_gfx950_policy(4096, 7168))
        with self.assertRaises(TypeError):
            patched(8, 7168, w_preshuffle_bf16=True)


if __name__ == "__main__":
    unittest.main()
