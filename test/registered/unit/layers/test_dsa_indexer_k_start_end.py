import ast
import types
import unittest
from pathlib import Path
from typing import List, Optional

import torch


def _extract_cal_indexer_k_start_end():
    """Load DSAAttentionBackend._cal_indexer_k_start_end without GPU/full-SGLang imports."""
    path = (
        Path(__file__).resolve().parents[4]
        / "python/sglang/srt/layers/attention/dsa_backend.py"
    )
    source = path.read_text()
    tree = ast.parse(source)
    method_src = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_cal_indexer_k_start_end":
            method_src = ast.get_source_segment(source, node)
            break
    assert method_src is not None, "_cal_indexer_k_start_end not found"
    lines = method_src.splitlines()
    indent = len(lines[0]) - len(lines[0].lstrip())
    dedented = "\n".join(l[indent:] if len(l) >= indent else l for l in lines)

    ns = {
        "torch": torch,
        "Optional": Optional,
        "List": List,
        "ForwardBatch": object,
        "can_dsa_prefill_cp_interleave": lambda fb: True,
        "get_cp_strategy": lambda: types.SimpleNamespace(
            shard_local_tokens=lambda t: t[::2]
        ),
    }
    exec(dedented, ns)
    return ns["_cal_indexer_k_start_end"]


def _reference_cal_indexer_k_start_end(
    seq_lens_cpu: torch.Tensor,
    extend_seq_lens_cpu: List[int],
    *,
    bs_idx: Optional[List[int]] = None,
    dsa_fp4_index_k: bool = False,
    is_verify: bool = False,
    spec_draft: int = 0,
    device: str = "cpu",
):
    ks_list, ke_list, tb_list = [], [], []
    ks_cpu_list = [] if dsa_fp4_index_k and bs_idx is None else None
    k_offset = 0
    for i in range(len(extend_seq_lens_cpu)):
        seq_len = seq_lens_cpu[i].item()
        ext_len = extend_seq_lens_cpu[i]
        ks = torch.full((ext_len,), k_offset, dtype=torch.int32, device=device)
        if ks_cpu_list is not None:
            ks_cpu_list.append(torch.full((ext_len,), k_offset, dtype=torch.int32))
        kv_len = seq_len + (spec_draft if is_verify else 0)
        ke = ks + torch.arange(
            kv_len - ext_len + 1, kv_len + 1, dtype=torch.int32, device=device
        )
        ks_list.append(ks)
        ke_list.append(ke)
        bi = bs_idx.index(i) if (bs_idx is not None and i in bs_idx) else i
        tb_list.append(torch.full((ext_len,), bi, dtype=torch.int32, device=device))
        if bs_idx is None or i in bs_idx:
            k_offset += seq_len
    ks = torch.cat(ks_list, dim=0)
    ks_cpu = None if ks_cpu_list is None else torch.cat(ks_cpu_list)
    ke = torch.cat(ke_list, dim=0)
    tb = torch.cat(tb_list, dim=0)
    if bs_idx is not None:
        ks, ke, tb = ks[::2], ke[::2], tb[::2]
    return (ks, ke), tb, ks_cpu


class TestDsaIndexerKStartEnd(unittest.TestCase):
    def setUp(self):
        self.fn = _extract_cal_indexer_k_start_end()

    def _run(
        self,
        seq_lens: List[int],
        ext_lens: List[int],
        *,
        bs_idx: Optional[List[int]] = None,
        dsa_fp4_index_k: bool = False,
        is_verify: bool = False,
        spec_draft: int = 0,
        device: str = "cpu",
    ):
        backend = types.SimpleNamespace(
            device=torch.device(device),
            dsa_fp4_index_k=dsa_fp4_index_k,
            speculative_num_draft_tokens=spec_draft,
        )
        fb = types.SimpleNamespace(
            batch_size=len(ext_lens),
            seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
            extend_seq_lens_cpu=ext_lens,
            forward_mode=types.SimpleNamespace(
                is_extend_without_speculative=lambda: True,
                is_target_verify=lambda: is_verify,
            ),
        )
        return self.fn(backend, fb, bs_idx=bs_idx)

    def test_matches_reference_standard_and_fp4_and_verify(self):
        cases = [
            ([10, 4], [3, 2], None, False, False, 0),
            ([4096, 128, 8192, 512], [64, 128, 33, 512], None, True, False, 0),
            ([256, 512, 1024], [1, 7, 15], None, True, True, 4),
            ([100, 200, 300, 400], [0, 5, 0, 12], None, True, False, 0),
        ]
        for seq_lens, ext_lens, bs_idx, fp4, verify, draft in cases:
            (ks, ke), tb, ks_cpu = self._run(
                seq_lens,
                ext_lens,
                bs_idx=bs_idx,
                dsa_fp4_index_k=fp4,
                is_verify=verify,
                spec_draft=draft,
            )
            (r_ks, r_ke), r_tb, r_ks_cpu = _reference_cal_indexer_k_start_end(
                torch.tensor(seq_lens, dtype=torch.int32),
                ext_lens,
                bs_idx=bs_idx,
                dsa_fp4_index_k=fp4,
                is_verify=verify,
                spec_draft=draft,
            )
            self.assertTrue(torch.equal(ks, r_ks))
            self.assertTrue(torch.equal(ke, r_ke))
            self.assertTrue(torch.equal(tb, r_tb))
            self.assertTrue(ks.is_contiguous() and ke.is_contiguous() and tb.is_contiguous())
            if r_ks_cpu is None:
                self.assertIsNone(ks_cpu)
            else:
                self.assertTrue(torch.equal(ks_cpu, r_ks_cpu))

    def test_matches_reference_with_bs_idx_subset_and_reordered(self):
        seq_lens = [100, 250, 400, 80, 512, 64]
        ext_lens = [16, 32, 8, 24, 64, 12]
        for bs_idx in ([0, 2, 4], [5, 1, 3], [2, 2, 0]):
            (ks, ke), tb, ks_cpu = self._run(
                seq_lens, ext_lens, bs_idx=bs_idx, dsa_fp4_index_k=True
            )
            (r_ks, r_ke), r_tb, r_ks_cpu = _reference_cal_indexer_k_start_end(
                torch.tensor(seq_lens, dtype=torch.int32),
                ext_lens,
                bs_idx=bs_idx,
                dsa_fp4_index_k=True,
            )
            self.assertTrue(torch.equal(ks, r_ks))
            self.assertTrue(torch.equal(ke, r_ke))
            self.assertTrue(torch.equal(tb, r_tb))
            self.assertIsNone(ks_cpu)
            self.assertIsNone(r_ks_cpu)

    def test_empty_batch_and_zero_total_tokens(self):
        (ks, ke), tb, ks_cpu = self._run([], [])
        self.assertEqual(ks.numel(), 0)
        self.assertEqual(ke.numel(), 0)
        self.assertEqual(tb.numel(), 0)
        self.assertIsNone(ks_cpu)

        (ks, ke), tb, ks_cpu = self._run([10, 20], [0, 0], dsa_fp4_index_k=True)
        self.assertEqual(ks.numel(), 0)
        self.assertEqual(ks_cpu.numel(), 0)


if __name__ == "__main__":
    unittest.main()
