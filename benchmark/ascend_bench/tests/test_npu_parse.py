from pathlib import Path

from asc_bench.npu import parse_hbm_used_mb

FIXTURE = Path(__file__).parent / "fixtures" / "npu_smi_sample.txt"


def test_fixture_parses_both_dies():
    # real `npu-smi info` capture from the A3 bench host (idle, both dies)
    used = parse_hbm_used_mb(FIXTURE.read_text(encoding="utf-8"))
    # keyed by Phy-ID (Chip repeats per card on multi-card hosts)
    assert used == {2: 3108, 3: 2872}


def test_hugepage_counters_are_ignored():
    # same rows but chip memory lines removed -> nothing to report
    text = "\n".join(
        line
        for line in FIXTURE.read_text(encoding="utf-8").splitlines()
        if "/ 65536" not in line
    )
    assert parse_hbm_used_mb(text) is None


def test_garbage_returns_none():
    assert parse_hbm_used_mb("no table here") is None
    assert parse_hbm_used_mb("") is None


def test_multi_card_host_keys_by_phy_id():
    # real capture from an 8-card / 16-die A3 host: Chip repeats 0/1 per card
    fixture = Path(__file__).parent / "fixtures" / "npu_smi_a3_16npu.txt"
    used = parse_hbm_used_mb(fixture.read_text(encoding="utf-8"))
    assert used is not None
    assert len(used) == 16
    assert set(used) == set(range(16))
    assert all(500 < v < 65536 for v in used.values())
