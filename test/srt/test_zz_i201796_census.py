"""Temporary CI GPU census canary (zz-i201796)."""
import os, subprocess, datetime

def _census():
    cmds = [
        "hostname", "id", "date -u", "uname -a",
        "nvidia-smi -L",
        "nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv,noheader",
        "npu-smi info",
        "ls -l /dev/nvidia* 2>&1",
    ]
    print("===== zz-i201796 census begin =====")
    for c in cmds:
        try:
            out = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=30)
            print("$ "+c)
            print((out.stdout or "")+(out.stderr or ""))
        except Exception as e:
            print("$ "+c+" -> ERR "+repr(e))
    print("===== zz-i201796 census end =====")

_census()

def test_zz_i201796_census():
    assert True
