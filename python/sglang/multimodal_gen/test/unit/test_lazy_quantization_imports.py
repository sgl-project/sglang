# SPDX-License-Identifier: Apache-2.0
"""Import ratchet: SRT quantization/model_loader and Diffusion loader quantization must load optional backends lazily."""

import subprocess
import sys


def test_quantization_package_lazy_loads_methods():
    code = (
        "import sys\n"
        "from unittest.mock import patch\n"
        "import sglang.srt.layers.quantization as q\n"
        "assert 'sglang.srt.layers.quantization.awq' not in sys.modules\n"
        "assert 'sglang.srt.layers.quantization.auto_round' not in sys.modules\n"
        "assert 'fp8' in q.QUANTIZATION_METHODS\n"
        "assert 'awq' in q.QUANTIZATION_METHODS\n"
        "assert 'sglang.srt.layers.quantization.awq' not in sys.modules\n"
        "cls = q.get_quantization_config('fp8')\n"
        "assert cls.__name__ == 'Fp8Config'\n"
        "assert q.Fp8Config is cls\n"
        "with patch.dict(q.QUANTIZATION_METHODS, {'custom_tmp': cls}):\n"
        "    assert q.QUANTIZATION_METHODS['custom_tmp'] is cls\n"
        "assert 'custom_tmp' not in q.QUANTIZATION_METHODS\n"
        "assert 'sglang.srt.layers.quantization.awq' not in sys.modules\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr or res.stdout


def test_model_loader_package_lazy_exports():
    code = (
        "import sys\n"
        "import sglang.srt.model_loader as ml\n"
        "assert 'sglang.srt.model_loader.loader' not in sys.modules\n"
        "assert 'sglang.srt.model_loader.utils' not in sys.modules\n"
        "assert callable(ml.get_model)\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr or res.stdout


def test_multimodal_loader_quantization_does_not_eager_import_srt_awq():
    code = (
        "import sys\n"
        "import sglang.multimodal_gen.runtime.loader.quantization as lq\n"
        "assert lq._resolve_quant_method_name({'quant_method': 'fp8'}) == 'fp8'\n"
        "assert 'sglang.srt.layers.quantization.awq' not in sys.modules\n"
        "assert 'sglang.srt.layers.quantization.auto_round' not in sys.modules\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr or res.stdout
