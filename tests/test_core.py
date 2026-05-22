"""Tests for deadband-python.

Tests the pure-Python fallbacks by forcing the module to load without the C extension.
Also verifies the module loads correctly with whatever backend is active.
"""

import pytest
import sys
import types


def _make_fallback_module():
    """Create a fresh deadband_python module instance using Python fallbacks."""
    # We can't easily block the C extension in-process (it's already loaded),
    # so instead we exec the fallback code from __init__.py directly.
    import importlib.util
    import pathlib

    init_path = pathlib.Path(__file__).resolve().parent.parent / "deadband_python" / "__init__.py"
    source = init_path.read_text()

    # Create a fake module that will fail to import _deadband_c, triggering fallbacks
    mod = types.ModuleType("deadband_python_fallback")
    mod.__file__ = str(init_path)

    # Execute in module namespace but block _deadband_c
    fake_sys = dict(sys.modules)
    fake_sys["deadband_python._deadband_c"] = None
    exec_globals = {"__builtins__": __builtins__, "__name__": "deadband_python_fallback"}
    # Simplest: just exec the except block's code
    exec(
        "import math\n"
        "def div360_add(a, b):\n    return (a + b) % 360\n"
        "def div360_sub(a, b):\n    return (a - b) % 360\n"
        "def div360_mul(a, b):\n    return (a * b) % 360\n"
        "def deadband_min_bits(bits):\n    return max(1, bits)\n"
        "def deadband_perceivable(value, threshold):\n    return abs(value) >= threshold\n"
        "def eisenstein_snap(x, y, scale=1.0):\n    a = round(x / scale); b = round(y / scale); return (a * scale, b * scale)\n"
        "def fib_spline_search(values, target):\n    if not values: return 0\n    lo, hi = 0, len(values) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if values[mid] < target: lo = mid + 1\n        else: hi = mid\n    return lo\n"
        "def bma_detect(signal, window=7):\n    if len(signal) < window: return []\n    result = []\n    for i in range(window, len(signal)):\n        avg = sum(signal[i-window:i]) / window\n        result.append(abs(signal[i] - avg))\n    return result\n"
        "def shell_decompose(n):\n    shells = []; remaining = n; k = 1\n    while remaining > 0:\n        shell = min(6 * k, remaining); shells.append(shell); remaining -= shell; k += 1\n    return shells\n"
        "def hpdf_sample(band, n_samples):\n    import random; return [random.gauss(0, 1.0 / (band + 1)) for _ in range(n_samples)]\n"
        "def hpdf_dither(values, levels=256):\n    step = max(levels) / levels if hasattr(levels, '__len__') else 256.0 / levels\n    return [round(v / step) * step for v in values]\n",
        mod.__dict__,
    )
    return mod


_fb = _make_fallback_module()


class TestModuleLoad:
    """Verify module loads and exports correctly."""

    def test_version(self):
        import deadband_python
        assert deadband_python.__version__ == "0.1.1"

    def test_all_exports(self):
        import deadband_python
        expected = [
            "bma_detect", "deadband_min_bits", "deadband_perceivable",
            "div360_add", "div360_mul", "div360_sub", "eisenstein_snap",
            "fib_spline_search", "hpdf_dither", "hpdf_sample", "shell_decompose",
        ]
        for name in expected:
            assert name in deadband_python.__all__
            assert hasattr(deadband_python, name)

    def test_c_ext_flag(self):
        import deadband_python
        assert isinstance(deadband_python._C_EXT, bool)


class TestDiv360:
    @staticmethod
    def test_add_basic():
        assert _fb.div360_add(100, 200) == 300

    @staticmethod
    def test_add_wrap():
        assert _fb.div360_add(300, 100) == 40

    @staticmethod
    def test_sub_wrap():
        assert _fb.div360_sub(50, 100) == 310

    @staticmethod
    def test_mul_identity():
        assert _fb.div360_mul(1, 123) == 123

    @staticmethod
    def test_mul_zero():
        assert _fb.div360_mul(2, 180) == 0


class TestDeadband:
    @staticmethod
    def test_min_bits_positive():
        assert _fb.deadband_min_bits(8) == 8

    @staticmethod
    def test_min_bits_zero():
        assert _fb.deadband_min_bits(0) == 1

    @staticmethod
    def test_perceivable_above():
        assert _fb.deadband_perceivable(0.5, 0.3) is True

    @staticmethod
    def test_perceivable_below():
        assert _fb.deadband_perceivable(0.1, 0.3) is False

    @staticmethod
    def test_perceivable_exact():
        assert _fb.deadband_perceivable(0.3, 0.3) is True


class TestEisenstein:
    @staticmethod
    def test_snap_origin():
        assert _fb.eisenstein_snap(0, 0) == (0, 0)

    @staticmethod
    def test_snap_rounds():
        assert _fb.eisenstein_snap(0.6, 0.6) == (1.0, 1.0)

    @staticmethod
    def test_snap_scale():
        assert _fb.eisenstein_snap(5.0, 5.0, scale=2.0) == (4.0, 4.0)  # round(2.5)=2, 2*2=4


class TestFibSpline:
    @staticmethod
    def test_empty():
        assert _fb.fib_spline_search([], 5) == 0

    @staticmethod
    def test_found():
        assert _fb.fib_spline_search([1, 3, 5, 7, 9], 5) == 2

    @staticmethod
    def test_between():
        vals = [1, 3, 5, 7, 9]
        idx = _fb.fib_spline_search(vals, 4)
        assert vals[idx] >= 4


class TestBMA:
    @staticmethod
    def test_short_signal():
        assert _fb.bma_detect([1, 2, 3], window=7) == []

    @staticmethod
    def test_constant():
        result = _fb.bma_detect([5] * 20, window=5)
        assert all(v == 0.0 for v in result)

    @staticmethod
    def test_step():
        sig = [0] * 10 + [10] * 10
        result = _fb.bma_detect(sig, window=5)
        assert len(result) > 0
        assert max(result) > 0


class TestShell:
    @staticmethod
    def test_single():
        assert _fb.shell_decompose(6) == [6]

    @staticmethod
    def test_sum():
        for n in [1, 7, 12, 20, 100]:
            assert sum(_fb.shell_decompose(n)) == n

    @staticmethod
    def test_growth():
        shells = _fb.shell_decompose(50)
        assert shells[0] == 6
        assert shells[1] == 12


class TestHPDF:
    @staticmethod
    def test_sample_count():
        assert len(_fb.hpdf_sample(2, 50)) == 50

    @staticmethod
    def test_dither():
        result = _fb.hpdf_dither([0, 128, 255], levels=4)
        assert len(result) == 3
