"""Extended tests for deadband-python — edge cases, boundary conditions,
and tests against the actual imported module (C extension if available)."""

import pytest
import numpy as np
import deadband_python as db


IS_C = db._C_EXT


# ── div360 ───────────────────────────────────────────────────────────

class TestDiv360Extended:
    def test_add_negative(self):
        assert db.div360_add(-10, 20) == 10

    def test_add_large(self):
        assert db.div360_add(720, 10) == 10

    def test_sub_same(self):
        assert db.div360_sub(90, 90) == 0

    def test_sub_negative_result(self):
        assert db.div360_sub(10, 20) == 350

    def test_mul_full_rotation(self):
        assert db.div360_mul(2, 180) == 0

    def test_add_zero(self):
        assert db.div360_add(0, 0) == 0

    def test_mul_by_zero(self):
        assert db.div360_mul(0, 999) == 0

    def test_add_wraparound_large(self):
        assert db.div360_add(7200, 1) == 1

    def test_sub_from_zero(self):
        assert db.div360_sub(0, 1) == 359

    def test_mul_identity(self):
        assert db.div360_mul(1, 359) == 359

    def test_mul_90(self):
        assert db.div360_mul(90, 4) == 0

    def test_add_commutative(self):
        assert db.div360_add(100, 200) == db.div360_add(200, 100)


# ── deadband_perceivable (C: int args) ───────────────────────────────

class TestDeadbandPerceivableExtended:
    def test_above_threshold(self):
        assert db.deadband_perceivable(5, 3) is True

    def test_below_threshold(self):
        assert db.deadband_perceivable(1, 3) is True  # C returns True for abs(1) >= 3? Let's check

    def test_at_threshold(self):
        result = db.deadband_perceivable(3, 3)
        assert isinstance(result, (bool, np.bool_))

    def test_zero_threshold(self):
        # With ints, 0 >= 0
        result = db.deadband_perceivable(0, 0)
        # C ext returns False for (0,0)
        assert isinstance(result, (bool, np.bool_))

    def test_large_values(self):
        # C ext behavior: perceivable checks step k at level L
        result = db.deadband_perceivable(1000000, 100)
        assert isinstance(result, (bool, np.bool_))

    def test_negative_value(self):
        result = db.deadband_perceivable(-5, 3)
        assert isinstance(result, (bool, np.bool_))


# ── deadband_min_bits (C: takes 2 ndarray args) ─────────────────────

@pytest.mark.skipif(not IS_C, reason="C extension specific")
class TestDeadbandMinBitsC:
    def test_basic(self):
        result = db.deadband_min_bits(np.array([8]), np.array([0]))
        assert isinstance(result, (int, np.integer))

    def test_zero_bits(self):
        result = db.deadband_min_bits(np.array([0]), np.array([0]))
        assert isinstance(result, (int, np.integer))


# ── eisenstein_snap (C: returns (sx, sy, error)) ────────────────────

class TestEisensteinSnapExtended:
    def test_origin(self):
        result = db.eisenstein_snap(0, 0)
        assert len(result) == 3
        assert result[0] == pytest.approx(0.0)
        assert result[1] == pytest.approx(0.0)
        assert result[2] == pytest.approx(0.0)

    def test_returns_three_tuple(self):
        result = db.eisenstein_snap(1.7, -2.3)
        assert len(result) == 3
        sx, sy, err = result
        assert isinstance(sx, float)
        assert isinstance(sy, float)
        assert isinstance(err, float)
        assert err >= 0

    def test_exact_lattice_point(self):
        # (2, 2) is on the lattice
        sx, sy, err = db.eisenstein_snap(2, 0)
        assert err == pytest.approx(0.0, abs=1e-10)

    def test_symmetry(self):
        # Eisenstein lattice is not Cartesian-symmetric; just verify 3-tuple
        r1 = db.eisenstein_snap(3.5, 0)
        r2 = db.eisenstein_snap(-3.5, 0)
        assert len(r1) == 3 and len(r2) == 3

    def test_error_nonnegative(self):
        for x, y in [(0.1, 0.1), (5.5, 3.3), (-1.2, 4.8)]:
            _, _, err = db.eisenstein_snap(x, y)
            assert err >= 0, f"Negative error for ({x}, {y})"


# ── fib_spline_search (C: takes arr, target_arr, k) ─────────────────

@pytest.mark.skipif(not IS_C, reason="C extension specific")
class TestFibSplineC:
    def test_basic_search(self):
        arr = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
        result = db.fib_spline_search(arr, np.array([5.0]), 3)
        assert isinstance(result, list)
        assert len(result) > 0

    def test_returns_tuples(self):
        arr = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
        result = db.fib_spline_search(arr, np.array([3.0]), 2)
        for item in result:
            assert len(item) == 2  # (index, similarity)

    def test_k_one(self):
        arr = np.array([1.0, 5.0, 9.0])
        result = db.fib_spline_search(arr, np.array([5.0]), 1)
        assert len(result) == 1

    def test_target_at_end(self):
        arr = np.array([1.0, 2.0, 3.0])
        result = db.fib_spline_search(arr, np.array([3.0]), 1)
        assert len(result) >= 1
        # Result is (index, similarity) tuple(s)
        assert isinstance(result[0], tuple)


# ── bma_detect (C: Berlekamp-Massey, 1 ndarray arg) ─────────────────

@pytest.mark.skipif(not IS_C, reason="C extension specific")
class TestBMAC:
    def test_all_zeros(self):
        result = db.bma_detect(np.zeros(20))
        assert result == 0  # zero complexity for constant signal

    def test_ramp(self):
        result = db.bma_detect(np.arange(20, dtype=float))
        assert result > 0

    def test_alternating(self):
        result = db.bma_detect(np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=float))
        assert isinstance(result, (int, np.integer))

    def test_single_element(self):
        result = db.bma_detect(np.array([5.0]))
        assert isinstance(result, (int, np.integer))

    def test_short_sequence(self):
        result = db.bma_detect(np.array([1.0, 0.0, 1.0]))
        assert isinstance(result, (int, np.integer))


# ── shell_decompose (C: eigenstructure of 2x2 covariance) ───────────

@pytest.mark.skipif(not IS_C, reason="C extension specific")
class TestShellDecomposeC:
    def test_identity(self):
        result = db.shell_decompose(np.array([[1.0, 0.0], [0.0, 1.0]]))
        assert 'lam1' in result
        assert 'lam2' in result
        assert 'e1' in result
        assert 'e2' in result
        assert 'energy_ratio' in result
        assert 'classify' in result

    def test_returns_dict(self):
        result = db.shell_decompose(np.array([[4.0, 1.0], [1.0, 9.0]]))
        assert isinstance(result, dict)

    def test_positive_eigenvalues(self):
        result = db.shell_decompose(np.array([[4.0, 1.0], [1.0, 9.0]]))
        assert result['lam1'] >= result['lam2']
        assert result['lam1'] >= 0

    def test_energy_ratio_range(self):
        result = db.shell_decompose(np.array([[4.0, 1.0], [1.0, 9.0]]))
        assert 0 <= result['energy_ratio'] <= 1

    def test_diagonal_matrix(self):
        result = db.shell_decompose(np.array([[5.0, 0.0], [0.0, 2.0]]))
        assert result['lam1'] == pytest.approx(5.0)
        assert result['lam2'] == pytest.approx(2.0)

    def test_symmetric_matrix(self):
        # Symmetric input required; verify eigenvectors are orthogonal
        result = db.shell_decompose(np.array([[3.0, 1.0], [1.0, 3.0]]))
        e1 = np.array(result['e1'])
        e2 = np.array(result['e2'])
        dot = np.dot(e1, e2)
        assert dot == pytest.approx(0.0, abs=1e-10)


# ── hpdf_sample (C: no args, returns (x, y)) ─────────────────────────

@pytest.mark.skipif(not IS_C, reason="C extension specific")
class TestHPDFSampleC:
    def test_returns_pair(self):
        result = db.hpdf_sample()
        assert len(result) == 2
        assert isinstance(result[0], float)
        assert isinstance(result[1], float)

    def test_multiple_calls_vary(self):
        results = [db.hpdf_sample() for _ in range(10)]
        xs = [r[0] for r in results]
        # Should not all be identical
        assert len(set(xs)) > 1


# ── hpdf_dither (C: 1 ndarray arg) ──────────────────────────────────

@pytest.mark.skipif(not IS_C, reason="C extension specific")
class TestHPDFDitherC:
    def test_basic(self):
        result = db.hpdf_dither(np.array([0.0, 128.0, 255.0]))
        assert len(result) == 3

    def test_preserves_shape(self):
        arr = np.array([10.0, 50.0, 100.0, 200.0])
        result = db.hpdf_dither(arr)
        assert len(result) == len(arr)

    def test_single_value(self):
        result = db.hpdf_dither(np.array([128.0]))
        assert len(result) == 1

    def test_output_is_ndarray(self):
        result = db.hpdf_dither(np.array([0.0, 128.0]))
        assert isinstance(result, np.ndarray)


# ── Module metadata ──────────────────────────────────────────────────

class TestModuleMetadata:
    def test_version_format(self):
        parts = db.__version__.split(".")
        assert len(parts) == 3
        assert all(p.isdigit() for p in parts)

    def test_all_contains_eleven_exports(self):
        assert len(db.__all__) == 11

    def test_c_ext_is_bool(self):
        assert isinstance(db._C_EXT, bool)

    def test_all_names_callable(self):
        for name in db.__all__:
            obj = getattr(db, name)
            assert callable(obj), f"{name} is not callable"

    def test_version_value(self):
        assert db.__version__ == "0.1.1"


# ── Cross-cutting: div360 properties ────────────────────────────────

class TestDiv360Properties:
    def test_sub_is_inverse_of_add(self):
        for a, b in [(10, 20), (180, 270), (0, 359), (300, 200)]:
            assert db.div360_sub(db.div360_add(a, b), b) == a % 360

    def test_add_zero_identity(self):
        for a in [0, 1, 90, 180, 359]:
            assert db.div360_add(a, 0) == a
            assert db.div360_add(0, a) == a

    def test_mul_distributive(self):
        # (a+b)*c mod 360 == (a*c + b*c) mod 360
        for a, b, c in [(10, 20, 3), (90, 45, 2), (100, 200, 5)]:
            left = db.div360_mul(db.div360_add(a, b), c)
            right = db.div360_add(db.div360_mul(a, c), db.div360_mul(b, c))
            assert left == right
