"""Tests for the input-contract validator (moldetr/validation.py)."""

import numpy as np
import pytest

from moldetr.validation import INPUT_LENGTH, validate_spectrum


def test_accepts_valid_spectrum():
    a = np.random.RandomState(0).rand(INPUT_LENGTH)
    out = validate_spectrum(a)
    assert out.shape == (INPUT_LENGTH,)
    assert out.dtype == np.float64


def test_rejects_wrong_length():
    with pytest.raises(ValueError, match="6144"):
        validate_spectrum(np.zeros(5000))


def test_rejects_nonfinite():
    a = np.ones(INPUT_LENGTH)
    a[0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_spectrum(a)


def test_complex_reduced_to_real_with_warning():
    a = np.ones(INPUT_LENGTH, dtype=complex) * (1 + 2j)
    with pytest.warns(UserWarning, match="complex"):
        out = validate_spectrum(a)
    assert not np.iscomplexobj(out)


def test_wrong_resolution_warns():
    with pytest.warns(UserWarning, match="resolution"):
        validate_spectrum(np.ones(INPUT_LENGTH), points_per_hz=10.0)


def test_ravels_2d_input():
    out = validate_spectrum(np.ones((1, INPUT_LENGTH)))
    assert out.shape == (INPUT_LENGTH,)


def test_increasing_ppm_axis_warns():
    a = np.zeros(INPUT_LENGTH)
    with pytest.warns(UserWarning, match="increasing"):
        validate_spectrum(a, ppm_left=1.0, ppm_right=3.0)


def test_border_peak_inside_edge_margin_warns():
    a = np.zeros(INPUT_LENGTH)
    a[100] = 1.0  # inside 300-point left border margin
    with pytest.warns(UserWarning, match="300 points"):
        validate_spectrum(a)


def test_wide_active_span_warns():
    a = np.zeros(INPUT_LENGTH)
    a[200] = 1.0
    a[INPUT_LENGTH - 200] = 1.0  # span = 5744 pts (~1121.9 Hz > 1082.8 Hz)
    with pytest.warns(UserWarning, match="Active signal span"):
        validate_spectrum(a, edge_margin_pts=0)


def test_dominant_outlier_peak_warns():
    a = np.zeros(INPUT_LENGTH)
    a[2000] = 20.0  # dominant solvent/water peak
    a[4000] = 1.0  # secondary analyte peak (20x smaller)
    with pytest.warns(UserWarning, match="Tallest peak is"):
        validate_spectrum(a)


def test_clean_centered_spectrum_emits_no_warnings():
    import warnings

    a = np.zeros(INPUT_LENGTH)
    a[2500] = 1.0
    a[3500] = 0.8
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validate_spectrum(a, points_per_hz=5.12, ppm_left=8.0, ppm_right=6.0)
    assert caught == []


def test_warn_false_suppresses_layout_and_orientation_warnings():
    import warnings

    a = np.zeros(INPUT_LENGTH)
    a[50] = 20.0
    a[INPUT_LENGTH - 50] = 1.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validate_spectrum(a, points_per_hz=10.0, warn=False, ppm_left=1.0, ppm_right=3.0)
    assert caught == []
