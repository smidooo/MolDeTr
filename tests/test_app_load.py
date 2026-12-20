"""`app._load` — file parsing + ppm calibration resolution (checkpoint-independent)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def _obj0d(value):
    """A 0-d object array holding one Python value (how the export stores `metadata`)."""
    a = np.empty((), dtype=object)
    a[()] = value
    return a


@pytest.mark.unit
def test_npz_prefers_ppm_axis_padded(app_module, tmp_npz, valid_spectrum):
    axis = np.linspace(9.0, 1.0, 6144)
    path = tmp_npz(spectrum_padded=valid_spectrum, ppm_axis_padded=axis)
    arr, cal = app_module._load(path)
    assert arr.shape == (6144,)
    assert cal["ppm_left"] == pytest.approx(9.0)
    assert cal["ppm_right"] == pytest.approx(1.0)


@pytest.mark.unit
def test_npz_falls_back_to_metadata_ppm(app_module, tmp_npz, valid_spectrum):
    """`metadata` is a pickled object array, so this branch is now reachable only for a trusted
    file. The fallback itself is unchanged — `trusted=True` is what the `examples/` path supplies.
    """
    path = tmp_npz(spec=valid_spectrum, metadata=_obj0d({"left_ppm": 8.0, "right_ppm": 2.0}))
    arr, cal = app_module._load(path, trusted=True)
    assert arr.shape == (6144,)
    assert (cal["ppm_left"], cal["ppm_right"]) == (8.0, 2.0)


class _Payload:
    """Pickles to a call that creates ``path`` when (and only when) it is unpickled."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __reduce__(self):
        return (open, (str(self.path), "w"))


@pytest.mark.unit
def test_untrusted_npz_never_unpickles_unused_metadata(
    app_module, tmp_npz, tmp_path, valid_spectrum
):
    """The trust boundary, stated as a test: an upload's object payload is never executed.

    `docs/INPUT_FORMAT.md` says anything else in the file is ignored, so a valid spectrum carrying
    an unused object `metadata` field loads, with no calibration invented from it. The sentinel is
    created by the payload's `__reduce__` iff something unpickled it.
    """
    sentinel = tmp_path / "payload-ran"
    path = tmp_npz(spec=valid_spectrum, metadata=_obj0d(_Payload(sentinel)))
    arr, cal = app_module._load(path)  # untrusted by default
    assert arr.shape == (6144,)
    assert cal == {}, "calibration must not be invented from ignored metadata"
    assert not sentinel.exists(), "an uploaded object payload was executed"


@pytest.mark.unit
def test_untrusted_npz_object_spectrum_is_refused_without_executing(app_module, tmp_npz, tmp_path):
    """Where an object array IS needed (the spectrum itself) an upload is still refused."""
    sentinel = tmp_path / "payload-ran"
    path = tmp_npz(spec=_obj0d(_Payload(sentinel)))
    with pytest.raises(ValueError, match="Object arrays cannot be loaded"):
        app_module._load(path)
    assert not sentinel.exists()


@pytest.mark.unit
def test_only_paths_inside_examples_are_trusted(app_module, tmp_path, example_paths):
    """`_is_bundled_example` is the whole gate, so pin both of its answers."""
    assert app_module._is_bundled_example(Path(example_paths["roi_S8"]))
    assert not app_module._is_bundled_example(tmp_path / "uploaded.npz")
    # A path that merely *mentions* examples/ elsewhere must not qualify.
    assert not app_module._is_bundled_example(tmp_path / "examples" / "spoof.npz")


@pytest.mark.unit
def test_trust_gate_does_not_depend_on_the_working_directory(app_module, monkeypatch, tmp_path):
    """`build_ui()` wires examples as the RELATIVE path "examples/roi_S8_example.npz", so
    resolving against the process CWD makes the gate depend on where the app was launched from.

    Launching as `python /abs/path/to/MolDeTr/app.py` from elsewhere silently marks every bundled
    example untrusted. That is invisible today only because no bundled example needs pickle — which
    is exactly why it would surface as a mystery the day one does.
    """
    relative = Path("examples/roi_S8_example.npz")
    monkeypatch.chdir(tmp_path)
    assert app_module._is_bundled_example(relative), (
        "a bundled example stopped being trusted purely because the CWD changed"
    )


@pytest.mark.unit
def test_a_relative_path_outside_examples_is_still_untrusted(app_module, monkeypatch, tmp_path):
    """Resolving relative paths against the repo root must not widen the gate."""
    monkeypatch.chdir(tmp_path)
    assert not app_module._is_bundled_example(Path("uploaded.npz"))
    assert not app_module._is_bundled_example(Path("../examples/roi_S8_example.npz"))


@pytest.mark.unit
def test_npz_spec_only_has_no_calibration(app_module, tmp_npz, valid_spectrum):
    _arr, cal = app_module._load(tmp_npz(spec=valid_spectrum))
    assert cal == {}


@pytest.mark.unit
def test_npz_first_key_fallback(app_module, tmp_npz, valid_spectrum):
    # No spectrum_padded / spec key → the first array in the archive is taken as the spectrum.
    arr, cal = app_module._load(tmp_npz(some_weird_key=valid_spectrum))
    assert arr.shape == (6144,) and cal == {}


@pytest.mark.unit
def test_npy_load_no_calibration(app_module, tmp_npy, valid_spectrum):
    arr, cal = app_module._load(tmp_npy(valid_spectrum))
    assert arr.shape == (6144,) and cal == {}


@pytest.mark.unit
def test_real_example_roi_has_ppm_axis(app_module, example_paths):
    arr, cal = app_module._load(example_paths["roi_S10"])
    assert arr.shape[0] == 6144
    assert cal.get("ppm_left") is not None and cal.get("ppm_right") is not None


@pytest.mark.unit
def test_real_synthetic_example_is_complex_without_ppm(app_module, example_paths):
    arr, cal = app_module._load(example_paths["synthetic"])
    assert np.iscomplexobj(arr)  # synthetic_example.npz ships complex64
    assert cal == {}  # spec-only → no calibration → Auto falls back to Hz


# --- ppm axis validation -------------------------------------------------------------------------
# `_load` reduces `ppm_axis_padded` to its two end values, so before this check any array with two
# plausible ends passed as a calibration however wrong the points in between. The accepted axis is
# linear: |axis[i] - (axis[0] + i*step)| <= 1e-3*|step| + 2*eps(dtype)*max|axis|, i.e. at most 0.1 %
# of one point spacing (< 2e-4 Hz on the 0.195 Hz grid) plus the rounding of the stored dtype.

N = 6144
TILT = np.linspace(10.0, 0.0, N)


def _bump(pos: int, frac_of_step: float) -> np.ndarray:
    axis = TILT.copy()
    axis[pos] += frac_of_step * (TILT[1] - TILT[0])
    return axis


def _bad_axes() -> dict[str, tuple[np.ndarray, str]]:
    t = np.linspace(0.0, 1.0, N)
    wiggly = TILT.copy()
    wiggly[3000], wiggly[3001] = wiggly[3001], wiggly[3000]  # one swapped pair, ends untouched
    nan_mid = TILT.copy()
    nan_mid[2000] = np.nan
    inf_mid = TILT.copy()
    inf_mid[2000] = np.inf
    return {
        "2d-row": (TILT[None, :], "1-D"),
        "2d-column": (TILT[:, None], "1-D"),
        "scalar": (np.array(5.0), "1-D"),
        "too-short": (TILT[:5000], "5000"),
        "too-long": (np.linspace(10.0, 0.0, N + 1), "6145"),
        "nan-in-the-middle": (nan_mid, "NaN or Inf"),
        "inf-in-the-middle": (inf_mid, "NaN or Inf"),
        "nan-endpoint": (np.r_[np.nan, TILT[1:]], "NaN or Inf"),
        "constant": (np.full(N, 5.0), "equal"),
        "equal-ends-different-middle": (10.0 * t * (1.0 - t), "equal"),
        "swapped-neighbours": (wiggly, "monotonic"),
        "zigzag": (TILT + 0.05 * np.sin(np.arange(N)), "monotonic"),
        "quadratic": (10.0 * (1.0 - t**2), "linear"),
        "single-point-kink": (_bump(3000, 0.1), "linear"),
        "complex": (TILT + 0j, "real"),
        "strings": (TILT.astype(str), "real"),
    }


@pytest.mark.unit
@pytest.mark.parametrize("name", list(_bad_axes()))
def test_malformed_ppm_axis_is_rejected_not_reduced_to_its_endpoints(
    app_module, tmp_npz, valid_spectrum, name
):
    axis, reason = _bad_axes()[name]
    path = tmp_npz(spectrum_padded=valid_spectrum, ppm_axis_padded=axis)
    with pytest.raises(ValueError, match=reason):
        app_module._load(path)


@pytest.mark.unit
def test_ppm_axis_length_must_match_the_spectrum(app_module, tmp_npz):
    """Both the axis and the spectrum must be the 6144-point contract, sample for sample."""
    short = np.abs(np.random.RandomState(1).rand(5000))
    path = tmp_npz(spectrum_padded=short, ppm_axis_padded=np.linspace(10.0, 0.0, N))
    with pytest.raises(ValueError, match="6144.*5000|5000.*6144"):
        app_module._load(path)


@pytest.mark.unit
@pytest.mark.parametrize("left,right", [(10.0, 0.0), (0.0, 10.0), (9.215556, 5.217798)])
def test_linear_axes_of_either_orientation_are_accepted_and_keep_their_endpoints(
    app_module, tmp_npz, valid_spectrum, left, right
):
    axis = np.linspace(left, right, N)
    path = tmp_npz(spectrum_padded=valid_spectrum, ppm_axis_padded=axis)
    _arr, cal = app_module._load(path)
    assert cal == {"ppm_left": float(axis[0]), "ppm_right": float(axis[-1])}  # exact, unchanged


@pytest.mark.unit
def test_float32_axis_rounding_is_within_tolerance(app_module, tmp_npz, valid_spectrum):
    """4 ppm over 6144 points is 0.000651 ppm/point, i.e. ~300 MHz for a 1200 Hz window; float32
    rounding of a 9 ppm value is ~5e-7 ppm."""
    axis = np.linspace(9.2, 5.2, N).astype(np.float32)
    path = tmp_npz(spectrum_padded=valid_spectrum, ppm_axis_padded=axis)
    _arr, cal = app_module._load(path)
    assert cal["ppm_left"] == pytest.approx(9.2, abs=1e-6)
    assert cal["ppm_right"] == pytest.approx(5.2, abs=1e-6)


@pytest.mark.unit
def test_linearity_tolerance_is_a_tenth_of_a_percent_of_one_point(
    app_module, tmp_npz, valid_spectrum
):
    """Pin both sides of the documented tolerance: 1e-4 of a step passes, 1e-2 of a step fails."""
    ok = tmp_npz("ok.npz", spectrum_padded=valid_spectrum, ppm_axis_padded=_bump(3000, 1e-4))
    app_module._load(ok)
    bad = tmp_npz("bad.npz", spectrum_padded=valid_spectrum, ppm_axis_padded=_bump(3000, 1e-2))
    with pytest.raises(ValueError, match="linear"):
        app_module._load(bad)


@pytest.mark.unit
@pytest.mark.parametrize("left,right", [(np.nan, 2.0), (8.0, np.inf), (5.0, 5.0)])
def test_trusted_metadata_endpoints_are_validated_too(
    app_module, tmp_npz, valid_spectrum, left, right
):
    path = tmp_npz(spec=valid_spectrum, metadata=_obj0d({"left_ppm": left, "right_ppm": right}))
    with pytest.raises(ValueError, match="NaN or Inf|equal"):
        app_module._load(path, trusted=True)


@pytest.mark.unit
def test_the_real_bundled_axes_pass_the_validation(app_module, example_paths):
    """The shipped ROI examples (float64, linear to ~5e-12 of a step) must never be rejected."""
    for key in ("roi_S8", "roi_S10"):
        _arr, cal = app_module._load(example_paths[key])
        assert cal["ppm_left"] > cal["ppm_right"]


# --- review findings: overflow, object axis, pinned tolerance boundary ----------------------------


@pytest.mark.unit
def test_all_finite_axis_whose_span_overflows_is_rejected(app_module, tmp_npz, valid_spectrum):
    """Every value is finite, but x[-1] - x[0] = -2e308 is -Inf: step and residual become Inf/NaN
    and `NaN > tolerance` is False, so the linearity check used to pass silently."""
    axis = np.linspace(-1.0, 1.0, N) * 1e308
    assert np.all(np.isfinite(axis))
    path = tmp_npz(spectrum_padded=valid_spectrum, ppm_axis_padded=axis)
    with pytest.raises(ValueError, match="overflow|representable"):
        app_module._load(path)


@pytest.mark.unit
@pytest.mark.parametrize("trusted_meta", [(-1e308, 1e308), (1e308, -1e308)])
def test_trusted_metadata_endpoints_with_overflowing_span_are_rejected(
    app_module, tmp_npz, valid_spectrum, trusted_meta
):
    left, right = trusted_meta
    path = tmp_npz(spec=valid_spectrum, metadata=_obj0d({"left_ppm": left, "right_ppm": right}))
    with pytest.raises(ValueError, match="overflow|representable"):
        app_module._load(path, trusted=True)


@pytest.mark.unit
def test_untrusted_object_ppm_axis_is_refused_without_executing(
    app_module, tmp_npz, tmp_path, valid_spectrum
):
    sentinel = tmp_path / "payload-ran"
    path = tmp_npz(spectrum_padded=valid_spectrum, ppm_axis_padded=_obj0d(_Payload(sentinel)))
    with pytest.raises(ValueError, match="Object arrays cannot be loaded"):
        app_module._load(path)
    assert not sentinel.exists(), "an uploaded object payload was executed"


@pytest.mark.unit
def test_float64_tolerance_boundary_is_one_thousandth_of_a_point(
    app_module, tmp_npz, valid_spectrum
):
    """The engineering validation limit, pinned on both sides: 0.9e-3 of a spacing passes and
    1.1e-3 fails. It is a validation choice, not a measured property of the model."""
    app_module._load(
        tmp_npz("in.npz", spectrum_padded=valid_spectrum, ppm_axis_padded=_bump(3000, 0.9e-3))
    )
    out = tmp_npz("out.npz", spectrum_padded=valid_spectrum, ppm_axis_padded=_bump(3000, 1.1e-3))
    with pytest.raises(ValueError, match="linear"):
        app_module._load(out)


@pytest.mark.unit
def test_float32_rounding_allowance_applies_only_to_float32_storage(
    app_module, tmp_npz, valid_spectrum
):
    """8 -> 7 ppm over 6144 points (spacing 1.6e-4 ppm, a 1.0 ppm window): float32 rounds each
    value by up to ~5e-7 ppm, about 3e-3 of a spacing, so the dtype allowance is what admits it.
    The same rounded values held as float64 get no allowance and are refused."""
    f32 = np.linspace(8.0, 7.0, N).astype(np.float32)
    app_module._load(tmp_npz("f32.npz", spectrum_padded=valid_spectrum, ppm_axis_padded=f32))
    f64 = f32.astype(np.float64)
    with pytest.raises(ValueError, match="linear"):
        app_module._load(tmp_npz("f64.npz", spectrum_padded=valid_spectrum, ppm_axis_padded=f64))
