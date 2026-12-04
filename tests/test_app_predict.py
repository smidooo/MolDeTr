"""Detect tab — `app.predict` / `app.predict_ui` scenario matrix (stubbed model, weight-free)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _valid_npz_with_ppm(tmp_npz, spec, left=10.0, right=0.0):
    return tmp_npz(spectrum_padded=spec, ppm_axis_padded=np.linspace(left, right, 6144))


def _download_path(btn) -> str | None:
    """Normalize a gr.DownloadButton value to a filesystem path (gradio may wrap it)."""
    v = btn.value
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, dict):
        return v.get("path")
    return getattr(v, "path", None)


# --- checkpoint gate + no-file (checkpoint-independent) -------------------------------------------


@pytest.mark.unit
def test_no_file_message(app_module):
    _t, _f, msg = app_module.predict(None, 0.3, app_module.AUTO, None, None, 5.12)
    assert msg == "Load a `.npz`/`.npy` spectrum, or pick an example below."


@pytest.mark.unit
def test_checkpoint_absent_message(app_module, tmp_npz, valid_spectrum, monkeypatch):
    monkeypatch.setattr(app_module, "CHECKPOINT", str(Path("does") / "not" / "exist.pth"))
    path = _valid_npz_with_ppm(tmp_npz, valid_spectrum)
    _t, _f, msg = app_module.predict(path, 0.3, app_module.AUTO, None, None, 5.12)
    assert "Checkpoint not found" in msg and "10.5281/zenodo.21217102" in msg


#: The shape of what `moldetr.inference._require_trusted_checkpoint` raises. Reproduced rather than
#: imported: what matters is that the *remedy it names* survives the trip to the screen.
CHECKPOINT_REFUSAL = (
    "Refusing to load weights.pth without weights_only protection.\n"
    "  expected MD5 faf842d1a1d8beae67e0544e28f226b5  (the published checkpoint)\n"
    "  actual   MD5 0000000000000000000000000000dead\n"
    "torch's safe loader rejected this file and it is not the published checkpoint, so loading it "
    "would execute arbitrary code from it. Fetch the published weights with "
    "`python scripts/download_weights.py`, or, if this is a checkpoint you trained and trust, "
    "set MOLDETR_ALLOW_UNTRUSTED_CHECKPOINT=1."
)


@pytest.mark.unit
def test_checkpoint_refusal_reaches_the_user(patch_model, tmp_npz, valid_spectrum, monkeypatch):
    """A refused checkpoint must arrive as a status message, not a bare Gradio "Error" toast.

    The trust gate raises `RuntimeError`, and `_get_model` is called inline inside `run(...)` with
    nothing catching it — while every other failure in `predict` returns a status string. The
    refusal text is the only place the opt-in environment variable is named, so when the exception
    escapes, the single piece of information the user needs in order to load their own weights is
    exactly the piece that never reaches the screen.
    """
    app = patch_model

    def _refuse():
        raise RuntimeError(CHECKPOINT_REFUSAL)

    monkeypatch.setattr(app, "_get_model", _refuse)
    path = _valid_npz_with_ppm(tmp_npz, valid_spectrum)

    try:
        table, fig, msg = app.predict(path, 0.3, app.AUTO, None, None, 5.12)
    except RuntimeError as exc:
        # `raise ... from`, not `pytest.fail`: CodeQL's flow analysis does not know `pytest.fail`
        # is `NoReturn`, so it saw a path reaching the asserts below with `table`/`fig`/`msg`
        # unbound and reported three error-level `py/uninitialized-local-variable` alerts. An
        # explicit raise is unambiguously terminating, and chaining the cause keeps the original
        # traceback that `pytest.fail` would have discarded.
        raise AssertionError(
            "the checkpoint refusal escaped `predict` as an exception, so Gradio shows a bare "
            "'Error' toast and the remedy never reaches the user"
        ) from exc

    assert table is None and fig is None
    assert "MOLDETR_ALLOW_UNTRUSTED_CHECKPOINT" in msg, (
        f"the status message must name the opt-in, which is the only remedy; got: {msg!r}"
    )


# --- validation errors (stub patched, but rejection happens before the model) --------------------


@pytest.mark.unit
def test_wrong_length_rejected(patch_model, tmp_npz):
    app = patch_model
    path = tmp_npz(spec=np.abs(np.random.RandomState(2).rand(5000)))
    table, fig, msg = app.predict(path, 0.3, app.AUTO, None, None, 5.12)
    assert table is None and fig is None
    assert msg.startswith("Invalid spectrum:") and "exactly 6144" in msg


@pytest.mark.unit
def test_nan_rejected(patch_model, tmp_npz, valid_spectrum):
    app = patch_model
    bad = valid_spectrum.copy()
    bad[5] = np.inf
    _t, _f, msg = app.predict(tmp_npz(spec=bad), 0.3, app.AUTO, None, None, 5.12)
    assert msg.startswith("Invalid spectrum:") and "NaN or Inf" in msg


@pytest.mark.unit
def test_complex_warns_but_detects(patch_model, tmp_npz, valid_spectrum):
    app = patch_model
    path = _valid_npz_with_ppm(tmp_npz, valid_spectrum.astype(np.complex64))
    table, _f, msg = app.predict(path, 0.3, app.AUTO, None, None, 5.12)
    assert "Detected **3** multiplet(s)" in msg
    assert "using its real part" in msg
    assert len(table) == 3


# --- ppm mode × bounds → shift-column header -----------------------------------------------------


@pytest.mark.unit
def test_auto_with_calibration_is_ppm(patch_model, tmp_npz, valid_spectrum):
    app = patch_model
    table, _f, _m = app.predict(
        _valid_npz_with_ppm(tmp_npz, valid_spectrum), 0.3, app.AUTO, None, None, 5.12
    )
    assert "δ (PPM)" in table.columns


@pytest.mark.unit
def test_auto_without_calibration_is_hz(patch_model, tmp_npz, valid_spectrum):
    app = patch_model
    table, _f, _m = app.predict(tmp_npz(spec=valid_spectrum), 0.3, app.AUTO, None, None, 5.12)
    assert "δ (HZ)" in table.columns


@pytest.mark.unit
def test_manual_both_bounds_is_ppm(patch_model, tmp_npz, valid_spectrum):
    app = patch_model
    table, _f, _m = app.predict(tmp_npz(spec=valid_spectrum), 0.3, app.MANUAL, 8.0, 2.0, 5.12)
    assert "δ (PPM)" in table.columns


@pytest.mark.unit
def test_manual_single_bound_falls_back_to_hz(patch_model, tmp_npz, valid_spectrum):
    app = patch_model
    table, _f, _m = app.predict(tmp_npz(spec=valid_spectrum), 0.3, app.MANUAL, 8.0, None, 5.12)
    assert "δ (HZ)" in table.columns  # MANUAL without both bounds → Hz


@pytest.mark.unit
def test_none_mode_is_hz(patch_model, tmp_npz, valid_spectrum):
    app = patch_model
    table, _f, _m = app.predict(
        _valid_npz_with_ppm(tmp_npz, valid_spectrum), 0.3, app.NONE, None, None, 5.12
    )
    assert "δ (HZ)" in table.columns  # NONE overrides the file calibration


# --- threshold -----------------------------------------------------------------------------------


@pytest.mark.unit
def test_threshold_one_detects_nothing(patch_model, tmp_npz, valid_spectrum):
    app = patch_model
    table, _f, msg = app.predict(
        _valid_npz_with_ppm(tmp_npz, valid_spectrum), 1.0, app.AUTO, None, None, 5.12
    )
    assert table.empty
    assert msg == "No multiplets passed the detection threshold. Try lowering it."


# --- unreadable input: `predict` must degrade to a message, never a traceback --------------------
#
# `_spec_report` already wraps `_load` in try/except (app.py:106) and shows "⚠ Could not read the
# file". `predict` calls the same `_load` unguarded, so the identical bad file produces a rendered
# Python traceback in the GUI. These pin the parity.


@pytest.mark.unit
def test_corrupt_npz_returns_a_message_not_a_traceback(patch_model, tmp_path):
    app = patch_model
    bad = tmp_path / "corrupt.npz"
    bad.write_bytes(b"PK\x03\x04 truncated, not a real archive")

    table, fig, msg = app.predict(str(bad), 0.3, app.AUTO, None, None, 5.12)

    assert table is None and fig is None
    assert msg.startswith("⚠ Could not read the file:")


@pytest.mark.unit
def test_unsupported_extension_returns_a_message(patch_model, tmp_path):
    """`gr.File(file_types=...)` filters the browser picker, not the callback — the API path and a
    drag-drop that slips through both arrive here as an arbitrary file.
    """
    txt = tmp_path / "spectrum.txt"
    txt.write_text("1.0 2.0 3.0", encoding="utf-8")

    app = patch_model
    _t, _f, msg = app.predict(str(txt), 0.3, app.AUTO, None, None, 5.12)

    assert msg.startswith("⚠ Could not read the file:")


@pytest.mark.unit
def test_uploaded_npz_may_not_execute_a_pickled_payload(patch_model, tmp_path, valid_spectrum):
    """`np.load(..., allow_pickle=True)` on a *user-supplied* file is arbitrary code execution:
    unpickling runs `__reduce__` from the archive.

    The `metadata` branch that needs pickle is only reached when `ppm_axis_padded` is absent, and
    no bundled example takes that path — so refusing pickle for uploads costs nothing today and
    closes the hole. Trusted `examples/` files keep it (see the companion test below).
    """
    sentinel = tmp_path / "payload-ran"

    class Payload:
        def __reduce__(self):
            return (open, (str(sentinel), "w"))

    hostile = tmp_path / "uploaded.npz"
    meta = np.empty((), dtype=object)
    meta[()] = Payload()
    np.savez(hostile, spectrum_padded=valid_spectrum, metadata=meta)

    table, _f, msg = patch_model.predict(str(hostile), 0.3, patch_model.AUTO, None, None, 5.12)

    # The field is unused (no axis is read from it), so the valid spectrum is processed in Hz and
    # the payload is never unpickled. The docs say "anything else in the file is ignored".
    assert not sentinel.exists(), "an uploaded object payload was executed"
    assert "Detected **3** multiplet(s)" in msg
    assert "δ (HZ)" in table.columns, "calibration must not be invented from ignored metadata"


@pytest.mark.unit
def test_bundled_examples_still_load(patch_model, example_paths):
    """The other half of the gate: shipping files stay readable, including the object-array keys."""
    for path in example_paths.values():
        _t, _f, msg = patch_model.predict(path, 0.3, patch_model.AUTO, None, None, 5.12)
        assert not msg.startswith("⚠ Could not read the file:"), f"{path} stopped loading: {msg}"


# --- points_per_hz: a non-positive resolution must be refused, not silently replaced --------------


@pytest.mark.unit
def test_zero_points_per_hz_is_refused_not_silently_defaulted(patch_model, tmp_npz, valid_spectrum):
    """`float(pph) if pph else POINTS_PER_HZ` treats 0 as "unset" and quietly substitutes 5.12.

    A user who clears the field and gets confident-looking results has been told nothing was wrong.
    """
    path = _valid_npz_with_ppm(tmp_npz, valid_spectrum)

    table, fig, msg = patch_model.predict(path, 0.3, patch_model.AUTO, None, None, 0)

    assert table is None and fig is None
    assert "points/Hz" in msg and "positive" in msg


@pytest.mark.unit
def test_negative_points_per_hz_is_refused(patch_model, tmp_npz, valid_spectrum):
    """A negative resolution is truthy, so it sails past the guard and yields a negative Hz window
    and a mirrored axis — wrong numbers rather than an error.
    """
    path = _valid_npz_with_ppm(tmp_npz, valid_spectrum)

    table, fig, msg = patch_model.predict(path, 0.3, patch_model.AUTO, None, None, -5.12)

    assert table is None and fig is None
    assert "points/Hz" in msg and "positive" in msg


# --- calibration is validated BEFORE the model is touched ------------------------------------------


@pytest.fixture
def no_model(patch_model, monkeypatch):
    """Any attempt to obtain or run the model fails the test (AssertionError is not caught by
    `predict`'s RuntimeError handler, so it propagates)."""

    def _boom(*_a, **_k):
        raise AssertionError("the model was loaded or run for invalid calibration")

    monkeypatch.setattr(patch_model, "_get_model", _boom)
    monkeypatch.setattr(patch_model, "run", _boom)
    return patch_model


def _bad_axes() -> dict[str, np.ndarray]:
    t = np.linspace(0.0, 1.0, 6144)
    nan_mid = np.linspace(10.0, 0.0, 6144)
    nan_mid[2000] = np.nan
    return {
        "nan-in-the-middle": nan_mid,
        "wrong-length": np.linspace(10.0, 0.0, 5000),
        "equal-ends": 10.0 * t * (1.0 - t),
        "nonmonotonic": np.linspace(10.0, 0.0, 6144) + 0.05 * np.sin(np.arange(6144)),
        "nonlinear": 10.0 * (1.0 - t**2),
        "2d": np.linspace(10.0, 0.0, 6144)[None, :],
        "overflowed-span": np.linspace(-1.0, 1.0, 6144) * 1e308,
    }


@pytest.mark.unit
@pytest.mark.parametrize("name", list(_bad_axes()))
def test_invalid_ppm_axis_is_refused_before_inference(no_model, tmp_npz, valid_spectrum, name):
    path = tmp_npz(spectrum_padded=valid_spectrum, ppm_axis_padded=_bad_axes()[name])
    table, fig, msg = no_model.predict(path, 0.3, no_model.AUTO, None, None, 5.12)
    assert table is None and fig is None
    assert msg.startswith("Invalid ppm calibration:"), msg


@pytest.mark.unit
def test_invalid_axis_is_refused_even_when_manual_bounds_would_override_it(
    no_model, tmp_npz, valid_spectrum
):
    """A corrupt calibration in the file is a corrupt file, whichever bounds the user then types."""
    path = tmp_npz(spectrum_padded=valid_spectrum, ppm_axis_padded=_bad_axes()["nonlinear"])
    table, _f, msg = no_model.predict(path, 0.3, no_model.MANUAL, 8.0, 2.0, 5.12)
    assert table is None and msg.startswith("Invalid ppm calibration:")


@pytest.mark.unit
@pytest.mark.parametrize(
    "left,right,reason",
    [
        (np.nan, 2.0, "finite"),
        (8.0, np.nan, "finite"),
        (np.inf, 2.0, "finite"),
        (8.0, -np.inf, "finite"),
        (np.nan, None, "finite"),
        (5.0, 5.0, "differ"),
        ("abc", 2.0, "number"),
    ],
)
def test_invalid_manual_bounds_are_refused_before_inference(
    no_model, tmp_npz, valid_spectrum, left, right, reason
):
    path = tmp_npz(spec=valid_spectrum)
    table, fig, msg = no_model.predict(path, 0.3, no_model.MANUAL, left, right, 5.12)
    assert table is None and fig is None
    assert msg.startswith("Invalid input:") and "manual" in msg and reason in msg, msg


@pytest.mark.unit
@pytest.mark.parametrize(
    "left,right",
    [(None, np.nan), (None, np.inf), (-1e308, 1e308), (10**1000, 2.0), (2.0, 10**1000)],
)
def test_overflowing_or_halfblank_manual_bounds_are_refused_before_inference(
    no_model, tmp_npz, valid_spectrum, left, right
):
    """A blank left with a NaN/Inf right used to fall back to Hz silently; -1e308..1e308 is finite
    but its span overflows; float(10**1000) raises OverflowError, which is not a ValueError."""
    path = tmp_npz(spec=valid_spectrum)
    table, fig, msg = no_model.predict(path, 0.3, no_model.MANUAL, left, right, 5.12)
    assert table is None and fig is None
    assert msg.startswith("Invalid input:") and "manual" in msg, msg


@pytest.mark.unit
def test_overflowing_points_per_hz_is_refused_before_inference(no_model, tmp_npz, valid_spectrum):
    path = tmp_npz(spec=valid_spectrum)
    table, fig, msg = no_model.predict(path, 0.3, no_model.AUTO, None, None, 10**1000)
    assert table is None and fig is None
    assert msg.startswith("Invalid input:") and "finite" in msg, msg


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["Auto", "None"])
def test_manual_fields_are_ignored_outside_manual_mode(patch_model, tmp_npz, valid_spectrum, mode):
    """Junk left in the Manual boxes must not block an Auto/None run that never reads them."""
    path = tmp_npz(spectrum_padded=valid_spectrum, ppm_axis_padded=np.linspace(10.0, 0.0, 6144))
    app = patch_model
    table, _f, msg = app.predict(path, 0.3, getattr(app, mode.upper()), np.nan, 5.0, 5.12)
    assert "Detected **3** multiplet(s)" in msg and table is not None


@pytest.mark.unit
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), "nan", "inf"])
def test_nonfinite_points_per_hz_is_refused_before_inference(
    no_model, tmp_npz, valid_spectrum, bad
):
    """NaN passes `<= 0` (every comparison with NaN is False) and +Inf is positive."""
    path = tmp_npz(spectrum_padded=valid_spectrum, ppm_axis_padded=np.linspace(10.0, 0.0, 6144))
    table, fig, msg = no_model.predict(path, 0.3, no_model.AUTO, None, None, bad)
    assert table is None and fig is None
    assert msg.startswith("Invalid input:") and "finite" in msg and "positive" in msg, msg


@pytest.mark.unit
@pytest.mark.parametrize(
    "axis",
    [
        np.linspace(10.0, 0.0, 6144),
        np.linspace(0.0, 10.0, 6144),
        np.linspace(9.2, 5.2, 6144).astype(np.float32),
    ],
    ids=["decreasing", "increasing", "float32"],
)
def test_valid_axes_still_produce_a_ppm_table(patch_model, tmp_npz, valid_spectrum, axis):
    path = tmp_npz(spectrum_padded=valid_spectrum, ppm_axis_padded=axis)
    table, fig, msg = patch_model.predict(path, 0.3, patch_model.AUTO, None, None, 5.12)
    assert "δ (PPM)" in table.columns and fig is not None
    assert "Detected **3** multiplet(s)" in msg


@pytest.mark.unit
def test_manual_bounds_in_either_order_are_accepted(patch_model, tmp_npz, valid_spectrum):
    path = tmp_npz(spec=valid_spectrum)
    for left, right in ((8.0, 2.0), (2.0, 8.0)):
        table, _f, _m = patch_model.predict(path, 0.3, patch_model.MANUAL, left, right, 5.12)
        assert "δ (PPM)" in table.columns


# --- predict_ui downloads ------------------------------------------------------------------------


@pytest.mark.unit
def test_downloads_enabled_and_parse(patch_model, tmp_npz, valid_spectrum):
    app = patch_model
    path = _valid_npz_with_ppm(tmp_npz, valid_spectrum)
    table, _f, _m, csv_btn, json_btn = app.predict_ui(path, 0.3, app.AUTO, None, None, 5.12)
    assert bool(csv_btn.interactive) and bool(json_btn.interactive)
    csv_path = _download_path(csv_btn)
    assert csv_path and csv_path.endswith(".csv") and Path(csv_path).exists()
    back = pd.read_csv(csv_path)
    assert list(back.columns) == list(table.columns) and len(back) == len(table)


@pytest.mark.unit
def test_repeated_detections_reuse_one_export_directory(patch_model, tmp_npz, valid_spectrum):
    """`mkdtemp` *per click* leaked a directory on every detection — unbounded on a process that
    stays up for weeks, and invisible locally where you click twice and quit.
    """
    app = patch_model
    path = _valid_npz_with_ppm(tmp_npz, valid_spectrum)

    for _ in range(3):
        app.predict_ui(path, 0.3, app.AUTO, None, None, 5.12)

    assert app._export_dir() == app._export_dir()  # one dir, reused


@pytest.mark.unit
def test_download_links_are_content_addressed_so_the_shared_dir_is_safe(
    patch_model, make_fake_model, tmp_npz, valid_spectrum, monkeypatch
):
    """Pins the assumption that makes one reused export path safe.

    Reusing a fixed filename *looks* like a data-mixing bug — a later detection overwrites the
    file an earlier user is about to download. It is not, because ``gr.DownloadButton`` copies
    the file into Gradio's **content-addressed** cache when the event returns: the link a user
    holds is a hash of the bytes they were shown.

    That is an assumption about Gradio, not about this code, so it deserves a test rather than a
    comment. If a future Gradio served the source path directly, the shared directory would
    become a real bug — and this test is what would notice.
    """
    app = patch_model
    path = _valid_npz_with_ppm(tmp_npz, valid_spectrum)

    _t, _f, _m, csv_a, _j = app.predict_ui(path, 0.3, app.AUTO, None, None, 5.12)
    served_a = _download_path(csv_a)
    rows_a = Path(served_a).read_text(encoding="utf-8")

    # A second detection with *different* results overwrites the shared source file.
    monkeypatch.setattr(app, "_MODEL", make_fake_model([{"proton": 2, "center_frac": 0.3}]))
    _t, _f, _m, csv_b, _j = app.predict_ui(path, 0.3, app.AUTO, None, None, 5.12)
    served_b = _download_path(csv_b)

    assert served_a != served_b, "distinct results were served from the same path"
    assert Path(served_a).exists(), "the earlier download link stopped resolving"
    assert Path(served_a).read_text(encoding="utf-8") == rows_a, (
        "the earlier link now serves the later detection's numbers — the shared export directory "
        "is no longer safe and _export_dir() must go back to a unique path per detection"
    )


@pytest.mark.unit
def test_downloads_disabled_when_empty(patch_model, tmp_npz, valid_spectrum):
    app = patch_model
    path = _valid_npz_with_ppm(tmp_npz, valid_spectrum)
    table, _f, _m, csv_btn, json_btn = app.predict_ui(path, 1.0, app.AUTO, None, None, 5.12)
    assert table.empty
    assert not csv_btn.interactive and not json_btn.interactive
    assert _download_path(csv_btn) is None and _download_path(json_btn) is None


# --- analytical pins: the fake model's centres are known, so the decoded numbers are too ----------
# `conftest.DEFAULT_DETECTIONS` places multiplets at centre fractions 0.2 / 0.5 / 0.8 of the
# extrema range [0, 6143] points. `decode_predictions` gives ppm = L + (centre / 6143) * (R - L) and
# Hz = centre / points_per_hz, so every value below is derived from those, not copied from output.
FRACTIONS = (0.2, 0.5, 0.8)


def _expected_ppm(left: float, right: float) -> list[float]:
    return [left + f * (right - left) for f in FRACTIONS]


def _column(table, name: str) -> list[float]:
    return [float(v) for v in table[name]]


@pytest.mark.unit
@pytest.mark.parametrize(
    "left,right", [(10.0, 0.0), (0.0, 10.0)], ids=["decreasing-axis", "increasing-axis"]
)
def test_auto_ppm_values_follow_the_axis_endpoints(
    patch_model, tmp_npz, valid_spectrum, left, right
):
    axis = np.linspace(left, right, 6144)
    path = tmp_npz(spectrum_padded=valid_spectrum, ppm_axis_padded=axis)
    table, _f, _m = patch_model.predict(path, 0.3, patch_model.AUTO, None, None, 5.12)
    assert _column(table, "δ (PPM)") == pytest.approx(_expected_ppm(left, right), abs=1e-4)


@pytest.mark.unit
@pytest.mark.parametrize("left,right", [(8.0, 2.0), (2.0, 8.0)], ids=["8-to-2", "2-to-8"])
def test_manual_ppm_values_follow_the_typed_bounds(
    patch_model, tmp_npz, valid_spectrum, left, right
):
    table, _f, _m = patch_model.predict(
        tmp_npz(spec=valid_spectrum), 0.3, patch_model.MANUAL, left, right, 5.12
    )
    assert _column(table, "δ (PPM)") == pytest.approx(_expected_ppm(left, right), abs=1e-4)


@pytest.mark.unit
@pytest.mark.parametrize("pph", [5.12, 6.0])
def test_hz_values_scale_inversely_with_points_per_hz(patch_model, tmp_npz, valid_spectrum, pph):
    """6 points/Hz compresses the Hz scale by 5.12/6 for the same point positions."""
    table, _f, _m = patch_model.predict(
        tmp_npz(spec=valid_spectrum), 0.3, patch_model.NONE, None, None, pph
    )
    expected = [f * 6143 / pph for f in FRACTIONS]
    # The table shows Hz to 0.1 Hz, so the tolerance is that display rounding (0.05) plus float32.
    assert _column(table, "δ (HZ)") == pytest.approx(expected, abs=0.06)
