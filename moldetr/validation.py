"""Check a user-supplied spectrum against MolDeTr's input contract.

MolDeTr was trained on a fixed input format (see ``docs/INPUT_FORMAT.md``):

* exactly ``INPUT_LENGTH`` = 6144 points,
* sampled at ``POINTS_PER_HZ`` = 5.12 points/Hz, i.e. a 1200 Hz window,
* real-valued and finite.

Only the *global* scale is removed — the model min-max normalises each spectrum, so overall
receiver gain does not matter and no integral/proton-count reference is needed. Relative
intensities, SNR (trained on 10²–10⁵), and line shape *do* matter. A wrong length fails deep
inside the backbone with an opaque error, so :func:`validate_spectrum` checks it up front and
explains how to fix it.
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray

INPUT_LENGTH = 6144
POINTS_PER_HZ = 5.12
WINDOW_HZ = INPUT_LENGTH / POINTS_PER_HZ  # 1200.0 Hz
EDGE_MARGIN_POINTS = 300
SAFE_SPAN_HZ = WINDOW_HZ - (2 * EDGE_MARGIN_POINTS / POINTS_PER_HZ)  # ~1082.8 Hz


def validate_spectrum(
    amplitudes: ArrayLike,
    points_per_hz: float | None = None,
    warn: bool = True,
    *,
    ppm_left: float | None = None,
    ppm_right: float | None = None,
    edge_margin_pts: int = EDGE_MARGIN_POINTS,
    dominant_peak_ratio: float = 10.0,
) -> NDArray[np.float64]:
    """Return the spectrum as a real 1-D float array, or raise if it breaks the contract.

    Raises ``ValueError`` for the hard requirements (length, finiteness). When ``warn`` is set,
    emits a :class:`UserWarning` for recoverable issues (complex input, wrong digital resolution,
    increasing-ppm orientation, signal inside the 300-point border margin, or a dominant outlier
    peak suppressing secondary multiplets) instead of failing.
    """
    a: NDArray[np.float64] = np.asarray(amplitudes)
    if a.ndim != 1:
        a = a.ravel()

    if np.iscomplexobj(a):
        if warn:
            warnings.warn(
                "Spectrum is complex; using its real part. Pass the real (absorption) spectrum.",
                stacklevel=2,
            )
        a = np.real(a)
    a = a.astype(np.float64, copy=False)

    if a.shape[0] != INPUT_LENGTH:
        raise ValueError(
            f"Spectrum has {a.shape[0]} points, but MolDeTr needs exactly {INPUT_LENGTH}. "
            f"Resample your region to {POINTS_PER_HZ} points/Hz over a {WINDOW_HZ:.0f} Hz window "
            f"and zero-pad or crop to {INPUT_LENGTH} points (see docs/INPUT_FORMAT.md)."
        )
    if not np.all(np.isfinite(a)):
        raise ValueError("Spectrum contains NaN or Inf; clean or interpolate those points first.")

    if points_per_hz is not None and abs(points_per_hz - POINTS_PER_HZ) > 0.01:
        got_window = INPUT_LENGTH / points_per_hz
        if warn:
            warnings.warn(
                f"Digital resolution is {points_per_hz:.3f} points/Hz "
                f"(a {got_window:.0f} Hz window), not {POINTS_PER_HZ} points/Hz (1200 Hz). "
                "Predictions may be unreliable — resample to 5.12 points/Hz.",
                stacklevel=2,
            )

    if warn and ppm_left is not None and ppm_right is not None and ppm_left < ppm_right:
        warnings.warn(
            f"ppm axis is increasing ({ppm_left:.3f} -> {ppm_right:.3f} ppm), but MolDeTr was "
            "trained on standard decreasing-ppm spectra (high -> low delta). Reverse the array "
            "and axis before inference.",
            stacklevel=2,
        )

    if warn:
        _warn_peaked_layout(
            a,
            points_per_hz=points_per_hz if points_per_hz is not None else POINTS_PER_HZ,
            edge_margin_pts=edge_margin_pts,
            dominant_peak_ratio=dominant_peak_ratio,
        )
    return a


def _warn_peaked_layout(
    a: NDArray[np.float64],
    *,
    points_per_hz: float,
    edge_margin_pts: int,
    dominant_peak_ratio: float,
) -> None:
    """Warn on edge-clipped peaks, >1080 Hz active signal span, or dominant outlier peaks."""
    baseline = float(np.median(a))
    above = a - baseline
    max_h = float(np.max(above))
    mad = float(np.median(np.abs(above)))
    if max_h <= 0.0 or max_h <= 10.0 * max(mad, 1e-12):
        return

    sig_idx = np.flatnonzero(above > 0.10 * max_h)
    if sig_idx.size > 0:
        first_pt, last_pt = int(sig_idx[0]), int(sig_idx[-1])
        if first_pt < edge_margin_pts or last_pt >= INPUT_LENGTH - edge_margin_pts:
            warnings.warn(
                f"Signal peaks sit within {edge_margin_pts} points (~58.6 Hz) of the window border "
                f"(indices {first_pt}..{last_pt}); border clipping degrades predictions.",
                stacklevel=3,
            )
        span_hz = (last_pt - first_pt) / points_per_hz if points_per_hz > 0 else 0.0
        if span_hz > SAFE_SPAN_HZ:
            warnings.warn(
                f"Active signal span is {span_hz:.1f} Hz (> {SAFE_SPAN_HZ:.0f} Hz safe budget "
                "inside 1200 Hz); wide coupled spin systems may hit the border margin.",
                stacklevel=3,
            )

    if dominant_peak_ratio > 1.0:
        peak_idx = int(np.argmax(above))
        lo = max(0, peak_idx - 25)
        hi = min(INPUT_LENGTH, peak_idx + 26)
        rest = np.concatenate((above[:lo], above[hi:]))
        second_h = float(np.max(rest)) if rest.size else 0.0
        if second_h > 5.0 * max(mad, 1e-12) and (max_h / second_h) >= dominant_peak_ratio:
            warnings.warn(
                f"Tallest peak is {max_h / second_h:.1f}x the next distinct peak; an unmasked "
                "solvent/water/OOD peak can crush analyte dynamic range under [0, 1] scaling.",
                stacklevel=3,
            )
