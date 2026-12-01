"""Illustrated, accessible Sim2Real & Generalization Analysis for the MolDeTr GUI.

Presents:
1. Architecture & encoding breakdown (why ppm/chemistry never enters the network) + CONTEXT.md alignment.
2. Interactive 37-condition perturbation sensitivity chart (Zenodo & Raghisa ROIs, human-readable labels).
3. Real-spectrum side-by-side illustrations (using public Zenodo ``examples/roi_S8_example.npz``) for 9 Sim2Real failure modes.
4. Filterable quantitative ablation table.
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import plotly.graph_objects as go  # type: ignore[import-untyped]
from plotly.subplots import make_subplots  # type: ignore[import-untyped]

from app_ui.sim2real_data import ABLATION_META, ABLATION_ROWS

# BRAND.md v3 palette tokens
INK = "#20242b"
MUTE = "#5b6675"
NAVY = "#1f3a5f"
GRID = "#edf1f7"
SPINE = "#9db0c6"
PANEL = "#f1f5fa"
FIGURE_PAGE = "#f8fafd"
BLUE = "#2566b0"
TEAL = "#1f9e8c"
ORANGE = "#e08a1f"
BRICK = "#9b3128"
FONT = "IBM Plex Sans, ui-sans-serif, system-ui, sans-serif"

_REPO_ROOT = Path(__file__).resolve().parent.parent
_ZENODO_S8_PATH = _REPO_ROOT / "examples" / "roi_S8_example.npz"

ENCODING_EXPLAINER_MD = f"""### How MolDeTr Sees a Spectrum (No Explicit ppm or Chemistry Encoding)

1. **Intensity-Only Input `(1, 1, 6144)`:** Only the 1D amplitude array (min-max scaled to `[0, 1]` at `5.12 pts/Hz` over a `1200 Hz` window) enters the CNN + Deformable-DETR network. Neither the `ppm` axis nor the spectrometer frequency (`MHz`) is passed to the model.
2. **Index-Only Positional Encoding:** `LearnedPositionalEncoding` is a lookup table indexed strictly by array position `0..6143` across 4 FPN levels (`[6144, 1536, 384, 96]`).
3. **Post-Hoc Calibration Only:** `ppm_left` and `ppm_right` are applied **after** inference in `decode_predictions` (`δ = ppm_left + (pt / 6143) * (ppm_right - ppm_left)`).
4. **Why Orientation Still Matters:** `flip_spectrum` in `dataloader.py:64` is dead code, so the model was trained **only on decreasing-ppm (high -> low δ)** spectra. Reversing the axis flips second-order spin-Hamiltonian roofing (`simulate.py`), dispersive Hilbert phase tails (`distort.py`), and asymmetric CNN filters.
5. **Cross-Project Sim2Real QA (`CONTEXT.md`):** Experimental inputs require **`signed-spectrum QA`** (checking negative dispersive lobes and baseline drift *before* min-max scaling) and **`conservative integral-preserving rebinning`** onto `5.12 pts/Hz` (aligned with `spec2mol-dataset-pipeline`).

*Stress-test dataset: {ABLATION_META['n_zenodo_rois']} public Zenodo ROIs (44 ground-truth multiplets, decreasing ppm) and {ABLATION_META['n_raghisa_arrays']} Raghisa experimental ROIs (12 multiplets, increasing ppm) evaluated across 37 controlled physical and postprocessing perturbations.*
"""

FACTOR_CHOICES = [
    "Axis Orientation (Decreasing vs. Increasing ppm)",
    "Baseline Roll & Tilt",
    "Zero-Order Phase Error (ph0)",
    "Noise Floor (0.005 vs. High/Zero Noise)",
    "Dynamic Range & Dominant Solvent / OH Peaks",
    "Window Edges & Splitting",
    "Linewidth & Apodization (LB / GB)",
    "Digital Resolution (5.12 pts/Hz) & B0 Scaling",
    "Out-of-Distribution Proton Counts (6H) & NMS (20 pts)",
]

_FACTOR_GUIDES: dict[str, dict[str, str]] = {
    "Axis Orientation (Decreasing vs. Increasing ppm)": {
        "what": "Bruker/numpy exports sometimes store chemical shift in increasing order (`0 -> 12 ppm`) instead of standard NMR decreasing order (`12 -> 0 ppm`). All 5 Raghisa ROIs were stored increasing-ppm.",
        "why": "`flip_spectrum` in `dataloader.py:64` is dead code, so MolDeTr only saw decreasing-ppm spectra during training. Flipping reverses second-order roofing chirality, dispersive phase tails, and CNN filter responses.",
        "impact": "Flipping Zenodo ROIs drops proton-count accuracy from **90.9% -> 81.8%**. Flipping Raghisa's `EtOH` ROI to decreasing-ppm immediately recovers both ethanol multiplets (`2H` quartet at `3.693 ppm`, `3H` triplet at `1.222 ppm`).",
        "mitigate": "Always orient ROIs **decreasing-ppm (high -> low δ left-to-right)** before inference. MolDeTr's input check warns (`⚠`) when an increasing-ppm axis is uploaded.",
    },
    "Baseline Roll & Tilt": {
        "what": "Real experimental spectra often carry broad sinusoidal baseline rolls (from probe ringdown / receiver dead-time `GRPDLY`) or linear tilts from imperfect baseline correction.",
        "why": "MolDeTr trains only with tiny linear tilts (`<= 1x noise σ`) and normalizes by `max - min`. Any curved or tilted baseline raises the floor across thousands of points, triggering false-positive multiplet queries.",
        "impact": "**Catastrophic:** `sinusoid_roll_0.15` collapses Zenodo accuracy **90.9% -> 13.6%** (`180` FP) and Raghisa **41.7% -> 16.7%** (`65` FP). `linear_tilt_0.1` drops Zenodo to **45.5%** (`88` FP), whereas a constant DC offset (`0.2`) stays at **88.6%**.",
        "mitigate": "Run **`signed-spectrum QA`** on signal-free edges and apply cubic B-spline / polynomial baseline correction before exporting ROIs, keeping the baseline flat near `0`.",
    },
    "Zero-Order Phase Error (ph0)": {
        "what": "Manual or automated phasing errors leave a mix of absorptive and dispersive (antisymmetric) Lorentzian tails around peaks.",
        "why": "Training phase augmentation spans only `±8°` (`ph0`) and `±8°` (`ph1`). Larger `ph0` creates negative dips and broad dispersive wings that confuse the CNN boundary and multiplet-width heads.",
        "impact": "**Catastrophic above 20°:** `ph0 = 25°` drops Zenodo accuracy **90.9% -> 63.6%** (`27` FP); `ph0 = 45°` collapses to **15.9%** (`185` FP). First-order `ph1` up to `30°` remains robust (**90.9%**).",
        "mitigate": "Run deterministic entropy/min-disperse phasing and audit signed spectra (`signed-spectrum QA`, never masking with `abs(y)`) so `ph0` residual stays within `±8°`.",
    },
    "Noise Floor (0.005 vs. High/Zero Noise)": {
        "what": "Low-concentration samples or few scans (`NS`) yield lower SNR (`SNR 20-100`), while synthetic/denoised spectra can be completely noiseless (`noise = 0`).",
        "why": "MolDeTr trains on `SNR 10^2-10^5` and injects seeded `0.5%` (`0.005`) Gaussian noise at inference. Above `0.01-0.02`, noise spikes cross the `0.30` confidence threshold; at `0.000`, ultra-clean baselines trigger slight artifacts.",
        "impact": "**Catastrophic at high noise:** `noise = 0.020` drops Zenodo **90.9% -> 29.5%** (`215` FP) and Raghisa **41.7% -> 25.0%** (`98` FP). Zero noise (`0.000`) also dips Zenodo to **79.5%**.",
        "mitigate": "Keep `noise_frac = 0.005` for clean/synthetic inputs, and accumulate enough scans (`NS`) so real ROI noise stays below `~1%` of the main analyte peak.",
    },
    "Dynamic Range & Dominant Solvent / OH Peaks": {
        "what": "Residual solvent (`CDCl3 7.26`, `DMSO-d6 2.50`, `HDO/H2O`), TMS, or broad exchangeable `OH`/`NH` peaks can tower `3x-10x` above analyte multiplets (observed in Raghisa's `2BrEtOH` `2.453 ppm` OH peak).",
        "why": "Min-max normalization divides the entire ROI by `max(spectrum)`. A `10x` dominant peak shrinks analyte multiplets to `0.10` amplitude, pushing small outer lines into the `0.005` noise floor.",
        "impact": "**Catastrophic:** `dom_peak_10x` drops Zenodo accuracy **90.9% -> 45.5%** (`32` FP, `8` FN) and Raghisa **41.7% -> 16.7%** (`23` FP, `5` FN).",
        "mitigate": "Exclude or suppress residual solvent/water/TMS regions and isolate analyte ROIs away from tall solvent or exchangeable OH singlets.",
    },
    "Window Edges & Splitting": {
        "what": "Cutting a `1200 Hz` ROI too tightly places multiplet lines within `~30-60 Hz` (`150-300` pts) of the left/right edges (e.g. Raghisa `EtOAc` at `idx=142` and `idx=6000`).",
        "why": "Zero-padded CNN convolutions (`padding_mode='zeros'`) and edge boundary effects distort outer multiplet lines near `idx=0` or `idx=6143`. Conversely, naively splitting a window into `2x3072` without `1200 Hz` zero-padding breaks the `5.12 pts/Hz` scale.",
        "impact": "Shifting signals `500` pts left drops Zenodo **90.9% -> 79.5%** and Raghisa **41.7% -> 16.7%**. Naive `window_split_2x3072` drops Zenodo to **61.4%** (`48` FP). Properly splitting & zero-padding `EtOAc` recovers ethyl acetate's `1.194 ppm` triplet.",
        "mitigate": "Keep `>= 300` points (`~58.6 Hz`) of quiet baseline margin at both ROI edges, or split distant multiplets into separate `1200 Hz` zero-padded windows. MolDeTr's input check warns (`⚠`) on edge proximity.",
    },
    "Linewidth & Apodization (LB / GB)": {
        "what": "Window functions (`LB = 0.3-2.0 Hz`), poor shimming, or fast relaxation broaden lines into Lorentzian-Gaussian Voigt shapes (`FWHM = 1.17-2.34 Hz` in Raghisa).",
        "why": "MolDeTr trains on `0.3-2.2 Hz` Lorentzians plus optional `0-3 Hz` Gaussian broadening (~35% of training). Heavy broadening (`> 1.5 Hz` extra) merges fine `J`-splittings (`< 3 Hz`) below resolution.",
        "impact": "Adding `1.5 Hz` Gaussian broadening drops Zenodo **90.9% -> 70.5%**; `1.0 Hz` Lorentzian drops it to **77.3%**. Adding extra Gaussian broadening (`0.46 Hz`) to Raghisa did not help because its lines are already `1.17-2.34 Hz` wide.",
        "mitigate": "Avoid over-apodizing (`LB <= 0.3 Hz`) before exporting ROIs; do not double-broaden spectra that already have `> 1 Hz` experimental linewidths.",
    },
    "Digital Resolution (5.12 pts/Hz) & B0 Scaling": {
        "what": "Spectrometers acquire at different `MHz` (`80, 300, 400, 500, 600 MHz`) and digital resolutions (e.g., `10k`-pt grids at `0.48-0.60 Hz/pt` vs `5.12 pts/Hz` = `0.195 Hz/pt`).",
        "why": "Because the network has no `MHz` input, it relies on `J` couplings spanning a fixed number of points (`5.12 pts/Hz`). Scaling the grid by `0.8x` or `1.2x` or downsampling `4x` distorts apparent `J` in points.",
        "impact": "`downsample_4x_interp` drops Zenodo accuracy **90.9% -> 61.4%**. `grid_scale_1.2x` drops Raghisa match **12/12 -> 6/12** (`6` FN).",
        "mitigate": "Always resample the experimental spectrum in **Hz** (using `SFO1` / `base_freq_mhz`) via **`conservative integral-preserving rebinning`** onto **`5.12 pts/Hz` (`6144` pts = `1200 Hz`)**.",
    },
    "Out-of-Distribution Proton Counts (6H) & NMS (20 pts)": {
        "what": "Real molecules contain `6H` isopropyl/gem-dimethyl doublets (like Raghisa's `2IPr` at `1.89 ppm`), `9H` tert-butyl groups, or tightly overlapped multiplets `< 20` pts (`< 3.9 Hz`) apart.",
        "why": "MolDeTr's classification head only has 5 classes `{1, 2, 3, 4, 6}`, and **coupled `6H` multiplets are absent from training** (`MolDeTr_SI_R3`). Meanwhile, `postprocess.py` merges detections within `nms_dist = 20.0` pts (`3.9 Hz`).",
        "impact": "On `2IPr`, the `6H` doublet is predicted as `2H` (OOD proton topology). On Zenodo, reducing NMS from `20 -> 10` pts boosts match **42/44 -> 44/44 (100%)** and H-accuracy **90.9% -> 95.5%**! Raising confidence threshold from `0.30 -> 0.50` drops Raghisa matches **12/12 -> 5/12**.",
        "mitigate": "Treat `6H` coupled groups and `> 6H` singlets as out-of-distribution for proton integration; keep detection threshold near `0.30` and inspect closely spaced multiplets (`< 4 Hz`) manually.",
    },
}

FACTOR_FAMILIES = ["All"] + sorted({row["factor"] for row in ABLATION_ROWS})


def _base_layout(title: str, height: int = 400) -> dict:
    return {
        "title": {"text": title, "font": {"family": FONT, "size": 15, "color": NAVY}},
        "font": {"family": FONT, "size": 12, "color": INK},
        "paper_bgcolor": "white",
        "plot_bgcolor": FIGURE_PAGE,
        "margin": {"l": 56, "r": 28, "t": 64, "b": 48},
        "height": height,
    }


def render_factor_guide(choice: str) -> str:
    """Return structured, plain-language explanation for the selected Sim2Real factor."""
    g = _FACTOR_GUIDES.get(choice, _FACTOR_GUIDES[FACTOR_CHOICES[0]])
    return (
        f"## {choice}\n\n"
        f"- **What happens in real NMR:** {g['what']}\n"
        f"- **Why MolDeTr struggles:** {g['why']}\n"
        f"- **Measured ablation impact:** {g['impact']}\n"
        f"- **How to mitigate:** {g['mitigate']}\n"
    )


def sensitivity_figure() -> go.Figure:
    """Horizontal bar + marker chart comparing Zenodo & Raghisa H-count accuracy across key perturbations."""
    featured = [
        "thresh_0.30_nms10",
        "baseline",
        "ph1_30deg",
        "const_offset_0.2",
        "axis_flip",
        "edge_shift_left_500",
        "noise_0.000",
        "lorentz_lb_1.0hz",
        "gauss_lb_1.5hz",
        "ph0_25deg",
        "window_split_2x3072",
        "downsample_4x_interp",
        "dom_peak_10x",
        "linear_tilt_0.1",
        "noise_0.020",
        "ph0_45deg",
        "sinusoid_roll_0.15",
    ]
    by_name = {r["condition"]: r for r in ABLATION_ROWS}
    items = [by_name[name] for name in featured if name in by_name]
    items.sort(key=lambda r: r["z_h_acc"])

    labels = [r.get("label", r["condition"]) for r in items]
    z_accs = [r["z_h_acc"] for r in items]
    r_accs = [r["r_h_acc"] for r in items]
    colors = [
        TEAL if a >= 85.0 else (ORANGE if a >= 65.0 else BRICK)
        for a in z_accs
    ]
    patterns = [
        "" if a >= 85.0 else ("/" if a >= 65.0 else "x")
        for a in z_accs
    ]
    hover = [
        f"<b>{r.get('label', r['condition'])}</b><br>"
        f"Family: {r.get('family_label', r['factor'])}<br>"
        f"Zenodo H-Acc: {r['z_h_acc']}% | Match: {r['z_match']} | FP: {r['z_fp']}<br>"
        f"Raghisa H-Acc: {r['r_h_acc']}% | Match: {r['r_match']} | FP: {r['r_fp']}"
        for r in items
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Zenodo H-Acc (% of 44 labels)",
            x=z_accs,
            y=labels,
            orientation="h",
            marker={"color": colors, "pattern": {"shape": patterns, "solidity": 0.75}},
            hovertext=hover,
            hoverinfo="text",
            text=[
                f"{a:.1f}% ({r['z_fp']} FP)"
                for a, r in zip(z_accs, items)
            ],
            textposition="outside",
        )
    )
    # Offset text label past diamond when Raghisa diamond sits just right of the bar
    fig.update_traces(
        text=[
            f"  {a:.1f}% ({r['z_fp']} FP)" if (r["r_h_acc"] > a and r["r_h_acc"] - a < 10) else f"{a:.1f}% ({r['z_fp']} FP)"
            for a, r in zip(z_accs, items)
        ],
        selector={"type": "bar"},
    )
    fig.add_trace(
        go.Scatter(
            name="Raghisa H-Acc (% of 12 labels)",
            x=r_accs,
            y=labels,
            mode="markers",
            marker={"color": NAVY, "symbol": "diamond", "size": 9, "line": {"color": "white", "width": 1}},
            hovertext=hover,
            hoverinfo="text",
        )
    )
    fig.add_vline(x=90.9, line_dash="dash", line_color=MUTE, annotation_text="Zenodo Baseline 90.9%")
    layout = _base_layout(
        "Sim2Real Sensitivity: Zenodo (Bars) vs. Raghisa (Diamonds) Proton-Count Accuracy",
        height=540,
    )
    layout["margin"]["l"] = 270
    layout["margin"]["t"] = 84
    layout["legend"] = {"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0}
    layout["xaxis"] = {
        "title": "Proton-Count Accuracy (%)",
        "range": [0, 118],
        "gridcolor": GRID,
        "linecolor": SPINE,
    }
    layout["yaxis"] = {"linecolor": SPINE, "tickfont": {"size": 11}}
    fig.update_layout(**layout)
    return fig


def _lorentzian(x: np.ndarray, x0: float, hwhm: float, amp: float = 1.0) -> np.ndarray:
    dx = x - x0
    return amp * (hwhm**2) / (dx**2 + w_sq(hwhm))


def w_sq(hwhm: float) -> float:
    return hwhm * hwhm


def _hilbert_phase(y: np.ndarray, deg: float) -> np.ndarray:
    """Apply deterministic zero-order phase rotation via FFT analytic signal (no scipy dependency)."""
    y0 = y - np.median(y)
    n = len(y0)
    fft_y = np.fft.fft(y0)
    h = np.zeros(n)
    if n % 2 == 0:
        h[0] = h[n // 2] = 1.0
        h[1 : n // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (n + 1) // 2] = 2.0
    analytic = np.fft.ifft(fft_y * h)
    theta = np.deg2rad(deg)
    return np.real(analytic * np.exp(1j * theta))


@functools.lru_cache(maxsize=1)
def _load_public_zenodo_s8() -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Load public Zenodo S8 spectrum for real-data GUI illustrations, with clean fallback."""
    if _ZENODO_S8_PATH.exists():
        d = np.load(_ZENODO_S8_PATH, allow_pickle=True)
        ppm = d["ppm_axis_padded"].astype(np.float64)
        amp = d["spectrum_padded"].astype(np.float64)
        gt = d["ground_truth"].tolist()
        amp = amp / (np.max(amp) + 1e-12)
        return ppm, amp, gt

    ppm = np.linspace(8.5, 6.2, 6144)
    amp = (
        _lorentzian(ppm, 7.41, 0.005, 0.7)
        + _lorentzian(ppm, 7.39, 0.005, 0.9)
        + _lorentzian(ppm, 6.96, 0.005, 1.0)
    )
    amp /= amp.max() + 1e-12
    return ppm, amp, []


def factor_illustration_figure(choice: str) -> go.Figure:
    """Create a stacked 2-row comparison using real Zenodo S8 spectrum vs. perturbation."""
    ppm_full, amp_full, gt = _load_public_zenodo_s8()
    # Default zoom: signal-rich aromatic window around 7.65 -> 6.80 ppm
    mask = (ppm_full <= 7.65) & (ppm_full >= 6.80)
    x_zoom = ppm_full[mask]
    y_ref = amp_full[mask].copy()
    y_ref = y_ref / (np.max(y_ref) + 1e-12)

    x_plot = x_zoom
    distorted = y_ref.copy()
    dist_name = "Perturbed / OOD Spectrum"
    note = ""
    full_window = False

    if "Axis Orientation" in choice:
        distorted = y_ref[::-1]
        dist_name = "Reversed Array (Increasing-ppm Order)"
        note = "Roofing chirality & asymmetric CNN filter direction flip (90.9% -> 81.8%)"
    elif "Baseline Roll" in choice:
        x_plot = ppm_full
        y_ref = amp_full.copy()
        full_window = True
        phase_wave = np.linspace(0, 2.5 * np.pi, len(y_ref))
        distorted = y_ref + 0.18 * np.sin(phase_wave) + 0.15
        distorted = (distorted - distorted.min()) / (distorted.max() - distorted.min() + 1e-12)
        dist_name = "Sinusoid Baseline Roll (0.15x)"
        note = "Elevated curved baseline triggers 180 false positives (90.9% -> 13.6%)"
    elif "Phase" in choice:
        distorted = _hilbert_phase(y_ref, 35.0)
        distorted = distorted / (np.max(np.abs(distorted)) + 1e-12)
        dist_name = "Zero-Order Phase Error (ph0 = 35 deg)"
        note = "Negative dispersive lobes break peak symmetry (caught by signed-spectrum QA)"
    elif "Noise Floor" in choice:
        rng = np.random.default_rng(20261201)
        distorted = y_ref + rng.normal(0.0, 0.030, size=y_ref.shape)
        dist_name = "High Noise Floor (sigma = 0.030)"
        note = "Noise spikes cross thresh=0.30 (215 FP at sigma=0.020; 29.5% H-Acc)"
    elif "Dynamic Range" in choice:
        x_plot = ppm_full
        y_ref = amp_full.copy()
        full_window = True
        solvent = 10.0 * _lorentzian(x_plot, 7.90, 0.008, 1.0)
        combined = y_ref + solvent
        distorted = combined / (combined.max() + 1e-12)
        dist_name = "10x Dominant Solvent / OH Peak (Min-Max Scaled)"
        note = "Analyte peaks crushed to ~0.10 amplitude near 0.005 noise floor (45.5% H-Acc)"
    elif "Window Edges" in choice:
        x_plot = ppm_full
        y_ref = amp_full.copy()
        full_window = True
        # Shift peaks left by ~2400 pts so 7.41 ppm sits inside the 300-pt left edge margin
        distorted = np.roll(y_ref, -2500)
        distorted[-2500:] = 0.0
        distorted[:120] = 0.0
        dist_name = "Edge-Proximate / Clipped (<300 pts Margin)"
        note = "Peaks inside 300-pt (58.6 Hz) CNN border clip outer lines (Raghisa EtOAc)"
    elif "Linewidth" in choice:
        # Convolve with Gaussian kernel (~2.5 Hz broadening)
        sigma_pts = 5.5
        kx = np.arange(-25, 26)
        kernel = np.exp(-0.5 * (kx / sigma_pts) ** 2)
        kernel /= kernel.sum()
        distorted = np.convolve(y_ref, kernel, mode="same")
        distorted /= distorted.max() + 1e-12
        dist_name = "Heavy Broadening (+2.5 Hz)"
        note = "Fine J-splittings merge below resolution (90.9% -> 70.5% at +1.5 Hz)"
    elif "Digital Resolution" in choice:
        idx = np.arange(len(y_ref))
        idx_coarse = idx[::6]
        distorted = np.interp(idx, idx_coarse, y_ref[idx_coarse])
        dist_name = "Coarse Downsampled Grid (Linear Interp)"
        note = "Point-wise interp distorts J spacing (use conservative integral rebinning)"
    else:
        # OOD 6H doublet comparison
        distorted = _lorentzian(x_plot, 7.28, 0.004, 1.0) + _lorentzian(x_plot, 7.255, 0.004, 1.0)
        distorted /= distorted.max() + 1e-12
        dist_name = "Coupled 6H Doublet (OOD Topology)"
        note = "Coupled 6H is absent in training -> misclassified as 2H (Raghisa 2IPr)"

    src_label = "Real Zenodo S8 ROI" if _ZENODO_S8_PATH.exists() else "Reference Spectrum"
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.14,
        subplot_titles=(
            f"Reference: {src_label} (Decreasing-ppm, 5.12 pts/Hz)",
            f"Perturbed / OOD: {dist_name}",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=x_plot,
            y=y_ref,
            mode="lines",
            name="Training-Aligned Reference",
            line={"color": INK, "width": 1.8},
        ),
        row=1,
        col=1,
    )
    if gt and not full_window:
        gt_x = [g["chemical_shift_ppm"] for g in gt if 6.80 <= g["chemical_shift_ppm"] <= 7.65]
        gt_y = [1.03] * len(gt_x)
        gt_txt = [f"{g['proton_count']}H" for g in gt if 6.80 <= g["chemical_shift_ppm"] <= 7.65]
        if gt_x:
            fig.add_trace(
                go.Scatter(
                    x=gt_x,
                    y=gt_y,
                    mode="markers+text",
                    name="Ground Truth",
                    marker={"color": TEAL, "symbol": "triangle-down", "size": 9},
                    text=gt_txt,
                    textposition="top center",
                    textfont={"size": 10, "color": TEAL},
                ),
                row=1,
                col=1,
            )

    fig.add_trace(
        go.Scatter(
            x=x_plot,
            y=distorted,
            mode="lines",
            name=dist_name,
            line={"color": BRICK, "width": 1.8, "dash": "dash"},
        ),
        row=2,
        col=1,
    )

    if "Window Edges" in choice:
        fig.add_vrect(
            x0=float(x_plot[0]),
            x1=float(x_plot[300]),
            fillcolor=ORANGE,
            opacity=0.18,
            line_width=0,
            row=2,
            col=1,
        )

    layout = _base_layout(f"Real-Spectrum Comparison: {choice}", height=470)
    layout["margin"]["t"] = 72
    layout["margin"]["b"] = 52
    layout["showlegend"] = False
    fig.update_layout(**layout)

    fig.update_xaxes(autorange="reversed", gridcolor=GRID, linecolor=SPINE, row=1, col=1)
    fig.update_xaxes(
        title_text="Chemical shift δ (ppm, NMR decreasing convention)",
        autorange="reversed",
        gridcolor=GRID,
        linecolor=SPINE,
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="Norm.", gridcolor=GRID, linecolor=SPINE, range=[-0.08, 1.22], row=1, col=1)
    fig.update_yaxes(title_text="Norm.", gridcolor=GRID, linecolor=SPINE, row=2, col=1)

    if note:
        fig.add_annotation(
            x=0.01,
            y=0.96,
            xref="x2 domain",
            yref="y2 domain",
            text=note,
            showarrow=False,
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor=BRICK,
            borderwidth=1,
            font={"size": 11, "color": INK},
        )
    return fig


def filter_ablation_table(family: str) -> list[list]:
    """Return formatted table rows for the Sim2Real ablation Dataframe."""
    rows = ABLATION_ROWS if family == "All" else [r for r in ABLATION_ROWS if r["factor"] == family]
    return [
        [
            r["factor"],
            r.get("label", r["condition"]),
            r["z_match"],
            r["z_h_acc"],
            r["z_fp"],
            r["z_dshift_hz"],
            r["z_dj_hz"],
            r["r_match"],
            r["r_h_acc"],
            r["r_fp"],
            r["r_dshift_hz"],
            r["r_j_mae_hz"],
            r.get("what_it_tests", ""),
        ]
        for r in rows
    ]
