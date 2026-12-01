"""Illustrated, accessible Sim2Real & Generalization Analysis for the MolDeTr GUI.

Presents:
1. Architecture & encoding breakdown (why ppm/chemistry never enters the network).
2. Interactive 37-condition perturbation sensitivity chart (Zenodo & Raghisa ROIs).
3. Visual side-by-side spectrum illustrations for 9 key Sim2Real failure modes.
4. Filterable quantitative ablation table.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go  # type: ignore[import-untyped]

from app_ui.sim2real_data import ABLATION_META, ABLATION_ROWS

INK = "#20242b"
MUTE = "#5b6675"
GRID = "#edf1f7"
SPINE = "#9db0c6"
BLUE = "#2566b0"
TEAL = "#1f9e8c"
AMBER = "#e08a1f"
VERMILION = "#d55e00"
FONT = "IBM Plex Sans, ui-sans-serif, system-ui, sans-serif"

ENCODING_EXPLAINER_MD = f"""### How MolDeTr Sees a Spectrum (No Explicit ppm or Chemistry Encoding)

1. **Intensity-Only Input `(1, 1, 6144)`:** Only the 1D amplitude array (min-max scaled to `[0, 1]` at `5.12 pts/Hz` over a `1200 Hz` window) enters the CNN + Deformable-DETR network. Neither the `ppm` axis nor the spectrometer frequency (`MHz`) is passed to the model.
2. **Index-Only Positional Encoding:** `LearnedPositionalEncoding` is a lookup table indexed strictly by array position `0..6143` across 4 FPN levels (`[6144, 1536, 384, 96]`).
3. **Post-Hoc Calibration Only:** `ppm_left` and `ppm_right` are applied **after** inference in `decode_predictions` (`δ = ppm_left + (pt / 6143) * (ppm_right - ppm_left)`).
4. **Why Orientation Still Matters:** `flip_spectrum` in `dataloader.py:64` is dead code, so the model was trained **only on decreasing-ppm (high → low ppm)** spectra. Reversing the axis flips second-order spin-Hamiltonian roofing (`simulate.py`), dispersive Hilbert phase tails (`distort.py`), and asymmetric CNN filters.

*Ablation dataset: {ABLATION_META['n_zenodo_rois']} Zenodo ROIs (44 labels, decreasing ppm) and {ABLATION_META['n_raghisa_arrays']} Raghisa experimental ROIs (12 labels, increasing ppm) evaluated across 37 controlled conditions.*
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
        "what": "Bruker/numpy exports sometimes store chemical shift in increasing order (`0 → 12 ppm`) instead of standard NMR decreasing order (`12 → 0 ppm`). All 5 Raghisa ROIs were stored increasing-ppm.",
        "why": "`flip_spectrum` in `dataloader.py:64` is dead code, so MolDeTr only saw decreasing-ppm spectra during training. Flipping reverses second-order roofing chirality, dispersive phase tails, and CNN filter responses.",
        "impact": "Flipping Zenodo ROIs drops proton-count accuracy from **90.9% → 81.8%**. Flipping Raghisa's `roi_EtOH.npz` to decreasing-ppm immediately recovers both ethanol multiplets (`2H` quartet at `3.694 ppm`, `3H` triplet at `1.222 ppm`).",
        "mitigate": "Always orient ROIs **decreasing-ppm (high → low ppm left-to-right)** before inference. MolDeTr's input check now warns (`⚠`) when an increasing-ppm axis is uploaded.",
    },
    "Baseline Roll & Tilt": {
        "what": "Real experimental spectra often carry broad sinusoidal baseline rolls (from probe ringdown / receiver dead-time `GRPDLY`) or linear tilts from imperfect baseline correction.",
        "why": "MolDeTr trains only with tiny linear tilts (`≤ 1× noise σ`) and normalizes by `max - min`. Any curved or tilted baseline raises the floor across thousands of points, triggering false-positive multiplet queries.",
        "impact": "**Catastrophic:** `sinusoid_roll_0.15` collapses Zenodo accuracy **90.9% → 13.6%** (`180` FP) and Raghisa **41.7% → 16.7%** (`65` FP). `linear_tilt_0.1` drops Zenodo to **45.5%** (`88` FP), whereas a constant DC offset (`0.2`) stays at **88.6%**.",
        "mitigate": "Apply cubic B-spline / polynomial baseline correction before exporting ROIs (as in `spec2mol` `SplineNet`), keeping baseline flat near `0`.",
    },
    "Zero-Order Phase Error (ph0)": {
        "what": "Manual or automated phasing errors leave a mix of absorptive and dispersive (antisymmetric) Lorentzian tails around peaks.",
        "why": "Training phase augmentation spans only `±8°` (`ph0`) and `±8°` (`ph1`). Larger `ph0` creates negative dips and broad dispersive wings that confuse the CNN boundary and multiplet-width heads.",
        "impact": "**Catastrophic above 20°:** `ph0 = 25°` drops Zenodo accuracy **90.9% → 63.6%** (`27` FP); `ph0 = 45°` collapses to **15.9%** (`185` FP). First-order `ph1` up to `30°` remains robust (**90.9%**).",
        "mitigate": "Run deterministic entropy/min-disperse phasing (`PH0`, `PH1`, pivot) and audit signed spectra (`audit_signed_spectrum`) so `ph0` residual stays within `±8°`.",
    },
    "Noise Floor (0.005 vs. High/Zero Noise)": {
        "what": "Low-concentration samples or few scans (`NS`) yield lower SNR (`SNR 20–100`), while synthetic/denoised spectra can be completely noiseless (`noise = 0`).",
        "why": "MolDeTr trains on `SNR 10²–10⁵` and injects seeded `0.5%` (`0.005`) Gaussian noise at inference. Above `0.01–0.02`, noise spikes cross the `0.30` confidence threshold; at `0.000`, ultra-clean baselines can trigger slight artifacts.",
        "impact": "**Catastrophic at high noise:** `noise = 0.020` drops Zenodo **90.9% → 29.5%** (`215` FP) and Raghisa **41.7% → 25.0%** (`98` FP). Zero noise (`0.000`) also dips Zenodo to **79.5%**.",
        "mitigate": "Keep `noise_frac = 0.005` for clean/synthetic inputs, and accumulate enough scans (`NS`) so real ROI noise stays below `~1%` of the main analyte peak.",
    },
    "Dynamic Range & Dominant Solvent / OH Peaks": {
        "what": "Residual solvent (`CDCl3 7.26`, `DMSO-d6 2.50`, `HDO/H2O`), TMS, or broad exchangeable `OH`/`NH` peaks can tower `3×–10×` above analyte multiplets (observed in Raghisa's `roi_2BrEtOH.npz` `2.453 ppm` OH peak).",
        "why": "Min-max normalization divides the entire ROI by `max(spectrum)`. A `10×` dominant peak shrinks analyte multiplets to `0.10` amplitude, pushing small outer lines into the `0.005` noise floor.",
        "impact": "**Catastrophic:** `dom_peak_10x` drops Zenodo accuracy **90.9% → 45.5%** (`32` FP, `8` FN) and Raghisa **41.7% → 16.7%** (`23` FP, `5` FN).",
        "mitigate": "Exclude or suppress residual solvent/water/TMS regions (Fulmer et al. 2010 masks) and isolate analyte ROIs away from tall solvent singlets.",
    },
    "Window Edges & Splitting": {
        "what": "Cutting a `1200 Hz` ROI too tightly places multiplet lines within `~30–60 Hz` (`150–300` pts) of the left/right edges (e.g. Raghisa `roi_EtOAc.npz` at `idx=142` and `idx=6000`).",
        "why": "Zero-padded CNN convolutions (`padding_mode='zeros'`) and edge boundary effects distort outer multiplet lines near `idx=0` or `idx=6143`. Conversely, naively splitting a window into `2×3072` without `1200 Hz` zero-padding breaks the `5.12 pts/Hz` scale.",
        "impact": "Shifting signals `500` pts left drops Zenodo **90.9% → 79.5%** and Raghisa **41.7% → 16.7%**. Naive `window_split_2x3072` drops Zenodo to **61.4%** (`48` FP). Properly splitting & zero-padding `roi_EtOAc.npz` recovers ethyl acetate's `1.192 ppm` triplet.",
        "mitigate": "Keep `≥ 300` points (`~58.6 Hz`) of quiet baseline margin at both ROI edges, or split distant multiplets into separate `1200 Hz` zero-padded windows. MolDeTr's input check now warns (`⚠`) on edge proximity.",
    },
    "Linewidth & Apodization (LB / GB)": {
        "what": "Window functions (`LB = 0.3–2.0 Hz`), poor shimming, or fast relaxation broaden lines into Lorentzian-Gaussian Voigt shapes (`FWHM = 1.17–2.34 Hz` in Raghisa).",
        "why": "MolDeTr trains on `0.3–2.2 Hz` Lorentzians plus optional `0–3 Hz` Gaussian broadening (~35% of training). Heavy broadening (`> 1.5 Hz` extra) merges fine `J`-splittings (`< 3 Hz`) below resolution.",
        "impact": "Adding `1.5 Hz` Gaussian broadening drops Zenodo **90.9% → 70.5%**; `1.0 Hz` Lorentzian drops it to **77.3%**. Adding extra Gaussian broadening (`0.46 Hz`) to Raghisa did not help because its lines are already `1.17–2.34 Hz` wide.",
        "mitigate": "Avoid over-apodizing (`LB <= 0.3 Hz`) before exporting ROIs; do not double-broaden spectra that already have `> 1 Hz` experimental linewidths.",
    },
    "Digital Resolution (5.12 pts/Hz) & B0 Scaling": {
        "what": "Spectrometers acquire at different `MHz` (`80, 300, 400, 500, 600 MHz`) and digital resolutions (e.g., `10k`-pt grids at `0.48–0.60 Hz/pt` vs `5.12 pts/Hz` = `0.195 Hz/pt`).",
        "why": "Because the network has no `MHz` input, it relies on `J` couplings spanning a fixed number of points (`5.12 pts/Hz`). Scaling the grid by `0.8×` or `1.2×` or downsampling `4×` distorts apparent `J` in points.",
        "impact": "`downsample_4x_interp` drops Zenodo accuracy **90.9% → 61.4%**. `grid_scale_1.2x` drops Raghisa match **12/12 → 6/12** (`6` FN).",
        "mitigate": "Always resample the experimental spectrum in **Hz** (using `SFO1` / `base_freq_mhz`) onto exactly **`5.12 pts/Hz` (`6144` pts = `1200 Hz`)**.",
    },
    "Out-of-Distribution Proton Counts (6H) & NMS (20 pts)": {
        "what": "Real molecules contain `6H` isopropyl/gem-dimethyl doublets (like Raghisa's `roi_2IPr.npz` at `1.89 ppm`), `9H` tert-butyl groups, or tightly overlapped multiplets `< 20` pts (`< 3.9 Hz`) apart.",
        "why": "MolDeTr's classification head only has 5 classes `{1, 2, 3, 4, 6}`, and **coupled `6H` multiplets are absent from training** (`MolDeTr_SI_R3`). Meanwhile, `postprocess.py` merges detections within `nms_dist = 20.0` pts (`3.9 Hz`).",
        "impact": "On `roi_2IPr.npz`, the `6H` doublet is predicted as `2H` (OOD proton topology). On Zenodo, reducing NMS from `20 → 10` pts boosts match **42/44 → 44/44 (100%)** and H-accuracy **90.9% → 95.5%**! Raising confidence threshold from `0.30 → 0.50` drops Raghisa matches **12/12 → 5/12**.",
        "mitigate": "Treat `6H` coupled groups and `> 6H` singlets as out-of-distribution for proton integration; keep detection threshold near `0.30` and inspect closely spaced multiplets (`< 4 Hz`) manually.",
    },
}

FACTOR_FAMILIES = ["All"] + sorted({row["factor"] for row in ABLATION_ROWS})


def _base_layout(title: str, height: int = 380) -> dict:
    return {
        "title": {"text": title, "font": {"family": FONT, "size": 15, "color": INK}},
        "font": {"family": FONT, "size": 12, "color": INK},
        "paper_bgcolor": "white",
        "plot_bgcolor": "white",
        "margin": {"l": 48, "r": 24, "t": 48, "b": 44},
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
    """Horizontal bar chart comparing Zenodo H-count accuracy across key perturbations."""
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

    labels = [r["condition"] for r in items]
    accs = [r["z_h_acc"] for r in items]
    colors = [
        TEAL if a >= 85.0 else (AMBER if a >= 65.0 else VERMILION)
        for a in accs
    ]
    hover = [
        f"<b>{r['condition']}</b> ({r['factor']})<br>"
        f"Zenodo H-Acc: {r['z_h_acc']}% | Match: {r['z_match']} | FP: {r['z_fp']}<br>"
        f"Raghisa H-Acc: {r['r_h_acc']}% | Match: {r['r_match']} | FP: {r['r_fp']}"
        for r in items
    ]

    fig = go.Figure(
        go.Bar(
            x=accs,
            y=labels,
            orientation="h",
            marker={"color": colors},
            hovertext=hover,
            hoverinfo="text",
            text=[f"{a:.1f}%" for a in accs],
            textposition="outside",
        )
    )
    fig.add_vline(x=90.9, line_dash="dash", line_color=MUTE, annotation_text="Baseline 90.9%")
    layout = _base_layout(
        "Sim2Real Sensitivity: Zenodo Proton-Count Accuracy (%) Across Key Perturbations",
        height=470,
    )
    layout["margin"]["l"] = 165
    layout["xaxis"] = {
        "title": "Proton-Count Accuracy (% of 44 labels)",
        "range": [0, 108],
        "gridcolor": GRID,
        "linecolor": SPINE,
    }
    layout["yaxis"] = {"linecolor": SPINE}
    fig.update_layout(**layout)
    return fig


def _lorentzian(x: np.ndarray, x0: float, hwhm: float, amp: float = 1.0) -> np.ndarray:
    dx = x - x0
    return amp * (hwhm**2) / (dx**2 + hwhm**2)


def _dispersive(x: np.ndarray, x0: float, hwhm: float, amp: float = 1.0) -> np.ndarray:
    dx = x - x0
    return amp * (dx * hwhm) / (dx**2 + hwhm**2)


def factor_illustration_figure(choice: str) -> go.Figure:
    """Create a deterministic, illustrated side-by-side spectrum comparison for a factor."""
    x = np.linspace(4.2, 3.2, 800)  # decreasing ppm left -> right
    # Clean quartet-like / doublet-like reference multiplet
    clean = (
        _lorentzian(x, 3.74, 0.008, 0.35)
        + _lorentzian(x, 3.715, 0.008, 0.95)
        + _lorentzian(x, 3.69, 0.008, 0.95)
        + _lorentzian(x, 3.665, 0.008, 0.35)
    )
    clean = clean / clean.max()
    x_plot = x
    distorted = clean.copy()
    dist_name = "Perturbed / OOD"
    note = ""

    if "Axis Orientation" in choice:
        # Roofed doublet leaning toward right vs flipped left
        clean = _lorentzian(x, 3.73, 0.009, 0.72) + _lorentzian(x, 3.68, 0.009, 1.0)
        clean /= clean.max()
        distorted = clean[::-1]
        dist_name = "Reversed (Increasing-ppm) Axis"
        note = "Roof chirality & CNN direction reversed"
    elif "Baseline Roll" in choice:
        distorted = np.clip(clean + 0.18 * np.sin(2.5 * np.pi * (x - 3.2)) + 0.15, -0.1, 1.5)
        distorted = (distorted - distorted.min()) / (distorted.max() - distorted.min())
        dist_name = "Sinusoid Roll (0.15) -> 180 FP"
        note = "Elevated baseline triggers false multiplet queries"
    elif "Phase" in choice:
        theta = np.deg2rad(35.0)
        disp = (
            _dispersive(x, 3.74, 0.008, 0.35)
            + _dispersive(x, 3.715, 0.008, 0.95)
            + _dispersive(x, 3.69, 0.008, 0.95)
            + _dispersive(x, 3.665, 0.008, 0.35)
        )
        disp /= np.max(np.abs(clean)) + 1e-6
        distorted = np.cos(theta) * clean + np.sin(theta) * disp
        dist_name = "ph0 = 35° Dispersive Tails"
        note = "Negative lobes & asymmetric wings break peak detection"
    elif "Noise Floor" in choice:
        rng = np.random.default_rng(42)
        distorted = clean + rng.normal(0.0, 0.035, size=x.shape)
        dist_name = "High Noise (σ = 0.035)"
        note = "Noise spikes cross threshold=0.30 (215 FP)"
    elif "Dynamic Range" in choice:
        solvent = _lorentzian(x, 3.35, 0.015, 9.5)
        combined = clean + solvent
        distorted = combined / combined.max()
        dist_name = "10× Solvent / OH Peak (Normalized)"
        note = "Analyte multiplet crushed to ~0.10 near noise floor"
    elif "Window Edges" in choice:
        shifted = (
            _lorentzian(x, 4.19, 0.008, 0.35)
            + _lorentzian(x, 4.165, 0.008, 0.95)
            + _lorentzian(x, 4.14, 0.008, 0.95)
            + _lorentzian(x, 4.115, 0.008, 0.35)
        )
        distorted = np.where(x > 4.17, 0.0, shifted)
        distorted /= distorted.max() + 1e-6
        dist_name = "Edge-Clipped (<300 pts margin)"
        note = "Outer multiplet line clipped at window boundary"
    elif "Linewidth" in choice:
        distorted = (
            _lorentzian(x, 3.74, 0.025, 0.35)
            + _lorentzian(x, 3.715, 0.025, 0.95)
            + _lorentzian(x, 3.69, 0.025, 0.95)
            + _lorentzian(x, 3.665, 0.025, 0.35)
        )
        distorted /= distorted.max()
        dist_name = "Heavy Broadening (+3 Hz)"
        note = "Sub-lines merge; J splitting obscured"
    elif "Digital Resolution" in choice:
        x_coarse = np.linspace(4.2, 3.2, 100)
        y_coarse = np.interp(x_coarse, x[::-1], clean[::-1])
        distorted = np.interp(x[::-1], x_coarse[::-1], y_coarse[::-1])
        dist_name = "4× Downsampled Grid"
        note = "Point-spacing mismatch distorts apparent J (Hz)"
    else:
        # OOD 6H doublet vs closely spaced multiplet
        distorted = _lorentzian(x, 3.72, 0.009, 1.0) + _lorentzian(x, 3.695, 0.009, 1.0)
        distorted = distorted / distorted.max() * 1.0
        dist_name = "Coupled 6H Doublet (OOD Topology)"
        note = "Coupled 6H absent in training -> misclassified as 2H"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_plot,
            y=clean,
            mode="lines",
            name="Training-Aligned Reference",
            line={"color": BLUE, "width": 2.0},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_plot,
            y=distorted,
            mode="lines",
            name=dist_name,
            line={"color": VERMILION, "width": 2.0, "dash": "dot"},
        )
    )
    layout = _base_layout(f"Visual Illustration: {choice}", height=360)
    layout["xaxis"] = {
        "title": "δ (ppm, NMR decreasing convention)",
        "autorange": "reversed",
        "gridcolor": GRID,
        "linecolor": SPINE,
    }
    layout["yaxis"] = {
        "title": "Normalized Intensity",
        "gridcolor": GRID,
        "linecolor": SPINE,
    }
    layout["legend"] = {"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0}
    if note:
        layout["annotations"] = [
            {
                "x": 0.02,
                "y": 0.95,
                "xref": "paper",
                "yref": "paper",
                "text": note,
                "showarrow": False,
                "bgcolor": "rgba(255,255,255,0.88)",
                "bordercolor": VERMILION,
                "borderwidth": 1,
                "font": {"size": 11, "color": INK},
            }
        ]
    fig.update_layout(**layout)
    return fig


def filter_ablation_table(family: str) -> list[list]:
    """Return formatted table rows for the Sim2Real ablation Dataframe."""
    rows = ABLATION_ROWS if family == "All" else [r for r in ABLATION_ROWS if r["factor"] == family]
    return [
        [
            r["factor"],
            r["condition"],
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
        ]
        for r in rows
    ]
