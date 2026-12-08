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

ENCODING_EXPLAINER_MD = f"""### Why This Tab Exists & How MolDeTr Reads a 1H NMR Spectrum

MolDeTr was trained purely on simulated 1D 1H NMR spectra, so real experimental spectra can fail whenever their formatting or physical artifacts differ from the training pipeline. To diagnose that simulation-to-real-world ("Sim2Real") gap systematically, we took the cached MolDeTr checkpoint and ran a **37-condition stress test** across two experimental datasets: **{ABLATION_META["n_zenodo_rois"]} public Zenodo benchmark Regions of Interest (ROIs)** containing 44 ground-truth multiplets (clean high-field experimental spectra published with the paper), and **{ABLATION_META["n_raghisa_arrays"]} experimental collaborator ROIs from Raghisa** containing 12 multiplets (400 MHz spectra of ethanol, ethyl acetate, 2-bromoethanol, 2-iodopropane, and 2-butanone that initially produced poor predictions).

Understanding why specific experimental artifacts break MolDeTr starts with how the neural network actually sees a spectrum:

1. **Intensity-Only 1D Input (`6,144` points at `5.12 pts/Hz` = `1,200 Hz`):** The network receives only a 1D array of `6,144` peak intensities normalized to `[0, 1]` over a fixed `1,200 Hz` frequency window (`0.1953 Hz` per point, which equals `3.0 ppm` at `400 MHz` or `2.4 ppm` at `500 MHz`). Neither the chemical-shift axis (`ppm`) nor the spectrometer frequency (`MHz`) is ever given to the model.
2. **Index-Only Positional Encoding:** The backbone is a 1D Feature Pyramid Network convolutional neural network (FPN CNN) followed by a Deformable-DETR transformer with `80` object queries (`8` parallel query groups of `10` queries). Its `LearnedPositionalEncoding` knows only the integer array index `0..6143`, not chemical shift.
3. **Post-Hoc Chemical-Shift Calibration:** The left and right chemical-shift bounds (`ppm_left` and `ppm_right`) are applied *only after* the neural network finishes predicting, inside `decode_predictions()`, using linear interpolation from the predicted point index.
4. **Why Left-to-Right Axis Direction Still Matters:** A random axis-flip augmentation (`flip_spectrum` in `dataloader.py:64`) was never called during training, so the model only ever saw spectra in standard NMR **decreasing-ppm order** (high `δ` on the left, low `δ` on the right). Feeding an increasing-ppm array reverses second-order spin-coupling roofing asymmetry, dispersive phase tails, and asymmetric convolutional filters.
5. **Required Experimental Quality Checks (from the repository domain specification, `CONTEXT.md`):** Before running MolDeTr on real spectra, inputs should pass **signed-spectrum QA** (inspecting the raw signed spectrum *before* `[0, 1]` min-max scaling to catch negative dispersive phase dips and curved baselines) and be resampled onto `5.12 pts/Hz` using **conservative integral-preserving rebinning** (integrating area per bin rather than point-wise linear interpolation).
"""

GLOSSARY_MD = """#### Datasets Compared in This Tab
- **Zenodo Benchmark (13 ROIs, 44 multiplets):** The public experimental 1H NMR evaluation set released alongside the MolDeTr paper (`examples/roi_S*.npz`). Each Region of Interest (ROI) is a cleanly phased, flat-baseline, decreasing-ppm window already padded to `6,144` points at `5.12 pts/Hz`.
- **Raghisa Experimental Set (5 ROIs, 12 multiplets):** Five real 400 MHz experimental spectra collected by collaborator Raghisa — ethanol (`EtOH`), ethyl acetate (`EtOAc`), 2-bromoethanol (`2BrEtOH`), 2-iodopropane (`2IPr`), and 2-butanone (`2BuONE`). These spectra exposed four real-world failure modes: increasing-ppm array order, peaks placed within 300 points of the window edge, an unassigned broad exchangeable `OH` peak, and a coupled `6H` isopropyl doublet absent from training.

#### Evaluation Metrics (How Performance Is Scored)
- **Match (Recall, e.g., `42/44`):** The number of ground-truth multiplets that MolDeTr detected at the correct chemical shift, regardless of whether the predicted proton count was right.
- **Proton-Count Accuracy (`H-Acc`, %):** The percentage of ground-truth multiplets that were *both* matched at the right chemical shift *and* assigned the exact right integer proton count (`1H`, `2H`, `3H`, `4H`, or `6H`). This is the primary headline metric in the chart below.
- **False Positives (`FP`):** Extra, spurious detections predicted where no true multiplet exists (for example, noise spikes or curved baseline ripples mistaken for peaks).
- **False Negatives (`FN`):** True ground-truth multiplets that the model completely missed.
- **Shift Error (`|Δδ|`, Hz) & Coupling Error (`|ΔJ|` / `J-MAE`, Hz):** Mean absolute error in Hz between matched predicted and ground-truth multiplet centers (`|Δδ|`) and dominant scalar coupling constants (`max J`, shown as `|ΔJ|` for Zenodo and `J-MAE` for Raghisa).

#### Model & Inference Parameters
- **Detection Confidence Threshold (`thresh`, default `0.30`):** Minimum model probability score (between `0` and `1`) required to keep a predicted multiplet. Lowering `thresh` finds more weak peaks but adds false positives; raising it suppresses false positives but drops real experimental peaks.
- **Non-Maximum Suppression Radius (`nms_dist`, default `20` pts = `3.91 Hz`):** Postprocessing merge distance across the `80` transformer queries. If two queries predict multiplets closer than `20` array points (`3.91 Hz`), only the higher-confidence prediction is kept.
- **Injected Noise Floor (`noise_frac`, default `0.005` = `0.5%`):** Seeded Gaussian noise added during inference so ultra-clean inputs match the signal-to-noise range (`SNR 10^2` to `10^5`) seen during training.
- **Edge Safety Margin (`300` pts = `58.6 Hz`):** Minimum quiet baseline padding needed on both sides of the `6,144`-point window so zero-padded CNN layers do not clip or distort outer multiplet lines.

#### NMR Physics & Quality-Assurance Terms
- **Magnetic Field Strength (`B0`, MHz):** Spectrometer proton Larmor frequency (e.g., `400 MHz` or `500 MHz`), stored in Bruker metadata as `SFO1` / `SF`. It converts between chemical shift (`ppm`) and frequency (`Hz`) via `Hz = ppm × MHz`.
- **Zero-Order Phase Error (`ph0`, degrees):** A constant phase rotation across the whole spectrum that mixes symmetric absorptive peaks with antisymmetric dispersive wings and negative baseline dips. Training only covered `±8°`.
- **First-Order Phase Error (`ph1`, degrees):** A frequency-dependent linear phase twist across the `1,200 Hz` window.
- **Line Broadening (`LB` / `GB`, Hz):** Exponential (Lorentzian `LB`) or Gaussian (`GB`) apodization applied to the time-domain FID before Fourier transformation, which widens peaks and can merge fine `J`-splittings.
- **Bruker Group Delay (`GRPDLY`):** Digital-filter dead-time in Bruker spectrometers that produces a broad sinusoidal baseline wave ("ringdown") if left uncorrected.
- **Out-of-Distribution (`OOD`):** Any spectral pattern that never appeared in training (such as coupled `6H` isopropyl doublets, `ph0 > 8°`, or a `10x` taller solvent peak).
"""

SENSITIVITY_GUIDE_MD = (
    "**How to read this chart:** Each horizontal bar shows MolDeTr's proton-count accuracy (`H-Acc`, % of 44 ground-truth multiplets) on the public Zenodo benchmark under one isolated perturbation, "
    "with the Zenodo false-positive count (`FP`) printed beside the bar. Dark navy diamonds show the corresponding accuracy on Raghisa's 5 experimental ROIs (% of 12 multiplets). "
    "The vertical dashed line marks the unperturbed Zenodo baseline (`90.9%`). Teal solid bars (`>= 85%`) are robust, orange hatched bars (`65–85%`) show moderate degradation, and brick cross-hatched bars (`< 65%`) mark severe Sim2Real breakdown."
)

FACTOR_SECTION_INTRO_MD = (
    "### Interactive Failure-Mode Inspector (Real Zenodo S8 Spectrum)\n\n"
    "Select any of the nine experimental distortion families below to read a plain-English explanation of what causes it, why MolDeTr reacts to it, and how to fix it. "
    "The stacked plot on the right shows the unmodified public **Zenodo S8** aromatic spectrum on top (black solid trace, with teal triangles marking the ground-truth multiplets) "
    "directly above the exact same spectrum after applying that distortion (brick dashed trace)."
)

TABLE_GUIDE_MD = (
    "**How to read this table:** Every row is one of the 37 controlled perturbation experiments evaluated on the exact same cached MolDeTr checkpoint. "
    "Use the dropdown above to filter by perturbation family (for example, `4_phase` for phase errors or `5_baseline` for baseline drift). "
    "Columns `Zenodo *` summarize performance across 13 public benchmark ROIs (44 multiplets); columns `Raghisa *` summarize the 5 collaborator ROIs (12 multiplets). "
    "Within each group, `Match` is multiplet recall, `H-Acc (%)` is exact proton-count accuracy, `FP` is spurious false positives, `|Δδ|` is mean chemical-shift error in Hz, and `|ΔJ|` / `J-MAE` is mean dominant coupling error in Hz."
)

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
        "what": "Standard 1H NMR spectra are plotted from high to low chemical shift (`12 -> 0 ppm`, called decreasing-ppm order). However, custom Bruker or NumPy export scripts often sort the x-axis in ascending numerical order (`0 -> 12 ppm`, increasing-ppm), which is how all 5 of Raghisa's experimental ROIs were originally stored.",
        "why": "The random axis-flip augmentation (`flip_spectrum` in `dataloader.py:64`) is dead code that was never executed during training, so MolDeTr only ever learned from decreasing-ppm spectra. Reversing the array flips the left-right asymmetry of second-order spin-coupling roofing, dispersive phase tails, and learned convolutional filters.",
        "impact": "Reversing the clean Zenodo ROIs drops proton-count accuracy from **90.9% to 81.8%**. Conversely, simply flipping Raghisa's ethanol (`EtOH`) ROI into decreasing-ppm order immediately recovers both ethanol multiplets cleanly (`2H` quartet at `3.693 ppm` and `3H` triplet at `1.222 ppm`).",
        "mitigate": "Always orient every ROI in standard **decreasing-ppm order (high `δ` on the left, low `δ` on the right)** before running inference. MolDeTr's upload checker automatically displays a warning (`⚠`) if an increasing-ppm axis is detected.",
    },
    "Baseline Roll & Tilt": {
        "what": "Experimental 1H NMR spectra frequently contain slow wavy baseline rolls (caused by probe ringdown or uncorrected Bruker digital-filter dead-time `GRPDLY`) or straight baseline tilts left behind by imperfect automatic baseline correction.",
        "why": "MolDeTr was trained only with tiny linear baseline slopes (`<= 1x` the noise standard deviation) and rescales every input by `max - min`. Any curved wave or tilted baseline lifts the intensity floor across thousands of array points, which causes the 80 transformer queries to fire hundreds of false-positive detections.",
        "impact": "**Worst failure mode in the entire benchmark:** adding a `0.15x` sinusoidal baseline roll collapses Zenodo proton-count accuracy from **90.9% to 13.6%** (jumping from `7` to `180` false positives) and drops Raghisa from **41.7% to 16.7%** (`65` FP). A `0.1x` linear tilt drops Zenodo to **45.5%** (`88` FP), whereas a flat constant vertical shift (`+0.2`) barely hurts (**88.6%**).",
        "mitigate": "Inspect the raw signed spectrum (`signed-spectrum QA`) on signal-free baseline regions and apply polynomial or cubic B-spline baseline correction before exporting ROIs so that the baseline sits flat near zero.",
    },
    "Zero-Order Phase Error (ph0)": {
        "what": "Zero-order phase error (`ph0`, measured in degrees) is a constant phase offset across the whole spectrum. When a spectrum is slightly out of phase, symmetric absorptive peaks mix with antisymmetric dispersive wings that dip below the baseline on one side.",
        "why": "MolDeTr's training augmentation only varied zero-order (`ph0`) and first-order (`ph1`) phase within `±8°`. Larger `ph0` errors create negative baseline dips and broad asymmetric tails that confuse the CNN's peak-boundary and multiplet-width predictions.",
        "impact": "**Catastrophic above 20°:** a `25°` zero-order phase error drops Zenodo accuracy from **90.9% to 63.6%** (`27` FP), and a `45°` error collapses accuracy to **15.9%** (`185` FP). By contrast, first-order linear phase twist (`ph1`) up to `30°` across the window remains remarkably robust (**90.9%**).",
        "mitigate": "Run deterministic phasing and inspect the signed spectrum (`signed-spectrum QA`, never hiding negative dips with `abs(y)`) to verify that residual `ph0` stays within `±8°`.",
    },
    "Noise Floor (0.005 vs. High/Zero Noise)": {
        "what": "Low-concentration samples or acquisitions with few scans (`NS`) produce a visibly noisy baseline (signal-to-noise ratio `SNR` around `20–100`), whereas purely synthetic or aggressively denoised spectra can have a completely flat, zero-noise baseline.",
        "why": "MolDeTr was trained on spectra with `SNR` between `10^2` and `10^5` and injects seeded `0.5%` Gaussian noise (`noise_frac = 0.005`) at inference. When real noise reaches `2%` (`sigma = 0.020`) or higher, random noise spikes cross the `0.30` detection confidence threshold; at exact zero noise (`0.000`), ultra-flat baselines sit slightly outside the training distribution.",
        "impact": "**Catastrophic at high noise:** raising baseline noise to `sigma = 0.020` drops Zenodo accuracy from **90.9% to 29.5%** (`215` FP) and Raghisa from **41.7% to 25.0%** (`98` FP). Removing all inference noise (`noise_frac = 0.000`) also dips Zenodo accuracy from **90.9% to 79.5%**.",
        "mitigate": "Keep the default `noise_frac = 0.005` for clean or synthetic inputs, and acquire enough scans (`NS`) on experimental samples so baseline noise stays below `~1%` of the main analyte peak height.",
    },
    "Dynamic Range & Dominant Solvent / OH Peaks": {
        "what": "Real NMR spectra often contain a huge residual solvent peak (`CDCl3` at `7.26 ppm`, `DMSO-d6` at `2.50 ppm`, `HDO/H2O`), a reference peak (`TMS`), or a tall broad exchangeable `OH`/`NH` signal (such as Raghisa's `2BrEtOH` `OH` peak at `2.453 ppm`) that is `3x–10x` taller than the analyte multiplets.",
        "why": "Because MolDeTr applies min-max normalization across the entire `6,144`-point window, dividing by a `10x` taller solvent peak shrinks every analyte multiplet down to `0.10` amplitude, pushing weak outer multiplet lines down into the `0.005` noise floor.",
        "impact": "**Catastrophic:** injecting a `10x` dominant peak drops Zenodo accuracy from **90.9% to 45.5%** (`32` FP, `8` missed multiplets) and drops Raghisa from **41.7% to 16.7%** (`23` FP, `5` missed).",
        "mitigate": "Crop or mask out residual solvent, water, TMS, and broad exchangeable `OH`/`NH` singlets so that the analyte multiplets occupy the full `[0, 1]` dynamic range of each ROI.",
    },
    "Window Edges & Splitting": {
        "what": "Cutting a `1,200 Hz` ROI too tightly places multiplet lines within `30–60 Hz` (`150–300` array points) of the left or right boundary — exactly what happened in Raghisa's ethyl acetate (`EtOAc`) ROI, where peaks sat at indices `142` and `6,000`.",
        "why": "MolDeTr's convolutional layers use zero-padding at array boundaries (`padding_mode='zeros'`), which distorts outer multiplet lines near `idx = 0` or `idx = 6143`. On the other hand, naively splitting a `6,144`-point window into two `3,072`-point halves without zero-padding each half back to `1,200 Hz` breaks the fixed `5.12 pts/Hz` frequency scale.",
        "impact": "Shifting Zenodo signals `500` points left drops proton-count accuracy from **90.9% to 79.5%** and Raghisa from **41.7% to 16.7%**. Naive `2x3072` splitting drops Zenodo to **61.4%** (`48` FP). Properly splitting Raghisa's `EtOAc` into two zero-padded `1,200 Hz` windows recovers the `1.194 ppm` triplet.",
        "mitigate": "Leave at least `300` points (`58.6 Hz`) of quiet baseline at both ends of every ROI. If a molecule's multiplets span more than `~1,080 Hz`, split them into separate `1,200 Hz` zero-padded windows rather than squeezing them against the edges.",
    },
    "Linewidth & Apodization (LB / GB)": {
        "what": "Exponential (`LB`) or Gaussian (`GB`) window functions applied before Fourier transformation, imperfect magnet shimming, or fast spin relaxation widen spectral peaks into broader Voigt shapes (Raghisa's spectra already have `1.17–2.34 Hz` full-width at half-maximum).",
        "why": "MolDeTr trained on `0.3–2.2 Hz` Lorentzian peaks plus optional `0–3 Hz` Gaussian broadening on roughly 35% of training examples. Adding extra broadening (`> 1.5 Hz`) on top of experimental linewidths merges fine `J`-splittings (`< 3 Hz`) into single unresolved humps.",
        "impact": "Adding `1.5 Hz` extra Gaussian broadening drops Zenodo accuracy from **90.9% to 70.5%**, and adding `1.0 Hz` Lorentzian broadening drops it to **77.3%**. Adding extra Gaussian broadening (`0.46 Hz`) to Raghisa did not help because those experimental peaks were already `1.17–2.34 Hz` wide.",
        "mitigate": "Keep processing line broadening light (`LB <= 0.3 Hz` in TopSpin) and do not apply extra post-hoc smoothing to experimental spectra whose lines are already wider than `1 Hz`.",
    },
    "Digital Resolution (5.12 pts/Hz) & B0 Scaling": {
        "what": "Real NMR spectrometers operate at different magnetic field strengths (`80` to `600 MHz`) and export spectra at varying digital resolutions (for instance `0.48–0.60 Hz/pt` instead of MolDeTr's `5.12 pts/Hz` = `0.1953 Hz/pt`).",
        "why": "Because MolDeTr never receives the spectrometer frequency (`MHz`), it interprets scalar `J`-couplings strictly by how many array points separate adjacent lines (`5.12` points per Hz). Downsampling by `4x` or stretching/compressing the Hz grid by `±20%` distorts every apparent `J`-coupling in points.",
        "impact": "Four-fold downsampling with linear interpolation (`downsample_4x_interp`) drops Zenodo accuracy from **90.9% to 61.4%**. Stretching the Hz grid by `1.2x` drops Raghisa multiplet recall from **12/12 to 6/12** (`6` missed multiplets).",
        "mitigate": "Always convert the experimental axis to Hz using the true spectrometer transmitter frequency (`SFO1` in Bruker metadata / `base_freq_mhz`) and resample onto exactly **`5.12 pts/Hz` (`6,144` pts = `1,200 Hz`)** using **conservative integral-preserving rebinning** rather than point-wise `np.interp`.",
    },
    "Out-of-Distribution Proton Counts (6H) & NMS (20 pts)": {
        "what": "Organic molecules frequently contain chemically equivalent `6H` groups (such as the isopropyl doublet in Raghisa's 2-iodopropane, `2IPr`, at `1.89 ppm`), `9H` tert-butyl singlets, or neighboring multiplets separated by less than `20` array points (`3.91 Hz`).",
        "why": "MolDeTr's proton-count classifier only outputs five classes `{1H, 2H, 3H, 4H, 6H}`, and **coupled `6H` multiplets were absent from the training set** (documented in the paper's Supporting Information, `MolDeTr_SI_R3`). Separately, `postprocess.py` merges any two predicted multiplets closer than `nms_dist = 20` points (`3.91 Hz`).",
        "impact": "On Raghisa's `2IPr`, the coupled `6H` isopropyl doublet is misclassified as `2H` because coupled `6H` patterns are out-of-distribution (`OOD`). On Zenodo, tightening the merge radius from `20` to `10` points (`1.95 Hz`) raises recall from **42/44 to 44/44 (100%)** and proton-count accuracy from **90.9% to 95.5%**. Conversely, raising the confidence cutoff from `0.30` to `0.50` drops Raghisa recall from **12/12 to 5/12**.",
        "mitigate": "Treat coupled `6H` groups and `> 6H` singlets as out-of-distribution for automatic proton counting, keep the detection confidence threshold near `0.30`, and manually check any multiplets spaced closer than `4 Hz`.",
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
    colors = [TEAL if a >= 85.0 else (ORANGE if a >= 65.0 else BRICK) for a in z_accs]
    patterns = ["" if a >= 85.0 else ("/" if a >= 65.0 else "x") for a in z_accs]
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
            text=[f"{a:.1f}% ({r['z_fp']} FP)" for a, r in zip(z_accs, items)],
            textposition="outside",
        )
    )
    # Offset text label past diamond when Raghisa diamond sits just right of the bar
    fig.update_traces(
        text=[
            f"  {a:.1f}% ({r['z_fp']} FP)"
            if (r["r_h_acc"] > a and r["r_h_acc"] - a < 10)
            else f"{a:.1f}% ({r['z_fp']} FP)"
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
            marker={
                "color": NAVY,
                "symbol": "diamond",
                "size": 9,
                "line": {"color": "white", "width": 1},
            },
            hovertext=hover,
            hoverinfo="text",
        )
    )
    fig.add_vline(
        x=90.9, line_dash="dash", line_color=MUTE, annotation_text="Zenodo Baseline 90.9%"
    )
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
    fig.update_yaxes(
        title_text="Norm.", gridcolor=GRID, linecolor=SPINE, range=[-0.08, 1.22], row=1, col=1
    )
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
