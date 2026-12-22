**Docs:** [README](../README.md) · **Scope &amp; limitations** · [Input format](INPUT_FORMAT.md) · [Usage notes](USAGE_NOTES.md) · [Data schema](DATA_SCHEMA.md)

---

# Scope and limitations

> **Research code accompanying the paper.** MolDeTr extracts δ, proton count, and couplings from real
> ¹H NMR spectra, including the congested, strongly-coupled cases it was built for. It is largely
> field-agnostic: it works in Hz, so it was tested across 80–600 MHz (and simulated down to ~5 MHz).
> Predictions can deviate for inputs outside its trained regime: unusual distortions, non-standard pulse
> sequences or processing, mixtures/impurities, or regions wider than the 1200 Hz window. `max J` is the
> dominant coupling per multiplet; the live tools return no further couplings. Sanity-check against your
> chemistry.

This page states what MolDeTr can and cannot do. The claims are conservative and cited to the paper.
The README carries a short summary; the detail lives here.

## What it can do

- **1-D ¹H NMR only**, single-component small molecules (one clean compound per spectrum).
- Up to **10 chemically-equivalent spin groups (multiplets)** per **1200 Hz** window. This is an
  engineering choice (the query budget), stated as scalable in the paper, not a physical limit.
- **Uncoupled, weakly-coupled, and strongly-coupled (higher-order)** systems, including overlapping
  and roof-topped multiplets (ABC, AA′BB′C) that defeat rule-based peak-picking, with no priors.
- **Largely field-agnostic**: because it works in Hz (resample to 5.12 points/Hz), performance does not
  depend on the base frequency. Tested on real **80–600 MHz** spectra (and simulated down to ~5 MHz).
- **Proton-count classes 1, 2, 3, 4, 6.**
- Experimental medians (computed from the committed matched pairs): chemical-shift median absolute
  error (MedAE) **0.90 Hz**, coupling MedAE **0.20 Hz**, overall proton-count accuracy **93.5 %**
  (per-class 97 % / 88.75 % / 75 % for 1H / 2H / 3H; 88.75 % is 71 of 80, which the benchmark figure
  rounds to 89 %). The article text gives 0.885 Hz for the shift median, which these pairs do not
  reproduce (0.8986 Hz). 0.90 Hz is the figure computed here and used throughout, and the cause of
  the gap is unresolved. The proton-count accuracy has three denominators: 198/215 matched pairs and
  198/220 real labels are counted from the committed data, while 608/650 is conditional all-query
  accounting (650 is the script's configured `--total-queries`, and the 410 empty queries are inferred
  from it, not observed).

## What it cannot do (out of scope)

- **Mixtures, impurities, or a solvent/water peak.** There is **no water suppression**: a residual
  water or solvent resonance in the window is explicitly out of scope.
- **Non-¹³C heteronuclear artifacts.** Only ¹³C satellites are modelled.
- **Chemical exchange, dynamics,** or any solvent/temperature/pH metadata.
- **2-D spectra, other nuclei, or other spectroscopies.** MolDeTr is 1-D ¹H only.
- **Extreme congestion**: far more overlapping spin systems in a window than can be resolved. This is
  fundamentally ill-posed for *any* method, not a MolDeTr-specific limit (distinct from the scalable
  ~10-multiplet query budget per 1200 Hz window).
- Anything **beyond the 1200 Hz window** or **beyond the trained distortion ranges** below.
- A multiplet whose **coupling partner sits outside the window**: draw the window so every spin
  system is complete.

## The training distribution (what "in range" means)

The model was trained on ~5 million simulated Lorentzian spectra with these ranges:

| Property | Range |
|---|---|
| SNR | 10² – 10⁵ |
| Baseline distortion | ≤ 1× σ (the noise standard deviation) |
| Phase | zero-order ±8°; first-order ≤ 8° total swing across the window (±8/Δppm deg·ppm⁻¹ = ±0.53 on the 15 ppm grid) |
| ¹³C satellites | 0.5 – 1.5 % (¹J₍CH₎ 40–220 Hz) |
| Shim / line broadening | 0 – 3 Hz added |
| Chemical shift δ | 0 – 15 ppm |
| ¹H–¹H coupling J | 0.01 – 20 Hz |
| Line width | 0.3 – 2.2 Hz |
| Spin block size | N &lt; 6 spins |

Inputs far outside these ranges are out of distribution and degrade accuracy.

> [!NOTE]
> **The shim branch is described here but not distributed.** Training applied field-inhomogeneity
> (shim) distortion to roughly half of all samples and line broadening to roughly a third — the row
> above is a statement about how the shipped weights were trained, and it stands. What this
> repository cannot do is *re-apply* the shim branch: its simulator was GPL-derived and was removed
> so that no GPL source ships under Apache-2.0 (see [`THIRD_PARTY.md`](../THIRD_PARTY.md)).
> `moldetr.distort` reproduces the other five effects, including line broadening, unchanged.

## About the coupling constants

> [!IMPORTANT]
> The model regresses a **permutation-invariant embedding** of each multiplet's couplings, not the
> individual constants. The committed `structured_output/` holds already decoded coupling values
> (0.20 Hz median error); the live demo reports a single **largest coupling, `max J`**.

The embedding is `[sum, min, max, std]`. The paper's Supporting Information writes it as
`[min, max, mean, sum]`, but the released code and checkpoint use `[sum, min, max, std]`. The **code is
authoritative**, since the weights were trained with that definition; treat the SI listing as an erratum
(it differs from the code in content too: `mean` where the code uses `std`, not only in order).
Two reporting paths exist:

- **Committed benchmark.** `aggregate_experimental.py` reads already decoded values in
  `structured_output/experimental_matched_pairs.json`; it does not invert the embedding. Its 215
  matched pairs give shift MedAE 0.8986 Hz and coupling MedAE 0.1989 Hz, against the article's
  0.885 Hz shift MedAE (an unresolved discrepancy). The 198 correct proton class pairs are reported
  separately, without claiming they establish the article's parameter-error subset.
- **Live prediction.** `predict.py`, the GUI and `evaluate_experimental.py` report a single largest
  coupling per multiplet (the max component of the embedding). For vanillin's ABX all three land
  within **0.7 Hz** of a ground truth of 8.1 / 2.0 / 8.1 Hz, and the measured values live in
  `docs/figure_predictions.json`, tied to the published checkpoint by `tests/test_scripts_local.py`.
  Predictions can deviate for inputs outside the trained regime (the ranges above). No live path
  returns the full coupling set.

The experimental labels used by the matcher carry at most one coupling, so agreement on that benchmark
cannot establish general full-set recovery; live paths report only `max J` per multiplet, and
synthetic training targets cover up to three distinct couplings per multiplet via the 4-statistic
embedding.

## A note on input noise (why the live tools inject it)

> [!NOTE]
> The live tools add **calibrated Gaussian noise (0.5 % of max amplitude, seeded)** before the
> model; the step is deterministic and matches the paper's evaluation pipeline. Pass your processed
> spectrum as-is; do not add noise yourself.

The model was trained on spectra carrying realistic noise (SNR 10²–10⁵). A perfectly clean,
FFT-resampled region is **out of distribution**: the detector reads it less accurately (it can, for
example, miscount a triplet). This is why `predict.py`, the GUI, and the notebook inject the calibrated
noise, and why the live path is deterministic while still reproducing the paper's predictions. (Set
`noise_frac=0` in `moldetr.inference.normalize_spectrum` only if your input is already noisy.)

## Tested vs untested classes

> [!CAUTION]
> The **4-proton and 6-proton** classes exist in training but are **absent from the experimental test
> set**: only 1H / 2H / 3H are exercised on real data. Treat 4H/6H predictions on real spectra with
> extra caution.

---

**Next:** [Input format](INPUT_FORMAT.md) shows how to prepare a window from your own data.
