# Domain Glossary (`CONTEXT.md`)

Canonical domain terminology for `MolDeTr`, aligned with `spec2mol-dataset-pipeline/CONTEXT.md` (established 27 November 2026) and `docs/BRAND.md` (v3). Keep this file focused on domain meaning rather than implementation details.

## Verification & Evidence Levels

- **`verified_primary`**: A metric, licence term, or source fact that an actual human has opened at its primary source and recorded with an explicit locator and `opened_by: human:<name>`. Agent-read evidence is never promoted to `verified_primary`.
- **`agent_read`**: Evidence extracted or checked by an automated agent from a local file, API, or document. Useful for triage and diagnostic reporting, but never substitutes for `verified_primary` or human source-use admission.
- **`SCOPED` closure**: Verified completion of a bounded sub-task, diagnostic, preflight, or correspondence step. Closes only its own bounded request and does not close the broader parent programme or authorise downstream execution.
- **`FULL` closure**: Independently verified completion of an original request's entire scope, with all required evidence, checks, and acceptance criteria met.

## Spectral Representation & Sim2Real QA

- **`Hz-locked window (5.12 pts/Hz, 1200 Hz)`**: MolDeTr's fixed 6,144-point input grid spanning `1200 Hz` at `5.12 pts/Hz` (`0.1953 Hz/pt`). Because the network receives only 1D amplitudes and index-based positional encodings (`0..6143`) with no explicit `ppm` or spectrometer frequency (`MHz`) input, `MolDeTr` is field-agnostic **only after** experimental spectra are resampled in Hz to `5.12 pts/Hz`.
- **`multi-B0 cross-field pairing`**: Training or evaluation alignment (used in `spec2mol-dataset-pipeline`) that pairs spectra of the same molecular identity acquired or simulated at different magnetic field strengths (`B0`, e.g., 43 MHz benchtop vs. 400–600 MHz high-field) while conditioning on explicit field-strength and solvent metadata.
- **`decreasing-ppm convention (high -> low δ)`**: Standard NMR display and MolDeTr training orientation (`ppm_left > ppm_right`). Because `flip_spectrum` in training was inactive, reversing the array (`increasing-ppm`) reverses second-order spin-Hamiltonian roofing chirality, dispersive Hilbert phase tails, and asymmetric CNN filter responses.
- **`δ ≠ Δ` rule**: Never uppercase chemical shift `δ` programmatically (CSS `text-transform` or Python `.upper()`), because `"δ".upper() == "Δ"`, and `Δ` denotes a *difference* (such as `Δδ`) in NMR.
- **`signed-spectrum QA`**: Auditing real spectra *before* min-max normalization for negative dispersive lobes (zero-order phase error `φ0 > ±8°`) and signal-free edge baseline drift (tilt or sinusoidal ringdown), rather than masking phase defects with `abs(y)`.
- **`conservative integral-preserving rebinning`**: Resampling spectra across grids by integrating the piecewise-linear cumulative integral over target voxel edges rather than point-wise `np.interp`, conserving total multiplet area and `J`-splitting fidelity.
- **`300-pt edge safety margin (58.6 Hz)`**: Minimum quiet baseline margin required at both ends of a `6144`-point window so zero-padded CNN convolutions do not clip or distort outer multiplet lines. Wide regions must be split into separate `1200 Hz` zero-padded sub-windows rather than halved to `3072` points.
- **`OOD proton topology (coupled 6H)`**: Spin-system topologies present in the 5-class output head (`{1, 2, 3, 4, 6}`) whose coupled experimental examples are absent from training (`MolDeTr_SI_R3`), causing coupled `6H` groups (e.g., isopropyl doublets) to misclassify as `2H` or `3H`.
- **`permutation-invariant J embedding [sum, min, max, std]`**: The 4-scalar coupling representation regressed by the model (`docs/SCOPE.md`). Live tools (`predict.py`, the Gradio GUI, and `evaluate_experimental.py`) decode only **`max J`** (the dominant coupling per multiplet), whereas `structured_output/` holds already-decoded values for the paper's committed benchmark.
- **`Bronze (Simulated)` vs. `Gold (Experimental)` provenance tier**: Cross-project data classification (`spec2mol-dataset-pipeline`) distinguishing pure synthetic spin-Hamiltonian corpora (`MolDeTr` training data, `SimNMR-PubChem`) from curated experimental NMR benchmarks (`Zenodo`, `NMRShiftDB2`).
