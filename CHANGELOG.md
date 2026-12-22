# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **`moldetr.roi`: a loader and the article's matcher for the experimental ROIs.** `load_roi` reads
  a Zenodo `roi_S*.npz` in the frame its labels use (real part of `spectrum_padded`) and refuses to
  fall back to `spectrum_raw`, which sits `padding_before` (1000-2000) points into that frame on 7
  of 13 ROIs. `match_hungarian` is the matcher the article's Table 1(d) was produced with (proton
  mismatch + |Δδ|/80 Hz, 20 Hz gate). Measured on the real checkpoint (lenient matcher): building
  the input from `spectrum_raw` drops matched labels from 204/220 to 110/220 and raises false
  positives from 17 to 116. By default it also reproduces the article's quirk of keeping no match in
  a spectrum with both an unmatchable prediction and an unmatchable label. `article_faithful=False`
  keeps them. `[four-skills]`
- **`tests/test_gui_experimental_rois.py`: the GUI's Detect path on all 13 experimental ROIs**, 5
  noise seeds, scored with the article's matcher (measured: 200/220 matched vs 215, median |Δδ| 0.92
  Hz vs 0.885, |ΔJ| 0.17 Hz vs 0.20, proton accuracy 85.0 % per label / 93.5 % of 200 matched pairs
  vs the article's 90.0 % per label / 92.1 % of 215 matched pairs / 93.5 % of 650 queries). The
  nightly guard now requires it, and four other key model tests, to PASS by name rather than
  counting passes. `[four-skills]`
- **An external dead-man's switch watches the three scheduled CI lanes** (`nightly.yml`,
  `integrations.yml`, `security.yml`). Each pings a URL from a repository secret via the new
  `.github/actions/heartbeat-ping` action on success, on `schedule`/`workflow_dispatch` runs only.
  GitHub silently disables a scheduled workflow after 60 days without a *commit*, and a workflow that
  watches another workflow for staleness is subject to the identical rule, so the assertion has to
  live outside GitHub. Until the three `HEALTHCHECK_URL_*` secrets are configured (see
  `docs/MONITORING.md`), every ping step reports "no healthcheck configured" rather than silently
  doing nothing; `tests/test_workflow_freshness.py` catches a future scheduled lane added without
  one. `[four-skills]`
- **Git hooks are now tracked, in `.githooks/`, wired via `core.hooksPath`.** Run
  `python scripts/install_hooks.py` once per clone. A new pre-commit hook runs
  `tests/test_scripts.py::test_aggregate_reproduces_paper_medians` when a commit touches
  `scripts/aggregate_experimental.py` or `structured_output/experimental_matched_pairs.json`,
  refusing the commit if the paper-median reproduction breaks; ordinary commits pay nothing. The
  existing commit-message co-author-trailer cleanup moves here too, unchanged, so it survives a
  fresh clone (it previously lived only in the untracked `.git/hooks/commit-msg`). `[four-skills]`

### Changed
- **`scripts/evaluate_experimental.py` now reports the article's metric.** It scored with a
  nearest-shift matcher and printed the result next to the article's figures, which came from a
  proton-aware Hungarian matcher: on the same live predictions it read ~81 % of labels against
  85.0 % per label (93.5 % of 200 matched pairs; the article's 93.5 % is 608/650 queries, 92.1 %
  matched-only, and 90.0 % per label). It now pools 5 noise seeds, uses `match_hungarian`, prints
  false positives and misses, and compares each figure with the article's value in the same
  denominator. The nearest-shift score remains as a labelled secondary line.
- **Dependency and runtime boundaries updated:** `requires-python` raised to `>=3.11`; `torch`
  capped to `>=1.13,<2.16` (torch 2.16 removed `torch.jit.script` imported by `fastai 2.8.12`);
  `fastdownload!=0.0.9` excluded on Windows (`fcntl` import); `gradio` range lifted to `>=6.21,<7`
  for Pillow 13 compatibility (superseding the earlier `<6.29` cap).
- **The nightly heartbeat pings only from `main`**, so a manual dispatch on a branch cannot reset
  the scheduled lane's dead-man's switch.
- **`security.yml`'s `pip-audit` step is a baseline ratchet instead of permanently advisory.**
  `continue-on-error: true` is gone; `scripts/pip_audit_ratchet.py` now fails the lane on any
  `(package, vuln id)` pair not already recorded in `.github/pip-audit-baseline.json`, the same
  ratchet idiom as `ci.yml`'s `coverage (ratcheted)` job. The floor was measured over four
  non-`pull_request` runs (all reporting the same `setuptools 79.0.1 / PYSEC-2026-3447`) rather than
  assumed. `[four-skills]`

### Fixed
- **`gradio` temporary `<6.29` cap (later superseded by `>=6.21,<7`).** Gradio 6.29.1 initially
  broke the WebKit zoom-reset journey (`test_spectrum_plot_zooms_and_resets[webkit]`), so the
  specifier was temporarily pinned to `gradio>=6.21,<6.29`. Once upstream Gradio resolved the
  regression and Pillow 13 required newer Gradio releases, both `pyproject.toml` and
  `deploy/requirements-demo.txt` were lifted to `gradio>=6.21,<7` (see `Changed` above).
- **Paper references:** the article has no "Table 4". The experimental metrics are Table 1(d)
  (README, `aggregate_experimental.py`, two test docstrings). README's "0.89 vs 0.90 is rounding"
  was wrong: the article's text gives 0.885 Hz and the committed pairs give 0.8986 Hz, a 0.014 Hz
  gap of unidentified cause. `CITATION.cff` now carries volume 98, issue 32, pages 23399-23412
  (Crossref).
- **`docs/DATA_SCHEMA.md`** omitted `spectrum_raw` and listed `metadata` keys the files do not have.
  It now names the frame trap, the true keys, and the ppm-referencing offset on the 80 MHz ROIs.
- **Closed five guard gaps a read-only audit found, all instances of this repo's own recurring
  defect class: a check that could report green while performing none of its work.**
  `browser-e2e` now runs the same axe-import probe `gradio-floor` already had, closing the gap
  named in `ci.yml`'s own comment (a broken `axe_playwright_python` import silently skips every
  accessibility assertion behind the bare token `7 skipped`) on the three engines that are actually
  required checks. `ci.yml`'s `announce a red trunk` and `nightly.yml`'s `announce a failed nightly`
  now fire on `cancelled()` as well as `failure()`, matching the idiom `integrations.yml` already
  used — `failure()` alone is false when a needed job is cancelled (a `timeout-minutes` overrun or a
  lost runner), so a hung lane previously notified nobody. `tests/test_workflow_freshness.py` now
  requires a `needs:` on any job whose only real step is heartbeat-ping, closing the one heartbeat
  step (`security.yml`'s `freshness-ping`) whose success-gating lived entirely in job-level `needs:`
  rather than a step-level `if:`, invisible to every existing check. `tests/test_integrations_isolation.py`
  gained a structural cross-check that would catch a `test_integrations.py` pytest invocation
  rewritten as a `run: |` block scalar dropping out of the single-line parser it already had.
  `docs/MONITORING.md` now says plainly that the heartbeat switch's real verification is
  observational (a dispatched run's step summary, and the paused-check drill), not anything a green
  test run can stand in for. One audit finding — that lychee's `continue-on-error` plus a stale
  glob could pass having checked zero links — turned out to already be closed by
  `lycheeverse/lychee-action`'s own `failIfEmpty: true` default, which this repo does not override;
  `tests/test_integrations_repair.py` now pins that nobody disables it. `[four-skills]`
- **The promise that the full coupling set lives in `structured_output/` is gone from every
  user-facing surface, and the test that enforced it now enforces the opposite.** `docs/BRAND.md`'s
  canonical Short wording is two sentences; the second ("The committed `structured_output` path
  recovers the full coupling set.") was copied into five surfaces without the first, and read alone
  it promises app output from a folder of committed paper data. A reader followed it and asked where
  his couplings were, and the honest answer was nowhere: the app never writes to that folder, and the
  live decode emits only the `max` component of the `[sum, min, max, std]` embedding. The defect was
  not merely unnoticed but *enforced*: `tests/test_brand_contract.py` asserted the literal token
  `structured_output` in all three GUI captions. The captions now name no folder, every doc claim
  that the full set is recoverable carries the paper's-benchmark qualifier, and a new invariant test
  fails any unqualified mention or denial-free promise. `DESIGN_VERSION` is v3. `[four-skills]`

## [1.4.2] - 2026-08-12

### Changed
- **The vendored diagram fonts are rebuilt from a checked-in script, with the character set read out
  of the diagrams.** Closes six of the eight characters in
  [#84](https://github.com/smidooo/MolDeTr/issues/84): `Δ` (twice), `•`, `↕`, `−` and `✓` now come
  from an embedded face instead of falling through to whatever the reader's OS supplies.

  The point is not the six. `docs/fonts/README.md` described the subsetting as prose — a manual
  `fontTools` session with a hand-typed character list — and that list aged behind the diagrams it
  described until five figures printed characters no face carried. Re-subsetting by hand would have
  fixed the eight and left the mechanism. `scripts/build_diagram_fonts.py` derives the set from the
  committed SVGs instead, unioned with what the faces already carried so coverage can only grow.

  Pinned, because each one was a way to be silently wrong: the upstream `google/fonts` commit and
  each source TTF's SHA-256 (outlines can be revised under a diff that shows only base64); and the
  build is byte-reproducible, which took `recalcTimestamp = False` — `head.modified` is a wall-clock
  stamp re-applied at save time, so two builds a second apart differed. That would have disarmed
  `FONT_SHA256` by teaching a human to paste a new hash without reading it, which is how the
  original list rotted.

  `sg500.woff2` is gone — embedded by nothing, yet hash-pinned as though it mattered. `fonttools[woff]`
  is now a declared `dev` dependency; it had been resolving only by accident, transitively through
  matplotlib and gradio.

  **The other two needed the generator, not the font**, and measuring is what showed that: `✕`
  U+2715 is in **no** family here, and `∅` U+2205 is in **Space Grotesk only** while the run
  printing it is Plex-Sans-only. So `coupling_rule` now prints `×` U+00D7 — covered everywhere,
  conventional beside a checkmark, sized to the checkmark rather than to the glyph it replaced — and
  `architecture` splits its bullet, keeping the prose in Plex Sans and emitting `∅` as a `<tspan>`
  in the Space Grotesk stack. A deliberate single-glyph face change, in place of the browser making
  the same substitution invisibly from whatever the reader's OS holds.

  `KNOWN_UNCOVERED` is now empty and stays in the suite as an exact-set assertion, so **every
  character every diagram prints comes from a font that diagram embeds** — and a new uncoverable one
  fails against it. Closes [#84](https://github.com/smidooo/MolDeTr/issues/84).

- **`vanillin_spin_systems` is vector, and its legend no longer transposes two couplings.** The last
  README figure at the 2.00x floor. Its legend printed `J 8.2` on H6 and `J 8.7` on H5 — the same
  transposition its sibling figure carried, from the same source. Both couplings now derive from
  `docs/figure_predictions.json`: H6's `dd` is its ortho coupling to H5 and its meta coupling to H2,
  and that meta coupling *is* H2's own `max J` — one physical coupling the model predicts at both
  protons, so neither number is typed.

  Its trace was a redrawing too, not the array (drawn heights 1 : 2.37 : 1.95 against data
  0.90–1.00 : 0.66–0.95 : 0.47–0.79, noise correlation r = 0.39). It now plots the spectrum, with
  each multiplet washed in its own colour at 0.16 opacity — which reproduces all three measured dark
  hexes exactly, so one translucent token replaces three opaque ones that could drift apart.

  `gui.png` and `demo.gif` are now the only rasters the README carries.

- **The two prediction figures are vector, and three things they said about the data are fixed.**
  `example_prediction` and `example_prediction_vanillin` were 1520×996 PNGs sitting exactly on the
  2.00× device-pixel floor. They are now generated by `scripts/build_diagram_svgs.py` alongside the
  other seven diagrams, so they leave the raster floor through the viewBox exemption rather than by
  anyone relaxing `MIN_SCALE`.

  Re-rastering was not an option to begin with: no design source is committed or on disk, and the
  two matplotlib generators that once existed were deleted in `2827cdb` precisely because they were
  off-brand and would clobber these assets.

  Three departures from the superseded artwork, each because the artwork was wrong:

  1. **The trace is the array, proportional and at full resolution.** The old guajazulene figure drew
     the multiplet at δ 7.314 (amplitude 0.881) *taller* than the one at δ 8.221 (amplitude 1.000) —
     the ordering inverted, most likely by point-sampling that clipped the narrower apex. Relative
     intensity is something a reader takes from a spectrum.
  2. **No decorative baseline noise.** The old wobble is roughly 7× the array's real noise.
  3. **The ppm ticks are labelled.** Both figures drew ticks every 0.5 ppm and labelled none, so the
     scale was unstated. Labelling them is also what lets `tests/test_figure_numbers.py` read the
     curve back into ppm through the figure's own labels and check each multiplet's centre of mass.

  Plus a fourth, in vanillin only: its two ortho protons sit 0.031 ppm apart — 11 px against r=21
  markers — and the old figure painted one marker straight over the other, shipping with one of its
  three multiplets carrying **no visible marker at all**. Colliding markers now stack.

  `example_prediction` also gains the dark twin it never had: `README.md` declared a `<picture>` with
  no `<source>`, so dark-mode readers got a white slab.
- **The prediction figures' numbers are data now, not pixels.** `docs/figure_predictions.json`
  carries what the two prediction figures print, with the provenance that produced them — checkpoint
  md5, torch build, seed, threshold — and `tests/test_scripts_local.py` ties it to the published
  weights. Nothing had pinned those numbers before: the only assertion touching them checked that
  shifts were 0–12 ppm and couplings 0–30 Hz, which the vanillin figure satisfied while transposing
  two of its three couplings.

  That test is **`model`-tier and skips wherever the 974 MB checkpoint is absent, which is every CI
  lane** — a green suite says nothing about it. Read the skip count.

- **The README and `docs/SCOPE.md` no longer quote a frozen triple.** `max J` 8.2 / 2.0 / 8.7 had
  been copied to four places and **does not reproduce** from the shipped checkpoint — a reader
  following `examples/README.md`'s *Try it* got different numbers than the page claimed. The
  accuracy claim is now a bound against a stable ground truth ("all three within 0.7 Hz of
  8.1 / 2.0 / 8.1"), which is checkable and does not age, with the measured values in the JSON.

  Worth recording *why* it did not reproduce, because the obvious explanation is wrong. Both
  example spectra were re-run in one process against one checkpoint: guajazulene reproduced its
  committed figure **exactly** — δ to three decimals, line width to two — and vanillin reproduced
  none of it. That pairing excludes environment drift, which would have to disturb both. The
  vanillin figure's δ column turns out to be the hardcoded ground-truth `ASSIGNMENTS` of the
  generator deleted in `2827cdb`, in a column its caption describes as a prediction.

### Fixed
- **Three links labelled "Supporting Information" led to the article's abstract page, not the SI.**
  `README.md` (twice) and `docs/index.md` all pointed at `pubs.acs.org/doi/10.1021/acs.analchem.5c03465`,
  which is the landing page; the SI is a separate file. The worst of the three promised
  "Supporting Information **Section 4.4**" and left the reader on the abstract to go looking. All
  three now resolve to `…/doi/suppl/…/suppl_file/ac5c03465_si_001.pdf`.

  **Nothing in CI could have caught this, and that is the more useful half.** Both `doi.org` and
  `pubs.acs.org` are excluded from the link checker — correctly, because ACS answers automated
  clients with 403 (measured: 403 in 5,691 bytes, no redirect) — and the surviving DOI check queries
  the Handle API, which confirms a DOI is *registered*, not that a link goes where its text says.
  A wrong-but-live URL sits exactly in that gap. `test_supporting_information_links_point_at_the_si_not_the_article`
  closes it offline, selecting links by **anchor text** and asserting on the **URL**, so the guard
  cannot go blind at the moment the URL is what breaks. It carries a non-vacuity assert for the same
  reason, and was mutation-checked by reverting one link.

  Prefer the DOI-derived `/doi/suppl/…` form over `/ancham/article-supplement/5242316/…`: the latter
  is keyed to an ACS-internal article id rather than the DOI, and will not survive a site
  reorganisation.

- **The banner's `T₂` was a code point no embedded font carries**, so the README hero's assignment
  table rendered its subscript in whatever face the reader's OS supplied. Composed instead, the way
  the same generator already built the identical label forty lines below.

  A guard written for that one defect found **eight more characters across five figures** —
  `Δ` in `median |Δδ|` / `median |ΔJ|` on the banner and benchmark, `✓`/`✕` in `coupling_rule`,
  `•`/`↕`/`∅` in `architecture`, `−` in `input_contract`. Those need the vendored binaries
  re-subsetted, which rewrites every committed SVG's base64 payload, so they are inventoried in
  [#84](https://github.com/smidooo/MolDeTr/issues/84) rather than fixed here.

  Along the way this settled a contradiction between two of the repo's own documents, both of which
  had been quoted as fact: a missing glyph does **not** render as tofu inside GitHub's sandboxed
  `<img>`. Measured with a probe SVG embedding a single face — the browser falls through per glyph
  to a system font. Both claims could stand because secure static mode blocks external *resource
  loads*, which is why these faces are embedded, while a system font is not a resource load. The
  practical effect is worse than tofu, not better: nobody reports a `✓` in the wrong weight, and the
  character vanishes outright only for readers whose OS lacks it.

- **`scripts/build_diagram_svgs.py --check` had never been run by anything** — not CI, not any test;
  every reference in the tree was prose. All fourteen committed SVGs could have drifted from the
  generator indefinitely, and the existing figure tests could not have noticed: a stale file has a
  viewBox, parses, matches its twin's geometry, and still plots its NPZ. Now wired, with a test that
  proves `--check` discriminates by corrupting and deleting files in an isolated directory.

- **`--check` could report a false staleness after an in-process `--trace` run.** `main()` assigns
  the module's `TRACE` and then read its own default back out of it, so one variant run poisoned
  every later check into comparing the committed banner against a variant nobody committed — the
  exact failure that guard exists to prevent, arrived at *through* the guard passing. Split into a
  separate `DEFAULT_TRACE` constant.

## [1.4.1] - 2026-08-11

### Fixed
- **The webfont can no longer take the whole stylesheet down with it.** `CUSTOM_CSS` opened with
  `@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk…')`, and a *pending* `@import`
  withholds the stylesheet it sits in — so a font CDN that hangs rather than fails unstyles the
  entire app. Not hypothetical: CI run `31390397645` failed
  `test_container_max_width_comes_from_custom_css` with `max-width: none` on a branch whose diff
  could not touch styling, and its retained Playwright trace shows the Google Fonts request issued
  at t=32556.8 ms and still unresolved 4.8 s later (status `-1`).

  A three-condition probe in Firefox separated mechanism from correlation — control `1320px` at
  2.30 s, **abort** `1320px` at 2.44 s, **hang** `none` for the full 6 s window — so a *failed*
  fetch is harmless and only a *pending* one does this. That is the case a proxy which black-holes
  the host produces for a real user, which makes this a user-facing bug and not only a CI flake.

  Space Grotesk (SIL OFL 1.1, latin subset, 22 KB, weight axis intact and narrowed to 500–700 by
  the `@font-face`) is now vendored at `app_ui/fonts/` and embedded as a `data:` URI, so there is no
  request to hang and no Gradio static-path plumbing to maintain. Licence at `app_ui/fonts/OFL.txt`,
  provenance at `app_ui/fonts/README.md`, recorded in `THIRD_PARTY.md` — whose font section now
  covers the `docs/fonts/` diagram subsets and IBM Plex too, rather than reading as though the app
  font were the whole story.

  Three guards in `tests/e2e/test_browser_branding.py`: every request must be same-origin (an
  allowlist, not a denylist of Google hosts — `fonts.bunny.net` reproduces the identical bug), the
  layout CSS must still apply when a font CDN is routed to hang, and the embedded face must actually
  load. The first two were confirmed red before the fix, the second reproducing the CI symptom
  exactly (`Actual value: none`); the third exists because the other two are both absences and
  neither can distinguish a working font from a missing one.

- **The dead-CSS-rule auditor now understands braced at-rules, and is checked outside the browser
  job.** Its parser dropped at-rules line-wise, which removed a `@font-face {` header while leaving
  its declarations behind for the browser to reject as selectors — the limitation its own comment
  predicted (*"those would need brace matching"*). It now brace-matches, string-aware: declaration
  at-rules are dropped whole, conditional group rules (`@media`, `@supports`, `@layer`,
  `@container`, `@scope`) are unwrapped so the selectors inside stay audited, and an unrecognised
  at-rule is left alone rather than guessed at.

  Both of those last two clauses are load-bearing, and review found them by measurement after the
  first attempt: `content: "a@b"` with no trailing `;`, and `@charset "utf-8"` with no `;`, each
  made the parser brace-match into the *following* rule and delete it whole — silently, since what
  came out was still valid CSS.

  The parsing helpers moved to `tests/css_at_rules.py` and are exercised by
  `tests/test_css_at_rules.py` in the `not browser` lane, so a 100-line hand-rolled state machine is
  no longer reachable only through the three-browser job. That file also **pins the audited selector
  set** at its 14 members: the previous check on parser output was `assert selectors`, which one
  surviving selector out of fourteen satisfies.

- **`docs/RELEASING.md` stated a CI shape the repository had outgrown.** Its pre-tag checklist said
  *"`main` is branch-protected with 11 checks, 7 of them required"*. Measured 2026-08-11: the
  merge-gating family is **fourteen** legs. The "7 required" half was still correct.

  "11" was exactly right when written on 2026-08-03 — 6 matrix legs plus the 5-strong e2e tier — and
  went stale four days later when `7d9c924` (PR #37) added py3.12 to all three OS. The checklist now
  carries the measurement **with its date** and names the two `gh api` calls that re-derive it, since
  a number that has gone stale twice should not be carried forward a third time.

  It also separates two counts that were being conflated: **25** check-runs land on a commit, but
  only the CI workflow's fourteen can gate a merge — Security and Pages never do.

  The maintainer's requirements doc carried the same drift in a worse form, ticked `[x]` and closed
  as a 2026-07-26 decision to keep exactly two required legs, which the 2026-08-09 promotion of the
  e2e tier had already overtaken. It is corrected in the same pass. That file is not in this
  repository — `docs/requirements/` is gitignored — and is named here only so the two are known to
  move together.

### Changed
- **"Five for five" is now "six for six", and the sixth is the first one measured.** v1.4.0 minted
  without the `isSupplementTo` relation to the article, exactly as the four surfaces asserting that
  count predicted — so the prediction is retired and replaced by an observation. Recorded from the
  release-triggered run of 2026-08-11: Zenodo minted v1.4.0 at 11:40:32, the guard failed at
  11:40:35 with `Present relations: [('isSupplementTo', '.../tree/v1.4.0')]` — the auto-generated
  tree link and nothing else — the fixer ran at 11:40:47, and the re-check passed at 11:40:49.
  **Seventeen seconds, unattended, and the first release in this project's history that no human
  repaired.** Verified independently afterwards against the public API rather than the job's own
  verdict: record `21888471`, DOI `10.5281/zenodo.21888471`, exactly two relations, no duplicate.

  Updated in all four places that carried the number — `scripts/zenodo_add_paper_doi.py`,
  `tests/test_integrations.py`, `docs/RELEASING.md` and two comments in `integrations.yml` — and
  each now says *why* re-deriving beats incrementing: "six for six" is five inherited observations
  plus one measurement, not six measurements. This repository has already shipped an inherited
  "four for four" that was really five.

  The `[1.4.0]` entry below still reads "five for five (…v1.3.0)" and is deliberately untouched: it
  is a scoped claim about the releases before v1.4.0, it was true when written, and it is the text
  of a published release.

## [1.4.0] - 2026-08-11

### Added
- **The hero banner is vector, and its spectrum is now the committed data rather than a picture of
  it.** `docs/banner.png` was the last raster figure on the front page and the only one that was
  never soft — at 2560 px shown at 820 it was already 3.12×, the sharpest image in the README. It
  is replaced anyway, because it carried four defects that a re-authoring retires by construction
  and a re-export would not.

  Its curve is the spectrum in `examples/roi_S8_example.npz` — vanillin in DMSO-d6 at 300.13 MHz,
  the same file the long-deleted `scripts/gen_banner.py` read, whose `ground_truth` shifts
  (6.959 / 7.385 / 7.42) are the assignment table's three rows. The banner it replaces was a
  *design-tool redrawing* of that array: recognisable, with its tallest peak at 7.388 ppm against a
  ground truth of 7.385, but only 0.58–0.68 correlated with it. Solving the axis from the old
  banner's own tick centroids put both panels on the identical window 7.50 → 6.90 ppm, agreeing to
  0.004 ppm, so one window is now drawn at two widths.

  Plotting the array rather than tracing the picture changes what the figure shows: the real 300 MHz
  lines are ~2 px wide, so the multiplets resolve. H_B is visibly a doublet of doublets, H_A and H_C
  doublets — which is exactly the *J* column beside them (8.7, 1.5 / 1.5 / 8.7). The coloured fills
  are derived from the same array: one Lorentzian per detected line, each sample assigned to its
  nearest recorded shift. `--trace {faithful,ideal,hybrid}` renders the idealised and
  noise-added variants for comparison; `faithful` is what ships.

  `tests/test_readme_figures.py` gains the guard the raster could never have. It reads the trace
  polylines back out of the SVG, converts them to ppm through the figure's **own tick labels**, and
  asserts each multiplet's centre of mass lands within 0.02 ppm of the NPZ's recorded shift —
  three quantities from three independent places, so the check is not circular. Measured, the
  agreement is 0.003 ppm and the weakest multiplet reaches 0.79 of full scale, against thresholds of
  0.02 and 0.45. Mutation-tested six ways: shifting the window, ascending the axis, mirroring a
  trace, flattening a trace, and erasing one multiplet all fail; sliding a trace 0.012 ppm passes.
  Two of those mutations found real weaknesses in earlier versions of the test rather than
  confirming it — a mirrored trace passed a tallest-peak check because the mirror maps 6.972 ppm
  onto 7.429, within 0.009 of H_B.
- **The docs site has an icon, and the repo's own mark finally does something.**
  `docs/img/mark.png` and `mark-dark.png` — a finished app-icon logo: navy tile, tricolor dash
  triple, two-peak trace, wordmark — were referenced by **nothing**, in any file, since they were
  committed. They are now generated as vector by the same `scripts/build_diagram_svgs.py` that
  builds the README figures, so they cannot drift from `docs/BRAND.md`, and `mark.svg` is wired as
  the favicon for the GitHub Pages site, which previously had none.

  Vector matters more here than for a diagram: a favicon is rendered at whatever size the client
  asks for — 16, 32, 48, and a much larger tile when a page is pinned or saved to a home screen —
  and one SVG serves all of them, at 11.9 KB against the PNG's 79.7 KB. `mark.png` stays as the
  raster fallback for clients that ignore `image/svg+xml`; `mark-dark.png` had no such role and is
  removed, superseded by `mark-dark.svg`.

  The wiring goes through `docs/_includes/head-custom.html`, which does something only because
  `jekyll-theme-cayman`'s layout ends its `<head>` with `{% include head-custom.html %}` — verified
  against the theme source rather than assumed, since without that line the file would be silently
  inert. A test holds the half that is checkable: every href in the include must resolve to a file
  that exists under `docs/`. Mutation-tested by mistyping a filename.

  Its colour mapping is also a third independent confirmation of the `navy` fill split introduced
  above: `#1f3a5f` → `#31517d` at 100 % agreement over 230,084 px, matching `input_contract` and
  `architecture`, and nothing like the `#e2e9f4` that display *text* takes. The tile's drop shadow
  was fitted by sweeping `dy` × `stdDeviation` × `flood-opacity` against the reference rather than
  guessed — 26/40/0.34 scores 5.00/255 mean absolute difference against 6.65 for the first guess.
- **`scripts/build_diagram_svgs.py`** — regenerates the diagrams from the brand tokens; `--check`
  fails if a committed SVG has drifted from its source.
- **`docs/fonts/`** — weight-instanced, glyph-subset builds of Space Grotesk and IBM Plex Sans with
  their SIL OFL 1.1 licences, embedded as base64 in each SVG. Embedded rather than referenced
  because GitHub renders README images inside a sandboxed `<img>` where external resources are
  blocked and a referenced font would silently fall back. Two coverage facts are recorded in
  `docs/fonts/README.md` because both fail silently: **Space Grotesk has no Greek at all**, so the
  `δ` in "δ · J" must come through CSS's per-glyph fallback to IBM Plex Sans — the old PNG's
  generator fell back without anyone noticing, and an SVG naming only one family would have
  rendered tofu; and neither family carries `⁻` (U+207B).
- **The `fastai` ceiling moved to `<2.9`, and the comment that guarded it named the wrong pair.**
  `pyproject.toml` carried `fastai>=2.7,<2.8` annotated *"fastai 2.8.x + fastcore 2.x drops
  `L.starmap` → `learner.load()` crashes"*. Measured against the wheels on 2026-08-10, the hazard
  runs the other way round. fastai **2.7.19** — the version that ceiling selected — is the one that
  calls it: `Optimizer.set_hypers` is `L(kwargs.items()).starmap(self.set_hyper)`
  (`optimizer.py:46`), and `Learner.load()` reaches it through `create_opt()` (`learner.py:425`).
  fastcore 2.2.10 contains no `starmap` at all. 2.7.19 survives only because it pins
  `fastcore<1.8` itself. fastai **2.8.8** replaced the call with `.map(star(...))`
  (`optimizer.py:47`) and requires `fastcore>=1.14.6` — so 2.8.x with fastcore 2.x is the pairing
  upstream intends, and the ceiling had been holding this project on the fragile side of the
  change. The bump is a move away from the defect, not toward it. The corrected reasoning now sits
  in all **four** places that quoted the old one: `pyproject.toml`, `.github/dependabot.yml`, the
  py3.13 note in `.github/workflows/ci.yml` (whose "zero slack" argument rested on 2.7.19's
  `torch<2.7`; 2.8.8 allows `torch<3`), and `README.md`'s *Supported versions* paragraph. That last
  one was missed on the first pass and this entry said "three" — the same
  fix-it-everywhere failure the entry itself is about, one file short.
- **`actions/checkout` v4 → v7** in the three failure-reporter jobs — the last `@v4` call sites,
  the other twelve having already moved. v7's breaking change affects only `pull_request_target`
  and `workflow_run`, and no workflow here uses either trigger.
- **`huggingface_hub` floor raised to `>=1.27.0`** in `deploy/requirements-demo.txt`, in two
  Dependabot steps this cycle: `>=0.20` → `>=1.26.1` (`b8a08ac`), then `>=1.26.1` → `>=1.27.0`
  (#69). Inert in practice either way, and that is the interesting part: CI installs the package
  unconstrained, so the floor constrains only the Space, and the resolver was already choosing
  1.27.0 before the floor named it.

  This entry recorded the first bump and not the second, so it went stale where the code moved —
  the same class of miss the fastai correction above is about, and the reason the release checklist
  probes `[Unreleased]` for a distinctive string per commit rather than reading it. Found that way,
  by a probe returning a single `1.27.0` hit that turned out to be this bullet's own prose.
- **A drift guard for the fastai specifier**, parametrized over both runtime manifests
  (`tests/test_deploy_manifest.py`). Confirmed RED on both before the fix and GREEN after, and
  mutation-tested: changing the packaged ceiling to `<2.99` turns both cases red, so the assertion
  compares rather than merely runs. This is the durable answer to the 2026-08-10 drift, where four
  surfaces quoted the old ceiling and three were corrected — a test does that job and vigilance
  demonstrably does not.

 `deploy/requirements-lock-linux64.txt` is `conda list --explicit`
  output — line 4 is the literal `@EXPLICIT`, and the body is conda package URLs, not requirement
  specifiers. Dependabot's pip ecosystem discovers anything matching `requirements*.txt` under the
  configured directory, parsed it, and died on
  `InstallationError: Invalid requirement: '@EXPLICIT'`. That aborts the whole `update_graph` job,
  so **no pip dependency graph has been submitted for three weeks** — a lane that is not a required
  check and therefore went red without blocking anything or telling anyone. Renamed to
  `deploy/conda-lock-linux64.txt`, which is both the fix and the honest name: the file has never
  been installable with pip, and the old name said it was. The three live references
  (`README.md`'s bit-exact install command, `environment.yml`'s header, a `pyproject.toml` comment)
  move with it; the two `CHANGELOG.md` mentions are history and stay as written. No CI job
  referenced the file, and `deploy/requirements-demo.txt` is genuine pip and untouched.
- **`docs/RELEASING.md` linked to a gitignored file**, so the link resolved on the maintainer's disk
  and 404'd for every actual reader, the docs site included. `docs/ZENODO_DEPOSIT.md` is ignored at
  `.gitignore:49` and has never been in the repository. It now points at the data deposit's Zenodo
  record instead. Found the first time `integrations.yml` ever executed: it was added on 2026-08-05
  with a Monday cron whose first firing was due 2026-08-10, so the lane that owns documentation
  links had never actually run, and a manual dispatch on 2026-08-09 caught this within two seconds.
  Worth stating plainly — the check was correct from the day it was written and still found nothing
  for four days, because *scheduled* is not the same as *run*.
- **The release cross-check read the newest release off list position, and that is the wrong clock.**
  `tests/test_integrations.py::_newest_published_release_tag` returned `published[0]["tag_name"]`,
  trusting GitHub to hand back `/releases` in the order Zenodo mints. GitHub sorts that endpoint by
  `created_at`; Zenodo archives in `published_at` order. The two already disagree on this
  repository — v1.0.0 carries `created_at 2026-07-17T08:12:10Z` against `published_at
  2026-07-14T20:01:05Z`, three days apart and in the opposite direction — and they agree at position
  0 today only by luck, which is what kept this latent. The case that separates them is a hotfix cut
  from an older commit and published after a newer minor: Zenodo's newest record would be the
  hotfix, GitHub would list the minor first, and the guard would compare the deposit against a tag
  Zenodo never archived, then fail blaming the relation. Now filtered, then sorted by `published_at`
  descending — in that order, because drafts carry `published_at: None`, which does not compare
  against a string. `test_newest_release_is_the_one_published_last` is a crafted-payload unit test
  in which list order and publish order disagree; it was confirmed red before the sort and green
  after, so it is a test that bites rather than one that merely passes.
- **The deposit's link to the paper is now guarded instead of remembered.** The `isSupplementTo`
  relation pointing a software record at the article was present on v0.1.0 and absent from every
  release since — **five for five** (v1.0.0, v1.1.0, v1.1.1, v1.2.0, v1.3.0), the last minted four
  days after a tool existed to fix it. The decisive evidence that this was never a diligence
  failure: v1.2.0 was published without the relation *even though v1.1.1 had already been
  hand-edited to carry it*, which rules out Zenodo seeding a new version from the previous one. A
  step performed correctly five times and lost five times is a missing automation. Writing it down
  did not help either, on the smaller sample available: `docs/RELEASING.md` dates from 2026-08-03,
  so only v1.2.0 and v1.3.0 were published while the instruction existed, and it was dropped on
  both. `integrations.yml` now also runs on
  `release: published`, and `tests/test_integrations.py` asserts that the newest software record
  relates the article. Two details carry the check. It **waits out Zenodo's asynchronous webhook**
  first, because a run that fires before minting resolves the concept DOI to the *previous* record,
  finds the relation there, and passes while the release that just went out carries nothing. And it
  **cross-checks the record's version against the newest published GitHub release**, so "Zenodo has
  not caught up" reports itself rather than hiding as a green tick — prereleases included, since
  Zenodo archives one like any other release. The weekly cron stays: it is the only thing that
  catches a relation undone later, or a release whose minting failed after the release-time run
  gave up waiting.
- **`scripts/zenodo_add_paper_doi.py`** — what to run when that guard fires, and the first version
  of this tool to live in the repository rather than on one machine, which is why the checklist
  could not previously name a command. It resolves the newest release from the concept DOI (no
  record id to keep current — the hardcoded one it replaces was obsolete within two releases),
  appends without replacing, is idempotent, and discards the draft if anything fails mid-flight so
  a record is never stranded in edit state. The credential comes from `--token-file` only: a
  `ZENODO_TOKEN` variable exists on the maintainer's machine, it is stale, and it 403s even on a
  read, so an environment fallback would swap a working token for a broken one and blame Zenodo —
  `tests/test_scripts.py` pins that omission, since it is a plausible future "fix". Editing
  metadata mints no new DOI, and restricted records stay restricted because the PUT re-sends the
  whole metadata object.

  Both halves share one `paper_relation_present`. The PowerShell original decided "already present"
  on the identifier alone, so a record relating the article under `references` would have read as
  correct to the fixer while a stricter guard kept failing it — a detect/fix pair that cannot
  converge. Every live record was already backfilled by the time this was written, so there is no
  longer a Zenodo record that *lacks* the relation to test against: the guard is proven by crafted
  payloads and mutation instead, which is the only reason it is more than decoration.
- **And now it repairs itself, so the guard above no longer ends in a human typing the fix.**
  Detecting a fault five times and then asking someone to run a command is not automation; it is the
  same manual step, moved. `integrations.yml` runs the relation check as its own step, and on
  failure runs `zenodo_add_paper_doi.py --confirm` with a `ZENODO_DEPOSIT_TOKEN` repository secret —
  then **re-checks**, because `--confirm` exiting 0 says only that the fixer's own read-back was
  happy, while the re-check re-answers the whole question including the version cross-check. If the
  re-check does not pass, a terminal step restores the job's red.

  The write is gated on **that one check**, never on the job: splitting it out of the broad `-m
  network` sweep is what stops a rate-limited badge or an unreachable weight mirror from reaching a
  `deposit:write` credential. The events are a positive allowlist rather than `!= 'pull_request'`,
  so a trigger added to `on:` later stays refused until someone names it. The cron is included
  deliberately — it is the only thing that can catch a relation *undone after* minting — but a
  repair that succeeds outside a release **files an issue anyway**, because something mutating a
  published archival record is worth understanding rather than silently correcting.

  The fixer gains `--expect-version`, and the release path passes the tag. Without it the repair
  could edit **the wrong record**: the relation check asserts the record's version against the
  newest published release *before* it looks at the relation, so its failure frequently means "the
  webhook has not minted yet" — and the wait step ahead of it deliberately gives up after six
  minutes. The fixer would then resolve the concept id to the *previous* release and unlock, PUT and
  republish a settled archival record that was never in question. The issue filer names that cause
  first now, because it is the likeliest one and the only one where nothing is actually wrong.

  Four failure modes were live in drafts of this wiring and are now each held shut by
  `tests/test_integrations_repair.py` against a named mutation. **`continue-on-error` on the detector
  silently disarms the issue filer** — `failure()` is False when every failing step is
  `continue-on-error`, so a relation that could *not* be repaired would have filed nothing, the
  delivery mechanism vanishing for exactly the fault it exists to report. **A misspelled node id
  would fire the repair**: `pytest` exits 4 on an unmatched selector, which reads as a failure, so a
  typo would write to a published record. **The re-check was the one step nothing checked** — point
  it at a test that passes anyway and every unrepaired deposit ends the job green; it is now
  addressed by `id`, because a guard that identifies the step *by its contents* stops seeing it at
  precisely the moment those contents change. And **the terminal red-restoring step could itself
  take `continue-on-error`**, running, exiting 1, and leaving the job green.

  Nineteen mutations were confirmed to turn the suite red — including two that a first round of
  nine had missed, and one that survived a fix and needed a second: `&&` binds tighter than `||` in
  GitHub expressions, so a single swapped operator absorbs the filer's relation clause into a
  conjunction with `failure()` and `cancelled()` while leaving every substring an assertion looked
  for exactly where it was.

  `tests/test_integrations_isolation.py` moves with it. Its `_workflow_pytest_argv` returned the
  **first** `run: pytest …` line in the workflow, which was complete while the job made one call and
  covered **one node of nine** once the job made three — the same defect class that module documents
  about itself. It now reads every invocation and unions what they collect.

### Changed
- **The last three README diagrams are vector: `input_contract`, `coupling_rule`, `benchmark`.**
  Same method as `pipeline` and `architecture` — measure the committed PNG, re-author from the
  `docs/BRAND.md` tokens, render through an `<img>` tag (the sandboxed mode GitHub uses, where a
  merely *referenced* font falls back silently), diff. Fidelity against the assets they replace:
  `input_contract` 96.6 % pixel-identical (mean 2.7/255), `coupling_rule` 94.9 % (4.5), `benchmark`
  94.8 % (3.1) — at or above the 94.0 % `pipeline` set. Six PNGs (632 KB) become six SVGs, and the
  light/dark pairs collapse to one geometry each.

  Three things the measurement caught that eyeballing would not have. The proton-class bars are
  blue → **orange** → teal, matching the BRAND.md marker cycle, not blue → teal → orange. The
  region-of-interest windows in `coupling_rule` are *filled* — lifting the window off its panel
  wash is the whole subject of the figure — and leaving them transparent quietly removed the
  distinction. And neither figure's spectrum is a continuous trace: each multiplet is an
  independent 86 px segment returning to baseline, with bare ground between, which is also the
  more honest reading, since what these figures argue about is individual multiplets.

  `benchmark` needed no charting library: it is three stat cards and three progress bars over
  `#eef2f7` tracks. Its display numerals are tracked in at −2, because matching the original on cap
  height alone left them 7 % too wide and matching on width alone left them too short; and its
  percent signs are IBM Plex rather than Space Grotesk, whose `%` is both taller and narrower than
  its own digits, so one face cannot hold both to the same cap height.
- **The architecture diagram is vector too, and its text colour was failing WCAG AA.** It painted
  the eyebrow and secondary labels in `#74808f` — the token `docs/BRAND.md` explicitly *retired* for
  measuring 4.01:1 on white, under the 4.5:1 that applies to exactly the small labels it was defined
  for. BRAND.md replaced it with `#666f7d` (5.08:1), and the repo enforces the rule with axe-core —
  but **axe scans the GUI, not PNGs**, so every figure kept the retired colour and nothing noticed.
  Measured across the set: `architecture` 1424 px, `benchmark` 5540, `coupling_rule` 1355,
  `input_contract` 1120, `banner` 457; `pipeline` was already clean, which is why converting it
  first did not surface this. Re-authoring from the current tokens fixes the contrast as a side
  effect. The figure also carried 82 px of empty canvas below its content against 52 above, so its
  viewBox is trimmed to 1800×678; content coordinates are unchanged. IBM Plex Mono joins the
  vendored set for the monospace runs, and faces are now embedded per diagram — adding mono to the
  shared list had pushed `pipeline.svg` from 46.5 KB to 57.2 KB carrying a font it never uses.
- **The pipeline diagram is now vector (`docs/img/pipeline{,-dark}.svg`), and the light/dark pair
  is generated from one geometry.** The PNGs it replaces were not below the repo's own 2× floor —
  every README figure passed `tests/test_readme_figures.py` — they read as soft because 2× *is* the
  floor and displays kept getting denser. Chasing that with a higher `MIN_SCALE` trades bytes for a
  moving target; vector removes the axis. Re-authored from the `docs/BRAND.md` tokens rather than
  upscaled, because upscaling flat vector art stays soft: a colour census of the old PNG returned
  the brand palette exactly (`#f1f5fa` panel, `#1f3a5f` navy, `#d5dfeb` border, `#7d92b0` latent,
  the blue/orange/teal tricolor), confirming they had been generated from that same table. Geometry
  was measured off the committed asset, not eyeballed; the result renders **94.0 % pixel-identical**
  to it (mean absolute difference 2.54/255, the remainder being antialiasing). 46 KB replaces 86 KB.
- **A light/dark geometry drift is fixed, and it was invisible.** `pipeline.png` was 1820×388 while
  `pipeline-dark.png` was 1720×370 — a *different aspect ratio*. `<picture>` sizes the block from
  the `<img>` and paints whichever source matches the colour scheme into that same box, so the dark
  twin was being stretched, and only dark-mode readers ever saw it. Generating both from one
  geometry makes the class of bug impossible;
  `test_a_light_figure_and_its_dark_twin_share_one_geometry` now also asserts it.
- `_api` in `scripts/zenodo_add_paper_doi.py` now declares `-> Any`. Deliberately `Any` and not
  `dict | list | None`: the function is a generic JSON round trip that never validates the parsed
  shape, so a narrower annotation would claim something it does not enforce. This file is outside
  the mypy gate (`pyproject.toml [tool.mypy]` covers the pure-NumPy half only), so this is
  readability, not a type-check fix.

### Fixed
- **Three near-white values in the dark banner were copied instead of mapped, and only dark-mode
  readers ever saw the result.** The hexagon that stands for the unknown structure was filled
  `#eff2f9` in light and `#eef2f7` in dark — the same colour, invisible on a white card and a solid
  bright blob covering 36 % of that region on `#1b2130`. The right card's divider went `#f3f3f3` →
  `#eef1f6` and the left card's dashed rule `#d6dbe1` → `#d3dce6`: a whisper on white, a glaring
  rule on dark. All three are now the existing extracted roles (`panel`, `rule`, `border`), so the
  mapping cannot go missing again. Same bug class as the `navy` fill regression fixed above.

  The panel shadow was the fourth: one blue-grey value for both themes paints a *glow* around every
  card on a dark ground, which is the opposite of the depth cue it exists for. `shadowInk` now flips
  with the palette, and `docs/BRAND.md` records why a shadow token cannot be theme-independent.
- **`docs/banner.png` and `banner-dark.png` were 2560×1283 and 2560×1280, so `<picture>` stretched
  the dark twin.** The aspect-ratio guard cleared it by 0.0003 against a 0.005 tolerance — the test
  passed for four days while the defect it exists to catch was live. Both are now one geometry with
  two palettes, which makes the drift impossible rather than merely absent; the guard's docstring no
  longer describes the banner pair as currently drifted.
- **`docs/img/demo.gif` was pinned at exactly 2.00× by a comment that was wrong about its own
  code.** `scripts/capture_gui_media.py` stated that "a GIF frame is stored at the viewport's own
  pixel size — `device_scale_factor` does not apply — so the 2× has to come from a physically larger
  viewport", and the GIF branch accordingly never passed one. It applies: measured, a 344×256
  viewport at `device_scale_factor=1.5` screenshots to 516×384, and Pillow writes that size straight
  into the assembled GIF. The comment was describing its own omission.

  The distinction matters, because the workaround the comment implied is the worse one. Enlarging
  the viewport **re-lays out** the app — wider panes, different wrapping — so the demo would be
  recomposed rather than sharpened. Scaling the backing store keeps the framing identical and adds
  only detail. `1720 × 1.5 = 2580`, exactly 3× the 860 the README declares; the GIF is now
  2580×1920 with the same composition, 697 KB against 377 KB for 2.25× the pixels.

  Guarded by a test written first and confirmed red. The 3× floor is scoped to `gui.png` and
  `demo.gif` rather than raised globally: they are the only README rasters this script can
  regenerate on demand. Raising `MIN_SCALE` itself would also fail `example_prediction.png`,
  `example_prediction_vanillin.png` and `vanillin_spin_systems.png` — all three sitting at 2.00×,
  and all three with no generator in the tree, since `scripts/gen_molecule_figure.py` was removed in
  `2827cdb`. Re-plotting those is separate work and is **not** done here.
- **`docs/img/input_contract.png`'s caption was truncated, live on the front page.** It rendered
  "ependent — 80–600 MHz all map to 1200 Hz (MolDeTr works in Hz)" — the leading "Field-ind" simply
  absent from the committed asset, while the README's own alt text beside it said
  "field-independent". Restored in full when the figure was re-authored as vector.
- **The dark figure variants shipped in the previous entry had six wrong colour tokens, and no
  ground at all.** `docs/BRAND.md` § Dark-figure palette names five roles; rendering these figures
  needs twenty-six, and the gap had been filled by guessing. Worst of them: `navy` was mapped to
  `#e8eef6`, which is right for the *title text* and badly wrong for a *filled box* — dark-mode
  readers got a near-white panel with dark text where the original had a blue panel with light
  text. `panel`, `connector`, `arrow`, `onSolid` and `warnBg` were also off. Separately, the SVGs
  painted no background, so where the PNGs were fully opaque `#1b2130` the figures took GitHub's
  own `#0d1117` instead.

  The fix is a measurement rather than a better guess. `input_contract`, `coupling_rule` and
  `benchmark` each shipped light and dark PNGs of *identical dimensions*, which makes the pair a
  pixel-for-pixel colour map: mask the light image by a token, take the modal colour under that
  mask in the dark image. Every token came back at 100 % agreement except the two that legitimately
  split — `navy` (fill `#31517d` vs display text `#e2e9f4`, now separate tokens) and `card` (the
  region-of-interest window interiors go *below* the ground in dark, `#10161f`, not above it).
  The extracted palette is recorded in BRAND.md. Dark now matches its reference as closely as light
  does: `benchmark` 95.0 % pixel-identical, `coupling_rule` 94.9 %, `input_contract` 96.6 %.
- **`docs/img/architecture.svg` painted 11 % of its canvas the wrong grey and set its title 19 % too
  small.** Its wide right-hand panel is `figure-page` `#f8fafd`, not `panel` `#f1f5fa`; its title is
  the same 39.4 px display size every other figure uses, not 33; its hairlines are 3 px, not 1.5;
  and its four connector arrows were each ~10 px short. Measured against the PNG it replaced it had
  been 82.6 % pixel-identical against `pipeline`'s 94.0 %, which is what prompted the check. Now
  93.5 %. The masthead is a shared helper, so the title size cannot drift per figure again.
- **A browser-tier race that turned `browser e2e (firefox)` red on a docs-only commit.**
  `test_threshold_at_maximum_reports_no_multiplets` was the only test in
  `tests/e2e/test_browser_journeys.py` that did not settle after selecting an example — every other
  path goes through `_detect_with_example`, which waits for `#md-check` to read "Input check" first.
  Selecting an example populates the Detect tab asynchronously, so `fill("1")` on the threshold
  raced that population; when the example landed second it restored the default threshold,
  detection found multiplets, and the empty state never rendered. Firefox is simply where the
  ordering lost. The settle is non-vacuous — swapping the expected text for a marker that never
  appears turns the test red. What is *not* claimed: that this eliminates the CI failure. The race
  does not reproduce locally, so the local green proves nothing; the argument is causal, not
  empirical.
- **`test_every_readme_figure_is_at_least_2x_its_rendered_width` silently exempted vector figures.**
  It skips whenever `_png_or_gif_size` returns `None`, which is every non-raster file — so swapping
  a PNG for an SVG did not *satisfy* the resolution guard, it *removed* that figure from it, and the
  suite stayed green either way. An empty file, a truncated one, or an HTML error page saved as
  `.svg` would all have passed. `test_every_vector_figure_really_is_scalable` now grants the
  exemption positively: the bytes must carry an `<svg>` root with a genuine four-number `viewBox`,
  which is the thing that actually makes a figure scale. Both new tests were mutation-tested — a
  stripped `viewBox`, a twin given a different aspect ratio, and a zero-byte file each turn them red.
- **Both runtime manifests admitted a fastai the package excludes.** `deploy/requirements-demo.txt`
  and `environment.yml` each declared a bare `fastai>=2.7` — no ceiling — while `pyproject.toml`
  caps it at `<2.9` deliberately. The demo manifest is what the Colab demo installs and
  `environment.yml` is the documented way to create the environment, so both would have resolved a
  fastai 2.9+ on a machine the maintainer never sees. Structurally the identical defect
  `test_demo_manifest_declares_the_same_gradio_requirement_as_the_app_extra` was written to catch on
  that same file for gradio; it simply was not asserted for the other pinned dependency.
- **Dependabot's fastai ignore rule could not see the change it was written to block.**
  `update-types` classifies a *version* change, so it does not fire on a range **widening** — which
  is exactly how `<2.8` -> `<2.9` arrived unreviewed on 2026-08-10 despite an explicit
  `version-update:semver-minor` ignore. Both entries now carry `versions:` as well, which is matched
  against the candidate version itself. `torch` additionally gains the semver-minor ignore it never
  had: the asymmetry with fastai had no stated reason, and no CI lane can judge either bump. The
  cost is recorded in the config rather than hidden — this also suppresses a torch security bump
  that arrives as a minor.

### Tests
- **The webkit plot diagnostic now carries network-level evidence, and the probe proves it can say
  "yes".** #51 still does not reproduce — six local runs of the exact CI command, three idle
  (37.7 / 22.0 / 22.0 s) and three under six-way CPU load (25.1 / 26.0 / 29.1 s), the load chosen
  because the ResizeObserver drop at ~1.9 s is a main-thread-pressure signature. All six passed. So
  this changes the **failure report**, not the app.

  `plotlyLoaded: false` says the library is absent without saying why. Gradio's Plot component
  lazy-imports `PlotlyPlot-*.js` with no `.catch()` and no retry, memoises only on success, and
  renders the `Empty` placeholder on failure — a non-zero box with non-zero child count. So neither
  the flag nor the container geometry separates *never fetched* from *fetched and rejected* from
  *arrived and failed to evaluate*. Resource timing does, and occurrence #3 will now report request
  count, bytes and duration.

  **Recorded because the wrong version nearly shipped.** The change was first written on the premise
  that `plotlyLoaded` was *vacuous*: grepping the gradio bundle showed it assigning
  `window.PlotlyGeoAssets` and `window.PlotlyLocales` but never `window.Plotly`, which read as proof
  the field always reports false — and therefore that #51's close condition would misdiagnose its
  own next occurrence. Measured on a healthy webkit run instead: `legacyProbe_windowPlotly: True`.
  `window.Plotly` **is** defined once the chunk evaluates. Reading a bundle is not measuring it, and
  the field was left exactly as it was. `_assert_diagnostic_is_not_vacuous()` now makes that mistake
  unable to recur silently: it asserts the probe reports the healthy case *on the same code path the
  failure report uses*, because a diagnostic that cannot say "yes" when the answer is yes cannot be
  trusted when it says "no".

  No settle was added and no timeout raised. With nothing reproducing, either would be a speculative
  change that makes the next green lane unreadable — which is the argument #51 itself makes.

### Notes
- **There is no `.zenodo.json`, and that was decided rather than overlooked.** The obvious way to
  stop the paper relation going missing at every mint is a metadata file in the repository, which
  Zenodo reads on each release. It was investigated and **rejected**: it would duplicate metadata
  that `CITATION.cff` already owns authoritatively, and a second file that silently wins would make
  the working one look broken. Evidence gathered against real records, including a repository whose
  deposit permanently carries a link pointing at the wrong tag inside an immutable record.

  The reasoning is in `docs/RELEASING.md`, with the caveat stated rather than buried: the comparison
  group's records span 2017–2021 while the control is current, and no recent counter-example could
  be found to close that gap. Recorded here because a rejected alternative that leaves no trace gets
  re-proposed, and the next person to notice the relation problem will reach for exactly this.

- **No CI lane exercises `learner.load()`, in any configuration.** Its only callers are
  `scripts/evaluate_synthetic.py:917` and `scripts/train.py:39`. The unit suite is weight-free; the
  nightly `-m model` lane runs `scripts/predict.py` and `scripts/evaluate_experimental.py` through
  `tests/test_scripts_local.py` and never invokes `evaluate_synthetic.py`; `train.py` is frozen.
  So the fastai question above could not have been decided by waiting for a lane to go red or
  green — a green run installing fastai 2.8.8 proves imports work and nothing more. It was decided
  by reading the two wheels. Recorded because the same blind spot will apply to the next `fastai`
  or `torch` decision.

## [1.3.0] - 2026-08-09

### Added
- **A second, independent spin system in the Simulate tab.** The simulator could always do this —
  `simulate_systems` splits the coupling matrix into disconnected blocks, simulates each on a
  per-proton scale and sums them under one global peak rescale — but the only way to reach it was to
  know that convention and hand-assemble a block-diagonal grid cell by cell, because picking a preset
  *replaces* the whole matrix. An optional **Second spin system** panel now gives that second system
  its own preset dropdown, spin-count slider, matrix and line-width table, so the maintainer's own
  example (`AB` + `AA'BB'`) is two dropdowns rather than a 6×6 grid filled by hand. It is collapsed
  and switched **off** by default, so a simulation that ignores it is bit-identical to before —
  including over the wire, where `gradio_client` fills the three new trailing arguments from the
  components' own values. One behaviour does change even with the box off: touching *any*
  second-system control clears the cached spectrum, so the distortion sliders ask for a fresh
  **Simulate & Predict** rather than re-distorting a spectrum the panels no longer describe. That is
  the same invalidation the first panel's grids have always done, and it is the safe direction —
  the alternative is a plot and table labelled with a spin system that is no longer on screen.
  The physics is untouched: the two grids are laid out block-diagonally and handed to the same single
  `simulate_systems` call, which is why `test_simulate_additivity` and `test_simulate_blocks` already
  cover the result and needed no changes. One consequence worth naming — `MAX_MATRIX_SPINS = 8`
  bounds *an editor*, not the spectrum, so `ethyl` + `AA'BB'C` (10 spins) is now reachable and
  legal, the real limit being `MAX_BLOCK_SPINS = 10` per coupled block.

### Changed
- **The Simulate tab grades a match instead of calling it right or wrong, and now shows the
  predicted coupling.** `status` was `dd_hz <= 2.0 and dh == 0`, which collapsed "0.3 Hz out" and
  "40 Hz out" into one `~ off`, and forced `~ off` on a proton-count mismatch *at zero shift error* —
  hiding a perfect δ behind an unrelated defect. Shift now grades `✓ excellent` · `✓ good` · `✓ ok` ·
  `~ fair` · `✗ off` at ≤1 / ≤2 / ≤4 / ≤10 Hz, with the proton count reported beside it in `ΔH`
  rather than folded into the verdict. Couplings get a hybrid tolerance, `max(0.5 Hz, 0.10 × J)`,
  because one fixed number cannot serve both a 2 Hz meta coupling and a 130 Hz ¹³C satellite: the
  same 6.5 Hz error is `✓ excellent` on the satellite and `✗ off` on the meta coupling. Two new
  columns, `pred J (Hz)` and `ΔJ (Hz)`, close a gap where the table showed `GT J (Hz)` with no
  predicted counterpart to compare it against — the CLI twin (`scripts/simulate_and_predict.py`) has
  had them all along. The three coincidentally-equal `tol_hz = 2.0` literals across `app.py` and
  `app_ui/plotting.py` are replaced by one `app_ui/grading.py`. The *figure* deliberately keeps the
  conjunctive rule: a green connector reads as "this detection is good", which a right-δ/wrong-H
  detection is not, so only the table decouples.

### Fixed
- **The spin-matrix editor mislabelled every column past its seed preset's width.** `headers` and
  `datatype` are fixed when the component is built and no handler returns `gr.update`, so a grid
  seeded from a 5-spin preset kept five labels forever: resizing to 8 spins rendered the surplus
  columns as positional indices (`… | E | 6 | 7 | 8`) rather than `F G H`. Latent since the matrix
  editor landed, and immediately visible in the new second panel, which seeds from a 2-spin preset —
  choosing `AA'BB'` there showed `spin | A | B | 4 | 5`. Both grids now size their headers to
  `MAX_MATRIX_SPINS`, which costs nothing at render time because Gradio draws as many columns as the
  *data* has and consults `headers` only for their labels. Found by looking at a screenshot: the
  unit, browser and axe-a11y tiers were all green, because none of them asserted on column labels.
- **A refused checkpoint now explains itself instead of showing a bare "Error" toast.** The trust
  gate under *Security* below made `load_checkpoint` raise `RuntimeError`, but `app.py::_get_model()`
  was called inline inside `run(...)` at both call sites with nothing catching it — while every other
  failure in `predict` and `_detect_stage` returns a status string. Gradio therefore showed a bare
  "Error", and the refusal text is the only place `MOLDETR_ALLOW_UNTRUSTED_CHECKPOINT` is named: the
  one piece of information a user needs in order to run weights they trained themselves was exactly
  the piece that never reached the screen, so the security fix had broken the documented own-weights
  workflow. `_get_model()` is hoisted out of the nested call at both sites and returns through the
  existing `(None, None, message)` channel. The message is fenced rather than interpolated into a
  sentence, because the gate's text is multi-line and carries both MD5s, and markdown collapses those
  lines into an unreadable run precisely where the user has to compare two hex digests.
- **The simulator's ppm window is derived from the field instead of declared beside it.** The
  checkpoint expects 6144 points across a 1200 Hz window — 5.12 points/Hz — and the simulator is
  parameterised in ppm, so that resolution held only while
  `(LEFT_PPM - RIGHT_PPM) * BASE_FREQ_MHZ == 1200`, with all three declared independently. At the
  shipped 80 MHz over a 15 → 0 ppm window it holds exactly, which is why nothing had gone wrong. Set
  `BASE_FREQ_MHZ` to 600 and leave the ppm bounds alone, though, and the window becomes 9000 Hz at
  0.68 points/Hz — an eighth of the trained resolution, with nothing raised anywhere. The detector
  still returns numbers and they are confidently wrong: not an error, an answer that looks like every
  other answer. `LEFT_PPM`/`RIGHT_PPM` now come from `ppm_window(base_freq_mhz)`, so the invariant is
  unrepresentable rather than merely documented. At 80 MHz the derivation yields exactly (15.0, 0.0)
  — byte-for-byte the previous constants, so no behaviour changes on the frozen-checkpoint path.
- **Two README figures rendered below the 2× device-pixel floor.** Nine of the eleven local figures
  are pinned at ≥2.00× their displayed width via `<img … width="N">`; `docs/img/gui.png` (1425×1182,
  ~1.4×) and `docs/img/demo.gif` (960×867, ~1.0×) were the only two written as Markdown
  `![…](…)`, which cannot carry a width at all. Both are regenerated by
  `scripts/capture_gui_media.py`, which drives the real app through the same `app.launch_app` entry
  point the browser tests serve — so the scale is a parameter rather than a property of whoever took
  the screenshot, and the figures show real checkpoint output rather than the stubbed model's.
  `gui.png` is now 2850×2364 (3.31×) and `demo.gif` 1720×1280 at 2.00× — and *smaller* than before
  (377 KB against 465 KB), because it holds five key states rather than approximating motion. It
  stays a GIF because GitHub strips `<video>` from rendered Markdown for both repo-relative and
  `raw` URLs, taking any nested `<img>` fallback with it. `tests/test_readme_figures.py` holds the
  floor.
- **The DOI badge on the README front page renders again.** It was served from
  `zenodo.org/badge/1289888357.svg`, and GitHub does not load README images in the browser — it
  fetches them server-side through its shared `camo` proxy, so Zenodo saw the whole of GitHub as a
  single client against an `x-ratelimit-limit: 120` per-IP-per-minute cap, on a response Zenodo
  marks `cache-control: no-cache` and camo therefore cannot cache. Measured: 4 of 5 fetches through
  camo returned `502 Invalid upstream response (429)`, while all nine `img.shields.io` badges on the
  same page returned `200`. The badge is now a CDN-cached shields.io badge (`max-age=432000`) pinned
  to the **concept** DOI `10.5281/zenodo.21214876`. That settles a second inconsistency in the same
  line: the old `latestdoi` form named the newest *version* DOI, while `docs/RELEASING.md` requires
  citation surfaces to pin the concept DOI and the README's own Availability section already did.
  Pinning the static `zenodo.org/badge/DOI/….svg` form was rejected — measured, it carries the same
  `no-cache` header and the same origin, so it stays flaky. Zenodo's release webhook is untouched
  and releases still mint DOIs; `tests/test_readme_badges.py` now guards both rules.

### Security
- **The `weights_only=False` fallback is gated on the checkpoint's identity.** `.github/SECURITY.md`
  stated that `inference.py` loads with `weights_only=True` first and only falls back to
  `weights_only=False` for the fastai-format checkpoint. The first half was true; the second was not.
  `load_checkpoint` wrapped the safe load in a bare `except Exception` and retried unsafely, and torch
  raises `pickle.UnpicklingError` whenever `weights_only=True` refuses a non-allowlisted global —
  exactly what a hostile checkpoint triggers. **The safe loader's refusal was therefore what unlocked
  the unsafe load.** Catching a narrower exception does not fix this: the published fastai checkpoint
  carries optimizer state and fails the safe load with the *same* `UnpicklingError` a malicious file
  does, so exception type cannot separate them and the decision has to be made on the file's identity.
  The fallback is now gated on the checkpoint's MD5. Measured on a file that fails the safe load,
  `weights_only` calls go from `[True, False]` to `[True]` plus a refusal.
- **The checkpoint's identity is checked before the blanket opt-in, not after.**
  `_require_trusted_checkpoint` consulted `MOLDETR_ALLOW_UNTRUSTED_CHECKPOINT` before computing the
  digest, so setting it once — the documented way to run weights you trained yourself — stopped the
  *published* checkpoint being identified for the rest of the process. Every later load in that
  process took the escape hatch instead of the trust anchor and warned that it was "executing
  arbitrary code from the file" about a file whose digest the gate could have recognised; a warning
  that fires on the known-good checkpoint is a warning users learn to skip. Hashing first restores the
  intended precedence: identity wins, and the opt-in is what it was documented to be — a fallback for
  files the anchor does not recognise. The untrusted path still warns, and still loads. The cost is
  one streaming MD5 on the opt-in path that used to skip it: seconds on a 974 MB file, once per load,
  and only on the branch where the safe loader already refused.

### Tests
The recurring defect this cycle was a guard that reports green while performing none of its work.
Three were found, every one of them by reading a log rather than by anything failing:

- **The dependency audit had never audited anything.** `security.yml` ran `pip-audit --strict`, and
  `--strict` promotes "could not be audited" to a fatal error — which this project triggers on every
  run by construction, because it installs itself with `pip install -e` and its own distribution can
  never resolve on PyPI. The one run the lane had ever had died 1.7 s in and printed no advisory
  table, while `continue-on-error: true` reported the job green. `--skip-editable` does *not* rescue
  it (that yields a `SkippedDependency`, which `--strict` also fatals on); dropping `--strict` does.
  The first real audit reports 45 advisories across `torch`, `pillow` and `setuptools`, all with
  fixes available. Still deliberately report-only — the noise floor now has one reading, not none.
- **The rot watcher would never have run a single check.** `integrations.yml` installed pytest alone,
  reasoning that `tests/test_integrations.py` imports only the standard library — true of that file,
  wrong about the run. pytest loads `tests/conftest.py` before collecting anything under `tests/`, and
  that conftest imported numpy and torch at module scope, so collection died before a single check
  ran, and the job's own failure handler then filed a `ModuleNotFoundError` issue that reads as a
  broken dependency rather than as a job that never worked. A watcher built to prevent hollow-green
  that is itself hollow-green is worse than absent, because its noise trains the maintainer to ignore
  it. Caught before it ever fired: the lane had been added the day before and its cron had not run.
- **The nightly went green while the two tests it exists to run skipped.** Its first dispatch reported
  `11 passed, 8 skipped`, and the workflow's own anti-hollow-green guard passed anyway — the failure
  this whole effort is about, occurring inside the machinery built to prevent it. Three defects, none
  visible from the tick. The clearest: `experimental_rois.zip` nests everything under
  `experimental_rois/`, so a plain extract left the arrays one directory below `MOLDETR_ROI_NPZ_DIR`,
  while the reassuring `roi count: 13` came from a recursive `find` that counted files no consumer
  could see. Now `unzip -j` to flatten and `-maxdepth 1` to count, failing below 13.
- **The declared markers and classifiers now describe reality.** Every lane selected
  `-m "not e2e and not browser and not network"`, which reads as three deliberate exclusions.
  `network` was applied to no test, so the clause excluded the empty set; `slow` and `data` were
  likewise declared and never used. pytest does not warn about a declared-but-unused marker, and
  `-m "not <unknown>"` is not an error — an unknown name matches nothing and the lane goes green, so
  the defect has no symptom. Measured proof it was inert: the default lane deselected 35 tests both
  before and after removing the clause, identically. The `network` marker later returned, this time
  with tests behind it (below).
- **Coverage and formatting are gated, both scoped by measurement rather than aspiration.**
  pytest-cov was a dev dependency with the command sitting in a comment, and only `ruff check` ran,
  never `ruff format --check`. Measured before adding rather than after: 24 files would have been
  reformatted, so the naive step would have been red on arrival — and 18 of them are the frozen
  training stack, the same set the coverage run finds at 0–45 %. Two independent measurements landing
  on one boundary. The exclude list widens to cover that stack and the remaining 6, all test files,
  are reformatted: 24 → 6 → 0.
- **The artifact a user installs is now tested, from outside the repository.** Every job installed
  with `pip install -e .`, so nothing had ever touched the wheel a user actually gets — and an
  editable install cannot detect a missing `py.typed`, a dropped package-data glob, an unregistered
  console script, or a licence file that never reaches `dist-info`, because the source tree supplies
  all of them regardless. The job builds, runs `twine check --strict`, installs the wheel into a clean
  venv and asserts from outside the tree. That `cd` is load-bearing, and the first assertion is that
  `moldetr.__file__` resolves under `site-packages`, because the alternative passes against an empty
  wheel.
- **The real-checkpoint tests run nightly.** The thirteen `model`-marked tests had never run anywhere
  but a maintainer's laptop, and they are not thin: `tests/test_model_contract.py` carries a vanillin
  oracle captured from a live decode against checkpoint md5 `faf842d1a1d8beae67e0544e28f226b5`,
  asserting δ and J to tolerance. So this is not a new reproduction check — one already existed and is
  good. It is the lane that executes it, which is why the change is one workflow file and no new
  tests.
- **The external references nothing was watching are now watched.** This closes the defect that
  started the overhaul: the README's DOI badge began rendering as `502 Invalid upstream response
  (429)` and a *user* reported it, because every check in `ci.yml` runs against the repository's own
  contents. Re-adding the `network` marker required three things to move together, and all three are
  here — the declaration, the tests in `tests/test_integrations.py`, and `and not network` restored to
  all three `ci.yml` selectors, without which the fast lane would start making internet calls on every
  push. Confirmed by the deselect count: 35 → 43.
- **A failing lane now tells someone.** `main` went red on 2026-08-08, stayed red all day, and three
  PRs were opened on top of it; it was found by looking. Nothing here was going to say so —
  `nightly.yml` and `security.yml` had no failure-reporting step at all, and `ci.yml`'s two
  `if: failure()` steps only upload artifacts. `.github/actions/report-failure` files a deduplicated
  issue or comments on the open one, and is wired into all three silent lanes: one implementation
  rather than three copies, because three copies drift and only one of them ever gets tested.
- **The webkit lane: one real race removed, and the remaining failure now reports what it measured.**
  `browser e2e (webkit)` is the only CI job that has ever needed a re-run, and
  `test_moving_a_distortion_slider_does_not_re_simulate` accounted for two of the three. The gesture
  had a genuine race: `page.mouse` is viewport-absolute and performs no actionability check, so the
  press landed at coordinates captured by an earlier `bounding_box()`, and Gradio re-measures its
  layout on every ResizeObserver fire — a press landing off the input emits no `.release` at all.
  `hover()` re-resolves the locator and waits for it to stop moving before the pointer lands. The
  other failure, `test_spectrum_plot_zooms_and_resets`, is deliberately **not** fixed: its only
  evidence was "Locator expected to be visible", which cannot distinguish Plotly drawing late from
  Plotly never running. The retained traces now answer that, identically across two runs —
  `js-plotly-plot`, `plotly` and `main-svg` appear in none of the 15 DOM snapshots across the full
  30 s while `#md-plot` is present throughout, and a `ResizeObserver loop completed with undelivered
  notifications` pageError fires ~1.9 s in. Reproducible rather than coincidence, and tracked as an
  open issue rather than patched speculatively.
- **Dependabot is enabled, configured against alert fatigue rather than missed updates.** This tree is
  torch-sized and the code is frozen at a paper release, so ungrouped weekly PRs would produce a
  stream a maintainer learns to close unread — strictly worse than not enabling it. Two pip groups
  split by what a failure would mean: dev-tooling breaks loudly and locally in CI so it can move
  together, while runtime can change model behaviour so it gets its own PR and its own nightly result.
  Verified the patterns partition the tree with nothing left over: 9 dev-tooling, 15 runtime, 0
  unclassified. `torch` and `fastai` major/minor bumps are ignored. The first grouped run bumped six
  actions.

## [1.2.0] - 2026-08-05

### Changed
- **The `gradio` floor is now `>=6.21,<7`, up from `>=6.0`** (#26). Gradio's icon-only tab-overflow
  button shipped with no accessible name until gradio-app/gradio#13639, which landed in 6.21.0 and
  which axe reports as a critical `button-name` violation. Installs that resolve gradio
  unconstrained have picked the fix up incidentally since 2026-07-29; this makes it a requirement.
  **If you pinned gradio below 6.21, `pip install -e ".[app]"` will now ask to upgrade it.**
- **The repository root is five entries lighter.** `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md` and
  `SECURITY.md` moved into `.github/`, which GitHub resolves for the Security tab, the contributing
  link on new issues and the Community Standards checklist exactly as it does the root;
  `design/BRAND.md` moved to `docs/BRAND.md`; and the 40 KB `requirements-lock-linux64.txt` moved
  to `deploy/`. Nothing that is resolved *by path* was touched: `LICENSE` and `CITATION.cff` stay
  at the root because the licence detector and the citation widget read the root only, and
  `THIRD_PARTY.md` stays because `pyproject.toml` declares it in `license-files` and it ships
  inside the wheel.
- **The demo dependency manifest is named for what actually installs it.**
  `deploy/hf_space/requirements.txt` → `deploy/requirements-demo.txt`. There is no Hugging Face
  Space — a Gradio Space requires an HF PRO account — so the file's only live consumer is the Colab
  demo notebook, which `pip install -r`s it directly. The old name read as dead deployment
  scaffolding, which is plausibly why three commits raised the gradio floor without anyone
  revisiting it. `deploy/hf_space/README.md` stays where it is: it carries the Space front-matter
  and must be copied as `README.md` if a Space is ever created.

### Removed
- **The `design/` handoff scaffolding.** `HANDOFF_README.md`, `INTEGRATE.md`, `PORTING.md` and
  `SYNC.md` described a GUI migration that shipped in `e816d64`. Nothing in the code, CI or README
  referenced them, and their instructions had gone stale: they still routed `theme.py` and
  `plotting.py` to the repository root, where neither has lived since that migration, and copied
  them from a `handoff/` directory that is not part of this repository. `design/BRAND.md` — the one
  file with a consumer — survives as `docs/BRAND.md`.

### Fixed
- **The brand contract can no longer skip itself.** `tests/test_brand_contract.py` guarded its two
  `BRAND.md`↔code tests with `skipif(not BRAND_MD.exists())`, whose reason string claimed the file
  was gitignored. It is committed, so the guard never fired — but had the file ever gone missing,
  those two tests would have skipped and the suite would have reported green while enforcing
  nothing. The guard is gone: a missing `docs/BRAND.md` now fails them (verified by removing it —
  2 failed, not 2 skipped).
- **`validate_spectrum` is annotated, so `py.typed` no longer over-promises** (#25). The function is
  public and the package ships a `py.typed` marker, but neither its argument nor its return carried
  an annotation — so every typed downstream consumer silently received `Any` while the marker
  advertised otherwise. Verified against the declared dependency floor (Python 3.10 / numpy 2.2.6)
  as well as 3.12 / numpy 2.5.1, because checking only the newest numpy is what previously shipped
  a `py.typed` contract that was wrong for this package's own `numpy>=1.23`.
- **The demo manifest no longer sits below the packaged gradio floor.** It declared
  `gradio>=6.0,<7` — 21 minor versions under `pyproject.toml`'s `>=6.21` — and
  `deploy/hf_space/README.md` pinned `sdk_version: 6.20.0`, the exact version carrying the critical
  `button-name` violation. Colab installs resolved the newest 6.x and so avoided the defect by
  luck, which is precisely the accident that raising the floor was meant to stop relying on.
- **Two `TODO` comments that misdescribed working code.** `moldetr/matcher/matcher.py` carried
  `# TODO: Implement the GIoU cost` directly above a `giou_cost()` that is implemented, called by
  the matcher and weighted through `giou_cost_weighting` — a reader auditing the paper's loss
  function would have concluded the term was never written. `moldetr/learner/multi_multiplet_learner.py`
  labelled `single_parameter_loss_partial` "just temporary for debugging" although it feeds
  `single_parameter_loss_metric` on the live metric path. Ten commented-out `print(` lines were
  removed alongside them. No behaviour change.

### Tests
- **The declared gradio floor is now asserted, not just installed** (#27 and follow-up). A
  `gradio-floor` CI job pins `gradio==6.21.0` in the same resolution pass as the extras and runs the
  unit, e2e and chromium-a11y tiers against it. Alongside it,
  `test_tab_overflow_control_has_an_accessible_name` forces the tab strip to overflow and asserts
  the control has an accessible name — the defect the floor exists to prevent, which no previous
  scan could see because the control stays `display:none` until the tabs genuinely do not fit.
- **The three gradio declarations are now held in step by a test** (`tests/test_deploy_manifest.py`).
  It parses the floor out of `pyproject.toml`'s `app` extra, then asserts that
  `deploy/requirements-demo.txt` declares the identical specifier — ceiling included, so a dropped
  `<7` fails too — that `deploy/hf_space/README.md`'s `sdk_version` is at or above it, and that the
  manifest names every distribution the extra does. The `gradio-floor` job cannot catch this drift:
  it installs from the pyproject extras and never opens these files.

## [1.1.1] - 2026-08-02

Findings from the post-release code review of #21 — the review this project requires on >100-LOC
diffs touching the distort hub, which was skipped before v1.1.0 shipped — and from a second,
adversarial review of the branch that fixed them. No change to the shipped checkpoint, to
`moldetr.distort`'s behaviour, or to any number the paper reports.

### Fixed
- **The `eval` extra now provides the network.** Moving torch behind a `model` extra added
  `moldetr[model]` to `app` and `dev` but not to `eval`, so the documented
  `pip install -e ".[eval]"` → `python scripts/evaluate_synthetic.py` failed on a clean install
  with `ModuleNotFoundError: torch`. Conda users were unaffected (`environment.yml` carries
  pytorch); the break was confined to the pip path.
- **`moldetr predict` / `moldetr app` now name the remedy** when a needed extra is absent, instead
  of raising a bare `ModuleNotFoundError` whose fix appears only in the README — and they name the
  *right* extra: `moldetr app` reaches `gradio` before it reaches torch, so it points at
  `moldetr[app]`, which `moldetr[model]` would not have installed.
- **Absence is proven rather than inferred.** `ImportError.name` reports the innermost module the
  import machinery failed on, so a `DLL load failed while importing _C` inside a perfectly good
  torch arrives as `name='torch._C'` and roots at `torch`. Reading that as "not installed" sent
  the user to a `Requirement already satisfied` *and*, because the hint is raised as `SystemExit`,
  discarded the traceback that would have located the real fault. `find_spec` is now used to
  confirm the package is genuinely missing; an installed-but-broken one keeps its traceback.
- **The ceiling error stays readable.** `MAX_BLOCK_SPINS` rejection interpolated `2**n_spins` into
  its message: passing a 6144-point spectrum where shifts belong produced an 1850-digit number,
  and past ~14285 it tripped CPython's integer-to-string limit and raised from inside the
  diagnostic. It now writes `2**n` rather than evaluating it.
- **Input validation on the public spin-physics API.** `build_hamiltonian()` rejects a coupling
  matrix whose lower triangle is not mirrored above the diagonal — only `i<j` is read, so such a
  matrix silently produced a *decoupled* Hamiltonian (an AX pair came back as two singlets). Also
  rejects the empty system (which returned a 0-d scalar where `NDArray[complex128]` is declared),
  a spin count past `MAX_BLOCK_SPINS`, `lowering_operators(n<1)`, and an `fx` whose shape does not
  match the Hamiltonian. Symmetric and upper-triangular matrices both remain valid; `simulate`,
  `simulate_systems` and `coupling_blocks` are deliberately unchanged, since their shared
  upper-triangle convention is pinned by `tests/test_simulate_blocks.py`.
- **`set_seed()` imports torch before seeding.** It previously seeded Python and NumPy first, so a
  torch-free install got a half-reseeded process plus an exception.
- **`scripts/quick_validation.py`'s config gate can fail.** `check_config_imports()` wrapped a bare
  `print` in `try`/`except` — nothing was imported, so it reported PASS unconditionally while its
  docstring claimed it checked that the config loads. CI runs this script as a gate.

### Changed
- **`lowering_operators` now shares the `MAX_BLOCK_SPINS` ceiling.** `n < 1` and
  `n > MAX_BLOCK_SPINS` both raise where they previously returned `[]` and an oversized list
  respectively. This narrows a function released in v1.1.0 within the same cycle. `simulate` and
  `transitions` do **not** share the ceiling — recorded as a gap in `_validated_spin_count`'s
  docstring rather than silently implied.
- **`THIRD_PARTY.md` records the code that actually ships.** It listed only the removed GPL file
  while omitting Deformable DETR (© 2020 SenseTime) and DETR (© Facebook), whose sources ship in
  the wheel and carry their own headers. It now also names the GPL version (GPL-3.0-or-later) and
  the SHIMpanzee copyright holders, and is declared in `license-files` so it reaches the wheel —
  v1.1.0 shipped `LICENSE` alone.
- **Corrected two docstrings that described the wrong mechanism.** `add_shim_distortions` claimed
  the `toss_coin` branch "fails loudly rather than silently altering the augmentation
  distribution"; that branch is statically unreachable (`toss_coin` is pinned to `0.99`), so it is
  the pin, not the removal, that alters the distribution. `reproducibility.py` gave the raise as
  the *reason* for unreachability. Neither the pin nor any behaviour was changed. `[four-skills]`

### Tests
- Public-API tests now assert behaviour rather than shape. Executed against deliberately broken
  builds, the previous assertions passed for: `lowering_operators` returning the *raising*
  operator, `transitions` returning `freqs*2`, and a fully decoupled system. They now pin the
  J-splitting, the roof effect, and the strictly-lower-triangular structure of `I⁻`.
- Removed a Hermitian assertion that could not fail — only `i<j` is read, so `H` is Hermitian by
  construction for every input — along with its comment claiming it caught transposed couplings.
- The licence re-introduction guard matches the shim *implementation* rather than the filename
  `shimming.py`, closing the "vendored copy under a new name" case its own docstring named.
- The packaging contract test asserts sufficiency (every extra backing a network command declares
  `moldetr[model]`), not just that torch lives in the `model` extra. `[four-skills]`

## [1.1.0] - 2026-08-01

### Added
- **Public spin-physics API.** `moldetr.simulate` now exports `build_hamiltonian()`,
  `lowering_operators()` and `transitions()`. Downstream simulation code previously had to reach for the
  private `_IM` / `_build_hamiltonian` / `_embed`, which carry no compatibility promise — a rename here
  would have broken it silently at a distance. `build_hamiltonian()` infers the spin count from the shifts
  and raises on a coupling matrix that disagrees. The private originals are unchanged and still exported.
- **`py.typed` (PEP 561).** Type checkers now see the package as typed, so downstreams no longer need an
  `ignore_missing_imports` override that suppresses real errors alongside the noise. Declared as
  package-data, so it actually ships in the wheel.
- **The paper's 25 Table S2 spin-system presets** in the Simulate dropdown — 11 strongly coupled, 9 weakly
  coupled, 5 uncoupled — replacing a choice of three hand-written phenotypes with the regimes the model was
  actually trained on. Built as a group-level table plus an expander, because the per-spin form has a trap:
  N equivalent protons need N rows at the same shift, not one row labelled `proton_count = N`. Example
  molecules follow the ACS proof corrections, not the pre-proof SI source.
- **¹³C satellites on the Simulate tab, on by default.** Training applied satellites to *every* spectrum,
  unconditionally; the tab applied none and offered no control, so its output was systematically cleaner
  than anything the model was trained on. Adds a checkbox and a J slider bounded to the trained 40–220 Hz.
- **Simulate tab.** Pick a built-in spin-system phenotype, edit its per-spin shifts, coupling and line
  width, optionally apply training-range distortions (noise / phase / broadening / baseline), then detect
  and compare against ground truth in one round trip.
- **Ground-truth-vs-prediction comparison view.** An intuitive overlay — ground truth as teal markers on a
  lane above the spectrum, predictions as clay markers with opacity ∝ confidence, connectors coloured green
  within tolerance and amber outside it, missed ground truth and spurious detections called out in red —
  plus a matching table with explicit `Δδ` / `ΔH` error columns and a `✓ match` / `~ off` / `✗ missed` /
  `+ extra` status per row.
- **Frontend verification layers.** The GUI had almost no automated coverage. Added: unit tests for the
  coordinate helpers that position every marker; a brand-contract suite (tricolor parity across the two
  renderers, the δ≠Δ rule, the "colour is never the only channel" numbering rule, `max J` wording,
  `BRAND.md`↔code token sync); a Blocks-graph contract (component/event counts, event-vs-callback arity,
  elem_id presence and uniqueness, no orphaned components); browser-level branding assertions; and a
  selector-liveness meta-test that parses `CUSTOM_CSS` and fails when a rule stops matching the DOM.
- **`design/` brand docs are now committed.** `BRAND.md` was declared the source of truth while being
  gitignored, so nothing could check it. It ships with the repo (images excepted) and the sync test reads it.

- **Animated demo + docs site.** An animated Gradio demo GIF in the README, a GitHub Pages landing page
  (`docs/index.md`), and a `.github/` PR template + CODEOWNERS.
- **Comprehensive test & validation suite (313 tests, ~11 perspectives).** A weight-free CI lane now
  exercises the full DETR build + forward pass on CPU, a one-step training update (finite gradients), the
  metrics, transforms/normalization (order-invariant coupling embedding + `Normalize` round-trip), config
  parsing, and seeded reproducibility — plus property-based (Hypothesis) and robustness fuzzing,
  schema/data-contract guards for the 13-ROI test set, and matcher/loss integration checks. CPU/GPU-parity
  goldens (`tests/reference_outputs/*.npy`) put the deformable-attention op under CI (no GPU needed to
  compare). Heavy/opt-in tiers are gated by pytest markers
  (`unit`/`e2e`/`browser`/`model`/`data`/`network`), a `[notebooks]` extra (nbmake) executes the Colab
  notebooks end-to-end, and `CONTRIBUTING.md` documents how to run each tier.

### Changed
- **PyTorch and fastai are now an optional `model` extra, not base dependencies.** The spin-physics half
  (`moldetr.simulate`, `moldetr.distort`) is pure NumPy/SciPy, so simulation-only consumers no longer
  install several hundred megabytes they never call. **This is user-visible:** a bare `pip install -e .`
  no longer provides inference — anything that loads the checkpoint or runs the network needs
  `pip install -e ".[model]"`. The `app`, `dev` and `eval` extras self-reference `moldetr[model]`, so every
  documented command is unaffected, and CI already installs CPU PyTorch explicitly. The import-graph
  property this relies on already held; only the dependency declaration was wrong.
- **Public copy reads plainer.** A language pass over the README, both notebook narratives, and the
  GUI microcopy: em-dashes replaced with ordinary punctuation, rhetorical lead-ins dropped, captions
  tightened. Numbers, DOIs, links, and CSS selectors are unchanged, and UI strings pinned by tests
  were updated together with their assertions. One sentence of new content: the README now documents
  the `--plot` ground-truth overlay that shipped undocumented above.
- **Scope framing aligned with the paper.** Removed the "research prototype" / "well-resolved spectra"
  language that understated the peer-reviewed method; clarified that deviations come from
  out-of-distribution acquisition/processing (unusual distortions, non-standard pulse sequences,
  mixtures, non-1200 Hz windows), not from spectral resolution.
  **Completed 2026-07-25:** this entry previously overstated itself. The framing had been removed from the
  disclaimer *body* only — the header chip still read "Research prototype", the GUI accordion was still
  titled "Research prototype — scope", the constant was still named `PROTOTYPE`, and the README screenshot
  alt-text still described the chip. The chip is now gone, the accordion is **Scope & limits**, and
  `BRAND.md` is bumped v1 → v2 so the brand source of truth moved first, per its own contract.
- **One launch path for the app.** `launch_app()` is the single way MolDeTr is served — `python app.py`,
  `moldetr app`, and every test fixture route through it. Gradio 6 moved `theme=`/`css=` from `Blocks(...)`
  onto `.launch()` and raises nothing when they are omitted, so the app had been served *unstyled* in every
  automated test: a dead selector or a lost font could not have been detected.
- **Distortion phase parity.** The analytic signal is conjugated (`np.conj(hilbert(...))`) to match the
  convention the shipped model was trained under.
- **GUI modules moved into `app_ui/`** (`plotting.py`, `theme.py`); `app.py` stays at the repo root as the
  Gradio entry point. README documents the layout.
- **Every event has an explicit `api_name`.** Gradio otherwise derives endpoint ids from callback names,
  which published `/_spec_report` and `/_spec_report_1` — a public API surface named after private helpers,
  with the suffix decided by registration order.

### Fixed
- **The "trained without line broadening" warning was false, and is gone.** The Simulate tab told users
  broadening was outside the training distribution, and `REQUIREMENTS.md` carried the same error as a hard
  constraint. Both came from reading `augment_distortions` in its *current* state, where `toss_coin = 0.99`
  is hardcoded and the shim and broadening branches are dead — but that literal postdates the shipped
  weights by seven weeks. Dated from primary sources: the checkpoint was last written 2024-10-14, the pin
  landed 2024-12-01, and at the commit current on the weights' date the line still drew at random. Training
  therefore applied shim (~50 %) and line broadening (~35 %); the slider is *in* distribution and
  `docs/SCOPE.md`'s range table was right all along. A test now guards the copy, since nothing else in the
  suite asserts on component info text.
- **`--seed` and the noise floor are reachable.** `run()` accepted `noise_seed` but neither took nor
  forwarded `noise_frac`, so every production caller was pinned to 0.005 and `docs/SCOPE.md`'s advice to
  "set `noise_frac=0`" described an affordance no supported call path offered. The Simulate tab also now
  skips the floor once the user has ticked "Add noise", where it only masked the slider.
- **First-order phase is range-checked against its window-derived trained bound**, rather than against a
  constant that did not depend on the window.
- **The training-distribution table stated two ranges incorrectly.** Baseline distortion is bounded by 1×
  the noise, not 5×: `add_baseline_distortion` draws from ±`min_peak/sino*base_scale` = 0.5/SNR while
  `add_noise` uses a std of 0.5/SNR on the peak-normalised spectrum — the same number. The first-order
  phase range was restated in the units it is actually bounded in.
- **WebKit a11y flake on the Simulate tab.** The scan had no settle beyond `to_be_visible()`, which resolves
  the instant the panel display flips, so a docs-only PR went red on a critical button-name violation. The
  offender was named from the failing run's Playwright trace rather than inferred: Gradio's icon-only tab
  overflow toggle, which upstream ships with no `aria-label`, transiently rendered while a late webfont
  changed tab widths. The new wait asserts exactly axe's precondition, so a permanently nameless button
  still fails instead of being masked — proven by a test that injects one.
- **`moldetr evaluate-synthetic` works again.** The dispatcher imported the script as
  `scripts.evaluate_synthetic`, and `@hydra.main(config_path="../conf")` only resolves that relative
  path when the task function's module is `__main__`, so every invocation through the console script
  failed with "Primary config module 'conf' not found" while `python scripts/evaluate_synthetic.py`
  worked. Hydra-decorated scripts now run as `__main__`.
- **`moldetr app --help` prints usage instead of starting a server.** The `app` branch ignored its
  remaining arguments, so `--help` fell through to `launch_app()` and the terminal hung on a running
  app, contradicting the dispatcher's documented "`moldetr <cmd> --help` shows that command's own
  options".
- **Colab demo launch cell.** `notebooks/MolDeTr_colab_demo.ipynb` still ran `from theme import ...`
  after that module moved to `app_ui/theme.py`, so Runtime → Run all crashed at the last cell for
  every Colab user. The cell now calls `launch_app(share=True)`, the same entry point every other
  frontend uses. A weight-free import guard (`tests/test_notebooks_static.py`) now runs in the fast
  CI lane and fails when a shipped notebook references a module or symbol that no longer exists.
- **`predict.py --plot` now shows stored ground truth.** ROI `.npz` files carry a `ground_truth`
  array and the shared renderer can draw it as dashed reference lines, but the CLI never passed it
  along. Plots from annotated files now include the overlay, with a stdout note of the count.
  Checkpoint selection via `$MOLDETR_CHECKPOINT` was already in place and tested.
- **Unreadable files no longer produce a traceback.** `predict` called `_load` unguarded while the input
  check had always wrapped it, so the same corrupt file gave a tidy message above the button and a Python
  traceback below it.
- **Uploaded `.npz` files are no longer unpickled.** `np.load(..., allow_pickle=True)` ran on user uploads,
  which executes code carried in the archive. Pickle is now gated on provenance — only files shipped under
  `examples/` get it, and no bundled example needed it on the paths actually walked.
- **A stated `points/Hz` of 0 is refused instead of silently replaced** with 5.12, and negatives — which are
  truthy and previously sailed through entirely — no longer yield a mirrored axis and negative line widths.
  A blank field still means "unset" and uses the default.
- **The export directory no longer leaks.** `tempfile.mkdtemp()` ran per Detect click, creating a directory
  on every detection; one per process is now reused.
- **Dead CSS removed.** `.block-title` matched nothing in Gradio 6 while appearing to style block labels.
- **Figures consolidated to four.** The README now embeds exactly four images — the banner, the
  guajazulene 500 MHz prediction, the vanillin molecule↔spectrum figure, and the GUI. The redundant
  standalone vanillin prediction was removed; its worked-example detail (proton counts, δ, `max J`
  8.2/2.0/8.7 vs 8.0/2.0/8.0 Hz) is folded into the molecule↔spectrum caption.
- **Shared plotting style.** Prediction figures render through one shared matplotlib style, so generated
  prediction plots stay visually consistent. The README banner and diagrams ship as design-tool assets.
- **Label de-confliction with adjustText.** Multiplet annotations are placed with `adjustText` so labels
  no longer overlap peaks or one another on congested windows.
- **Documentation single-source-of-truth.** De-duplicated caveats that had spread across ~13 files.
  Canonical homes: `docs/INPUT_FORMAT.md` (the input contract + the keep-coupling-partners-in-the-window
  rule), `docs/SCOPE.md` (scope/limits, the `max J` caveat, the research-prototype disclaimer, and the
  input-noise rationale), `docs/USAGE_NOTES.md` (how to read the output — output table + failure-mode
  table). Every other file now gives a one-line mention plus a relative link. Also reconciled the
  complex-vs-real input wording (`DATA_SCHEMA.md` ↔ `INPUT_FORMAT.md`: arrays may be stored complex, the
  model consumes the real part) and standardised the |Δδ| median on **0.90 Hz** (aggregate/reproduced),
  with the paper-vs-aggregate 0.89/0.90 note stated exactly once (README *Reproducing the paper*).
- **External resources now live (soft-gating removed).** The earlier *coming soon* placeholders are gone:
  the Zenodo **data** deposit is published (concept DOI `10.5281/zenodo.21217101`, always resolving to the
  latest version — currently v1.1.1; the initial version DOI is `10.5281/zenodo.21217102`), the Hugging Face
  **model** repo (`huggingface.co/smidooo/moldetr`) is live, and the interactive demo runs on Colab. The
  software DOI (`10.5281/zenodo.21214876`) is unchanged.

- **Four latent bugs the new suite surfaced.** (1) `metrics/multiplet_metrics.py` referenced
  `fastai.metrics.accuracy_multi`/`.accuracy` with only `import fastai`, which raises `AttributeError` at
  call time on current fastai — a training-time crash; it now imports `fastai.metrics` explicitly. (2) The
  Hungarian matcher wrote a stray `cost.txt` into the working directory on every call — removed. (3) The
  `moldetr` CLI leaked its rewritten `sys.argv` back to the caller — now restored in a `finally`. (4)
  `scripts/download_weights.py` could overwrite a good checkpoint with a truncated download on `--force`;
  it now verifies the temp file's SHA-256 before replacing.
- **CI lane honours the `network` marker.** The fast selector is
  `-m "not e2e and not browser and not network"`, matching the marker's documented "skipped in the default
  CI lane" contract (previously a future `network`-marked test would have run in CI against its own contract).

### Removed
- **`moldetr/dataloader/shimming.py` — the GPL-derived shim simulator.** It was adapted from
  [SHIMpanzee](https://github.com/smeerten/shimpanzee) under the GNU GPL and sat inside a repository
  labelled Apache-2.0 that ships only `LICENSE`. Making the import lazy limited how far the GPL code
  reached at runtime, but licensing attaches to distribution, not to import — the file was in every clone
  and every archive. **What it costs, stated plainly:** the shim branch was ~50 % of the 2024 training
  distribution, so re-applying it is now out of scope for the public release. That is a statement about
  reproduction, not about the model — the shipped weights *were* trained with it, and `docs/SCOPE.md`'s
  ranges are deliberately unchanged. `add_shim_distortions` keeps its signature and raises
  `NotImplementedError` pointing at the new `THIRD_PARTY.md`, which retains the SHIMpanzee attribution
  because v1.0.0 did ship the file. `moldetr.distort` is unaffected and always was — it wraps only the five
  Apache-licensed `add_*` effects, which `tests/test_licensing.py` now asserts rather than merely
  documenting.
- **Matplotlib banner + molecule-figure generators.** Dropped `scripts/gen_banner.py`,
  `scripts/gen_molecule_figure.py`, and the `[figures]` / `rdkit` extra. The README banner and diagrams now
  ship as design-tool assets, so the generators — which produced an off-brand matplotlib banner and would
  overwrite the shipped assets if run — are no longer needed.

## [1.0.0] - 2026-07-15

Initial public release accompanying the *Analytical Chemistry* article
(DOI: 10.1021/acs.analchem.5c03465).

### Added
- `moldetr/` — 1D Deformable-DETR model package (FPN backbone + deformable transformer,
  with a pure-PyTorch fallback so inference runs without a compiled CUDA op).
- `scripts/predict.py` — checkpoint-only inference on a single 1H NMR spectrum.
- `scripts/aggregate_experimental.py` — reproduces the article's headline experimental numbers exactly
  (|Δδ| 0.90 Hz, |ΔJ| 0.20 Hz, proton-count 93.5%) from committed matched pairs.
- `scripts/evaluate_experimental.py` — evaluation on the preprocessed ROI arrays (no vendor reader required).
- `scripts/{train,evaluate_synthetic,quick_validation}.py` — training, synthetic evaluation, smoke test.
- `tests/test_reproducibility.py` — asserts the bundled example spectra decode back to their stored
  predictions (proton counts exact; δ and max J within tolerance), guarding the deterministic inference path.
- `pyproject.toml`, `environment.yml`, `requirements-lock-linux64.txt` — installable package and environments.
- `structured_output/*.json` — ground-truth ROI annotations for the 13-ROI / 44-spin-system test set,
  documented in `structured_output/README.md`.
- Continuous integration (ruff + quick_validation + pytest) on CPU, across Linux/macOS/Windows.
- `app.py` — Gradio GUI (assignment table + annotated plot) with post-upload input validation and
  selectable ppm-axis handling (auto / manual / none).
- `docs/SCOPE.md` and `docs/USAGE_NOTES.md` — scope, limitations, and how to read the output.
- `examples/` — bundled example windows (guajazulene 500 MHz, vanillin 300 MHz, synthetic).
- `notebooks/MolDeTr_quickstart.ipynb`, `.github/ISSUE_TEMPLATE/`, and Hugging Face Space files.

### Fixed
- **Inference input noise.** `moldetr/inference.py` fed the model a noiseless, FFT-resampled spectrum,
  but the network was trained (and the paper evaluated) on spectra carrying ~0.5%-of-max Gaussian noise;
  the clean input was out of distribution and could misread congested regions. Inference now injects the
  same calibrated noise with a fixed seed, so predictions are deterministic and in-distribution, and the
  live demo reproduces the paper on well-resolved spectra.
- Live coupling decode (`predict.py`, the GUI): report the single largest coupling `max(J)` rather
  than the four permutation-invariant embedding statistics `[sum, min, max, std]`. The exact paper
  couplings are unchanged — they come from the committed `structured_output` path.

### Changed
- Documentation now states that on well-resolved spectra the live path reproduces the paper's
  predictions — chemical shift, proton count, and the largest coupling `max(J)` come out accurate
  (the earlier "approximation" framing predated the noise fix); the committed `structured_output`
  path still recovers the full per-coupling set. Also corrects the input scale-invariance wording
  (only the global scale is normalised away; relative intensity and SNR still matter).
- Second worked example switched from ethylbenzene (80 MHz) to vanillin (300 MHz) — a cleaner ABX
  case whose live prediction matches its ground truth — with a molecule↔spin-system figure.

### Notes
- Trained weights and spectra are archived on Zenodo (DOI: 10.5281/zenodo.21217102), not in git.
