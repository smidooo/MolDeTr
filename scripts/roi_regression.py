"""Per-ROI and per-class detection floors captured from unchanged main."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from moldetr.roi import match_hungarian


def snapshot_counts(runs: dict[Any, Any]) -> dict[str, Any]:
    """Sum the five seeds for each ROI, preserving counts for every trained proton class."""
    rois: defaultdict[str, dict[str, Any]] = defaultdict(
        lambda: {"classes": defaultdict(Counter), "totals": Counter()}
    )
    for (name, _seed), (predictions, labels) in runs.items():
        result = match_hungarian(predictions, labels)
        roi = rois[name]
        roi["totals"].update(
            matched=result.n_matched,
            correct=result.n_correct,
            fp=result.false_positives,
            fn=result.false_negatives,
            labels=len(labels),
        )
        for proton in (1, 2, 3, 4, 6):
            roi["classes"][str(proton)].update(
                labels=sum(label.proton_count == proton for label in labels),
                matched=sum(label.proton_count == proton for _, label in result.pairs),
                correct=sum(
                    label.proton_count == proton and pred["proton_count"] == proton
                    for pred, label in result.pairs
                ),
                fp=sum(pred["proton_count"] == proton for pred in result.unmatched_predictions),
                fn=sum(label.proton_count == proton for label in result.unmatched_labels),
            )
    return {name: {**roi["totals"], "classes": dict(roi["classes"])} for name, roi in rois.items()}


def _record_regressions(actual: dict[str, Any], baseline: dict[str, Any], label: str) -> list[str]:
    errors = []
    for key in ("matched", "correct", "fp", "fn", "labels"):
        if key not in actual:
            errors.append(f"{label}/{key}: count absent")
            continue
        value, reference = actual[key], baseline[key]
        bad = value < reference if key in {"matched", "correct"} else value > reference
        if key == "labels":
            bad = value != reference
        if bad:
            errors.append(f"{label}/{key}: observed {value}, unchanged-main {reference}")
    return errors


def regressions(actual: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    """Reject worse ROI or class counts even if another ROI compensates in the pooled total."""
    errors = []
    if set(actual) != set(baseline):
        errors.append(
            f"ROI identities changed: observed {sorted(actual)}, expected {sorted(baseline)}"
        )
    for name in sorted(set(actual) & set(baseline)):
        errors.extend(_record_regressions(actual[name], baseline[name], name))
        observed, reference = actual[name]["classes"], baseline[name]["classes"]
        if set(observed) != set(reference):
            errors.append(f"{name}: proton class identities changed")
        for proton in sorted(set(observed) & set(reference)):
            errors.extend(
                _record_regressions(observed[proton], reference[proton], f"{name}/{proton}H")
            )
    return errors


# --- numeric acceptance -----------------------------------------------------------------------------
# The counts above prove detection did not get worse. They say nothing about how far the shifts and
# couplings are off, so a decode that finds the same multiplets with worse positions still passes
# them. These functions add the numeric half. NO baseline numbers are committed here: a per-ROI error
# baseline needs a real-model run, and `acceptance_state` reports COUNT-ONLY until one exists.

SHIFT_KEYS = ("median_abs_dshift_hz", "max_abs_dshift_hz")
J_KEYS = ("median_abs_dj_hz", "max_abs_dj_hz")
ERROR_KEYS = SHIFT_KEYS + J_KEYS
#: The conditions under which a run may be COMPARED with a reference: same checkpoint, same regions,
#: same threshold, same seeds. The decode source is deliberately NOT one of them: a changed source is
#: exactly what a regression test exists to judge, so requiring it to equal the reference's would
#: either block every legitimate comparison or tempt regenerating the reference to match. The
#: reference's origin and the current instrument are recorded SEPARATELY and never gate acceptance.
BINDING_KEYS = ("threshold", "noise_seeds", "checkpoint_sha256", "roi_manifest_sha256")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SHA1 = re.compile(r"[0-9a-f]{40}")


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def error_stats_from_results(results: dict[str, Any]) -> dict[str, Any]:
    """Pool each ROI's |shift| and |J| errors (Hz) over every seed's match result."""
    stats = {}
    for name, per_seed in results.items():
        shifts = [abs(float(v)) for r in per_seed for v in r.dshift_hz]
        js = [abs(float(v)) for r in per_seed for v in r.dj_hz]
        stats[name] = {
            "n_shift": len(shifts),
            "n_j": len(js),
            "median_abs_dshift_hz": _median(shifts) if shifts else float("nan"),
            "max_abs_dshift_hz": max(shifts) if shifts else float("nan"),
            "median_abs_dj_hz": _median(js) if js else float("nan"),
            "max_abs_dj_hz": max(js) if js else float("nan"),
        }
    return stats


def error_stats(runs: dict[Any, Any]) -> dict[str, Any]:
    """Per-ROI error statistics from the GUI runs, using the article's matcher."""
    grouped: defaultdict[str, list[Any]] = defaultdict(list)
    for (name, _seed), (predictions, labels) in runs.items():
        grouped[name].append(match_hungarian(predictions, labels))
    return error_stats_from_results(grouped)


def _is_count(value: object, minimum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _bad_number(value: object) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return f"{value!r} is not finite"
    return f"{value} is negative" if value < 0 else None


def _row_problems(name: str, row: object, j_expected: bool, *, reference: bool) -> list[str]:
    """Schema and value problems of one ROI's error row (observed, or a reference ceiling)."""
    if not isinstance(row, dict):
        return [f"{name}: row absent or not a mapping"]
    problems = [
        f"{name}/{key}: missing" for key in ("n_shift", "n_j", *ERROR_KEYS) if key not in row
    ]
    if problems:
        return problems
    if not _is_count(row["n_shift"], 1):
        problems.append(
            f"{name}: n_shift {row['n_shift']!r}: no matched shift observation, so its shift "
            "error is undefined"
        )
    if not _is_count(row["n_j"], 0):
        problems.append(f"{name}: n_j {row['n_j']!r} is not a valid observation count")
    problems += [f"{name}/{k}: {m}" for k in SHIFT_KEYS if (m := _bad_number(row[k]))]
    if j_expected:
        if _is_count(row["n_j"], 0) and row["n_j"] == 0:
            problems.append(f"{name}: expected J observations missing (n_j=0)")
        problems += [f"{name}/{k}: {m}" for k in J_KEYS if (m := _bad_number(row[k]))]
    elif reference and (row["n_j"] != 0 or any(row[k] is not None for k in J_KEYS)):
        problems.append(f"{name}: J is inapplicable here, so n_j must be 0 and its ceilings None")
    return problems


def finite_error_failures(
    stats: dict[str, Any], expected_rois: set[str] | frozenset[str], j_applicable: Any = None
) -> list[str]:
    """Every expected ROI needs matched shifts and finite errors; J only where it is expected.

    ``j_applicable`` names the ROIs whose labels carry scored couplings (derive it from the LABELS
    with ``expected_j_rois``, never from the predictions). ``None`` means every ROI, the strict default.
    """
    applicable = set(expected_rois) if j_applicable is None else set(j_applicable)
    failures = []
    for name in sorted(expected_rois):
        if name not in stats:
            failures.append(f"{name}: error statistics absent")
            continue
        failures += _row_problems(name, stats[name], name in applicable, reference=False)
    return failures


def expected_j_rois(runs: dict[Any, Any]) -> set[str]:
    """ROIs whose LABELS contain at least one non-zero coupling (what ``dj_hz`` is scored over)."""
    found = set()
    for (name, _seed), (_predictions, labels) in runs.items():
        if any(abs(c) > 0 for label in labels for c in label.coupling_constants_hz):
            found.add(name)
    return found


def _reference_problems(baseline: object, expected: set[str], applicable: set[str]) -> list[str]:
    if not isinstance(baseline, dict) or not baseline:
        return ["baseline: errors mapping is empty or absent"]
    problems = [f"{r}: baseline row absent" for r in sorted(expected - set(baseline))]
    problems += [f"{r}: unexpected baseline ROI" for r in sorted(set(baseline) - expected)]
    for name in sorted(expected & set(baseline)):
        found = _row_problems(name, baseline[name], name in applicable, reference=True)
        problems += [f"baseline {m}" for m in found]
    return problems


def error_regressions(
    actual: dict[str, Any],
    baseline: object,
    *,
    abs_tol_hz: float,
    expected_rois: set[str] | frozenset[str],
    j_applicable: Any = None,
) -> list[str]:
    """Numeric per-ROI comparison against a fully validated reference.

    The expected ROI set must equal the baseline's AND the observed one. An empty, partial,
    NaN/Inf or negative reference fails closed instead of comparing against nothing.
    """
    if not (math.isfinite(abs_tol_hz) and abs_tol_hz >= 0):
        raise ValueError(f"abs_tol_hz must be a finite non-negative number, got {abs_tol_hz!r}")
    expected = set(expected_rois)
    applicable = expected if j_applicable is None else set(j_applicable)
    errors = _reference_problems(baseline, expected, applicable)
    errors += [
        f"{r}: unexpected ROI in observed statistics" for r in sorted(set(actual) - expected)
    ]
    errors += finite_error_failures(actual, expected, applicable)
    if errors:
        return errors
    assert isinstance(baseline, dict)
    for name in sorted(expected):
        keys = SHIFT_KEYS + (J_KEYS if name in applicable else ())
        for key in keys:
            seen, floor = actual[name][key], baseline[name][key]
            if seen > floor + abs_tol_hz:
                errors.append(f"{name}/{key}: observed {seen}, baseline {floor} (+{abs_tol_hz} Hz)")
    return errors


def code_fingerprint(root: Path, relpaths: Sequence[str]) -> str:
    """SHA256 over (path, file hash) in the given order: changes when any bound file changes."""
    digest = hashlib.sha256()
    for rel in relpaths:
        digest.update(f"{rel}\0{hashlib.sha256((root / rel).read_bytes()).hexdigest()}\n".encode())
    return digest.hexdigest()


#: Project files that make up the decode "instrument" besides the weights and regions, which carry
#: their own digests. A deterministic glob, not a hand-picked list, so new modules cannot slip out.
INSTRUMENT_PATTERNS = (
    "app.py",
    "app_ui/**/*.py",
    "moldetr/**/*.py",
    "moldetr/assets/*",
    "conf/**/*.yaml",
    "scripts/roi_regression.py",
    "pyproject.toml",
    "deploy/requirements-demo.txt",
)


def instrument_manifest(root: Path) -> dict[str, Any]:
    """Per-file SHA256 of the project source/config/assets the decode runs, and one fingerprint."""
    found: dict[str, str] = {}
    for pattern in INSTRUMENT_PATTERNS:
        for path in sorted(Path(root).glob(pattern)):
            if path.is_file() and "__pycache__" not in path.parts:
                found[path.relative_to(root).as_posix()] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
    files = dict(sorted(found.items()))
    digest = hashlib.sha256("".join(f"{k}\0{v}\n" for k, v in files.items()).encode()).hexdigest()
    return {"files": files, "fingerprint": digest}


def _origin_problems(origin: object) -> list[str]:
    if not isinstance(origin, dict):
        return [
            "reference_origin: baseline does not record it as a mapping (numeric acceptance pending)"
        ]
    problems = []
    commit, fingerprint = origin.get("source_commit"), origin.get("instrument_fingerprint")
    if not (isinstance(commit, str) and _SHA1.fullmatch(commit)):
        problems.append(
            f"reference_origin/source_commit: {commit!r} is not a full 40-hex commit SHA"
        )
    if not (isinstance(fingerprint, str) and _SHA256.fullmatch(fingerprint)):
        problems.append(
            f"reference_origin/instrument_fingerprint: {fingerprint!r} is not a 64-hex digest"
        )
    return problems


def check_binding(baseline: dict[str, Any], observed: dict[str, Any]) -> list[str]:
    """Comparison conditions must be recorded and equal; the reference origin must be well formed.

    The origin is NOT compared with the current source (see ``BINDING_KEYS``): use
    ``provenance_report`` to record how the two differ.
    """
    problems = []
    for key in BINDING_KEYS:
        if key not in baseline:
            problems.append(f"{key}: baseline does not record it (numeric acceptance pending)")
        elif baseline[key] != observed.get(key):
            problems.append(
                f"{key}: baseline {baseline[key]!r} differs from observed {observed.get(key)!r}"
            )
    if "reference_origin" not in baseline:
        problems.append(
            "reference_origin: baseline does not record its origin (numeric acceptance pending)"
        )
    else:
        problems += _origin_problems(baseline["reference_origin"])
    return problems


def provenance_report(baseline: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Where the reference came from and what ran now, side by side. Informational only."""
    origin = baseline.get("reference_origin") or {}
    same = (
        isinstance(origin, dict)
        and origin.get("instrument_fingerprint") == current.get("instrument_fingerprint")
        and origin.get("source_commit") == current.get("source_commit")
    )
    return {"reference_origin": origin, "current": current, "same_instrument": bool(same)}


def _receipt_authenticates(baseline: dict[str, Any]) -> bool:
    """Form check of the execution receipt. It cannot prove the run happened: review does that."""
    receipt = baseline.get("execution_receipt")
    if not isinstance(receipt, dict):
        return False
    texts = ("run_command", "reviewed_by", "reviewed_on")
    if not all(isinstance(receipt.get(k), str) and receipt[k].strip() for k in texts):
        return False
    origin = baseline.get("reference_origin") or {}
    return (
        receipt.get("checkpoint_sha256") == baseline.get("checkpoint_sha256")
        and receipt.get("roi_manifest_sha256") == baseline.get("roi_manifest_sha256")
        and receipt.get("instrument_fingerprint") == origin.get("instrument_fingerprint")
    )


def acceptance_state(baseline: dict[str, Any]) -> str:
    """Say plainly which acceptance row the committed baseline can support."""
    pending = (
        "COUNT-ONLY: detection counts only; per-ROI shift/J error and provenance binding "
        "acceptance is PENDING a real-model run"
    )
    rois = set(baseline.get("rois", {}))
    tol = baseline.get("error_tolerance_hz")
    if (
        "errors" not in baseline
        or not rois
        or not isinstance(tol, (int, float))
        or _bad_number(tol) is not None
    ):
        return pending
    if check_binding(baseline, {k: baseline.get(k) for k in BINDING_KEYS}):
        return pending
    errors = baseline["errors"]
    applicable = baseline.get("j_applicable")
    if error_regressions(
        errors, errors, abs_tol_hz=float(tol), expected_rois=rois, j_applicable=applicable
    ):
        return pending
    if not _receipt_authenticates(baseline):
        return (
            "NUMERIC-UNAUTHENTICATED: schema-valid numbers without an authenticated execution "
            "receipt are not an empirical reference; PENDING a real run, its receipt, and a "
            "calibration/label/metric comparability review"
        )
    return "NUMERIC-BOUND: counts, per-ROI errors, provenance and an execution receipt are recorded"
