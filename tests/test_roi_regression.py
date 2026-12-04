"""A strong total must not conceal a worse ROI or proton class."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest


def _guard():
    try:
        return importlib.import_module("scripts.roi_regression")
    except ImportError as exc:
        pytest.fail(f"ROI regression guard is unavailable: {exc}")


@pytest.mark.unit
def test_roi_and_class_regressions_are_not_hidden_by_totals() -> None:
    reference = {
        "roi_S2": {
            "matched": 4,
            "correct": 3,
            "fp": 1,
            "fn": 0,
            "labels": 4,
            "classes": {"1": {"matched": 2, "correct": 2, "fp": 0, "fn": 0, "labels": 2}},
        },
        "roi_S8": {
            "matched": 3,
            "correct": 3,
            "fp": 0,
            "fn": 0,
            "labels": 3,
            "classes": {"1": {"matched": 3, "correct": 3, "fp": 0, "fn": 0, "labels": 3}},
        },
    }
    import copy

    guard = _guard()
    assert guard.regressions(reference, reference) == []
    broken = copy.deepcopy(reference)
    broken["roi_S2"]["matched"] -= 1
    broken["roi_S8"]["matched"] += 1
    broken["roi_S2"]["classes"]["1"]["correct"] -= 1
    broken["roi_S8"]["classes"]["1"]["correct"] += 1
    errors = guard.regressions(broken, reference)
    assert any("roi_S2/matched" in error for error in errors)
    assert any("roi_S2/1H/correct" in error for error in errors)
    broken = copy.deepcopy(reference)
    broken["roi_S8"]["fp"] += 1
    assert any("roi_S8/fp" in error for error in guard.regressions(broken, reference))
    del broken["roi_S2"]
    assert any("identities" in error for error in guard.regressions(broken, reference))


@pytest.mark.unit
def test_the_committed_baseline_is_labelled_as_a_candidate_and_covers_all_thirteen_rois() -> None:
    """The floor was measured once and not reproduced by an independent model execution.

    Until it is, the file must say so, so nobody reads its counts as validated reference output.
    """
    import json
    from pathlib import Path

    path = Path(__file__).parent / "reference_outputs" / "gui_roi_counts.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["status"] == "candidate-pending-independent-model-execution"
    assert "NOT been reproduced" in doc["status_note"]
    assert len(doc["rois"]) == 13 and "roi_S5_R2" in doc["rois"] and "roi_S11" not in doc["rois"]
    guard = _guard()
    assert guard.regressions(doc["rois"], doc["rois"]) == []
    for roi in doc["rois"].values():
        assert set(roi["classes"]) == {"1", "2", "3", "4", "6"}


# --- numeric acceptance: finite errors, tolerance comparison, provenance binding -----------------------

from types import SimpleNamespace  # noqa: E402

ROI_SET = {"roi_A", "roi_B"}


def _results(dshift: list[float], dj: list[float]) -> SimpleNamespace:
    return SimpleNamespace(dshift_hz=dshift, dj_hz=dj)


@pytest.mark.unit
def test_error_stats_pool_every_seed_of_an_roi() -> None:
    guard = _guard()
    stats = guard.error_stats_from_results(
        {"roi_A": [_results([0.5, 1.5], [0.2]), _results([1.0], [0.4, 0.6])]}
    )["roi_A"]
    assert (stats["n_shift"], stats["n_j"]) == (3, 3)
    assert stats["median_abs_dshift_hz"] == pytest.approx(1.0)
    assert stats["max_abs_dshift_hz"] == pytest.approx(1.5)
    assert stats["median_abs_dj_hz"] == pytest.approx(0.4)
    assert stats["max_abs_dj_hz"] == pytest.approx(0.6)


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad,needle",
    [
        ({"n_shift": 0}, "no matched shift"),
        ({"median_abs_dshift_hz": float("nan")}, "not finite"),
        ({"max_abs_dshift_hz": float("inf")}, "not finite"),
        ({"max_abs_dj_hz": float("nan")}, "not finite"),
        ({"median_abs_dj_hz": -0.1}, "negative"),
    ],
)
def test_non_finite_or_empty_errors_fail_even_without_a_baseline(bad: dict, needle: str) -> None:
    guard = _guard()
    good = {
        "n_shift": 4,
        "n_j": 2,
        "median_abs_dshift_hz": 0.9,
        "max_abs_dshift_hz": 2.0,
        "median_abs_dj_hz": 0.2,
        "max_abs_dj_hz": 0.5,
    }
    stats = {"roi_A": dict(good), "roi_B": {**good, **bad}}
    failures = guard.finite_error_failures(stats, ROI_SET)
    assert any("roi_B" in f and needle in f for f in failures), failures
    assert guard.finite_error_failures({"roi_A": good, "roi_B": dict(good)}, ROI_SET) == []


@pytest.mark.unit
def test_a_missing_roi_in_the_error_stats_is_a_failure() -> None:
    guard = _guard()
    failures = guard.finite_error_failures({}, ROI_SET)
    assert any("roi_A" in f and "absent" in f for f in failures)


GOOD = {
    "n_shift": 4,
    "n_j": 2,
    "median_abs_dshift_hz": 1.0,
    "max_abs_dshift_hz": 3.0,
    "median_abs_dj_hz": 0.2,
    "max_abs_dj_hz": 0.6,
}
NO_J = {**GOOD, "n_j": 0, "median_abs_dj_hz": None, "max_abs_dj_hz": None}


def _full() -> dict:
    return {"roi_A": dict(GOOD), "roi_B": dict(GOOD)}


@pytest.mark.unit
def test_error_regressions_compare_numerically_per_roi_with_a_stated_tolerance() -> None:
    guard = _guard()
    kw = {"abs_tol_hz": 0.05, "expected_rois": ROI_SET}
    assert guard.error_regressions(_full(), _full(), **kw) == []
    better = _full()
    better["roi_A"]["median_abs_dshift_hz"] = 0.4
    assert guard.error_regressions(better, _full(), **kw) == []
    within = _full()
    within["roi_A"]["median_abs_dshift_hz"] = 1.04
    assert guard.error_regressions(within, _full(), **kw) == []
    worse = _full()
    worse["roi_A"].update(median_abs_dshift_hz=1.2, max_abs_dj_hz=0.9)
    errors = guard.error_regressions(worse, _full(), **kw)
    assert any("roi_A/median_abs_dshift_hz" in e for e in errors)
    assert any("roi_A/max_abs_dj_hz" in e for e in errors)
    with pytest.raises(ValueError):
        guard.error_regressions(_full(), _full(), abs_tol_hz=-1.0, expected_rois=ROI_SET)


@pytest.mark.unit
@pytest.mark.parametrize(
    "baseline,needle",
    [
        ({}, "baseline"),
        ({"roi_A": dict(GOOD)}, "roi_B"),
        ({"roi_A": dict(GOOD), "roi_B": dict(GOOD), "roi_C": dict(GOOD)}, "unexpected"),
        ({"roi_A": {}, "roi_B": dict(GOOD)}, "roi_A"),
        ({"roi_A": {**GOOD, "median_abs_dshift_hz": float("nan")}, "roi_B": dict(GOOD)}, "finite"),
        ({"roi_A": {**GOOD, "max_abs_dshift_hz": float("inf")}, "roi_B": dict(GOOD)}, "finite"),
        ({"roi_A": {**GOOD, "max_abs_dj_hz": -0.1}, "roi_B": dict(GOOD)}, "negative"),
        ({"roi_A": {**GOOD, "n_shift": 0}, "roi_B": dict(GOOD)}, "n_shift"),
        ({"roi_A": {**GOOD, "n_shift": 1.5}, "roi_B": dict(GOOD)}, "n_shift"),
        ({"roi_A": {**GOOD, "n_shift": True}, "roi_B": dict(GOOD)}, "n_shift"),
        ({"roi_A": {**GOOD, "n_j": -1}, "roi_B": dict(GOOD)}, "n_j"),
        (
            {"roi_A": {k: v for k, v in GOOD.items() if k != "max_abs_dj_hz"}, "roi_B": dict(GOOD)},
            "max_abs_dj_hz",
        ),
    ],
)
def test_a_malformed_empty_or_partial_reference_baseline_fails_closed(baseline, needle) -> None:
    guard = _guard()
    errors = guard.error_regressions(_full(), baseline, abs_tol_hz=0.05, expected_rois=ROI_SET)
    assert errors and any(needle in e for e in errors), errors


@pytest.mark.unit
def test_actual_statistics_must_cover_exactly_the_expected_rois() -> None:
    guard = _guard()
    kw = {"abs_tol_hz": 0.05, "expected_rois": ROI_SET}
    assert any("roi_B" in e for e in guard.error_regressions({"roi_A": dict(GOOD)}, _full(), **kw))
    extra = {**_full(), "roi_C": dict(GOOD)}
    assert any(
        "roi_C" in e and "unexpected" in e for e in guard.error_regressions(extra, _full(), **kw)
    )
    nan = _full()
    nan["roi_A"]["median_abs_dshift_hz"] = float("nan")
    assert any("finite" in e for e in guard.error_regressions(nan, _full(), **kw))


@pytest.mark.unit
def test_j_applicability_is_explicit_and_missing_expected_j_fails() -> None:
    guard = _guard()
    app = {"roi_A"}  # roi_B has no scored coupling
    stats = {"roi_A": dict(GOOD), "roi_B": dict(NO_J)}
    assert guard.finite_error_failures(stats, ROI_SET, j_applicable=app) == []
    # an inapplicable J is not a NaN failure, but an EXPECTED J that is missing is
    missing = {"roi_A": dict(NO_J), "roi_B": dict(NO_J)}
    failures = guard.finite_error_failures(missing, ROI_SET, j_applicable=app)
    assert any("roi_A" in f and "expected J" in f for f in failures)
    # shift stays mandatory even where J is inapplicable
    no_shift = {"roi_A": dict(GOOD), "roi_B": {**NO_J, "n_shift": 0}}
    assert any(
        "roi_B" in f and "shift" in f
        for f in guard.finite_error_failures(no_shift, ROI_SET, j_applicable=app)
    )
    # without a declaration every ROI is expected to have J (strict default)
    assert guard.finite_error_failures(stats, ROI_SET)
    base = {"roi_A": dict(GOOD), "roi_B": dict(NO_J)}
    kw = {"abs_tol_hz": 0.05, "expected_rois": ROI_SET, "j_applicable": app}
    assert guard.error_regressions(stats, base, **kw) == []
    bad_base = {"roi_A": dict(GOOD), "roi_B": {**NO_J, "max_abs_dj_hz": 0.4, "n_j": 0}}
    assert guard.error_regressions(stats, bad_base, **kw), (
        "an inapplicable J may not carry a ceiling"
    )


@pytest.mark.unit
def test_expected_j_rois_come_from_the_labels_not_the_predictions() -> None:
    guard = _guard()
    lab = lambda cc: SimpleNamespace(coupling_constants_hz=cc)  # noqa: E731
    runs = {
        ("roi_A", 0): ([], [lab([7.0]), lab([])]),
        ("roi_A", 1): ([], [lab([7.0])]),
        ("roi_B", 0): (["pred"], [lab([]), lab([0.0])]),
    }
    assert guard.expected_j_rois(runs) == {"roi_A"}


BOUND = {
    "threshold": 0.3,
    "noise_seeds": [0, 1, 2, 3, 4],
    "checkpoint_sha256": "a" * 64,
    "roi_manifest_sha256": "c" * 64,
}
ORIGIN = {"reference_origin": {"source_commit": "b" * 40, "instrument_fingerprint": "d" * 64}}
RECEIPT = {
    "run_command": "pytest -m model tests/test_gui_experimental_rois.py",
    "reviewed_by": "a named reviewer",
    "reviewed_on": "2026-11-09",
    "checkpoint_sha256": BOUND["checkpoint_sha256"],
    "roi_manifest_sha256": BOUND["roi_manifest_sha256"],
    "instrument_fingerprint": ORIGIN["reference_origin"]["instrument_fingerprint"],
}


@pytest.mark.unit
def test_binding_lists_every_missing_provenance_item_as_pending() -> None:
    guard = _guard()
    problems = guard.check_binding({}, BOUND)
    assert len(problems) == len(BOUND) + 1 and all("pending" in p for p in problems)


@pytest.mark.unit
@pytest.mark.parametrize("key", list(BOUND))
def test_binding_rejects_each_mismatching_comparison_condition(key: str) -> None:
    guard = _guard()
    base = {**BOUND, **ORIGIN}
    assert guard.check_binding(base, BOUND) == []
    changed = (
        [9] if key == "noise_seeds" else (0.5 if key == "threshold" else "f" * len(BOUND[key]))
    )
    problems = guard.check_binding({**base, key: changed}, BOUND)
    assert problems and key in problems[0] and "differs" in problems[0]


@pytest.mark.unit
def test_a_different_current_source_is_recorded_but_never_relaxes_or_replaces_the_baseline() -> (
    None
):
    import copy

    guard = _guard()
    base = {**BOUND, **ORIGIN}
    frozen = copy.deepcopy(base)
    current = {"source_commit": "9" * 40, "instrument_fingerprint": "e" * 64}
    assert guard.check_binding(base, {**BOUND, **current}) == [], (
        "the instrument is not an equality key"
    )
    report = guard.provenance_report(base, current)
    assert report["reference_origin"] == ORIGIN["reference_origin"] and report["current"] == current
    assert report["same_instrument"] is False
    assert guard.provenance_report(base, ORIGIN["reference_origin"])["same_instrument"] is True
    rows = {"roi_A": {**GOOD}}
    worse = {"roi_A": {**GOOD, "median_abs_dshift_hz": 9.0}}
    kw = {"abs_tol_hz": 0.05, "expected_rois": {"roi_A"}}
    assert guard.error_regressions(worse, rows, **kw), (
        "a changed source must not excuse a worse error"
    )
    assert base == frozen, "the reference is never mutated or regenerated"


@pytest.mark.unit
@pytest.mark.parametrize(
    "origin",
    [
        {"source_commit": "main", "instrument_fingerprint": "d" * 64},
        {"source_commit": "b" * 40, "instrument_fingerprint": "short"},
        {"source_commit": "b" * 40},
        {},
        "not a mapping",
    ],
)
def test_a_malformed_reference_origin_is_a_problem(origin) -> None:
    guard = _guard()
    problems = guard.check_binding({**BOUND, "reference_origin": origin}, BOUND)
    assert problems and any("reference_origin" in p for p in problems)


@pytest.mark.unit
def test_the_code_fingerprint_changes_with_any_bound_file(tmp_path: Path) -> None:
    guard = _guard()
    (tmp_path / "a.py").write_text("one\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("two\n", encoding="utf-8")
    first = guard.code_fingerprint(tmp_path, ["a.py", "b.py"])
    assert len(first) == 64 and first == guard.code_fingerprint(tmp_path, ["a.py", "b.py"])
    (tmp_path / "b.py").write_text("three\n", encoding="utf-8")
    assert guard.code_fingerprint(tmp_path, ["a.py", "b.py"]) != first
    assert guard.code_fingerprint(tmp_path, ["b.py", "a.py"]) != first, "order is part of identity"
    with pytest.raises(FileNotFoundError):
        guard.code_fingerprint(tmp_path, ["missing.py"])


TREE = {
    "app.py": "a",
    "app_ui/plot.py": "p",
    "moldetr/validation.py": "v",
    "moldetr/roi.py": "r",
    "moldetr/assets/extrema.txt": "e",
    "conf/main.yaml": "c",
    "scripts/roi_regression.py": "s",
    "pyproject.toml": "t",
    "deploy/requirements-demo.txt": "d",
}


def _tree(root: Path) -> None:
    for rel, text in TREE.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")


@pytest.mark.unit
def test_the_instrument_manifest_covers_the_whole_decode_stack_not_five_files(
    tmp_path: Path,
) -> None:
    guard = _guard()
    _tree(tmp_path)
    (tmp_path / "moldetr" / "__pycache__").mkdir()
    (tmp_path / "moldetr" / "__pycache__" / "x.py").write_text("junk", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text("t", encoding="utf-8")
    manifest = guard.instrument_manifest(tmp_path)
    assert set(manifest["files"]) == set(TREE), (
        "validation, extrema, config and dependencies included"
    )
    assert len(manifest["fingerprint"]) == 64 and manifest == guard.instrument_manifest(tmp_path)
    for rel in TREE:
        before = manifest["fingerprint"]
        (tmp_path / rel).write_text("changed", encoding="utf-8")
        assert guard.instrument_manifest(tmp_path)["fingerprint"] != before, rel
        (tmp_path / rel).write_text(TREE[rel], encoding="utf-8")


@pytest.mark.unit
def test_the_real_instrument_manifest_includes_the_files_the_old_five_missed() -> None:
    guard = _guard()
    files = guard.instrument_manifest(Path(__file__).resolve().parent.parent)["files"]
    for rel in (
        "moldetr/validation.py",
        "moldetr/assets/extrema.txt",
        "moldetr/roi.py",
        "moldetr/postprocess.py",
        "moldetr/inference.py",
        "app.py",
        "pyproject.toml",
    ):
        assert rel in files, rel
    assert len(files) >= 20


def _full_baseline(doc: dict) -> dict:
    rois = {name: dict(GOOD) for name in doc["rois"]}
    return {**doc, **BOUND, **ORIGIN, "errors": rois, "error_tolerance_hz": 0.05}


@pytest.mark.unit
def test_acceptance_has_three_honest_states() -> None:
    import json

    guard = _guard()
    path = Path(__file__).parent / "reference_outputs" / "gui_roi_counts.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert guard.acceptance_state(doc).startswith(
        "COUNT-ONLY"
    ) and "PENDING" in guard.acceptance_state(doc)
    assert "errors" not in doc and "execution_receipt" not in doc, (
        "no numbers or receipt before a real run"
    )
    full = _full_baseline(doc)
    unauth = guard.acceptance_state(full)
    assert unauth.startswith("NUMERIC-UNAUTHENTICATED") and "PENDING" in unauth
    assert "comparability" in unauth, "calibration/label/metric comparability review is named"
    assert guard.acceptance_state({**full, "execution_receipt": RECEIPT}).startswith(
        "NUMERIC-BOUND"
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "damage",
    [
        {"reviewed_by": ""},
        {"reviewed_on": None},
        {"run_command": 7},
        {"checkpoint_sha256": "f" * 64},
        {"roi_manifest_sha256": "f" * 64},
        {"instrument_fingerprint": "f" * 64},
    ],
)
def test_a_receipt_that_is_empty_or_names_other_data_does_not_authenticate(damage: dict) -> None:
    import json

    guard = _guard()
    doc = json.loads(
        (Path(__file__).parent / "reference_outputs" / "gui_roi_counts.json").read_text("utf-8")
    )
    state = guard.acceptance_state(
        {**_full_baseline(doc), "execution_receipt": {**RECEIPT, **damage}}
    )
    assert state.startswith("NUMERIC-UNAUTHENTICATED"), state


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad",
    [
        {"errors": {}},
        {"errors": {"roi_A": {}}},
        {"error_tolerance_hz": float("nan")},
        {"error_tolerance_hz": -1},
        {"reference_origin": None},
        {"checkpoint_sha256": None},
    ],
)
def test_an_incomplete_or_malformed_baseline_stays_count_only(bad: dict) -> None:
    import json

    guard = _guard()
    doc = json.loads(
        (Path(__file__).parent / "reference_outputs" / "gui_roi_counts.json").read_text("utf-8")
    )
    mixed = {**_full_baseline(doc), "execution_receipt": RECEIPT, **bad}
    for key, value in bad.items():
        if value is None:
            mixed.pop(key)
    assert guard.acceptance_state(mixed).startswith("COUNT-ONLY")
