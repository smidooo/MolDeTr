"""`scripts/pip_audit_ratchet.py` fails the audit lane only on a genuinely new finding.

`security.yml`'s dependency-audit step was `continue-on-error: true` while the noise floor was
unmeasured (see `tests/test_security_workflow.py`). It is measured now: four non-`pull_request`
runs since #49 fixed the pip-audit flags (`82d39fb`, 2026-08-08) all report the identical
`setuptools 79.0.1 PYSEC-2026-3447`. This module is the comparator that lets the lane go red on
anything NOT already in `.github/pip-audit-baseline.json`, mirroring the `coverage (ratcheted)`
idiom in `ci.yml` rather than the all-or-nothing choice between permanently advisory and an
allowlist nobody revisits.

The seeded-defect tests are the point of this file: a comparator nobody has seen return non-zero is
not a comparator, and this repo has shipped exactly that guard once already (#49). The
dependency-count floor tests close a second instance of the same defect class found in review: the
original discriminator asked only "is `dependencies` a key", which a broken audit that resolves
nothing still satisfies -- and an empty result set makes every baseline entry look STALE (fixed) by
construction, not obviously broken.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.pip_audit_ratchet import compare, main

REPO = Path(__file__).resolve().parent.parent
BASELINE_PATH = REPO / ".github" / "pip-audit-baseline.json"


def _audit(*deps: dict) -> dict:
    return {"dependencies": list(deps), "fixes": []}


def _resolved(name: str, version: str = "1.0.0", vuln_ids: tuple[str, ...] = ()) -> dict:
    return {
        "name": name,
        "version": version,
        "vulns": [{"id": vid, "fix_versions": []} for vid in vuln_ids],
    }


def _skipped(name: str, reason: str = "distribution marked as editable") -> dict:
    return {"name": name, "skip_reason": reason}


def _baseline(*entries: dict) -> dict:
    return {"entries": list(entries)}


def _padding(n: int = 25) -> list[dict]:
    """Enough clean, unrelated dependencies to clear the resolved-dependency floor.

    The real audited environment is torch plus `[dev,app,eval]` -- hundreds of distributions -- so
    any test exercising ordinary pair logic (as opposed to the floor itself) needs a payload that
    does not accidentally trip the floor check for the wrong reason.
    """
    return [_resolved(f"padding-pkg-{i}") for i in range(n)]


@pytest.mark.unit
def test_finding_covered_by_baseline_passes(capsys):
    audit = _audit(_resolved("setuptools", "79.0.1", ("PYSEC-2026-3447",)), *_padding())
    baseline = _baseline({"package": "setuptools", "id": "PYSEC-2026-3447", "note": "known"})
    assert compare(audit, baseline) == 0
    out = capsys.readouterr().out
    assert "BASELINE  setuptools PYSEC-2026-3447" in out


@pytest.mark.unit
def test_a_pair_not_in_the_baseline_fails():
    """The seeded defect: a new advisory the baseline has never seen must fail the run."""
    audit = _audit(_resolved("setuptools", "79.0.1", ("PYSEC-2026-3447",)), *_padding())
    assert compare(audit, _baseline()) == 1


@pytest.mark.unit
def test_new_pair_is_reported_even_alongside_a_known_one(capsys):
    audit = _audit(
        _resolved("setuptools", "79.0.1", ("PYSEC-2026-3447",)),
        _resolved("urllib3", "2.0.0", ("GHSA-fake-0000",)),
        *_padding(),
    )
    baseline = _baseline({"package": "setuptools", "id": "PYSEC-2026-3447", "note": "known"})
    assert compare(audit, baseline) == 1
    out = capsys.readouterr().out
    assert "NEW       urllib3 GHSA-fake-0000" in out


@pytest.mark.unit
def test_stale_baseline_entry_does_not_fail_but_is_reported(capsys):
    """A vulnerability that stopped appearing is good news, not a build break -- as long as the
    audit that no longer reports it plainly still ran against a real tree (see the floor tests)."""
    baseline = _baseline({"package": "setuptools", "id": "PYSEC-2026-3447", "note": "known"})
    assert compare(_audit(*_padding()), baseline) == 0
    out = capsys.readouterr().out
    assert "STALE     setuptools PYSEC-2026-3447" in out


@pytest.mark.unit
def test_skipped_dependency_has_no_vulns_key_and_is_ignored():
    """`--skip-editable` entries carry no `vulns` key at all (pip-audit 2.10.1 schema, verified
    against `pip_audit/_format/json.py`) -- `.get("vulns", [])` must not KeyError on them."""
    audit = _audit(_skipped("moldetr"), *_padding())
    assert compare(audit, _baseline()) == 0


@pytest.mark.unit
def test_resolved_dependency_with_zero_vulns_is_not_a_pair():
    audit = _audit(_resolved("requests", "2.31.0", ()), *_padding())
    assert compare(audit, _baseline()) == 0


@pytest.mark.unit
def test_skips_cannot_inflate_the_audited_dependency_floor() -> None:
    audit = _audit(_resolved("one-real-package"), *[_skipped("moldetr") for _ in range(25)])
    assert compare(audit, _baseline()) == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "name,reason",
    [
        ("other-project", "distribution marked as editable"),
        ("moldetr", "Dependency not found on PyPI"),
        ("torch", "Dependency not found on PyPI"),
    ],
)
def test_unexpected_skips_fail_even_with_a_full_audit(name: str, reason: str) -> None:
    assert compare(_audit(_skipped(name, reason), *_padding()), _baseline()) == 1


@pytest.mark.unit
def test_duplicate_distributions_cannot_inflate_the_audit_floor() -> None:
    assert compare(_audit(*[_resolved("same-package")] * 25), _baseline()) == 1


@pytest.mark.unit
def test_committed_baseline_parses_and_every_entry_is_shaped_correctly():
    """`.github/pip-audit-baseline.json` must exist and be well-formed for the CI step to use it."""
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    assert baseline["entries"], "baseline has no entries -- nothing to ratchet against yet"
    for entry in baseline["entries"]:
        assert entry["package"], "a baseline entry is missing 'package'"
        assert entry["id"], "a baseline entry is missing 'id'"
        assert entry["note"], "a baseline entry is missing a dated rationale in 'note'"


@pytest.mark.unit
def test_committed_baseline_covers_the_measured_pillow_finding():
    """This is the specific floor measured 2026-12-22 (issue #115: unpatched Pillow 13.0.0
    PIL.ImageMath TIFF CVE-2026-137940; earlier setuptools PYSEC-2026-3447 was resolved upstream
    and pruned); a baseline that drifts away from it would fail the ratchet on a known-accepted pair."""
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    pairs = {(e["package"], e["id"]) for e in baseline["entries"]}
    assert ("pillow", "CVE-2026-137940") in pairs


@pytest.mark.unit
def test_an_empty_dependency_list_fails_rather_than_reporting_a_clean_run():
    """The output-shape discriminator in security.yml only checks that `dependencies` is a KEY; it
    says nothing about whether the audit actually resolved the real tree (torch + [dev,app,eval],
    hundreds of distributions). Without this floor, a broken install that produces
    `{"dependencies": []}` reports every baseline entry as STALE and exits 0 -- a false green
    indistinguishable from a genuinely fixed vulnerability. This is the exact defect class (`#43`)
    the ratchet exists to remove; a ratchet that reintroduces it for the empty case is not a fix.
    """
    baseline = _baseline({"package": "setuptools", "id": "PYSEC-2026-3447", "note": "known"})
    assert compare(_audit(), baseline) == 1


@pytest.mark.unit
def test_missing_dependencies_key_also_fails(capsys):
    """`.get("dependencies", [])` must not treat an absent key the same as "nothing to report"."""
    assert compare({"fixes": []}, _baseline()) == 1
    assert "did not resolve" in capsys.readouterr().out


@pytest.mark.unit
def test_a_real_run_with_many_resolved_dependencies_is_not_penalised():
    """The floor must not fire on a normal, healthy audit -- only on a suspiciously empty one."""
    audit = _audit(_resolved("setuptools", "79.0.1", ("PYSEC-2026-3447",)), *_padding())
    baseline = _baseline({"package": "setuptools", "id": "PYSEC-2026-3447", "note": "known"})
    assert compare(audit, baseline) == 0


@pytest.mark.unit
def test_baseline_package_name_is_canonicalised_against_a_non_canonical_entry(capsys):
    """pip-audit reports PEP 503 canonical names (lowercase, `-`-separated) -- verified against
    `pip_audit/_format/json.py` 2.10.1. A human hand-editing the baseline after a red run is exactly
    who is told to write `PyYAML` or `zope.interface` verbatim; the comparator must still match."""
    audit = _audit(_resolved("zope.interface", "5.0", ("GHSA-fake-1111",)), *_padding())
    baseline = _baseline({"package": "Zope.Interface", "id": "GHSA-fake-1111", "note": "known"})
    assert compare(audit, baseline) == 0
    assert "BASELINE" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------
# Inventory completeness: the audit must cover exactly the distributions that are installed.
#
# The floor above only counts: with 25 audited packages, a run that silently dropped a 26th still
# passes. `--inventory` closes that. It is a JSON list in the native `pip list --format json` /
# `uv pip list --format json` shape (`name`, `version`, optional `editable_project_location`),
# captured from the exact environment that was audited (`scripts/audit_inventory.py`).
# ---------------------------------------------------------------------------------------------


def _inv(name: str, version: str = "1.0.0", editable: bool = False) -> dict:
    entry: dict = {"name": name, "version": version}
    if editable:
        entry["editable_project_location"] = "/work/moldetr"
    return entry


def _world(*extra: dict, n: int = 25) -> tuple[dict, list[dict]]:
    """A consistent (audit, inventory) pair: n clean packages, `extra`, the editable self-install."""
    resolved = [*_padding(n), *extra]
    inventory = [_inv(d["name"], d["version"]) for d in resolved]
    inventory.append(_inv("moldetr", "1.4.2", editable=True))
    return _audit(_skipped("moldetr"), *resolved), inventory


def _lines(out: str, word: str) -> list[str]:
    return [line for line in out.splitlines() if line.startswith(word)]


@pytest.mark.unit
def test_inventory_positive_control_complete_audit_passes_including_cpu_local_version(capsys):
    """The control that makes every rejection below meaningful: a faithful audit is accepted."""
    audit, inventory = _world(_resolved("torch", "2.15.0+cpu"))
    assert compare(audit, _baseline(), inventory=inventory) == 0
    assert not _lines(capsys.readouterr().out, "OMITTED")


@pytest.mark.unit
def test_inventory_rejects_an_omitted_package_even_when_many_remain(capsys):
    audit, inventory = _world()
    audit["dependencies"] = [d for d in audit["dependencies"] if d["name"] != "padding-pkg-3"]
    assert len(audit["dependencies"]) > 20  # the count-only floor alone would pass this
    assert compare(audit, _baseline(), inventory=inventory) == 1
    assert any("padding-pkg-3" in line for line in _lines(capsys.readouterr().out, "OMITTED"))


@pytest.mark.unit
def test_inventory_rejects_an_audited_package_that_is_not_installed(capsys):
    audit, inventory = _world()
    audit["dependencies"].append(_resolved("ghost-package"))
    assert compare(audit, _baseline(), inventory=inventory) == 1
    assert any("ghost-package" in line for line in _lines(capsys.readouterr().out, "EXTRA"))


@pytest.mark.unit
@pytest.mark.parametrize(
    "installed,audited",
    [("2.15.0+cpu", "2.15.0"), ("2.15.0", "2.15.0+cpu"), ("1.0.0", "1.0.1")],
)
def test_inventory_rejects_version_mismatches_including_cpu_local_suffix(
    installed: str, audited: str, capsys
) -> None:
    audit, inventory = _world(_resolved("torch", audited))
    for entry in inventory:
        if entry["name"] == "torch":
            entry["version"] = installed
    assert compare(audit, _baseline(), inventory=inventory) == 1
    assert any("torch" in line for line in _lines(capsys.readouterr().out, "VERSION"))


@pytest.mark.unit
def test_inventory_names_are_canonicalised_before_comparison():
    """`pip list` prints `PyYAML`; pip-audit prints `pyyaml`. Same distribution, not a mismatch."""
    audit, inventory = _world(_resolved("zope-interface", "5.0"))
    inventory = [e for e in inventory if e["name"] != "zope-interface"]
    inventory.append(_inv("Zope.Interface", "5.0"))
    assert compare(audit, _baseline(), inventory=inventory) == 0


@pytest.mark.unit
def test_inventory_duplicates_and_canonical_collisions_are_rejected():
    audit, inventory = _world(_resolved("foo-bar", "1.0.0"))
    assert compare(audit, _baseline(), inventory=[*inventory, _inv("foo-bar")]) == 1
    assert compare(audit, _baseline(), inventory=[*inventory, _inv("Foo_Bar")]) == 1


@pytest.mark.unit
def test_audit_side_canonical_collisions_are_rejected():
    audit, inventory = _world(_resolved("foo-bar", "1.0.0"))
    audit["dependencies"].append(_resolved("Foo_Bar", "1.0.0"))
    assert compare(audit, _baseline(), inventory=inventory) == 1


_BAD_ENTRIES = [
    pytest.param({"version": "1.0.0"}, id="no-name"),
    pytest.param({"name": "", "version": "1.0.0"}, id="empty-name"),
    pytest.param({"name": "x"}, id="no-version"),
    pytest.param({"name": "x", "version": ""}, id="empty-version"),
    pytest.param({"name": 3, "version": "1.0.0"}, id="non-string-name"),
    pytest.param({"name": "x", "version": 1.0}, id="non-string-version"),
    pytest.param({"name": "x", "version": "1", "editable_project_location": 5}, id="bad-editable"),
    pytest.param("x==1.0.0", id="not-an-object"),
    pytest.param({"name": None, "version": None}, id="null-metadata"),
]


@pytest.mark.unit
@pytest.mark.parametrize("bad", _BAD_ENTRIES)
def test_inventory_rejects_malformed_distribution_entries(bad) -> None:
    audit, inventory = _world()
    assert compare(audit, _baseline(), inventory=[*inventory, bad]) == 1


@pytest.mark.unit
@pytest.mark.parametrize("inventory", [[], {"name": "x"}, "text", None])
def test_inventory_rejects_an_empty_or_non_list_inventory(inventory) -> None:
    audit, _ = _world()
    assert compare(audit, _baseline(), inventory=inventory) == 1


@pytest.mark.unit
def test_inventory_requires_exactly_one_editable_moldetr_self_install() -> None:
    audit, inventory = _world()
    without = [e for e in inventory if e["name"] != "moldetr"]
    assert compare(audit, _baseline(), inventory=without) == 1
    plain = [*without, _inv("moldetr", "1.4.2", editable=False)]
    assert compare(audit, _baseline(), inventory=plain) == 1
    other_editable = [*inventory, _inv("other-project", "1.0.0", editable=True)]
    assert compare(audit, _baseline(), inventory=other_editable) == 1


@pytest.mark.unit
def test_inventory_rejects_a_missing_or_repeated_moldetr_skip() -> None:
    audit, inventory = _world()
    no_skip = {
        **audit,
        "dependencies": [d for d in audit["dependencies"] if "skip_reason" not in d],
    }
    assert compare(no_skip, _baseline(), inventory=inventory) == 1
    twice = {**audit, "dependencies": [*audit["dependencies"], _skipped("moldetr")]}
    assert compare(twice, _baseline(), inventory=inventory) == 1
    assert compare(twice, _baseline()) == 1  # repeated skips are wrong with or without inventory


@pytest.mark.unit
def test_inventory_rejects_moldetr_audited_as_a_resolved_dependency() -> None:
    audit, inventory = _world()
    audit["dependencies"].append(_resolved("moldetr", "1.4.2"))
    assert compare(audit, _baseline(), inventory=inventory) == 1


_FINDING = ("setuptools", "79.0.1", ("PYSEC-2026-3447",))
_KNOWN = {"package": "setuptools", "id": "PYSEC-2026-3447", "note": "known"}


@pytest.mark.unit
@pytest.mark.parametrize("status", [0, 2, 3, 127, -1, 255, "1", True, None])
def test_audit_status_outside_clean_or_findings_is_rejected_on_a_clean_audit(status) -> None:
    audit, inventory = _world()
    expected = 0 if status in (0, None) and status is not True else 1
    assert compare(audit, _baseline(), inventory=inventory, audit_status=status) == expected


@pytest.mark.unit
@pytest.mark.parametrize("status", [2, 3, 127, 255, 0])
def test_audit_status_other_than_one_is_rejected_when_findings_exist(status) -> None:
    audit, inventory = _world(_resolved(*_FINDING))
    assert compare(audit, _baseline(_KNOWN), inventory=inventory, audit_status=status) == 1


@pytest.mark.unit
def test_audit_status_one_with_covered_findings_is_the_documented_findings_outcome() -> None:
    audit, inventory = _world(_resolved(*_FINDING))
    assert compare(audit, _baseline(_KNOWN), inventory=inventory, audit_status=1) == 0


@pytest.mark.unit
def test_audit_status_one_without_any_finding_is_a_masked_tool_failure() -> None:
    audit, inventory = _world()
    assert compare(audit, _baseline(), inventory=inventory, audit_status=1) == 1


def _write(tmp_path: Path, name: str, payload) -> Path:
    path = tmp_path / name
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8")
    return path


def _argv(tmp_path: Path, audit, inventory, status: str | None = "0\n") -> list[str]:
    argv = [str(_write(tmp_path, "audit.json", audit))]
    argv += ["--baseline", str(_write(tmp_path, "baseline.json", _baseline()))]
    if inventory is not None:
        argv += ["--inventory", str(_write(tmp_path, "inventory.json", inventory))]
    if status is not None:
        argv += ["--audit-status-file", str(_write(tmp_path, "status.txt", status))]
    return argv


@pytest.mark.unit
def test_main_accepts_a_complete_ci_style_invocation(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    audit, inventory = _world()
    assert main(_argv(tmp_path, audit, inventory)) == 0


@pytest.mark.unit
@pytest.mark.parametrize("drop", ["inventory", "status"])
def test_main_requires_inventory_and_status_in_github_actions(tmp_path, monkeypatch, drop) -> None:
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    audit, inventory = _world()
    argv = _argv(
        tmp_path,
        audit,
        None if drop == "inventory" else inventory,
        None if drop == "status" else "0\n",
    )
    with pytest.raises(SystemExit) as raised:
        main(argv)
    assert raised.value.code not in (0, None)


@pytest.mark.unit
def test_main_keeps_the_legacy_invocation_outside_github_actions(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    audit, _ = _world()
    assert main(_argv(tmp_path, audit, None, status=None)) == 0


@pytest.mark.unit
@pytest.mark.parametrize("content", ["2\n", "", "abc", "0 1", "-1", " \n", "00"])
def test_main_rejects_a_bad_status_file(tmp_path, monkeypatch, content) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    audit, inventory = _world()
    assert main(_argv(tmp_path, audit, inventory, status=content)) == 1


@pytest.mark.unit
def test_main_rejects_a_missing_status_file(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    audit, inventory = _world()
    argv = _argv(tmp_path, audit, inventory, status=None)
    assert main([*argv, "--audit-status-file", str(tmp_path / "absent.txt")]) == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "raw", ["", "{", "[1, 2]", '{"dependencies": "x"}', '{"dependencies": [1]}']
)
def test_main_reports_unreadable_audit_json_as_failure_not_a_traceback(
    tmp_path, monkeypatch, raw
) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    _, inventory = _world()
    assert main(_argv(tmp_path, raw, inventory)) == 1


@pytest.mark.unit
@pytest.mark.parametrize("raw", ["", "{", "not json"])
def test_main_reports_unreadable_inventory_json_as_failure(tmp_path, monkeypatch, raw) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    audit, _ = _world()
    assert main(_argv(tmp_path, audit, raw)) == 1


@pytest.mark.unit
def test_main_reports_a_missing_inventory_file_as_failure(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    audit, inventory = _world()
    argv = _argv(tmp_path, audit, inventory)
    argv[argv.index("--inventory") + 1] = str(tmp_path / "absent-inventory.json")
    assert main(argv) == 1


# ---------------------------------------------------------------------------------------------
# Added after a kill-check (neutralise one check, expect a red test) found these unpinned.
# ---------------------------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("location", [5, "", None, ["x"]])
def test_inventory_rejects_a_bad_editable_location_on_the_self_install_itself(location) -> None:
    """Checked on `moldetr` itself: on any other name the editable-set rule would reject first."""
    audit, inventory = _world()
    for entry in inventory:
        if entry["name"] == "moldetr":
            entry["editable_project_location"] = location
    assert compare(audit, _baseline(), inventory=inventory) == 1


@pytest.mark.unit
def test_a_boolean_status_is_not_the_integer_findings_status() -> None:
    audit, inventory = _world(_resolved(*_FINDING))
    assert compare(audit, _baseline(_KNOWN), inventory=inventory, audit_status=True) == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "vulns",
    [
        pytest.param(None, id="null"),
        pytest.param("CVE-1", id="string"),
        pytest.param([1], id="not-an-object"),
        pytest.param([{}], id="no-id"),
        pytest.param([{"id": ""}], id="empty-id"),
        pytest.param([{"id": 5}], id="non-string-id"),
    ],
)
def test_a_malformed_vulns_list_fails_cleanly_instead_of_raising(vulns) -> None:
    audit, _ = _world()
    audit["dependencies"][1]["vulns"] = vulns
    assert compare(audit, _baseline()) == 1


@pytest.mark.unit
def test_a_resolved_dependency_without_a_vulns_key_is_rejected() -> None:
    audit, _ = _world()
    del audit["dependencies"][1]["vulns"]
    assert compare(audit, _baseline()) == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "baseline",
    [
        pytest.param(None, id="null"),
        pytest.param([], id="list"),
        pytest.param({}, id="no-entries"),
        pytest.param({"entries": 5}, id="entries-not-a-list"),
        pytest.param({"entries": [1]}, id="entry-not-an-object"),
        pytest.param({"entries": [{"package": "x"}]}, id="no-id"),
        pytest.param({"entries": [{"package": "", "id": "A"}]}, id="empty-package"),
        pytest.param({"entries": [{"package": "x", "id": 3}]}, id="non-string-id"),
    ],
)
def test_a_malformed_baseline_fails_cleanly_instead_of_raising(baseline) -> None:
    audit, _ = _world()
    assert compare(audit, baseline) == 1


@pytest.mark.unit
@pytest.mark.parametrize("raw", ["", "{", "[]", '{"entries": 5}'])
def test_main_reports_a_bad_baseline_file_as_failure(tmp_path, monkeypatch, raw) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    audit, inventory = _world()
    argv = _argv(tmp_path, audit, inventory)
    argv[argv.index("--baseline") + 1] = str(_write(tmp_path, "bad-baseline.json", raw))
    assert main(argv) == 1
