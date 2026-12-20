"""Diff a `pip-audit` JSON run against a committed baseline; fail only on a genuinely new finding.

    python scripts/pip_audit_ratchet.py <audit.json> [--baseline PATH]
        [--inventory PATH] [--audit-status-file PATH]

Why a ratchet rather than leaving `security.yml`'s dependency-audit step permanently
`continue-on-error: true`, and why not `--strict`: `--strict` cannot coexist with this project's
editable self-install (`tests/test_security_workflow.py`), and leaving the step advisory forever is
the cargo-cult outcome CLAUDE.md names for it. The noise floor was measured 2026-08-27 from four
non-`pull_request` Security runs after #49 fixed the pip-audit flags: all four report the identical
`setuptools 79.0.1 PYSEC-2026-3447`. This is the middle path -- mirroring the `coverage (ratcheted)`
job in `ci.yml` -- fail on anything the baseline has not already recorded and reviewed.

Baseline schema, `.github/pip-audit-baseline.json`::

    {"entries": [{"package": "<name>", "id": "<vuln id>", "note": "<dated rationale>"}]}

`package` must be the name exactly as `pip-audit --format json` reports it: pip-audit canonicalises
per PEP 503 (lowercase, `-` separators) -- verified against `pip_audit/_format/json.py` at the
currently-shipping 2.10.1, `_format_dep` writes `dep.canonical_name`.

Completeness (`--inventory`). The advisory comparison above only sees what pip-audit chose to
report; a count floor cannot tell "audited 300 of 300" from "audited 299 of 300". `--inventory` is
a JSON list in the native `pip list --format json` shape, captured by `scripts/audit_inventory.py`
from the exact environment that was audited. The audit must then cover the same set: every
installed distribution at the same exact version (so `torch 2.15.0+cpu` is not satisfied by `torch
2.15.0`), nothing extra, no duplicates or canonical-name collisions, no malformed entry, and
exactly one skip: the editable `moldetr` self-install, which must be the inventory's only editable
distribution. Outside GitHub Actions the flag is optional so local runs and the legacy
`compare(audit, baseline)` call keep working. Inside it (`GITHUB_ACTIONS=true`) both `--inventory`
and `--audit-status-file` are required: a workflow that drops them fails here, not silently.

Exit status (`--audit-status-file`). pip-audit documents 0 = no known vulnerabilities and
1 = vulnerabilities found. The workflow records the real status in a file; anything else (2 for a
usage error, 127, 255, a signal) is a failed tool, not a result. The status must also agree with
the JSON: 0 with findings, or 1 with none, is a masked failure and is rejected.

Exit codes: 0 if every `(package, id)` pair in the audit is covered by the baseline and every check
above passes; 1 otherwise (2 for a flag required in CI but missing). A baseline entry that no longer
appears in the audit is printed as STALE but does NOT fail the run -- a fixed vulnerability is good
news, not a build break; pruning a stale entry is left to a human reviewing the printed line.

Limits: this verifies package-version advisories only (docs/maintenance/security-blockers.md). It
does not verify binary integrity, cannot know the inventory came from the audited interpreter unless
the workflow runs both there (`tests/test_security_workflow.py` pins the order), and compares
versions as exact strings.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

Pair = tuple[str, str]

#: The audited environment is torch plus `[dev,app,eval]` -- hundreds of distributions. Below this
#: many resolved entries, the audit did not run against the real tree (a broken install, a
#: resolver that silently found nothing), and reporting "0 findings" for that as a clean pass would
#: recreate defect #43 one layer down: a guard reporting green while performing none of its work.
#: Picked well under the real count so it never fires on a healthy run; not tied to an exact
#: dependency count because that count drifts with every new pinned dependency.
MIN_EXPECTED_DEPENDENCIES = 20

SELF_NAME = "moldetr"
SELF_SKIP_REASON = "distribution marked as editable"
#: pip-audit's documented outcomes: 0 = no known vulnerabilities, 1 = vulnerabilities found.
CLEAN_STATUS, FINDINGS_STATUS = 0, 1

#: Distinguishes "no inventory supplied" (legacy call) from a supplied-but-null one.
_ABSENT: Any = object()


def _canonical(name: str) -> str:
    """PEP 503 canonicalisation: lowercase, runs of `-`/`_`/`.` collapsed to a single `-`.

    pip-audit reports dependency names this way -- verified against `pip_audit/_format/json.py`
    2.10.1, `_format_dep` writes `dep.canonical_name`. Applying it to the baseline side too means a
    human hand-adding an entry after a red run (told to write the name pip-audit printed) does not
    silently fail to match because they wrote `PyYAML` or `zope.interface` instead of the
    canonical form.
    """
    return re.sub(r"[-_.]+", "-", name).lower()


def _pairs_from_audit(audit: dict[str, Any]) -> set[Pair]:
    """`(package, vuln id)` pairs from a `pip-audit --format json` payload.

    A skipped dependency (e.g. `--skip-editable`) has no `vulns` key at all -- confirmed against
    `pip_audit/_format/json.py` 2.10.1, where a skipped entry is `{"name", "skip_reason"}` only.
    `.get("vulns", [])` treats that the same as a resolved dependency with zero vulnerabilities,
    which is the correct behaviour either way: no pair to report.
    """
    pairs: set[Pair] = set()
    for dep in audit.get("dependencies", []):
        for vuln in dep.get("vulns", []):
            pairs.add((_canonical(dep["name"]), vuln["id"]))
    return pairs


def _pairs_from_baseline(baseline: Any) -> set[Pair] | None:
    """`(package, id)` pairs the baseline accepts, or None (after printing why) if malformed."""
    entries = baseline.get("entries") if isinstance(baseline, dict) else None
    if not isinstance(entries, list) or not all(
        isinstance(e, dict)
        and all(isinstance(e.get(k), str) and e[k].strip() for k in ("package", "id"))
        for e in entries
    ):
        print("the baseline must be {'entries': [{'package': str, 'id': str, ...}, ...]}")
        return None
    return {(_canonical(entry["package"]), entry["id"]) for entry in entries}


def _name_of(entry: dict[str, Any]) -> str:
    name = entry.get("name")
    return _canonical(name) if isinstance(name, str) else ""


def _vulns_are_valid(vulns: Any) -> bool:
    return isinstance(vulns, list) and all(
        isinstance(v, dict) and isinstance(v.get("id"), str) and v["id"] for v in vulns
    )


def _is_valid_resolved(dep: dict[str, Any], name: str, seen: set[str]) -> bool:
    version = dep.get("version")
    valid_version = isinstance(version, str) and bool(version)
    return bool(name) and name not in seen and valid_version and _vulns_are_valid(dep.get("vulns"))


def _audited_dependencies(audit: dict[str, Any]) -> tuple[list[dict[str, Any]], int] | None:
    """Resolved dependencies and the number of allowed self-install skips, or None if broken."""
    dependencies = audit.get("dependencies", [])
    if not isinstance(dependencies, list) or not all(isinstance(d, dict) for d in dependencies):
        print("the audit's 'dependencies' is not a list of objects")
        return None
    resolved: list[dict[str, Any]] = []
    seen: set[str] = set()
    skips = 0
    for dep in dependencies:
        name = _name_of(dep)
        reason = dep.get("skip_reason")
        if reason is not None:
            print(f"SKIPPED   {name} {reason}")
            skips += 1
            if name != SELF_NAME or reason != SELF_SKIP_REASON or skips > 1:
                print("unexpected or repeated skipped dependency: the audit is incomplete")
                return None
            continue
        if not _is_valid_resolved(dep, name, seen):
            print(f"invalid or duplicate audited dependency: {name!r}")
            return None
        seen.add(name)
        resolved.append(dep)
    print(f"actually audited dependencies: {len(resolved)}")
    if len(resolved) < MIN_EXPECTED_DEPENDENCIES:
        print(
            f"the audit did not resolve a real dependency tree: only {len(resolved)} "
            f"distribution(s) reported, expected at least {MIN_EXPECTED_DEPENDENCIES}. Treating "
            "this as a broken audit, not a clean one -- see MIN_EXPECTED_DEPENDENCIES in "
            "scripts/pip_audit_ratchet.py."
        )
        return None
    return resolved, skips


def _inventory_entry_problem(entry: Any) -> str | None:
    """Why one inventory entry is malformed, or None."""
    if not isinstance(entry, dict):
        return "not an object"
    for key in ("name", "version"):
        value = entry.get(key)
        if not isinstance(value, str) or not value.strip():
            return f"{key!r} is missing, empty or not a string"
    location = entry.get("editable_project_location")
    if "editable_project_location" in entry and (not isinstance(location, str) or not location):
        return "'editable_project_location' is present but not a non-empty string"
    return None


def _parse_inventory(inventory: Any) -> dict[str, str] | None:
    """Installed non-editable distributions as {canonical name: version}, or None if unusable."""
    if not isinstance(inventory, list):
        print("the inventory is not a JSON list")
        return None
    installed: dict[str, str] = {}
    editable: list[str] = []
    ok = True
    for entry in inventory:
        problem = _inventory_entry_problem(entry)
        if problem:
            print(f"INVENTORY malformed entry {entry!r}: {problem}")
            ok = False
            continue
        name = _canonical(entry["name"])
        if name in installed or name in editable:
            print(f"INVENTORY duplicate or colliding distribution: {name!r}")
            ok = False
        elif "editable_project_location" in entry:
            editable.append(name)
        else:
            installed[name] = entry["version"]
    if editable != [SELF_NAME]:
        print(f"INVENTORY needs exactly one editable distribution, {SELF_NAME!r}; got {editable}")
        ok = False
    return installed if ok else None


def _check_inventory(resolved: list[dict[str, Any]], skips: int, inventory: Any) -> bool:
    """True iff the audit covers exactly the installed distributions."""
    installed = _parse_inventory(inventory)
    if installed is None:
        return False
    ok = True
    if skips != 1:
        print(f"expected exactly one skipped {SELF_NAME!r} self-install in the audit, saw {skips}")
        ok = False
    audited = {_name_of(dep): dep["version"] for dep in resolved}
    for name in sorted(installed.keys() - audited.keys()):
        print(f"OMITTED   {name} {installed[name]}  (installed, absent from the audit)")
        ok = False
    for name in sorted(audited.keys() - installed.keys()):
        print(f"EXTRA     {name} {audited[name]}  (audited, not installed)")
        ok = False
    for name in sorted(installed.keys() & audited.keys()):
        if installed[name] != audited[name]:
            print(f"VERSION   {name} installed {installed[name]} audited {audited[name]}")
            ok = False
    return ok


def _check_status(audit_status: Any, found: set[Pair]) -> bool:
    """True iff the recorded pip-audit exit status is a documented outcome that matches the JSON."""
    if audit_status is None:
        return True
    if type(audit_status) is not int or audit_status not in (CLEAN_STATUS, FINDINGS_STATUS):
        print(
            f"pip-audit exited {audit_status!r}; only {CLEAN_STATUS} (clean) and "
            f"{FINDINGS_STATUS} (findings) are documented outcomes: anything else is a failed tool"
        )
        return False
    if audit_status == CLEAN_STATUS and found:
        print("pip-audit exited 0 (clean) but its JSON lists findings: the two disagree")
        return False
    if audit_status == FINDINGS_STATUS and not found:
        print("pip-audit exited 1 (findings) but its JSON lists none: a masked tool failure")
        return False
    return True


def compare(
    audit: dict[str, Any],
    baseline: Any,
    inventory: Any = _ABSENT,
    audit_status: int | None = None,
) -> int:
    """Print every pair's status and return the process exit code.

    Per-pair printing, not one aggregate line: a single "N covered / M new" summary would hide
    exactly which advisory is new, which is the number that matters when this fails.

    `inventory` and `audit_status` are optional so the original `compare(audit, baseline)` call
    keeps its meaning; `None` for `inventory` is a supplied-but-invalid value, not an absent one.
    """
    if not isinstance(audit, dict):
        print("the audit JSON is not an object")
        return 1
    audited = _audited_dependencies(audit)
    if audited is None:
        return 1
    resolved, skips = audited
    complete = inventory is _ABSENT or _check_inventory(resolved, skips, inventory)

    found = _pairs_from_audit(audit)
    known = _pairs_from_baseline(baseline)
    if known is None:
        return 1
    status_ok = _check_status(audit_status, found)

    new = sorted(found - known)
    for package, vuln_id in sorted(found & known):
        print(f"BASELINE  {package} {vuln_id}")
    for package, vuln_id in sorted(known - found):
        print(f"STALE     {package} {vuln_id}  (in baseline, not in this run -- consider pruning)")
    for package, vuln_id in new:
        print(f"NEW       {package} {vuln_id}  (not in .github/pip-audit-baseline.json)")

    if new:
        print(
            f"\n{len(new)} advisory pair(s) not covered by the baseline. Review and either fix "
            "the dependency or add a reviewed, dated entry to .github/pip-audit-baseline.json."
        )
    if new or not complete or not status_ok:
        return 1
    print(f"\nall {len(found)} advisory pair(s) from this run are covered by the baseline.")
    return 0


def _load_json(path: Path, label: str) -> tuple[bool, Any]:
    """(ok, parsed). A failure prints why plus the start of the file, never a traceback."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"cannot read the {label} {path}: {exc}")
        return False, None
    try:
        return True, json.loads(text)
    except ValueError as exc:
        print(f"the {label} {path} is not valid JSON ({exc}); it starts with: {text[:500]!r}")
        return False, None


def _read_status(path: Path) -> int | None:
    """The recorded pip-audit exit status, or None (after printing why) if the file is unusable."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"cannot read the audit status file {path}: {exc}")
        return None
    match = re.fullmatch(r"(0|-?[1-9][0-9]*)\r?\n?", text)
    if match is None:
        print(f"the audit status file {path} must hold one integer, got {text!r}")
        return None
    return int(match.group(1))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("audit_json", type=Path, help="path to `pip-audit --format json` output")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path(__file__).resolve().parent.parent / ".github" / "pip-audit-baseline.json",
        help="the reviewed baseline to ratchet against (default: .github/pip-audit-baseline.json)",
    )
    parser.add_argument(
        "--inventory",
        type=Path,
        help="installed-distribution inventory from scripts/audit_inventory.py; required in CI",
    )
    parser.add_argument(
        "--audit-status-file",
        type=Path,
        help="file holding pip-audit's exit status (0 or 1 are documented); required in CI",
    )
    return parser


def _require_ci_flags(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """In GitHub Actions the completeness inputs are mandatory: dropping them must not pass."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    flags = {"--inventory": args.inventory, "--audit-status-file": args.audit_status_file}
    missing = [flag for flag, value in flags.items() if value is None]
    if missing:
        parser.error(
            f"{' and '.join(missing)} required in GitHub Actions (see the module docstring)"
        )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _require_ci_flags(parser, args)

    ok_audit, audit = _load_json(args.audit_json, "audit JSON")
    ok_baseline, baseline = _load_json(args.baseline, "baseline")
    inventory, ok_inventory = _ABSENT, True
    if args.inventory is not None:
        ok_inventory, inventory = _load_json(args.inventory, "inventory")
    status, ok_status = None, True
    if args.audit_status_file is not None:
        status = _read_status(args.audit_status_file)
        ok_status = status is not None
    if not (ok_audit and ok_baseline and ok_inventory and ok_status):
        return 1
    return compare(audit, baseline, inventory, status)


if __name__ == "__main__":
    sys.exit(main())
