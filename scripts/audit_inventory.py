"""Record the installed distributions of THIS interpreter, for the pip-audit completeness check.

    python scripts/audit_inventory.py <inventory.json>

`security.yml` runs this immediately after installing the audited environment and before
`pip-audit`, in the same interpreter, then hands the file to `scripts/pip_audit_ratchet.py
--inventory`. The ratchet requires the audit to cover exactly this set, so a run that silently
dropped a package fails even when plenty of others were audited.

Output: a JSON list in the native `pip list --format json` / `uv pip list --format json` shape,
verified 2026-10-31 against pip 26.2.2 and uv 0.12.6 on a real environment::

    [{"name": "torch", "version": "2.15.0+cpu"},
     {"name": "moldetr", "version": "1.4.2", "editable_project_location": "file:///..."}]

Names are PEP 503 canonical, versions are the exact metadata string (so the CPU `+cpu` local
suffix is preserved), and `editable_project_location` is present only for editable installs.

Why `importlib.metadata` and not `pip list`: pip-audit itself reads `pip list` (through
`pip_api`). Comparing its output with a second `pip list` would let one shared bug hide on both
sides, so the reference is read from the installed `*.dist-info` metadata directly.

What this does NOT establish (limits, deliberately left open):
- It does not say a package is free of advisories; that is pip-audit's and OSV's job.
- Editable detection reads PEP 610 `direct_url.json`. A legacy `setup.py develop` install
  (egg-link) is reported by pip as editable but not here; the project installs with
  `pip install -e` (PEP 660), which this covers.
- Versions are compared as exact strings downstream. pip-audit prints the PEP 440 normalised
  form, the metadata may hold an unnormalised one; such a package is reported as a version
  mismatch (fail closed, reviewable) rather than normalised away.
- Duplicate distributions on `sys.path` are preserved, not collapsed, so the ratchet rejects them.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable
from importlib import metadata
from pathlib import Path
from typing import Any

UNREADABLE_DIRECT_URL = "<unreadable direct_url.json>"
UNKNOWN_LOCATION = "<editable, location unknown>"


def _canonical(name: str) -> str:
    """PEP 503 canonical name; the same rule as `pip_audit_ratchet._canonical`.

    Repeated here rather than imported: the workflow runs this file as a script from `scripts/`,
    while the tests import it as `scripts.audit_inventory`, and one import spelling cannot
    serve both.
    """
    return re.sub(r"[-_.]+", "-", name).lower()


def _field(dist: Any, key: str) -> str | None:
    try:
        value = dist.metadata[key]
    except KeyError:
        return None
    return value if isinstance(value, str) and value.strip() else None


def _editable_location(dist: Any) -> str | None:
    """The PEP 610 editable location, a marker string if unreadable, or None if not editable."""
    try:
        raw = dist.read_text("direct_url.json")
    except (OSError, ValueError):
        return UNREADABLE_DIRECT_URL
    if raw is None:
        return None
    try:
        direct = json.loads(raw)
    except ValueError:
        return UNREADABLE_DIRECT_URL
    dir_info = direct.get("dir_info") if isinstance(direct, dict) else None
    if not isinstance(dir_info, dict) or dir_info.get("editable") is not True:
        return None
    url = direct.get("url")
    return url if isinstance(url, str) and url else UNKNOWN_LOCATION


def _installed_distributions() -> Iterable[Any]:
    """Distributions on `sys.path` minus the current directory, as `python -m pip` sees them.

    pip drops `''` and the working directory from `sys.path` (`pip/__main__.py`) so a build
    artefact in the checkout, such as the gitignored `moldetr.egg-info` that setuptools leaves
    behind, is not mistaken for an installed second copy of the project.
    """
    cwd = Path.cwd().resolve()
    search = [entry for entry in sys.path if entry and Path(entry).resolve() != cwd]
    return metadata.distributions(path=search)


def collect_inventory(dists: Iterable[Any] | None = None) -> list[dict[str, Any]]:
    """One entry per distribution, in discovery order; malformed metadata becomes a null field."""
    inventory: list[dict[str, Any]] = []
    for dist in _installed_distributions() if dists is None else dists:
        name = _field(dist, "Name")
        entry: dict[str, Any] = {
            "name": _canonical(name) if name is not None else None,
            "version": _field(dist, "Version"),
        }
        location = _editable_location(dist)
        if location is not None:
            entry["editable_project_location"] = location
        inventory.append(entry)
    return inventory


def _report(inventory: list[dict[str, Any]]) -> int:
    """Print the outcome and return the number of malformed entries."""
    malformed = [e for e in inventory if e["name"] is None or e["version"] is None]
    editable = [e["name"] for e in inventory if "editable_project_location" in e]
    for entry in malformed:
        print(f"MALFORMED {entry!r}")
    print(f"distributions: {len(inventory)}; editable: {editable}; malformed: {len(malformed)}")
    return len(malformed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("output", type=Path, help="where to write the inventory JSON")
    args = parser.parse_args(argv)

    inventory = collect_inventory()
    args.output.write_text(json.dumps(inventory, indent=1) + "\n", encoding="utf-8", newline="\n")
    malformed = _report(inventory)
    if not inventory:
        print("no installed distributions were found: refusing to record an empty environment")
        return 1
    return 1 if malformed else 0


if __name__ == "__main__":
    sys.exit(main())
