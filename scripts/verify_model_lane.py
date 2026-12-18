"""Nightly model-lane guard: prove the lane ran exactly what it collected, on exactly this source.

Stdlib only, because it runs before and after the heavy lane and must not depend on it.

What it enforces, and the earlier subset-and-count guard did not:

* **Equality, not a floor.** The full pytest node-ID set is collected in a SEPARATE process
  (``--collect-only``) and the executed junit cases must equal it: no missing test, no extra test,
  no test twice, nothing empty. A bare ``>= 13 passed`` plus six names is satisfied by a lane that
  collected something else entirely.
* **Every non-pass outcome is a rejection.** Skipped, failed, errored, and xfailed cases (pytest
  writes an xfail as ``<skipped>``) are rejected. A non-strict XPASS is indistinguishable from a
  pass in junit, so the run also collects ``-m "model and xfail"`` and requires it to be empty, and
  runs with ``xfail_strict=true``. ``--runxfail`` is deliberately NOT used: it makes
  ``pytest.xfail()`` a silent no-op, which would turn an imperative xfail into a pass.
* **One source identity.** The commit is read before collection, after execution, and again when the
  recorded junit is re-verified, and must equal the commit the workflow names. Tracked-file edits
  made while the tests ran are rejected. The plan records the SHA256 of the junit it executed, so a
  different junit cannot be verified against it later.
* **Acceptance is attested, not inferred.** ``completion`` is written to the plan only after pytest
  exited 0 AND the junit verified; replay requires it. A failed attempt that left an all-pass junit
  is therefore rejected both when it runs and when it is replayed, and a new attempt deletes the
  previous plan first so an older acceptance cannot be inherited.
* **Collection skips are rejected.** A module-level skip can silently remove model tests while the
  required IDs survive, so any skipped count in the collection summary fails the lane.
* **Source means tracked AND importable.** Untracked source or test files (``.py`` and friends, or
  anything under ``tests/ scripts/ moldetr/ app_ui/ conf/``) are rejected; only logs and other
  non-code outputs may exist untracked.
* **The ROI directory is part of the plan.** Its manifest and per-file SHA256 are recorded, rechecked
  after execution and on replay, and the option is mandatory (omitting it fails closed).
* **Archived ROI identity by name AND content.** The 13 published files, including ``roi_S5_R2`` and
  excluding ``S11``, must match ``tests/reference_outputs/roi_manifest.json`` byte for byte.

Not covered, by design: a test whose body asserts nothing; a test deleted from the repository as long
as the six required node IDs and the floor remain; markers other than ``xfail``; and the manifest's
own provenance (its hashes come from the earlier continuation's extraction, see its ``status``).
The junit file is written by pytest in the same job, so the stdlib XML parser has no untrusted input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable
from typing import Any
from pathlib import Path

SCHEMA = 1
REPO = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO / "tests" / "reference_outputs" / "roi_manifest.json"
ROI_NAMES = frozenset(
    f"roi_{name}.npz"
    for name in ("S1", "S2", "S3", "S4", "S5", "S5_R2", "S6", "S7", "S8", "S9", "S10", "S12", "S13")
)
_G = "tests/test_gui_experimental_rois.py::"
REQUIRED_NODE_IDS = (
    _G + "test_gui_detect_reproduces_the_article_on_all_rois",
    _G + "test_the_gui_reads_an_upload_in_the_frame_the_labels_use",
    _G + "test_app_predict_table_is_the_decode_this_test_scores",
    _G + "test_default_decode_does_not_regress_by_roi_or_proton_class",
    "tests/test_model_contract.py::test_vanillin_oracle_reproduces_the_published_numbers",
    "tests/test_scripts_local.py::test_evaluate_experimental_reproduces_paper_median",
)
MIN_MODEL_TESTS = 13  # measured 2026-08-07; a floor UNDER the equality check, never instead of it
# No path exclusion of any kind: an ignored directory would hide model cases that import their
# marker from elsewhere. Optional modules are installed (the `browser` extra) instead of ignored.
SELECTION = ("-m", "model")
XFAIL_SELECTION = ("-m", "model and xfail")

_SHA1 = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_NODE = re.compile(r"^[\w./\-]+\.py::.+$")
_SUMMARY = re.compile(r"^(?:no tests collected|(\d+)(?:/\d+)? tests? collected)\b.*\bin [\d.]+s")

Runner = Callable[[list[str]], "subprocess.CompletedProcess[str]"]


class LaneError(ValueError):
    """The lane cannot be vouched for. The message always starts with ``model lane rejected``."""

    def __init__(self, message: str) -> None:
        super().__init__(f"model lane rejected: {message}")


def sha256_file(path: Path) -> str:
    """Stream a file through SHA256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- collection and the plan ----------------------------------------------------------------------


def parse_collected(text: str) -> list[str]:
    """Node IDs from ``pytest --collect-only -q`` output, cross-checked against its own summary."""
    lines = [line.rstrip() for line in text.splitlines()]
    if any(line.startswith("ERROR") for line in lines):
        raise LaneError("collection reported an error line")
    if any(line.startswith("SKIPPED") for line in lines):
        raise LaneError(
            "collection skipped a module or test (SKIPPED line): it could hide model cases"
        )
    summaries = [m for line in lines if (m := _SUMMARY.match(line))]
    if not summaries:
        raise LaneError("no collection summary line, so the node-ID list cannot be cross-checked")
    summary = next(line for line in lines if _SUMMARY.match(line))
    if re.search(r"\berrors?\b", summary):
        raise LaneError(f"collection error in summary: {summary!r}")
    if re.search(r"\bskipped\b", summary):
        raise LaneError(f"collection skipped tests, which can hide model cases: {summary!r}")
    ids = [line for line in lines if _NODE.match(line)]
    if not ids:
        raise LaneError("empty collection: no model test was collected")
    declared = summaries[0].group(1)
    if declared is None or int(declared) != len(ids):
        raise LaneError(f"collected count {declared} does not match the {len(ids)} node IDs listed")
    dupes = sorted(i for i, n in Counter(ids).items() if n > 1)
    if dupes:
        raise LaneError(f"duplicate node IDs in the collection: {dupes}")
    return ids


def reject_xfail_marked(text: str) -> None:
    """Fail if ``-m "model and xfail"`` selected anything: such a test could XPASS invisibly."""
    marked = [line.strip() for line in text.splitlines() if _NODE.match(line.strip())]
    if marked:
        raise LaneError(f"model-lane tests carry an xfail mark (an XPASS reads as pass): {marked}")


def _split_node_id(node_id: str) -> list[str]:
    """Split on ``::`` outside ``[...]``: a parameter id may itself contain ``::``."""
    parts: list[str] = []
    current: list[str] = []
    depth, i = 0, 0
    while i < len(node_id):
        char = node_id[i]
        depth += (char == "[") - (char == "]" and depth > 0)
        if depth == 0 and node_id.startswith("::", i):
            parts.append("".join(current))
            current, i = [], i + 2
            continue
        current.append(char)
        i += 1
    parts.append("".join(current))
    return parts


def junit_key(node_id: str) -> tuple[str, str]:
    """``(classname, name)`` as pytest's junit writer spells a node ID (``mangle_test_address``)."""
    path, *rest = _split_node_id(node_id)
    if not rest:
        raise LaneError(f"not a test node ID: {node_id!r}")
    module = re.sub(r"\.py$", "", path.replace("/", "."))
    return ".".join([module, *rest[:-1]]), rest[-1]


def _require_source(source: str) -> None:
    if not _SHA1.fullmatch(source):
        raise LaneError(f"source identity must be a lowercase 40-hex commit SHA, got {source!r}")


def _id_digest(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def build_plan(node_ids: list[str], source: str) -> dict[str, Any]:
    """The expected execution: the full collected set, bound to one commit."""
    _require_source(source)
    if not node_ids:
        raise LaneError("empty collection: nothing to plan")
    dupes = sorted(i for i, n in Counter(node_ids).items() if n > 1)
    if dupes:
        raise LaneError(f"duplicate node IDs in the plan: {dupes}")
    absent = [i for i in REQUIRED_NODE_IDS if i not in set(node_ids)]
    if absent:
        raise LaneError(f"required model tests were not collected: {absent}")
    if len(node_ids) < MIN_MODEL_TESTS:
        raise LaneError(f"only {len(node_ids)} tests collected, below the floor {MIN_MODEL_TESTS}")
    keys = Counter(junit_key(i) for i in node_ids)
    clashes = sorted(k for k, n in keys.items() if n > 1)
    if clashes:
        raise LaneError(f"distinct node IDs share one junit identity: {clashes}")
    ordered = sorted(node_ids)
    return {
        "schema": SCHEMA,
        "source_sha": source,
        "selection": list(SELECTION),
        "count": len(ordered),
        "node_ids": ordered,
        "ids_sha256": _id_digest(ordered),
    }


def _check_plan(plan: object) -> dict[str, Any]:
    ids = plan.get("node_ids") if isinstance(plan, dict) else None
    if not (isinstance(plan, dict) and plan.get("schema") == SCHEMA and isinstance(ids, list)):
        raise LaneError("plan is malformed (schema or node_ids)")
    if plan.get("count") != len(ids):
        raise LaneError("plan count does not match its node IDs")
    if plan.get("ids_sha256") != _id_digest(ids):
        raise LaneError("plan node IDs do not match their recorded digest")
    _require_source(str(plan.get("source_sha")))
    rebuilt = build_plan(ids, str(plan["source_sha"]))  # every construction rule, again, at load
    for key in ("selection", "count", "node_ids", "ids_sha256"):
        if plan.get(key) != rebuilt[key]:
            raise LaneError(f"plan field {key!r} differs from what its node IDs imply")
    return plan


# --- junit equality -------------------------------------------------------------------------------


def _read_cases(path: Path) -> list[tuple[tuple[str, str], str]]:
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise LaneError(f"junit file unreadable: {exc}") from exc
    cases = []
    for case in root.iter("testcase"):
        bucket = "passed"
        for tag, label in (("skipped", "skipped"), ("failure", "failed"), ("error", "errors")):
            if case.find(tag) is not None:
                bucket = label
                break
        cases.append(((case.get("classname", ""), case.get("name", "")), bucket))
    return cases


def verify_junit(plan: dict[str, Any], junit_path: Path) -> str:
    """Require the executed junit cases to equal the planned set, all passed, none repeated."""
    plan = _check_plan(plan)
    cases = _read_cases(junit_path)
    if not cases:
        raise LaneError("junit is empty: no test case was executed")
    counts = Counter(bucket for _, bucket in cases)
    bad = [f"{b.upper()} {k[0]}::{k[1]}" for k, b in cases if b != "passed"]
    if bad:
        raise LaneError(
            f"{counts['skipped']} skipped, {counts['failed']} failed, "
            f"{counts['errors']} errors: {bad}"
        )
    seen = Counter(key for key, _ in cases)
    dupes = sorted(k for k, n in seen.items() if n > 1)
    if dupes:
        raise LaneError(f"duplicate junit cases (executed more than once): {dupes}")
    expected = {junit_key(i): i for i in plan["node_ids"]}
    missing = sorted(expected[k] for k in set(expected) - set(seen))
    extra = sorted(f"{c}::{n}" for c, n in set(seen) - set(expected))
    if missing or extra:
        raise LaneError(
            f"executed set differs from collected set: missing={missing}, extra={extra}"
        )
    return (
        f"model lane verified: {len(cases)} passed, 0 skipped, 0 failed, 0 errors; "
        f"the executed set equals the {plan['count']} collected node IDs"
    )


# --- source identity ------------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    try:
        done = subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LaneError(f"git {' '.join(args)} could not run: {exc}") from exc
    if done.returncode != 0:
        raise LaneError(f"git {' '.join(args)} failed in {repo}: {done.stderr.strip()}")
    return done.stdout.strip()


def _git_raw(repo: Path, *args: str) -> str:
    """Git stdout UNSTRIPPED and undecoded-safe, for NUL-delimited machine output."""
    try:
        done = subprocess.run(
            ["git", *args],
            cwd=repo,
            capture_output=True,
            encoding="utf-8",
            errors="surrogateescape",
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LaneError(f"git {' '.join(args)} could not run: {exc}") from exc
    if done.returncode != 0:
        raise LaneError(f"git {' '.join(args)} failed in {repo}: {done.stderr.strip()}")
    return done.stdout


def _status_entries(repo: Path) -> list[tuple[str, str]]:
    """``(XY, path)`` from ``status --porcelain=v1 -z``: paths are never quoted or escaped."""
    records = _git_raw(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all").split("\0")
    entries, i = [], 0
    while i < len(records):
        record = records[i]
        i += 1
        if not record:
            continue
        if record[0] in "RC":
            i += 1  # a rename or copy is followed by its origin path as a separate record
        entries.append((record[:2], record[3:]))
    return entries


_CODE_SUFFIXES = (".py", ".pyi", ".so", ".pth", ".cfg", ".ini", ".toml")
_CODE_DIRS = ("tests/", "scripts/", "moldetr/", "app_ui/", "conf/")


def _is_code(path: str) -> bool:
    """Untracked paths that pytest, an import or a plugin could execute or read as test data."""
    return path.endswith(_CODE_SUFFIXES) or path.startswith(_CODE_DIRS)


def source_identity(repo: Path) -> str:
    """HEAD of a repository whose tracked files are unmodified (untracked outputs are allowed)."""
    head = _git(repo, "rev-parse", "HEAD")
    entries = _status_entries(repo)
    dirty = [f"{status} {path}" for status, path in entries if status != "??"]
    if dirty:
        raise LaneError(f"tracked tree is dirty, so HEAD does not identify the source: {dirty!r}")
    code = [path for status, path in entries if status == "??" and _is_code(path)]
    if code:
        raise LaneError(f"untracked executable source can run beside HEAD unrecorded: {code}")
    return head


def _bind(repo: Path, source: str) -> str:
    _require_source(source)
    head = source_identity(repo)
    if head != source:
        raise LaneError(f"source {source} is not the checked-out commit {head}")
    return head


# --- orchestration --------------------------------------------------------------------------------


def _subprocess_runner(repo: Path) -> Runner:
    def run(args: list[str]) -> subprocess.CompletedProcess[str]:
        capture = "--collect-only" in args
        return subprocess.run(args, cwd=repo, text=True, capture_output=capture, check=False)

    return run


def _write_plan(path: Path, plan: dict[str, Any]) -> None:
    text = json.dumps(plan, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


_EMPTY = re.compile(r"^no tests collected( \(\d+ deselected\))? in [\d.]+s$")


def require_empty_probe(text: str) -> None:
    """The xfail probe must PRINT an explicitly empty, complete collection (observed: pytest 9.2.0
    ``no tests collected (N deselected) in 0.14s``). The exit code 5 alone proves nothing: a
    truncated log, a collection error or a listed node can all sit beside it."""
    lines = [line.strip() for line in text.splitlines()]
    if any(line.startswith("ERROR") or re.search(r"\berrors?\b", line) for line in lines):
        raise LaneError("xfail-mark probe reported a collection error")
    if any(line.startswith("SKIPPED") or re.search(r"\bskipped\b", line) for line in lines):
        raise LaneError("xfail-mark probe reported a skipped module or test")
    if any(_NODE.match(line) for line in lines):
        raise LaneError("xfail-mark probe listed a node: model tests carry an xfail mark")
    if any(_EMPTY.match(line) for line in lines):
        return
    if any(_SUMMARY.match(line) for line in lines):
        raise LaneError("xfail-mark probe is not an explicitly empty collection")
    raise LaneError("xfail-mark probe has no complete summary line (truncated or missing output)")


def _collect(runner: Runner, source: str) -> dict[str, Any]:
    py = [sys.executable, "-m", "pytest"]
    # -rs: without it pytest hides a module-level skip under --collect-only (observed, 9.2.0).
    done = runner([*py, *SELECTION, "--collect-only", "-q", "-rs"])
    if done.returncode != 0:
        tail = (done.stderr or "").strip()[-300:]
        raise LaneError(f"collection failed (exit {done.returncode}): {tail}")
    plan = build_plan(parse_collected(done.stdout), source)
    marked = runner([*py, *XFAIL_SELECTION, "--collect-only", "-q", "-rs"])
    if marked.returncode == 0:
        reject_xfail_marked(marked.stdout)
        raise LaneError("xfail-mark collection exited 0 without listing a test")
    if marked.returncode != 5:  # 5 = "no tests collected", acceptable ONLY with matching output
        raise LaneError(f"xfail-mark collection failed (exit {marked.returncode})")
    require_empty_probe(marked.stdout)
    return plan


def roi_fingerprint(directory: Path, manifest_path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Validated manifest digest plus per-file SHA256 of the ROI directory the lane will read."""
    paths = validate_roi_directory(directory, manifest_path)
    return {
        "manifest_sha256": sha256_file(manifest_path),
        "files": {path.name: sha256_file(path) for path in paths},
    }


def _same_roi(plan: dict[str, Any], directory: Path, manifest_path: Path) -> None:
    recorded = plan.get("roi")
    if not isinstance(recorded, dict) or set(recorded.get("files", {})) != ROI_NAMES:
        raise LaneError("plan does not record the 13 validated ROI files")
    now = roi_fingerprint(directory, manifest_path)
    changed = sorted(n for n in ROI_NAMES if now["files"][n] != recorded["files"][n])
    if changed or now["manifest_sha256"] != recorded.get("manifest_sha256"):
        raise LaneError(
            f"ROI files differ from the recorded plan (content): {changed or 'manifest'}"
        )


def run_lane(
    repo: Path,
    source: str,
    junit_path: Path,
    plan_path: Path,
    *,
    roi_dir: Path,
    roi_manifest: Path = DEFAULT_MANIFEST,
    runner: Runner | None = None,
) -> str:
    """Collect, execute and verify the model lane, all bound to one commit and one ROI set."""
    runner = runner or _subprocess_runner(repo)
    plan_path.unlink(missing_ok=True)  # an older attempt's acceptance must not survive this one
    _bind(repo, source)
    roi = roi_fingerprint(roi_dir, roi_manifest)
    plan = _collect(runner, source)
    plan["roi"] = roi
    _write_plan(plan_path, plan)
    command = [sys.executable, "-m", "pytest", *SELECTION, "-q", "-rs", "-o", "xfail_strict=true"]
    executed = runner([*command, f"--junitxml={junit_path}"])
    _bind(repo, source)
    _same_roi(plan, roi_dir, roi_manifest)
    summary = verify_junit(plan, junit_path)
    if executed.returncode != 0:
        raise LaneError(f"pytest exited {executed.returncode} although the junit looks complete")
    plan["completion"] = {
        "source_sha": source,
        "junit_sha256": sha256_file(junit_path),
        "pytest_returncode": 0,
        "verified": True,
    }
    _write_plan(plan_path, plan)  # written LAST: only a producer exit 0 plus a verified junit
    return summary


def verify_recorded(
    repo: Path,
    source: str,
    junit_path: Path,
    plan_path: Path,
    *,
    roi_dir: Path,
    roi_manifest: Path = DEFAULT_MANIFEST,
) -> str:
    """Re-verify a finished run from its recorded plan, independently of ``run_lane``."""
    if not plan_path.is_file():
        raise LaneError(f"plan {plan_path} not found: the lane never recorded what it collected")
    plan = _check_plan(json.loads(plan_path.read_text(encoding="utf-8")))
    if plan["source_sha"] != source:
        raise LaneError(f"plan source {plan['source_sha']} differs from the expected {source}")
    done = plan.get("completion")
    if not (
        isinstance(done, dict)
        and done.get("verified") is True
        and done.get("pytest_returncode") == 0
    ):
        raise LaneError(
            "plan carries no completion attestation: the attempt never finished cleanly"
        )
    _bind(repo, source)
    if done.get("source_sha") != source or done.get("junit_sha256") != sha256_file(junit_path):
        raise LaneError("this is not the junit the recorded plan completed with (digest or source)")
    _same_roi(plan, roi_dir, roi_manifest)
    return verify_junit(plan, junit_path)


# --- archived ROI identity ------------------------------------------------------------------------


def _load_manifest(path: Path) -> dict[str, str]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != SCHEMA:
        raise LaneError(f"ROI manifest schema {doc.get('schema')!r} is not {SCHEMA}")
    files = doc.get("files")
    if not isinstance(files, dict):
        raise LaneError("ROI manifest has no 'files' mapping")
    if set(files) != ROI_NAMES:
        raise LaneError(
            "ROI manifest must list exactly the 13 archived files: "
            f"missing={sorted(ROI_NAMES - set(files))}, unexpected={sorted(set(files) - ROI_NAMES)}"
        )
    bad = sorted(n for n, h in files.items() if not _SHA256.fullmatch(str(h)))
    if bad:
        raise LaneError(f"ROI manifest entries without a lowercase 64-hex sha256: {bad}")
    return {name: str(digest) for name, digest in files.items()}


def validate_roi_directory(directory: Path, manifest_path: Path = DEFAULT_MANIFEST) -> list[Path]:
    """Require exactly the 13 archived files, regular, with the manifest's bytes."""
    manifest = _load_manifest(manifest_path)
    entries = {p.name: p for p in directory.iterdir() if p.name.endswith(".npz")}
    if set(entries) != set(manifest):
        raise LaneError(
            f"ROI file names differ: missing={sorted(set(manifest) - set(entries))}, "
            f"unexpected={sorted(set(entries) - set(manifest))}"
        )
    irregular = sorted(n for n, p in entries.items() if p.is_symlink() or not p.is_file())
    if irregular:
        raise LaneError(f"ROI entries that are not regular files: {irregular}")
    wrong = sorted(n for n, p in entries.items() if sha256_file(p) != manifest[n])
    if wrong:
        raise LaneError(f"{wrong} content differs from the manifest: not the archived bytes")
    return [entries[name] for name in sorted(entries)]


# --- command line ---------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    rois = sub.add_parser("rois", help="verify the 13 archived ROI files by name and SHA256")
    rois.add_argument("directory", type=Path)
    rois.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    for name in ("run", "junit"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--source-sha", required=True)
        cmd.add_argument("--plan", type=Path, required=True)
        cmd.add_argument("--repo", type=Path, default=REPO)
        cmd.add_argument("--roi-dir", type=Path, required=True)
        cmd.add_argument("--roi-manifest", type=Path, default=DEFAULT_MANIFEST)
        if name == "run":
            cmd.add_argument("--junit", type=Path, required=True)
        else:
            cmd.add_argument("junit", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.mode == "rois":
            for path in validate_roi_directory(args.directory, args.manifest):
                print(f"{path.name}: {path.stat().st_size} bytes, sha256 {sha256_file(path)[:12]}")
            print("13 archived ROI files verified (names and SHA256 content)")
        elif args.mode == "run":
            roi = {"roi_dir": args.roi_dir, "roi_manifest": args.roi_manifest}
            print(run_lane(args.repo, args.source_sha, args.junit, args.plan, **roi))
        else:
            roi = {"roi_dir": args.roi_dir, "roi_manifest": args.roi_manifest}
            print(verify_recorded(args.repo, args.source_sha, args.junit, args.plan, **roi))
    except (LaneError, OSError, json.JSONDecodeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
