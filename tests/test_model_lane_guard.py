"""The nightly model lane must prove it ran EXACTLY what was collected, on exactly this source.

The earlier guard compared six bare test names and a ``>= 13`` pass count. That is a subset-and-
count proof: a lane that silently collected a different, smaller or larger set still cleared it.
The guard under test here requires equality between a separately collected full node-ID set and the
executed junit cases, bound to one source commit, plus the exact archived ROI files by name AND
SHA256 content.

Everything here is stdlib and synthetic: no checkpoint, torch or ROI archive is touched. The real
lane is exercised only by ``nightly.yml``.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from scripts import verify_model_lane as lane

ROOT = Path(__file__).resolve().parents[1]
SHA_A = "a" * 40
SHA_B = "b" * 40
G = "tests/test_gui_experimental_rois.py::"
IDS = [
    G + "test_the_gui_reads_an_upload_in_the_frame_the_labels_use",
    G + "test_gui_detect_reproduces_the_article_on_all_rois",
    G + "test_app_predict_table_is_the_decode_this_test_scores",
    G + "test_default_decode_does_not_regress_by_roi_or_proton_class",
    "tests/test_model_contract.py::test_vanillin_oracle_reproduces_the_published_numbers",
    "tests/test_scripts_local.py::test_evaluate_experimental_reproduces_paper_median",
    *(f"tests/test_extra.py::test_extra_{i}" for i in range(7)),
    "tests/test_extra.py::TestK::TestInner::test_nested",
    "tests/test_extra.py::test_param[a.b]",
    "tests/test_extra.py::test_param[c::d]",
]


def _collect_text(ids: list[str], count: int | None = None) -> str:
    n = len(ids) if count is None else count
    return "\n".join(ids) + f"\n\n{n} tests collected in 0.31s\n"


def _case(node_id: str) -> tuple[str, str]:
    """Independent junit spelling of a node id (hand-written for the shapes used above)."""
    head, _, rest = node_id.partition("::")
    parts = rest.split("::") if "[" not in rest else [rest]
    classes = ".".join([head[:-3].replace("/", "."), *parts[:-1]])
    return classes, parts[-1]


def _junit(path: Path, ids: list[str], extra: dict[str, str] | None = None) -> Path:
    suite = ET.Element("testsuite")
    for node_id in ids:
        classname, name = _case(node_id)
        case = ET.SubElement(suite, "testcase", classname=classname, name=name)
        if extra and node_id in extra:
            ET.SubElement(case, extra[node_id])
    ET.ElementTree(suite).write(path)
    return path


def _plan(ids: list[str] = IDS, source: str = SHA_A) -> dict:
    return lane.build_plan(lane.parse_collected(_collect_text(ids)), source)


# --- collection parsing ---------------------------------------------------------------------------


@pytest.mark.unit
def test_parse_collected_returns_every_node_id_in_order() -> None:
    assert lane.parse_collected(_collect_text(IDS)) == IDS


@pytest.mark.unit
@pytest.mark.parametrize(
    "text,needle",
    [
        ("no tests collected in 0.01s\n", "empty"),
        ("\n0 tests collected in 0.01s\n", "empty"),
        (_collect_text(IDS, count=len(IDS) + 1), "count"),
        (_collect_text(IDS[:-1], count=len(IDS)), "count"),
        (_collect_text([*IDS, IDS[0]]), "duplicate"),
        (_collect_text(IDS) + "ERROR tests/test_x.py - ImportError\n", "error"),
        (_collect_text(IDS).replace("collected in", "collected, 1 error in"), "error"),
        (_collect_text(IDS).replace("collected in", "collected, 1 skipped in"), "skipped"),
        ("tests/test_x.py::test_a\n", "summary"),
    ],
)
def test_parse_collected_rejects_ambiguous_or_broken_collection(text: str, needle: str) -> None:
    with pytest.raises(lane.LaneError, match=needle):
        lane.parse_collected(text)


@pytest.mark.unit
def test_parse_collected_accepts_the_deselected_summary_form() -> None:
    text = _collect_text(IDS[:3]).replace(
        "3 tests collected in", "3/9 tests collected (6 deselected) in"
    )
    assert len(lane.parse_collected(text)) == 3


@pytest.mark.unit
@pytest.mark.parametrize("node_id", IDS)
def test_junit_key_matches_how_pytest_writes_classname_and_name(node_id: str) -> None:
    assert lane.junit_key(node_id) == _case(node_id)


@pytest.mark.unit
def test_junit_key_keeps_double_colons_inside_a_parameter_id() -> None:
    key = lane.junit_key("tests/test_extra.py::test_param[c::d]")
    assert key == ("tests.test_extra", "test_param[c::d]")


# --- the plan: full set, source identity, required tests -------------------------------------------


@pytest.mark.unit
def test_plan_records_source_set_and_hash() -> None:
    plan = _plan()
    assert plan["source_sha"] == SHA_A and plan["count"] == len(IDS)
    assert plan["node_ids"] == sorted(IDS)
    joined = "\n".join(sorted(IDS)).encode()
    assert plan["ids_sha256"] == hashlib.sha256(joined).hexdigest()


@pytest.mark.unit
@pytest.mark.parametrize("sha", ["", "abc", "g" * 40, "A" * 40, "a" * 39, "a" * 41])
def test_plan_needs_an_exact_lowercase_40_hex_source(sha: str) -> None:
    with pytest.raises(lane.LaneError, match="source"):
        lane.build_plan(IDS, sha)


@pytest.mark.unit
@pytest.mark.parametrize("missing", range(6))
def test_plan_requires_each_named_model_test_by_full_node_id(missing: int) -> None:
    ids = [i for i in IDS if i != lane.REQUIRED_NODE_IDS[missing]]
    with pytest.raises(lane.LaneError, match="required"):
        lane.build_plan(ids, SHA_A)


@pytest.mark.unit
def test_a_same_named_test_in_another_file_does_not_stand_in_for_a_required_one() -> None:
    name = lane.REQUIRED_NODE_IDS[0].split("::")[1]
    ids = [i for i in IDS if i != lane.REQUIRED_NODE_IDS[0]] + [f"tests/test_other.py::{name}"]
    with pytest.raises(lane.LaneError, match="required"):
        lane.build_plan(ids, SHA_A)


@pytest.mark.unit
def test_plan_rejects_a_collection_below_the_floor() -> None:
    with pytest.raises(lane.LaneError, match="floor"):
        lane.build_plan(list(lane.REQUIRED_NODE_IDS), SHA_A)


@pytest.mark.unit
def test_plan_rejects_two_nodes_that_share_a_junit_identity() -> None:
    clash = ["tests/a/b.py::test_x", "tests/a/b.py::test_x[]"[:-2]]
    assert clash[0] == clash[1]  # a literal duplicate is the simplest junit clash
    with pytest.raises(lane.LaneError, match="duplicate"):
        lane.build_plan([*IDS, *clash], SHA_A)


@pytest.mark.unit
def test_plan_rejects_distinct_node_ids_with_one_junit_identity() -> None:
    clash = ["tests/a/b.py::test_x", "tests/a.b.py::test_x"]
    # Both spell their junit classname `tests.a.b`: the equality check could not tell the two
    # apart, so the plan refuses to contain both rather than guess which one ran.
    with pytest.raises(lane.LaneError, match="junit identity"):
        lane.build_plan([*IDS, *clash], SHA_A)


# --- junit equality ---------------------------------------------------------------------------------


@pytest.mark.unit
def test_the_complete_lane_is_verified(tmp_path: Path) -> None:
    summary = lane.verify_junit(_plan(), _junit(tmp_path / "j.xml", IDS))
    assert f"{len(IDS)} passed" in summary and "0 skipped" in summary


@pytest.mark.unit
def test_a_lane_that_ran_a_different_set_of_the_same_size_is_rejected(tmp_path: Path) -> None:
    ran = [*IDS[:-1], "tests/test_extra.py::test_substitute"]
    with pytest.raises(lane.LaneError) as info:
        lane.verify_junit(_plan(), _junit(tmp_path / "j.xml", ran))
    text = str(info.value)
    assert "missing" in text and "extra" in text
    assert "test_param[c::d]" in text and "test_substitute" in text


@pytest.mark.unit
def test_a_missing_test_is_rejected_even_when_the_count_floor_is_met(tmp_path: Path) -> None:
    ran = IDS[:-1]
    assert len(ran) >= lane.MIN_MODEL_TESTS
    with pytest.raises(lane.LaneError, match="missing"):
        lane.verify_junit(_plan(), _junit(tmp_path / "j.xml", ran))


@pytest.mark.unit
def test_an_extra_executed_test_is_rejected(tmp_path: Path) -> None:
    junit = _junit(tmp_path / "j.xml", [*IDS, "tests/test_extra.py::test_new"])
    with pytest.raises(lane.LaneError, match="extra"):
        lane.verify_junit(_plan(), junit)


@pytest.mark.unit
def test_a_test_executed_twice_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(lane.LaneError, match="duplicate"):
        lane.verify_junit(_plan(), _junit(tmp_path / "j.xml", [*IDS, IDS[3]]))


@pytest.mark.unit
def test_an_empty_junit_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(lane.LaneError, match="empty"):
        lane.verify_junit(_plan(), _junit(tmp_path / "j.xml", []))


@pytest.mark.unit
@pytest.mark.parametrize("tag", ["skipped", "failure", "error"])
def test_every_non_pass_outcome_is_rejected(tmp_path: Path, tag: str) -> None:
    junit = _junit(tmp_path / "j.xml", IDS, extra={IDS[7]: tag})
    with pytest.raises(lane.LaneError, match="rejected") as info:
        lane.verify_junit(_plan(), junit)
    assert IDS[7].split("::")[-1] in str(info.value)


@pytest.mark.unit
def test_an_xfail_is_rejected_as_the_skipped_element_pytest_writes_for_it(tmp_path: Path) -> None:
    junit = _junit(tmp_path / "j.xml", IDS)
    root = ET.parse(junit).getroot()
    ET.SubElement(root[2], "skipped", type="pytest.xfail", message="late")
    ET.ElementTree(root).write(junit)
    with pytest.raises(lane.LaneError, match="skipped"):
        lane.verify_junit(_plan(), junit)


@pytest.mark.unit
def test_unparseable_junit_is_a_lane_error(tmp_path: Path) -> None:
    bad = tmp_path / "j.xml"
    bad.write_text("<testsuite><testcase", encoding="utf-8")
    with pytest.raises(lane.LaneError, match="junit"):
        lane.verify_junit(_plan(), bad)


@pytest.mark.unit
def test_xfail_marked_tests_in_the_lane_are_rejected() -> None:
    with pytest.raises(lane.LaneError, match="xfail"):
        lane.reject_xfail_marked(_collect_text(IDS[:2]))
    lane.reject_xfail_marked("no tests collected (22 deselected) in 0.20s\n")


# --- source identity --------------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return out.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    work = tmp_path / "repo"
    work.mkdir()
    _git(work, "init", "-q")
    (work / "f.txt").write_text("one\n", encoding="utf-8")
    _git(work, "add", "f.txt")
    _git(work, "commit", "-qm", "c1")
    return work


@pytest.mark.unit
def test_source_identity_is_head_of_a_clean_tree(repo: Path) -> None:
    assert lane.source_identity(repo) == _git(repo, "rev-parse", "HEAD")


@pytest.mark.unit
def test_source_identity_rejects_a_modified_tracked_file(repo: Path) -> None:
    (repo / "f.txt").write_text("two\n", encoding="utf-8")
    with pytest.raises(lane.LaneError, match="dirty"):
        lane.source_identity(repo)


@pytest.mark.unit
def test_source_identity_ignores_untracked_outputs(repo: Path) -> None:
    (repo / "out.log").write_text("x", encoding="utf-8")
    assert lane.source_identity(repo) == _git(repo, "rev-parse", "HEAD")


@pytest.mark.unit
def test_source_identity_outside_a_repository_fails(tmp_path: Path) -> None:
    with pytest.raises(lane.LaneError, match="git"):
        lane.source_identity(tmp_path)


# --- orchestration: collect, run, verify, all bound to one commit -----------------------------------


class FakeRunner:
    """Stands in for ``python -m pytest`` so the orchestration is tested without pytest."""

    def __init__(self, repo: Path, ids: list[str], ran: list[str] | None = None, tag=None):
        self.repo, self.ids, self.ran, self.tag, self.calls = repo, ids, ran, tag, []
        self.edit_tracked_file = False
        self.after_execute = None
        self.exit_code = 0

    def __call__(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(args)
        if "--collect-only" in args and "model and xfail" in args:
            return subprocess.CompletedProcess(args, 5, EMPTY_PROBE, "")
        if "--collect-only" in args:
            return subprocess.CompletedProcess(args, 0, _collect_text(self.ids), "")
        junit = next(a.split("=", 1)[1] for a in args if a.startswith("--junitxml="))
        extra = {self.ids[2]: self.tag} if self.tag else None
        _junit(Path(junit), self.ran if self.ran is not None else self.ids, extra)
        if self.edit_tracked_file:
            (self.repo / "f.txt").write_text("moved\n", encoding="utf-8")
        if self.after_execute:
            self.after_execute()
        return subprocess.CompletedProcess(args, self.exit_code, "", "")


def _roi(tmp_path: Path) -> dict:
    if not (tmp_path / "rois").exists():
        _roi_dir(tmp_path)
    return {"roi_dir": tmp_path / "rois", "roi_manifest": tmp_path / "roi_manifest.json"}


def _lane(repo: Path, runner, tmp_path: Path, source: str | None = None) -> str:
    return lane.run_lane(
        repo,
        source or lane.source_identity(repo),
        tmp_path / "j.xml",
        tmp_path / "plan.json",
        runner=runner,
        **_roi(tmp_path),
    )


def _replay(repo: Path, tmp_path: Path, source: str | None = None) -> str:
    return lane.verify_recorded(
        repo,
        source or lane.source_identity(repo),
        tmp_path / "j.xml",
        tmp_path / "plan.json",
        **_roi(tmp_path),
    )


@pytest.mark.unit
def test_run_lane_collects_separately_then_executes_the_same_selection(
    repo: Path, tmp_path: Path
) -> None:
    runner = FakeRunner(repo, IDS)
    summary = _lane(repo, runner, tmp_path)
    assert f"{len(IDS)} passed" in summary
    collect, xfail, execute = runner.calls
    assert "--collect-only" in collect and "--collect-only" not in execute
    for token in lane.SELECTION:
        assert token in collect and token in execute
    assert "xfail_strict=true" in execute and "--runxfail" not in execute
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((tmp_path / "j.xml").read_bytes()).hexdigest()
    assert (
        plan["completion"]["junit_sha256"] == digest
        and plan["completion"]["pytest_returncode"] == 0
    )
    assert len(plan["roi"]["files"]) == 13


@pytest.mark.unit
def test_run_lane_rejects_a_source_that_is_not_the_checked_out_commit(
    repo: Path, tmp_path: Path
) -> None:
    runner = FakeRunner(repo, IDS)
    with pytest.raises(lane.LaneError, match="source"):
        _lane(repo, runner, tmp_path, source=SHA_B)
    assert runner.calls == []


@pytest.mark.unit
def test_run_lane_rejects_tracked_edits_made_while_the_tests_ran(
    repo: Path, tmp_path: Path
) -> None:
    runner = FakeRunner(repo, IDS)
    runner.edit_tracked_file = True
    with pytest.raises(lane.LaneError, match="dirty"):
        _lane(repo, runner, tmp_path)


@pytest.mark.unit
def test_run_lane_rejects_a_run_that_executed_less_than_it_collected(
    repo: Path, tmp_path: Path
) -> None:
    with pytest.raises(lane.LaneError, match="missing"):
        _lane(repo, FakeRunner(repo, IDS, ran=IDS[:-2]), tmp_path)


@pytest.mark.unit
def test_run_lane_rejects_a_skip(repo: Path, tmp_path: Path) -> None:
    with pytest.raises(lane.LaneError, match="skipped"):
        _lane(repo, FakeRunner(repo, IDS, tag="skipped"), tmp_path)


@pytest.mark.unit
def test_run_lane_fails_when_pytest_itself_fails_even_with_a_clean_junit(
    repo: Path, tmp_path: Path
) -> None:
    real = FakeRunner(repo, IDS)

    def failing(args):
        done = real(args)
        return done if "--collect-only" in args else subprocess.CompletedProcess(args, 1, "", "")

    with pytest.raises(lane.LaneError, match="exited 1"):
        _lane(repo, failing, tmp_path)


@pytest.mark.unit
def test_run_lane_fails_when_collection_fails(repo: Path, tmp_path: Path) -> None:
    def broken(args):
        return subprocess.CompletedProcess(args, 2, "", "collection exploded")

    with pytest.raises(lane.LaneError, match="collection"):
        _lane(repo, broken, tmp_path)


@pytest.mark.unit
def test_run_lane_fails_when_any_model_test_carries_an_xfail_mark(
    repo: Path, tmp_path: Path
) -> None:
    real = FakeRunner(repo, IDS)

    def marked(args):
        if "--collect-only" in args and "model and xfail" in args:
            return subprocess.CompletedProcess(args, 0, _collect_text(IDS[:1]), "")
        return real(args)

    with pytest.raises(lane.LaneError, match="xfail"):
        _lane(repo, marked, tmp_path)


@pytest.mark.unit
def test_verify_after_the_fact_binds_the_junit_to_the_plan_and_source(
    repo: Path, tmp_path: Path
) -> None:
    _lane(repo, FakeRunner(repo, IDS), tmp_path)
    head = lane.source_identity(repo)
    junit = tmp_path / "j.xml"
    assert "passed" in _replay(repo, tmp_path, head)
    junit.write_bytes(junit.read_bytes() + b"\n")
    with pytest.raises(lane.LaneError, match="not the junit"):
        _replay(repo, tmp_path, head)


@pytest.mark.unit
def test_verify_after_the_fact_rejects_a_plan_from_another_commit(
    repo: Path, tmp_path: Path
) -> None:
    _lane(repo, FakeRunner(repo, IDS), tmp_path)
    path = tmp_path / "plan.json"
    plan = json.loads(path.read_text(encoding="utf-8"))
    plan["source_sha"] = SHA_B
    path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(lane.LaneError, match="source"):
        _replay(repo, tmp_path)


@pytest.mark.unit
def test_verify_after_the_fact_fails_when_the_plan_is_missing(repo: Path, tmp_path: Path) -> None:
    with pytest.raises(lane.LaneError, match="plan"):
        _replay(repo, tmp_path)


# --- archived ROI identity: names AND content ------------------------------------------------------

ROIS = ("S1", "S2", "S3", "S4", "S5", "S5_R2", "S6", "S7", "S8", "S9", "S10", "S12", "S13")


def _roi_dir(tmp_path: Path) -> tuple[Path, Path]:
    data = tmp_path / "rois"
    data.mkdir()
    files = {}
    for name in ROIS:
        payload = f"archived {name}".encode()
        (data / f"roi_{name}.npz").write_bytes(payload)
        files[f"roi_{name}.npz"] = hashlib.sha256(payload).hexdigest()
    manifest = tmp_path / "roi_manifest.json"
    manifest.write_text(json.dumps({"schema": 1, "files": files}), encoding="utf-8")
    return data, manifest


@pytest.mark.unit
def test_exact_names_and_content_are_accepted(tmp_path: Path) -> None:
    data, manifest = _roi_dir(tmp_path)
    names = [p.name for p in lane.validate_roi_directory(data, manifest)]
    assert names == sorted(f"roi_{n}.npz" for n in ROIS)


@pytest.mark.unit
def test_same_names_with_different_content_are_rejected(tmp_path: Path) -> None:
    data, manifest = _roi_dir(tmp_path)
    (data / "roi_S7.npz").write_bytes(b"a private export under an archived identity")
    with pytest.raises(lane.LaneError, match="roi_S7.npz.*content"):
        lane.validate_roi_directory(data, manifest)


@pytest.mark.unit
def test_s5_r2_replaced_by_s11_is_rejected_by_name(tmp_path: Path) -> None:
    data, manifest = _roi_dir(tmp_path)
    (data / "roi_S5_R2.npz").rename(data / "roi_S11.npz")
    with pytest.raises(lane.LaneError) as info:
        lane.validate_roi_directory(data, manifest)
    assert "roi_S5_R2.npz" in str(info.value) and "roi_S11.npz" in str(info.value)


@pytest.mark.unit
def test_an_extra_npz_beside_the_thirteen_is_rejected(tmp_path: Path) -> None:
    data, manifest = _roi_dir(tmp_path)
    (data / "scratch.npz").write_bytes(b"x")
    with pytest.raises(lane.LaneError, match="scratch.npz"):
        lane.validate_roi_directory(data, manifest)


@pytest.mark.unit
def test_a_symlink_is_not_a_roi_file(tmp_path: Path) -> None:
    data, manifest = _roi_dir(tmp_path)
    real = data / "roi_S1.npz"
    real.rename(tmp_path / "elsewhere.npz")
    real.symlink_to(tmp_path / "elsewhere.npz")
    with pytest.raises(lane.LaneError, match="roi_S1.npz"):
        lane.validate_roi_directory(data, manifest)


@pytest.mark.unit
@pytest.mark.parametrize(
    "mutate,needle",
    [
        (lambda m: m["files"].pop("roi_S5_R2.npz"), "13"),
        (lambda m: m["files"].update({"roi_S11.npz": "0" * 64}), "13"),
        (lambda m: m["files"].update({"roi_S1.npz": "xyz"}), "sha256"),
        (lambda m: m["files"].update({"roi_S1.npz": "A" * 64}), "sha256"),
        (lambda m: m.update(schema=2), "schema"),
        (lambda m: m.pop("files"), "files"),
    ],
)
def test_a_malformed_manifest_is_rejected(tmp_path: Path, mutate, needle: str) -> None:
    data, manifest = _roi_dir(tmp_path)
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    mutate(doc)
    manifest.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(lane.LaneError, match=needle):
        lane.validate_roi_directory(data, manifest)


@pytest.mark.unit
def test_the_committed_manifest_names_the_thirteen_archived_rois() -> None:
    path = ROOT / "tests/reference_outputs/roi_manifest.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert set(doc["files"]) == {f"roi_{n}.npz" for n in ROIS}
    assert "roi_S11.npz" not in doc["files"] and "roi_S5_R2.npz" in doc["files"]
    assert all(len(v) == 64 and set(v) <= set("0123456789abcdef") for v in doc["files"].values())
    assert "independent" in doc["provenance"]


# --- command line -----------------------------------------------------------------------------------


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "scripts.verify_model_lane", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
    )


@pytest.mark.unit
def test_cli_rois_accepts_the_exact_set_and_rejects_a_swap(tmp_path: Path) -> None:
    data, manifest = _roi_dir(tmp_path)
    ok = _cli("rois", str(data), "--manifest", str(manifest))
    assert ok.returncode == 0, ok.stderr
    assert "13 archived ROI files verified" in ok.stdout
    (data / "roi_S5_R2.npz").rename(data / "roi_S11.npz")
    bad = _cli("rois", str(data), "--manifest", str(manifest))
    assert bad.returncode == 1 and "model lane rejected" in bad.stderr


@pytest.mark.unit
def test_cli_junit_without_a_plan_is_not_accepted(tmp_path: Path) -> None:
    junit = _junit(tmp_path / "j.xml", IDS)
    result = _cli("junit", str(junit))
    assert result.returncode != 0


# --- the nightly workflow must actually call the guard --------------------------------------------

NIGHTLY = ROOT / ".github" / "workflows" / "nightly.yml"


def _executable(step: str) -> str:
    """The step text without comment-only lines, so prose cannot satisfy or trip a check."""
    return "\n".join(line for line in step.splitlines() if not line.lstrip().startswith("#"))


def _steps_by_name(text: str) -> dict[str, str]:
    chunks = text.split("\n      - ")[1:]
    out = {}
    for chunk in chunks:
        first = chunk.splitlines()[0]
        if first.startswith("name: "):
            out[first[len("name: ") :].strip()] = _executable(chunk)
    return out


def _wiring_violations(text: str) -> list[str]:
    steps = _steps_by_name(text)
    found = []
    roi = steps.get("Fetch the experimental ROI arrays", "")
    run = steps.get("Real-checkpoint tests", "")
    check = steps.get("Fail if the lane did not actually run the tests", "")
    if "python -m scripts.verify_model_lane rois ~/.cache/moldetr/rois" not in roi:
        found.append("roi step does not verify names and content")
    if "find ~/.cache/moldetr/rois" in roi:
        found.append("roi step still trusts a bare file count")
    if "python -m scripts.verify_model_lane run " not in run:
        found.append("test step does not go through the guard")
    if any(line.strip().startswith("run: pytest") for line in run.splitlines()):
        found.append("test step runs a bare pytest")
    for label, step in (("test", run), ("check", check)):
        if "SOURCE_SHA: ${{ github.sha }}" not in step or '--source-sha "$SOURCE_SHA"' not in step:
            found.append(f"{label} step is not bound to github.sha")
    if "if: always()" not in check or "verify_model_lane junit" not in check:
        found.append("check step is not an always() re-verification")
    paths = [
        {l.strip() for l in s.splitlines() if l.strip().startswith(("MODEL_JUNIT", "MODEL_PLAN"))}
        for s in (run, check)
    ]
    if len(paths[0]) != 2 or paths[0] != paths[1]:
        found.append("run and re-verification disagree about the junit or plan path")
    for label, step in (("test", run), ("check", check)):
        if (
            '--roi-dir "$MOLDETR_ROI_NPZ_DIR"' not in step
            or "MOLDETR_ROI_NPZ_DIR: /home/runner/.cache/moldetr/rois" not in step
        ):
            found.append(f"{label} step does not bind the validated ROI directory")
    if "python - <<" in _executable(text):
        found.append("inline python heredoc")
    return found


@pytest.mark.unit
def test_nightly_routes_every_model_lane_decision_through_the_guard() -> None:
    assert _wiring_violations(NIGHTLY.read_text(encoding="utf-8")) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "old,new,expect",
    [
        ("python -m scripts.verify_model_lane run ", "pytest -q -m model #", "does not go through"),
        ('--source-sha "$SOURCE_SHA" --junit', "--junit", "not bound to github.sha"),
        ("SOURCE_SHA: ${{ github.sha }}", "SOURCE_SHA: main", "not bound to github.sha"),
        (
            "        if: always()\n        # The guard for the guard",
            "        # The guard for the guard",
            "always() re-verification",
        ),
        ("verify_model_lane junit ", "verify_model_lane rois ", "always() re-verification"),
        ("python -m scripts.verify_model_lane rois ~/.cache", "ls ~/.cache", "names and content"),
        (' --roi-dir "$MOLDETR_ROI_NPZ_DIR"', "", "bind the validated ROI directory"),
        (
            "model-plan.json\n        run: python -m scripts.verify_model_lane junit",
            "other-plan.json\n        run: python -m scripts.verify_model_lane junit",
            "disagree",
        ),
    ],
)
def test_the_nightly_wiring_check_fires_on_a_seeded_defect(old: str, new: str, expect: str) -> None:
    text = NIGHTLY.read_text(encoding="utf-8")
    assert text.count(old) >= 1, old
    mutant = text.replace(old, new, 1)
    assert any(expect in v for v in _wiring_violations(mutant)), _wiring_violations(mutant)


# --- review corrections: failed attempts, collection skips, malformed plans, untracked source, ROI ---


@pytest.mark.unit
def test_a_failed_attempt_with_an_all_pass_junit_cannot_be_replayed_as_accepted(
    repo: Path, tmp_path: Path
) -> None:
    """pytest exited 1 but left a complete, all-pass junit: the run is rejected, and so is its replay."""
    runner = FakeRunner(repo, IDS)
    runner.exit_code = 1
    with pytest.raises(lane.LaneError, match="exited 1"):
        _lane(repo, runner, tmp_path)
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert "completion" not in plan, "completion may only be written after producer exit 0"
    with pytest.raises(lane.LaneError, match="completion"):
        _replay(repo, tmp_path)


@pytest.mark.unit
def test_a_junit_that_fails_verification_gets_no_completion(repo: Path, tmp_path: Path) -> None:
    with pytest.raises(lane.LaneError, match="skipped"):
        _lane(repo, FakeRunner(repo, IDS, tag="skipped"), tmp_path)
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert "completion" not in plan
    with pytest.raises(lane.LaneError, match="completion"):
        _replay(repo, tmp_path)


@pytest.mark.unit
def test_a_new_attempt_never_inherits_an_older_attempts_acceptance(
    repo: Path, tmp_path: Path
) -> None:
    _lane(repo, FakeRunner(repo, IDS), tmp_path)
    assert "passed" in _replay(repo, tmp_path)

    def broken(args):
        return subprocess.CompletedProcess(args, 2, "", "collection exploded")

    with pytest.raises(lane.LaneError, match="collection"):
        _lane(repo, broken, tmp_path)
    assert not (tmp_path / "plan.json").exists(), (
        "a stale accepted plan must not survive a new attempt"
    )
    with pytest.raises(lane.LaneError, match="plan"):
        _replay(repo, tmp_path)


def _rewrite_plan(tmp_path: Path, mutate) -> None:
    path = tmp_path / "plan.json"
    plan = json.loads(path.read_text(encoding="utf-8"))
    mutate(plan)
    ids = plan["node_ids"]
    plan["count"] = len(ids)  # recomputed, so only the construction rules can catch the damage
    plan["ids_sha256"] = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
    path.write_text(json.dumps(plan), encoding="utf-8")


MALFORMED = {
    "duplicate id": lambda p: p["node_ids"].append(p["node_ids"][0]),
    "required id absent": lambda p: p["node_ids"].remove(lane.REQUIRED_NODE_IDS[0]),
    "below the floor": lambda p: p.update(node_ids=list(lane.REQUIRED_NODE_IDS)),
    "junit identity clash": lambda p: p["node_ids"].extend(["tests/a/b.py::t", "tests/a.b.py::t"]),
    "other selection": lambda p: p.update(selection=["-m", "not model"]),
    "emptied": lambda p: p.update(node_ids=[]),
}


@pytest.mark.unit
@pytest.mark.parametrize("label", MALFORMED)
def test_a_malformed_recorded_plan_is_refused_even_with_a_recomputed_digest(
    repo: Path, tmp_path: Path, label: str
) -> None:
    _lane(repo, FakeRunner(repo, IDS), tmp_path)
    _rewrite_plan(tmp_path, MALFORMED[label])
    with pytest.raises(lane.LaneError):
        _replay(repo, tmp_path)


@pytest.mark.unit
@pytest.mark.parametrize(
    "path", ["tests/test_injected.py", "injected.py", "scripts/helper.py", "tests/data.txt"]
)
def test_untracked_executable_source_cannot_hide_behind_a_clean_head(repo: Path, path: str) -> None:
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("def test_x():\n    pass\n", encoding="utf-8")
    with pytest.raises(lane.LaneError, match="untracked"):
        lane.source_identity(repo)


@pytest.mark.unit
def test_untracked_source_added_while_the_tests_ran_is_rejected(repo: Path, tmp_path: Path) -> None:
    runner = FakeRunner(repo, IDS)
    runner.after_execute = lambda: (repo / "conftest.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(lane.LaneError, match="untracked"):
        _lane(repo, runner, tmp_path)


@pytest.mark.unit
def test_the_validated_roi_identities_are_recorded_in_the_plan(repo: Path, tmp_path: Path) -> None:
    _lane(repo, FakeRunner(repo, IDS), tmp_path)
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    names = {f"roi_{n}.npz" for n in ROIS}
    assert set(plan["roi"]["files"]) == names and len(plan["roi"]["manifest_sha256"]) == 64


@pytest.mark.unit
def test_an_roi_changed_during_execution_is_rejected(repo: Path, tmp_path: Path) -> None:
    runner = FakeRunner(repo, IDS)
    target = _roi(tmp_path)["roi_dir"] / "roi_S7.npz"
    runner.after_execute = lambda: target.write_bytes(b"swapped after the check")
    with pytest.raises(lane.LaneError, match="roi_S7.npz"):
        _lane(repo, runner, tmp_path)


@pytest.mark.unit
def test_replay_rechecks_the_roi_directory_against_the_recorded_plan(
    repo: Path, tmp_path: Path
) -> None:
    _lane(repo, FakeRunner(repo, IDS), tmp_path)
    (tmp_path / "rois" / "roi_S1.npz").write_bytes(b"different archive")
    with pytest.raises(lane.LaneError, match="roi_S1.npz"):
        _replay(repo, tmp_path)


@pytest.mark.unit
def test_omitting_the_roi_binding_fails_closed(repo: Path, tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        lane.run_lane(repo, lane.source_identity(repo), tmp_path / "j", tmp_path / "p")  # type: ignore[call-arg]
    for mode in ("run", "junit"):
        extra = ["--junit", "j"] if mode == "run" else ["j"]
        done = _cli(mode, *extra, "--plan", "p", "--source-sha", SHA_A)
        assert done.returncode == 2 and "--roi-dir" in done.stderr


# --- round 3: probe stdout, module skips visible only with -rs, NUL-delimited git paths -----------------

EMPTY_PROBE = "no tests collected (9 deselected) in 0.14s\n"  # observed on pytest 9.2.0, rc 5


@pytest.mark.unit
def test_module_level_skips_are_visible_only_with_rs_so_collection_must_ask_for_it(
    repo: Path, tmp_path: Path
) -> None:
    runner = FakeRunner(repo, IDS)
    _lane(repo, runner, tmp_path)
    collect, probe, _ = runner.calls
    assert "-rs" in collect and "-rs" in probe, "without -rs pytest hides a module-level skip"


@pytest.mark.unit
def test_a_skipped_line_in_the_collection_is_rejected_even_when_the_summary_is_clean() -> None:
    text = _collect_text(IDS).replace(
        "\n\n",
        "\n\n=== short test summary info ===\n"
        "SKIPPED [1] tests/test_x.py:2: could not import 'playwright'\n",
        1,
    )
    with pytest.raises(lane.LaneError, match="skipped"):
        lane.parse_collected(text)


@pytest.mark.parametrize(
    "rc,stdout,needle",
    [
        (5, "", "summary"),
        (5, "no tests collected", "summary"),
        (5, "tests/x.py::test_a\nno tests collected (1 deselected) in 0.1s\n", "node"),
        (5, "no tests collected, 1 error in 0.1s\n", "error"),
        (
            5,
            "SKIPPED [1] tests/x.py:2: nope\nno tests collected (1 deselected) in 0.1s\n",
            "skipped",
        ),
        (5, "ERROR tests/x.py\nno tests collected in 0.1s\n", "error"),
        (5, "1 test collected in 0.1s\n", "empty"),
        (2, EMPTY_PROBE, "xfail-mark collection failed"),
        (0, EMPTY_PROBE, "without listing"),
        (1, EMPTY_PROBE, "xfail-mark collection failed"),
    ],
)
@pytest.mark.unit
def test_the_xfail_probe_is_judged_by_its_output_and_never_by_its_exit_code_alone(
    repo: Path, tmp_path: Path, rc: int, stdout: str, needle: str
) -> None:
    real = FakeRunner(repo, IDS)

    def probe(args):
        if "--collect-only" in args and "model and xfail" in args:
            return subprocess.CompletedProcess(args, rc, stdout, "")
        return real(args)

    with pytest.raises(lane.LaneError, match=needle):
        _lane(repo, probe, tmp_path)


@pytest.mark.unit
def test_a_genuinely_empty_probe_with_rc5_is_accepted(repo: Path, tmp_path: Path) -> None:
    assert "passed" in _lane(repo, FakeRunner(repo, IDS), tmp_path)


@pytest.mark.unit
@pytest.mark.parametrize(
    "path",
    [
        "tests/ünï cödé.txt",
        "tests/with space/data file.dat",
        "scripts/naïve helper.txt",
        pytest.param(
            'tests/we"ird.txt',
            marks=pytest.mark.skipif(sys.platform == "win32", reason="NTFS forbids '\"' in names"),
        ),
        "moldetr/ünï/x.txt",
        "app_ui/a b/c.txt",
        "conf/ünï.yaml",
        "plug ins/my plugin.py",
        "ünï.py",
    ],
)
def test_untracked_code_with_spaces_quotes_or_non_ascii_names_is_still_caught(
    repo: Path, path: str
) -> None:
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("x\n", encoding="utf-8")
    with pytest.raises(lane.LaneError, match="untracked"):
        lane.source_identity(repo)


@pytest.mark.unit
def test_untracked_non_code_with_an_odd_name_is_still_allowed(repo: Path) -> None:
    target = repo / "run logs" / "ünï output.log"
    target.parent.mkdir()
    target.write_text("x\n", encoding="utf-8")
    assert lane.source_identity(repo) == _git(repo, "rev-parse", "HEAD")


@pytest.mark.unit
def test_a_modified_tracked_file_with_a_spaced_name_is_still_dirty(repo: Path) -> None:
    (repo / "a b.txt").write_text("1\n", encoding="utf-8")
    _git(repo, "add", "a b.txt")
    _git(repo, "commit", "-qm", "c2")
    (repo / "a b.txt").write_text("2\n", encoding="utf-8")
    with pytest.raises(lane.LaneError, match="dirty"):
        lane.source_identity(repo)


# --- round 5: no path exclusions anywhere; browser extra installed so nothing is skipped at import ------

E2E_MODEL_CASE = "tests/e2e/test_hidden.py::test_browser_case_that_is_also_a_model_case"


@pytest.mark.unit
def test_neither_selection_excludes_any_path() -> None:
    for selection in (lane.SELECTION, lane.XFAIL_SELECTION):
        bad = [
            t
            for t in selection
            if t.startswith(("--ignore", "--deselect")) or "/" in t or ".py" in t
        ]
        assert not bad, f"a path exclusion would shrink the collected set: {bad}"
    assert lane.SELECTION[:2] == ("-m", "model") and lane.XFAIL_SELECTION[:2] == (
        "-m",
        "model and xfail",
    )


@pytest.mark.unit
def test_the_collect_and_run_commands_carry_no_path_exclusion(repo: Path, tmp_path: Path) -> None:
    runner = FakeRunner(repo, IDS)
    _lane(repo, runner, tmp_path)
    assert not [
        a for call in runner.calls for a in call if a.startswith(("--ignore", "--deselect"))
    ]


@pytest.mark.unit
def test_a_model_case_under_e2e_is_part_of_the_complete_collected_and_executed_identity(
    repo: Path, tmp_path: Path
) -> None:
    ids = [*IDS, E2E_MODEL_CASE]
    assert "passed" in _lane(repo, FakeRunner(repo, ids), tmp_path)
    plan = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert E2E_MODEL_CASE in plan["node_ids"]


@pytest.mark.unit
def test_a_model_case_under_e2e_that_was_not_executed_fails_the_lane(
    repo: Path, tmp_path: Path
) -> None:
    with pytest.raises(lane.LaneError, match="test_browser_case_that_is_also_a_model_case"):
        _lane(repo, FakeRunner(repo, [*IDS, E2E_MODEL_CASE], ran=IDS), tmp_path)


@pytest.mark.unit
def test_the_nightly_installs_the_existing_browser_extra_so_module_level_importorskips_do_not_fire() -> (
    None
):
    text = NIGHTLY.read_text(encoding="utf-8")
    assert 'pip install -e ".[dev,app,eval,browser]"' in text
    assert "playwright install" not in text, (
        "collecting deselected browser cases needs no browser binary"
    )
    extras = re.search(
        r"^browser = \[(.*?)\]", (ROOT / "pyproject.toml").read_text("utf-8"), re.S | re.M
    )
    assert (
        extras
        and "pytest-playwright" in extras.group(1)
        and "axe-playwright-python" in extras.group(1)
    )
