"""`scripts/audit_inventory.py` records what is installed, independently of what pip-audit reports.

The ratchet's completeness check (`tests/test_pip_audit_ratchet.py`) is only as good as its
reference list. The reference is read from installed distribution metadata through
`importlib.metadata`, not from `pip list`: pip-audit itself reads `pip list` (via `pip_api`), so
comparing it against another `pip list` would let one shared bug hide on both sides. The output
shape deliberately matches `pip list --format json` / `uv pip list --format json` so either of
those native tools can stand in for it.

Fake distributions exercise the edge cases (duplicates, malformed metadata, editable detection).
One test cross-checks the real environment against `pip list`, the native tool whose format is
being matched.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.audit_inventory import collect_inventory, main


class _FakeDist:
    """The slice of `importlib.metadata.Distribution` the collector uses."""

    def __init__(self, name: str | None, version: str | None, direct_url: str | None = None):
        meta = {}
        if name is not None:
            meta["Name"] = name
        if version is not None:
            meta["Version"] = version
        self.metadata = meta
        self._direct_url = direct_url

    def read_text(self, filename: str) -> str | None:
        return self._direct_url if filename == "direct_url.json" else None


def _as_run_by_the_workflow(monkeypatch) -> None:
    """`python scripts/audit_inventory.py` has `scripts/` first on sys.path, not the repo root.

    pytest puts the repo root there instead, where the gitignored `moldetr.egg-info` build artefact
    lives. Removing it reproduces the workflow's view for the tests that read the real environment.
    """
    repo = Path(__file__).resolve().parent.parent
    kept = [entry for entry in sys.path if Path(entry or ".").resolve() != repo]
    monkeypatch.setattr(sys, "path", kept)


def _editable_url(path: str = "/work/moldetr") -> str:
    return json.dumps({"url": f"file://{path}", "dir_info": {"editable": True}})


@pytest.mark.unit
def test_names_are_canonical_and_versions_are_exact_including_local_suffix() -> None:
    dists = [_FakeDist("Zope.Interface", "5.0"), _FakeDist("torch", "2.15.0+cpu")]
    assert collect_inventory(dists) == [
        {"name": "zope-interface", "version": "5.0"},
        {"name": "torch", "version": "2.15.0+cpu"},
    ]


@pytest.mark.unit
def test_editable_installs_are_marked_with_the_native_editable_key() -> None:
    inventory = collect_inventory(
        [
            _FakeDist("moldetr", "1.4.2", _editable_url("/work/moldetr")),
            _FakeDist("pinned", "1.0", json.dumps({"url": "https://x/y.whl", "archive_info": {}})),
            _FakeDist("plain", "1.0"),
        ]
    )
    by_name = {entry["name"]: entry for entry in inventory}
    assert by_name["moldetr"]["editable_project_location"] == "file:///work/moldetr"
    assert "editable_project_location" not in by_name["pinned"]
    assert "editable_project_location" not in by_name["plain"]


@pytest.mark.unit
def test_a_non_editable_direct_url_install_is_not_reported_as_editable() -> None:
    url = json.dumps({"url": "file:///src/x", "dir_info": {"editable": False}})
    assert collect_inventory([_FakeDist("x", "1", url)]) == [{"name": "x", "version": "1"}]


@pytest.mark.unit
def test_duplicates_are_preserved_for_the_ratchet_to_reject() -> None:
    inventory = collect_inventory([_FakeDist("foo", "1.0"), _FakeDist("Foo", "2.0")])
    assert [e["name"] for e in inventory] == ["foo", "foo"]


@pytest.mark.unit
@pytest.mark.parametrize("name,version", [(None, "1.0"), ("x", None), ("", "1.0"), ("x", "")])
def test_malformed_metadata_is_recorded_as_null_not_guessed(name, version) -> None:
    (entry,) = collect_inventory([_FakeDist(name, version)])
    assert entry["name"] is None or entry["version"] is None


@pytest.mark.unit
def test_unreadable_direct_url_json_is_not_silently_treated_as_non_editable() -> None:
    """A broken `direct_url.json` could be an editable install; fail closed by marking it."""
    (entry,) = collect_inventory([_FakeDist("moldetr", "1.4.2", "{not json")])
    assert entry["editable_project_location"] == "<unreadable direct_url.json>"


class _UnreadableDist(_FakeDist):
    def __init__(self, error: Exception) -> None:
        super().__init__("moldetr", "1.4.2")
        self._error = error

    def read_text(self, filename: str) -> str | None:
        raise self._error


@pytest.mark.unit
@pytest.mark.parametrize(
    "error", [PermissionError("denied"), UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad")]
)
def test_an_unreadable_direct_url_file_is_marked_not_skipped(error: Exception) -> None:
    """`read_text` raising is a different path from unparseable JSON; both must fail closed."""
    (entry,) = collect_inventory([_UnreadableDist(error)])
    assert entry["editable_project_location"] == "<unreadable direct_url.json>"


@pytest.mark.unit
def test_main_writes_the_file_and_exits_zero_for_a_well_formed_environment(
    tmp_path: Path, monkeypatch
) -> None:
    _as_run_by_the_workflow(monkeypatch)
    out = tmp_path / "inventory.json"
    assert main([str(out)]) == 0
    entries = json.loads(out.read_text(encoding="utf-8"))
    names = [entry["name"] for entry in entries]
    assert "pytest" in names  # the tool running this test
    assert len(names) == len(set(names)), "duplicate distributions in the test environment"


def _write_egg_info(directory: Path, name: str) -> None:
    info = directory / f"{name}.egg-info"
    info.mkdir(parents=True)
    (info / "PKG-INFO").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 9.9\n")


@pytest.mark.unit
def test_the_current_directory_is_not_searched_but_other_path_entries_are(
    tmp_path: Path, monkeypatch
) -> None:
    """A gitignored `moldetr.egg-info` build artefact in the checkout root is not an install.

    Found by running the collector under pytest, which puts the repo root on `sys.path`: the
    editable project then appeared twice (once as the real `dist-info`, once as this stray
    `egg-info`) and the duplicate check rightly refused it. `pip` removes `''` and the current
    directory from `sys.path` for the same reason, so the collector mirrors that. The second half is
    the positive control: an egg-info on any other path entry IS still reported.
    """
    here, elsewhere = tmp_path / "cwd", tmp_path / "elsewhere"
    here.mkdir()
    _write_egg_info(here, "stray-artifact")
    _write_egg_info(elsewhere, "installed-elsewhere")
    monkeypatch.chdir(here)
    monkeypatch.setattr(sys, "path", ["", str(here), str(elsewhere)])
    names = {entry["name"] for entry in collect_inventory()}
    assert "installed-elsewhere" in names
    assert "stray-artifact" not in names


@pytest.mark.unit
def test_main_exits_nonzero_but_still_writes_when_a_distribution_is_malformed(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    import scripts.audit_inventory as module

    monkeypatch.setattr(module.metadata, "distributions", lambda **_: [_FakeDist(None, "1.0")])
    out = tmp_path / "inventory.json"
    assert module.main([str(out)]) == 1
    assert out.exists()
    assert "MALFORMED" in capsys.readouterr().out


@pytest.mark.unit
def test_main_refuses_an_empty_environment(tmp_path: Path, monkeypatch) -> None:
    import scripts.audit_inventory as module

    monkeypatch.setattr(module.metadata, "distributions", lambda **_: [])
    assert module.main([str(tmp_path / "inventory.json")]) == 1


@pytest.mark.unit
def test_real_environment_agrees_with_pip_list(monkeypatch) -> None:
    """The collector and the native tool whose format it copies must describe one environment."""
    _as_run_by_the_workflow(monkeypatch)
    if importlib.util.find_spec("pip") is None:
        pytest.skip("pip is not installed in this interpreter; cannot cross-check `pip list`")
    from scripts.pip_audit_ratchet import _canonical

    listed = json.loads(
        subprocess.run(
            [sys.executable, "-m", "pip", "list", "--format", "json"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    expected = {
        (_canonical(e["name"]), e["version"], bool(e.get("editable_project_location")))
        for e in listed
    }
    actual = {
        (e["name"], e["version"], bool(e.get("editable_project_location")))
        for e in collect_inventory()
    }
    assert actual == expected
