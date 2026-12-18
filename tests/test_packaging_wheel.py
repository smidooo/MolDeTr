"""The built wheel must run from a clean directory, with no editable-install fallback.

The release claims `moldetr` commands work after `pip install`. The wheel used to hold only the
`moldetr/` package, while `moldetr.cli` imports `scripts.*` and `app` from the repository root and the
GUI reads `app_ui/`, `examples/` and `structured_output/` from there too, so the installed commands
failed with `ModuleNotFoundError` the moment the checkout was not on `sys.path`.

How this test avoids fooling itself:

* The wheel is built from a copy of the tracked files PLUS new, not-yet-committed files that are
  not git-ignored (`git ls-files --cached --others --exclude-standard`), limited to the packaged
  directories, in a temporary directory outside the checkout, with the installed setuptools
  backend and no network. Git-ignored files, including the 974 MB checkpoint, and anything outside
  the packaged list such as `outputs/` cannot be copied in.
* The wheel is unpacked, never installed. Python runs as ``-I -S`` (no site, no `PYTHON*` variables,
  no current directory on the path) with exactly two path entries: the unpacked wheel and the
  virtual environment's third-party packages. An editable install of the checkout is therefore
  invisible, and every module's ``__file__`` is asserted to lie inside the unpacked wheel.
* The working directory is an empty temp directory, so a CWD-relative path cannot quietly succeed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import sysconfig
import warnings
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PACKAGED = [
    "pyproject.toml",
    "README.md",
    "LICENSE",
    "THIRD_PARTY.md",
    "moldetr",
    "scripts",
    "app.py",
    "app_ui",
    "conf",
    "examples",
    "structured_output",
]
REQUIRED = [
    "app.py",
    "moldetr/cli.py",
    "moldetr/assets/extrema.txt",
    "app_ui/theme.py",
    "app_ui/fonts/SpaceGrotesk-latin-var.woff2",
    "app_ui/fonts/OFL.txt",
    "examples/roi_S8_example.npz",
    "examples/roi_S10_example.npz",
    "examples/synthetic_example.npz",
    "structured_output/experimental_matched_pairs.json",
    "structured_output/all_rois_combined.json",
    "structured_output/roi_S1.json",
    "conf/config_big.yaml",
    "conf/files/spin_system.yaml",
    "conf/fixed_distortions/SNR_100.yaml",
    "scripts/predict.py",
    "scripts/aggregate_experimental.py",
    "scripts/quick_validation.py",
    "scripts/evaluate_synthetic.py",
    "scripts/simulate_and_predict.py",
]
HEAVY_SUFFIXES = (".pth", ".pt", ".ckpt", ".safetensors", ".bin", ".h5", ".pkl")
VENV_SITE = sysconfig.get_paths()["purelib"]
BUILD_PROGRAM = """\
import sys
from setuptools import build_meta

print(build_meta.build_wheel(sys.argv[1]))
"""
PROBE_TIMEOUT = 55  # seconds; every subprocess here is a small, bounded probe


def _write_program(directory: Path, name: str, source: str) -> Path:
    """Write a Python program to an owned temp file with explicit LF endings (never `-c`)."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(source, encoding="utf-8", newline="\n")
    return path


class Built:
    def __init__(self, root: Path, wheel: Path) -> None:
        self.root, self.wheel = root, wheel
        self.site = root / "site"
        self.cwd = root / "cwd"
        self.programs = root / "programs"
        self.names = zipfile.ZipFile(wheel).namelist()


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> Built:
    root = tmp_path_factory.mktemp("wheel")
    src, out = root / "src", root / "dist"
    listing = subprocess.run(
        # Tracked plus new-but-not-yet-committed files; git-ignored ones (the checkpoint) stay out.
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *PACKAGED],
        cwd=REPO,
        capture_output=True,
        check=True,
        timeout=30,
    ).stdout
    for rel in filter(None, (p.decode() for p in listing.split(b"\0"))):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, src / rel)
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            str(_write_program(root / "programs", "build_wheel.py", BUILD_PROGRAM)),
            str(out),
        ],
        cwd=src,
        capture_output=True,
        text=True,
        timeout=PROBE_TIMEOUT,
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-3000:]
    wheel = out / proc.stdout.strip().splitlines()[-1]
    result = Built(root, wheel)
    zipfile.ZipFile(wheel).extractall(result.site)
    result.cwd.mkdir()
    return result


def _isolated(
    built: Built, script: str, timeout: int = PROBE_TIMEOUT
) -> subprocess.CompletedProcess:
    """Run `script` (as a temp .py file) with only the unpacked wheel and venv packages importable."""
    prelude = f"import sys; sys.path[:0] = [{str(built.site)!r}, {VENV_SITE!r}]\n"
    count = len(list(built.programs.glob("probe_*.py"))) if built.programs.exists() else 0
    program = _write_program(built.programs, f"probe_{count:02d}.py", prelude + script)
    env = {k: v for k, v in os.environ.items() if k != "MOLDETR_CHECKPOINT"}
    return subprocess.run(
        [sys.executable, "-I", "-S", str(program)],
        cwd=built.cwd,
        capture_output=True,
        text=True,
        timeout=min(timeout, PROBE_TIMEOUT),
        env=env,
    )


def _ok(proc: subprocess.CompletedProcess) -> str:
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-2500:]
    return proc.stdout


@pytest.mark.wheel
def test_wheel_ships_the_required_resources_and_no_weights(built):
    missing = [name for name in REQUIRED if name not in built.names]
    assert not missing, f"missing from the wheel: {missing}"
    heavy = [n for n in built.names if n.lower().endswith(HEAVY_SUFFIXES)]
    outputs = [n for n in built.names if n.split("/")[0] in ("outputs", ".agent", "tests")]
    assert not heavy and not outputs, f"unexpected payload: {heavy + outputs}"
    npz = sorted(n for n in built.names if n.endswith(".npz"))
    assert npz == [f"examples/{k}_example.npz" for k in ("roi_S10", "roi_S8", "synthetic")]
    assert built.wheel.stat().st_size < 5_000_000, "the wheel is suspiciously large"


@pytest.mark.wheel
def test_imports_resolve_to_the_unpacked_wheel_not_the_checkout(built):
    script = (
        "import json, moldetr, moldetr.cli, app_ui, scripts.quick_validation as q\n"
        "print(json.dumps([moldetr.__file__, moldetr.cli.__file__, app_ui.__file__, q.__file__]))\n"
    )
    files = json.loads(_ok(_isolated(built, script)).splitlines()[-1])
    site = built.site.resolve().as_posix()
    assert all(Path(f).resolve().as_posix().startswith(site) for f in files), files
    assert not any(str(REPO) in f for f in files)


@pytest.mark.wheel
def test_reproduce_prints_the_paper_medians_from_the_wheel(built):
    out = _ok(_isolated(built, "from moldetr.cli import main; main(['reproduce'])"))
    assert "Matched spin-system pairs: 215 | couplings: 123" in out
    assert "median |dd| = 0.90 Hz" in out and "median |dJ| = 0.20 Hz" in out
    assert "proton-count accuracy (overall) = 93.5 %" in out


@pytest.mark.wheel
def test_quick_validation_passes_all_three_gates_from_the_wheel(built):
    out = _ok(_isolated(built, "from moldetr.cli import main; main(['quick-validation'])"))
    assert "3/3 gating checks passed" in out
    for gate in ("structured_output", "config_imports", "module_imports"):
        assert f"[PASS] {gate}" in out


HELP_SCRIPT = """
import contextlib, importlib.util, io, json, sys
from unittest import mock
# The `eval` extra (seaborn, cmcrameri) is optional. Where it is genuinely absent, stub ONLY those
# modules so Hydra's own --help still runs against the wheel's conf/ tree. Reported, never hidden.
stubbed = [m for m in ("seaborn", "cmcrameri") if importlib.util.find_spec(m) is None]
for name in stubbed:
    sys.modules[name] = mock.MagicMock()
from moldetr import cli
result = {}
for cmd in [*cli.COMMANDS, "app"]:
    buf, code, err = io.StringIO(), 0, ""
    try:
        with contextlib.redirect_stdout(buf):
            cli.main([cmd, "--help"])
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        err = "" if isinstance(exc.code, int) or exc.code is None else str(exc.code)[:300]
    except BaseException as exc:
        code, err = 99, f"{type(exc).__name__}: {exc}"[:300]
    result[cmd] = {"code": code, "out": buf.getvalue()[:3000], "err": err}
print("JSON:" + json.dumps({"stubbed": stubbed, "result": result}))
"""


@pytest.mark.wheel
def test_every_command_prints_help_from_the_wheel(built):
    payload = json.loads(_ok(_isolated(built, HELP_SCRIPT)).rsplit("JSON:", 1)[1])
    result, stubbed = payload["result"], payload["stubbed"]
    failing = {c: r for c, r in result.items() if r["code"] != 0 or not r["out"].strip()}
    assert set(result) >= {"predict", "reproduce", "quick-validation", "evaluate-synthetic", "app"}
    assert not failing, failing
    hydra = result["evaluate-synthetic"]["out"]
    assert "powered by Hydra" in hydra and "fixed_distortions" in hydra, hydra[:600]
    if stubbed:  # visible in the pytest warnings summary, not a silent substitution
        warnings.warn(
            f"optional 'eval' extra not installed ({', '.join(stubbed)}): evaluate-synthetic help "
            "ran with import stubs; the wheel's Hydra config tree was still exercised",
            stacklevel=1,
        )


GUI_SCRIPT = """
import json, pathlib
import app, app_ui.theme as theme
demo = app.build_ui()
examples = sorted(
    s for b in demo.blocks.values() if type(b).__name__ == "Dataset"
    for row in b.raw_samples for s in row
)
print("JSON:" + json.dumps({
    "app": app.__file__, "examples": examples, "examples_dir": str(app.EXAMPLES_DIR),
    "extrema": [app.EXTREMA, pathlib.Path(app.EXTREMA).is_file()],
    "font": [str(theme._FONT_FILE), theme._FONT_FILE.is_file()],
    "checkpoint_exists": pathlib.Path(app.CHECKPOINT).exists(),
}))
"""


@pytest.mark.wheel
def test_gui_builds_from_the_wheel_with_bundled_examples_font_and_extrema(built):
    info = json.loads(_ok(_isolated(built, GUI_SCRIPT)).rsplit("JSON:", 1)[1])
    site = built.site.resolve().as_posix()
    assert Path(info["app"]).resolve().as_posix().startswith(site)
    assert len(info["examples"]) == 3, info["examples"]
    for path in info["examples"]:
        assert Path(path).is_absolute() and Path(path).is_file(), path
        assert Path(path).resolve().as_posix().startswith(site), path
    assert info["extrema"][1] and info["font"][1]
    assert info["checkpoint_exists"] is False, "no checkpoint may ship in the wheel"


@pytest.mark.unit
def test_build_ui_works_when_started_from_another_directory(app_module, monkeypatch, tmp_path):
    """`gr.Examples` got CWD-relative literals, so `python /path/to/app.py` from elsewhere raised
    FileNotFoundError('examples/roi_S10_example.npz') while building the page."""
    monkeypatch.chdir(tmp_path)
    demo = app_module.build_ui()
    # `Dataset.raw_samples` holds the paths as given; the serialised config keeps only basenames.
    examples = sorted(
        s
        for block in demo.blocks.values()
        if type(block).__name__ == "Dataset"
        for row in block.raw_samples
        for s in row
    )
    assert len(examples) == 3, f"example paths not found in the built page: {examples}"
    assert all(Path(p).is_absolute() and Path(p).is_file() for p in examples), examples
