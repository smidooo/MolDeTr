"""Both notebooks must run one pinned source, check the runtime first, and never go public by default.

Most checks are static: JSON and string inspection of the notebook cells, each run against seeded
mutants so the check is shown to fire. Three kinds of cell are also EXECUTED, always synthetically and
in this process: the pin cell (with the interpreter tuple substituted, to prove an unpinned revision
stops before any git command), the bootstrap cell (against a fake ``subprocess.run`` and a booby-trapped
helper in a temporary directory, to prove no repository code runs after a failed or unverified
step), and the quickstart preview cell (against a tiny synthetic PNG and a fake helper object, to prove
it yields a displayable Pillow image and leaves the raw artifact untouched). Nothing here imports the
app or the model, and no Colab runtime, network, real clone, checkpoint, package install or server is
involved. ``tests/test_colab_setup.py`` covers the helper the notebooks call; this file covers the
notebooks themselves.

The pin is deliberately allowed to be the PENDING marker: the source commit it must name cannot exist
until the source is committed, and a later, separately reviewed commit replaces the marker. While it
is pending the notebooks refuse to run, and ``test_pin_gate_state_is_explicit`` says which state the
repository is in.
"""

from __future__ import annotations

import copy
import json
import re
import subprocess
from pathlib import Path

import pytest

from scripts.colab_setup import PENDING_REVISION, PUBLIC_LINK_APPROVAL

REPO = Path(__file__).resolve().parent.parent
NAMES = ("MolDeTr_colab_demo.ipynb", "MolDeTr_quickstart.ipynb")
PIN_RE = re.compile(r'^SOURCE_REVISION = "([^"]*)"$', re.M)
FORBIDDEN = (
    "drive.mount",
    "google.colab",
    "share=True",
    "git+",
    "raw.githubusercontent.com",
    "--depth",
    "wget",
    "pip -q install",
    "pip install",
    "conda",
    "/main/",
    "@main",
    "--system",
    "uv pip",
    "-m pip",
    "unlink",
    "rmtree",
    "!git",
    "%cd",
    "scripts.colab_setup",
)
#: Model, app and numeric code must never be imported into the base kernel: it only orchestrates.
BASE_IMPORT = re.compile(
    r"^\s*(?:import|from)\s+(?:torch|torchvision|gradio|moldetr|app|numpy|scipy|pandas|matplotlib"
    r"|plotly|fastai|huggingface_hub)\b",
    re.M,
)
PIN_DEFAULTS = (
    'NOTEBOOK_REVISION = ""',
    'PERSISTENT_CACHE = ""',
    'PERSISTENT_CACHE_APPROVAL = ""',
)


def _load(name: str) -> dict:
    return json.loads((REPO / "notebooks" / name).read_text(encoding="utf-8"))


def _code(nb: dict) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _markdown(nb: dict) -> str:
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")


def _pin_cell(nb: dict) -> str:
    cells = [c for c in _code(nb) if "SOURCE_REVISION =" in c]
    assert len(cells) == 1, "exactly one cell may define SOURCE_REVISION"
    return cells[0]


def violations(nb: dict) -> list[str]:
    """Everything wrong with one notebook; empty means it meets the contract."""
    found = []
    code = _code(nb)
    text = "\n".join(code)
    for token in FORBIDDEN:
        if token in text:
            found.append(f"forbidden token {token!r}")
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    if any(c["outputs"] or c["execution_count"] is not None for c in cells):
        found.append("stored outputs or execution counts")
    pin = _pin_cell(nb)
    if "((3, 12, 13), (3, 13, 18))" not in pin or "sys.version_info[:3] not in" not in pin:
        found.append("no exact 3.12.13 / 3.13.18 interpreter check in the pin cell")
    if not PIN_RE.search(pin) or "[0-9a-f]{40}" not in pin:
        found.append("pin cell does not demand a 40-hex revision")
    first_clone = next((i for i, c in enumerate(code) if '"clone"' in c), None)
    first_pin = next((i for i, c in enumerate(code) if "SOURCE_REVISION =" in c), None)
    if first_pin is None or first_clone is None or first_pin > first_clone:
        found.append("the runtime and pin check must precede the clone")
    clone = next((c for c in code if '"clone"' in c), "")
    if '"checkout", "-q", SOURCE_REVISION' not in clone:
        found.append("checkout is not of the pinned revision")
    for needed in (
        "check=True",
        "if SRC.exists():",
        "spec_from_file_location",
        "--untracked-files=all",
    ):
        if needed not in clone:
            found.append(f"bootstrap lacks {needed!r}")
    if not re.search(r"timeout=\d+", clone):
        found.append("bootstrap commands are not bounded by a numeric timeout")
    if "!=" not in clone or "rev-parse" not in clone or "-z" not in clone:
        found.append(
            "the clone is not independently verified (HEAD and NUL-clean status) before use"
        )
    if (
        not re.search(r"colab\.setup\(\s*SOURCE_REVISION,", text)
        or "colab.provenance_text(result)" not in text
    ):
        found.append("setup and provenance are not run from the pinned helper")
    for default in PIN_DEFAULTS:
        if default not in pin:
            found.append(f"pin cell does not default to {default!r}")
    if BASE_IMPORT.search(text):
        found.append("model, app or numeric code is imported into the base kernel")
    if re.search(r"\bshare\s*=\s*True\b", text) or (
        "start_demo(" in text
        and "approved_share(SHARE_PUBLIC_LINK, PUBLIC_LINK_APPROVAL)" not in text
    ):
        found.append("the demo can create a public link without both approval controls")
    if "start_demo(" in text and not ("demo.lines()" in text and "demo.stop()" in text):
        found.append("the demo has no foreground monitor and stop operation")
    md = _markdown(nb)
    for needed in (
        "Change runtime type",
        "CPU",
        "2026.07",
        "3.12.13",
        "3.13.18",
        "never mounts Google Drive",
    ):
        if needed not in md:
            found.append(f"runtime instructions miss {needed!r}")
    return found


def _pin(nb: dict) -> str:
    match = PIN_RE.search(_pin_cell(nb))
    assert match
    return match.group(1)


@pytest.mark.unit
@pytest.mark.parametrize("name", NAMES)
def test_each_notebook_meets_the_contract(name: str) -> None:
    assert violations(_load(name)) == []


@pytest.mark.unit
def test_both_notebooks_share_one_pin_and_one_bootstrap() -> None:
    demo, quick = (_load(n) for n in NAMES)
    assert _pin(demo) == _pin(quick)
    assert _pin_cell(demo) == _pin_cell(quick)

    def clone(nb: dict) -> str:
        return next(c for c in _code(nb) if '"clone"' in c)

    assert clone(demo) == clone(quick)


@pytest.mark.unit
def test_pin_gate_state_is_explicit() -> None:
    """OPEN while pending, CLOSED only when the pin names a real commit holding this helper."""
    pin = _pin(_load(NAMES[0]))
    if pin == PENDING_REVISION:
        return  # gate OPEN: notebooks are prepared, refuse to run, and must be pinned later
    assert re.fullmatch(r"[0-9a-f]{40}", pin), f"pin {pin!r} is neither pending nor a full SHA"
    done = subprocess.run(
        ["git", "show", f"{pin}:scripts/colab_setup.py"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert done.returncode == 0, f"pinned commit {pin} is unknown here or lacks the setup helper"
    assert done.stdout == (REPO / "scripts" / "colab_setup.py").read_text(encoding="utf-8")


@pytest.mark.unit
def test_ci_unit_jobs_fetch_full_history_for_pin_check() -> None:
    """Every CI job running the unit tier must fetch full git history for `git show <pin>:...`."""
    ci_text = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    jobs_section = ci_text.split("\njobs:\n", 1)[1]
    job_blocks = re.split(r"\n(?=  [a-zA-Z0-9_-]+:\n)", jobs_section)
    unit_jobs = [
        block
        for block in job_blocks
        if "not model and not e2e and not browser and not network" in block
    ]
    assert len(unit_jobs) >= 3, f"expected at least 3 unit-tier CI jobs, found {len(unit_jobs)}"
    missing = [
        block.lstrip().splitlines()[0].rstrip(":")
        for block in unit_jobs
        if not re.search(
            r"uses:\s*actions/checkout@v\d+\s*\n\s+with:\s*\n\s+fetch-depth:\s*0\b", block
        )
    ]
    assert not missing, (
        f"CI unit jobs {missing} use shallow checkout (default fetch-depth: 1), "
        "which breaks `test_pin_gate_state_is_explicit` when SOURCE_REVISION is an ancestor commit"
    )


@pytest.mark.unit
def test_the_demo_creates_no_public_link_by_default_and_is_stoppable() -> None:
    launch = next(c for c in _code(_load(NAMES[0])) if "start_demo(" in c)
    assert "SHARE_PUBLIC_LINK = False" in launch and 'PUBLIC_LINK_APPROVAL = ""' in launch
    assert "approved_share(SHARE_PUBLIC_LINK, PUBLIC_LINK_APPROVAL)" in launch
    assert PUBLIC_LINK_APPROVAL in launch, "the cell must show the exact approval sentence"
    code = "\n".join(_code(_load(NAMES[0])))
    assert "demo.lines()" in code and "demo.stop()" in code


@pytest.mark.unit
def test_the_quickstart_runs_the_prediction_through_the_isolated_environment() -> None:
    code = "\n".join(_code(_load(NAMES[1])))
    assert "run_predict(result)" in code and "load_checkpoint" not in code
    assert "hf_hub_download" not in code and "np.load" not in code


@pytest.mark.unit
def test_both_notebooks_print_the_provenance_after_setup() -> None:
    for name in NAMES:
        assert "print(colab.provenance_text(result))" in "\n".join(_code(_load(name)))


def _mutate(nb: dict, old: str, new: str) -> dict:
    out = copy.deepcopy(nb)
    hit = 0
    for cell in out["cells"]:
        text = "".join(cell["source"])
        if old in text:
            cell["source"] = text.replace(old, new).splitlines(keepends=True)
            hit += 1
    assert hit, f"mutation anchor {old!r} not found"
    return out


MUTANTS = {
    "interpreter check removed": ("((3, 12, 13), (3, 13, 18))", "((3, 12),)"),
    "branch accepted": ('re.fullmatch(r"[0-9a-f]{40}", SOURCE_REVISION)', "SOURCE_REVISION"),
    "unpinned checkout": ('"checkout", "-q", SOURCE_REVISION', '"checkout", "-q", "main"'),
    "shallow floating clone": ('"clone", "-q",', '"clone", "-q", "--depth", "1",'),
    "magic clone": ("SRC = Path(SOURCE_DIR)", "!git clone x\nSRC = Path(SOURCE_DIR)"),
    "directory change magic": ("SRC = Path(SOURCE_DIR)", "%cd /tmp\nSRC = Path(SOURCE_DIR)"),
    "unchecked subprocess": ("check=True", "check=False"),
    "no bound on commands": ("timeout=600", "timeout=None"),
    "existing directory trusted": ("if SRC.exists():", "if False:"),
    "helper imported by name": (
        "colab = importlib",
        "from scripts.colab_setup import setup\ncolab = importlib",
    ),
    "no HEAD verification": (
        ".strip() != SOURCE_REVISION or _git(",
        ".strip() == SOURCE_REVISION and _git(",
    ),
    "untracked files not looked for": ('"--untracked-files=all", ', ""),
    "drive mounted": (
        "SRC = Path(SOURCE_DIR)",
        "from google.colab import drive; drive.mount('/x')\nSRC = Path(SOURCE_DIR)",
    ),
    "pip recipe": ("SRC = Path(SOURCE_DIR)", "!pip install foo\nSRC = Path(SOURCE_DIR)"),
    "setup skipped": ("result = colab.setup(", "result = dict("),
    "system install": (
        "SRC = Path(SOURCE_DIR)",
        "!uv pip install --system numpy\nSRC = Path(SOURCE_DIR)",
    ),
    "base kernel torch import": ("SRC = Path(SOURCE_DIR)", "import torch\nSRC = Path(SOURCE_DIR)"),
    "base kernel app import": (
        "SRC = Path(SOURCE_DIR)",
        "from app import launch_app\nSRC = Path(SOURCE_DIR)",
    ),
    "persistent cache pre-approved": (
        'PERSISTENT_CACHE_APPROVAL = ""',
        'PERSISTENT_CACHE_APPROVAL = "yes"',
    ),
    "persistent cache preset": (
        'PERSISTENT_CACHE = ""',
        'PERSISTENT_CACHE = "/content/drive/MyDrive/x"',
    ),
    "notebook revision preset": (
        'NOTEBOOK_REVISION = ""',
        'NOTEBOOK_REVISION = "0123456789abcdef0123456789abcdef01234567"',
    ),
    "runtime text removed": ("2026.07", "2026.00"),
}


@pytest.mark.unit
@pytest.mark.parametrize("label", MUTANTS)
@pytest.mark.parametrize("name", NAMES)
def test_the_contract_fires_on_a_seeded_defect(name: str, label: str) -> None:
    old, new = MUTANTS[label]
    mutant = _mutate(_load(name), old, new)
    assert violations(mutant), f"{label}: the contract accepted a defective notebook"


@pytest.mark.unit
@pytest.mark.parametrize("name", NAMES)
def test_stored_outputs_are_rejected(name: str) -> None:
    mutant = copy.deepcopy(_load(name))
    first_code = next(c for c in mutant["cells"] if c["cell_type"] == "code")
    first_code["outputs"] = [{"output_type": "stream", "text": ["x"]}]
    assert any("stored outputs" in v for v in violations(mutant))


@pytest.mark.unit
def test_a_public_link_in_the_demo_is_refused() -> None:
    mutant = _mutate(
        _load(NAMES[0]),
        "share = colab.approved_share(SHARE_PUBLIC_LINK, PUBLIC_LINK_APPROVAL)",
        "share = True",
    )
    assert any("public link" in v for v in violations(mutant))


# --- the bootstrap cell, executed against a fake git: untrusted code must never run first ------------

import types  # noqa: E402

REV = "0123456789abcdef0123456789abcdef01234567"


def _cell(name: str, needle: str) -> str:
    return next(c for c in _code(_load(name)) if needle in c)


class FakeGit:
    """Records every subprocess call and scripts git's answers; the 'repo' holds a booby-trapped helper."""

    def __init__(self, src: Path, *, fail: str = "", head: str = REV, status: str = "") -> None:
        self.src, self.fail, self.head, self.status, self.calls, self.kwargs = (
            src,
            fail,
            head,
            status,
            [],
            [],
        )

    def __call__(self, cmd, **kw):
        import subprocess as sp

        self.calls.append(list(cmd))
        self.kwargs.append(kw)
        verb = next(a for a in cmd[1:] if a in {"clone", "checkout", "rev-parse", "status"})
        if verb == self.fail:
            raise sp.CalledProcessError(128, cmd)
        if verb == "clone":
            (self.src / "scripts").mkdir(parents=True)
            (self.src / "scripts" / "colab_setup.py").write_text(
                f"import pathlib\npathlib.Path({str(self.src.parent / 'EXECUTED')!r}).write_text('ran')\n"
                "SETUP = 'verified helper'\n",
                encoding="utf-8",
            )
        out = {"rev-parse": self.head + "\n", "status": self.status}.get(verb, "")
        return types.SimpleNamespace(returncode=0, stdout=out, stderr="")


def _boot(tmp_path: Path, monkeypatch, name: str = NAMES[1], **kw):
    import subprocess

    src = tmp_path / "src"
    fake = FakeGit(src, **kw)
    monkeypatch.setattr(subprocess, "run", fake)
    ns = {"SOURCE_DIR": str(src), "SOURCE_REVISION": REV}
    return fake, ns, _cell(name, '"clone"'), tmp_path / "EXECUTED"


@pytest.mark.unit
@pytest.mark.parametrize("name", NAMES)
def test_the_verified_helper_is_loaded_by_file_under_a_unique_name(
    tmp_path, monkeypatch, name
) -> None:
    import sys

    fake, ns, cell, marker = _boot(tmp_path, monkeypatch, name)
    stale = types.ModuleType("scripts.colab_setup")
    stale.SETUP = "STALE shadow"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "scripts.colab_setup", stale)
    exec(compile(cell, "bootstrap", "exec"), ns)  # noqa: S102
    assert marker.read_text() == "ran" and ns["colab"].SETUP == "verified helper"
    assert ns["colab"].__name__ == "moldetr_colab_setup_" + REV[:12]
    assert ns["colab"].__file__ == str(tmp_path / "src" / "scripts" / "colab_setup.py")
    assert all(kw.get("check") is True and kw.get("timeout") for kw in fake.kwargs)
    verbs = [
        next(a for a in c[1:] if a in {"clone", "checkout", "rev-parse", "status"})
        for c in fake.calls
    ]
    assert verbs == ["clone", "checkout", "rev-parse", "status"]
    status_call = fake.calls[3]
    assert "-z" in status_call and "--untracked-files=all" in status_call


@pytest.mark.unit
@pytest.mark.parametrize(
    "scenario",
    [
        {"fail": "clone"},
        {"fail": "checkout"},
        {"fail": "rev-parse"},
        {"fail": "status"},
        {"head": "f" * 40},
        {"status": " M scripts/colab_setup.py\0"},
        {"status": "?? numpy.py\0"},
    ],
)
def test_a_booby_trapped_helper_never_runs_when_any_step_or_identity_check_fails(
    tmp_path, monkeypatch, scenario
) -> None:
    fake, ns, cell, marker = _boot(tmp_path, monkeypatch, **scenario)
    with pytest.raises((SystemExit, Exception)):
        exec(compile(cell, "bootstrap", "exec"), ns)  # noqa: S102
    assert not marker.exists(), "repository code ran although verification failed"
    assert "colab" not in ns


@pytest.mark.unit
def test_an_existing_source_directory_is_never_trusted_and_nothing_is_executed(
    tmp_path, monkeypatch
) -> None:
    fake, ns, cell, marker = _boot(tmp_path, monkeypatch)
    (tmp_path / "src" / "scripts").mkdir(parents=True)
    (tmp_path / "src" / "scripts" / "colab_setup.py").write_text(
        f"import pathlib\npathlib.Path({str(marker)!r}).write_text('ran')\n", encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="not owned"):
        exec(compile(cell, "bootstrap", "exec"), ns)  # noqa: S102
    assert fake.calls == [] and not marker.exists()


def _assigned_pin(cell: str) -> object:
    """The literal the cell assigns to SOURCE_REVISION, read from its AST, not from its text."""
    import ast

    values = [
        ast.literal_eval(node.value)
        for node in ast.walk(ast.parse(cell))
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "SOURCE_REVISION" for t in node.targets)
    ]
    assert len(values) == 1, (
        f"expected one SOURCE_REVISION assignment in the AST, found {len(values)}"
    )
    return values[0]


def _substitute_pin(cell: str, pin: str) -> str:
    """Make the cell's ``SOURCE_REVISION`` assignment hold ``pin``, whatever value it holds now.

    Exactly ONE assignment must be replaced and the cell must then really carry ``pin``. This test went
    stale once because it replaced the literal pending marker: after the real commit was pinned that
    matched nothing and the cell silently kept the real value. A changed anchor now fails here, loudly.
    The callback keeps backslashes in ``pin`` from being read as replacement escapes.
    """
    replacement = f"SOURCE_REVISION = {pin!r}"
    changed, count = PIN_RE.subn(lambda _match: replacement, cell)
    assert count == 1, (
        f"expected exactly one SOURCE_REVISION assignment to replace, replaced {count}"
    )
    assert _assigned_pin(changed) == pin, (
        "the cell to be executed does not carry the substituted value"
    )
    return changed


def _on_this_python(cell: str) -> str:
    import sys

    assert cell.count("((3, 12, 13), (3, 13, 18))") == 1, "the interpreter tuple anchor changed"
    return cell.replace("((3, 12, 13), (3, 13, 18))", repr((tuple(sys.version_info[:3]),)))


def _assert_stops_before_git(cell: str, pin: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    called: list = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(a))
    source = _substitute_pin(_on_this_python(cell), pin)
    with pytest.raises(SystemExit, match="not pinned"):
        exec(compile(source, "pin", "exec"), {})  # noqa: S102
    assert called == [], "a git command ran although the revision was not a pinned commit"


@pytest.mark.unit
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("pin", ["PENDING-SOURCE-REVISION-NOT-YET-PINNED", "main", "", REV.upper()])
def test_an_unpinned_revision_stops_before_any_git_command(name, monkeypatch, pin) -> None:
    _assert_stops_before_git(_cell(name, "SOURCE_REVISION ="), pin, monkeypatch)


@pytest.mark.unit
@pytest.mark.parametrize("name", NAMES)
def test_the_committed_pin_cell_passes_the_revision_check_without_running_git(
    name, monkeypatch
) -> None:
    """Positive baseline: the shipped value is a full SHA, so the cell completes and runs no command."""
    import subprocess

    called: list = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(a))
    namespace: dict = {}
    exec(compile(_on_this_python(_cell(name, "SOURCE_REVISION =")), "pin", "exec"), namespace)  # noqa: S102
    assert re.fullmatch(r"[0-9a-f]{40}", namespace["SOURCE_REVISION"])
    assert called == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "cell",
    [
        "x = 1\n",  # the anchor vanished entirely
        "SOURCE_REVISION = 'single-quoted'\n",  # a spelling the pattern does not match
        'SOURCE_REVISION = "a"\nSOURCE_REVISION = "b"\n',  # ambiguous: two assignments
        '# SOURCE_REVISION = "in a comment only"\n',
    ],
)
def test_a_changed_anchor_fails_the_substitution_instead_of_going_stale(cell: str) -> None:
    with pytest.raises(AssertionError, match="exactly one"):
        _substitute_pin(cell, "main")


@pytest.mark.unit
def test_a_substitution_that_replaced_nothing_is_caught_by_the_ast_check(monkeypatch) -> None:
    """The old failure mode: the count says one, but the executed cell still holds the real value."""
    cell = _cell(NAMES[0], "SOURCE_REVISION =")
    monkeypatch.setitem(globals(), "PIN_RE", types.SimpleNamespace(subn=lambda _f, c: (c, 1)))
    with pytest.raises(AssertionError, match="does not carry"):
        _substitute_pin(cell, "main")


@pytest.mark.unit
def test_backslashes_in_a_pin_value_are_not_read_as_replacement_escapes() -> None:
    changed = _substitute_pin(_cell(NAMES[0], "SOURCE_REVISION ="), "a\\1\\g<0>")
    assert _assigned_pin(changed) == "a\\1\\g<0>"


@pytest.mark.unit
def test_removing_the_revision_guard_makes_the_stop_check_fail(monkeypatch) -> None:
    """Negative control: a pin cell without its guard would let `main` through, and this must notice."""
    cell = _cell(NAMES[0], "SOURCE_REVISION =")
    guard = re.compile(
        r'if not re\.fullmatch\(r"\[0-9a-f\]\{40\}", SOURCE_REVISION\):\n(?:    .*\n)+'
    )
    weakened, removed = guard.subn("", cell)
    assert removed == 1, "the guard anchor changed; update this control"
    _assert_stops_before_git(cell, "main", monkeypatch)  # the real cell stops: valid baseline
    with pytest.raises(pytest.fail.Exception):
        _assert_stops_before_git(weakened, "main", monkeypatch)


# --- the quickstart preview uses Pillow, a declared dependency, not IPython ----------------------------


def _predict_cell() -> str:
    return next(c for c in _code(_load(NAMES[1])) if "run_predict(" in c)


def _run_cell(source: str, namespace: dict):
    """Execute a cell the way a notebook does: all but the last statement, then eval the last one."""
    import ast

    tree = ast.parse(source)
    assert isinstance(tree.body[-1], ast.Expr), (
        "the last statement must be a bare expression to display"
    )
    head = ast.Module(body=tree.body[:-1], type_ignores=[])
    exec(compile(head, "cell", "exec"), namespace)  # noqa: S102
    return eval(compile(ast.Expression(tree.body[-1].value), "cell", "eval"), namespace)  # noqa: S307


@pytest.mark.unit
def test_the_quickstart_preview_imports_nothing_from_ipython() -> None:
    cell = _predict_cell()
    assert "IPython" not in cell and "display(" not in cell
    assert "from PIL import Image" in cell


@pytest.mark.unit
def test_the_quickstart_preview_cell_yields_the_saved_png_as_a_displayable_image(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from PIL import Image

    png = tmp_path / "prediction.png"
    Image.new("RGB", (4, 3), (10, 20, 30)).save(png)
    raw = png.read_bytes()
    record = tmp_path / "prediction.json"
    record.write_text(
        json.dumps(
            {
                "rows": [{"delta": 1.0}],
                "torch": "9.9.9+cpu",
                "device": "cpu",
                "torch_cuda_build": None,
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def run_predict(result):
        calls.append(result)
        return {"json": str(record), "figure": str(png)}

    namespace = {"colab": types.SimpleNamespace(run_predict=run_predict), "result": {"marker": 1}}
    shown = _run_cell(_predict_cell(), namespace)
    assert calls == [{"marker": 1}]
    assert isinstance(shown, Image.Image) and shown.size == (4, 3)
    assert shown._repr_png_()[:8] == b"\x89PNG\r\n\x1a\n", (
        "the notebook front end renders this repr"
    )
    assert getattr(shown, "fp", None) is None, "no file handle is left open on the artifact"
    assert png.read_bytes() == raw, "the raw PNG artifact is preserved byte for byte"
    out = capsys.readouterr().out
    assert "9.9.9+cpu" in out and "device cpu" in out and "{'delta': 1.0}" in out


@pytest.mark.unit
def test_the_preview_cell_fails_loudly_when_the_figure_is_missing(tmp_path: Path) -> None:
    record = tmp_path / "p.json"
    record.write_text(
        json.dumps({"rows": [], "torch": "t", "device": "cpu", "torch_cuda_build": None}),
        encoding="utf-8",
    )
    ns = {
        "colab": types.SimpleNamespace(
            run_predict=lambda r: {"json": str(record), "figure": str(tmp_path / "none.png")}
        ),
        "result": {},
    }
    with pytest.raises(FileNotFoundError):
        _run_cell(_predict_cell(), ns)


COLAB_DEFAULT_SOURCE_DIR = Path("/content/MolDeTr")


def _sequence(
    pin_cell: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    set_dir_after_pin: bool = True,
) -> tuple[list, list]:
    """Run the pin cell and then the bootstrap cell like a notebook; return (git calls, host reads).

    The real pin cell assigns ``SOURCE_DIR = "/content/MolDeTr"``, so executing it overwrites any
    temporary path put in the namespace beforehand. The temporary path is therefore set AFTER the pin
    cell and BEFORE the bootstrap cell. The real Colab directory is only ever PRETENDED to exist (a
    patched ``Path.exists`` for that one path, which records that it was consulted); nothing under
    ``/content`` is created, read or listed.
    """
    import subprocess

    calls: list = []
    host_reads: list = []
    original_exists = Path.exists

    def exists(path: Path) -> bool:
        if path == COLAB_DEFAULT_SOURCE_DIR:
            host_reads.append(str(path))
            return True  # synthetic host condition
        return original_exists(path)

    monkeypatch.setattr(Path, "exists", exists)

    def fake_run(cmd, **_kw):
        calls.append(list(cmd))
        raise subprocess.CalledProcessError(128, cmd)  # stop at the first git command

    monkeypatch.setattr(subprocess, "run", fake_run)
    target = str(tmp_path / "never-created")
    namespace: dict = {} if set_dir_after_pin else {"SOURCE_DIR": target}
    source = _substitute_pin(_on_this_python(pin_cell), "main")
    try:
        exec(compile(source, "pin", "exec"), namespace)  # noqa: S102
        if set_dir_after_pin:
            namespace["SOURCE_DIR"] = target  # after the pin cell has assigned its own default
        exec(compile(_cell(NAMES[0], '"clone"'), "bootstrap", "exec"), namespace)  # noqa: S102
    except (SystemExit, subprocess.CalledProcessError):
        pass
    assert not (tmp_path / "never-created").exists(), "the fake git must not have cloned anything"
    return calls, host_reads


def _assert_isolated(calls: list, host_reads: list, tmp_path: Path) -> None:
    assert host_reads == [], f"the sequence consulted the real Colab location: {host_reads}"
    assert not any("/content" in part for call in calls for part in call), calls


def _guardless(cell: str) -> str:
    guard = re.compile(
        r'if not re\.fullmatch\(r"\[0-9a-f\]\{40\}", SOURCE_REVISION\):\n(?:    .*\n)+'
    )
    weakened, removed = guard.subn("", cell)
    assert removed == 1, "the guard anchor changed; update this control"
    return weakened


@pytest.mark.unit
def test_without_its_guard_the_pin_cell_would_hand_an_unpinned_revision_to_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gives ``called == []`` teeth: the pin cell alone never calls git, so the guarantee is the sequence.

    With the guard intact the pin cell exits and git is never reached; with the guard removed the
    bootstrap cell DOES start issuing git commands for the unpinned value, which is the harm the guard
    exists to prevent. Both runs use only a temporary directory, even if ``/content/MolDeTr`` exists.
    """
    cell = _cell(NAMES[0], "SOURCE_REVISION =")
    guarded, reads = _sequence(cell, tmp_path, monkeypatch)
    assert guarded == [], "with the guard, git is never reached"
    _assert_isolated(guarded, reads, tmp_path)
    unguarded, reads = _sequence(_guardless(cell), tmp_path, monkeypatch)
    assert unguarded and unguarded[0][:2] == ["git", "clone"], "without it, git clone would run"
    assert unguarded[0][-1] == str(tmp_path / "never-created"), "git must see the temporary target"
    _assert_isolated(unguarded, reads, tmp_path)


@pytest.mark.unit
def test_the_sequence_never_touches_the_real_colab_directory_even_if_it_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression for the R11 defect: the pretended-existing default must never influence the result."""
    cell = _cell(NAMES[0], "SOURCE_REVISION =")
    for pin_cell in (cell, _guardless(cell)):
        calls, reads = _sequence(pin_cell, tmp_path, monkeypatch)
        _assert_isolated(calls, reads, tmp_path)


@pytest.mark.unit
def test_setting_the_directory_before_the_pin_cell_is_detected_as_non_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Negative control: the original ordering (temp path first, pin cell second) must FAIL isolation."""
    calls, reads = _sequence(
        _guardless(_cell(NAMES[0], "SOURCE_REVISION =")),
        tmp_path,
        monkeypatch,
        set_dir_after_pin=False,
    )
    assert reads == [str(COLAB_DEFAULT_SOURCE_DIR)] and calls == [], (
        "the failure mode this guards against"
    )
    with pytest.raises(AssertionError, match="real Colab location"):
        _assert_isolated(calls, reads, tmp_path)
