"""Shared, fail-closed setup for the MolDeTr notebooks (stdlib only, runs in the base kernel).

The base kernel only ORCHESTRATES. Every dependency lives in a private uv virtual environment created
OUTSIDE the pinned checkout, and every model or app workload runs through that environment's
interpreter in a subprocess (``scripts/colab_run.py``). Nothing is installed into the system Python,
no pip is used, and no model code is imported into the base kernel.

What is pinned, and where it comes from:

* **Source revision.** A full 40-hex commit SHA supplied by the notebook, never a branch. The notebook
  revision is a different, later commit (a file cannot hold the hash of the commit that contains it);
  it can only be DECLARED by the user, so it is reported as declared and not verifiable here.
  ``PENDING_REVISION`` marks a notebook that is prepared but not pinned: it is refused by name.
* **uv.** Exactly ``UV_WHEEL.version``. An existing uv is used only when it reports that exact version;
  otherwise a private copy is extracted from the hash-verified wheel (size and SHA256 recorded from
  PyPI's JSON metadata, independently checked by the maintainer on 2026-11-09).
* **Checkpoint.** ``moldetr.checkpoint_meta`` (name, Zenodo record, MD5) is the repository trust anchor
  and ``tests/test_colab_setup.py`` pins this module to it. Size and SHA256 were measured on
  2026-11-09 from a cached copy whose MD5 equals that anchor; not re-measured against a fresh download.
* **Bundled examples.** SHA256 of the three files in ``examples/``.

Preservation rule: this module never deletes, truncates or overwrites a file it did not create in the
same call. A mismatching existing checkpoint is refused BEFORE any network access and left alone. A
download goes to an exclusively created staging file; a failed or interrupted download keeps that
staging file; promotion is a hard link, which cannot replace a destination that appeared meanwhile.

Not covered, by design: the dependency set is resolved from ranges in ``deploy/requirements-demo.txt``
at run time (no lockfile), so it is recorded after the fact rather than reproduced; the Colab runtime
image and CPU device cannot be observed from Python, so they are reported as requested, not observed;
persistent storage is never mounted by this code, and using one requires an approval sentence bound to
the exact path; and none of this has been executed on Colab.
"""

from __future__ import annotations

import hashlib
import http.client
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUPPORTED_PYTHON = (3, 12, 13)
SUPPORTED_PYTHONS = ((3, 12, 13), (3, 13, 18))
SUPPORTED_RUNTIME = "CPU 2026.07"
OWNER_MARK = ".moldetr-colab-owner"
OWNER_TEXT = "moldetr colab_setup work directory\n"
PENDING_REVISION = "PENDING-SOURCE-REVISION-NOT-YET-PINNED"
DEMO_REQUIREMENTS = "deploy/requirements-demo.txt"
PUBLIC_LINK_APPROVAL = "I approve creating a public gradio.live link"
PERSISTENT_APPROVAL_PREFIX = "I approve persistent checkpoint storage at "
ZENODO_URL = "https://zenodo.org/api/records/{record}/files/{name}/content"
_SHA1 = re.compile(r"[0-9a-f]{40}")
_KEY_PACKAGES = (
    "torch",
    "torchvision",
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "plotly",
    "gradio",
    "huggingface-hub",
)


class SetupError(RuntimeError):
    """A pinned fact does not hold. The notebook must stop, not continue degraded."""


@dataclass(frozen=True)
class Checkpoint:
    """Identity of one exact checkpoint file."""

    name: str
    zenodo_record: str
    size_bytes: int
    md5: str
    sha256: str


@dataclass(frozen=True)
class WheelSpec:
    """Identity of one exact published wheel."""

    url: str
    size: int
    sha256: str
    version: str


CHECKPOINT = Checkpoint(
    name="model_spin_system_ABCDEFG_exp2.pth",
    zenodo_record="21217102",
    size_bytes=973_617_196,
    md5="faf842d1a1d8beae67e0544e28f226b5",
    sha256="1f98a57b24c9ddbb04ddf16228d327e354928237ec574ee187d8969be5ccdd20",
)
UV_WHEEL = WheelSpec(
    url=(
        "https://files.pythonhosted.org/packages/f6/6b/"
        "dbcffa319e640b3f38fc8764b99031773d4449725ca21854309e436c08f9/"
        "uv-0.12.6-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
    ),
    size=20927695,
    sha256="8cb1c4af10a1037d2e875ac86da32ea0df20a9623e11769d33515d14158cd3c2",
    version="0.12.6",
)
BUNDLED_EXAMPLES = {
    "examples/roi_S10_example.npz": "f7968835d392ec2275aa111ad4e580237c75c35321ec36ba43bf30e555df28e7",
    "examples/roi_S8_example.npz": "9f5eff89b0d89b275ab9ebe8446c00c143b81d97103a7e47e3053495c8d42101",
    "examples/synthetic_example.npz": "fcd4ae38e36c2f57a2128f98cfeb34e6969e3e323fa12a0e287e2e558d73c8c2",
}


# --- cheap refusals ---------------------------------------------------------------------------------


def check_interpreter(version: tuple[int, int, int] | None = None) -> None:
    """Refuse any base interpreter but the supported ones. Python is observed; the image is not."""
    found = tuple(version or sys.version_info[:3])
    if found in SUPPORTED_PYTHONS:
        return
    want = " or ".join(".".join(map(str, v)) for v in SUPPORTED_PYTHONS)
    raise SetupError(
        f"This notebook is supported only on the Colab {SUPPORTED_RUNTIME} or current CPU runtime "
        f"(Python {want}); this session runs Python {'.'.join(map(str, found))}. In Colab open the "
        "Runtime menu, choose Change runtime type, select the CPU hardware accelerator and the "
        "2026.07 or current Python 3.13.18 runtime version, then disconnect and delete the runtime "
        "and run all cells again. Menu wording can differ between Colab releases, so this version "
        "check, not the menu path, is what decides."
    )


def is_pinned(revision: str) -> bool:
    """True for a full lowercase 40-hex commit SHA."""
    return bool(_SHA1.fullmatch(revision))


def require_revision(revision: str) -> str:
    """Return the revision only if it is an explicit, full commit SHA."""
    if revision == PENDING_REVISION:
        raise SetupError(
            "the source revision is pending: this notebook was prepared but not yet pinned to the "
            "commit of the source it must run, so it refuses to run"
        )
    if not is_pinned(revision):
        raise SetupError(
            f"source revision {revision!r} is not a full lowercase 40-hex commit SHA; a branch or "
            "tag name can move and is not accepted"
        )
    return revision


def notebook_revision_label(notebook_revision: str, source_revision: str) -> str:
    """The notebook's own revision, kept separate from the source revision it runs."""
    if notebook_revision == "":
        return "undeclared"
    if not is_pinned(notebook_revision):
        raise SetupError(
            f"notebook revision {notebook_revision!r} must be empty or a 40-hex commit SHA"
        )
    if notebook_revision == source_revision:
        raise SetupError(
            "the notebook revision equals the source revision: that is self-referential, because the "
            "notebook cannot name the commit that contains it"
        )
    return f"{notebook_revision} (declared by the user, not verifiable from inside the notebook)"


def require_outside(path: Path, repo: Path) -> Path:
    """Environments and artifacts must not live inside the pinned checkout, where they could hide."""
    resolved, root = Path(path).resolve(), Path(repo).resolve()
    if resolved == root or root in resolved.parents:
        raise SetupError(f"{path} is inside the pinned checkout {repo}; it must be outside it")
    return Path(path)


# --- checkout ---------------------------------------------------------------------------------------


def _git_raw(repo: Path, *args: str) -> str:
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
        raise SetupError(f"git {' '.join(args)} could not run: {exc}") from exc
    if done.returncode != 0:
        raise SetupError(f"git {' '.join(args)} failed in {repo}: {done.stderr.strip()}")
    return done.stdout


def _status_entries(repo: Path) -> list[tuple[str, str]]:
    """``(XY, path)`` from NUL-delimited porcelain: paths are never quoted or escaped."""
    records = _git_raw(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all").split("\0")
    entries, i = [], 0
    while i < len(records):
        record = records[i]
        i += 1
        if not record:
            continue
        if record[0] in "RC":
            i += 1  # the origin path of a rename or copy is a separate record
        entries.append((record[:2], record[3:]))
    return entries


def verify_checkout(
    repo: Path, revision: str, allowed_untracked: frozenset[str] = frozenset()
) -> None:
    """Exactly the pinned commit, no modified tracked file, and NO untracked file that could shadow it.

    Any untracked path (``numpy.py``, a config, a data file) can change what runs while HEAD still
    reads as the pin, so none is allowed unless it is named in ``allowed_untracked`` as an owned
    output. Environments and downloads belong outside the checkout, so none should be needed.
    """
    require_revision(revision)
    head = _git_raw(repo, "rev-parse", "HEAD").strip()
    if head != revision:
        raise SetupError(f"revision {revision} is not the commit that is checked out ({head})")
    entries = _status_entries(repo)
    modified = [f"{status} {path}" for status, path in entries if status != "??"]
    if modified:
        raise SetupError(
            f"tracked files are modified, so the tree is not the pinned commit: {modified}"
        )
    stray = sorted(
        path for status, path in entries if status == "??" and path not in allowed_untracked
    )
    if stray:
        raise SetupError(f"untracked files can shadow the pinned source and are refused: {stray}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_examples(repo: Path) -> dict[str, str]:
    """Each bundled example must exist and have the recorded SHA256."""
    found = {}
    for rel, expected in BUNDLED_EXAMPLES.items():
        path = repo / rel
        if not path.is_file():
            raise SetupError(f"bundled example missing: {rel}")
        actual = _sha256(path)
        if actual != expected:
            raise SetupError(f"bundled example {rel} has sha256 {actual}, expected {expected}")
        found[rel] = actual
    return found


# --- downloads: exclusive staging, never overwritten, never deleted ----------------------------------

Opener = Callable[[str], Any]


def default_opener(url: str) -> Any:
    """The only network entry point. Callers check the URL first; tests replace this entirely."""
    return urllib.request.urlopen(url, timeout=60)  # noqa: S310 - https and host are checked by callers


def _require_https(url: str, host: str | None = None) -> None:
    if not url.startswith("https://") or (host and not url.startswith(f"https://{host}/")):
        raise SetupError(
            f"refusing {url!r}: only https URLs{f' on {host}' if host else ''} are fetched"
        )


def _stage(opener: Opener, url: str, directory: Path, stem: str, limit: int) -> tuple[Path, int]:
    """Stream ``url`` into a NEW file beside the destination. The file is kept whatever happens."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{stem}.staging-{os.urandom(6).hex()}"
    size = 0
    with open(path, "xb") as out:  # "x": fail rather than ever touch an existing file
        try:
            with opener(url) as response:
                for block in iter(lambda: response.read(1 << 20), b""):
                    size += len(block)
                    if size > limit:
                        out.write(block[: max(0, limit - (size - len(block)))])
                        raise SetupError(
                            f"download is larger than the expected {limit} bytes; the partial file "
                            f"is kept at staging path {path}"
                        )
                    out.write(block)
        except (OSError, http.client.HTTPException) as exc:
            raise SetupError(
                f"download interrupted ({exc}); the partial file is kept at staging path {path}"
            ) from exc
    return path, size


# --- uv ---------------------------------------------------------------------------------------------


def parse_uv_version(output: str) -> str:
    """The exact ``X.Y.Z`` from ``uv --version`` output, or a refusal."""
    match = re.match(r"^uv (\d+\.\d+\.\d+)\b", output.strip())
    if not match:
        raise SetupError(f"cannot read a uv version from {output!r}")
    return match.group(1)


def _run_version(exe: str | Path, runner: Callable[..., Any]) -> str:
    try:
        done = runner([str(exe), "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SetupError(f"{exe} --version could not run: {exc}") from exc
    return parse_uv_version(done.stdout or "")


def _extract_uv(wheel: Path, target: Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        members = [i for i in archive.infolist() if i.filename.endswith("/scripts/uv")]
        if len(members) != 1:
            raise SetupError(
                f"the wheel must contain exactly one uv executable under scripts/, found {len(members)}"
            )
        if members[0].file_size > 200 * 1024 * 1024:
            raise SetupError("the uv executable in the wheel is implausibly large")
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(members[0]) as src, open(target, "xb") as dst:
            for block in iter(lambda: src.read(1 << 20), b""):
                dst.write(block)
    target.chmod(0o755)


def ensure_uv(
    work: Path,
    *,
    wheel: WheelSpec = UV_WHEEL,
    opener: Opener = default_opener,
    runner: Callable[..., Any] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> dict[str, str]:
    """A uv of exactly ``wheel.version``: an existing one that reports it, else a private extraction."""
    ignored = ""
    found = which("uv")
    if found:
        try:
            version = _run_version(found, runner)
        except SetupError as exc:
            ignored = f"ignored existing uv at {found}: {exc}"
        else:
            if version == wheel.version:
                return {
                    "path": found,
                    "version": version,
                    "source": "existing",
                    "ignored_existing": "",
                }
            ignored = f"ignored existing uv {version} at {found}: not the pinned {wheel.version}"
    exe = Path(work) / f"uv-{wheel.version}" / "uv"
    if exe.exists():
        version = _run_version(exe, runner)
        if version != wheel.version:
            raise SetupError(
                f"private uv {exe} reports {version}, not {wheel.version}; left untouched"
            )
        return {
            "path": str(exe),
            "version": version,
            "source": "private-reused",
            "ignored_existing": ignored,
        }
    _require_https(wheel.url, "files.pythonhosted.org")
    staged, size = _stage(
        opener,
        wheel.url,
        Path(work) / f"uv-{wheel.version}-wheel",
        Path(wheel.url).name,
        wheel.size,
    )
    if size != wheel.size or _sha256(staged) != wheel.sha256:
        raise SetupError(
            f"wheel {staged} does not match the recorded size/SHA256; kept, not extracted"
        )
    _extract_uv(staged, exe)
    version = _run_version(exe, runner)
    if version != wheel.version:
        raise SetupError(
            f"extracted uv reports {version}, not {wheel.version}; left in place at {exe}"
        )
    return {
        "path": str(exe),
        "version": version,
        "source": "private-from-wheel",
        "ignored_existing": ignored,
    }


def claim_work_dir(work: Path) -> Path:
    """Create the work directory exclusively and mark it ours, or recognise it as ours on a rerun.

    An existing directory without our mark is somebody else's: it is refused untouched, because
    installing into it, or into a venv inside it, would mutate files this notebook does not own.
    """
    work = Path(work)
    mark = work / OWNER_MARK
    if not work.exists():
        try:
            work.mkdir(parents=True)  # exist_ok stays False: losing a race is a refusal
            with open(mark, "x", encoding="utf-8", newline="\n") as handle:
                handle.write(OWNER_TEXT)
        except FileExistsError as exc:
            raise SetupError(
                f"{work} appeared while it was being claimed; it is not owned"
            ) from exc
        return work
    if mark.is_file() and mark.read_text(encoding="utf-8") == OWNER_TEXT:
        return work
    raise SetupError(
        f"{work} exists and is not owned by this notebook (no valid {OWNER_MARK}); it is left "
        "untouched. Choose another work directory or move this one away"
    )


# --- isolated environment ---------------------------------------------------------------------------


def filtered_requirements(text: str) -> str:
    """The package lines of a requirements file, without index options.

    CPU Torch is selected with ``--torch-backend cpu`` instead of the file's legacy
    ``--extra-index-url``. Direct URLs, VCS, local paths and other options are refused outright.
    """
    keep = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith(("--extra-index-url", "--index-url")):
            continue
        if line.startswith(("-", ".", "/")) or any(t in line for t in ("@", "://", "git+")):
            raise SetupError(
                f"unsupported requirement line {line!r}: only plain package specifiers"
            )
        keep.append(line)
    return "\n".join(keep) + "\n"


def write_requirements(repo: Path, work: Path) -> Path:
    """A content-addressed copy outside the checkout. An existing file is verified, never replaced."""
    body = filtered_requirements((Path(repo) / DEMO_REQUIREMENTS).read_text(encoding="utf-8"))
    path = Path(work) / f"requirements-{hashlib.sha256(body.encode()).hexdigest()[:12]}.txt"
    Path(work).mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != body:
            raise SetupError(
                f"requirements file {path} differs from the checkout's; not overwritten"
            )
        return path
    with open(path, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(body)
    return path


def venv_command(uv: str, venv: Path, python: str) -> list[str]:
    """Create a NEW venv. No --allow-existing, --clear or --force: nothing existing is adopted."""
    return [uv, "venv", "--no-config", "--python", python, str(venv)]


def ensure_venv(uv: str, work: Path, python: str, runner: Callable[..., Any]) -> Path:
    """The venv inside the OWNED work directory: reuse our own, create a new one, adopt nothing else."""
    venv = Path(work) / "venv"
    if venv.exists():
        if (venv / "pyvenv.cfg").is_file():
            return venv
        raise SetupError(f"{venv} exists but is not a venv created here; it is left untouched")
    runner(venv_command(uv, venv, python), check=True, timeout=300)
    if not (venv / "pyvenv.cfg").is_file():
        raise SetupError(f"uv did not produce a venv at {venv}")
    return venv


def venv_python(venv: Path) -> Path:
    return Path(venv) / "bin" / "python"


def install_commands(uv: str, python: Path, requirements: Path) -> list[list[str]]:
    """Install INTO the venv only, with CPU Torch. Never the system Python, never pip."""
    return [
        [uv, "pip", "install", "--no-config", "--python", str(python), "--torch-backend", "cpu",
         "-r", str(requirements)]
    ]  # fmt: skip


def parse_freeze(output: str) -> dict[str, str]:
    """``name==version`` lines to a lowercase-name mapping."""
    found = {}
    for line in output.splitlines():
        match = re.match(r"^([A-Za-z0-9._-]+)==(\S+)$", line.strip())
        if match:
            found[match.group(1).lower()] = match.group(2)
    return found


def installed_versions(
    uv: str, python: Path, runner: Callable[..., Any] = subprocess.run
) -> dict[str, str]:
    done = runner(
        [uv, "pip", "freeze", "--no-config", "--python", str(python)],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    return parse_freeze(done.stdout)


# --- checkpoint -------------------------------------------------------------------------------------


def checkpoint_directory(work: Path, persistent: str, approval: object) -> tuple[Path, str]:
    """Ephemeral by default. A persistent cache needs an approval sentence bound to its exact path."""
    if not persistent:
        return Path(work) / "checkpoint", "ephemeral VM disk (no persistent cache approved)"
    if approval != PERSISTENT_APPROVAL_PREFIX + persistent:
        raise SetupError(
            f"a persistent checkpoint cache at {persistent!r} needs your approval: set the approval "
            f"variable to exactly {PERSISTENT_APPROVAL_PREFIX + persistent!r}. This notebook never "
            "mounts Google Drive; mount it yourself first if that is where the cache is"
        )
    return Path(persistent), f"persistent cache at {persistent} (user-approved path)"


def verify_checkpoint(path: Path, identity: Checkpoint = CHECKPOINT) -> dict[str, Any]:
    """Fail closed unless size, MD5 and SHA256 all equal the pinned identity."""
    if not path.is_file():
        raise SetupError(f"checkpoint not found at {path}")
    size = path.stat().st_size
    if size != identity.size_bytes:
        raise SetupError(f"checkpoint size {size} != pinned {identity.size_bytes} bytes")
    md5, sha = hashlib.md5(), hashlib.sha256()  # md5 is the Zenodo-published anchor, not a defence
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            md5.update(block)
            sha.update(block)
    if md5.hexdigest() != identity.md5:
        raise SetupError(f"checkpoint md5 {md5.hexdigest()} != pinned {identity.md5}")
    if sha.hexdigest() != identity.sha256:
        raise SetupError(f"checkpoint sha256 {sha.hexdigest()} != pinned {identity.sha256}")
    return {
        "name": identity.name,
        "size_bytes": size,
        "md5": identity.md5,
        "sha256": identity.sha256,
    }


def preflight_checkpoint(directory: Path, identity: Checkpoint = CHECKPOINT) -> None:
    """Refuse a mismatching existing checkpoint before any download or install. Touches nothing."""
    final = Path(directory) / identity.name
    if final.exists() or final.is_symlink():
        try:
            verify_checkpoint(final, identity)
        except SetupError as exc:
            raise SetupError(
                f"{final} exists but is not the pinned checkpoint ({exc}). It is preserved untouched; "
                "move it away or choose another cache path"
            ) from exc


def fetch_checkpoint(
    directory: Path,
    identity: Checkpoint = CHECKPOINT,
    *,
    opener: Opener = default_opener,
    url: str | None = None,
) -> dict[str, Any]:
    """Reuse a verified file; otherwise stage, verify and promote without ever overwriting."""
    final = Path(directory) / identity.name
    preflight_checkpoint(directory, identity)
    if final.exists():
        return {**verify_checkpoint(final, identity), "source": "reused", "path": str(final)}
    target = url or ZENODO_URL.format(record=identity.zenodo_record, name=identity.name)
    _require_https(target)
    staged, _ = _stage(opener, target, Path(directory), identity.name, identity.size_bytes)
    try:
        result = verify_checkpoint(staged, identity)
    except SetupError as exc:
        raise SetupError(
            f"downloaded file failed verification ({exc}); kept at staging path {staged}"
        ) from exc
    try:
        os.link(staged, final)  # fails if `final` appeared meanwhile; never replaces it
    except FileExistsError as exc:
        raise SetupError(
            f"{final} appeared while downloading and was left untouched; the verified download is "
            f"kept at staging path {staged}"
        ) from exc
    except OSError as exc:
        raise SetupError(
            f"this filesystem cannot promote without overwriting ({exc}); the verified download is "
            f"kept at staging path {staged}"
        ) from exc
    return {**result, "source": "downloaded", "path": str(final), "staging": str(staged)}


# --- public link ------------------------------------------------------------------------------------


def approved_share(flag: object, phrase: str) -> bool:
    """A public gradio.live link needs BOTH ``flag is True`` and the exact approval phrase."""
    return flag is True and phrase == PUBLIC_LINK_APPROVAL


# --- orchestration ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Steps:
    """The ordered setup steps. Cheap refusals come first; downloads and installs come last."""

    interpreter: Callable[[], Any]
    checkout: Callable[[], Any]
    examples: Callable[[], Any]
    cache: Callable[[], Any]
    uv: Callable[[], Any]
    venv: Callable[[], Any]
    dependencies: Callable[[], Any]
    checkpoint: Callable[[], Any]


def run_setup(steps: Steps, revision: str, notebook_revision: str) -> dict[str, Any]:
    """Run the steps in order, stopping at the first refusal."""
    require_revision(revision)
    result: dict[str, Any] = {
        "revision": revision,
        "notebook_revision": notebook_revision_label(notebook_revision, revision),
    }
    for name in Steps.__dataclass_fields__:
        result[name] = getattr(steps, name)()
    return result


def _python_version(python: Path, runner: Callable[..., Any]) -> str:
    done = runner(
        [str(python), "--version"], capture_output=True, text=True, check=True, timeout=30
    )
    text: str = (done.stdout or done.stderr).strip()
    return text.removeprefix("Python ")


def make_steps(
    repo: Path,
    revision: str,
    work: Path,
    persistent: str = "",
    approval: object = "",
    runner: Callable[..., Any] = subprocess.run,
) -> Steps:
    """The real steps for a notebook running in the checkout ``repo``."""
    state: dict[str, Any] = {}

    def checkout() -> None:
        require_outside(work, repo)
        verify_checkout(repo, revision)

    def cache() -> str:
        claim_work_dir(work)  # before any network or install: an unowned directory is refused
        state["dir"], status = checkpoint_directory(work, persistent, approval)
        preflight_checkpoint(state["dir"])
        return status

    def venv() -> dict[str, str]:
        env = ensure_venv(state["uv"]["path"], Path(work), sys.executable, runner)
        state["python"] = venv_python(env)
        return {
            "base": ".".join(map(str, sys.version_info[:3])),
            "venv": _python_version(state["python"], runner),
        }

    def dependencies() -> dict[str, str]:
        uv = state["uv"]["path"]
        for command in install_commands(uv, state["python"], write_requirements(repo, work)):
            runner(command, check=True)
        return installed_versions(uv, state["python"], runner)

    def uv() -> dict[str, str]:
        found: dict[str, str] = ensure_uv(Path(work), runner=runner)
        state["uv"] = found
        return found

    return Steps(
        interpreter=check_interpreter,
        checkout=checkout,
        examples=lambda: verify_examples(repo),
        cache=cache,
        uv=uv,
        venv=venv,
        dependencies=dependencies,
        checkpoint=lambda: fetch_checkpoint(state["dir"]),
    )


def setup(
    revision: str,
    *,
    repo: Path | None = None,
    work: Path | str = "/content/moldetr_work",
    notebook_revision: str = "",
    persistent_cache: str = "",
    persistent_approval: object = "",
) -> dict[str, Any]:
    """Run the whole setup for the pinned checkout and return a provenance record."""
    root = Path(repo) if repo else Path.cwd()
    steps = make_steps(root, revision, Path(work), persistent_cache, persistent_approval)
    result = run_setup(steps, revision, notebook_revision)
    result.update(
        repo=str(root), work=str(work), venv_python=str(Path(work) / "venv" / "bin" / "python")
    )
    result["python"] = result.pop("venv")
    return result


def provenance_text(result: dict[str, Any]) -> str:
    """What this session is running, separating what was observed from what was requested."""
    ckpt, uv, py = result["checkpoint"], result["uv"], result["python"]
    deps = result["dependencies"]
    key = ", ".join(f"{n}=={deps[n]}" for n in _KEY_PACKAGES if n in deps)
    return "\n".join(
        [
            f"source revision : {result['revision']} (verified checked out; no modified or untracked files)",
            f"notebook rev    : {result['notebook_revision']}",
            f"runtime         : requested/user-confirmed Colab {SUPPORTED_RUNTIME} (not observed: only the Python version is)",
            f"python          : base {py['base']}, isolated venv {py['venv']} (observed)",
            f"uv              : {uv['version']} ({uv['source']}) at {uv['path']}",
            f"dependencies    : {len(deps)} installed in the isolated venv (observed): {key}",
            f"checkpoint      : {ckpt['name']} {ckpt['size_bytes']} bytes, {ckpt['source']}",
            f"  md5 {ckpt['md5']}",
            f"  sha256 {ckpt['sha256']}",
            f"checkpoint path : {ckpt['path']}",
            f"cache           : {result['cache']}",
            "examples        : "
            + ", ".join(f"{k} sha256 {v}" for k, v in sorted(result["examples"].items())),
            "device          : the Torch build and device are recorded by the run when inference runs, not here",
        ]
    )


# --- workloads: always the isolated interpreter, never the base kernel -------------------------------


def _child_env(repo: Path) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "PYTHONHOME"}
    }
    env.update(PYTHONPATH=str(repo), MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    return env


def predict_command(
    python: Path, repo: Path, checkpoint: Path, out: Path
) -> tuple[list[str], dict[str, str]]:
    """Command and environment for the quickstart prediction (bundled, hash-verified example)."""
    example = Path(repo) / "examples" / "roi_S8_example.npz"
    cmd = [str(python), "-u", str(Path(repo) / "scripts" / "colab_run.py"), "predict",
           "--checkpoint", str(checkpoint), "--example", str(example), "--out", str(out)]  # fmt: skip
    return cmd, _child_env(Path(repo))


def run_predict(
    result: dict[str, Any], runner: Callable[..., Any] = subprocess.run
) -> dict[str, str]:
    """Run the prediction in the isolated venv; artifacts go to a NEW directory outside the checkout."""
    out = Path(result["work"]) / "artifacts" / f"run-{os.urandom(4).hex()}"
    out.mkdir(parents=True, exist_ok=False)
    cmd, env = predict_command(
        Path(result["venv_python"]), Path(result["repo"]), Path(result["checkpoint"]["path"]), out
    )
    runner(cmd, cwd=result["repo"], env=env, check=True)
    return {"json": str(out / "prediction.json"), "figure": str(out / "prediction.png")}


class DemoProcess:
    """The one demo this notebook started, and the process GROUP it leads. Nothing else is signalled.

    Gradio spawns an frpc tunnel child and removes it with ``atexit``; SIGTERM on the lone parent can
    bypass that, so the group (parent plus tunnel) is signalled instead. The group id is the one
    recorded at start (``start_new_session=True`` makes the child its own group leader), never looked
    up from a pid found elsewhere. The demo counts as stopped only once that group is OBSERVED gone,
    never because the parent exited.
    """

    def __init__(
        self,
        proc: Any,
        pgid: int | None = None,
        killpg: Callable[[int, int], Any] | None = None,
    ) -> None:
        self.proc = proc
        self.pgid = pgid
        self._killpg: Callable[[int, int], Any] | None = (
            killpg if killpg is not None else getattr(os, "killpg", None)
        )
        self._done = False

    def _require_killpg(
        self, killpg: Callable[[int, int], Any] | None
    ) -> Callable[[int, int], Any]:
        fn = killpg if killpg is not None else self._killpg
        if fn is None:
            raise RuntimeError(
                "DemoProcess requires POSIX os.killpg unless a custom killpg callable is supplied"
            )
        return fn

    def lines(self) -> Iterator[str]:
        for line in self.proc.stdout:
            yield line.rstrip("\n")

    def _signal(self, killpg: Callable[[int, int], Any] | None, sig: int) -> None:
        try:
            self._require_killpg(killpg)(self.pgid, sig)  # type: ignore[arg-type]
        except ProcessLookupError:
            pass

    def _group_alive(self, killpg: Callable[[int, int], Any] | None) -> bool:
        try:
            self._require_killpg(killpg)(self.pgid, 0)  # type: ignore[arg-type]
        except ProcessLookupError:
            return False
        return True

    def running(self) -> bool:
        """True while the parent OR anything else in the recorded group is alive."""
        if self._done:
            return False
        if self.proc.poll() is None or self.pgid is None:
            return self.proc.poll() is None
        return self._group_alive(self._killpg)

    def _wait_gone(
        self,
        killpg: Callable[[int, int], Any],
        sleep: Callable[[float], Any],
        timeout: float,
        tick: float,
    ) -> bool:
        for _ in range(max(1, int(timeout / tick))):
            if not self._group_alive(killpg):
                return True
            sleep(tick)
        return not self._group_alive(killpg)

    def _wait_parent(self, timeout: float) -> bool:
        try:
            self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            return False
        return True

    def stop(
        self,
        timeout: float = 10.0,
        *,
        killpg: Callable[[int, int], Any] | None = None,
        sleep: Callable[[float], Any] = time.sleep,
        tick: float = 0.1,
    ) -> None:
        """SIGTERM the group; if anything outlives a bounded wait, SIGKILL it and wait again.

        Raises ``SetupError`` if the group is still alive after SIGKILL and the bounded wait; the demo
        is then NOT marked stopped, and a later call signals again.
        """
        if self._done:
            return
        kp = killpg or self._killpg
        if self.pgid is None:  # no group recorded: only the lone child process, nothing else
            if self.proc.poll() is None:
                self.proc.terminate()
                if not self._wait_parent(timeout):
                    self.proc.kill()
                    self.proc.wait()
            self._done = True
            return
        self._signal(kp, signal.SIGTERM)
        if not (self._wait_parent(timeout) and self._wait_gone(kp, sleep, timeout, tick)):
            self._signal(kp, getattr(signal, "SIGKILL", 9))
            self._wait_parent(timeout)
            if not self._wait_gone(kp, sleep, timeout, tick):
                raise SetupError(
                    f"demo process group {self.pgid} is still alive after SIGKILL and a bounded wait; "
                    "it is NOT reported stopped. Nothing else was signalled"
                )
        self._done = True


def start_demo(
    python: Path,
    repo: Path,
    checkpoint: Path,
    share: bool,
    popen: Callable[..., Any] = subprocess.Popen,
) -> DemoProcess:
    """Start the demo in the isolated venv as the leader of its own process group."""
    script = str(Path(repo) / "scripts" / "colab_run.py")
    cmd = [str(python), "-u", script, "demo", "--checkpoint", str(checkpoint)]
    if share:  # only when the caller passed BOTH approval controls
        cmd.append("--share")
    proc = popen(
        cmd,
        cwd=str(repo),
        env=_child_env(Path(repo)),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    return DemoProcess(proc, pgid=proc.pid)
