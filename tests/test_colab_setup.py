"""The notebook setup helper must fail closed, preserve every file it did not create, and be honest.

``scripts/colab_setup.py`` is stdlib-only: it runs in the Colab base kernel after a pinned checkout,
and everything heavy happens in a private uv venv through subprocesses. Everything here is synthetic:
no network (a fake ``opener``), no real checkpoint, no package install, no Torch, no Colab. The real
uv wheel is replaced by a tiny zip with a shell script inside; the 974 MB checkpoint by a few bytes.

Preservation is proven twice: by sentinel files that must survive every failure, and by making
``os.unlink``, ``os.remove`` and ``Path.unlink`` raise during those tests, so a deletion cannot hide.
"""

from __future__ import annotations

import ast
import hashlib
import io
import os
import re
import signal
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from scripts import colab_setup as cs

_SIGKILL = getattr(signal, "SIGKILL", 9)

REPO = Path(__file__).resolve().parent.parent
REV = "0123456789abcdef0123456789abcdef01234567"
REV2 = "fedcba9876543210fedcba9876543210fedcba98"


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return done.stdout.strip()


@pytest.fixture
def checkout(tmp_path: Path) -> tuple[Path, str]:
    work = tmp_path / "MolDeTr"
    work.mkdir()
    _git(work, "init", "-q")
    (work / "f.txt").write_text("one\n", encoding="utf-8")
    _git(work, "add", "f.txt")
    _git(work, "commit", "-qm", "c1")
    return work, _git(work, "rev-parse", "HEAD")


@pytest.fixture
def no_deletion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any deletion by the code under test fails the test, whatever it was trying to clean up."""

    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError("the helper tried to delete a file")

    monkeypatch.setattr(os, "unlink", boom)
    monkeypatch.setattr(os, "remove", boom)
    monkeypatch.setattr(Path, "unlink", boom)


# --- interpreter and revision ----------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("version", [(3, 12, 13), (3, 13, 18)])
def test_the_supported_interpreter_is_accepted(version: tuple[int, int, int]) -> None:
    cs.check_interpreter(version)


@pytest.mark.unit
@pytest.mark.parametrize(
    "version",
    [(3, 12, 12), (3, 12, 14), (3, 11, 9), (3, 13, 0), (3, 13, 17), (3, 13, 19), (3, 10, 8)],
)
def test_any_other_interpreter_is_refused_with_runtime_instructions(version) -> None:
    with pytest.raises(cs.SetupError) as info:
        cs.check_interpreter(version)
    text = str(info.value)
    assert "3.12.13" in text and "3.13.18" in text and "2026.07" in text and "CPU" in text
    assert "Runtime" in text and "Change runtime type" in text


@pytest.mark.unit
def test_a_full_lowercase_commit_sha_is_accepted() -> None:
    assert cs.require_revision(REV) == REV


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad", ["", "main", "HEAD", REV[:39], REV + "0", REV.upper(), "g" * 40, f" {REV}", f"{REV}\n"]
)
def test_anything_that_is_not_a_40_hex_commit_is_refused(bad: str) -> None:
    with pytest.raises(cs.SetupError, match="40"):
        cs.require_revision(bad)


@pytest.mark.unit
def test_the_pending_pin_is_refused_by_name_and_is_never_a_valid_revision() -> None:
    with pytest.raises(cs.SetupError, match="pending"):
        cs.require_revision(cs.PENDING_REVISION)
    assert not cs.is_pinned(cs.PENDING_REVISION) and cs.is_pinned(REV)


@pytest.mark.unit
def test_the_notebook_revision_is_separate_from_the_source_revision() -> None:
    assert cs.notebook_revision_label("", REV) == "undeclared"
    assert REV2 in cs.notebook_revision_label(REV2, REV)
    assert "not verifiable" in cs.notebook_revision_label(REV2, REV)
    with pytest.raises(cs.SetupError, match="self-referential"):
        cs.notebook_revision_label(REV, REV)
    with pytest.raises(cs.SetupError, match="40"):
        cs.notebook_revision_label("main", REV)


# --- checkout: nothing untracked may shadow the pinned source ---------------------------------------


@pytest.mark.unit
def test_the_checkout_must_be_exactly_the_pinned_clean_commit(checkout) -> None:
    work, head = checkout
    cs.verify_checkout(work, head)
    with pytest.raises(cs.SetupError, match="checked out"):
        cs.verify_checkout(work, REV)
    (work / "f.txt").write_text("two\n", encoding="utf-8")
    with pytest.raises(cs.SetupError, match="modified"):
        cs.verify_checkout(work, head)


@pytest.mark.unit
def test_a_directory_that_is_not_a_repository_is_refused(tmp_path: Path) -> None:
    with pytest.raises(cs.SetupError, match="git"):
        cs.verify_checkout(tmp_path, REV)


@pytest.mark.unit
@pytest.mark.parametrize(
    "path",
    [
        "numpy.py",
        "sitecustomize.py",
        "usercustomize.py",
        "conftest.py",
        "pytest.ini",
        "pyproject.toml.bak",
        "data/extrema override.npz",
        "ünï cödé.py",
        pytest.param(
            'we"ird name.txt',
            marks=pytest.mark.skipif(sys.platform == "win32", reason="NTFS forbids '\"' in names"),
        ),
        "moldetr/assets/extrema.txt",
        "scripts/helper.sh",
        "x.pth",
    ],
)
def test_any_untracked_file_that_could_shadow_the_pinned_source_is_refused(checkout, path) -> None:
    work, head = checkout
    target = work / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("x\n", encoding="utf-8")
    with pytest.raises(cs.SetupError, match="untracked"):
        cs.verify_checkout(work, head)


@pytest.mark.unit
def test_only_an_explicitly_named_owned_output_path_may_be_untracked(checkout) -> None:
    work, head = checkout
    (work / "owned.log").write_text("x\n", encoding="utf-8")
    cs.verify_checkout(work, head, allowed_untracked=frozenset({"owned.log"}))
    with pytest.raises(cs.SetupError, match="untracked"):
        cs.verify_checkout(work, head)
    (work / "other.log").write_text("x\n", encoding="utf-8")
    with pytest.raises(cs.SetupError, match="untracked"):
        cs.verify_checkout(work, head, allowed_untracked=frozenset({"owned.log"}))


@pytest.mark.unit
def test_a_spaced_tracked_file_edit_is_still_reported_as_modified(checkout) -> None:
    work, _ = checkout
    (work / "a b.txt").write_text("1\n", encoding="utf-8")
    _git(work, "add", "a b.txt")
    _git(work, "commit", "-qm", "c2")
    (work / "a b.txt").write_text("2\n", encoding="utf-8")
    with pytest.raises(cs.SetupError, match="modified"):
        cs.verify_checkout(work, _git(work, "rev-parse", "HEAD"))


@pytest.mark.unit
def test_the_work_directory_must_be_outside_the_checkout(checkout, tmp_path: Path) -> None:
    work, _ = checkout
    assert cs.require_outside(tmp_path / "elsewhere", work) == tmp_path / "elsewhere"
    for inside in (work / "venv", work, work / "a" / "b"):
        with pytest.raises(cs.SetupError, match="outside"):
            cs.require_outside(inside, work)


# --- bundled examples -----------------------------------------------------------------------------


@pytest.mark.unit
def test_the_bundled_examples_in_this_tree_match_the_recorded_hashes() -> None:
    found = cs.verify_examples(REPO)
    assert set(found) == set(cs.BUNDLED_EXAMPLES) and "examples/roi_S8_example.npz" in found
    for rel, digest in found.items():
        assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == digest


@pytest.mark.unit
def test_a_changed_or_missing_example_is_refused(tmp_path: Path) -> None:
    (tmp_path / "examples").mkdir()
    for rel in cs.BUNDLED_EXAMPLES:
        (tmp_path / rel).write_bytes((REPO / rel).read_bytes())
    cs.verify_examples(tmp_path)
    (tmp_path / "examples" / "roi_S8_example.npz").write_bytes(b"swapped")
    with pytest.raises(cs.SetupError, match="roi_S8_example.npz"):
        cs.verify_examples(tmp_path)


# --- uv: exact version, existing or a hash-verified private copy, never pip -------------------------


def _wheel_bytes(version: str = "9.9.9", script: bytes | None = None, members: int = 1) -> bytes:
    buffer = io.BytesIO()
    body = (
        script if script is not None else f"#!/bin/sh\necho 'uv {version} (synthetic)'\n".encode()
    )
    with zipfile.ZipFile(buffer, "w") as archive:
        for i in range(members):
            archive.writestr(
                f"uv-{version}.data/scripts/uv" if i == 0 else f"x{i}/scripts/uv", body
            )
        archive.writestr(f"uv-{version}.dist-info/METADATA", "Name: uv\n")
    return buffer.getvalue()


def _spec(data: bytes, version: str = "9.9.9") -> cs.WheelSpec:
    return cs.WheelSpec(
        url=f"https://files.pythonhosted.org/packages/synthetic/uv-{version}.whl",
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        version=version,
    )


class Opener:
    """Stands in for the network: serves bytes, records URLs, can fail or race."""

    def __init__(self, data: bytes, *, fail_after: int | None = None, on_read=None) -> None:
        self.data, self.fail_after, self.on_read, self.urls = data, fail_after, on_read, []

    def __call__(self, url: str):
        self.urls.append(url)
        outer = self

        class Stream(io.BytesIO):
            def read(self, size: int = -1) -> bytes:
                if outer.on_read:
                    outer.on_read()
                if outer.fail_after is not None and self.tell() >= outer.fail_after:
                    raise OSError("connection reset")
                return super().read(min(size, 8) if outer.fail_after is not None else size)

        return Stream(self.data)


def _no_uv(_name: str) -> None:
    return None


@pytest.mark.unit
def test_the_recorded_uv_wheel_is_the_independently_verified_one() -> None:
    assert cs.UV_WHEEL.version == "0.12.6" and cs.UV_WHEEL.size == 20927695
    assert cs.UV_WHEEL.sha256 == "8cb1c4af10a1037d2e875ac86da32ea0df20a9623e11769d33515d14158cd3c2"
    assert cs.UV_WHEEL.url.startswith("https://files.pythonhosted.org/packages/")
    assert cs.UV_WHEEL.url.endswith("manylinux_2_17_x86_64.manylinux2014_x86_64.whl")


@pytest.mark.unit
def test_uv_version_is_parsed_exactly_and_unknown_output_is_refused() -> None:
    assert cs.parse_uv_version("uv 0.12.6 (x86_64-unknown-linux-gnu)") == "0.12.6"
    for bad in ("", "uv", "pip 24.0", "uv 0.12", "uv v0.12.6"):
        with pytest.raises(cs.SetupError, match="version"):
            cs.parse_uv_version(bad)


@pytest.mark.unit
@pytest.mark.skipif(
    sys.platform == "win32",
    reason="fake #!/bin/sh uv binary is POSIX-only; colab_setup targets Linux/Colab",
)
def test_a_private_uv_is_built_from_the_hash_verified_wheel(tmp_path: Path) -> None:
    data = _wheel_bytes()
    opener = Opener(data)
    got = cs.ensure_uv(tmp_path, wheel=_spec(data), opener=opener, which=_no_uv)
    assert got["version"] == "9.9.9" and got["source"] == "private-from-wheel"
    exe = Path(got["path"])
    assert exe.is_file() and os.access(exe, os.X_OK) and tmp_path in exe.parents
    assert opener.urls == [_spec(data).url], "only the pinned wheel URL may be fetched"
    again = cs.ensure_uv(tmp_path, wheel=_spec(data), opener=Opener(b"never"), which=_no_uv)
    assert again["source"] == "private-reused" and again["path"] == got["path"]


@pytest.mark.unit
@pytest.mark.skipif(
    sys.platform == "win32",
    reason="fake #!/bin/sh uv binary is POSIX-only; colab_setup targets Linux/Colab",
)
def test_an_existing_uv_of_the_exact_version_is_used_and_never_downloaded(tmp_path: Path) -> None:
    data = _wheel_bytes()
    fake = tmp_path / "bin" / "uv"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\necho 'uv 9.9.9 (existing)'\n", encoding="utf-8")
    fake.chmod(0o755)
    opener = Opener(data)
    got = cs.ensure_uv(
        tmp_path / "work", wheel=_spec(data), opener=opener, which=lambda _n: str(fake)
    )
    assert got["source"] == "existing" and got["path"] == str(fake) and opener.urls == []


@pytest.mark.unit
@pytest.mark.skipif(
    sys.platform == "win32",
    reason="fake #!/bin/sh uv binary is POSIX-only; colab_setup targets Linux/Colab",
)
def test_an_existing_uv_of_another_version_is_ignored_not_trusted(tmp_path: Path) -> None:
    data = _wheel_bytes()
    other = tmp_path / "bin" / "uv"
    other.parent.mkdir()
    other.write_text("#!/bin/sh\necho 'uv 1.0.0 (other)'\n", encoding="utf-8")
    other.chmod(0o755)
    got = cs.ensure_uv(
        tmp_path / "work", wheel=_spec(data), opener=Opener(data), which=lambda _n: str(other)
    )
    assert got["source"] == "private-from-wheel" and got["version"] == "9.9.9"
    assert "1.0.0" in got["ignored_existing"]


@pytest.mark.unit
@pytest.mark.parametrize("tamper", ["size", "sha256", "bytes"])
def test_a_wheel_that_does_not_match_the_recorded_identity_is_refused_and_kept(
    tmp_path: Path, tamper: str, no_deletion
) -> None:
    data = _wheel_bytes()
    spec = _spec(data)
    served = data
    if tamper == "size":
        spec = cs.WheelSpec(spec.url, spec.size + 1, spec.sha256, spec.version)
    elif tamper == "sha256":
        spec = cs.WheelSpec(spec.url, spec.size, "0" * 64, spec.version)
    else:
        served = data[:-1] + bytes([data[-1] ^ 1])
    with pytest.raises(cs.SetupError, match="wheel"):
        cs.ensure_uv(tmp_path, wheel=spec, opener=Opener(served), which=_no_uv)
    staged = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert staged, "the rejected download must be preserved for inspection"
    assert not any(p.name == "uv" for p in staged), (
        "nothing may be extracted from an unverified wheel"
    )


@pytest.mark.unit
@pytest.mark.parametrize("members", [0, 2])
def test_a_wheel_without_exactly_one_uv_executable_is_refused(tmp_path: Path, members: int) -> None:
    data = _wheel_bytes(members=max(members, 1))
    if members == 0:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("uv-9.9.9.dist-info/METADATA", "Name: uv\n")
        data = buffer.getvalue()
    with pytest.raises(cs.SetupError, match="executable"):
        cs.ensure_uv(tmp_path, wheel=_spec(data), opener=Opener(data), which=_no_uv)


@pytest.mark.unit
@pytest.mark.skipif(
    sys.platform == "win32",
    reason="fake #!/bin/sh uv binary is POSIX-only; colab_setup targets Linux/Colab",
)
def test_an_extracted_uv_that_reports_another_version_is_refused(tmp_path: Path) -> None:
    data = _wheel_bytes(script=b"#!/bin/sh\necho 'uv 8.8.8 (liar)'\n")
    with pytest.raises(cs.SetupError, match="8.8.8"):
        cs.ensure_uv(tmp_path, wheel=_spec(data), opener=Opener(data), which=_no_uv)


@pytest.mark.unit
def test_only_https_pythonhosted_wheels_are_ever_requested(tmp_path: Path) -> None:
    data = _wheel_bytes()
    for url in ("http://files.pythonhosted.org/x.whl", "https://example.com/uv.whl", "file:///x"):
        spec = cs.WheelSpec(url, len(data), hashlib.sha256(data).hexdigest(), "9.9.9")
        opener = Opener(data)
        with pytest.raises(cs.SetupError, match="https"):
            cs.ensure_uv(tmp_path, wheel=spec, opener=opener, which=_no_uv)
        assert opener.urls == []


# --- the isolated environment ------------------------------------------------------------------------


@pytest.mark.unit
def test_filtered_requirements_drop_index_options_but_keep_every_package() -> None:
    text = (REPO / cs.DEMO_REQUIREMENTS).read_text(encoding="utf-8")
    assert "--extra-index-url" in text, "the premise of this test: the file carries a legacy index"
    filtered = cs.filtered_requirements(text)
    assert "--" not in filtered and "http" not in filtered
    names = {re.split(r"[<>=!~ ]", line)[0] for line in filtered.splitlines() if line}
    assert {"torch", "gradio", "numpy", "plotly", "huggingface_hub"} <= names
    assert len(names) == len([ln for ln in text.splitlines() if ln and not ln.startswith("-")])


@pytest.mark.unit
def test_filtered_requirements_refuse_a_direct_url_or_vcs_requirement() -> None:
    for bad in ("git+https://x/y.git", "pkg @ https://x/y.whl", "-e .", "-r other.txt", "./local"):
        with pytest.raises(cs.SetupError, match="requirement"):
            cs.filtered_requirements(f"numpy>=1\n{bad}\n")


@pytest.mark.unit
def test_the_requirements_copy_is_content_addressed_and_outside_the_checkout(
    checkout, tmp_path: Path
) -> None:
    work_repo, _ = checkout
    (work_repo / "deploy").mkdir()
    (work_repo / cs.DEMO_REQUIREMENTS).write_text(
        "--extra-index-url x\nnumpy>=1\n", encoding="utf-8"
    )
    out = tmp_path / "work"
    first = cs.write_requirements(work_repo, out)
    assert first.read_text(encoding="utf-8") == "numpy>=1\n" and out in first.parents
    assert cs.write_requirements(work_repo, out) == first
    first.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(cs.SetupError, match="requirements"):
        cs.write_requirements(work_repo, out)
    assert first.read_text(encoding="utf-8") == "tampered\n", (
        "an existing file is never overwritten"
    )


@pytest.mark.unit
def test_the_venv_command_cannot_adopt_or_clear_an_existing_directory() -> None:
    venv_dir = Path("/w/venv")
    cmd = cs.venv_command("/w/uv", venv_dir, "/usr/bin/python3")
    assert cmd[:2] == ["/w/uv", "venv"]
    assert not {"--allow-existing", "--clear", "--force"} & set(cmd)
    assert cmd[cmd.index("--python") + 1] == "/usr/bin/python3" and cmd[-1] == str(venv_dir)


@pytest.mark.unit
def test_install_commands_are_isolated_cpu_only_and_never_touch_the_system_python() -> None:
    py, req = Path("/w/venv/bin/python"), Path("/w/req.txt")
    cmds = cs.install_commands("/w/uv", py, req)
    flat = [" ".join(c) for c in cmds]
    joined = " ".join(flat)
    assert all(c[0] == "/w/uv" and c[1:3] == ["pip", "install"] for c in cmds), flat
    assert all(c[c.index("--python") + 1] == str(py) for c in cmds)
    assert any("--torch-backend cpu" in c and f"-r {req}" in c for c in flat)
    for forbidden in (
        "--system",
        "--break-system-packages",
        "extra-index-url",
        "http",
        "git+",
        "conda",
        " -e ",
        "-m pip",
    ):
        assert forbidden not in joined, forbidden


@pytest.mark.unit
def test_installed_versions_are_parsed_from_the_isolated_environment() -> None:
    out = "numpy==2.5.4\ntorch==2.15.0+cpu\n# comment\n\nGradio==6.28.0\n"
    got = cs.parse_freeze(out)
    assert got == {"numpy": "2.5.4", "torch": "2.15.0+cpu", "gradio": "6.28.0"}


# --- checkpoint: persistence needs path-bound approval; nothing is ever deleted ----------------------


def _identity(payload: bytes) -> cs.Checkpoint:
    return cs.Checkpoint(
        name="ckpt.pth",
        zenodo_record="0",
        size_bytes=len(payload),
        md5=hashlib.md5(payload).hexdigest(),
        sha256=hashlib.sha256(payload).hexdigest(),
    )


@pytest.mark.unit
def test_checkpoint_identity_agrees_with_the_repository_trust_anchor() -> None:
    from moldetr import checkpoint_meta as meta

    assert cs.CHECKPOINT.name == meta.CHECKPOINT_NAME
    assert cs.CHECKPOINT.md5 == meta.TRUSTED_CHECKPOINT_MD5
    assert cs.CHECKPOINT.zenodo_record == meta.ZENODO_RECORD
    assert cs.CHECKPOINT.size_bytes == 973_617_196
    assert cs.ZENODO_URL.format(record=cs.CHECKPOINT.zenodo_record, name=cs.CHECKPOINT.name) == (
        meta.ZENODO_URL
    )


@pytest.mark.unit
def test_the_default_checkpoint_location_is_ephemeral_and_says_no_cache_is_approved(
    tmp_path: Path,
) -> None:
    target, status = cs.checkpoint_directory(tmp_path / "work", "", "")
    assert target == tmp_path / "work" / "checkpoint"
    assert "ephemeral" in status and "no persistent cache approved" in status


@pytest.mark.unit
def test_a_persistent_cache_needs_the_exact_path_bound_approval(tmp_path: Path) -> None:
    cache = tmp_path / "my cache"
    phrase = cs.PERSISTENT_APPROVAL_PREFIX + str(cache)
    target, status = cs.checkpoint_directory(tmp_path / "work", str(cache), phrase)
    assert target == cache and "persistent" in status and "approved" in status
    for wrong in ("", "yes", True, cs.PERSISTENT_APPROVAL_PREFIX, phrase + "/", phrase.lower()):
        with pytest.raises(cs.SetupError, match="approv"):
            cs.checkpoint_directory(tmp_path / "work", str(cache), wrong)  # type: ignore[arg-type]
    other = cs.PERSISTENT_APPROVAL_PREFIX + str(tmp_path / "elsewhere")
    with pytest.raises(cs.SetupError, match="approv"):
        cs.checkpoint_directory(tmp_path / "work", str(cache), other)


@pytest.mark.unit
def test_a_drive_like_path_is_allowed_only_with_approval_and_is_never_mounted(
    tmp_path: Path,
) -> None:
    drive = "/content/drive/MyDrive/moldetr"
    with pytest.raises(cs.SetupError, match="approv"):
        cs.checkpoint_directory(tmp_path, drive, "")
    target, status = cs.checkpoint_directory(tmp_path, drive, cs.PERSISTENT_APPROVAL_PREFIX + drive)
    assert target == Path(drive) and "approved" in status
    source = (REPO / "scripts" / "colab_setup.py").read_text(encoding="utf-8")
    assert "drive.mount" not in source and "google.colab" not in source


class Race:
    """Creates the destination while the download is in flight."""

    def __init__(self, path: Path) -> None:
        self.path, self.done = path, False

    def __call__(self) -> None:
        if not self.done:
            self.done = True
            self.path.write_bytes(b"SENTINEL written by someone else")


@pytest.mark.unit
def test_a_verified_existing_checkpoint_is_reused_without_the_network(
    tmp_path: Path, no_deletion
) -> None:
    final = tmp_path / "ckpt.pth"
    final.write_bytes(b"published bytes")
    opener = Opener(b"published bytes")
    got = cs.fetch_checkpoint(tmp_path, _identity(b"published bytes"), opener=opener)
    assert got["source"] == "reused" and opener.urls == [] and got["path"] == str(final)


@pytest.mark.unit
def test_a_mismatching_existing_checkpoint_is_refused_before_the_network_and_preserved(
    tmp_path: Path, no_deletion
) -> None:
    final = tmp_path / "ckpt.pth"
    final.write_bytes(b"my own tampered or older weights")
    opener = Opener(b"published bytes")
    with pytest.raises(cs.SetupError, match="preserved"):
        cs.fetch_checkpoint(tmp_path, _identity(b"published bytes"), opener=opener)
    assert opener.urls == [], "refusal must come before any network access"
    assert final.read_bytes() == b"my own tampered or older weights"
    assert [p.name for p in tmp_path.iterdir()] == ["ckpt.pth"], "nothing may be created either"


@pytest.mark.unit
def test_a_fresh_download_is_staged_exclusively_verified_and_promoted(
    tmp_path: Path, no_deletion
) -> None:
    payload = b"published bytes"
    opener = Opener(payload)
    got = cs.fetch_checkpoint(
        tmp_path, _identity(payload), opener=opener, url="https://z.invalid/c"
    )
    final = tmp_path / "ckpt.pth"
    assert got["source"] == "downloaded" and final.read_bytes() == payload
    assert opener.urls == ["https://z.invalid/c"]
    assert got["sha256"] == hashlib.sha256(payload).hexdigest() and got["md5"]
    staged = [p for p in tmp_path.iterdir() if p.name != "ckpt.pth"]
    assert len(staged) == 1 and ".staging-" in staged[0].name
    assert os.path.samefile(staged[0], final), (
        "promotion is a hard link: no second copy, no deletion"
    )


@pytest.mark.unit
@pytest.mark.parametrize("served", [b"corrupted bytes!", b"short", b"published bytes plus extra"])
def test_a_corrupt_download_is_refused_and_every_file_is_kept(
    tmp_path: Path, served: bytes, no_deletion
) -> None:
    with pytest.raises(cs.SetupError, match="staging"):
        cs.fetch_checkpoint(tmp_path, _identity(b"published bytes"), opener=Opener(served))
    assert not (tmp_path / "ckpt.pth").exists(), (
        "an unverified file must never become the checkpoint"
    )
    kept = list(tmp_path.iterdir())
    assert len(kept) == 1 and ".staging-" in kept[0].name
    assert served.startswith(kept[0].read_bytes()), "the kept file holds exactly what arrived"


@pytest.mark.unit
def test_an_interrupted_download_keeps_the_partial_file(tmp_path: Path, no_deletion) -> None:
    payload = b"published bytes that are long enough to be cut off midway"
    with pytest.raises(cs.SetupError, match="interrupted"):
        cs.fetch_checkpoint(tmp_path, _identity(payload), opener=Opener(payload, fail_after=16))
    partial = [p for p in tmp_path.iterdir() if ".staging-" in p.name]
    assert len(partial) == 1 and 0 < partial[0].stat().st_size < len(payload)
    assert not (tmp_path / "ckpt.pth").exists()


@pytest.mark.unit
def test_a_second_attempt_never_reuses_or_overwrites_an_earlier_partial(
    tmp_path: Path, no_deletion
) -> None:
    payload = b"published bytes that are long enough to be cut off midway"
    with pytest.raises(cs.SetupError):
        cs.fetch_checkpoint(tmp_path, _identity(payload), opener=Opener(payload, fail_after=16))
    first = next(p for p in tmp_path.iterdir() if ".staging-" in p.name)
    before = first.read_bytes()
    cs.fetch_checkpoint(tmp_path, _identity(payload), opener=Opener(payload))
    assert first.read_bytes() == before, "the earlier partial file must be untouched"
    assert (tmp_path / "ckpt.pth").read_bytes() == payload


@pytest.mark.unit
def test_a_destination_that_appears_during_the_download_is_never_clobbered(
    tmp_path: Path, no_deletion
) -> None:
    payload = b"published bytes"
    race = Race(tmp_path / "ckpt.pth")
    with pytest.raises(cs.SetupError, match="appeared"):
        cs.fetch_checkpoint(tmp_path, _identity(payload), opener=Opener(payload, on_read=race))
    assert (tmp_path / "ckpt.pth").read_bytes() == b"SENTINEL written by someone else"
    assert any(".staging-" in p.name and p.read_bytes() == payload for p in tmp_path.iterdir())


@pytest.mark.unit
def test_a_download_larger_than_the_identity_stops_early_and_keeps_what_arrived(
    tmp_path: Path, no_deletion
) -> None:
    served = b"x" * 1000
    with pytest.raises(cs.SetupError, match="larger"):
        cs.fetch_checkpoint(tmp_path, _identity(b"x" * 10), opener=Opener(served))
    kept = [p for p in tmp_path.iterdir() if ".staging-" in p.name]
    assert len(kept) == 1 and kept[0].stat().st_size < 1000


@pytest.mark.unit
def test_the_helper_source_contains_no_deletion_and_no_system_pip() -> None:
    tree = ast.parse((REPO / "scripts" / "colab_setup.py").read_text(encoding="utf-8"))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not names & {"unlink", "remove", "rmtree", "rmdir", "removedirs", "replace", "rename"}, (
        names & {"unlink", "remove", "rmtree", "rmdir", "removedirs", "replace", "rename"}
    )
    strings = {
        n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }
    assert not any("--system" in s or "missing_ok" in s for s in strings)
    assert "missing_ok" not in {
        kw.arg for n in ast.walk(tree) if isinstance(n, ast.Call) for kw in n.keywords
    }


# --- public link --------------------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    "flag,phrase,expected",
    [
        (False, "", False),
        (False, cs.PUBLIC_LINK_APPROVAL, False),
        (True, "", False),
        (True, "yes", False),
        (True, cs.PUBLIC_LINK_APPROVAL.lower(), False),
        (1, cs.PUBLIC_LINK_APPROVAL, False),
        (True, cs.PUBLIC_LINK_APPROVAL, True),
    ],
)
def test_a_public_link_needs_both_the_flag_and_the_exact_phrase(flag, phrase, expected) -> None:
    assert cs.approved_share(flag, phrase) is expected


# --- orchestration ------------------------------------------------------------------------------------


@pytest.mark.unit
def test_setup_stops_at_the_first_refusal_and_touches_nothing_after() -> None:
    log: list[str] = []
    names = [
        "interpreter",
        "checkout",
        "examples",
        "cache",
        "uv",
        "venv",
        "dependencies",
        "checkpoint",
    ]
    steps = cs.Steps(**{n: (lambda n=n: log.append(n) or {}) for n in names})
    result = cs.run_setup(steps, REV, "")
    assert log == names and result["revision"] == REV

    for pending in (cs.PENDING_REVISION, "main"):
        log.clear()
        with pytest.raises(cs.SetupError):
            cs.run_setup(steps, pending, "")
        assert log == [], "no step may run for an unpinned revision"
    log.clear()
    with pytest.raises(cs.SetupError, match="self-referential"):
        cs.run_setup(steps, REV, REV)
    assert log == []

    for stop in names:
        log.clear()

        def boom() -> None:
            raise cs.SetupError("refused")

        broken = cs.Steps(
            **{n: (boom if n == stop else (lambda n=n: log.append(n) or {})) for n in names}
        )
        with pytest.raises(cs.SetupError, match="refused"):
            cs.run_setup(broken, REV, "")
        assert log == names[: names.index(stop)], f"steps after {stop} ran"


@pytest.mark.unit
def test_the_cheap_refusals_precede_every_download_and_install() -> None:
    order = list(cs.Steps.__dataclass_fields__)
    assert order.index("checkout") < order.index("cache") < order.index("uv")
    assert (
        order.index("uv")
        < order.index("venv")
        < order.index("dependencies")
        < order.index("checkpoint")
    )
    assert order.index("interpreter") == 0


# --- provenance: what was observed versus what was requested -----------------------------------------


def _result() -> dict:
    return {
        "revision": REV,
        "notebook_revision": "undeclared",
        "examples": {"examples/roi_S8_example.npz": "9" * 64},
        "cache": "ephemeral VM disk (no persistent cache approved)",
        "uv": {"path": "/w/uv", "version": "0.12.6", "source": "private-from-wheel"},
        "python": {"base": "3.12.13", "venv": "3.12.13"},
        "dependencies": {"torch": "2.15.0+cpu", "numpy": "2.5.4"},
        "checkpoint": {
            "name": "c.pth",
            "size_bytes": 5,
            "md5": "m" * 32,
            "sha256": "s" * 64,
            "source": "reused",
            "path": "/w/checkpoint/c.pth",
        },
    }


@pytest.mark.unit
def test_provenance_separates_observed_facts_from_the_requested_runtime() -> None:
    text = cs.provenance_text(_result())
    for needed in (REV, "undeclared", "0.12.6", "2.15.0+cpu", "2.5.4", "9" * 64, "s" * 64):
        assert needed in text, needed
    assert "reused" in text and "no persistent cache approved" in text
    runtime = next(line for line in text.splitlines() if "runtime" in line.lower())
    assert "requested" in runtime and "not observed" in runtime
    assert "CPU 2026.07" in runtime
    assert "observed" in next(line for line in text.splitlines() if line.startswith("python"))
    assert "device" in text.lower() and "when inference runs" in text, (
        "device is recorded by the run"
    )


# --- running the workloads in the venv, never in the base kernel -------------------------------------


@pytest.mark.unit
def test_the_predict_command_runs_in_the_venv_with_artifacts_outside_the_checkout() -> None:
    py = Path("/w/venv/bin/python")
    repo = Path("/src/MolDeTr")
    ckpt = Path("/w/ck/c.pth")
    out = Path("/w/artifacts")
    cmd, env = cs.predict_command(py, repo, ckpt, out)
    assert cmd[0] == str(py) and cmd[1] == "-u"
    assert Path(cmd[2]).as_posix().endswith("scripts/colab_run.py") and cmd[3] == "predict"
    assert str(out) in cmd and str(ckpt) in cmd
    assert env["PYTHONPATH"] == str(repo) and env["MPLBACKEND"] == "Agg"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert str(repo) not in cmd[cmd.index("--out") + 1]


class FakeGroup:
    """A process group: the parent plus an optional tunnel child, with scripted signal behaviour."""

    def __init__(self, pid: int = 4242, *, parent_ignores_term=False, tunnel_survives_term=False,
                 parent_already_gone=False) -> None:  # fmt: skip
        self.pid, self.signals, self.stdout = (
            pid,
            [],
            io.StringIO("Running on local URL\nclosing\n"),
        )
        self.parent_alive = not parent_already_gone
        self.tunnel_alive = True
        self.ignores, self.tunnel_survives = parent_ignores_term, tunnel_survives_term

    def killpg(self, pgid: int, sig: int) -> None:
        assert pgid == self.pid, f"signalled an unknown group {pgid}"
        self.signals.append(sig)
        if sig == 0:
            if not (self.parent_alive or self.tunnel_alive):
                raise ProcessLookupError
            return
        if sig == _SIGKILL:
            self.parent_alive = self.tunnel_alive = False
        elif sig == signal.SIGTERM:
            if not self.ignores:
                self.parent_alive = False
            if not self.tunnel_survives:
                self.tunnel_alive = False

    def poll(self):
        return None if self.parent_alive else 0

    def wait(self, timeout=None):
        if self.parent_alive:
            raise subprocess.TimeoutExpired("demo", timeout)
        return 0

    def terminate(self) -> None:
        raise AssertionError("only the process GROUP may be signalled, never the lone parent")

    kill = terminate


def _stop(group: FakeGroup, timeout: float = 0.3) -> None:
    cs.DemoProcess(group, pgid=group.pid).stop(timeout, killpg=group.killpg, sleep=lambda _s: None)


@pytest.mark.unit
def test_the_demo_never_asks_for_a_public_link_unless_approved() -> None:
    seen = []

    def popen(cmd, **kw):
        seen.append((cmd, kw))
        return FakeGroup()

    py, repo, ckpt = Path("/w/venv/bin/python"), Path("/src"), Path("/c.pth")
    for approved in (False, True):
        seen.clear()
        demo = cs.start_demo(py, repo, ckpt, approved, popen=popen)
        cmd, kw = seen[0]
        assert ("--share" in cmd) is approved and cmd[:2] == [str(py), "-u"]
        assert kw["cwd"] == str(repo) and kw["env"]["PYTHONPATH"] == str(repo)
        assert kw["env"]["PYTHONUNBUFFERED"] == "1", (
            "Gradio's URL lines must not sit in a pipe buffer"
        )
        assert kw["start_new_session"] is True, "the demo must lead its own process group"
        assert demo.pgid == 4242


@pytest.mark.unit
def test_the_owned_demo_is_monitored_in_the_foreground_and_stopped_by_group() -> None:
    group = FakeGroup()
    demo = cs.DemoProcess(group, pgid=group.pid)
    assert list(demo.lines()) == ["Running on local URL", "closing"]
    demo.stop(0.3, killpg=group.killpg, sleep=lambda _s: None)
    assert signal.SIGTERM in group.signals and _SIGKILL not in group.signals
    assert not demo.running()
    n = len(group.signals)
    demo.stop(0.3, killpg=group.killpg, sleep=lambda _s: None)
    assert len(group.signals) == n, "stopping twice must not signal again"


@pytest.mark.unit
def test_a_tunnel_child_that_outlives_the_parent_is_cleaned_up_with_its_own_group_only() -> None:
    group = FakeGroup(tunnel_survives_term=True)
    _stop(group)
    assert _SIGKILL in group.signals and not group.tunnel_alive


@pytest.mark.unit
def test_a_tunnel_left_behind_by_an_already_exited_parent_is_still_cleaned_up() -> None:
    group = FakeGroup(parent_already_gone=True, tunnel_survives_term=True)
    _stop(group)
    assert not group.tunnel_alive and _SIGKILL in group.signals


@pytest.mark.unit
def test_a_parent_that_ignores_sigterm_is_killed_after_the_bounded_wait() -> None:
    group = FakeGroup(parent_ignores_term=True)
    _stop(group)
    assert group.signals[0] == signal.SIGTERM and _SIGKILL in group.signals
    assert not group.parent_alive


@pytest.mark.unit
def test_an_empty_group_is_not_an_error_and_no_other_group_is_ever_signalled() -> None:
    group = FakeGroup(parent_already_gone=True)
    group.tunnel_alive = False
    _stop(group)  # killpg asserts the pgid on every call
    assert _SIGKILL not in group.signals


@pytest.mark.unit
def test_the_demo_runs_under_a_sigterm_handler_and_always_closes_the_server() -> None:
    tree = ast.parse((REPO / "scripts" / "colab_run.py").read_text(encoding="utf-8"))
    demo_fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "demo")
    names = {n.attr for n in ast.walk(demo_fn) if isinstance(n, ast.Attribute)}
    assert {"signal", "close", "block_thread"} <= names | {"signal"}
    assert any(isinstance(n, ast.Try) and n.finalbody for n in ast.walk(demo_fn)), (
        "close() needs a finally"
    )
    src = ast.get_source_segment(
        (REPO / "scripts" / "colab_run.py").read_text(encoding="utf-8"), demo_fn
    )
    assert "SIGTERM" in src and "prevent_thread_lock=True" in src and ".close()" in src


# --- the work directory and venv belong to this notebook or are refused untouched --------------------


@pytest.mark.unit
def test_a_fresh_work_directory_is_created_exclusively_and_marked_as_owned(tmp_path: Path) -> None:
    work = tmp_path / "work"
    assert cs.claim_work_dir(work) == work
    assert (work / cs.OWNER_MARK).read_text(encoding="utf-8").startswith("moldetr colab_setup")
    assert cs.claim_work_dir(work) == work, "a rerun recognises its own directory"


@pytest.mark.unit
@pytest.mark.parametrize(
    "contents", [{}, {"notes.txt": b"mine"}, {"venv/pyvenv.cfg": b"home = /x"}]
)
def test_an_existing_unowned_work_directory_is_refused_and_left_byte_identical(
    tmp_path: Path, contents: dict, no_deletion
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    for rel, data in contents.items():
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_bytes(data)
    before = sorted(
        (p.relative_to(work).as_posix(), p.read_bytes()) for p in work.rglob("*") if p.is_file()
    )
    with pytest.raises(cs.SetupError, match="not owned"):
        cs.claim_work_dir(work)
    after = sorted(
        (p.relative_to(work).as_posix(), p.read_bytes()) for p in work.rglob("*") if p.is_file()
    )
    assert after == before and not (work / cs.OWNER_MARK).exists()


@pytest.mark.unit
def test_a_forged_or_empty_owner_mark_does_not_make_a_directory_owned(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (work / cs.OWNER_MARK).write_text("someone else's file\n", encoding="utf-8")
    with pytest.raises(cs.SetupError, match="not owned"):
        cs.claim_work_dir(work)


@pytest.mark.unit
def test_the_cache_step_refuses_an_unowned_work_directory_before_any_network_or_install(
    checkout, tmp_path: Path, no_deletion
) -> None:
    repo, head = checkout
    work = tmp_path / "work"
    (work / "venv").mkdir(parents=True)
    (work / "venv" / "sentinel").write_bytes(b"someone's environment")
    calls: list = []
    steps = cs.make_steps(repo, head, work, runner=lambda *a, **k: calls.append(a))
    with pytest.raises(cs.SetupError, match="not owned"):
        steps.cache()
    assert calls == [] and (work / "venv" / "sentinel").read_bytes() == b"someone's environment"


@pytest.mark.unit
def test_ensure_venv_creates_only_inside_an_owned_directory_and_never_adopts_an_unmarked_one(
    tmp_path: Path, no_deletion
) -> None:
    work = tmp_path / "work"
    cs.claim_work_dir(work)
    calls: list = []

    def runner(cmd, **_kw):
        calls.append(cmd)
        (Path(cmd[-1]) / "bin").mkdir(parents=True)
        (Path(cmd[-1]) / "pyvenv.cfg").write_text("home = /x\n", encoding="utf-8")

    got = cs.ensure_venv("/w/uv", work, "/usr/bin/python3", runner)
    assert got == work / "venv" and len(calls) == 1 and "--allow-existing" not in calls[0]
    assert cs.ensure_venv("/w/uv", work, "/usr/bin/python3", runner) == got and len(calls) == 1, (
        "rerun reuses"
    )
    rogue = tmp_path / "work2"
    cs.claim_work_dir(rogue)
    (rogue / "venv").mkdir()
    (rogue / "venv" / "mine.txt").write_bytes(b"x")
    with pytest.raises(cs.SetupError, match="not a venv created here"):
        cs.ensure_venv("/w/uv", rogue, "/usr/bin/python3", runner)
    assert len(calls) == 1 and (rogue / "venv" / "mine.txt").read_bytes() == b"x"


@pytest.mark.unit
def test_an_approved_external_verified_checkpoint_is_reused_even_when_the_work_directory_is_fresh(
    tmp_path: Path, no_deletion
) -> None:
    cache = tmp_path / "approved cache"
    cache.mkdir()
    (cache / "ckpt.pth").write_bytes(b"published bytes")
    got = cs.fetch_checkpoint(cache, _identity(b"published bytes"), opener=Opener(b"never"))
    assert got["source"] == "reused"


@pytest.mark.unit
def test_colab_run_has_only_stdlib_imports_at_module_level_so_the_base_can_import_it() -> None:
    tree = ast.parse((REPO / "scripts" / "colab_run.py").read_text(encoding="utf-8"))
    top = {
        (n.module or "").split(".")[0] if isinstance(n, ast.ImportFrom) else a.name.split(".")[0]
        for n in tree.body
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for a in (n.names if isinstance(n, ast.Import) else [n])
    }
    assert top <= {"__future__", "argparse", "json", "os", "sys", "pathlib", "typing"}, top


@pytest.mark.unit
def test_colab_run_exposes_predict_and_a_demo_whose_share_flag_defaults_off() -> None:
    from scripts import colab_run

    parser = colab_run.build_parser()
    ns = parser.parse_args(["demo", "--checkpoint", "c.pth"])
    assert ns.command == "demo" and ns.share is False
    assert parser.parse_args(["demo", "--checkpoint", "c", "--share"]).share is True
    ns = parser.parse_args(["predict", "--checkpoint", "c", "--example", "e", "--out", "o"])
    assert ns.command == "predict"


# --- round 6: the demo is "stopped" only when its OWN group is observed gone ---------------------------


class SlowGroup(FakeGroup):
    """SIGKILL is asynchronous: the group disappears only after ``kill_polls`` liveness probes, or never."""

    def __init__(self, *, kill_polls: int = 0, immortal: bool = False, **kw) -> None:
        super().__init__(**kw)
        self.kill_polls, self.immortal, self.killed, self.polls_after_kill = (
            kill_polls,
            immortal,
            False,
            0,
        )

    def killpg(self, pgid: int, sig: int) -> None:
        assert pgid == self.pid, f"signalled an unknown group {pgid}"
        self.signals.append(sig)
        if sig == _SIGKILL:
            self.killed = True  # nothing disappears yet
        elif sig == signal.SIGTERM:
            self.parent_alive = self.parent_alive and self.ignores
            self.tunnel_alive = self.tunnel_alive and self.tunnel_survives
        elif sig == 0:
            if self.killed and not self.immortal:
                self.polls_after_kill += 1
                if self.polls_after_kill > self.kill_polls:
                    self.parent_alive = self.tunnel_alive = False
            if not (self.parent_alive or self.tunnel_alive):
                raise ProcessLookupError


def _demo(group: FakeGroup) -> cs.DemoProcess:
    return cs.DemoProcess(group, pgid=group.pid, killpg=group.killpg)


@pytest.mark.unit
def test_stop_waits_for_a_delayed_sigkill_and_only_then_reports_stopped() -> None:
    group = SlowGroup(parent_ignores_term=True, tunnel_survives_term=True, kill_polls=3)
    demo = _demo(group)
    assert demo.running()
    demo.stop(1.0, killpg=group.killpg, sleep=lambda _s: None)
    assert _SIGKILL in group.signals and group.polls_after_kill > 3
    assert not demo.running(), "stopped is reported only after the group was observed gone"


@pytest.mark.unit
def test_a_group_that_survives_sigkill_is_an_explicit_failure_never_stopped() -> None:
    group = SlowGroup(parent_ignores_term=True, tunnel_survives_term=True, immortal=True)
    demo = _demo(group)
    with pytest.raises(cs.SetupError, match="still alive"):
        demo.stop(0.5, killpg=group.killpg, sleep=lambda _s: None)
    assert demo.running(), "running() is group-aware: the survivor keeps it True"
    before = len(group.signals)
    with pytest.raises(cs.SetupError, match="still alive"):
        demo.stop(0.5, killpg=group.killpg, sleep=lambda _s: None)
    assert len(group.signals) > before, "a failed stop is not marked done: a retry signals again"


@pytest.mark.unit
def test_running_is_true_while_the_tunnel_lives_even_if_the_parent_has_exited() -> None:
    group = SlowGroup(parent_already_gone=True, tunnel_survives_term=True)
    assert _demo(group).running()
    group.tunnel_alive = False
    assert not _demo(group).running()


@pytest.mark.unit
def test_a_parent_exit_alone_never_completes_the_stop() -> None:
    group = SlowGroup(tunnel_survives_term=True, kill_polls=1)
    demo = _demo(group)
    demo.stop(1.0, killpg=group.killpg, sleep=lambda _s: None)
    assert _SIGKILL in group.signals, "the surviving tunnel had to be killed, not assumed gone"
    assert not group.tunnel_alive and not demo.running()
