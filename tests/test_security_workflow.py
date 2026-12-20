"""The dependency audit must be able to produce a result at all, and now must be able to fail.

`security.yml`'s audit step was report-only -- `continue-on-error: true` -- while the noise floor of
a torch-sized transitive tree was unknown. That was a defensible choice, and it is also what hid
this: at the time it was made, the lane had run **once** in the repository's history (the only
non-`pull_request` `security.yml` run so far; the job is gated `if: github.event_name !=
'pull_request'`), and in that run `pip-audit` produced **no audit at all**. Measured 2026-08-08 from
the job log::

    Run pip-audit --strict --desc --format columns          08:04:29
    ERROR:pip_audit._cli:moldetr: Dependency not found on   08:04:30
      PyPI and could not be audited: moldetr (1.2.0)

`--strict` promotes "could not be audited" to a fatal error, so the run ended 1.7 s in and never
printed a vulnerability table. `continue-on-error` then swallowed the non-zero exit and the job
reported **success**. The project installs itself with `pip install -e`, so the local distribution
can never be on PyPI and this is not an intermittent condition -- it is every run, forever.

That is the same defect class the rot watcher in #43 had: a guard that reports green while performing
none of its work.

**`--skip-editable` does not fix it, and that near-miss is why this test asserts what it does.**
Checked against pip-audit's source rather than assumed: the flag does not filter an editable
distribution out, it yields it as a ``SkippedDependency`` (``_dependency_source/pip.py``)::

    if dist.editable and self._skip_editable:
        dep = SkippedDependency(name=dist.name, skip_reason="distribution marked as editable")

and ``--strict`` fatals on *any* skipped dependency, whatever the reason (``_cli.py``)::

    if spec.is_skipped():
        if args.strict:
            _fatal(f"{spec.name}: {spec.skip_reason}")

So ``--strict --skip-editable`` still exits before the table, only with a different message. A test
that asserted "``--skip-editable`` is present" would have gone green on a fix that audits exactly as
little as before -- the very defect class it was written to catch.

The invariant is therefore about ``--strict`` itself: this project always has at least one skipped
dependency by construction, so ``--strict`` guarantees no audit output rather than a stricter audit.

**Promoted to a ratchet 2026-08-27.** The noise floor was measured (four non-``pull_request`` runs,
all reporting one stable finding -- see ``.github/pip-audit-baseline.json``), so the step no longer
carries ``continue-on-error``; ``scripts/pip_audit_ratchet.py`` decides pass/fail against the
baseline. ``tests/test_pip_audit_ratchet.py`` covers that comparator directly; the tests below cover
only the workflow wiring around it.

**Repaired 2026-10-31: the wiring is checked on executable steps, not on substrings.** The
first version of the ratchet-wiring test was ``"pip_audit_ratchet.py" in text``. It passed when
the invocation was deleted but a comment kept the name, when the step was ``if: false``, when the
command sat inside ``echo``, a heredoc or ``if false; then``, and when ``|| true`` masked the
exit status. Each is a guard that reports green while performing none of its work, the defect
class this file exists for. ``tests/workflow_contract.py`` now reads the job's steps and the
shell commands they run, under an explicit, deliberately narrow contract;
``test_every_mutation_is_rejected`` pins each failure mode against a workflow that is otherwise
valid, next to positive controls that must pass.

Stdlib only: the unit lane installs no YAML parser, and ``tests/test_integrations_isolation.py``
shows why an undeclared dependency in a ``unit`` test is a real risk. The contract therefore fails
CLOSED on anything outside the supported subset instead of guessing.

Reads only the committed workflow, so it needs no network and cannot skip itself.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest

from tests.workflow_contract import (
    pip_audit_invocations,
    project_install_extras,
    ratchet_wiring_violations,
)

REPO = Path(__file__).resolve().parent.parent
SECURITY_WORKFLOW = REPO / ".github" / "workflows" / "security.yml"

RATCHET_CMD = (
    'python scripts/pip_audit_ratchet.py "$AUDIT_JSON_PATH" '
    '--inventory "$AUDIT_INVENTORY_PATH" --audit-status-file "$AUDIT_STATUS_PATH"'
)
INVENTORY_CMD = 'python scripts/audit_inventory.py "$AUDIT_INVENTORY_PATH"'
PIP_AUDIT_LINE = (
    "pip-audit --vulnerability-service osv --skip-editable --desc --format json "
    '> "$AUDIT_JSON_PATH" || audit_status=$?'
)

STEP_CHECKOUT = "      - uses: actions/checkout@v7\n"
STEP_INSTALL = """      - name: Install the audited environment
        run: |
          python -m pip install --upgrade pip "setuptools>=84.1.0" pip-audit
          pip install -e ".[dev,app,eval]"
"""
STEP_INVENTORY = f"""      - name: Record the installed-distribution inventory
        env:
          AUDIT_INVENTORY_PATH: ${{{{ runner.temp }}}}/audit-inventory.json
        run: {INVENTORY_CMD}
"""
STEP_AUDIT = f"""      - name: Audit
        env:
          AUDIT_JSON_PATH: ${{{{ runner.temp }}}}/pip-audit.json
          AUDIT_STATUS_PATH: ${{{{ runner.temp }}}}/pip-audit.status
        run: |
          audit_status=0
          {PIP_AUDIT_LINE}
          echo "$audit_status" > "$AUDIT_STATUS_PATH"
"""
STEP_RATCHET = f"""      - name: Ratchet against the known-findings baseline
        env:
          AUDIT_JSON_PATH: ${{{{ runner.temp }}}}/pip-audit.json
          AUDIT_INVENTORY_PATH: ${{{{ runner.temp }}}}/audit-inventory.json
          AUDIT_STATUS_PATH: ${{{{ runner.temp }}}}/pip-audit.status
        run: {RATCHET_CMD}
"""
STEP_SUMMARY = """      - name: Summarise
        if: always()
        run: |
          echo "### pip-audit" >> "$GITHUB_STEP_SUMMARY"
"""
GOOD_STEPS = [STEP_CHECKOUT, STEP_INSTALL, STEP_INVENTORY, STEP_AUDIT, STEP_RATCHET, STEP_SUMMARY]
JOB_IF = "if: github.event_name != 'pull_request'"


def _workflow(
    steps: list[str] | None = None,
    *,
    job_if: str | None = JOB_IF,
    job_extra: str = "",
    top_extra: str = "",
) -> str:
    """A complete, valid workflow whose `dependency-audit` job satisfies the contract."""
    body = "".join(GOOD_STEPS if steps is None else steps)
    cond = f"    {job_if}\n" if job_if else ""
    return (
        "name: Security\non:\n  push:\n    branches: [main]\n"
        f"{top_extra}jobs:\n  codeql:\n    runs-on: ubuntu-latest\n    steps:\n{STEP_CHECKOUT}"
        f"  dependency-audit:\n    name: pip-audit\n    runs-on: ubuntu-latest\n"
        f"    timeout-minutes: 15\n{cond}{job_extra}    steps:\n{body}"
        "  report-failure:\n    needs: [dependency-audit]\n    runs-on: ubuntu-latest\n"
        f"    steps:\n{STEP_CHECKOUT}"
    )


def _with(**steps: str) -> str:
    """The good workflow with named step constants replaced (`ratchet=`, `audit=`, ...)."""
    names = {
        "install": STEP_INSTALL,
        "inventory": STEP_INVENTORY,
        "audit": STEP_AUDIT,
        "ratchet": STEP_RATCHET,
    }
    unknown = set(steps) - set(names)
    assert not unknown, unknown
    return _workflow([steps.get(n, s) if (n := _name(s, names)) else s for s in GOOD_STEPS])


def _name(step: str, names: dict[str, str]) -> str | None:
    return next((k for k, v in names.items() if v == step), None)


def _mutate(text: str, old: str, new: str) -> str:
    """Replace one anchor and prove it was there: a mutation that changes nothing proves nothing."""
    assert text.count(old) == 1, f"mutation anchor not found exactly once: {old!r}"
    mutated = text.replace(old, new)
    assert mutated != text
    return mutated


def _codes(violations: list[str]) -> set[str]:
    return {v.split(":", 1)[0] for v in violations}


RATCHET_RUN = f"        run: {RATCHET_CMD}\n"
_BLOCK = "        run: |\n"


def _block(*lines: str) -> str:
    return _BLOCK + "".join(f"          {line}\n" for line in lines)


def _ratchet_with(run: str) -> str:
    return _mutate(_workflow(), RATCHET_RUN, run)


def _after_name(step: str, extra: str) -> str:
    first, rest = step.split("\n", 1)
    return f"{first}\n{extra}{rest}"


# ---------------------------------------------------------------------------------------------
# Positive controls: without these a guard that rejects everything would pass the table below.
# ---------------------------------------------------------------------------------------------


@pytest.mark.unit
def test_the_fixture_workflow_satisfies_the_contract() -> None:
    assert ratchet_wiring_violations(_workflow()) == []


@pytest.mark.unit
def test_the_committed_security_workflow_satisfies_the_contract() -> None:
    text = SECURITY_WORKFLOW.read_text(encoding="utf-8")
    assert ratchet_wiring_violations(text) == []


def _reordered_ratchet_env() -> str:
    json_line = "          AUDIT_JSON_PATH: ${{ runner.temp }}/pip-audit.json\n"
    moved = STEP_RATCHET.replace(json_line, "")
    return moved.replace(
        f"        run: {RATCHET_CMD}\n",
        f"{json_line}          EXTRA: value\n        run: {RATCHET_CMD}\n",
    )


_HARMLESS = {
    "yaml-comments-naming-the-script": lambda: _mutate(
        _workflow(), RATCHET_RUN, f"        # {RATCHET_CMD}\n{RATCHET_RUN}"
    ),
    "shell-comment-before-the-command": lambda: _ratchet_with(
        _block(f"# was: {RATCHET_CMD}", RATCHET_CMD)
    ),
    "shell-comments-with-quotes-and-operators": lambda: _ratchet_with(
        _block("# don't mask it; || true && & <<EOF", f"{RATCHET_CMD}  # trailing; note's")
    ),
    "explicit-success-condition": lambda: _mutate(
        _workflow(), STEP_RATCHET, _after_name(STEP_RATCHET, "        if: success()\n")
    ),
    "expression-wrapped-success": lambda: _mutate(
        _workflow(), STEP_RATCHET, _after_name(STEP_RATCHET, "        if: ${{ success() }}\n")
    ),
    "explicit-continue-on-error-false": lambda: _mutate(
        _workflow(), STEP_RATCHET, _after_name(STEP_RATCHET, "        continue-on-error: false\n")
    ),
    "python3-interpreter": lambda: _ratchet_with(
        f"        run: {RATCHET_CMD.replace('python ', 'python3 ', 1)}\n"
    ),
    "backslash-continued-command": lambda: _ratchet_with(
        _block(
            'python scripts/pip_audit_ratchet.py "$AUDIT_JSON_PATH" \\',
            '  --inventory "$AUDIT_INVENTORY_PATH" \\',
            '  --audit-status-file "$AUDIT_STATUS_PATH"',
        )
    ),
    "step-name-with-colon-and-hash": lambda: _mutate(
        _workflow(),
        "- name: Ratchet against the known-findings baseline",
        '- name: "Ratchet: against # the baseline"',
    ),
    "extra-env-and-reordered-keys": lambda: _with(ratchet=_reordered_ratchet_env()),
    "windows-line-endings": lambda: _workflow().replace("\n", "\r\n"),
    "unrelated-extra-step-without-install": lambda: _workflow(
        [*GOOD_STEPS[:3], "      - run: echo hello\n", *GOOD_STEPS[3:]]
    ),
    "job-condition-with-folded-style-equivalent": lambda: _workflow(
        job_if="if: ${{ github.event_name != 'pull_request' }}"
    ),
}


@pytest.mark.unit
@pytest.mark.parametrize("make", _HARMLESS.values(), ids=_HARMLESS.keys())
def test_harmless_edits_are_still_accepted(make) -> None:
    text = make()
    assert text != _workflow(), "the harmless edit changed nothing, so it controls nothing"
    assert ratchet_wiring_violations(text) == []


# ---------------------------------------------------------------------------------------------
# Negative controls: each mutation breaks the ratchet's real execution and must be named.
# ---------------------------------------------------------------------------------------------

_SHELL_FORMS = {
    "echo": (f"        run: echo '{RATCHET_CMD}'\n", "MISSING_STEP"),
    "shell-quoted-command-word": (
        f"        run: '\"python scripts/pip_audit_ratchet.py\" {RATCHET_CMD.split(' ', 2)[2]}'\n",
        "MISSING_STEP",
    ),
    "colon-noop": (_block(f": {RATCHET_CMD}"), "MISSING_STEP"),
    "sh-dash-c": (f"        run: sh -c '{RATCHET_CMD}'\n", "MISSING_STEP"),
    "yaml-comment-only": (f"        # run: {RATCHET_CMD}\n", "MISSING_STEP"),
    "shell-comment-only": (_block(f"# {RATCHET_CMD}"), "MISSING_STEP"),
    "run-line-deleted": ("", "MISSING_STEP"),
    "heredoc": (_block("cat <<'EOF'", RATCHET_CMD, "EOF"), "UNSUPPORTED_SHELL"),
    "if-false": (_block("if false; then", f"  {RATCHET_CMD}", "fi"), "UNSUPPORTED_SHELL"),
    "if-false-newline-separated": (
        _block("if false", "then", f"  {RATCHET_CMD}", "fi"),
        "UNSUPPORTED_SHELL",
    ),
    "while-false": (_block("while false", "do", f"  {RATCHET_CMD}", "done"), "UNSUPPORTED_SHELL"),
    "negated-status": (_block(f"! {RATCHET_CMD}"), "UNSUPPORTED_SHELL"),
    "and-chain-after-false": (_block(f"false && {RATCHET_CMD}"), "UNSUPPORTED_SHELL"),
    "or-true-mask": (_block(f"{RATCHET_CMD} || true"), "UNSUPPORTED_SHELL"),
    "or-colon-mask": (_block(f"{RATCHET_CMD} || :"), "UNSUPPORTED_SHELL"),
    "semicolon-true": (_block(f"{RATCHET_CMD}; true"), "UNSUPPORTED_SHELL"),
    "pipe-tee-hides-status": (_block(f"{RATCHET_CMD} | tee out.txt"), "UNSUPPORTED_SHELL"),
    "subshell": (_block(f"( {RATCHET_CMD} )"), "UNSUPPORTED_SHELL"),
    "background": (_block(f"{RATCHET_CMD} &"), "UNSUPPORTED_SHELL"),
    "command-substitution": (_block(f"echo $({RATCHET_CMD})"), "UNSUPPORTED_SHELL"),
    "expression-supplied-command": ("        run: ${{ vars.RATCHET }}\n", "UNSUPPORTED_SHELL"),
    "trailing-command-masks-status": (_block(RATCHET_CMD, "echo done"), "NOT_FINAL_COMMAND"),
    "exit-zero-first": (_block("exit 0", RATCHET_CMD), "EXIT_IN_STEP"),
    "output-redirected": (_block(f"{RATCHET_CMD} > /dev/null"), "RATCHET_REDIRECTED"),
    "exec-true-first": (_block("exec true", RATCHET_CMD), "RATCHET_NOT_SOLE"),
    "exec-true-first-is-also-shell-control": (
        _block("exec true", RATCHET_CMD),
        "SHELL_CONTROL_IN_STEP",
    ),
    "trap-exit-zero": (_block("trap 'exit 0' EXIT", RATCHET_CMD), "RATCHET_NOT_SOLE"),
    "trap-is-shell-control": (
        _block("trap 'exit 0' EXIT", RATCHET_CMD),
        "SHELL_CONTROL_IN_STEP",
    ),
    "set-plus-e": (_block("set +e", RATCHET_CMD), "RATCHET_NOT_SOLE"),
    "no-op-true-first": (_block("true", RATCHET_CMD), "RATCHET_NOT_SOLE"),
    "export-first": (_block("export X=1", RATCHET_CMD), "RATCHET_NOT_SOLE"),
    "folded-block-scalar": ("        run: >\n          " + RATCHET_CMD + "\n", "UNSUPPORTED_YAML"),
    "yaml-alias": ("        run: *ratchet\n", "UNSUPPORTED_YAML"),
}


@pytest.mark.unit
@pytest.mark.parametrize("run,code", _SHELL_FORMS.values(), ids=_SHELL_FORMS.keys())
def test_every_mutation_is_rejected(run: str, code: str) -> None:
    mutated = _ratchet_with(run)
    assert code in _codes(ratchet_wiring_violations(mutated)), ratchet_wiring_violations(mutated)


@pytest.mark.unit
def test_removing_the_whole_ratchet_step_is_rejected() -> None:
    without = _workflow([s for s in GOOD_STEPS if s is not STEP_RATCHET])
    assert "MISSING_STEP" in _codes(ratchet_wiring_violations(without))


@pytest.mark.unit
def test_a_missing_job_is_rejected() -> None:
    assert "NO_JOB" in _codes(ratchet_wiring_violations(_workflow(), job_id="no-such-job"))


_DISABLED_STEP_CONDITIONS = [
    "false",
    "${{ false }}",
    '"false"',
    "'false'",
    "0",
    "always() && false",
    "failure()",
    "cancelled()",
    "success() && false",
    "github.event_name == 'never'",
    "${{ always() }}",
]


@pytest.mark.unit
@pytest.mark.parametrize("cond", _DISABLED_STEP_CONDITIONS)
@pytest.mark.parametrize("target", ["ratchet", "audit", "inventory"])
def test_a_disabled_or_altered_step_condition_is_rejected(cond: str, target: str) -> None:
    step = {"ratchet": STEP_RATCHET, "audit": STEP_AUDIT, "inventory": STEP_INVENTORY}[target]
    mutated = _mutate(_workflow(), step, _after_name(step, f"        if: {cond}\n"))
    assert "STEP_CONDITION" in _codes(ratchet_wiring_violations(mutated))


@pytest.mark.unit
@pytest.mark.parametrize(
    "job_if",
    ["if: false", "if: ${{ false }}", "if: 'false'", "if: github.event_name == 'never'", None],
)
def test_a_disabled_or_altered_job_condition_is_rejected(job_if) -> None:
    assert "JOB_CONDITION" in _codes(ratchet_wiring_violations(_workflow(job_if=job_if)))


_MASKING_VALUES = [
    "true",
    "True",
    "TRUE",
    "'true'",
    '"true"',
    "${{ true }}",
    "${{ always() }}",
    "1",
    "yes",
]


@pytest.mark.unit
@pytest.mark.parametrize("value", _MASKING_VALUES)
@pytest.mark.parametrize("target", ["install", "inventory", "audit", "ratchet", "summary"])
def test_continue_on_error_masking_is_rejected_on_every_step(value: str, target: str) -> None:
    step = {
        "install": STEP_INSTALL,
        "inventory": STEP_INVENTORY,
        "audit": STEP_AUDIT,
        "ratchet": STEP_RATCHET,
        "summary": STEP_SUMMARY,
    }[target]
    mutated = _mutate(_workflow(), step, _after_name(step, f"        continue-on-error: {value}\n"))
    assert "CONTINUE_ON_ERROR" in _codes(ratchet_wiring_violations(mutated))


@pytest.mark.unit
@pytest.mark.parametrize("value", _MASKING_VALUES)
def test_job_level_continue_on_error_is_rejected(value: str) -> None:
    text = _workflow(job_extra=f"    continue-on-error: {value}\n")
    assert "CONTINUE_ON_ERROR" in _codes(ratchet_wiring_violations(text))


@pytest.mark.unit
@pytest.mark.parametrize(
    "old,new,code",
    [
        (' --inventory "$AUDIT_INVENTORY_PATH"', "", "MISSING_ARG"),
        (' --audit-status-file "$AUDIT_STATUS_PATH"', "", "MISSING_ARG"),
        ('--inventory "$AUDIT_INVENTORY_PATH"', '--inventory "$OTHER_PATH"', "ENV_MISMATCH"),
        (
            '--audit-status-file "$AUDIT_STATUS_PATH"',
            '--audit-status-file "$OTHER"',
            "ENV_MISMATCH",
        ),
        ('ratchet.py "$AUDIT_JSON_PATH"', 'ratchet.py "$OTHER_PATH"', "ENV_MISMATCH"),
    ],
    ids=[
        "no-inventory",
        "no-status-file",
        "inventory-var-unbound",
        "status-var-unbound",
        "audit-json-var-unbound",
    ],
)
def test_ratchet_arguments_are_required_and_bound(old: str, new: str, code: str) -> None:
    assert code in _codes(
        ratchet_wiring_violations(_mutate(_workflow(), RATCHET_RUN, RATCHET_RUN.replace(old, new)))
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "name,code",
    [
        ("AUDIT_INVENTORY_PATH", "ENV_MISMATCH"),
        ("AUDIT_JSON_PATH", "ENV_MISMATCH"),
        ("AUDIT_STATUS_PATH", "STATUS_NOT_RECORDED"),
    ],
)
def test_the_ratchet_reads_the_same_files_the_earlier_steps_wrote(name: str, code: str) -> None:
    """The ratchet step's env path must equal the writing step's, else it reads a stale file."""
    ratchet = STEP_RATCHET.replace(f"{name}: ${{{{ runner.temp }}}}/", f"{name}: /elsewhere/")
    assert ratchet != STEP_RATCHET
    assert code in _codes(ratchet_wiring_violations(_with(ratchet=ratchet)))


@pytest.mark.unit
def test_steps_out_of_order_are_rejected() -> None:
    ratchet_first = _workflow(
        [STEP_CHECKOUT, STEP_INSTALL, STEP_INVENTORY, STEP_RATCHET, STEP_AUDIT]
    )
    inventory_late = _workflow(
        [STEP_CHECKOUT, STEP_INSTALL, STEP_AUDIT, STEP_INVENTORY, STEP_RATCHET]
    )
    before_install = _workflow(
        [STEP_CHECKOUT, STEP_INVENTORY, STEP_INSTALL, STEP_AUDIT, STEP_RATCHET]
    )
    for text in (ratchet_first, inventory_late, before_install):
        assert "ORDER" in _codes(ratchet_wiring_violations(text))


@pytest.mark.unit
@pytest.mark.parametrize(
    "command",
    [
        "pip install requests",
        "python -m pip install requests",
        "uv pip install requests",
        "pip3 install --upgrade torch",
    ],
)
@pytest.mark.parametrize("where", [3, 4])
def test_installing_after_the_inventory_is_rejected(command: str, where: int) -> None:
    """The inventory describes the environment it was taken in; changing it afterwards voids it."""
    extra = f"      - name: drift\n        run: {command}\n"
    steps = [*GOOD_STEPS[:where], extra, *GOOD_STEPS[where:]]
    assert "ENV_DRIFT" in _codes(ratchet_wiring_violations(_workflow(steps)))


@pytest.mark.unit
@pytest.mark.parametrize(
    "run",
    [
        f"        run: echo '{INVENTORY_CMD}'\n",
        f"        # run: {INVENTORY_CMD}\n",
        _block(f"# {INVENTORY_CMD}"),
        _block("cat <<'EOF'", INVENTORY_CMD, "EOF"),
        _block(f"{INVENTORY_CMD} || true"),
        "",
    ],
    ids=["echo", "yaml-comment", "shell-comment", "heredoc", "or-true", "deleted"],
)
def test_a_non_executing_inventory_capture_is_rejected(run: str) -> None:
    mutated = _mutate(_workflow(), f"        run: {INVENTORY_CMD}\n", run)
    assert _codes(ratchet_wiring_violations(mutated)) & {"MISSING_STEP", "UNSUPPORTED_SHELL"}


@pytest.mark.unit
def test_the_inventory_capture_must_target_the_path_the_ratchet_reads() -> None:
    mutated = _mutate(
        _workflow(), f"run: {INVENTORY_CMD}", 'run: python scripts/audit_inventory.py "$X"'
    )
    assert "ENV_MISMATCH" in _codes(ratchet_wiring_violations(mutated))


@pytest.mark.unit
@pytest.mark.parametrize(
    "old,new",
    [
        ("--vulnerability-service osv", "--vulnerability-service pypi"),
        ("--vulnerability-service osv ", ""),
        ("--skip-editable ", ""),
        ("--format json", "--format columns"),
        ("--skip-editable ", "--skip-editable --strict "),
    ],
    ids=["pypi-service", "no-service", "no-skip-editable", "not-json", "strict"],
)
def test_pip_audit_flags_are_pinned(old: str, new: str) -> None:
    mutated = _mutate(_workflow(), PIP_AUDIT_LINE, PIP_AUDIT_LINE.replace(old, new))
    assert "PIP_AUDIT_FLAGS" in _codes(ratchet_wiring_violations(mutated))


@pytest.mark.unit
@pytest.mark.parametrize(
    "old,new",
    [
        (" || audit_status=$?", ""),
        ("          audit_status=0\n", ""),
        ('          echo "$audit_status" > "$AUDIT_STATUS_PATH"\n', ""),
        ('echo "$audit_status" > "$AUDIT_STATUS_PATH"', 'echo "$audit_status"'),
        ('> "$AUDIT_STATUS_PATH"', '> "$AUDIT_JSON_PATH"'),
    ],
    ids=["no-capture", "no-init", "no-write", "no-redirect", "wrong-file"],
)
def test_the_pip_audit_exit_status_must_be_recorded_for_the_ratchet(old: str, new: str) -> None:
    mutated = _mutate(_workflow(), old, new)
    assert _codes(ratchet_wiring_violations(mutated)) & {"STATUS_NOT_RECORDED", "UNSUPPORTED_SHELL"}


@pytest.mark.unit
def test_a_non_executing_pip_audit_is_rejected() -> None:
    mutated = _mutate(
        _workflow(), f"          {PIP_AUDIT_LINE}\n", f"          echo '{PIP_AUDIT_LINE}'\n"
    )
    assert "MISSING_STEP" in _codes(ratchet_wiring_violations(mutated))


@pytest.mark.unit
@pytest.mark.parametrize(
    "mutate",
    [
        lambda: _mutate(_workflow(), STEP_RATCHET, STEP_RATCHET + "        run: echo second\n"),
        lambda: _mutate(
            _workflow(),
            STEP_RATCHET,
            _after_name(STEP_RATCHET, "        if: success()\n        if: false\n"),
        ),
        lambda: _mutate(
            _workflow(),
            STEP_RATCHET,
            STEP_RATCHET + "        continue-on-error: false\n        continue-on-error: true\n",
        ),
    ],
    ids=["duplicate-run", "duplicate-if", "duplicate-continue-on-error"],
)
def test_duplicate_step_keys_are_rejected_because_yaml_keeps_the_last(mutate) -> None:
    assert "DUPLICATE_KEY" in _codes(ratchet_wiring_violations(mutate()))


@pytest.mark.unit
@pytest.mark.parametrize(
    "mutated",
    [
        lambda: _mutate(
            _workflow(), STEP_RATCHET, _after_name(STEP_RATCHET, "        shell: python {0}\n")
        ),
        lambda: _mutate(
            _workflow(),
            STEP_RATCHET,
            _after_name(STEP_RATCHET, "        working-directory: docs\n"),
        ),
        lambda: _workflow(top_extra="defaults:\n  run:\n    shell: python {0}\n"),
        lambda: _workflow(job_extra="    defaults:\n      run:\n        shell: python {0}\n"),
    ],
    ids=["step-shell", "working-directory", "workflow-defaults", "job-defaults"],
)
def test_anything_that_changes_how_run_is_interpreted_is_rejected(mutated) -> None:
    assert "SHELL_OVERRIDE" in _codes(ratchet_wiring_violations(mutated()))


_BASH_EXIT = "defaults:\n  run:\n    shell: bash -c 'exit 0' {0}\n"
_ROOT_DEFAULTS = {
    "single-quoted-key": "'defaults':\n  run:\n    shell: bash -c 'exit 0' {0}\n",
    "double-quoted-key": "\"defaults\":\n  run:\n    shell: bash -c 'exit 0' {0}\n",
    "space-before-colon": "defaults :\n  run:\n    shell: bash -c 'exit 0' {0}\n",
    "quoted-key-space-before-colon": '"defaults" :\n  run:\n    shell: python {0}\n',
    "plain-key-after-other-root-key": "env:\n  A: b\n" + _BASH_EXIT,
}


@pytest.mark.unit
@pytest.mark.parametrize("extra", _ROOT_DEFAULTS.values(), ids=_ROOT_DEFAULTS.keys())
def test_root_defaults_are_rejected_in_every_key_spelling(extra: str) -> None:
    mutated = _workflow(top_extra=extra)
    assert "SHELL_OVERRIDE" in _codes(ratchet_wiring_violations(mutated))


@pytest.mark.unit
@pytest.mark.parametrize("quote", ["'", '"'])
def test_job_defaults_are_rejected_when_the_key_is_quoted(quote: str) -> None:
    extra = f"    {quote}defaults{quote}:\n      run:\n        shell: bash -c 'exit 0' {{0}}\n"
    assert "SHELL_OVERRIDE" in _codes(ratchet_wiring_violations(_workflow(job_extra=extra)))


_UNREADABLE_ROOT = {
    "escaped-key-spelling": '"defa\\u006ults":\n  run:\n    shell: python {0}\n',
    "flow-mapping-root-line": "{defaults: {run: {shell: python}}}\n",
    "root-sequence-item": "- defaults\n",
    "duplicate-root-key": "env:\n  A: b\nenv:\n  A: c\n",
}


@pytest.mark.unit
@pytest.mark.parametrize("extra", _UNREADABLE_ROOT.values(), ids=_UNREADABLE_ROOT.keys())
def test_root_forms_outside_the_supported_subset_fail_closed(extra: str) -> None:
    violations = ratchet_wiring_violations(_workflow(top_extra=extra))
    assert _codes(violations) & {"UNSUPPORTED_YAML", "DUPLICATE_KEY", "SHELL_OVERRIDE"}, violations


@pytest.mark.unit
@pytest.mark.parametrize(
    "extra",
    ["env:\n  A: b\n", "'permissions':\n  contents: read\n", "# defaults: only a comment\n"],
    ids=["plain-env", "quoted-unrelated-key", "comment-naming-defaults"],
)
def test_unrelated_root_keys_and_comments_are_still_accepted(extra: str) -> None:
    assert ratchet_wiring_violations(_workflow(top_extra=extra)) == []


@pytest.mark.unit
def test_a_ratchet_step_that_is_a_uses_step_is_not_an_invocation() -> None:
    mutated = _mutate(_workflow(), RATCHET_RUN, "        uses: ./.github/actions/ratchet\n")
    assert "MISSING_STEP" in _codes(ratchet_wiring_violations(mutated))


# ---------------------------------------------------------------------------------------------
# The pip-audit invariants the original tests pinned, now read from executing commands only.
# ---------------------------------------------------------------------------------------------


def _real_calls() -> list[list[str]]:
    return pip_audit_invocations(SECURITY_WORKFLOW.read_text(encoding="utf-8"))


@pytest.mark.unit
def test_pip_audit_is_invoked_at_all() -> None:
    """Guards the guard: every assertion below is vacuous if the command vanishes."""
    assert _real_calls(), (
        f"no executing `pip-audit` command found in {SECURITY_WORKFLOW.name}; the dependency "
        "audit this file exists to run is gone, and the tests below would pass on its absence"
    )


@pytest.mark.unit
def test_comment_mentions_of_pip_audit_are_not_invocations() -> None:
    text = "# pip-audit --strict --format json\n" + _workflow()
    assert pip_audit_invocations(text) == pip_audit_invocations(_workflow())
    assert len(pip_audit_invocations(_workflow())) == 1


@pytest.mark.unit
def test_cpu_local_versions_are_audited_through_osv() -> None:
    """PyPI 404s on official +cpu wheels. OSV recognises them without a skipped dependency."""
    calls = _real_calls()
    assert calls
    for call in calls:
        index = call.index("--vulnerability-service")
        assert call[index + 1] == "osv"


@pytest.mark.unit
def test_pip_audit_does_not_run_strict() -> None:
    """`--strict` cannot coexist with an editable self-install: it aborts before any advisory.

    This project always has at least one skipped dependency by construction (`pip install -e`), and
    `pip-audit --strict` calls `_fatal()` on ANY skip, `--skip-editable` or not. Measured
    2026-08-08: the one run this lane had died 1.7 s in and still reported success.
    """
    assert not [call for call in _real_calls() if "--strict" in call]


@pytest.mark.unit
def test_pip_audit_skips_the_editable_self_install() -> None:
    assert all("--skip-editable" in call for call in _real_calls())


@pytest.mark.unit
def test_pip_audit_produces_json_for_the_ratchet() -> None:
    for call in _real_calls():
        assert call[call.index("--format") + 1] == "json"


@pytest.mark.unit
def test_ratchet_script_exists_where_the_workflow_runs_it() -> None:
    assert (REPO / "scripts" / "pip_audit_ratchet.py").is_file()
    assert (REPO / "scripts" / "audit_inventory.py").is_file()


# ---------------------------------------------------------------------------------------------
# The same mutations applied to the COMMITTED workflow, anchored by pattern, not by exact text.
# ---------------------------------------------------------------------------------------------


def _real_ratchet_run_line(text: str) -> str:
    lines = re.findall(r"^ +run: python scripts/pip_audit_ratchet\.py .*$", text, re.MULTILINE)
    assert len(lines) == 1, (
        "the committed workflow must invoke the ratchet on exactly one run: line"
    )
    return lines[0]


_REAL_MUTATIONS = {
    "commented-out": lambda line: line.replace("run:", "# run:", 1),
    "echoed": lambda line: line.replace("run: ", "run: echo ", 1),
    "or-true": lambda line: line + " || true",
    "if-false": lambda line: line.replace(
        "run:", "if: false\n" + " " * (len(line) - len(line.lstrip())) + "run:", 1
    ),
    "continue-on-error": lambda line: line.replace(
        "run:", "continue-on-error: true\n" + " " * (len(line) - len(line.lstrip())) + "run:", 1
    ),
    "inventory-dropped": lambda line: line.replace(' --inventory "$AUDIT_INVENTORY_PATH"', ""),
}


@pytest.mark.unit
@pytest.mark.parametrize("mutator", _REAL_MUTATIONS.values(), ids=_REAL_MUTATIONS.keys())
def test_mutating_the_committed_workflow_is_caught(mutator) -> None:
    text = SECURITY_WORKFLOW.read_text(encoding="utf-8")
    line = _real_ratchet_run_line(text)
    mutated = text.replace(line, mutator(line))
    assert mutated != text
    assert ratchet_wiring_violations(mutated), (
        "the mutation changed the workflow and nothing noticed"
    )


_REAL_PREFIXES = {"exec": "exec true", "trap": "trap 'exit 0' EXIT", "set": "set +e"}


@pytest.mark.unit
@pytest.mark.parametrize("prefix", _REAL_PREFIXES.values(), ids=_REAL_PREFIXES.keys())
def test_a_nonexecuting_prefix_on_the_committed_ratchet_step_is_caught(prefix: str) -> None:
    text = SECURITY_WORKFLOW.read_text(encoding="utf-8")
    line = _real_ratchet_run_line(text)
    pad = " " * (len(line) - len(line.lstrip()))
    command = line.split("run: ", 1)[1]
    mutated = text.replace(line, f"{pad}run: |\n{pad}  {prefix}\n{pad}  {command}")
    assert mutated != text
    assert "RATCHET_NOT_SOLE" in _codes(ratchet_wiring_violations(mutated))


@pytest.mark.unit
@pytest.mark.parametrize("key", ["'defaults'", '"defaults"'])
def test_quoted_root_defaults_on_the_committed_workflow_are_caught(key: str) -> None:
    text = SECURITY_WORKFLOW.read_text(encoding="utf-8")
    anchor = "\njobs:\n"
    assert text.count(anchor) == 1
    mutated = text.replace(anchor, f"\n{key}:\n  run:\n    shell: bash -c 'exit 0' {{0}}\n{anchor}")
    assert "SHELL_OVERRIDE" in _codes(ratchet_wiring_violations(mutated))


_AUDIT_PREFIXES = {
    "export": "export PIP_NO_INDEX=1",
    "no-op": "true",
    "set-plus-e": "set +e",
    "cd": "cd docs",
}


@pytest.mark.unit
@pytest.mark.parametrize("prefix", _AUDIT_PREFIXES.values(), ids=_AUDIT_PREFIXES.keys())
def test_the_audit_step_may_only_assign_audit_and_write_the_status(prefix: str) -> None:
    mutated = _mutate(
        _workflow(), "          audit_status=0\n", f"          {prefix}\n          audit_status=0\n"
    )
    assert "AUDIT_STEP_COMMAND" in _codes(ratchet_wiring_violations(mutated))


@pytest.mark.unit
@pytest.mark.parametrize("prefix", ["true", "exit 0", "export X=1"])
def test_the_inventory_capture_must_be_the_only_command_in_its_step(prefix: str) -> None:
    step = STEP_INVENTORY.replace(f"        run: {INVENTORY_CMD}\n", _block(prefix, INVENTORY_CMD))
    assert step != STEP_INVENTORY
    mutated = _mutate(_workflow(), STEP_INVENTORY, step)
    assert "INVENTORY_NOT_SOLE" in _codes(ratchet_wiring_violations(mutated))


# --- the audited environment's own build toolchain ------------------------------------------------
# pip-audit audits the runner's environment, which includes the setuptools that came with the
# runner's Python. Raising only `build-system.requires` in pyproject.toml never touches that
# environment (build isolation uses a throwaway one), so the finding stays until the audited
# environment itself is upgraded. Primary evidence: outputs/repair-20261108/security-primary-evidence.md

SETUPTOOLS_FLOOR = (84, 1, 0)
AUDIT_JOB = "dependency-audit"
_SEPARATORS = set("();<>|&")
_REQ = re.compile(r"^([A-Za-z0-9_.-]+)(>=|==|~=)?([0-9][A-Za-z0-9_.]*)?$")
_ASSIGN = re.compile(r"^[A-Za-z_]\w*=")
# Shell words that make a command conditional, looped, grouped or early-terminating. The real step is
# straight-line, so a step containing ANY of them cannot be vouched for (conservative on purpose).
_CONTROL_WORDS = {
    "if",
    "then",
    "else",
    "elif",
    "fi",
    "while",
    "until",
    "for",
    "do",
    "done",
    "case",
    "esac",
    "select",
    "function",
    "{",
    "}",
    "!",
    "exit",
    "return",
}
# The only `pip install` options understood. Anything else (--dry-run, --target, --prefix, --user,
# --root, --no-deps, --index-url, -r, -e, ...) can install nothing, or somewhere else.
_ALLOWED_INSTALL_OPTIONS = {"--upgrade", "-U", "--quiet", "-q", "--no-input", "--no-cache-dir"}
# Environment that redirects or neutralises pip or the interpreter, anywhere in the workflow text
# (comments excluded). `PIP_AUDIT_*` configures the auditor, not the install destination.
_PIP_ENV = re.compile(
    r"(?m)^[^#\n]*\b(PIP_(?!AUDIT)[A-Z_]+|PYTHONUSERBASE|PYTHONHOME|VIRTUAL_ENV)\b"
)


def _job_lines(workflow: str, job: str) -> list[str]:
    """Lines of `job:` (a two-space key under `jobs:`), up to the next job or top-level key."""
    lines = workflow.splitlines()
    if f"  {job}:" not in lines:
        return []
    block: list[str] = []
    for line in lines[lines.index(f"  {job}:") + 1 :]:
        if re.match(r"(  )?[^\s#]", line):  # next job key, or a top-level key
            break
        block.append(line)
    return block


def _step_keys(step: list[str]) -> dict[str, list[str]]:
    """Map a step's own keys (indent 8) to [inline value, *deeper continuation lines]."""
    keys: dict[str, list[str]] = {}
    current = None
    for line in ["        " + step[0][8:], *step[1:]]:  # `      - name:` becomes a key line
        match = re.match(r"        ([A-Za-z_][\w-]*):(.*)$", line)
        if match:
            current = match.group(1)
            keys[current] = [match.group(2)]
        elif current is not None and (not line.strip() or line.startswith("         ")):
            keys[current].append(line)
    return keys


def _steps(workflow: str, job: str) -> list[dict[str, list[str]]]:
    steps: list[list[str]] = []
    in_steps = False
    for line in _job_lines(workflow, job):
        if line == "    steps:":
            in_steps = True
        elif in_steps and line.startswith("      - "):
            steps.append([line])
        elif in_steps and steps:
            steps[-1].append(line)
    return [_step_keys(step) for step in steps]


def _run_script(keys: dict[str, list[str]]) -> list[str]:
    """Logical shell lines of a step's `run:` (backslash continuations joined), else []."""
    if "run" not in keys:
        return []
    inline, rest = keys["run"][0].strip(), keys["run"][1:]
    raw = rest if inline[:1] in ("|", ">") else [inline]
    joined = re.sub(r"\\\n\s*", " ", "\n".join(raw))
    return [line.strip() for line in joined.splitlines() if line.strip()]


def _commands(script_line: str) -> list[tuple[str, list[str], str]]:
    """`(separator before, words, separator after)` for each command on one shell line.

    Comments and quoted text are dropped by the shell lexer. The separators say how a command is
    reached: "" (line start) and ";" are unconditional, "&&", "||", "|" and "&" are not.
    """
    lexer = shlex.shlex(script_line, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:  # unbalanced quote: not a command we can vouch for
        return []
    found: list[tuple[str, list[str], str]] = []
    before, current = "", []
    for token in tokens:
        if set(token) <= _SEPARATORS:
            if current:
                found.append((before, current, token))
            before, current = token, []
        else:
            current.append(token)
    if current:
        found.append((before, current, ""))
    return found


def _pip_install_args(command: list[str]) -> list[str] | None:
    """Arguments after `pip install` for `[python[3] -m] pip[3] install ...`, else None.

    A leading `NAME=value` is NOT skipped: `PIP_TARGET=/x pip install ...` installs elsewhere.
    """
    words = list(command)
    if words[:3] in (["python", "-m", "pip"], ["python3", "-m", "pip"]):
        words = words[3:]
    elif words[:1] in (["pip"], ["pip3"]):
        words = words[1:]
    else:
        return None
    return words[1:] if words[:1] == ["install"] else None


def _is_effective_upgrade(args: list[str]) -> bool:
    """`--upgrade pip pip-audit setuptools>=FLOOR` (or newer) with only understood options."""
    options = [a for a in args if a.startswith("-")]
    positional = [a for a in args if not a.startswith("-")]
    if any(o not in _ALLOWED_INSTALL_OPTIONS for o in options):
        return False  # --dry-run, --target, --prefix, --user, --index-url, ...
    if not ({"--upgrade", "-U"} & set(options)):
        return False
    matches = [_REQ.match(a) for a in positional]
    if not matches or not all(matches):
        return False  # a path, URL or other non-requirement word, e.g. the value of --target
    versions = {m.group(1).lower(): (m.group(2), m.group(3)) for m in matches if m}
    op, version = versions.get("setuptools", (None, None))
    if op not in (">=", "==", "~=") or version is None:
        return False
    parts = tuple(int(p) for p in re.findall(r"\d+", version))
    return "pip" in versions and "pip-audit" in versions and parts >= SETUPTOOLS_FLOOR


def _is_project_install(args: list[str]) -> bool:
    return "-e" in args or any(a == "." or a.startswith(".[") or a.startswith("./") for a in args)


def _masked_or_conditional(keys: dict[str, list[str]]) -> bool:
    """A step that may not run, or whose failure is swallowed, cannot be relied on."""
    coe = keys.get("continue-on-error", ["false"])[0].strip().lower()
    return "if" in keys or coe not in ("false", "")


def _is_straight_line(script: list[str]) -> bool:
    """True if no command in the step is shell control flow, a group, or an early exit."""
    return not any(
        command[0] in _CONTROL_WORDS for line in script for _b, command, _a in _commands(line)
    )


def _audited_env_violations(workflow: str) -> list[str]:
    """Why the audited environment's toolchain upgrade is not guaranteed; [] when it is."""
    steps = _steps(workflow, AUDIT_JOB)
    if not steps:
        return [f"job {AUDIT_JOB!r} (or its steps) not found"]
    upgrades: list[tuple[int, int]] = []
    first_project = first_audit = None
    position = 0
    for step in steps:
        script = _run_script(step)
        reliable = _is_straight_line(script) and not _masked_or_conditional(step)
        for line in script:
            for before, command, after in _commands(line):
                position += 1
                args = _pip_install_args(command)
                if args is not None and _is_effective_upgrade(args):
                    if reliable and before in ("", ";") and after in ("", ";"):
                        upgrades.append((position, position))
                elif args is not None and _is_project_install(args):
                    first_project = first_project or position
                elif command[0] == "pip-audit":
                    first_audit = first_audit or position
    problems = []
    if _PIP_ENV.search(workflow):
        problems.append(
            "pip/interpreter environment redirection (PIP_*, PYTHONUSERBASE, ...) present"
        )
    if not upgrades:
        problems.append(
            "no executable, unconditional `pip install --upgrade pip setuptools>=84.1.0 pip-audit`"
        )
    if first_project is None:
        problems.append("project install (`pip install -e ...`) not found, so order is unprovable")
    limit = [p for p in (first_project, first_audit) if p is not None]
    if upgrades and limit and min(u for u, _ in upgrades) >= min(limit):
        problems.append("the toolchain upgrade does not run before the project install / pip-audit")
    return problems


@pytest.mark.unit
def test_audited_environment_upgrades_setuptools_with_pip_and_pip_audit():
    problems = _audited_env_violations(SECURITY_WORKFLOW.read_text(encoding="utf-8"))
    assert not problems, f"{SECURITY_WORKFLOW.name}: {'; '.join(problems)}"


# --- mutation tests of the WHOLE guard -----------------------------------------------------------
# Each mutant is the real workflow with one edit, run through the guard test itself (the same entry
# point `outputs/repair-20261108/probe_security_guard.py` uses). A regex over the file text passes
# a commented-out command, one in the wrong job, or one that runs after the project install; these
# make sure none of those can pass again.

UPGRADE = 'python -m pip install --upgrade pip "setuptools>=84.1.0" pip-audit'
PROJECT_INSTALL = 'pip install -e ".[dev,app,eval,browser]"'
INSTALL_STEP_HEAD = "      - name: Install the audited environment\n"


def _guard_accepts(monkeypatch, tmp_path: Path, text: str) -> bool:
    mutant = tmp_path / "security.yml"
    mutant.write_text(text, encoding="utf-8", newline="\n")
    monkeypatch.setitem(globals(), "SECURITY_WORKFLOW", mutant)
    try:
        test_audited_environment_upgrades_setuptools_with_pip_and_pip_audit()
    except AssertionError:
        return False
    return True


def _replace_once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, f"mutation anchor not unique: {old!r}"
    return text.replace(old, new)


def _step(name: str, run: str) -> str:
    return f"      - name: {name}\n        run: {run}\n"


def _moved_after_project_install(w: str) -> str:
    w = _replace_once(w, f"          {UPGRADE}\n", "")
    return _replace_once(
        w, f"          {PROJECT_INSTALL}\n", f"          {PROJECT_INSTALL}\n          {UPGRADE}\n"
    )


def _in_later_step(w: str) -> str:
    w = _replace_once(w, f"          {UPGRADE}\n", "          true\n")
    return _replace_once(
        w, "      - name: Audit\n", _step("Late toolchain", UPGRADE) + "      - name: Audit\n"
    )


def _in_codeql_job(w: str) -> str:
    w = _replace_once(w, f"          {UPGRADE}\n", "          true\n")
    anchor = "      - uses: actions/checkout@v7\n      - name: Initialise CodeQL\n"
    return _replace_once(
        w,
        anchor,
        "      - uses: actions/checkout@v7\n"
        + _step("x", UPGRADE)
        + "      - name: Initialise CodeQL\n",
    )


MUTANTS_REJECTED = {
    "commented-out": lambda w: _replace_once(w, UPGRADE, "# " + UPGRADE),
    "trailing-comment-only": lambda w: _replace_once(w, UPGRADE, "true  # " + UPGRADE),
    "echoed-not-run": lambda w: _replace_once(w, UPGRADE, f"echo '{UPGRADE}'"),
    "setuptools-missing": lambda w: _replace_once(w, ' "setuptools>=84.1.0"', ""),
    "floor-too-old": lambda w: _replace_once(w, "setuptools>=84.1.0", "setuptools>=84.0.9"),
    "floor-ancient": lambda w: _replace_once(w, "setuptools>=84.1.0", "setuptools>=79.0.1"),
    "no-upgrade-flag": lambda w: _replace_once(w, UPGRADE, UPGRADE.replace(" --upgrade", "")),
    "other-package": lambda w: _replace_once(w, "setuptools>=84.1.0", "setuptools-scm>=84.1.0"),
    "pip-audit-dropped": lambda w: _replace_once(
        w, ' "setuptools>=84.1.0" pip-audit', ' "setuptools>=84.1.0"'
    ),
    "after-project-install-same-step": _moved_after_project_install,
    "in-a-later-step": _in_later_step,
    "wrong-job-codeql": _in_codeql_job,
    "step-disabled": lambda w: _replace_once(
        w, INSTALL_STEP_HEAD, INSTALL_STEP_HEAD + "        if: false\n"
    ),
    "step-failure-masked": lambda w: _replace_once(
        w, INSTALL_STEP_HEAD, INSTALL_STEP_HEAD + "        continue-on-error: true\n"
    ),
    "job-missing": lambda w: _replace_once(
        w, "  dependency-audit:\n", "  dependency-audit-renamed:\n"
    ),
}

MUTANTS_ACCEPTED = {
    "single-quotes": lambda w: _replace_once(w, '"setuptools>=84.1.0"', "'setuptools>=84.1.0'"),
    "newer-floor": lambda w: _replace_once(w, "setuptools>=84.1.0", "setuptools>=85.2"),
    "python3-spelling": lambda w: _replace_once(w, "python -m pip", "python3 -m pip"),
    "backslash-continuation": lambda w: _replace_once(
        w,
        'pip "setuptools>=84.1.0" pip-audit',
        'pip \\\n            "setuptools>=84.1.0" \\\n            pip-audit',
    ),
}


# Second round (final20): an upgrade that never runs, installs nothing, or lands elsewhere.
MUTANTS_REJECTED.update(
    {
        "shell-if-false-block": lambda w: _replace_once(
            w, UPGRADE, "if false; then\n            " + UPGRADE + "\n          fi"
        ),
        "shell-false-and": lambda w: _replace_once(w, UPGRADE, "false && " + UPGRADE),
        "shell-true-or": lambda w: _replace_once(w, UPGRADE, "true || " + UPGRADE),
        "shell-piped": lambda w: _replace_once(w, UPGRADE, "echo x | " + UPGRADE),
        "shell-background": lambda w: _replace_once(w, UPGRADE, UPGRADE + " &"),
        "shell-exit-before": lambda w: _replace_once(w, UPGRADE, "exit 0\n          " + UPGRADE),
        "option-dry-run": lambda w: _replace_once(
            w, UPGRADE, UPGRADE.replace("--upgrade", "--upgrade --dry-run")
        ),
        "option-target": lambda w: _replace_once(
            w, UPGRADE, UPGRADE.replace("--upgrade", "--upgrade --target /tmp/elsewhere")
        ),
        "option-prefix": lambda w: _replace_once(
            w, UPGRADE, UPGRADE.replace("--upgrade", "--upgrade --prefix /tmp/elsewhere")
        ),
        "option-user": lambda w: _replace_once(
            w, UPGRADE, UPGRADE.replace("--upgrade", "--upgrade --user")
        ),
        "option-no-deps-index": lambda w: _replace_once(
            w,
            UPGRADE,
            UPGRADE.replace("--upgrade", "--upgrade --index-url http://127.0.0.1/simple"),
        ),
        "env-prefix-pip-target": lambda w: _replace_once(
            w, UPGRADE, "PIP_TARGET=/tmp/elsewhere " + UPGRADE
        ),
        "env-exported-pip-target": lambda w: _replace_once(
            w, UPGRADE, "export PIP_TARGET=/tmp/elsewhere\n          " + UPGRADE
        ),
        "env-job-level-pip-prefix": lambda w: _replace_once(
            w,
            "    timeout-minutes: 15\n",
            "    timeout-minutes: 15\n    env:\n      PIP_PREFIX: /tmp/elsewhere\n",
        ),
    }
)
MUTANTS_ACCEPTED.update(
    {
        "semicolon-chain": lambda w: _replace_once(w, UPGRADE, "true; " + UPGRADE),
        "quiet-flag": lambda w: _replace_once(
            w, UPGRADE, UPGRADE.replace("--upgrade", "--upgrade --quiet")
        ),
    }
)


@pytest.mark.unit
def test_the_guard_accepts_the_unmodified_workflow(monkeypatch, tmp_path):
    assert _guard_accepts(monkeypatch, tmp_path, SECURITY_WORKFLOW.read_text(encoding="utf-8"))


@pytest.mark.unit
@pytest.mark.parametrize("make", MUTANTS_REJECTED.values(), ids=MUTANTS_REJECTED.keys())
def test_the_guard_rejects_every_ineffective_upgrade(make, monkeypatch, tmp_path):
    real = SECURITY_WORKFLOW.read_text(encoding="utf-8")
    mutant = make(real)
    assert mutant != real, "the mutation changed nothing, so this test proves nothing"
    assert not _guard_accepts(monkeypatch, tmp_path, mutant)


@pytest.mark.unit
@pytest.mark.parametrize("make", MUTANTS_ACCEPTED.values(), ids=MUTANTS_ACCEPTED.keys())
def test_the_guard_still_accepts_equivalent_spellings(make, monkeypatch, tmp_path):
    """Not over-strict: harmless rewrites of the same effective command remain accepted."""
    real = SECURITY_WORKFLOW.read_text(encoding="utf-8")
    mutant = make(real)
    assert mutant != real
    assert _guard_accepts(monkeypatch, tmp_path, mutant)


# --- round 3: a status that is reset or overwritten, and scripts the grammar cannot see --------------

_STATUS_ECHO = '          echo "$audit_status" > "$AUDIT_STATUS_PATH"\n'


def _audit_with(replacement: str) -> str:
    return _mutate(_workflow(), _STATUS_ECHO, replacement)


STATUS_MASKS = {
    "reset to zero after pip-audit": "          audit_status=0\n" + _STATUS_ECHO,
    "reset to a constant after pip-audit": "          audit_status=7\n" + _STATUS_ECHO,
    "overwritten after the recorded write": _STATUS_ECHO
    + '          echo 0 > "$AUDIT_STATUS_PATH"\n',
    "second write of a reset value": "          audit_status=0\n" + _STATUS_ECHO + _STATUS_ECHO,
    "printf overwrite": _STATUS_ECHO + '          printf 0 > "$AUDIT_STATUS_PATH"\n',
    "recorded write appended into a different file": _STATUS_ECHO
    + '          echo "$audit_status" > "$AUDIT_JSON_PATH"\n',
}


@pytest.mark.unit
@pytest.mark.parametrize("label", STATUS_MASKS)
def test_a_reset_or_overwritten_audit_status_is_rejected(label: str) -> None:
    violations = ratchet_wiring_violations(_audit_with(STATUS_MASKS[label]))
    assert violations, f"{label}: the contract accepted a masked pip-audit result"


@pytest.mark.unit
def test_the_unmodified_audit_step_still_satisfies_the_contract() -> None:
    assert ratchet_wiring_violations(_workflow()) == []


_HIDDEN = {
    "if-block pip install": "          if true; then pip install requests; fi\n",
    "for loop": "          for p in a b; do pip install $p; done\n",
    "pipe to shell": "          curl -s example.invalid | sh\n",
    "command substitution": "          x=$(pip install requests)\n",
    "semicolon chain": "          true; pip install requests\n",
}
_WINDOW_POSITIONS = {"after install": 1, "after inventory": 2, "after audit": 3}


@pytest.mark.unit
@pytest.mark.parametrize("script", _HIDDEN)
@pytest.mark.parametrize("where", _WINDOW_POSITIONS)
def test_an_unsupported_script_inside_the_protected_window_fails_closed(
    script: str, where: str
) -> None:
    extra = f"      - name: Intermediate\n        run: |\n{_HIDDEN[script]}"
    steps = list(GOOD_STEPS)
    steps.insert(_WINDOW_POSITIONS[where] + 1, extra)  # +1: the checkout step is index 0
    violations = ratchet_wiring_violations(_workflow(steps))
    assert "PROTECTED_WINDOW" in _codes(violations), (where, script, violations)


@pytest.mark.unit
def test_an_action_step_inside_the_protected_window_fails_closed() -> None:
    steps = list(GOOD_STEPS)
    steps.insert(4, "      - uses: actions/setup-python@v7\n")  # between audit and ratchet
    assert "PROTECTED_WINDOW" in _codes(ratchet_wiring_violations(_workflow(steps)))


@pytest.mark.unit
def test_a_plain_echo_step_inside_the_window_is_still_allowed() -> None:
    extra = '      - name: Note\n        run: |\n          echo "auditing"\n'
    steps = list(GOOD_STEPS)
    steps.insert(4, extra)
    assert ratchet_wiring_violations(_workflow(steps)) == []


@pytest.mark.unit
def test_an_unsupported_script_after_the_ratchet_is_not_in_the_window() -> None:
    """The Summarise step may use richer shell: only install..ratchet is protected."""
    extra = "      - name: Later\n        run: |\n          if true; then echo done; fi\n"
    steps = [*GOOD_STEPS, extra]
    assert ratchet_wiring_violations(_workflow(steps)) == []


# --- round 5: variable-mutating printf is the same masking as a reassignment ---------------------------

PRINTF_V_MASKS = {
    "printf -v before the write": "          printf -v audit_status '%s' 0\n" + _STATUS_ECHO,
    "printf -v compact flag": "          printf -vaudit_status '%s' 0\n" + _STATUS_ECHO,
    "printf -v after the write": _STATUS_ECHO + "          printf -v audit_status '%s' 0\n",
    "printf -v into an unrelated name": "          printf -v other '%s' 0\n" + _STATUS_ECHO,
}


@pytest.mark.unit
@pytest.mark.parametrize("label", PRINTF_V_MASKS)
def test_variable_mutating_printf_in_the_audit_step_is_rejected(label: str) -> None:
    violations = ratchet_wiring_violations(_audit_with(PRINTF_V_MASKS[label]))
    assert "STATUS_MASKED" in _codes(violations), (label, violations)


@pytest.mark.unit
def test_plain_printf_and_echo_output_in_the_audit_step_remains_allowed() -> None:
    harmless = _STATUS_ECHO + "          printf '%s\\n' done\n          echo finished\n"
    assert ratchet_wiring_violations(_audit_with(harmless)) == []


# --- round 6: printf is restricted to inert shapes, and the audit covers the nightly stack -------------

PRINTF_FORMAT_MASKS = {
    "%n writes a variable": "          printf '%n' audit_status\n" + _STATUS_ECHO,
    "%n with newline": "          printf '%n\\n' audit_status\n" + _STATUS_ECHO,
    "%n inside a longer format": "          printf '%s%n' x audit_status\n" + _STATUS_ECHO,
    "%n with a width": "          printf '%5n' audit_status\n" + _STATUS_ECHO,
    "after the write": _STATUS_ECHO + "          printf '%n' audit_status\n",
    "end-of-options marker": "          printf -- '%n' audit_status\n" + _STATUS_ECHO,
    "dynamic format": '          printf "$fmt" x\n' + _STATUS_ECHO,
    "unknown conversion": "          printf '%b' x\n" + _STATUS_ECHO,
    "unknown option": "          printf -q x\n" + _STATUS_ECHO,
    "format held in a variable name": "          printf $fmt x\n" + _STATUS_ECHO,
}


@pytest.mark.unit
@pytest.mark.parametrize("label", PRINTF_FORMAT_MASKS)
def test_printf_is_limited_to_inert_literal_formats(label: str) -> None:
    violations = ratchet_wiring_violations(_audit_with(PRINTF_FORMAT_MASKS[label]))
    assert "STATUS_MASKED" in _codes(violations), (label, violations)


@pytest.mark.unit
@pytest.mark.parametrize(
    "line",
    [
        "printf '%s\\n' done",
        "printf '%s' \"$audit_status\"",
        "printf finished",
        "printf 'status recorded\\n'",
        "echo finished",
    ],
)
def test_inert_output_shapes_remain_allowed_after_the_audit(line: str) -> None:
    assert ratchet_wiring_violations(_audit_with(_STATUS_ECHO + f"          {line}\n")) == []


_WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"


@pytest.mark.unit
@pytest.mark.parametrize(
    "line",
    ["printf", "printf ''", "printf '%'", "printf 'a$b'", "printf '-n'"],
)
def test_degenerate_printf_forms_are_refused_after_the_audit(line: str) -> None:
    violations = ratchet_wiring_violations(_audit_with(_STATUS_ECHO + f"          {line}\n"))
    assert "STATUS_MASKED" in _codes(violations), (line, violations)


@pytest.mark.unit
def test_a_backtick_in_a_printf_format_is_refused_by_the_shell_grammar() -> None:
    violations = ratchet_wiring_violations(_audit_with(_STATUS_ECHO + "          printf '`x`'\n"))
    assert violations and "UNSUPPORTED_SHELL" in _codes(violations)


# --- round 7: dollar expansions can assign too, and "installed" must mean a real install command --------

DOLLAR_MASKS = {
    "legacy arithmetic $[...]": "          echo $[audit_status=0]\n",
    "legacy arithmetic quoted": '          echo "$[audit_status=0]"\n',
    "brace assign-default": "          echo ${audit_status:=0}\n",
    "brace assign": "          echo ${audit_status=0}\n",
    "brace default value": "          echo ${audit_status:-0}\n",
    "brace indirect": "          echo ${!audit_status}\n",
    "brace substring": "          echo ${audit_status:0:1}\n",
    "positional": "          echo $1\n",
    "all args": "          echo $@\n",
    "process id": "          echo $$\n",
    "status word": "          echo $?\n",
    "dollar before bracket in printf": "          printf '%s' $[audit_status=0]\n",
    "bare trailing dollar": "          echo cost$\n",
    "arithmetic double paren": "          echo $((audit_status=0))\n",
    "process substitution": "          echo <(true)\n",
    "ansi-c quoting": "          echo $'x'\n",
}


@pytest.mark.unit
@pytest.mark.parametrize("label", DOLLAR_MASKS)
def test_unsupported_dollar_expansions_after_the_audit_are_rejected(label: str) -> None:
    violations = ratchet_wiring_violations(_audit_with(DOLLAR_MASKS[label] + _STATUS_ECHO))
    assert violations, f"{label}: the managed audit grammar accepted an expansion that can assign"
    assert "UNSUPPORTED_SHELL" in _codes(violations), (label, violations)


@pytest.mark.unit
@pytest.mark.parametrize(
    "label", ["legacy arithmetic $[...]", "brace assign-default", "status word"]
)
def test_the_same_expansions_are_rejected_before_the_audit_and_in_the_write_itself(
    label: str,
) -> None:
    bad = DOLLAR_MASKS[label].strip()
    before = _mutate(
        _workflow(), "          audit_status=0\n", f"          audit_status=0\n          {bad}\n"
    )
    assert "UNSUPPORTED_SHELL" in _codes(ratchet_wiring_violations(before))
    write = _audit_with(
        f'          echo "$audit_status" > "$AUDIT_STATUS_PATH{bad.split(" ", 1)[1]}"\n'
    )
    assert ratchet_wiring_violations(write), (
        "an expansion inside the redirect target must be refused"
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "line",
    [
        'echo "audit finished: ok"',
        'echo "$AUDIT_JSON_PATH"',
        'echo "${AUDIT_JSON_PATH}"',
        'echo "wrote $AUDIT_STATUS_PATH and ${AUDIT_JSON_PATH}.bak"',
        "echo plain/literal/path.txt",
        "printf '%s\\n' \"$audit_status\"",
    ],
)
def test_simple_name_references_and_literal_text_remain_allowed(line: str) -> None:
    assert ratchet_wiring_violations(_audit_with(_STATUS_ECHO + f"          {line}\n")) == []


@pytest.mark.unit
def test_the_status_capture_syntax_remains_the_only_place_a_question_mark_is_allowed() -> None:
    assert ratchet_wiring_violations(_workflow()) == []
    assert "|| audit_status=$?" in _workflow()


def _installed_project_extras(workflow: str, job: str) -> set[str]:
    """Extras of real ``pip install -e ".[...]"`` commands that run unconditionally in ``job``.

    Built on the same extraction as the setuptools guard: the shell lexer drops comments and quoted
    text, so ``echo 'pip install ...'`` and ``# pip install ...`` are not commands; the command's
    command must match ``project_install_extras`` (a positive grammar); and a step with ``if:`` or ``continue-on-error``, a command
    reached through ``&&``/``||``/``|``, or one inside shell control flow is not relied on.
    """
    found: set[str] = set()
    for step in _steps(workflow, job):
        script = _run_script(step)
        if _masked_or_conditional(step) or not _is_straight_line(script):
            continue
        for line in script:
            for before, command, after in _commands(line):
                extras = project_install_extras(command)
                if extras is None or before not in ("", ";") or after not in ("", ";"):
                    continue
                found |= extras
    return found


# item 3: the installed-extras guard must read real, unconditional install commands

_NIGHTLY_TEXT = (_WORKFLOWS / "nightly.yml").read_text(encoding="utf-8")
_SECURITY_TEXT = (_WORKFLOWS / "security.yml").read_text(encoding="utf-8")
_AUDIT_INSTALL_LINE = '          pip install -e ".[dev,app,eval,browser]"\n'
_ALIGNED = '          pip install -e ".[dev,app,eval]"\n'
_ECHO_BROWSER = "          echo 'pip install -e \".[dev,app,eval,browser]\"'\n"
_PRINTF_BROWSER = "          printf '%s\\n' 'pip install -e \".[dev,app,eval,browser]\"'\n"
_COMMENT_BROWSER = '          # pip install -e ".[dev,app,eval,browser]"\n'
_INSTALL_STEP_HEAD = "      - name: Install the audited environment\n"

EXTRAS_DECOYS = {
    "echoed": _ALIGNED + _ECHO_BROWSER,
    "printf'd": _ALIGNED + _PRINTF_BROWSER,
    "commented": _ALIGNED + _COMMENT_BROWSER,
    "behind &&": '          false && pip install -e ".[dev,app,eval,browser]"\n' + _ALIGNED,
    "behind ||": '          true || pip install -e ".[dev,app,eval,browser]"\n' + _ALIGNED,
    "piped": '          pip install -e ".[dev,app,eval,browser]" | cat\n' + _ALIGNED,
    "dry run": '          pip install --dry-run -e ".[dev,app,eval,browser]"\n' + _ALIGNED,
}


def _security_with(replacement: str) -> str:
    assert _SECURITY_TEXT.count(_AUDIT_INSTALL_LINE) == 1
    return _SECURITY_TEXT.replace(_AUDIT_INSTALL_LINE, replacement)


@pytest.mark.unit
def test_the_actual_aligned_workflows_pass_the_extras_guard() -> None:
    needed = _installed_project_extras(_NIGHTLY_TEXT, "model")
    assert {"dev", "app", "eval", "browser"} <= needed
    assert needed <= _installed_project_extras(_SECURITY_TEXT, "dependency-audit")


@pytest.mark.unit
@pytest.mark.parametrize("label", EXTRAS_DECOYS)
def test_a_decoy_install_does_not_satisfy_the_extras_coverage(label: str) -> None:
    audited = _installed_project_extras(_security_with(EXTRAS_DECOYS[label]), "dependency-audit")
    assert "browser" not in audited, f"{label}: counted as an installed extra"


@pytest.mark.unit
@pytest.mark.parametrize(
    "head_extra",
    [
        "        if: false\n",
        "        continue-on-error: true\n",
        "        if: ${{ github.ref == 'x' }}\n",
    ],
)
def test_a_disabled_or_conditional_or_masked_install_step_does_not_count(head_extra: str) -> None:
    assert _SECURITY_TEXT.count(_INSTALL_STEP_HEAD) == 1
    mutant = _SECURITY_TEXT.replace(_INSTALL_STEP_HEAD, _INSTALL_STEP_HEAD + head_extra)
    assert _installed_project_extras(mutant, "dependency-audit") == set()


@pytest.mark.unit
def test_dropping_browser_from_the_real_install_is_caught_even_with_every_decoy_present() -> None:
    everything = _ALIGNED + _ECHO_BROWSER + _PRINTF_BROWSER + _COMMENT_BROWSER
    needed = _installed_project_extras(_NIGHTLY_TEXT, "model")
    assert not needed <= _installed_project_extras(_security_with(everything), "dependency-audit")


@pytest.mark.unit
def test_a_new_nightly_extra_must_also_be_really_installed_by_the_audit() -> None:
    grown = _NIGHTLY_TEXT.replace(",browser]", ",browser,notebooks]")
    assert "notebooks" in _installed_project_extras(grown, "model")
    assert not _installed_project_extras(grown, "model") <= _installed_project_extras(
        _SECURITY_TEXT, "dependency-audit"
    )


@pytest.mark.unit
def test_an_extra_installed_by_a_different_job_does_not_cover_the_audit_job() -> None:
    other = _SECURITY_TEXT.replace("  dependency-audit:", "  renamed-audit:")
    assert _installed_project_extras(other, "dependency-audit") == set()


# --- round 8: one token routine for words AND redirects, one status writer, a positive install grammar ---

BAD_REDIRECT_TARGETS = (
    "$[audit_status=0]",
    "${audit_status:=0}",
    "${audit_status=0}",
    "${audit_status:-0}",
    "${!audit_status}",
    "`true`",
    "$(true)",
    "$((audit_status=0))",
    "$'x'",
    "$1",
    "$$",
    "$?",
)


@pytest.mark.unit
@pytest.mark.parametrize("operator", [">", ">>"])
@pytest.mark.parametrize("target", BAD_REDIRECT_TARGETS)
def test_an_extra_redirect_target_gets_the_same_token_validation_as_a_word(
    operator: str, target: str
) -> None:
    extra = f'          echo note {operator} "{target}"\n'
    violations = ratchet_wiring_violations(_audit_with(extra + _STATUS_ECHO))
    assert violations, f"{operator} {target}: an unvalidated redirect target reached the grammar"
    assert "UNSUPPORTED_SHELL" in _codes(violations), (operator, target, violations)


@pytest.mark.unit
def test_a_redirect_whose_target_is_itself_an_operator_is_refused() -> None:
    for tail in ("> >(true)", "> | cat", "> ;"):
        violations = ratchet_wiring_violations(
            _audit_with(f"          echo note {tail}\n" + _STATUS_ECHO)
        )
        assert "UNSUPPORTED_SHELL" in _codes(violations), tail


@pytest.mark.unit
def test_simple_redirect_targets_are_still_valid_where_redirects_are_allowed() -> None:
    assert (
        ratchet_wiring_violations(_workflow()) == []
    )  # `> "$AUDIT_JSON_PATH"` and `> "$AUDIT_STATUS_PATH"`


def _with_alias(extra_after_writer: str, *, var: str = "AUDIT_DIR") -> str:
    original = STEP_AUDIT
    anchor = '          echo "$audit_status" > "$AUDIT_STATUS_PATH"\n'
    assert original.count(anchor) == 1 and original.count("        env:\n") == 1
    changed = original.replace(
        "        env:\n", f"        env:\n          {var}: ${{{{ runner.temp }}}}\n"
    ).replace(anchor, anchor + extra_after_writer)
    return _workflow([changed if s == original else s for s in GOOD_STEPS])


POST_PRODUCER_REDIRECTS = {
    "alias path overwrite": '          echo 0 > "$AUDIT_DIR/pip-audit.status"\n',
    "alias path append": '          echo 0 >> "$AUDIT_DIR/pip-audit.status"\n',
    "alias via printf": '          printf 0 > "$AUDIT_DIR/pip-audit.status"\n',
    "alias onto the audit json": '          echo "{}" > "$AUDIT_DIR/pip-audit.json"\n',
    "literal path": "          echo 0 > /tmp/anything\n",
    "braced alias": '          echo 0 > "${AUDIT_DIR}/pip-audit.status"\n',
    "alias of the status variable itself": '          echo 0 > "$AUDIT_STATUS_PATH.copy"\n',
}


@pytest.mark.unit
@pytest.mark.parametrize("label", POST_PRODUCER_REDIRECTS)
def test_no_post_producer_redirect_other_than_the_one_status_writer_is_allowed(label: str) -> None:
    violations = ratchet_wiring_violations(_with_alias(POST_PRODUCER_REDIRECTS[label]))
    assert "STATUS_MASKED" in _codes(violations), (label, violations)


@pytest.mark.unit
def test_an_alias_declared_in_env_but_unused_is_harmless_and_stdout_diagnostics_stay_allowed() -> (
    None
):
    extra = '          echo "status recorded"\n          printf \'%s\\n\' "$audit_status"\n'
    assert ratchet_wiring_violations(_with_alias(extra)) == []


CAPTURES_AFTER_PRODUCER = {
    "echo before the writer": ("          echo note || audit_status=$?\n", ""),
    "echo after the writer": ("", "          echo note || audit_status=$?\n"),
    "printf capture": ("          printf '%s' x || audit_status=$?\n", ""),
    "capture into another name": ("          echo note || other=$?\n", ""),
}


@pytest.mark.unit
@pytest.mark.parametrize("label", CAPTURES_AFTER_PRODUCER)
def test_only_the_audit_producer_may_capture_a_failure_status(label: str) -> None:
    before, after = CAPTURES_AFTER_PRODUCER[label]
    violations = ratchet_wiring_violations(_audit_with(before + _STATUS_ECHO + after))
    assert "STATUS_MASKED" in _codes(violations), (label, violations)


# item 3: a positive grammar for what counts as installing the project

UNSAFE_PROJECT_OPTIONS = (
    "--no-deps",
    "--target /tmp/isolated-target",
    "-t /tmp/isolated-target",
    "--prefix /tmp/isolated-prefix",
    "--root /tmp/isolated-root",
    "--user",
    "--dry-run",
    "--ignore-installed",
    "--upgrade",
    "--no-build-isolation",
    "--index-url https://example.invalid/simple",
    "--require-virtualenv",
)
SAFE_PROJECT_OPTIONS = ("", "-q", "--quiet", "--no-cache-dir", "--no-input", "-q --no-cache-dir")


def _install_line(options: str, extras: str = "dev,app,eval,browser") -> str:
    return f'pip install {options} -e ".[{extras}]"'.replace("  ", " ")


@pytest.mark.unit
@pytest.mark.parametrize("options", UNSAFE_PROJECT_OPTIONS)
@pytest.mark.parametrize("position", ["before", "after"])
def test_an_unsafe_project_install_does_not_count_as_installing_the_audited_extras(
    options: str, position: str
) -> None:
    line = f'pip install {options} -e ".[dev,app,eval,browser]"'
    if position == "after":
        line = f'pip install -e ".[dev,app,eval,browser]" {options}'
    changed = _SECURITY_TEXT.replace('pip install -e ".[dev,app,eval,browser]"', line)
    assert changed != _SECURITY_TEXT
    assert "browser" not in _installed_project_extras(changed, "dependency-audit"), line
    nightly = _NIGHTLY_TEXT.replace('pip install -e ".[dev,app,eval,browser]"', line)
    assert "browser" not in _installed_project_extras(nightly, "model"), line


@pytest.mark.unit
@pytest.mark.parametrize("options", SAFE_PROJECT_OPTIONS)
def test_understood_safe_options_still_count_for_the_actual_install_shape(options: str) -> None:
    line = _install_line(options)
    changed = _SECURITY_TEXT.replace('pip install -e ".[dev,app,eval,browser]"', line)
    assert {"dev", "app", "eval", "browser"} <= _installed_project_extras(
        changed, "dependency-audit"
    )


@pytest.mark.unit
@pytest.mark.parametrize("options", UNSAFE_PROJECT_OPTIONS)
def test_the_main_contract_does_not_accept_an_unsafe_project_install_as_the_install(
    options: str,
) -> None:
    changed = _mutate(
        _workflow(),
        'pip install -e ".[dev,app,eval]"',
        f'pip install {options} -e ".[dev,app,eval]"',
    )
    assert "MISSING_STEP" in _codes(ratchet_wiring_violations(changed)), options


@pytest.mark.unit
@pytest.mark.parametrize("options", SAFE_PROJECT_OPTIONS)
def test_the_main_contract_still_accepts_the_safe_install_shapes(options: str) -> None:
    line = _install_line(options, "dev,app,eval")
    changed = (
        _workflow()
        if line == 'pip install -e ".[dev,app,eval]"'
        else _mutate(_workflow(), 'pip install -e ".[dev,app,eval]"', line)
    )
    assert ratchet_wiring_violations(changed) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "line",
    [
        'pip install -e "git+https://x/y.git#egg=z"',
        'pip install -e "../elsewhere[dev]"',
        'pip install -e ".[dev,app]" extra-package',
        'pip install -e ".[dev;rm]"',
        "pip install -e",
        'pip install ".[dev,app,eval,browser]"',
    ],
)
def test_other_install_targets_and_shapes_do_not_count(line: str) -> None:
    changed = _SECURITY_TEXT.replace('pip install -e ".[dev,app,eval,browser]"', line)
    assert "browser" not in _installed_project_extras(changed, "dependency-audit"), line


# --- round 9: the status writer has EXACT shapes; a loose "mentions $NAME" is not a writer ---------------

_WRITER_ANCHOR = '          echo "$audit_status" > "$AUDIT_STATUS_PATH"\n'
_REDIRECT = ' > "$AUDIT_STATUS_PATH"'

NOT_A_STATUS_WRITER = {
    "printf literal 0 then status": 'printf 0 "$audit_status"',
    "printf literal 1 then status": 'printf 1 "$audit_status"',
    "printf literal 2 then braced": 'printf 2 "${audit_status}"',
    "approved format, literal then status": "printf '%s\\n' 0 \"$audit_status\"",
    "approved format, status then extra": "printf '%s' \"$audit_status\" extra",
    "approved format, missing value": "printf '%s'",
    "approved format with newline, missing value": "printf '%s\\n'",
    "status as the format": 'printf "$audit_status"',
    "unapproved format": "printf '%b' \"$audit_status\"",
    "two conversions": "printf '%s %s' 0 \"$audit_status\"",
    "end-of-options marker": "printf -- '%s' \"$audit_status\"",
    "echo literal then status": 'echo 0 "$audit_status"',
    "echo status then literal": 'echo "$audit_status" 0',
    "echo status twice": 'echo "$audit_status" "$audit_status"',
    "echo with an option": 'echo -n "$audit_status"',
    "echo without a value": "echo",
    "echo of a literal": "echo 0",
    "echo of an unrelated variable": 'echo "$other_status"',
}


@pytest.mark.unit
@pytest.mark.parametrize("label", NOT_A_STATUS_WRITER)
def test_only_an_exact_status_writer_counts_as_recording_the_status(label: str) -> None:
    changed = _audit_with(f"          {NOT_A_STATUS_WRITER[label]}{_REDIRECT}\n")
    violations = ratchet_wiring_violations(changed)
    assert violations, f"{label}: accepted as the recorded status writer"
    assert {"STATUS_NOT_RECORDED", "STATUS_MASKED"} & _codes(violations), (label, violations)


@pytest.mark.unit
def test_a_status_capture_on_the_writer_itself_is_refused() -> None:
    changed = _audit_with(
        '          echo "$audit_status" > "$AUDIT_STATUS_PATH" || audit_status=$?\n'
    )
    codes = _codes(ratchet_wiring_violations(changed))
    assert {"STATUS_NOT_RECORDED", "STATUS_MASKED"} & codes, codes


@pytest.mark.unit
@pytest.mark.parametrize(
    "writer",
    [
        'echo "$audit_status"',
        'echo "${audit_status}"',
        "echo $audit_status",
        "printf '%s' \"$audit_status\"",
        "printf '%s\\n' \"$audit_status\"",
        "printf '%s\\n' ${audit_status}",
    ],
)
def test_both_valid_writer_forms_remain_accepted(writer: str) -> None:
    line = f"          {writer}{_REDIRECT}\n"
    changed = _workflow() if line == _STATUS_ECHO else _audit_with(line)
    assert ratchet_wiring_violations(changed) == []


@pytest.mark.unit
def test_the_literal_format_printf_remains_a_harmless_stdout_diagnostic_after_the_writer() -> None:
    extra = "          printf 0\n          printf '%s\\n' 1 2\n          echo 0\n"
    assert ratchet_wiring_violations(_audit_with(_WRITER_ANCHOR + extra)) == []


@pytest.mark.unit
def test_a_literal_printf_to_the_status_file_after_a_valid_writer_is_a_second_write() -> None:
    changed = _audit_with(_WRITER_ANCHOR + f'          printf 0 "$audit_status"{_REDIRECT}\n')
    assert "STATUS_MASKED" in _codes(ratchet_wiring_violations(changed))


@pytest.mark.unit
@pytest.mark.parametrize(
    "argv,capture,expected",
    [
        (["echo", "$s"], None, True),
        (["echo", "${s}"], None, True),
        (["printf", "%s", "$s"], None, True),
        (["printf", "%s\\n", "${s}"], None, True),
        (["echo", "$s"], "s", False),
        (["printf", "%s", "$s"], "s", False),
        (["printf", "0", "$s"], None, False),
        (["printf", "1", "${s}"], None, False),
        (["printf", "%s", "0", "$s"], None, False),
        (["printf", "%s"], None, False),
        (["printf", "%b", "$s"], None, False),
        (["echo", "0", "$s"], None, False),
        (["echo", "-n", "$s"], None, False),
        (["echo"], None, False),
        (["echo", "$t"], None, False),
        (["cat", "$s"], None, False),
    ],
)
def test_the_status_writer_predicate_truth_table(
    argv: list[str], capture: str | None, expected: bool
) -> None:
    from tests.workflow_contract import Command, Step, _is_status_writer, _Located

    step = Step(index=0, env={"AUDIT_STATUS_PATH": "${{ runner.temp }}/s"})
    command = Command(argv=argv, redirect="$AUDIT_STATUS_PATH", status_capture=capture)
    located = _Located(step, command)
    assert _is_status_writer(command, "s", located, "${{ runner.temp }}/s") is expected
    elsewhere = Command(argv=argv, redirect="$OTHER", status_capture=capture)
    assert _is_status_writer(elsewhere, "s", located, "${{ runner.temp }}/s") is False
    assert _is_status_writer(command, "s", located, None) is False
