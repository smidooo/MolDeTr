"""A deliberately narrow contract for how `security.yml` runs the dependency audit.

`ratchet_wiring_violations(text)` answers one question: does the `dependency-audit` job really
EXECUTE, in order, install -> inventory capture -> pip-audit -> ratchet, with nothing able to mask
the ratchet's exit status? It reads executable steps and the shell commands they run, not
substrings, because every cheaper check has already produced a false green here: a comment that
mentions the script, an `echo` that quotes it, `if: false`, `|| true`, a heredoc.

It is NOT a YAML parser and NOT a shell interpreter. It supports an explicit subset and FAILS
CLOSED (a violation, never a guess) on anything outside it:

YAML subset: block mappings, one-level `steps:` list of block mappings, plain / single- /
double-quoted scalars, `|` literal block scalars, `#` comments. Rejected: flow collections or
anchors in a key the contract reads, folded `>` for `run:`, duplicate keys (YAML keeps the last),
tabs, list items at the key's own indent. A step whose YAML cannot be read makes the whole job
unreadable.

Shell subset, per logical line (backslash continuations joined): `WORD...`, optionally one
`> FILE` or `>> FILE`, and, only as the line's tail, `|| NAME=$?`. Everything else is rejected: `;`,
`&&`, `|`, `&`, `<`, `<<` (heredocs), subshells, `$(...)`, backticks, `if`/`for`/`while`/`case`
and the other control keywords, `VAR=x cmd` prefixes, and any `${{ ... }}` interpolated into the
script.

Sole-invocation rule: the ratchet and inventory steps may contain exactly ONE command, and the
audit step only assignments, `pip-audit` and `echo`/`printf`. A prefix such as `exec true` or
`trap 'exit 0' EXIT` never reaches the ratchet or masks its status, and no finite deny-list of
such builtins is complete, so the contract requires the sole command instead of enumerating them.
Root `defaults` is read from the workflow's root mapping (any key spelling); a root form the
subset cannot read, an escaped quoted key or a duplicate root key is a violation.

Not covered, by design: what the scripts do once running (their own tests do that), `uses:` actions,
the other jobs, reusable workflows, matrix expansion, `needs:`, environment protection, and whether
GitHub would accept the file. Violations are `"CODE: message"` strings; the codes are the
stable part.

Stdlib only: the unit lane installs no YAML parser (see `tests/test_integrations_isolation.py`).
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass, field

RATCHET_SCRIPT = "scripts/pip_audit_ratchet.py"
INVENTORY_SCRIPT = "scripts/audit_inventory.py"
PINNED_JOB_IF = "github.event_name != 'pull_request'"

_GUARDED_MENTION = re.compile(r"pip_audit_ratchet|audit_inventory|(?<![\w-])pip-audit\s+-")
_PACKAGE_VERBS = {"install", "uninstall", "sync", "add", "remove"}


class Violation(Exception):
    """A contract failure; `str()` is `CODE: message`."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


# ---------------------------------------------------------------------------------------------
# YAML subset
# ---------------------------------------------------------------------------------------------


@dataclass
class _Entry:
    rest: str
    children: list[str]


@dataclass
class Step:
    index: int
    values: dict[str, str] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    run: str | None = None


@dataclass
class Job:
    values: dict[str, str]
    has_defaults: bool
    steps: list[Step]


_KEY = re.compile(r"""^(?P<key>[A-Za-z0-9_.-]+|'[^']*'|"[^"]*")\s*:(?:\s+(?P<rest>.*))?$""")
_BLOCK = re.compile(r"^([|>])([+-]?)(\d?)\s*(#.*)?$")
_STEP_SCALARS = ("name", "uses", "if", "continue-on-error", "shell", "working-directory")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _is_blank(line: str) -> bool:
    stripped = line.strip()
    return not stripped or stripped.startswith("#")


def _parse_mapping(lines: list[str], base: int) -> dict[str, _Entry]:
    """Block-mapping entries at exactly `base` indent, each with its more-indented children."""
    entries: dict[str, _Entry] = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        if _is_blank(line):
            i += 1
            continue
        if "\t" in line[: len(line) - len(line.lstrip())]:
            raise Violation("UNSUPPORTED_YAML", f"tab indentation: {line.strip()!r}")
        if _indent(line) != base:
            raise Violation("UNSUPPORTED_YAML", f"unexpected indentation: {line.strip()!r}")
        match = _KEY.match(line[base:])
        if match is None:
            raise Violation("UNSUPPORTED_YAML", f"cannot read mapping line {line.strip()!r}")
        key = match["key"].strip("'\"")
        if "\\" in match["key"]:
            raise Violation("UNSUPPORTED_YAML", f"escaped key spelling: {line.strip()!r}")
        j = i + 1
        while j < len(lines) and (not lines[j].strip() or _indent(lines[j]) > base):
            j += 1
        children = lines[i + 1 : j]
        while children and not children[-1].strip():
            children.pop()
        if key in entries:
            raise Violation("DUPLICATE_KEY", f"{key!r} appears twice; YAML keeps only the last")
        entries[key] = _Entry((match["rest"] or "").strip(), children)
        i = j
    return entries


def _dedent(children: list[str]) -> str:
    indents = [_indent(line) for line in children if line.strip()]
    cut = min(indents) if indents else 0
    return "\n".join(line[cut:] if line.strip() else "" for line in children)


def _quoted(rest: str, key: str) -> str:
    quote, out, i = rest[0], [], 1
    while i < len(rest):
        char = rest[i]
        if quote == '"' and char == "\\" and i + 1 < len(rest):
            out.append(rest[i + 1])
            i += 2
            continue
        if char == quote:
            if quote == "'" and rest[i + 1 : i + 2] == "'":
                out.append("'")
                i += 2
                continue
            tail = rest[i + 1 :].strip()
            if tail and not tail.startswith("#"):
                raise Violation("UNSUPPORTED_YAML", f"text after the closing quote of {key!r}")
            return "".join(out)
        out.append(char)
        i += 1
    raise Violation("UNSUPPORTED_YAML", f"unterminated or multi-line quoted scalar for {key!r}")


def _scalar(entry: _Entry, key: str, *, allow_folded: bool = False) -> str:
    """The value of a scalar entry; anything outside the supported subset is a violation."""
    rest = entry.rest
    block = _BLOCK.match(rest)
    if block:
        body = _dedent(entry.children)
        if block[1] == "|":
            return body
        if not allow_folded:
            raise Violation("UNSUPPORTED_YAML", f"folded block scalar is not supported for {key!r}")
        return " ".join(line.strip() for line in body.splitlines()).strip()
    if rest and rest[0] in "&*!%@`[{|>":
        raise Violation("UNSUPPORTED_YAML", f"{key!r} uses an anchor, tag or flow value: {rest!r}")
    if rest[:1] in ("'", '"'):
        return _quoted(rest, key)
    value = re.split(r"\s#", rest, maxsplit=1)[0].strip()
    extra = [c.strip() for c in entry.children if not _is_blank(c)]
    return " ".join([value, *extra]).strip()


def _split_lines(text: str) -> list[str]:
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _root_findings(workflow: str) -> list[str]:
    """The workflow root must be a readable mapping: root `defaults` changes every `run:` shell."""
    root = _parse_mapping(_split_lines(workflow), 0)
    if "defaults" in root:
        return ["SHELL_OVERRIDE: root `defaults:` can change the shell that interprets `run:`"]
    return []


def _job_lines(text: str, job_id: str) -> list[str]:
    lines = _split_lines(text)
    jobs_at = next((i for i, ln in enumerate(lines) if re.match(r"^jobs:\s*(#.*)?$", ln)), None)
    header = re.compile(rf"^  {re.escape(job_id)}:\s*(#.*)?$")
    start = None
    if jobs_at is not None:
        start = next((i + 1 for i in range(jobs_at, len(lines)) if header.match(lines[i])), None)
    if start is None:
        raise Violation("NO_JOB", f"job {job_id!r} not found under a top-level 'jobs:'")
    for end in range(start, len(lines)):
        if not _is_blank(lines[end]) and _indent(lines[end]) <= 2:
            return lines[start:end]
    return lines[start:]


def _split_steps(children: list[str]) -> list[tuple[int, list[str]]]:
    """(mapping base indent, lines) per `- ` list item, the dash replaced by spaces."""
    items: list[tuple[int, list[str]]] = []
    item_indent: int | None = None
    for line in children:
        if _is_blank(line):
            if items:
                items[-1][1].append(line)
            continue
        indent = _indent(line)
        item_indent = indent if item_indent is None else item_indent
        if indent != item_indent:
            if not items:
                raise Violation("UNSUPPORTED_YAML", "steps content before the first list item")
            items[-1][1].append(line)
            continue
        match = re.match(r"^-(\s+)(\S.*)$", line[indent:])
        if match is None:
            raise Violation("UNSUPPORTED_YAML", f"expected a '- key: value' step: {line.strip()!r}")
        base = indent + 1 + len(match[1])
        items.append((base, [" " * base + match[2]]))
    return items


def _build_step(index: int, entries: dict[str, _Entry]) -> Step:
    step = Step(index)
    for key in _STEP_SCALARS:
        if key in entries:
            step.values[key] = _scalar(entries[key], key, allow_folded=key == "if")
    if "run" in entries:
        step.run = _scalar(entries["run"], "run")
    env = entries.get("env")
    if env is not None:
        if env.rest:
            raise Violation("UNSUPPORTED_YAML", "env must be a block mapping")
        base = next((_indent(c) for c in env.children if not _is_blank(c)), 0)
        step.env = {k: _scalar(e, k) for k, e in _parse_mapping(env.children, base).items()}
    return step


def parse_job(text: str, job_id: str) -> Job:
    """The job's `if`, `continue-on-error`, `defaults` flag and steps; violations on surprise."""
    body = _job_lines(text, job_id)
    base = next((_indent(line) for line in body if not _is_blank(line)), None)
    if base is None:
        raise Violation("NO_JOB", f"job {job_id!r} is empty")
    entries = _parse_mapping(body, base)
    if "steps" not in entries:
        raise Violation("NO_JOB", f"job {job_id!r} has no steps")
    values: dict[str, str] = {
        key: _scalar(entries[key], key, allow_folded=key == "if")
        for key in ("if", "continue-on-error")
        if key in entries
    }
    steps = [
        _build_step(i, _parse_mapping(lines, step_base))
        for i, (step_base, lines) in enumerate(_split_steps(entries["steps"].children))
    ]
    return Job(values, "defaults" in entries, steps)


# ---------------------------------------------------------------------------------------------
# Shell subset
# ---------------------------------------------------------------------------------------------


@dataclass
class Command:
    argv: list[str]
    redirect: str | None = None
    status_capture: str | None = None


_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_STATUS_CAPTURE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=\$\?$")
_CONTROL_WORDS = {
    "if", "then", "else", "elif", "fi", "for", "while", "until", "do", "done", "case", "esac",
    "select", "function", "!", "{", "}", "[[", "time", "coproc",
}  # fmt: skip
_OPERATOR_CHARS = set(";&|<>()")
_SHELL_CONTROL = {"exec", "trap"}


def _tokens(line: str) -> list[str]:
    lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        return list(lexer)
    except ValueError as exc:
        raise Violation("UNSUPPORTED_SHELL", f"cannot tokenise {line.strip()!r}: {exc}") from exc


def _is_operator(token: str) -> bool:
    return bool(token) and all(char in _OPERATOR_CHARS for char in token)


_SIMPLE_REFERENCE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\{[A-Za-z_][A-Za-z0-9_]*\}")


def _check_dollars(token: str, line: str) -> None:
    """Every ``$`` in a managed word must start a plain ``$NAME`` or ``${NAME}`` reference.

    Anything else can assign or run code while still looking like text: ``$[x=0]`` and ``$((x=0))``
    (arithmetic), ``${x:=0}`` / ``${x=0}`` (assigning defaults), ``${!x}``, ``$1``, ``$@``, ``$$``,
    ``$?`` and ``$'..'``. The one place ``$?`` is allowed is the explicit ``|| NAME=$?`` capture,
    which is consumed before words are checked. A literal ``$`` is refused too: the grammar is
    deliberately smaller than Bash, and refusing is cheaper than proving a corner harmless.
    """
    for match in re.finditer(r"\$", token):
        if not _SIMPLE_REFERENCE.match(token, match.end()):
            raise Violation("UNSUPPORTED_SHELL", f"unsupported dollar expansion in {line!r}")


def _check_word(token: str, line: str) -> None:
    """The single validation for every word the managed grammar accepts, redirect targets included."""
    if "`" in token or "$(" in token:
        raise Violation("UNSUPPORTED_SHELL", f"command substitution in {line!r}")
    _check_dollars(token, line)


def _command(tokens: list[str], line: str) -> Command:
    if "$'" in line or '$"' in line:  # the lexer strips the quotes and would read $'x' as $x
        raise Violation("UNSUPPORTED_SHELL", f"ANSI-C or locale quoting in {line!r}")
    words: list[str] = []
    redirect = capture = None
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if not _is_operator(token):
            _check_word(token, line)
            words.append(token)
            i += 1
        elif token in (">", ">>") and redirect is None and i + 1 < len(tokens):
            redirect = tokens[i + 1]
            if _is_operator(redirect):
                raise Violation("UNSUPPORTED_SHELL", f"redirect target is an operator in {line!r}")
            _check_word(redirect, line)  # the SAME routine as an ordinary word
            i += 2
        elif token == "||" and i + 2 == len(tokens) and _STATUS_CAPTURE.match(tokens[i + 1]):
            capture = _STATUS_CAPTURE.match(tokens[i + 1])[1]  # type: ignore[index]
            i += 2
        else:
            raise Violation(
                "UNSUPPORTED_SHELL", f"unsupported shell operator {token!r} in {line!r}"
            )
    if not words or words[0] in _CONTROL_WORDS:
        raise Violation("UNSUPPORTED_SHELL", f"control flow or empty command in {line!r}")
    if _ASSIGNMENT.match(words[0]) and len(words) > 1:
        raise Violation("UNSUPPORTED_SHELL", f"environment-prefixed command in {line!r}")
    return Command(words, redirect, capture)


def parse_script(script: str) -> list[Command]:
    """The commands a `run:` script executes, or a violation if it leaves the supported subset."""
    if "${{" in script:
        raise Violation("UNSUPPORTED_SHELL", "a GitHub expression is interpolated into a script")
    commands = []
    for line in re.sub(r"\\\n", " ", script).split("\n"):
        tokens = _tokens(line)
        if tokens:
            commands.append(_command(tokens, line.strip()))
    return commands


# ---------------------------------------------------------------------------------------------
# The contract
# ---------------------------------------------------------------------------------------------


@dataclass
class _Located:
    step: Step
    command: Command


def _python_runs(argv: list[str], script: str) -> bool:
    return bool(re.fullmatch(r"python3?(\.\d+)?", argv[0])) and len(argv) > 1 and argv[1] == script


_SAFE_INSTALL_OPTIONS = frozenset({"-q", "--quiet", "--no-input", "--no-cache-dir"})
_PROJECT_TARGET = re.compile(r"\.\[([A-Za-z0-9_,.-]+)\]")


def project_install_extras(argv: list[str]) -> set[str] | None:
    """Extras of ``[python -m] pip install [safe options] -e ".[extras]"``; ``None`` for anything else.

    A POSITIVE grammar: the only words besides ``-e TARGET`` are the options in
    ``_SAFE_INSTALL_OPTIONS`` and the target is the project itself (``.`` or ``.[a,b]``). Unknown
    options, ``--no-deps``, ``--target``/``--prefix``/``--root``/``--user``, ``--dry-run``, extra
    packages, other targets and the non-editable form all return ``None``, so they are never taken
    for installing the audited environment.
    """
    words = list(argv)
    if words[:3] in (["python", "-m", "pip"], ["python3", "-m", "pip"]):
        words = words[3:]
    elif words[:1] in (["pip"], ["pip3"]):
        words = words[1:]
    else:
        return None
    if words[:1] != ["install"]:
        return None
    core = [w for w in words[1:] if w not in _SAFE_INSTALL_OPTIONS]
    if len(core) != 2 or core[0] != "-e":
        return None
    if core[1] == ".":
        return set()
    match = _PROJECT_TARGET.fullmatch(core[1])
    return set(match.group(1).split(",")) if match else None


def _is_package_command(argv: list[str]) -> bool:
    manager = argv[0] in ("pip", "pip3", "uv") or (
        bool(re.fullmatch(r"python3?(\.\d+)?", argv[0])) and argv[1:3] == ["-m", "pip"]
    )
    return manager and any(arg in _PACKAGE_VERBS for arg in argv[1:])


def _norm(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1].strip()
    if text.startswith("${{") and text.endswith("}}"):
        text = text[3:-2].strip()
    return " ".join(text.split())


def _var_name(token: str | None) -> str | None:
    match = re.fullmatch(r"\$(?:\{(\w+)\}|(\w+))", token or "")
    return (match[1] or match[2]) if match else None


def _env_of(step: Step, token: str | None) -> str | None:
    name = _var_name(token)
    return step.env.get(name) if name else None


def _flag_value(args: list[str], flag: str) -> str | None:
    for i, arg in enumerate(args):
        if arg == flag:
            return args[i + 1] if i + 1 < len(args) else None
        if arg.startswith(flag + "="):
            return arg.split("=", 1)[1]
    return None


def _scripts(job: Job, out: list[str]) -> dict[int, list[Command]]:
    scripts: dict[int, list[Command]] = {}
    for step in job.steps:
        if step.run is None:
            continue
        try:
            scripts[step.index] = parse_script(step.run)
        except Violation as exc:
            if "expression" in str(exc) or _GUARDED_MENTION.search(step.run):
                out.append(str(exc))
    return scripts


def _find(
    job: Job, scripts: dict[int, list[Command]], predicate: Callable[[list[str]], bool]
) -> _Located | None:
    for step in job.steps:
        for command in scripts.get(step.index, []):
            if predicate(command.argv):
                return _Located(step, command)
    return None


def _job_findings(job: Job) -> list[str]:
    out = []
    if job.has_defaults:
        out.append("SHELL_OVERRIDE: `defaults:` can change the shell that interprets `run:`")
    if _norm(job.values.get("if", "")) != PINNED_JOB_IF:
        out.append(f"JOB_CONDITION: the job `if` must be exactly {PINNED_JOB_IF!r}")
    if _norm(job.values.get("continue-on-error", "false")).lower() != "false":
        out.append("CONTINUE_ON_ERROR: the job tolerates its own failure")
    for step in job.steps:
        if _norm(step.values.get("continue-on-error", "false")).lower() != "false":
            out.append(f"CONTINUE_ON_ERROR: step {step.index} tolerates its own failure")
        for key in ("shell", "working-directory"):
            if key in step.values:
                out.append(f"SHELL_OVERRIDE: step {step.index} sets {key!r}")
    return out


def _condition_findings(job: Job, last_index: int) -> list[str]:
    return [
        f"STEP_CONDITION: step {s.index} is conditional ({s.values['if']!r}) but must always run"
        for s in job.steps
        if s.index <= last_index and _norm(s.values.get("if", "success()")) != "success()"
    ]


def _check(workflow: str, job_id: str) -> list[str]:
    out = _root_findings(workflow)
    job = parse_job(workflow, job_id)
    out += _job_findings(job)
    scripts = _scripts(job, out)
    found = {
        "install": _find(
            job,
            scripts,
            lambda a: project_install_extras(a) is not None,
        ),
        "inventory": _find(job, scripts, lambda a: _python_runs(a, INVENTORY_SCRIPT)),
        "audit": _find(job, scripts, lambda a: a[0] == "pip-audit"),
        "ratchet": _find(job, scripts, lambda a: _python_runs(a, RATCHET_SCRIPT)),
    }
    missing = [name for name, hit in found.items() if hit is None]
    out += [f"MISSING_STEP: no executing {name} command in job {job_id!r}" for name in missing]
    if missing:
        return out
    out += _wiring_findings(job, scripts, {k: v for k, v in found.items() if v})
    return out


def _wiring_findings(
    job: Job, scripts: dict[int, list[Command]], found: dict[str, _Located]
) -> list[str]:
    inventory, audit, ratchet = found["inventory"], found["audit"], found["ratchet"]
    out = []
    order = [found[k].step.index for k in ("install", "inventory", "audit", "ratchet")]
    if order != sorted(set(order)):
        out.append(
            "ORDER: need install < inventory capture < pip-audit < ratchet, in separate steps"
        )
    out += _condition_findings(job, ratchet.step.index)
    for step in job.steps:
        in_window = inventory.step.index < step.index <= ratchet.step.index
        for command in scripts.get(step.index, []):
            if command.argv[0] == "exit" and step.index <= ratchet.step.index:
                out.append(f"EXIT_IN_STEP: step {step.index} can exit early")
            if command.argv[0] in _SHELL_CONTROL and step.index <= ratchet.step.index:
                out.append(f"SHELL_CONTROL_IN_STEP: step {step.index} uses {command.argv[0]!r}")
            if in_window and _is_package_command(command.argv):
                out.append(f"ENV_DRIFT: step {step.index} changes packages after the inventory")
    out += _ratchet_findings(scripts, inventory, audit, ratchet)
    out += _inventory_findings(inventory, scripts)
    out += _audit_findings(scripts, audit, ratchet)
    out += _window_findings(job, scripts, found)
    return out


_WINDOW_COMMANDS = ("echo", "printf")


def _window_findings(
    job: Job, scripts: dict[int, list[Command]], found: dict[str, _Located]
) -> list[str]:
    """Between install and ratchet, any step other than the four analysed ones must be provably inert.

    A script the supported grammar cannot read used to be dropped silently, so ``if true; then pip
    install x; fi`` between the inventory and the audit changed the audited environment unseen.
    Inside this window an unreadable script, an action, or any command but a bare echo/printf fails.
    """
    analysed = {found[k].step.index for k in ("install", "inventory", "audit", "ratchet")}
    lo, hi = found["install"].step.index, found["ratchet"].step.index
    out = []
    for step in job.steps:
        if not lo < step.index < hi or step.index in analysed:
            continue
        if "uses" in step.values:
            out.append(
                f"PROTECTED_WINDOW: step {step.index} runs an action between install and ratchet"
            )
        if step.run is None:
            continue
        if step.index not in scripts:
            out.append(
                f"PROTECTED_WINDOW: step {step.index} runs a script outside the supported grammar "
                "between install and ratchet"
            )
            continue
        for command in scripts[step.index]:
            if command.argv[0] not in _WINDOW_COMMANDS or command.redirect is not None:
                out.append(
                    f"PROTECTED_WINDOW: step {step.index} runs {command.argv[0]!r} between install "
                    "and ratchet"
                )
    return out


def _ratchet_findings(
    scripts: dict[int, list[Command]], inventory: _Located, audit: _Located, ratchet: _Located
) -> list[str]:
    out, cmd, step = [], ratchet.command, ratchet.step
    args = cmd.argv[2:]
    if cmd.redirect is not None or cmd.status_capture is not None:
        out.append("RATCHET_REDIRECTED: the ratchet's output or exit status is redirected")
    if len(scripts[step.index]) != 1:
        out.append("RATCHET_NOT_SOLE: the ratchet must be the only command in its step")
    if scripts[step.index][-1] is not cmd:
        out.append("NOT_FINAL_COMMAND: a later command in the step would mask the ratchet's status")
    positional = args[0] if args and not args[0].startswith("-") else None
    flags = {f: _flag_value(args, f) for f in ("--inventory", "--audit-status-file")}
    for flag, value in flags.items():
        if value is None:
            out.append(f"MISSING_ARG: the ratchet is not given {flag}")
    status_flag = flags["--audit-status-file"]
    if status_flag is not None and _env_of(step, status_flag) is None:
        out.append(f"ENV_MISMATCH: the status path ({status_flag!r}) is not bound in the step env")
    expected = {
        "audit JSON": (positional, audit.command.redirect, audit.step),
        "inventory": (flags["--inventory"], _arg(inventory.command), inventory.step),
    }
    for label, (token, writer_token, writer_step) in expected.items():
        if token is not None or label == "audit JSON":
            out += _bound(label, step, token, writer_step, writer_token)
    return out


def _arg(command: Command) -> str | None:
    return command.argv[2] if len(command.argv) == 3 else None


def _bound(
    label: str, reader: Step, token: str | None, writer: Step, written: str | None
) -> list[str]:
    """The reader's path variable must be bound and equal to the one the writer used."""
    read_value, write_value = _env_of(reader, token), _env_of(writer, written)
    if read_value is None or write_value is None or read_value != write_value:
        return [f"ENV_MISMATCH: the {label} path ({token!r}) is not the file its writer wrote"]
    return []


def _inventory_findings(inventory: _Located, scripts: dict[int, list[Command]]) -> list[str]:
    cmd = inventory.command
    if len(scripts[inventory.step.index]) != 1:
        return ["INVENTORY_NOT_SOLE: the inventory capture must be the only command in its step"]
    if len(cmd.argv) != 3 or cmd.redirect is not None or cmd.status_capture is not None:
        return ['ENV_MISMATCH: audit_inventory.py must be run as `python <script> "$PATH_VAR"`']
    return []


def _audit_findings(
    scripts: dict[int, list[Command]], audit: _Located, ratchet: _Located
) -> list[str]:
    argv, out = audit.command.argv, []
    service = _flag_value(argv, "--vulnerability-service")
    fmt = _flag_value(argv, "--format")
    if service != "osv" or "--skip-editable" not in argv or fmt != "json" or "--strict" in argv:
        out.append(
            "PIP_AUDIT_FLAGS: need --vulnerability-service osv, --skip-editable, --format json"
        )
    if audit.command.redirect is None:
        out.append("PIP_AUDIT_FLAGS: pip-audit's JSON is not redirected to a file")
    out += _status_findings(scripts[audit.step.index], audit, ratchet)
    for command in scripts[audit.step.index]:
        if not _audit_step_command(command.argv):
            out.append(
                f"AUDIT_STEP_COMMAND: unsupported command {command.argv[0]!r} in the audit step"
            )
    return out


def _audit_step_command(argv: list[str]) -> bool:
    """Only what the audit step needs: `NAME=value`, `pip-audit`, and `echo`/`printf`."""
    return (argv[0] in ("pip-audit", "echo", "printf") and not _mutates_variable(argv)) or (
        len(argv) == 1 and bool(_ASSIGNMENT.match(argv[0]))
    )


def _status_findings(commands: list[Command], audit: _Located, ratchet: _Located) -> list[str]:
    name = audit.command.status_capture
    ratchet_arg = _flag_value(ratchet.command.argv[2:], "--audit-status-file")
    wanted = _env_of(ratchet.step, ratchet_arg)
    at = commands.index(audit.command)
    initialised = name is not None and any(c.argv == [f"{name}=0"] for c in commands[:at])
    written = name is not None and any(
        _is_status_writer(c, name, audit, wanted) for c in commands[at + 1 :]
    )
    if name is None or not initialised or not written:
        return [
            "STATUS_NOT_RECORDED: pip-audit's exit status must be initialised, captured with "
            "`|| NAME=$?` and written to the file the ratchet reads"
        ]
    return _masking_findings(commands[at + 1 :], name, audit, wanted)


_SAFE_PRINTF_FORMATS = ("%s", "%s\\n")


def _mutates_variable(argv: list[str]) -> bool:
    """True for any ``printf`` that is not provably inert.

    Allowed: a format of exactly ``%s`` or ``%s\\n``, or a pure literal with no ``%``, no ``$``, no
    backtick and no leading ``-``. Everything else is refused, because ``%n`` writes a shell variable
    and a leading ``-`` is an option (``-v``) or the end-of-options marker, and a dynamic format cannot
    be read statically. This is an allowlist on purpose: a denylist of conversions keeps growing.
    """
    if argv[0] != "printf":
        return False
    if len(argv) < 2:
        return True
    fmt = argv[1]
    if fmt in _SAFE_PRINTF_FORMATS:
        return False
    return not (
        "%" not in fmt
        and "$" not in fmt
        and "`" not in fmt
        and not fmt.startswith("-")
        and fmt != ""
    )


def _is_status_writer(command: Command, name: str, audit: _Located, wanted: str | None) -> bool:
    """EXACTLY ``echo VALUE`` or ``printf FORMAT VALUE``, redirected to the file the ratchet reads.

    ``VALUE`` is the single word ``$NAME`` or ``${NAME}``; ``FORMAT`` is one of the approved inert
    formats (``%s`` or ``%s\\n``). No other words, no options, no status capture. Merely mentioning
    ``$NAME`` is not enough: ``printf 0 "$NAME"`` prints a constant, and a constant ``0`` or ``1``
    would record a completed audit whatever pip-audit exited with. The same predicate recognises the
    recorded write and polices the post-producer rules, so the two can never disagree.
    """
    if wanted is None or command.status_capture is not None:
        return False
    if _env_of(audit.step, command.redirect) != wanted:
        return False
    refs = (f"${name}", f"${{{name}}}")
    argv = command.argv
    if argv[0] == "echo":
        return len(argv) == 2 and argv[1] in refs
    if argv[0] == "printf":
        return len(argv) == 3 and argv[1] in _SAFE_PRINTF_FORMATS and argv[2] in refs
    return False


def _masking_findings(
    later: list[Command], name: str, audit: _Located, wanted: str | None
) -> list[str]:
    """After pip-audit, nothing may reset the captured status or touch the files that carry it."""
    out = []
    writer = [c for c in later if _is_status_writer(c, name, audit, wanted)]
    stray = [c for c in later if c.redirect is not None and c not in writer]
    if stray:
        out.append(
            "STATUS_MASKED: after pip-audit the only allowed redirect is the one status writer; "
            f"found {[(c.argv[0], c.redirect) for c in stray]}. An aliased or extra output can "
            "overwrite the recorded exit status or the audit JSON"
        )
    if any(c.status_capture is not None for c in later):
        out.append(
            "STATUS_MASKED: `|| NAME=$?` is allowed on pip-audit only; on a later command it "
            "replaces the producer's exit status with that command's"
        )
    if any(_mutates_variable(c.argv) for c in later):
        out.append(
            "STATUS_MASKED: a printf that is not an inert literal (%n, -v, a dynamic or unknown format) "
            "can rewrite the captured exit status without touching the status file"
        )
    if any(len(c.argv) == 1 and c.argv[0].startswith(f"{name}=") for c in later):
        out.append(
            f"STATUS_MASKED: {name} is reassigned after pip-audit, hiding its real exit status"
        )
    json_env = _env_of(audit.step, audit.command.redirect)
    writes = writer  # the exact predicate, not "anything redirected to the status path"
    if len(writes) != 1:
        out.append(
            f"STATUS_MASKED: the status file is written {len(writes)} times after pip-audit; "
            "exactly one recorded write is allowed, a second can overwrite the real result"
        )
    if any(c.redirect is not None and _env_of(audit.step, c.redirect) == json_env for c in later):
        out.append("STATUS_MASKED: pip-audit's JSON output is overwritten after the audit")
    return out


def ratchet_wiring_violations(workflow: str, job_id: str = "dependency-audit") -> list[str]:
    """Contract violations (empty list = the ratchet provably runs and cannot be masked)."""
    try:
        return _check(workflow, job_id)
    except Violation as violation:
        return [str(violation)]


def pip_audit_invocations(workflow: str, job_id: str = "dependency-audit") -> list[list[str]]:
    """argv of every `pip-audit` command the job executes (comments and echoes do not count)."""
    try:
        job = parse_job(workflow, job_id)
    except Violation:
        return []
    calls: list[list[str]] = []
    for step in job.steps:
        try:
            commands = parse_script(step.run) if step.run is not None else []
        except Violation:
            continue
        calls += [c.argv for c in commands if c.argv[0] == "pip-audit"]
    return calls
