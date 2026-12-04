"""Evaluate real heartbeat predicates across events, branches and outcome states."""

from __future__ import annotations

import ast
import itertools
import re
from pathlib import Path

import pytest

from tests.test_workflow_freshness import _heartbeat_step_blocks, _job_blocks

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github/workflows"
STATUS_FUNCTIONS = {"success", "failure", "cancelled", "always"}


def _field(block: str, key: str, indent: int) -> str | None:
    lines = block.splitlines()
    prefix = " " * indent + key + ":"
    for i, line in enumerate(lines):
        if line.startswith(prefix):
            value = line[len(prefix) :].split("#", 1)[0].strip()
            if value not in {">-", ">", "|", "|-"}:
                return value
            chunks = []
            for following in lines[i + 1 :]:
                if following.strip() and len(following) - len(following.lstrip()) <= indent:
                    break
                chunks.append(following.split("#", 1)[0].strip())
            return " ".join(chunks)
    return None


def _evaluate_node(node: ast.AST, values: dict) -> bool | str:
    if isinstance(node, ast.Constant) and isinstance(node.value, (bool, str)):
        return node.value
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.BoolOp):
        operands = [_evaluate_node(value, values) for value in node.values]
        return all(operands) if isinstance(node.op, ast.And) else any(operands)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _evaluate_node(node.operand, values)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left, right = _evaluate_node(node.left, values), _evaluate_node(node.comparators[0], values)
        if isinstance(node.ops[0], ast.Eq):
            return left == right
        if isinstance(node.ops[0], ast.NotEq):
            return left != right
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.args:
        assert node.func.id in STATUS_FUNCTIONS and not node.keywords
        return values[node.func.id]
    raise ValueError(f"unsupported condition syntax: {ast.dump(node)}")


def _condition(expression: str | None, ref: str, event: str, status: str) -> bool:
    expression = (expression or "true").removeprefix("${{").removesuffix("}}").strip()
    expression = expression.replace("github.ref", "ref").replace("github.event_name", "event")
    expression = expression.replace("&&", " and ").replace("||", " or ")
    expression = re.sub(r"!(?!=)", " not ", expression).strip()
    tree = ast.parse(expression, mode="eval")
    values = dict(
        ref=ref,
        event=event,
        success=status == "success",
        failure=status == "failure",
        cancelled=status == "cancelled",
        always=True,
        true=True,
        false=False,
    )
    explicit = any(isinstance(n, ast.Call) for n in ast.walk(tree))
    return bool(_evaluate_node(tree.body, values)) and (explicit or status == "success")


def _policy_problems(text: str) -> list[str]:
    problems = []
    trigger_block = re.split(r"^\S", text.split("\non:", 1)[1], maxsplit=1, flags=re.MULTILINE)[0]
    triggers = set(re.findall(r"^  ([\w_]+):", trigger_block, re.MULTILINE))
    jobs = dict(_job_blocks(text))
    for name, job in jobs.items():
        steps = _heartbeat_step_blocks(job)
        if not steps:
            continue
        if {"codeql", "dependency-audit"} <= jobs.keys():
            needs = _field(job, "needs", 4) or ""
            if set(re.findall(r"[\w-]+", needs)) != {"codeql", "dependency-audit"}:
                problems.append("security heartbeat must depend on both audited jobs")
        for ref, event, status in itertools.product(
            ("refs/heads/main", "refs/heads/probe"),
            ("schedule", "workflow_dispatch", "push", "pull_request", "release"),
            ("success", "failure", "cancelled"),
        ):
            want = (
                ref == "refs/heads/main"
                and event in {"schedule", "workflow_dispatch"}
                and status == "success"
            )
            for step in steps:
                actual = event in triggers and _condition(_field(job, "if", 4), ref, event, status)
                actual = actual and _condition(_field(step, "if", 8), ref, event, status)
                if actual != want:
                    problems.append(
                        f"{name}: {ref}/{event}/{status} pings={actual}, expected={want}"
                    )
    return problems


@pytest.mark.unit
@pytest.mark.parametrize("name", ["nightly.yml", "integrations.yml", "security.yml"])
def test_heartbeats_only_report_successful_main_runs(name: str) -> None:
    assert not _policy_problems((WORKFLOWS / name).read_text(encoding="utf-8"))


@pytest.mark.unit
@pytest.mark.parametrize(
    "expression",
    [
        "always()",
        "success() || true",
        "github.ref == 'refs/heads/main' || true",
        "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'",
        "github.ref == 'refs/heads/main' && (github.event_name != 'pull_request')",
        "success() || failure() || cancelled()",
    ],
)
@pytest.mark.parametrize("folded", [False, True])
def test_seeded_unsafe_heartbeat_conditions_are_rejected(expression: str, folded: bool) -> None:
    text = (WORKFLOWS / "security.yml").read_text(encoding="utf-8")
    start = text.index("  freshness-ping:")
    prefix, job = text[:start], text[start:]
    replacement = "    if: >-\n      " + expression if folded else "    if: " + expression
    job = re.sub(r"^    if:.*(?:\n      [^\n]+)*", replacement, job, count=1, flags=re.MULTILINE)
    assert _policy_problems(prefix + job)


@pytest.mark.unit
def test_named_heartbeat_without_dependencies_is_rejected() -> None:
    text = (WORKFLOWS / "security.yml").read_text(encoding="utf-8")
    start = text.index("  freshness-ping:")
    prefix, job = text[:start], text[start:]
    job = job.replace("    needs: [codeql, dependency-audit]\n", "")
    job = job.replace(
        "      - uses: ./.github/actions/heartbeat-ping",
        "      - name: Ping\n        uses: ./.github/actions/heartbeat-ping",
    )
    assert "security heartbeat must depend on both audited jobs" in _policy_problems(prefix + job)


@pytest.mark.unit
def test_renamed_security_heartbeat_cannot_hide_missing_dependencies() -> None:
    text = (WORKFLOWS / "security.yml").read_text(encoding="utf-8")
    start = text.index("  freshness-ping:")
    prefix, job = text[:start], text[start:]
    job = job.replace("  freshness-ping:", "  renamed-heartbeat:")
    job = job.replace("    needs: [codeql, dependency-audit]\n", "")
    job = job.replace(
        "      - uses: ./.github/actions/heartbeat-ping",
        "      - name: Ping\n        uses: ./.github/actions/heartbeat-ping",
    )
    assert "security heartbeat must depend on both audited jobs" in _policy_problems(prefix + job)


@pytest.mark.unit
def test_security_reports_cancellation_and_failure() -> None:
    text = (WORKFLOWS / "security.yml").read_text(encoding="utf-8")
    job = dict(_job_blocks(text))["report-failure"]
    for event, status in itertools.product(
        ("schedule", "workflow_dispatch", "push", "pull_request"),
        ("success", "failure", "cancelled"),
    ):
        want = event != "pull_request" and status in {"failure", "cancelled"}
        assert _condition(_field(job, "if", 4), "refs/heads/main", event, status) == want
