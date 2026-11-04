"""Both halves together: an outer workflow owns authorization and outcomes,
and one of its steps hands an investigation to a harness, then validates
the evidence that comes back before it records anything.

    triage -> investigate (harness) -> validate_evidence -> (record | escalate)

The boundary is what makes failures diagnosable: a rejected result is either
a business rule that failed (visible in ``validate_evidence``) or the agent
losing its way inside ``investigate`` (visible in the harness report).
"""
from __future__ import annotations

import os
import shutil
import tempfile
from typing import Any, Dict, List

from .agents import TASKS, Investigator, ScriptedAgent
from .harness import HARNESS_DIR, Harness, Policy, Workspace
from .workflow import AuditLog, Graph

ALLOWED_FILES = {"pricing.py", "tax.py"}


def build_incident_graph(fixture_repo: str, audit: AuditLog, incident_log: List[Dict[str, Any]],
                         agent_budget: int = 12, delegate: bool = True) -> Graph:
    def triage(state: Dict[str, Any]) -> Dict[str, Any]:
        state["severity"] = "high" if "build" in state["incident"].lower() else "low"
        audit.record("triage", severity=state["severity"])
        return state

    def investigate(state: Dict[str, Any]) -> Dict[str, Any]:
        root = tempfile.mkdtemp(prefix="fvh-incident-")
        shutil.rmtree(root)
        shutil.copytree(fixture_repo, root, ignore=shutil.ignore_patterns("__pycache__", HARNESS_DIR))
        ws = Workspace(root)
        before = ws.snapshot()
        policy = Policy(writable_prefixes=sorted(ALLOWED_FILES), applies_to_subagents=True)
        harness = Harness(ws, ScriptedAgent(), policy=policy, max_steps=agent_budget)
        if delegate:
            # the agent asks a read-only subagent what the failing test asserts
            finding = harness.delegate(Investigator("tests/test_pricing.py"))
            state["subagent_finding"] = finding
        report = harness.run(TASKS)
        after = ws.snapshot()
        changed = sorted(p for p in after if before.get(p) != after[p] and not p.startswith(HARNESS_DIR))
        state["evidence"] = {"harness": report.summary_line(), "verified": report.verified,
                             "changed_files": changed, "tests": ws.run_tests().passed,
                             "workspace": root}
        audit.record("investigate", **{k: v for k, v in state["evidence"].items() if k != "workspace"})
        return state

    def validate_evidence(state: Dict[str, Any]) -> Dict[str, Any]:
        ev = state["evidence"]
        problems = []
        if not ev["tests"]:
            problems.append("test suite does not pass")
        if not ev["verified"]:
            problems.append("harness did not verify completion")
        outside = [p for p in ev["changed_files"] if p not in ALLOWED_FILES]
        if outside:
            problems.append(f"changed files outside the allowed set: {outside}")
        state["problems"] = problems
        audit.record("validate_evidence", problems=problems)
        return state

    def record(state: Dict[str, Any]) -> Dict[str, Any]:
        incident_log.append({"incident": state["incident"], "outcome": "resolved",
                             "changed_files": state["evidence"]["changed_files"]})
        audit.record("record", outcome="resolved")
        shutil.rmtree(state["evidence"]["workspace"], ignore_errors=True)
        return state

    def escalate(state: Dict[str, Any]) -> Dict[str, Any]:
        incident_log.append({"incident": state["incident"], "outcome": "escalated",
                             "reasons": state["problems"]})
        audit.record("escalate", reasons=state["problems"])
        shutil.rmtree(state["evidence"]["workspace"], ignore_errors=True)
        return state

    g = Graph()
    g.add_node("triage", triage).add_edge("triage", "investigate")
    g.add_node("investigate", investigate).add_edge("investigate", "validate_evidence")
    g.add_node("validate_evidence", validate_evidence)
    g.add_conditional_edge("validate_evidence", lambda s: "record" if not s["problems"] else "escalate")
    g.add_node("record", record).add_edge("record", None)
    g.add_node("escalate", escalate).add_edge("escalate", None)
    return g


def handle_incident(fixture_repo: str, incident: str, agent_budget: int = 12, delegate: bool = True):
    audit, log = AuditLog(), []
    graph = build_incident_graph(fixture_repo, audit, log, agent_budget, delegate)
    state = graph.run({"incident": incident})
    return state, audit, log
