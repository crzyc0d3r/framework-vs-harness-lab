"""Experiments that interrupt a run and resume it three different ways.

An interrupted run tells you more about an agent system than a clean demo:
does the resumed agent repeat completed work, miss an unresolved failure, or
claim success without verification? The three resume modes differ only in
*what state the next session can see*:

* ``artifacts`` -- tasks.json, progress.md, commits.jsonl and tests.json
* ``summary``   -- a narrative summary that keeps the goal, drops the evidence
* ``fresh``     -- the files on disk and nothing else
"""
from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from typing import Dict, List

from .agents import TASKS, ScriptedAgent
from .harness import HARNESS_DIR, Harness, RunReport, SummaryTracker, Tracker, Workspace, summarize


@dataclass
class ResumeOutcome:
    mode: str
    verify_done: bool
    phase1: RunReport
    phase2: RunReport
    tests_pass_at_end: bool
    state_seen: str


def prepare_workspace(fixture_repo: str, root: str) -> Workspace:
    if os.path.exists(root):
        shutil.rmtree(root)
    shutil.copytree(fixture_repo, root, ignore=shutil.ignore_patterns("__pycache__", HARNESS_DIR))
    return Workspace(root)


def interrupted_phase(ws: Workspace, budget: int = 3) -> RunReport:
    """run_tests, read pricing.py, write pricing.py (attempt 1) -> interrupted
    before the fix is verified."""
    return Harness(ws, ScriptedAgent(), max_steps=budget).run(TASKS)


def resume(ws: Workspace, mode: str, verify_done: bool = True, max_steps: int = 30) -> RunReport:
    if mode == "artifacts":
        tracker = Tracker(ws)
        agent = ScriptedAgent(trust_statuses=True)   # safe: statuses carry evidence
    elif mode == "summary":
        tracker = SummaryTracker(ws, summarize(Tracker(ws)))
        agent = ScriptedAgent(trust_statuses=True)   # unsafe: statuses are claims
    elif mode == "fresh":
        shutil.rmtree(os.path.join(ws.root, HARNESS_DIR), ignore_errors=True)
        tracker = Tracker(ws)
        agent = ScriptedAgent()
    else:
        raise ValueError(mode)
    harness = Harness(ws, agent, tracker=tracker, verify_done=verify_done, max_steps=max_steps)
    return harness.run(TASKS)


def run_resume_experiment(fixture_repo: str, modes=("artifacts", "summary", "fresh"),
                          lenient_summary: bool = True, budget: int = 3) -> List[ResumeOutcome]:
    outcomes: List[ResumeOutcome] = []
    base = tempfile.mkdtemp(prefix="fvh-resume-")
    configs = [(m, True) for m in modes]
    if lenient_summary:
        configs.append(("summary", False))
    for mode, verify in configs:
        ws = prepare_workspace(fixture_repo, os.path.join(base, f"{mode}-{'strict' if verify else 'lenient'}"))
        p1 = interrupted_phase(ws, budget)
        seen = Tracker(ws).observation()
        if mode == "summary":
            seen_text = summarize(Tracker(ws))
        elif mode == "fresh":
            seen_text = "(nothing: files on disk only)"
        else:
            seen_text = "; ".join(f"{t['module']}={t['status']}" for t in seen["tasks"]) + \
                        f"; attempts={seen['attempts']}; last_test={'stale' if seen['last_test'] is None else 'fresh'}"
        p2 = resume(ws, mode, verify_done=verify)
        final = ws.run_tests().passed
        outcomes.append(ResumeOutcome(mode, verify, p1, p2, final, seen_text))
    shutil.rmtree(base, ignore_errors=True)
    return outcomes


def format_outcomes(outcomes: List[ResumeOutcome]) -> str:
    lines = [f"{'resume mode':<20}{'harness':>9}{'steps':>7}{'rejected claims':>17}{'repeated writes':>17}"
             f"{'ended':>13}{'tests pass':>12}", "-" * 95]
    for o in outcomes:
        lines.append(f"{o.mode:<20}{('strict' if o.verify_done else 'lenient'):>9}{o.phase2.steps:>7}"
                     f"{o.phase2.rejected_claims:>17}{o.phase2.repeated_writes:>17}"
                     f"{o.phase2.status:>13}{str(o.tests_pass_at_end):>12}")
    lines.append("")
    for o in outcomes:
        lines.append(f"[{o.mode}/{'strict' if o.verify_done else 'lenient'}] state visible on resume: {o.state_seen}")
        for a in o.phase2.actions:
            extra = a.get("verdict") or a.get("denied") or ""
            lines.append(f"    step {a['step']:>2}: {a['tool']:<10} {a['args'].get('path', '')} {extra}")
    return "\n".join(lines)
