"""CLI: ``python -m fvh workflow | harness | interrupt | compose``."""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import tempfile

from .agents import TASKS, ScriptedAgent
from .composition import handle_incident
from .experiments import format_outcomes, run_resume_experiment
from .harness import HARNESS_DIR, Harness, Tracker, Workspace
from .workflow import AuditLog, Ledger, load_purchase_orders, process_invoice

FIXTURES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures")


def cmd_workflow(a: argparse.Namespace) -> int:
    po_path = os.path.join(a.fixtures, "purchase_orders.json")
    ledger = Ledger()
    paths = sorted(glob.glob(os.path.join(a.fixtures, "invoices", "*.txt")))
    paths.append(paths[0])  # the same clean invoice a second time: its PO is now closed
    first_pos = None
    for n, path in enumerate(paths):
        # every invoice sees fresh purchase orders, except the repeat at the
        # end, which reuses the orders the first invoice already consumed
        pos = load_purchase_orders(po_path) if n < len(paths) - 1 else first_pos
        first_pos = first_pos or pos
        audit = AuditLog()
        with open(path, encoding="utf-8") as f:
            decision = process_invoice(f.read(), pos, ledger, audit, auto_approve_limit=a.limit)
        label = os.path.basename(path) + (" (again)" if n == len(paths) - 1 else "")
        print(f"{label:<24} -> {decision.outcome:<10} "
              f"{'; '.join(decision.reasons) if decision.reasons else '(all checks passed)'}")
        if a.verbose:
            print("    " + audit.dump().replace("\n", "\n    "))
    print(f"\nledger: {len(ledger.records)} record(s) submitted: {json.dumps(ledger.records)}")
    return 0


def cmd_harness(a: argparse.Namespace) -> int:
    root = tempfile.mkdtemp(prefix="fvh-harness-")
    shutil.rmtree(root)
    shutil.copytree(os.path.join(a.fixtures, "repo"), root, ignore=shutil.ignore_patterns("__pycache__"))
    ws = Workspace(root)
    report = Harness(ws, ScriptedAgent(), max_steps=a.max_steps, verify_done=not a.lenient).run(TASKS)
    for act in report.actions:
        extra = act.get("verdict") or act.get("denied") or ""
        print(f"step {act['step']:>2}: {act['tool']:<10} {act['args'].get('path', '')} {extra}")
    print(report.summary_line())
    print("\nartifacts the next session would read:")
    for name in ("tasks.json", "progress.md", "commits.jsonl", "tests.json"):
        p = os.path.join(root, HARNESS_DIR, name)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                body = f.read()
            print(f"--- {name} ({len(body)} chars)")
            print(body if name != "tests.json" else body[:300] + ("..." if len(body) > 300 else ""))
    if not a.keep:
        shutil.rmtree(root, ignore_errors=True)
    else:
        print(f"workspace kept at {root}")
    return 0


def cmd_interrupt(a: argparse.Namespace) -> int:
    outcomes = run_resume_experiment(os.path.join(a.fixtures, "repo"), budget=a.budget)
    print(f"phase 1 for every mode: interrupted after {a.budget} steps "
          f"(run_tests, read pricing.py, write pricing.py attempt 1 -- unverified)\n")
    print(format_outcomes(outcomes))
    return 0


def cmd_compose(a: argparse.Namespace) -> int:
    state, audit, log = handle_incident(os.path.join(a.fixtures, "repo"), a.incident,
                                        agent_budget=a.budget, delegate=not a.no_delegate)
    print(audit.dump())
    print("\nincident log:", json.dumps(log, indent=1))
    if "subagent_finding" in state:
        print("\nsubagent:", state["subagent_finding"])
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="fvh")
    p.add_argument("--fixtures", default=FIXTURES)
    sub = p.add_subparsers(dest="cmd")
    w = sub.add_parser("workflow", help="explicit invoice orchestration: model proposes, code decides")
    w.add_argument("--limit", type=float, default=5000.0, help="auto-approve limit")
    w.add_argument("-v", "--verbose", action="store_true")
    w.set_defaults(fn=cmd_workflow)
    h = sub.add_parser("harness", help="configured agent loop fixes a failing repo")
    h.add_argument("--max-steps", type=int, default=20)
    h.add_argument("--lenient", action="store_true", help="accept 'done' without re-running tests")
    h.add_argument("--keep", action="store_true")
    h.set_defaults(fn=cmd_harness)
    i = sub.add_parser("interrupt", help="interrupt a run, resume from artifacts / summary / nothing")
    i.add_argument("--budget", type=int, default=3)
    i.set_defaults(fn=cmd_interrupt)
    c = sub.add_parser("compose", help="workflow step delegates to the harness and validates the evidence")
    c.add_argument("--incident", default="Build failing on main: pricing and tax tests red")
    c.add_argument("--budget", type=int, default=12)
    c.add_argument("--no-delegate", action="store_true")
    c.set_defaults(fn=cmd_compose)
    a = p.parse_args(argv)
    if not a.cmd:
        p.print_help()
        return 1
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
