"""The *harness* side: a packaged agent loop plus an operating environment.

What the harness decides for the model:

* **tools** -- file inspection/editing and test execution inside a workspace
* **policy** -- which operations need approval, which paths may change, and
  whether those limits also bind delegated subagents
* **context management** -- old tool output is offloaded to files and replaced
  by a one-line pointer so the conversation does not grow without bound
* **progress tracking** -- a task file, an append-only progress log, a commit
  journal and the last test result are kept *outside* the conversation so a
  later session can rebuild the state of the work instead of guessing
* **the definition of done** -- a ``done`` claim is only accepted after the
  harness has re-run the tests itself

The agent plugs in through one method, ``act(observation) -> Action``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Protocol, Set

HARNESS_DIR = ".harness"


# ---------------------------------------------------------------------------
# Actions and observations
# ---------------------------------------------------------------------------
@dataclass
class Action:
    tool: str                      # read_file | write_file | list_files | run_tests | delegate | done
    args: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TestResult:
    passed: bool
    failing: List[str]             # e.g. ["tests.test_pricing.TestPricing.test_rounds"]
    output: str


class Agent(Protocol):
    def act(self, obs: Dict[str, Any]) -> Action: ...


# ---------------------------------------------------------------------------
# Workspace + tools
# ---------------------------------------------------------------------------
class Workspace:
    def __init__(self, root: str) -> None:
        self.root = os.path.abspath(root)

    def _path(self, rel: str) -> str:
        p = os.path.abspath(os.path.join(self.root, rel))
        if not p.startswith(self.root + os.sep) and p != self.root:
            raise PermissionError(f"path escapes workspace: {rel}")
        return p

    def read_file(self, path: str) -> str:
        with open(self._path(path), encoding="utf-8") as f:
            return f.read()

    def write_file(self, path: str, content: str) -> bool:
        """Returns True if the content actually changed."""
        p = self._path(path)
        old = None
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                old = f.read()
        if old == content:
            return False
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)
        return True

    def list_files(self) -> List[str]:
        out = []
        for dp, dn, fn in os.walk(self.root):
            dn[:] = [d for d in dn if d not in (HARNESS_DIR, "__pycache__")]
            for name in fn:
                if not name.endswith(".pyc"):
                    out.append(os.path.relpath(os.path.join(dp, name), self.root))
        return sorted(out)

    def run_tests(self) -> TestResult:
        proc = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-t", ".", "-v"],
                              cwd=self.root, capture_output=True, text=True, timeout=120)
        output = proc.stdout + proc.stderr
        failing = sorted(set(re.findall(r"^(?:FAIL|ERROR): (\S+) \(([\w.]+)\)", output, re.M)))
        names = sorted(cls if cls.endswith("." + name) else f"{cls}.{name}" for name, cls in failing)
        return TestResult(passed=proc.returncode == 0 and not names, failing=names, output=output)

    def snapshot(self) -> Dict[str, str]:
        out = {}
        for rel in self.list_files():
            with open(self._path(rel), "rb") as f:
                out[rel] = hashlib.sha256(f.read()).hexdigest()[:12]
        return out


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------
@dataclass
class Policy:
    approval_required: Set[str] = field(default_factory=lambda: {"write_file", "run_tests"})
    auto_approved: Set[str] = field(default_factory=lambda: {"write_file", "run_tests"})
    writable_prefixes: List[str] = field(default_factory=lambda: [""])
    applies_to_subagents: bool = True

    def check(self, action: Action) -> Optional[str]:
        """Return a denial reason or None if the action may run."""
        if action.tool in self.approval_required and action.tool not in self.auto_approved:
            return f"{action.tool} requires approval"
        if action.tool == "write_file":
            path = action.args.get("path", "")
            if not any(path.startswith(p) for p in self.writable_prefixes):
                return f"writing {path} is outside the allowed paths"
        return None

    def for_subagent(self) -> "Policy":
        if not self.applies_to_subagents:
            return Policy(approval_required=set(), auto_approved={"write_file", "run_tests"})
        # delegated agents inherit the limits and additionally may not write
        return Policy(approval_required=self.approval_required | {"write_file"},
                      auto_approved=self.auto_approved - {"write_file"},
                      writable_prefixes=[], applies_to_subagents=True)


# ---------------------------------------------------------------------------
# Context management
# ---------------------------------------------------------------------------
class Context:
    """Conversation buffer with offloading: tool outputs older than
    ``keep_recent`` turns are written to files and replaced by a pointer."""

    def __init__(self, ws: Workspace, keep_recent: int = 3, max_chars: int = 400) -> None:
        self.ws, self.keep_recent, self.max_chars = ws, keep_recent, max_chars
        self.messages: List[Dict[str, Any]] = []
        self.offloaded = 0

    def add(self, role: str, content: str, **meta: Any) -> None:
        self.messages.append({"role": role, "content": content, **meta})
        self.compact()

    def compact(self) -> None:
        tool_msgs = [i for i, m in enumerate(self.messages) if m["role"] == "tool" and not m.get("offloaded")]
        for i in tool_msgs[:-self.keep_recent] if self.keep_recent else tool_msgs:
            m = self.messages[i]
            if len(m["content"]) <= self.max_chars:
                continue
            self.offloaded += 1
            rel = os.path.join(HARNESS_DIR, "context", f"{self.offloaded:03d}.txt")
            self.ws.write_file(rel, m["content"])
            first = m["content"].strip().splitlines()[0][:80] if m["content"].strip() else ""
            m["content"] = f"[offloaded to {rel}: {first}]"
            m["offloaded"] = True

    def chars(self) -> int:
        return sum(len(m["content"]) for m in self.messages)


# ---------------------------------------------------------------------------
# Progress tracking (artifacts outside the conversation)
# ---------------------------------------------------------------------------
class Tracker:
    """tasks.json answers *what remains*, progress.md *what changed*,
    commits.jsonl *what the files looked like*, tests.json *what passed*.
    Each artifact answers a different question; none is a narrative summary."""

    def __init__(self, ws: Workspace) -> None:
        self.ws = ws
        self.dir = os.path.join(HARNESS_DIR)
        self.tasks: List[Dict[str, Any]] = []
        self.attempts: Dict[str, int] = {}
        self.last_test: Optional[TestResult] = None
        self.test_stale = True
        self.load()

    # persistence
    def _read(self, name: str) -> Optional[str]:
        try:
            return self.ws.read_file(os.path.join(self.dir, name))
        except FileNotFoundError:
            return None

    def load(self) -> None:
        raw = self._read("tasks.json")
        if raw:
            data = json.loads(raw)
            self.tasks, self.attempts = data["tasks"], data.get("attempts", {})
        raw = self._read("tests.json")
        if raw:
            data = json.loads(raw)
            self.last_test = TestResult(**data["result"]) if data.get("result") else None
            self.test_stale = data.get("stale", True)

    def save(self) -> None:
        self.ws.write_file(os.path.join(self.dir, "tasks.json"),
                           json.dumps({"tasks": self.tasks, "attempts": self.attempts}, indent=1))
        self.ws.write_file(os.path.join(self.dir, "tests.json"),
                           json.dumps({"result": asdict(self.last_test) if self.last_test else None,
                                       "stale": self.test_stale}, indent=1))

    def log(self, line: str) -> None:
        existing = self._read("progress.md") or "# Progress\n"
        self.ws.write_file(os.path.join(self.dir, "progress.md"), existing + f"- {line}\n")

    def commit(self, message: str, step: int) -> None:
        existing = self._read("commits.jsonl") or ""
        entry = json.dumps({"step": step, "message": message, "files": self.ws.snapshot()})
        self.ws.write_file(os.path.join(self.dir, "commits.jsonl"), existing + entry + "\n")

    def define_tasks(self, tasks: List[Dict[str, Any]]) -> None:
        if not self.tasks:
            self.tasks = [dict(t, status="pending", evidence=None) for t in tasks]
            self.save()

    def task_for_module(self, module: str) -> Optional[Dict[str, Any]]:
        for t in self.tasks:
            if t["module"] == module:
                return t
        return None

    def record_tests(self, result: TestResult, step: int) -> None:
        self.last_test, self.test_stale = result, False
        for t in self.tasks:
            failing_here = [f for f in result.failing if f.startswith(t["tests"])]
            if not failing_here and t["status"] != "done":
                t["status"], t["evidence"] = "done", f"step {step}: {t['tests']} passed"
                self.log(f"step {step}: {t['module']} tests pass -> task done")
                self.commit(f"{t['module']}: tests pass", step)
            elif failing_here and t["status"] == "done":
                t["status"], t["evidence"] = "pending", None
                self.log(f"step {step}: {t['module']} regressed ({len(failing_here)} failing)")
        self.save()

    def record_write(self, path: str, changed: bool, step: int) -> None:
        self.test_stale = True
        t = self.task_for_module(path)
        if t and t["status"] == "pending":
            t["status"] = "in_progress"
        self.attempts[path] = self.attempts.get(path, 0) + 1
        self.log(f"step {step}: wrote {path} (attempt {self.attempts[path]}, "
                 f"{'changed' if changed else 'no change'}); tests not yet re-run")
        self.save()

    def observation(self) -> Dict[str, Any]:
        return {"tasks": [dict(t) for t in self.tasks], "attempts": dict(self.attempts),
                "last_test": None if self.test_stale or self.last_test is None else self.last_test,
                "source": "artifacts"}


class SummaryTracker(Tracker):
    """Resume from a narrative summary instead of artifacts: the goal survives,
    the exact state of the work does not. Task statuses are whatever the
    summary *claims*, attempts are unknown, and no test result is available."""

    def __init__(self, ws: Workspace, summary: str) -> None:
        super().__init__(ws)
        self.summary = summary
        for t in self.tasks:
            claimed_done = re.search(rf"fixed[^.]*\b{re.escape(t['module'].split('.')[0])}\b", summary, re.I)
            t["status"] = "done" if claimed_done else "pending"
            t["evidence"] = "summary" if claimed_done else None
        self.attempts = {}
        self.last_test, self.test_stale = None, True

    def observation(self) -> Dict[str, Any]:
        obs = super().observation()
        obs["source"], obs["summary"] = "summary", self.summary
        return obs


def summarize(tracker: Tracker) -> str:
    """The kind of summary a context-compaction step produces: it keeps the
    objective and the headline, drops the evidence."""
    fixed = [t["module"] for t in tracker.tasks if t["status"] in ("in_progress", "done")]
    parts = ["Goal: make the test suite in tests/ pass."]
    if fixed:
        parts.append("Fixed " + " and ".join(fixed) + ".")
    parts.append("Continue with any remaining failures.")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# The harness loop
# ---------------------------------------------------------------------------
@dataclass
class RunReport:
    status: str                              # done | interrupted
    steps: int
    actions: List[Dict[str, Any]]
    rejected_claims: int = 0
    repeated_writes: int = 0
    denied_actions: int = 0
    delegations: int = 0
    verified: bool = False
    context_chars: int = 0
    offloaded: int = 0

    def summary_line(self) -> str:
        return (f"status={self.status} steps={self.steps} rejected_claims={self.rejected_claims} "
                f"repeated_writes={self.repeated_writes} denied={self.denied_actions} "
                f"verified={self.verified} context_chars={self.context_chars} offloaded={self.offloaded}")


class Harness:
    def __init__(self, ws: Workspace, agent: Agent, policy: Optional[Policy] = None,
                 tracker: Optional[Tracker] = None, verify_done: bool = True,
                 max_steps: int = 30, keep_recent: int = 3) -> None:
        self.ws, self.agent = ws, agent
        self.policy = policy or Policy()
        self.tracker = tracker or Tracker(ws)
        self.verify_done, self.max_steps = verify_done, max_steps
        self.context = Context(ws, keep_recent=keep_recent)
        self.step = 0

    def run(self, tasks: Optional[List[Dict[str, Any]]] = None) -> RunReport:
        if tasks:
            self.tracker.define_tasks(tasks)
        report = RunReport(status="interrupted", steps=0, actions=[])
        rejected_feedback: Optional[str] = None
        while self.step < self.max_steps:
            self.step += 1
            obs = self.tracker.observation()
            obs["step"] = self.step
            obs["rejected_feedback"] = rejected_feedback
            obs["context"] = self.context.messages
            rejected_feedback = None
            action = self.agent.act(obs)
            entry: Dict[str, Any] = {"step": self.step, "tool": action.tool, "args": dict(action.args)}
            if "content" in entry["args"]:
                entry["args"]["content"] = f"<{len(entry['args']['content'])} chars>"
            denial = self.policy.check(action)
            if denial:
                report.denied_actions += 1
                entry["denied"] = denial
                report.actions.append(entry)
                self.context.add("tool", f"denied: {denial}", tool=action.tool)
                continue
            if action.tool == "done":
                entry["claim"] = action.args.get("claim", "")
                if self.verify_done:
                    result = self.ws.run_tests()
                    self.tracker.record_tests(result, self.step)
                    if not result.passed:
                        report.rejected_claims += 1
                        entry["verdict"] = f"rejected: {len(result.failing)} failing"
                        rejected_feedback = f"claim rejected; failing: {result.failing}"
                        self.context.add("tool", rejected_feedback, tool="verify")
                        report.actions.append(entry)
                        continue
                    report.verified = True
                    entry["verdict"] = "verified"
                else:
                    entry["verdict"] = "accepted without verification"
                report.actions.append(entry)
                report.status = "done"
                self.tracker.log(f"step {self.step}: done ({entry['verdict']})")
                break
            output = self._execute(action, report)
            self.context.add("tool", output, tool=action.tool)
            report.actions.append(entry)
        report.steps = self.step
        report.context_chars = self.context.chars()
        report.offloaded = self.context.offloaded
        if report.status == "interrupted":
            self.tracker.log(f"step {self.step}: interrupted (step budget {self.max_steps})")
        return report

    def _execute(self, action: Action, report: RunReport) -> str:
        if action.tool == "read_file":
            return self.ws.read_file(action.args["path"])
        if action.tool == "list_files":
            return "\n".join(self.ws.list_files())
        if action.tool == "write_file":
            changed = self.ws.write_file(action.args["path"], action.args["content"])
            if not changed:
                report.repeated_writes += 1
            self.tracker.record_write(action.args["path"], changed, self.step)
            return f"wrote {action.args['path']} ({'changed' if changed else 'no change'})"
        if action.tool == "run_tests":
            result = self.ws.run_tests()
            self.tracker.record_tests(result, self.step)
            return result.output
        if action.tool == "delegate":
            report.delegations += 1
            return self.delegate(action.args["agent"], action.args.get("max_steps", 5))
        raise ValueError(f"unknown tool {action.tool}")

    def delegate(self, agent: Agent, max_steps: int = 5) -> str:
        """Run a subagent in the same workspace under the derived policy and
        return its findings as evidence for the parent."""
        child = Harness(self.ws, agent, policy=self.policy.for_subagent(), tracker=self.tracker,
                        verify_done=False, max_steps=max_steps)
        rep = child.run()
        findings = getattr(agent, "findings", "")
        return f"subagent finished ({rep.summary_line()}); findings: {findings}"
