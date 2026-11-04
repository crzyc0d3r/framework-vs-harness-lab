"""Deterministic agents for the harness demo.

``ScriptedAgent`` stands in for a model: it acts on *evidence* it is given
(task statuses, the last test result, files it has read) and applies known
patches one attempt at a time. The first pricing patch is deliberately
incomplete, which is what makes the interrupted-run experiment interesting:
an agent that trusts a narrative summary ("fixed pricing") will claim success
before anything verified it.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .harness import Action

PRICING_ATTEMPTS = [
    # attempt 1: fixes the double discount, forgets rounding
    '''"""Line pricing helpers."""


def apply_discount(subtotal, percent):
    return subtotal - subtotal * percent / 100


def line_total(qty, unit_price, discount_percent=0):
    return apply_discount(qty * unit_price, discount_percent)
''',
    # attempt 2: also rounds to cents
    '''"""Line pricing helpers."""


def apply_discount(subtotal, percent):
    return subtotal - subtotal * percent / 100


def line_total(qty, unit_price, discount_percent=0):
    return round(apply_discount(qty * unit_price, discount_percent), 2)
''',
]

TAX_ATTEMPTS = [
    '''"""Tax helper."""


def add_tax(amount, rate):
    return amount * (1 + rate)
''',
]

FIXES: Dict[str, List[str]] = {"pricing.py": PRICING_ATTEMPTS, "tax.py": TAX_ATTEMPTS}

TASKS = [
    {"id": "pricing", "module": "pricing.py", "tests": "tests.test_pricing",
     "title": "make tests/test_pricing.py pass"},
    {"id": "tax", "module": "tax.py", "tests": "tests.test_tax", "title": "make tests/test_tax.py pass"},
]


def module_for_test(test_name: str) -> Optional[str]:
    m = re.search(r"tests\.test_(\w+)", test_name)
    return f"{m.group(1)}.py" if m else None


class ScriptedAgent:
    """Evidence-driven policy:

    1. no trustworthy test result -> run the tests (unless ``trust_statuses``
       and every task is marked done, in which case claim completion)
    2. all tests pass -> claim done
    3. otherwise take the first failing test, read its module once, write the
       next patch attempt for it, and re-run the tests
    """

    def __init__(self, trust_statuses: bool = False) -> None:
        self.trust_statuses = trust_statuses
        self.read: set = set()
        self.local_attempts: Dict[str, int] = {}

    def act(self, obs: Dict[str, Any]) -> Action:
        tasks = obs["tasks"]
        last = obs["last_test"]
        if obs.get("rejected_feedback"):
            return Action("run_tests")
        if last is None:
            if self.trust_statuses:
                # trust whatever the resume state says, plus my own patches
                pending = [t for t in tasks if t["status"] != "done" and t["module"] not in self.local_attempts]
                if not pending:
                    return Action("done", {"claim": "every task is marked done or patched"})
                module = pending[0]["module"]
                if module not in self.read:
                    self.read.add(module)
                    return Action("read_file", {"path": module})
                return self._patch(module, obs)
            return Action("run_tests")
        if last.passed:
            return Action("done", {"claim": "all tests pass"})
        module = module_for_test(last.failing[0]) or "pricing.py"
        if module not in self.read:
            self.read.add(module)
            return Action("read_file", {"path": module})
        return self._patch(module, obs)

    def _patch(self, module: str, obs: Dict[str, Any]) -> Action:
        attempts = FIXES[module]
        # prefer the attempt count recorded in artifacts; fall back to local memory
        n = obs.get("attempts", {}).get(module, self.local_attempts.get(module, 0))
        content = attempts[min(n, len(attempts) - 1)]
        self.local_attempts[module] = n + 1
        return Action("write_file", {"path": module, "content": content})


class Investigator:
    """A delegated subagent: reads the failing test and reports the assertion
    it found. It never writes; the derived policy would deny it anyway."""

    def __init__(self, test_path: str) -> None:
        self.test_path = test_path
        self.findings = ""
        self._step = 0

    def act(self, obs: Dict[str, Any]) -> Action:
        self._step += 1
        if self._step == 1:
            return Action("read_file", {"path": self.test_path})
        if self._step == 2:
            text = obs["context"][-1]["content"] if obs["context"] else ""
            asserts = re.findall(r"self\.assert\w+\((.+)\)", text)
            self.findings = f"{len(asserts)} assertions in {self.test_path}: " + "; ".join(asserts[:3])
            # try to write a note -- the subagent policy must deny this
            return Action("write_file", {"path": "NOTES.md", "content": self.findings})
        return Action("done", {"claim": self.findings})
