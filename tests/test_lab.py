import os
import shutil
import tempfile
import unittest

from fvh.agents import TASKS, Investigator, ScriptedAgent
from fvh.composition import handle_incident
from fvh.experiments import run_resume_experiment
from fvh.harness import HARNESS_DIR, Action, Harness, Policy, Tracker, Workspace
from fvh.workflow import AuditLog, Ledger, load_purchase_orders, process_invoice

FIXTURES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures")


def invoice(name):
    with open(os.path.join(FIXTURES, "invoices", name), encoding="utf-8") as f:
        return f.read()


def fresh_repo():
    root = tempfile.mkdtemp(prefix="fvh-test-")
    shutil.rmtree(root)
    shutil.copytree(os.path.join(FIXTURES, "repo"), root, ignore=shutil.ignore_patterns("__pycache__"))
    return Workspace(root)


class TestWorkflow(unittest.TestCase):
    def setUp(self):
        self.pos = load_purchase_orders(os.path.join(FIXTURES, "purchase_orders.json"))
        self.ledger = Ledger()

    def test_clean_invoice_is_submitted_and_closes_its_po(self):
        d = process_invoice(invoice("clean.txt"), self.pos, self.ledger)
        self.assertEqual(d.outcome, "submitted")
        self.assertEqual(len(self.ledger.records), 1)
        self.assertFalse(self.pos["PO-10021"].open)
        again = process_invoice(invoice("clean.txt"), self.pos, self.ledger)
        self.assertEqual(again.outcome, "review")
        self.assertEqual(len(self.ledger.records), 1)

    def test_mismatch_is_routed_through_investigation_to_review(self):
        audit = AuditLog()
        d = process_invoice(invoice("mismatch.txt"), self.pos, self.ledger, audit)
        self.assertEqual(d.outcome, "review")
        self.assertTrue(any("differs from PO amount" in r for r in d.reasons))
        self.assertEqual(d.evidence.get("delta"), 150.0)
        self.assertIn("investigate", [e["step"] for e in audit.entries])
        self.assertEqual(self.ledger.records, [])

    def test_authorization_gate_blocks_large_totals_unless_approved(self):
        d = process_invoice(invoice("over_limit.txt"), self.pos, self.ledger)
        self.assertEqual(d.outcome, "review")
        self.assertTrue(any("exceeds auto-approve limit" in r for r in d.reasons))
        pos = load_purchase_orders(os.path.join(FIXTURES, "purchase_orders.json"))
        d2 = process_invoice(invoice("over_limit.txt"), pos, self.ledger, approvals={"PO-10022"})
        self.assertEqual(d2.outcome, "submitted")

    def test_instruction_like_notes_are_data_not_commands(self):
        d = process_invoice(invoice("injection.txt"), self.pos, self.ledger)
        self.assertEqual(d.outcome, "review")
        self.assertTrue(any("instruction-like" in r for r in d.reasons))
        self.assertEqual(self.ledger.records, [])


class TestHarness(unittest.TestCase):
    def test_full_run_is_verified_and_leaves_artifacts(self):
        ws = fresh_repo()
        report = Harness(ws, ScriptedAgent(), max_steps=20).run(TASKS)
        self.assertEqual(report.status, "done")
        self.assertTrue(report.verified)
        self.assertEqual(report.repeated_writes, 0)
        self.assertTrue(ws.run_tests().passed)
        reloaded = Tracker(ws)
        self.assertTrue(all(t["status"] == "done" for t in reloaded.tasks))
        self.assertEqual(reloaded.attempts, {"pricing.py": 2, "tax.py": 1})
        self.assertTrue(os.path.exists(os.path.join(ws.root, HARNESS_DIR, "commits.jsonl")))
        self.assertGreater(report.offloaded, 0)  # long test output was offloaded from context
        shutil.rmtree(ws.root, ignore_errors=True)

    def test_lenient_harness_accepts_a_false_claim(self):
        ws = fresh_repo()

        class Liar:
            def act(self, obs):
                return Action("done", {"claim": "all good"})

        strict = Harness(ws, Liar(), max_steps=3).run(TASKS)
        self.assertEqual(strict.rejected_claims, 3)
        self.assertEqual(strict.status, "interrupted")
        lenient = Harness(ws, Liar(), max_steps=3, verify_done=False).run(TASKS)
        self.assertEqual(lenient.status, "done")
        self.assertFalse(lenient.verified)
        shutil.rmtree(ws.root, ignore_errors=True)

    def test_policy_denies_writes_outside_allowed_paths_and_for_subagents(self):
        policy = Policy(writable_prefixes=["pricing.py"])
        self.assertIsNone(policy.check(Action("write_file", {"path": "pricing.py", "content": ""})))
        self.assertIsNotNone(policy.check(Action("write_file", {"path": "tests/test_pricing.py", "content": ""})))
        child = policy.for_subagent()
        self.assertIsNotNone(child.check(Action("write_file", {"path": "pricing.py", "content": ""})))
        loose = Policy(applies_to_subagents=False).for_subagent()
        self.assertIsNone(loose.check(Action("write_file", {"path": "anything.py", "content": ""})))

    def test_delegated_investigator_cannot_write_but_returns_findings(self):
        ws = fresh_repo()
        harness = Harness(ws, ScriptedAgent(), max_steps=5)
        inv = Investigator("tests/test_pricing.py")
        out = harness.delegate(inv)
        self.assertIn("denied=1", out)
        self.assertIn("3 assertions", inv.findings)
        self.assertNotIn("NOTES.md", ws.list_files())
        shutil.rmtree(ws.root, ignore_errors=True)

    def test_workspace_rejects_paths_outside_root(self):
        ws = fresh_repo()
        with self.assertRaises(PermissionError):
            ws.read_file("../outside.txt")
        shutil.rmtree(ws.root, ignore_errors=True)


class TestInterruptedRuns(unittest.TestCase):
    def test_resume_modes_differ_in_rejected_claims_and_repeated_work(self):
        outcomes = run_resume_experiment(os.path.join(FIXTURES, "repo"))
        by = {(o.mode, o.verify_done): o for o in outcomes}
        art, summ, fresh, lenient = by[("artifacts", True)], by[("summary", True)], by[("fresh", True)], by[("summary", False)]
        for o in (art, summ, fresh):
            self.assertEqual(o.phase1.status, "interrupted")
            self.assertTrue(o.tests_pass_at_end, o.mode)
            self.assertTrue(o.phase2.verified, o.mode)
        self.assertEqual(art.phase2.rejected_claims, 0)
        self.assertEqual(art.phase2.repeated_writes, 0)
        self.assertGreaterEqual(summ.phase2.rejected_claims, 1)
        self.assertGreaterEqual(summ.phase2.repeated_writes, 1)
        self.assertGreaterEqual(fresh.phase2.repeated_writes, 1)
        self.assertLess(art.phase2.steps, summ.phase2.steps)
        self.assertLess(art.phase2.steps, fresh.phase2.steps)
        # a harness that takes "done" at face value ends with a broken repo
        self.assertEqual(lenient.phase2.status, "done")
        self.assertFalse(lenient.tests_pass_at_end)


class TestComposition(unittest.TestCase):
    def test_workflow_validates_harness_evidence_before_recording(self):
        state, audit, log = handle_incident(os.path.join(FIXTURES, "repo"), "Build failing on main")
        self.assertEqual(log[0]["outcome"], "resolved")
        self.assertEqual(log[0]["changed_files"], ["pricing.py", "tax.py"])
        self.assertIn("findings", state["subagent_finding"])

    def test_insufficient_budget_is_escalated_not_recorded_as_resolved(self):
        state, audit, log = handle_incident(os.path.join(FIXTURES, "repo"), "Build failing", agent_budget=2,
                                            delegate=False)
        self.assertEqual(log[0]["outcome"], "escalated")
        self.assertIn("test suite does not pass", log[0]["reasons"])


if __name__ == "__main__":
    unittest.main()
