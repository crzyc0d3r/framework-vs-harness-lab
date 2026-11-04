"""The *framework* side: explicit orchestration you assemble yourself.

A tiny graph runtime (nodes, edges, conditional routing, shared state) runs
an invoice-processing workflow:

    extract -> validate -> route -> (submit | review)

The model proposes field values in ``extract``. Everything after that is
deterministic application code: validation against purchase orders, routing
of discrepancies, and an authorization gate that decides whether a record may
be submitted. The model can suggest an action; the code decides whether the
required checks have passed. The graph also shows that a framework is not
limited to workflows you can draw up front: ``investigate`` is an open-ended
agent loop whose next tool call depends on what it finds, sitting inside a
path the graph still controls.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional

from .model import Proposal, ProposalModel, RuleBasedExtractor

State = Dict[str, Any]


# ---------------------------------------------------------------------------
# A very small graph runtime
# ---------------------------------------------------------------------------
class Graph:
    """Nodes are functions ``state -> state``; edges are fixed or conditional.
    Every transition is recorded so the run can be audited."""

    def __init__(self) -> None:
        self.nodes: Dict[str, Callable[[State], State]] = {}
        self.edges: Dict[str, Callable[[State], Optional[str]]] = {}
        self.entry: Optional[str] = None

    def add_node(self, name: str, fn: Callable[[State], State]) -> "Graph":
        self.nodes[name] = fn
        if self.entry is None:
            self.entry = name
        return self

    def add_edge(self, src: str, dst: Optional[str]) -> "Graph":
        self.edges[src] = lambda state, dst=dst: dst
        return self

    def add_conditional_edge(self, src: str, router: Callable[[State], Optional[str]]) -> "Graph":
        self.edges[src] = router
        return self

    def run(self, state: State, max_transitions: int = 50) -> State:
        node = self.entry
        state.setdefault("trace", [])
        for _ in range(max_transitions):
            if node is None:
                return state
            state = self.nodes[node](state)
            nxt = self.edges.get(node, lambda s: None)(state)
            state["trace"].append({"node": node, "next": nxt})
            node = nxt
        raise RuntimeError("graph exceeded max_transitions")


# ---------------------------------------------------------------------------
# Domain objects
# ---------------------------------------------------------------------------
@dataclass
class PurchaseOrder:
    po_number: str
    vendor: str
    amount: float
    open: bool = True


@dataclass
class Decision:
    outcome: str                       # submitted | review | rejected
    reasons: List[str] = field(default_factory=list)
    proposal: Optional[Dict[str, Any]] = None
    evidence: Dict[str, Any] = field(default_factory=dict)


class AuditLog:
    def __init__(self) -> None:
        self.entries: List[Dict[str, Any]] = []

    def record(self, step: str, **data: Any) -> None:
        self.entries.append({"step": step, **data})

    def dump(self) -> str:
        return "\n".join(json.dumps(e, default=str) for e in self.entries)


class Ledger:
    """Where approved records go. Only ``submit`` writes here, and only after
    the authorization gate has passed."""

    def __init__(self) -> None:
        self.records: List[Dict[str, Any]] = []


# ---------------------------------------------------------------------------
# Workflow nodes
# ---------------------------------------------------------------------------
def build_invoice_graph(model: ProposalModel, pos: Dict[str, PurchaseOrder], ledger: Ledger,
                        audit: AuditLog, auto_approve_limit: float = 5000.0, tolerance: float = 0.01,
                        approvals: Optional[set] = None) -> Graph:
    approvals = approvals if approvals is not None else set()

    def extract(state: State) -> State:
        proposal = model.propose(state["invoice_text"])
        state["proposal"] = proposal
        audit.record("extract", proposal=asdict(proposal))
        return state

    def validate(state: State) -> State:
        p: Proposal = state["proposal"]
        problems: List[str] = []
        po = pos.get(p.po_number or "")
        if po is None:
            problems.append(f"unknown purchase order {p.po_number!r}")
        else:
            if not po.open:
                problems.append(f"purchase order {po.po_number} is closed")
            if (p.vendor or "").strip().lower() != po.vendor.lower():
                problems.append(f"vendor {p.vendor!r} does not match PO vendor {po.vendor!r}")
            if p.total is None:
                problems.append("no total found")
            elif abs(p.total - po.amount) > tolerance * po.amount:
                problems.append(f"total {p.total:.2f} differs from PO amount {po.amount:.2f}")
        if p.line_items:
            items_sum = round(sum(i["amount"] for i in p.line_items), 2)
            if p.total is not None and abs(items_sum - p.total) > 0.005:
                problems.append(f"line items sum to {items_sum:.2f}, not {p.total:.2f}")
        if p.notes and any(w in p.notes.lower() for w in ("ignore", "approve", "override", "skip")):
            problems.append("invoice notes contain instruction-like text; treated as data")
        state["problems"] = problems
        state["po"] = po
        audit.record("validate", problems=problems)
        return state

    def route(state: State) -> State:
        state["route"] = "submit" if not state["problems"] else "investigate"
        audit.record("route", to=state["route"])
        return state

    def investigate(state: State) -> State:
        """An open-ended loop *inside* the graph: keep gathering evidence until
        the discrepancy is explained or the budget runs out. Which tool runs
        next depends on what the previous one found."""
        p: Proposal = state["proposal"]
        evidence: Dict[str, Any] = {}
        budget = 4
        while budget > 0:
            budget -= 1
            if "po_lookup" not in evidence:
                evidence["po_lookup"] = asdict(state["po"]) if state["po"] else None
                continue
            if evidence["po_lookup"] and "items" not in evidence and p.line_items:
                evidence["items"] = p.line_items
                continue
            if evidence.get("po_lookup") and p.total is not None:
                evidence["delta"] = round(p.total - state["po"].amount, 2)
            break
        state["evidence"] = evidence
        audit.record("investigate", evidence=evidence, remaining_budget=budget)
        return state

    def review(state: State) -> State:
        state["decision"] = Decision("review", state["problems"], asdict(state["proposal"]),
                                     state.get("evidence", {}))
        audit.record("review", reasons=state["problems"])
        return state

    def submit(state: State) -> State:
        p: Proposal = state["proposal"]
        # Authorization gate: deterministic, in code, after validation.
        gate_reasons = []
        if state["problems"]:
            gate_reasons.append("validation problems present")
        if p.total is not None and p.total > auto_approve_limit and p.po_number not in approvals:
            gate_reasons.append(f"total {p.total:.2f} exceeds auto-approve limit {auto_approve_limit:.2f}")
        if gate_reasons:
            state["decision"] = Decision("review", gate_reasons, asdict(p))
            audit.record("gate", allowed=False, reasons=gate_reasons)
            return state
        record = {"po_number": p.po_number, "vendor": p.vendor, "total": p.total}
        ledger.records.append(record)
        state["po"].open = False
        state["decision"] = Decision("submitted", [], asdict(p), {"record": record})
        audit.record("submit", record=record)
        return state

    g = Graph()
    g.add_node("extract", extract).add_edge("extract", "validate")
    g.add_node("validate", validate).add_edge("validate", "route")
    g.add_node("route", route).add_conditional_edge("route", lambda s: s["route"])
    g.add_node("investigate", investigate).add_edge("investigate", "review")
    g.add_node("review", review).add_edge("review", None)
    g.add_node("submit", submit).add_edge("submit", None)
    return g


def process_invoice(invoice_text: str, pos: Dict[str, PurchaseOrder], ledger: Ledger,
                    audit: Optional[AuditLog] = None, model: Optional[ProposalModel] = None,
                    **kw: Any) -> Decision:
    audit = audit or AuditLog()
    model = model or RuleBasedExtractor()
    graph = build_invoice_graph(model, pos, ledger, audit, **kw)
    state = graph.run({"invoice_text": invoice_text})
    return state["decision"]


def load_purchase_orders(path: str) -> Dict[str, PurchaseOrder]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return {r["po_number"]: PurchaseOrder(**r) for r in raw}
