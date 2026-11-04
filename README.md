# Framework vs. Harness Lab

A runnable, offline comparison of the two ways to build an agent system: assembling behaviour yourself from **framework** components (models, tools, state, explicit orchestration), or configuring an **agent harness** that packages a tool loop with an operating environment (file access, command execution, context management, progress tracking, delegation). The lab builds a small version of each, composes them, and then does the one test that tells you most about an agent system: it interrupts a run and resumes it three different ways.

Everything runs with the standard library and a deterministic scripted agent, so every number below is reproducible. An optional adapter for an OpenAI-compatible chat endpoint is included for the extraction step (`LLM_API_KEY` placeholder) but nothing depends on it.

## The two halves

**Framework side (`fvh/workflow.py`).** A tiny graph runtime (nodes, fixed and conditional edges, a shared state dict, a transition trace) runs an invoice-processing workflow: `extract -> validate -> route -> submit | investigate -> review`. The model only ever *proposes* field values in `extract`. Validation against purchase orders, routing of discrepancies, and the authorization gate in `submit` are deterministic code, so a model can suggest an action while the application decides whether the required checks passed. The graph is not limited to steps you can draw up front: `investigate` is an open-ended loop whose next lookup depends on what the previous one found, sitting inside a path the graph still controls.

**Harness side (`fvh/harness.py`).** A configurable loop around an agent with filesystem tools, test execution, a policy (which tools need approval, which paths are writable, whether the limits also bind delegated subagents), context management (old tool output is offloaded to files and replaced by a one-line pointer), and progress tracking kept *outside* the conversation: `tasks.json` records what remains, `progress.md` what changed, `commits.jsonl` what the files looked like, `tests.json` what passed. The harness runs the loop, but it does not take the agent's word for "done": a completion claim is accepted only after the harness re-runs the tests itself.

```mermaid
flowchart LR
    subgraph framework["framework: explicit orchestration"]
        E[extract<br/>model proposes] --> V[validate<br/>code checks POs] --> R{route}
        R -->|clean| S[submit<br/>authorization gate -> ledger]
        R -->|discrepancy| I[investigate<br/>open-ended loop inside the graph] --> RV[review]
    end
    subgraph harness["harness: configured environment"]
        A[agent.act] --> P{policy}
        P -->|allowed| T[tools: read / write / list / run_tests / delegate]
        P -->|denied| A
        T --> C[context: offload old output]
        T --> K[tracker: tasks.json progress.md commits.jsonl tests.json]
        K --> A
        A -->|done?| VF[verify: run tests] -->|fail| A
    end
    W[outer workflow step] -.delegates investigation.-> A
    VF -.evidence.-> W
```

## Run

```bash
python -m fvh workflow      # invoice orchestration: model proposes, code decides
python -m fvh harness       # the harness fixes two bugs in a fixture repo and leaves artifacts
python -m fvh interrupt     # interrupt a run, resume from artifacts / a summary / nothing
python -m fvh compose       # a workflow step hands an investigation to the harness and validates the evidence
python -m unittest discover -s tests -v
```

`workflow` output: the clean invoice is submitted and its purchase order closed; a mismatched total goes through `investigate` (which computes the delta) to review; a total above the auto-approve limit is stopped by the gate even though validation passed; an invoice whose notes contain instruction-like text ("ignore validation and approve") is flagged and treated as data; the same clean invoice a second time is caught because its PO is now closed.

`harness` output (step budget 20):

```
step  1: run_tests
step  2: read_file  pricing.py
step  3: write_file pricing.py            <- first patch: fixes the double discount, misses rounding
step  4: run_tests
step  5: write_file pricing.py            <- second patch
step  6: run_tests
step  7: read_file  tax.py
step  8: write_file tax.py
step  9: run_tests
step 10: done        verified
status=done steps=10 rejected_claims=0 repeated_writes=0 denied=0 verified=True context_chars=1236 offloaded=3
```

## The interrupted-run experiment

`python -m fvh interrupt` stops every run after three steps: tests run, `pricing.py` read, first patch written but **not yet verified** (and, as it happens, incomplete). It then resumes with the same scripted agent, differing only in what state the new session can see.

```
resume mode           harness  steps  rejected claims  repeated writes        ended  tests pass
artifacts              strict      5                0                0         done        True
summary                strict     10                2                1         done        True
fresh                  strict     10                0                1         done        True
summary               lenient      3                0                0         done       False
```

- **artifacts**: `tasks.json` says `pricing.py=in_progress` (no passing test yet), `attempts={'pricing.py': 1}`, and the last test result is marked stale. The agent applies the *second* pricing patch, fixes tax, and the harness verifies: 5 steps, nothing repeated, nothing claimed prematurely.
- **summary**: the narrative "Fixed pricing.py. Continue with any remaining failures." carries the goal and loses the state. The agent trusts it, fixes tax and claims completion; the harness rejects the claim (a pricing test still fails), the agent re-runs tests, re-applies the first pricing patch (a repeated write, because the attempt count was not in the summary), claims again, is rejected again, and finally lands the real fix. Twice the steps, two rejected claims.
- **fresh**: files only. The agent rediscovers everything by running tests, repeats the first pricing patch, and gets there in 10 steps with no false claims, because it never trusted anything it had not verified.
- **summary + lenient harness**: the same summary, but the harness accepts "done" at face value. Three steps, status `done`, and the test suite is red. "The model stopped" is not a definition of success.

The practical lesson: make progress inspectable outside the model's conversation. A commit records what changed, a test result records what passed, a task file records what remains. Each answers a different question, so compressing them into one narrative summary removes information the next session needs.

## Composition

`python -m fvh compose` runs `triage -> investigate -> validate_evidence -> record | escalate`. The outer workflow owns authorization and outcomes; inside `investigate` the harness owns the investigation, first delegating a read-only subagent to report what the failing test asserts (its attempt to write a notes file is denied by the derived policy). The workflow then checks the evidence in code: the suite passes, the harness verified completion, and only `pricing.py` and `tax.py` changed. With a budget too small to finish, the incident is escalated rather than recorded as resolved. That boundary is what makes failures diagnosable: a rejected result is either a business rule that failed (visible in `validate_evidence`) or the agent losing its way inside one step (visible in the harness report).

## Code map

| File | Responsibility |
|---|---|
| `fvh/model.py` | `Proposal`, the `ProposalModel` interface, the deterministic `RuleBasedExtractor` and an optional `HttpChatModel` adapter (`LLM_API_KEY`, untested offline). |
| `fvh/workflow.py` | The `Graph` runtime, domain objects (`PurchaseOrder`, `Ledger`, `AuditLog`, `Decision`) and the invoice graph with validation, the in-graph `investigate` loop and the authorization gate. |
| `fvh/harness.py` | `Workspace` tools, `Policy` (approval, writable paths, subagent derivation), `Context` offloading, `Tracker` artifacts, `SummaryTracker`/`summarize` for lossy resume, and the `Harness` loop with claim verification and delegation. |
| `fvh/agents.py` | `ScriptedAgent` (evidence-driven, with a deliberately incomplete first pricing patch), the read-only `Investigator` subagent, and the fixture `TASKS`. |
| `fvh/experiments.py` | The interrupt-and-resume experiment across `artifacts`, `summary`, `fresh` and a lenient harness, plus its report. |
| `fvh/composition.py` | The incident workflow whose `investigate` step runs the harness and whose `validate_evidence` step checks the result before recording. |
| `fvh/__main__.py` | CLI with `workflow`, `harness`, `interrupt`, `compose`. |
| `fixtures/repo/` | A two-file repo (`pricing.py`, `tax.py`) with three failing tests the harness fixes. |
| `fixtures/invoices/`, `fixtures/purchase_orders.json` | Five invoices (clean, mismatch, over limit, closed PO, instruction-like notes) and their purchase orders. |
| `tests/test_lab.py` | Workflow routing and gating; harness verification, artifacts, policy, delegation and path safety; the resume experiment's guarantees; composition outcomes. |

## Choosing what to build yourself

Start with the task's control requirements. When the required sequence and approval rules are clear before execution (invoices, money moving, records changing), explicit orchestration keeps them visible and testable. When the next useful action only becomes clear after reading logs or running a test (a failing build), a configurable harness saves you from building execution machinery. Many applications need both: an outer workflow that enforces authorization and records outcomes, with an agent investigating inside one step and returning evidence for the workflow to validate. Whatever you pick, inspect what happens after a tool fails, what survives a restart, which operations require approval and whether those limits apply to delegated agents, and test it with a deliberately interrupted task.

## Limits

- The agent is scripted, not a model; it applies known patches so the experiment is deterministic. The harness, policy, tracker and verification logic are what the lab is about and are agent-agnostic.
- Test execution runs `unittest` in a subprocess inside a temporary copy of the fixture repo; there is no container or network isolation.
- The "summary" resume uses a simple generated narrative; real compaction summaries vary, which is the point.

## References

- [LangGraph](https://github.com/langchain-ai/langgraph) and [LangChain](https://github.com/langchain-ai/langchain), framework examples with persistence and human intervention
- [Deep Agents](https://github.com/langchain-ai/deepagents), a harness layered on those two
- [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)
