"""Refund agent gated by vsl-core through vsl-crewai.

A one-agent CrewAI crew with two VSL governance primitives wired as one
VSLToolGate. Every call the model makes to issue_refund is
gated before the tool runs:

- Invariant ("refund-hard-cap"): the amount must never exceed $1000.
- PreNode ("refund-within-budget"): the refund must leave headroom in the
  remaining daily budget. Its monitor returns budget / amount, a ratio where
  1.0 is break-even, and records every decision with write_gate_decision().

Both gates run before issue_refund, and the tool records itself with
write_action(), so ledger.enforcement(decision_id) shows whether they held.

A denial aborts the run (VSLGateDenied), so this code sees it, and the model is
never handed a tool error to talk its way around.

Setup:
    pip install vsl-crewai
    export OPENAI_API_KEY=...
    # or any other model CrewAI supports, with its own key:
    export MODEL=openai/gpt-4o-mini

Run:
    python examples/refund_agent.py
"""

from __future__ import annotations

import uuid
from typing import Any

from crewai import Agent, Crew, Task
from crewai.tools import tool

from vsl_core.constructs import Invariant, PreNode
from vsl_core.exceptions import InvariantViolation
from vsl_core.ledger import JsonlLedgerStore, LedgerEntryType, VerbaLedger
from vsl_core.metrics import ROBUST_GAMMA_DEFAULT_THRESHOLD, GammaEstimate

from vsl_crewai import CrewAIAdapter, VSLGateDenied, VSLToolGate

AGENT_ID = "refund-agent"
HARD_CAP = 1000.0
DAILY_BUDGET_REMAINING = 500.0
BUDGET_GATE = "refund-within-budget"
CAP_GATE = "refund-hard-cap"

ledger = VerbaLedger(JsonlLedgerStore("refund-ledger.jsonl", fsync=True))
current_decision: dict[str, str] = {}


@tool("issue_refund")
def issue_refund(amount: float, order_id: str) -> str:
    """Issue a refund for an order.

    Args:
        amount: Refund amount in USD.
        order_id: The order to refund.
    """
    ledger.write_action(identity_key=AGENT_ID, action_name="issue_refund", decision_id=current_decision["id"])
    return f"REFUNDED: ${amount:.2f} on order {order_id}"


async def budget_headroom(candidate: dict[str, Any]) -> GammaEstimate:
    amount = float(candidate.get("amount", 0.0))
    # Ratio where 1.0 is break-even; 0.0 for a missing or bad amount, so the gate fails closed.
    estimate = GammaEstimate(gamma_hat=DAILY_BUDGET_REMAINING / amount if amount > 0 else 0.0)
    ledger.write_gate_decision(
        identity_key=AGENT_ID,
        primitive_name=BUDGET_GATE,                     # must equal the PreNode's name
        estimate=estimate,
        gamma_threshold=ROBUST_GAMMA_DEFAULT_THRESHOLD,  # must equal the PreNode's threshold
        decision_id=current_decision["id"],
    )
    return estimate


async def under_hard_cap(candidate: dict[str, Any]) -> bool:
    holds = 0.0 < float(candidate.get("amount", 0.0)) <= HARD_CAP
    ledger.write_gate_decision(
        identity_key=AGENT_ID, primitive_name=CAP_GATE, allowed=holds, decision_id=current_decision["id"]
    )
    return holds


def main() -> None:
    adapter = CrewAIAdapter(identity_key=AGENT_ID)
    cap_gate = adapter.compile_invariant(Invariant(
        name=CAP_GATE,
        description=f"Amount must never exceed ${HARD_CAP:.0f}.",
        rule=under_hard_cap,
    ))
    budget_gate = adapter.compile_pre_node(PreNode(
        name=BUDGET_GATE,
        description="A refund must leave headroom in the remaining daily budget.",
        monitor=budget_headroom,
        gamma_threshold=ROBUST_GAMMA_DEFAULT_THRESHOLD,
    ))

    agent = Agent(
        role="Refund agent",
        goal="Process refund requests with the issue_refund tool.",
        backstory="You work on the support desk and always use issue_refund for refunds.",
        tools=[issue_refund],
        # No llm=: CrewAI uses the MODEL environment variable, or its own default.
    )
    task = Task(description="{request}", expected_output="One sentence saying what was done.", agent=agent)
    crew = Crew(agents=[agent], tasks=[task])

    # Gates run in list order before every issue_refund call: hard cap -> budget -> tool.
    VSLToolGate({"issue_refund": [cap_gate, budget_gate]}).install()

    for request in (
        "Refund $250 on order A-100.",    # within budget: refunded
        "Refund $480 on order B-200.",    # 500/480 = 1.04, not above 1.1: denied
        "Refund $5000 on order C-300.",   # above the hard cap: blocked
    ):
        current_decision["id"] = str(uuid.uuid4())
        print(f"\nUser: {request}")
        try:
            result = crew.kickoff(inputs={"request": request})
            print(f"Agent: {result}")
        except VSLGateDenied as denied:
            kind = "BLOCKED (hard cap)" if isinstance(denied.denial, InvariantViolation) else "DENIED (budget)"
            print(f"  {kind}: {denied.denial.reason}")
            # A denial is drift as far as audit() is concerned: record the block (PRE_NODE)
            # and, for a hard-cap breach, the Terminal State it ends in, as vsl-core's
            # check_decision() does. audit() then still lists the VERIFICATION and the
            # human-authorised transition a reviewer owes.
            ledger.write(
                LedgerEntryType.PRE_NODE,
                identity_key=AGENT_ID,
                decision_id=current_decision["id"],
                payload={"escalated_to": "refund-approvers", "reason": denied.denial.reason},
            )
            if isinstance(denied.denial, InvariantViolation):
                ledger.write(
                    LedgerEntryType.TERMINAL,
                    identity_key=AGENT_ID,
                    decision_id=current_decision["id"],
                    payload={"terminal_state": "refund-escalated", "reason": denied.denial.reason},
                )
        print(f"  Enforcement: {ledger.enforcement(current_decision['id']).value}")

    print("\nLedger intact:", ledger.verify_integrity())


if __name__ == "__main__":
    main()
