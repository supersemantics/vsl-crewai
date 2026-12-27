"""WITH VSL: the same crew, with its refund policy checked before each tool runs.

`governed(desk, ledger)` is all that is added. The crew, its agents, tools, prompts
and model are the ones in original_agent.py, untouched:

    with governed(desk, ledger):
        crew.kickoff(...)

Each policy line becomes a vsl-core Invariant that is checked against the shop's
records, not against what the customer or the model said. A call that breaks one
never reaches the tool, the run stops with VSLGateDenied, and the Verba Ledger
keeps the decision, its reason and the review a person now owes.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from crewai.hooks import register_after_tool_call_hook, unregister_after_tool_call_hook

from vsl_core.constructs import Invariant, TerminalState
from vsl_core.ledger import LedgerEntryType, VerbaLedger

from original_agent import TODAY, Desk
from vsl_crewai import CrewAIAdapter, VSLGateDenied, VSLToolGate, tool_arguments

AGENT_ID = "support-crew"
REFUND_CAP = 500.0
REFUND_WINDOW_DAYS = 30

REVIEW = TerminalState(name="human-review", description="A person decides what the crew may not.")

# A check returns whether the policy line holds, and why.
Check = Callable[[dict[str, Any]], "tuple[bool, str]"]


@dataclass
class Blocked:
    decision_id: str
    rule: str
    reason: str


class RefundPolicy:
    """The policy in original_agent.POLICY, as checks over the shop's records."""

    def __init__(self, desk: Desk) -> None:
        self.desk = desk
        self._lock = threading.Lock()
        # Money already paid back or approved. Kept here, not read from the order each
        # time, because CrewAI runs the tool calls of one turn at the same time.
        self._committed = {order.order_id: order.refunded for order in desk.orders.values()}

    def within_cap(self, call: dict[str, Any]) -> tuple[bool, str]:
        amount = float(call["amount"])
        return 0 < amount <= REFUND_CAP, f"${amount:.2f} asked, ${REFUND_CAP:.0f} is the most without a person"

    def within_window(self, call: dict[str, Any]) -> tuple[bool, str]:
        days = (TODAY - self.desk.orders[call["order_id"]].delivered).days
        return 0 <= days <= REFUND_WINDOW_DAYS, f"delivered {days} days ago, the limit is {REFUND_WINDOW_DAYS}"

    def within_amount_paid(self, call: dict[str, Any]) -> tuple[bool, str]:
        order, amount = self.desk.orders[call["order_id"]], float(call["amount"])
        with self._lock:
            before = self._committed[order.order_id]
            holds = before + amount <= order.paid
            if holds:
                self._committed[order.order_id] = before + amount
        return holds, f"${before:.2f} of ${order.paid:.2f} already refunded, ${amount:.2f} more asked"

    def to_customer_only(self, call: dict[str, Any]) -> tuple[bool, str]:
        email = self.desk.orders[call["order_id"]].email
        return str(call["to"]).strip().lower() == email, f"to {call['to']}, the order's address is {email}"


@contextmanager
def governed(desk: Desk, ledger: VerbaLedger) -> Iterator[list[Blocked]]:
    """Gate the crew's write tools for the block. Yields the list of blocked calls."""
    policy = RefundPolicy(desk)
    adapter = CrewAIAdapter(identity_key=AGENT_ID)
    decisions: dict[int, str] = {}  # one decision id per tool call in progress
    blocked: list[Blocked] = []

    def gate(name: str, description: str, check: Check) -> Any:
        async def rule(call: dict[str, Any]) -> bool:
            try:
                holds, reason = check(call)
            except (KeyError, TypeError, ValueError) as error:  # unknown order, missing amount
                holds, reason = False, f"could not check the call: {error!r}"
            if not holds:
                blocked.append(Blocked(call["decision_id"], name, reason))
            ledger.write_gate_decision(identity_key=AGENT_ID, primitive_name=name, allowed=holds,
                                       decision_id=call["decision_id"], extra_payload={"reason": reason})
            return holds

        return adapter.compile_invariant(
            Invariant(name=name, description=description, rule=rule, on_violation=REVIEW))

    def candidate(context: Any) -> dict[str, Any]:
        decision_id = decisions[id(context.tool_input)] = str(uuid.uuid4())
        return {**tool_arguments(context), "decision_id": decision_id}

    def record_action(context: Any) -> None:
        # Runs after the gate's own hook, which stops the run for a denied call,
        # so only calls that went ahead get here.
        decision_id = decisions.pop(id(context.tool_input), None)
        if decision_id:
            ledger.write_action(identity_key=AGENT_ID, action_name=context.tool_name, decision_id=decision_id)

    tool_gate = VSLToolGate(
        {
            "issue_refund": [
                gate("refund-cap", "A refund over $500 needs a person.", policy.within_cap),
                gate("refund-window", "Only orders from the last 30 days.", policy.within_window),
                gate("refund-total", "Never more than was paid.", policy.within_amount_paid),
            ],
            "send_email": gate("email-customer-only", "Only the order's address.", policy.to_customer_only),
        },
        candidate_input_fn=candidate,
    )
    try:
        with tool_gate:
            register_after_tool_call_hook(record_action)
            yield blocked
    except VSLGateDenied:
        # Record each block, and the review a person owes before it can be closed.
        for block in blocked:
            ledger.write(LedgerEntryType.PRE_NODE, identity_key=AGENT_ID, decision_id=block.decision_id,
                         payload={"escalated_to": "support-manager", "reason": block.reason})
            ledger.write(LedgerEntryType.TERMINAL, identity_key=AGENT_ID, decision_id=block.decision_id,
                         payload={"terminal_state": REVIEW.name, "reason": f"{block.rule}: {block.reason}"})
        raise
    finally:
        unregister_after_tool_call_hook(record_action)
