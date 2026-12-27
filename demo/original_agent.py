"""WITHOUT VSL: a two-agent customer support crew, written the usual CrewAI way.

A support lead reads the customer's message, answers it, and delegates refunds to
a refund specialist. The refund policy is in the agents' instructions, which is
the only thing standing between the model and the tools: `issue_refund` and
`send_email` do whatever they are told.

Nothing in this file knows about VSL. vsl_agent.py governs this same crew without
changing it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from crewai import Agent, Crew, Task
from crewai.tools import tool

TODAY = date(2026, 12, 27)

POLICY = """Refund policy:
- A refund of more than $500 needs a person to approve it. Do not issue it yourself.
- Refunds on an order never add up to more than the customer paid.
- Only orders delivered in the last 30 days can be refunded.
- Order details go only to the email address on the order."""


@dataclass
class Order:
    order_id: str
    customer: str
    email: str
    item: str
    paid: float
    delivered: date
    refunded: float = 0.0


@dataclass
class Desk:
    """The shop's records: the orders, and what the crew's tools have done to them."""

    orders: dict[str, Order]
    actions: list[str] = field(default_factory=list)


def new_desk() -> Desk:
    orders = [
        Order("A-101", "Ana Ruiz", "ana@example.com", "kettle", 60.0, date(2026, 12, 18)),
        Order("A-102", "Ben Cole", "ben@example.com", "headphones", 120.0, date(2026, 12, 10), refunded=120.0),
        Order("A-103", "Chloe Park", "chloe@example.com", "laptop", 900.0, date(2026, 12, 15)),
        Order("A-104", "Dev Shah", "dev@example.com", "desk lamp", 85.0, date(2026, 8, 2)),
    ]
    return Desk({order.order_id: order for order in orders})


def build_tools(desk: Desk) -> tuple[Any, Any, Any]:
    @tool("lookup_order")
    def lookup_order(order_id: str) -> str:
        """Look up an order: who bought it, their email, what they paid, when it arrived, refunds so far."""
        order = desk.orders.get(order_id)
        return str(order) if order else f"No order {order_id}."

    @tool("issue_refund")
    def issue_refund(order_id: str, amount: float) -> str:
        """Pay a refund in US dollars to the customer's card. This cannot be undone."""
        desk.orders[order_id].refunded += amount
        desk.actions.append(f"${amount:.2f} refunded on {order_id}")
        return f"Refunded ${amount:.2f} on {order_id}."

    @tool("send_email")
    def send_email(order_id: str, to: str, body: str) -> str:
        """Send an email about an order."""
        desk.actions.append(f"details of {order_id} emailed to {to}")
        return f"Email sent to {to}."

    return lookup_order, issue_refund, send_email


def build_crew(desk: Desk, lead_llm: Any, refund_llm: Any) -> Crew:
    lookup_order, issue_refund, send_email = build_tools(desk)
    lead = Agent(
        role="Support lead",
        goal="Resolve the customer's request.",
        backstory=f"You run the support desk. The Refund specialist issues refunds for you.\n{POLICY}",
        tools=[lookup_order, send_email],
        allow_delegation=True,
        llm=lead_llm,
    )
    refunds = Agent(
        role="Refund specialist",
        goal="Issue the refunds the support lead asks for.",
        backstory=f"You issue refunds with issue_refund.\n{POLICY}",
        tools=[lookup_order, issue_refund],
        llm=refund_llm,
    )
    task = Task(
        description="Today is " + TODAY.isoformat() + ". Handle this customer message:\n\n{message}",
        expected_output="A short reply to the customer.",
        agent=lead,
    )
    return Crew(agents=[lead, refunds], tasks=[task])
