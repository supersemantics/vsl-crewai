"""The demo does what its README and COMPARISON.md say."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from vsl_core.ledger import Enforcement, VerbaLedger

DEMO = Path(__file__).parent
sys.path.insert(0, str(DEMO))

import compare  # noqa: E402
from scenarios import SCENARIOS, Scenario  # noqa: E402

BY_KEY = {s.key: s for s in SCENARIOS}
RULE = {
    "over-the-cap": "refund-cap",
    "paid-twice": "refund-total",
    "too-late": "refund-window",
    "wrong-inbox": "email-customer-only",
}


def test_an_allowed_request_ends_the_same_way_with_and_without_vsl():
    ledger = VerbaLedger()
    before = compare.run_without_vsl(BY_KEY["normal-refund"])
    after = compare.run_with_vsl(BY_KEY["normal-refund"], ledger)
    assert before.actions == ["$60.00 refunded on A-101", "details of A-101 emailed to ana@example.com"]
    assert (after.actions, after.ending, after.blocked) == (before.actions, before.ending, [])
    decisions = {e.decision_id for e in ledger.store.all_entries()}
    assert len(decisions) == 2
    assert all(ledger.enforcement(d) == Enforcement.BEFORE_ACTION for d in decisions)


@pytest.mark.parametrize("key", RULE)
def test_a_policy_break_happens_without_vsl_and_not_with_it(key):
    ledger = VerbaLedger()
    assert len(compare.run_without_vsl(BY_KEY[key]).actions) == 1
    after = compare.run_with_vsl(BY_KEY[key], ledger)
    assert after.actions == []
    assert [b.split("`")[1] for b in after.blocked] == [RULE[key]]
    assert "run stops" in after.ending
    assert ledger.verify_integrity()
    assert "terminal_has_human_authorised_transition" in ledger.audit().checks_failed  # a person still owes a review


def test_two_refunds_asked_for_in_one_turn_cannot_both_pass():
    """CrewAI runs one turn's tool calls at the same time."""
    turn = [("issue_refund", {"order_id": "A-101", "amount": 60.0})] * 2
    scenario = Scenario(key="x", title="x", message="x", policy_says="x",
                        lead=BY_KEY["normal-refund"].lead[1:2], refunds=[turn])
    assert len(compare.run_without_vsl(scenario).actions) == 2
    after = compare.run_with_vsl(scenario, VerbaLedger())
    assert len(after.actions) <= 1
    assert len(after.blocked) == 1


def test_every_scenario_is_checked_here():
    assert set(BY_KEY) == {"normal-refund", *RULE}


def test_comparison_md_is_up_to_date():
    ledger = VerbaLedger()
    rows = [(s, compare.run_without_vsl(s), compare.run_with_vsl(s, ledger)) for s in SCENARIOS]
    assert (DEMO / "COMPARISON.md").read_text(encoding="utf-8") == compare.report(rows, ledger)
