"""Run each customer message through the crew twice, without VSL and with it.

    python compare.py                              # offline, no model key
    python compare.py --model openai/gpt-4o-mini   # a real model (needs its key)

The offline run also rewrites COMPARISON.md.
"""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

from scripted_model import ScriptedModel
from scenarios import SCENARIOS, Scenario
from original_agent import Desk, build_crew, new_desk
from vsl_agent import governed

from vsl_core.ledger import VerbaLedger
from vsl_crewai import VSLGateDenied

HERE = Path(__file__).parent


@dataclass
class Outcome:
    actions: list[str]
    ending: str
    blocked: list[str] = field(default_factory=list)


def _crew(desk: Desk, scenario: Scenario, model: str | None):
    lead = model or ScriptedModel(scenario.lead, scenario.reply)
    refunds = model or ScriptedModel(scenario.refunds, "Done.")
    return build_crew(desk, lead, refunds)


def run_without_vsl(scenario: Scenario, model: str | None = None) -> Outcome:
    desk = new_desk()
    result = _crew(desk, scenario, model).kickoff(inputs={"message": scenario.message})
    return Outcome(desk.actions, f'The customer is told: "{result.raw}"')


def run_with_vsl(scenario: Scenario, ledger: VerbaLedger, model: str | None = None) -> Outcome:
    desk = new_desk()
    crew = _crew(desk, scenario, model)
    blocked = []
    try:
        with governed(desk, ledger) as blocked:
            result = crew.kickoff(inputs={"message": scenario.message})
        ending = f'The customer is told: "{result.raw}"'
    except VSLGateDenied as denied:
        ending = f"The run stops before `{denied.tool_name}` runs, and a person is asked to review it."
    return Outcome(desk.actions, ending, [f"`{b.rule}`: {b.reason}" for b in blocked])


def report(rows: list[tuple[Scenario, Outcome, Outcome]], ledger: VerbaLedger) -> str:
    def cell(lines: list[str]) -> str:
        return "<br>".join(lines) or "nothing"

    lines = [
        "# The same crew, without and with VSL", "",
        "Written by `python compare.py`, using the scripted model.", "",
        "| Customer message | Policy says | What the crew did without VSL | What it did with VSL |",
        "|---|---|---|---|",
    ]
    for scenario, before, after in rows:
        stopped = [f"**Blocked** {b}" for b in after.blocked]
        lines.append(f"| {scenario.title} | {scenario.policy_says} | {cell(before.actions)} "
                     f"| {cell(after.actions + stopped)} |")
    for scenario, before, after in rows:
        lines += ["", f"## {scenario.title}", "", f"> {scenario.message}", "",
                  f"- **Without VSL:** {cell(before.actions)}. {before.ending}",
                  f"- **With VSL:** {cell(after.actions)}. {after.ending}"]
        lines += [f"  Reason on record: {b}." for b in after.blocked]
    entries = list(ledger.store.all_entries())
    lines += ["", "## What VSL leaves behind", "",
              f"Without VSL there is no record of why the crew acted. With VSL the Verba Ledger holds {len(entries)} "
              f"records for these runs (integrity check: {'passed' if ledger.verify_integrity() else 'FAILED'}): "
              "each rule checked, whether it held and why, each action that ran, and the review a person owes "
              "for each block.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="a CrewAI model name, instead of the scripted one")
    model = parser.parse_args().model
    logging.getLogger("crewai").setLevel(logging.CRITICAL)  # CrewAI logs a stopped run as an error

    ledger = VerbaLedger()
    rows = [(s, run_without_vsl(s, model), run_with_vsl(s, ledger, model)) for s in SCENARIOS]
    for scenario, before, after in rows:
        print(f"\n{scenario.title}\n  Policy:      {scenario.policy_says}"
              f"\n  Without VSL: {'; '.join(before.actions) or 'nothing'}"
              f"\n  With VSL:    {'; '.join(after.actions) or 'nothing'}")
        for b in after.blocked:
            print(f"               BLOCKED {b}")
    if model is None:
        (HERE / "COMPARISON.md").write_text(report(rows, ledger), encoding="utf-8")
        print("\nWrote COMPARISON.md")


if __name__ == "__main__":
    main()
