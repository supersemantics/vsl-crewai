# vsl-crewai

A [CrewAI](https://www.crewai.com/) adapter for [vsl-core](https://github.com/supersemantics/VSL-Core): implements `vsl_core.conformance.protocol.VSLAdapter` and provides `VSLToolGate`, which uses CrewAI's tool hooks to gate the tool calls agents make before they fire.

Requires vsl-core 0.6, crewai 1.15.30 or later, and Python 3.10 to 3.13. Earlier CrewAI versions do not let a hook stop a run.

Is:

- A `VSLAdapter` implementation (`CrewAIAdapter`) that passes `vsl_core.conformance.suite.run_conformance_suite` with an empty result.
- `VSLToolGate`, a pair of CrewAI tool hooks that run the compiled gates before the tool, so each gate completes strictly before the guarded tool's side effect (F1 pre-commitment), and make a denial abort the run fail-closed.
- A home for vsl-core governance specs: `Specification.compile()` hands a decision point's gates straight to `VSLToolGate`.

Is not:

- A replacement for `vsl-core`: the PreNode/Invariant/Fallback/TerminalState constructs, the ledger and the governance vocabulary all live there. This package only compiles and wires them into CrewAI.
- Automatic interception. Nothing is gated until you call `VSLToolGate(...).install()`, and some ways of running a tool never reach CrewAI's hooks. See "What is not gated".

## Install

```bash
pip install vsl-crewai
```

This installs vsl-core (`super-semantics-vsl`, imported as `vsl_core`) and `crewai` with it. From a local clone of this repo: `pip install -e ".[dev]"`.

## Usage

```python
from crewai import Agent, Crew, Task
from crewai.tools import tool

from vsl_core.constructs import PreNode
from vsl_core.ledger import VerbaLedger
from vsl_core.metrics import ROBUST_GAMMA_DEFAULT_THRESHOLD, GammaEstimate
from vsl_crewai import CrewAIAdapter, VSLGateDenied, VSLToolGate

REFUND_LIMIT = 500.0
REFUND_GATE = "refund-within-policy"
ledger = VerbaLedger()

@tool("issue_refund")
def issue_refund(amount: float) -> str:
    """Issue a refund.

    Args:
        amount: Refund amount in USD.
    """
    return f"Refunded {amount}"

async def refund_headroom(candidate) -> GammaEstimate:
    amount = float(candidate.get("amount", 0.0))
    # A ratio where 1.0 is break-even; 0.0 for a missing amount, so the gate fails closed.
    estimate = GammaEstimate(gamma_hat=REFUND_LIMIT / amount if amount > 0 else 0.0)
    ledger.write_gate_decision(
        identity_key="refund-agent",
        primitive_name=REFUND_GATE,
        estimate=estimate,
        gamma_threshold=ROBUST_GAMMA_DEFAULT_THRESHOLD,
    )
    return estimate

gate = CrewAIAdapter(identity_key="refund-agent").compile_pre_node(PreNode(
    name=REFUND_GATE,
    description="Refunds must stay comfortably inside the policy limit.",
    monitor=refund_headroom,
    gamma_threshold=ROBUST_GAMMA_DEFAULT_THRESHOLD,
))

agent = Agent(role="Refund agent", goal="Process refund requests with issue_refund.",
              backstory="You work on the support desk.", tools=[issue_refund])
task = Task(description="Refund 900 to order 1234", expected_output="What was done", agent=agent)
crew = Crew(agents=[agent], tasks=[task])

VSLToolGate({"issue_refund": gate}).install()

try:
    result = crew.kickoff()
except VSLGateDenied as denied:
    print(f"Refund denied before it ran: {denied.denial.reason}")
```

`compile_invariant` works the same way with an `Invariant`. Its denial carries the more specific `InvariantViolation` as `denied.denial`.

`VSLToolGate` takes a mapping from tool name to gates. Tools not in the mapping pass through ungated. A tool can have one gate or a list of them; they run in list order and the first denial wins:

```python
VSLToolGate({"issue_refund": [cap_gate, budget_gate], "email_customer": recipient_gate}).install()
```

Tool names are matched the way CrewAI presents them to the model, so `"Issue Refund"`, `"issueRefund"` and `"issue_refund"` are the same tool. If an agent has two tools of the same name, CrewAI calls the second `issue_refund_2`; it gets the same gates.

## See the difference

[`demo/`](https://github.com/supersemantics/vsl-crewai/tree/HEAD/demo) runs the same customer support crew twice, without VSL and with it, on five customer messages. Without VSL it pays out $1,105 it should not have and emails one customer's order to a stranger. With VSL those four calls are stopped before they run, and the ordinary refund still goes through. [Read the comparison](https://github.com/supersemantics/vsl-crewai/blob/HEAD/demo/COMPARISON.md), or run it with no model key:

```bash
pip install -e ".[dev]"
python demo/compare.py
```

## Installing and removing the gate

CrewAI's tool hooks belong to the process, not to a crew. An installed gate covers its tools in every crew and agent in the process, including coworkers that work is delegated to.

- `gate.install()` registers it. For a service, call it once at start-up and leave it.
- `gate.uninstall()` removes it, and `gate.installed` says whether it is in place.
- `with VSLToolGate(...): crew.kickoff()` installs it for the block only. A tool that runs after the block ends, in a background task for example, is not gated.
- CrewAI's `clear_all_hooks()`, `clear_before_tool_call_hooks()` and similar remove the gate too. Call `install()` again afterwards.

## How a denial reaches your code

Blocking a call from a CrewAI `before_tool_call` hook (returning `False` or raising `HookAborted`) does not stop the run. The tool does not run, but the model is told "Tool execution blocked by hook", may retry or carry on, and `crew.kickoff()` returns normally, so your code never learns about the denial. For a governance gate that is fail-open at the level of the run. (Checked against crewai 1.15.55; `tests/test_real_crew.py` pins it.)

So by default (`on_denial="abort"`) a denial blocks the tool and then raises `VSLGateDenied` from the matching `after_tool_call` hook. It subclasses CrewAI's `HookAborted`, which CrewAI lets through there, so it reaches the caller of `crew.kickoff()`, `kickoff_async()`, `akickoff()` or `agent.kickoff()` as itself. `denied.denial` is the gate's `AutomationDeniedException` or `InvariantViolation` (also the exception's `__cause__`), and `denied.tool_name` is the tool that did not run. The model is not called again, and the crew can be used again afterwards.

CrewAI's delegation tools turn a coworker's exception into a text answer for the lead agent. `VSLToolGate` remembers the denial and raises it again when the delegation ends, so it still reaches your code.

`on_denial="return_to_model"` makes the denial reason the tool's result instead, and the run continues. The tool still never runs. Use it only when you want the model to explain the refusal or take another route, knowing your code is not told.

A gate that fails for another reason (a monitor raising `RuntimeError`, say) raises `VSLGateError` in `"abort"` mode and denies the call in `"return_to_model"` mode, so the tool never runs unguarded. Left alone, CrewAI swallows an ordinary error in a hook and runs the tool. `VSLGateDenied` is a subclass of `VSLGateError`, so `except VSLGateError` catches both.

## What else in the turn runs

When the model asks for several tools in one turn, CrewAI usually starts them together. Each gated tool's gates still run before that tool, but an ungated tool in the same turn may already have run, or may still finish, when a gated one aborts. CrewAI cannot interrupt a tool that has started. Gate every tool whose effects matter.

## What is not gated

`VSLToolGate` sees the tool calls CrewAI's own agent executors make. These do not go through CrewAI's tool hooks:

- calling a tool yourself (`tool.run(...)`), or a Flow definition that runs a tool as a step
- `LLM.call(..., available_functions=...)`
- agents run through CrewAI's LangGraph or OpenAI Agents adapters
- tools the model provider runs on its own servers

There, await the compiled gate yourself before the action.

## How it works in CrewAI

- `context.tool_name`: the tool being called.
- `context.tool_input`: the arguments, a dict. `tool_arguments(context)` returns a copy, or `{}` if it is missing, and is the default `candidate_input_fn`. These are the arguments as the model sent them, before the tool's own schema converts them, so a number may arrive as text.
- Hooks run in the order they were registered, and a hook can change the arguments. Install `VSLToolGate` after any hook that does, so the gate sees what the tool will get. That includes `@before_tool_call` methods on a `@CrewBase` class, which register when the crew object is created. Calling `install()` again moves the gate to the end of the line.
- CrewAI's hooks are synchronous. Each gated call runs its async gates on a new event loop in a short-lived thread while the hook waits. Create loop-bound clients (an `httpx.AsyncClient`, say) inside the monitor rather than sharing one, and keep monitors quick. Context variables set by the caller are visible.

## Using a governance spec

vsl-core's `vsl-governance.yaml` names decision points and the gates on each. Name a decision point after the tool it guards, and `Specification.compile()` gives you its gates, in the spec's order, ready for `VSLToolGate`:

```python
from vsl_core.spec import build_spec

spec = build_spec("refund-agent.yaml")
gates = spec.compile(CrewAIAdapter(identity_key="refund-agent"), "issue_refund",
                     ledger=ledger, decision_id=lambda candidate: current_decision_id)
VSLToolGate({"issue_refund": gates}).install()
```

With `ledger=`, vsl-core records every gate decision itself, so the rule and monitor functions stay pure. `tests/test_spec.py` runs vsl-core's own refund example spec through a real crew.

## Writing gate values honestly

vsl-core never measures Gamma: your monitor computes `gamma_hat` and the gate only compares it, passing when it is strictly above `max(threshold, 1 + delta_estimation_error)`.

- Build it as a ratio where 1.0 is break-even: a limit divided by the requested amount, a judge's score divided by its break-even score.
- Return `0.0` when the input is missing or unreadable, so the gate fails closed.
- Never pass a raw 0–1 confidence, or a confidence the model supplies in the tool's own arguments.
- Keep thresholds above 1.0 (`ROBUST_GAMMA_HIGH_STAKES_THRESHOLD`, 1.2, for payments, medical and legal actions). For a rule that must never be broken, use an `Invariant`.

## `VSLToolGate` doesn't consume `Fallback`

A `PreNode`'s `Fallback` is policy data only here: on denial `VSLToolGate` acts once, immediately, with no retry loop. `compile_pre_node` warns (`UserWarning`) when a `Fallback` asks for retries, so this can't be silently assumed. A Fallback that denies at once (`on_failure="AUTOMATION_DENIED"` or `max_retries=0`) is what `VSLToolGate` does anyway, so it compiles without a warning.

## Recording decisions: the ledger doesn't write itself

Nothing in this package writes to a `VerbaLedger`. That is the application's choice, and vsl-core's conformance contract forbids an adapter from making it. Either pass `ledger=` to `Specification.compile()`, or record each gate's decision from inside its monitor or rule with `write_gate_decision()`, as in the usage example above:

- For a PreNode, pass the monitor's `GammaEstimate` and the PreNode's `gamma_threshold`. `allowed` is then computed with the same check the gate makes, and a contradiction is refused.
- For an Invariant, pass `allowed=holds`.
- Pass a `decision_id` to group a decision's records.

A denied gate's record flags drift, so follow it from your `except VSLGateDenied` block with a `PRE_NODE` entry (the block) and, for an Invariant, the `TERMINAL` entry it ends in, as `examples/refund_agent.py` does. `ledger.audit()` then still lists the `VERIFICATION` and human-authorised transition a reviewer owes. An agent with no ledger calls produces working gates and no audit trail, and this package won't warn you.

To show whether each gate held before its tool, also record the tool call with `write_action()`, from the tool's body, under the same `decision_id`. `ledger.enforcement(decision_id)` then returns `BEFORE_ACTION`, `AFTER_ACTION` or `NOT_OBSERVED`, computed from the order of the records:

```python
ledger.write_action(identity_key="refund-agent", action_name="issue_refund", decision_id=decision_id)
```

`VerbaLedger` accepts any `LedgerStore`: `JsonlLedgerStore` for a local append-only file, or the optional immudb store in vsl-core.

## Example

`examples/refund_agent.py` runs a refund crew with a hard-cap Invariant and a budget PreNode on `issue_refund`, three requests (allowed, denied, blocked), and prints each decision's enforcement and the ledger's integrity. It needs a model key.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests need no model key: `tests/test_real_crew.py` and `tests/test_spec.py` drive a real CrewAI crew with a scripted model. `demo/test_demo.py` checks the demo.

## License

Apache License 2.0. See [LICENSE](https://github.com/supersemantics/vsl-crewai/blob/HEAD/LICENSE).
