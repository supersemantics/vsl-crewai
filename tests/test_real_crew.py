"""End-to-end through a real CrewAI crew, no credentials: a scripted model asks
for tool calls, CrewAI's own executor runs the hooks, and the tests check what
the tool, the model and the caller each see.
"""

from __future__ import annotations

import pytest
from crewai import Crew, Process, Task
from crewai.hooks import register_before_tool_call_hook
from crewai.tools import tool

from vsl_core.constructs import Invariant, PreNode
from vsl_core.exceptions import InvariantViolation
from vsl_core.ledger import Enforcement, VerbaLedger
from vsl_core.metrics import ROBUST_GAMMA_DEFAULT_THRESHOLD, GammaEstimate

from vsl_crewai import CrewAIAdapter, VSLGateDenied, VSLGateError, VSLToolGate

from .scripted_model import ScriptedLLM, make_agent, make_crew

REFUND_LIMIT = 500.0


def _refund_tool(executed: list, ledger: VerbaLedger | None = None, decision_id: str | None = None):
    @tool("Issue Refund")
    def issue_refund(amount: float) -> str:
        """Issue a refund."""
        executed.append(amount)
        if ledger is not None:
            ledger.write_action(identity_key="refund-agent", action_name="issue_refund", decision_id=decision_id)
        return f"REFUNDED {amount}"

    return issue_refund


def _lookup_tool(looked_up: list):
    @tool("lookup_order")
    def lookup_order(order_id: str) -> str:
        """Look up an order."""
        looked_up.append(order_id)
        return "order"

    return lookup_order


def _headroom_gate(ledger: VerbaLedger | None = None, decision_id: str | None = None):
    async def headroom(candidate) -> GammaEstimate:
        value = float(candidate.get("amount", 0.0))
        estimate = GammaEstimate(gamma_hat=REFUND_LIMIT / value if value > 0 else 0.0)
        if ledger is not None:
            ledger.write_gate_decision(
                identity_key="refund-agent", primitive_name="refund-within-policy", estimate=estimate,
                gamma_threshold=ROBUST_GAMMA_DEFAULT_THRESHOLD, decision_id=decision_id,
            )
        return estimate

    return CrewAIAdapter(identity_key="refund-agent").compile_pre_node(
        PreNode(name="refund-within-policy", description="Refunds stay inside the limit.", monitor=headroom)
    )


def _refund(amount: float) -> list:
    return [[("issue_refund", {"amount": amount})]]


@pytest.fixture(params=[True, False], ids=["function-calling", "react-text"])
def native(request) -> bool:
    return request.param


def test_allowed_call_runs_the_tool(native):
    executed: list = []
    llm = ScriptedLLM(_refund(100.0), native=native)
    with VSLToolGate({"Issue Refund": _headroom_gate()}):
        result = make_crew(make_agent(llm, [_refund_tool(executed)])).kickoff()
    assert executed == [100.0]
    assert result.raw == "done"
    assert "REFUNDED 100.0" in llm.last_messages


def test_denied_call_aborts_the_run_and_never_runs_the_tool(native):
    executed: list = []
    llm = ScriptedLLM(_refund(900.0), native=native)
    with VSLToolGate({"issue_refund": _headroom_gate()}), pytest.raises(VSLGateDenied) as info:
        make_crew(make_agent(llm, [_refund_tool(executed)])).kickoff()
    assert executed == []
    assert llm.model_calls == 1  # the model was never handed a result to carry on from
    assert info.value.denial.identity_key == "refund-agent"
    assert info.value.tool_name == "issue_refund"


@pytest.mark.parametrize("method", ["kickoff_async", "akickoff"])
async def test_denied_call_aborts_async_kickoffs_too(native, method):
    executed: list = []
    crew = make_crew(make_agent(ScriptedLLM(_refund(900.0), native=native), [_refund_tool(executed)]))
    with VSLToolGate({"issue_refund": _headroom_gate()}), pytest.raises(VSLGateDenied):
        await getattr(crew, method)()
    assert executed == []


def test_denied_call_aborts_an_agent_run_without_a_crew(native):
    executed: list = []
    agent = make_agent(ScriptedLLM(_refund(900.0), native=native), [_refund_tool(executed)])
    with VSLToolGate({"issue_refund": _headroom_gate()}), pytest.raises(VSLGateDenied):
        agent.kickoff("refund")
    assert executed == []


def test_denied_call_aborts_an_async_task():
    executed: list = []
    agent = make_agent(ScriptedLLM(_refund(900.0)), [_refund_tool(executed)])
    with VSLToolGate({"issue_refund": _headroom_gate()}), pytest.raises(VSLGateDenied):
        make_crew(agent, async_execution=True).kickoff()
    assert executed == []


def test_return_to_model_hands_the_model_the_reason_and_the_run_continues(native):
    executed: list = []
    llm = ScriptedLLM(_refund(900.0), native=native)
    with VSLToolGate({"issue_refund": _headroom_gate()}, on_denial="return_to_model"):
        result = make_crew(make_agent(llm, [_refund_tool(executed)])).kickoff()
    assert executed == []
    assert result.raw == "done"
    assert "DENIED: " in llm.last_messages and "refund-within-policy" in llm.last_messages


def test_broken_gate_never_lets_the_tool_run(native):
    """CrewAI on its own swallows an ordinary error in a hook and runs the tool."""
    executed: list = []

    async def broken(_candidate):
        raise RuntimeError("monitor down")

    crew = make_crew(make_agent(ScriptedLLM(_refund(1.0), native=native), [_refund_tool(executed)]))
    with VSLToolGate({"issue_refund": broken}), pytest.raises(VSLGateError):
        crew.kickoff()
    assert executed == []


def test_crewai_runs_the_tool_when_an_ordinary_hook_fails():
    """Pins the behaviour the README warns about."""
    executed: list = []

    def broken_hook(_context):
        raise RuntimeError("hook down")

    register_before_tool_call_hook(broken_hook)
    make_crew(make_agent(ScriptedLLM(_refund(1.0)), [_refund_tool(executed)])).kickoff()
    assert executed == [1.0]


def test_a_blocking_hook_alone_does_not_stop_the_run():
    """Pins the behaviour the README warns about."""
    llm = ScriptedLLM(_refund(1.0))
    register_before_tool_call_hook(lambda _context: False)
    result = make_crew(make_agent(llm, [_refund_tool([])])).kickoff()
    assert result.raw == "done"
    assert "blocked by hook" in llm.last_messages


def test_crew_can_be_used_again_after_an_abort():
    executed: list = []
    crew = make_crew(make_agent(ScriptedLLM(_refund(900.0)), [_refund_tool(executed)]))
    with VSLToolGate({"issue_refund": _headroom_gate()}):
        with pytest.raises(VSLGateDenied):
            crew.kickoff()
        assert crew.kickoff().raw == "done"
    assert executed == []


@pytest.mark.parametrize("amount, expected_executed", [(100.0, [100.0]), (900.0, [])])
def test_ledger_shows_the_gate_held_before_the_tool(amount, expected_executed):
    ledger = VerbaLedger()
    decision_id = f"refund-{amount}"
    executed: list = []
    crew = make_crew(make_agent(ScriptedLLM(_refund(amount)), [_refund_tool(executed, ledger, decision_id)]))
    with VSLToolGate({"issue_refund": _headroom_gate(ledger, decision_id)}):
        if expected_executed:
            crew.kickoff()
        else:
            with pytest.raises(VSLGateDenied):
                crew.kickoff()
    assert executed == expected_executed
    assert ledger.enforcement(decision_id) == Enforcement.BEFORE_ACTION
    assert ledger.verify_integrity()


def test_invariant_denial_reaches_the_caller_as_its_specific_type():
    async def under_cap(candidate) -> bool:
        return float(candidate.get("amount", 0.0)) <= REFUND_LIMIT

    gate = CrewAIAdapter().compile_invariant(Invariant(name="refund-hard-cap", description="d", rule=under_cap))
    executed: list = []
    crew = make_crew(make_agent(ScriptedLLM(_refund(5000.0)), [_refund_tool(executed)]))
    with VSLToolGate({"issue_refund": gate}), pytest.raises(VSLGateDenied) as info:
        crew.kickoff()
    assert isinstance(info.value.denial, InvariantViolation)
    assert executed == []


def test_other_tools_in_the_turn_run_when_every_gate_allows():
    executed: list = []
    looked_up: list = []
    llm = ScriptedLLM([[("lookup_order", {"order_id": "1234"}), ("issue_refund", {"amount": 50.0})]])
    with VSLToolGate({"issue_refund": _headroom_gate()}):
        make_crew(make_agent(llm, [_lookup_tool(looked_up), _refund_tool(executed)])).kickoff()
    assert (looked_up, executed) == (["1234"], [50.0])


def test_parallel_calls_in_one_turn_are_each_gated():
    executed: list = []
    llm = ScriptedLLM([[("issue_refund", {"amount": 900.0}), ("issue_refund", {"amount": 901.0})]])
    with VSLToolGate({"issue_refund": _headroom_gate()}), pytest.raises(VSLGateDenied):
        make_crew(make_agent(llm, [_refund_tool(executed)])).kickoff()
    assert executed == []


def test_two_tools_with_the_same_name_are_both_gated():
    executed: list = []
    llm = ScriptedLLM([[("issue_refund_2", {"amount": 900.0})]])
    tools = [_refund_tool([]), _refund_tool(executed)]
    with VSLToolGate({"issue_refund": _headroom_gate()}), pytest.raises(VSLGateDenied):
        make_crew(make_agent(llm, tools)).kickoff()
    assert executed == []


def test_the_planning_executors_tool_path_is_gated_too():
    """Agents that plan first run tools through this function instead."""
    from crewai.utilities.agent_utils import execute_single_native_tool_call

    executed: list = []
    refund = _refund_tool(executed)
    for name in ("issue_refund", "issue_refund_2"):
        call = {"id": "c1", "type": "function", "function": {"name": name, "arguments": '{"amount": 900.0}'}}
        with VSLToolGate({"issue_refund": _headroom_gate()}), pytest.raises(VSLGateDenied):
            execute_single_native_tool_call(
                call, available_functions={name: refund.run}, original_tools=[refund],
                structured_tools=[refund.to_structured_tool()],
                tools_handler=None, agent=None, task=None, crew=None, event_source=None,
            )
    assert executed == []


def test_a_hook_installed_before_the_gate_changes_what_the_gate_sees():
    """Pins the ordering the README describes: hooks run in registration order."""
    seen: list = []

    async def recording(candidate):
        seen.append(candidate)

    def double_amount(context) -> None:
        context.tool_input["amount"] *= 2

    register_before_tool_call_hook(double_amount)
    executed: list = []
    with VSLToolGate({"issue_refund": recording}):
        make_crew(make_agent(ScriptedLLM(_refund(10.0)), [_refund_tool(executed)])).kickoff()
    assert seen == [{"amount": 20.0}]
    assert executed == [20.0]


DELEGATE = [("delegate_work_to_coworker",
             {"task": "Refund it", "context": "Order 1234", "coworker": "Refund agent"})]


@pytest.mark.parametrize("hierarchical", [False, True])
def test_a_delegated_coworkers_denial_reaches_the_caller(native, hierarchical):
    executed: list = []
    lead_llm = ScriptedLLM([DELEGATE], native=native)
    worker = make_agent(ScriptedLLM(_refund(900.0), native=native), [_refund_tool(executed)])
    lead = make_agent(lead_llm, [], role="Lead", allow_delegation=True)
    if hierarchical:
        crew = Crew(agents=[worker], tasks=[Task(description="Refund", expected_output="An answer")],
                    process=Process.hierarchical, manager_agent=lead)
    else:
        crew = make_crew(lead, worker)
    with VSLToolGate({"issue_refund": _headroom_gate()}), pytest.raises(VSLGateDenied) as info:
        crew.kickoff()
    assert executed == []
    assert info.value.tool_name == "issue_refund"
    assert lead_llm.model_calls == 1


def test_an_uninstalled_gate_gates_nothing():
    executed: list = []
    gate = VSLToolGate({"issue_refund": _headroom_gate()}).install()
    gate.uninstall()
    make_crew(make_agent(ScriptedLLM(_refund(900.0)), [_refund_tool(executed)])).kickoff()
    assert executed == [900.0]
