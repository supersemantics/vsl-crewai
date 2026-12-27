"""Unit tests for VSLToolGate through CrewAI's own hook runner, with no agent.

tests/test_real_crew.py covers a real CrewAI crew.
"""

from __future__ import annotations

import asyncio
import contextvars
import warnings

import pytest
from crewai.hooks import HookAborted, get_after_tool_call_hooks, get_before_tool_call_hooks
from crewai.hooks.tool_hooks import (
    ToolCallHookContext,
    run_after_tool_call_hooks,
    run_before_tool_call_hooks,
)

from vsl_core.constructs import Fallback, Invariant, PreNode
from vsl_core.exceptions import AutomationDeniedException, InvariantViolation
from vsl_core.metrics import GammaEstimate

from vsl_crewai import CrewAIAdapter, VSLGateDenied, VSLGateError, VSLToolGate, tool_arguments

_adapter = CrewAIAdapter(identity_key="refund-agent")


class _Tool:
    def __init__(self, name):
        self.name = name


def _context(name: str, arguments=None, tool=None) -> ToolCallHookContext:
    return ToolCallHookContext(tool_name=name, tool_input=arguments if arguments is not None else {}, tool=tool)


def _call(context: ToolCallHookContext) -> tuple[bool, str | None]:
    """What CrewAI does around a tool: (did the tool run, the result the model gets)."""
    blocked = run_before_tool_call_hooks(context)
    context.tool_result = "blocked by CrewAI" if blocked else "ran"
    return not blocked, run_after_tool_call_hooks(context)


async def _sufficient(_: object) -> GammaEstimate:
    return GammaEstimate(gamma_hat=5.0)


async def _insufficient(_: object) -> GammaEstimate:
    return GammaEstimate(gamma_hat=0.1)


async def _passing(_: object) -> bool:
    return True


async def _failing(_: object) -> bool:
    return False


async def _broken(_candidate):
    raise RuntimeError("monitor down")


def _pre_node(monitor) -> PreNode:
    return PreNode(name="test-pre-node", description="test", monitor=monitor, gamma_threshold=1.1)


def _invariant(rule) -> Invariant:
    return Invariant(name="test-invariant", description="test", rule=rule)


def test_passing_gate_lets_the_tool_run():
    with VSLToolGate({"refund": _adapter.compile_pre_node(_pre_node(_sufficient))}):
        assert _call(_context("refund")) == (True, "ran")


def test_denial_blocks_the_tool_then_aborts():
    context = _context("refund")
    with VSLToolGate({"refund": _adapter.compile_pre_node(_pre_node(_insufficient))}):
        assert run_before_tool_call_hooks(context) is True
        with pytest.raises(VSLGateDenied) as info:
            run_after_tool_call_hooks(context)
    assert isinstance(info.value, HookAborted)
    assert isinstance(info.value.__cause__, AutomationDeniedException)
    assert info.value.denial is info.value.original_exception
    assert info.value.denial.identity_key == "refund-agent"
    assert info.value.tool_name == "refund"
    assert "refund" in str(info.value)
    assert info.value.reason == str(info.value)


def test_invariant_denial_keeps_its_specific_type():
    with VSLToolGate({"refund": _adapter.compile_invariant(_invariant(_failing))}):
        with pytest.raises(VSLGateDenied) as info:
            _call(_context("refund"))
    assert isinstance(info.value.denial, InvariantViolation)
    assert info.value.denial.invariant_name == "test-invariant"


def test_return_to_model_gives_the_reason_without_raising():
    gate = _adapter.compile_pre_node(_pre_node(_insufficient))
    with VSLToolGate({"refund": gate}, on_denial="return_to_model"):
        ran, result = _call(_context("refund"))
    assert not ran
    assert result.startswith("DENIED: ") and "test-pre-node" in result


def test_ungated_tools_pass_through_without_running_gates():
    calls: list = []

    async def recording(candidate):
        calls.append(candidate)

    with VSLToolGate({"refund": recording}):
        assert _call(_context("lookup_order")) == (True, "ran")
    assert calls == []


def test_gates_run_in_order_and_the_first_denial_wins():
    order: list[str] = []

    def recording(name, inner):
        async def gate(candidate):
            order.append(name)
            await inner(candidate)
        return gate

    cap = recording("cap", _adapter.compile_invariant(_invariant(_failing)))
    budget = recording("budget", _adapter.compile_pre_node(_pre_node(_sufficient)))
    with VSLToolGate({"refund": [cap, budget]}), pytest.raises(VSLGateDenied):
        _call(_context("refund"))
    assert order == ["cap"]


def test_gate_sees_tool_arguments_and_accepts_name_gate_pairs_from_a_spec():
    seen: list = []

    async def gate(candidate):
        seen.append(candidate)

    with VSLToolGate({"refund": [("refund-cap", gate)]}):
        assert _call(_context("refund", {"amount": 5})) == (True, "ran")
    assert seen == [{"amount": 5}]


def test_custom_candidate_input_fn():
    seen: list = []

    async def gate(candidate):
        seen.append(candidate)

    with VSLToolGate({"refund": gate}, candidate_input_fn=lambda c: c.tool_name):
        _call(_context("refund"))
    assert seen == ["refund"]


def test_failing_gate_aborts_fail_closed():
    with VSLToolGate({"refund": _broken}), pytest.raises(VSLGateError) as info:
        _call(_context("refund"))
    assert not isinstance(info.value, VSLGateDenied)
    assert isinstance(info.value.__cause__, RuntimeError)


def test_failing_gate_denies_in_return_to_model_mode():
    with VSLToolGate({"refund": _broken}, on_denial="return_to_model"):
        ran, result = _call(_context("refund"))
    assert not ran
    assert "failed" in result and "monitor down" not in result


def test_failing_candidate_input_fn_is_fail_closed():
    def bad_extract(_context):
        raise KeyError("amount")

    with VSLToolGate({"refund": _passing}, candidate_input_fn=bad_extract), pytest.raises(VSLGateError):
        _call(_context("refund"))


@pytest.mark.parametrize("answer", ["false", "yes", 1, 0, None])
def test_a_rule_that_does_not_answer_true_or_false_stops_the_tool(answer):
    async def rule(_: object):
        return answer

    with VSLToolGate({"refund": _adapter.compile_invariant(_invariant(rule))}):
        with pytest.raises(VSLGateError) as info:
            _call(_context("refund"))
    assert isinstance(info.value.__cause__, TypeError)


async def test_works_when_an_event_loop_is_already_running():
    async def rule(_: object) -> bool:
        await asyncio.sleep(0)
        return False

    with VSLToolGate({"refund": _adapter.compile_invariant(_invariant(rule))}), pytest.raises(VSLGateDenied):
        _call(_context("refund"))


def test_gates_see_the_callers_context_variables():
    decision = contextvars.ContextVar("decision")
    seen: list = []

    async def gate(_candidate):
        seen.append(decision.get())

    decision.set("d-1")
    with VSLToolGate({"refund": gate}):
        _call(_context("refund"))
    assert seen == ["d-1"]


@pytest.mark.parametrize("key", ["Issue Refund", "issueRefund", "issue_refund"])
def test_tool_names_match_the_way_crewai_presents_them(key):
    gate = VSLToolGate({key: _adapter.compile_invariant(_invariant(_failing))})
    assert gate.gated_tools == frozenset({"issue_refund"})
    with gate, pytest.raises(VSLGateDenied):
        _call(_context("issue_refund"))


def test_a_second_tool_of_the_same_name_is_gated_too():
    """CrewAI calls it "issue_refund_2", with or without saying which tool that is."""
    with VSLToolGate({"issue_refund": _adapter.compile_invariant(_invariant(_failing))}):
        for tool in (_Tool("Issue Refund"), None):
            with pytest.raises(VSLGateDenied):
                _call(_context("issue_refund_2", tool=tool))
        assert _call(_context("issue_refund_2", tool=_Tool("issue_refund_2"))) == (True, "ran")


def test_a_denial_inside_another_tool_call_stops_the_outer_one_too():
    outer, inner = _context("delegate_work"), _context("refund")
    with VSLToolGate({"refund": _adapter.compile_invariant(_invariant(_failing))}):
        assert run_before_tool_call_hooks(outer) is False
        with pytest.raises(VSLGateDenied):
            _call(inner)
        # The outer tool swallowed that. Nothing more runs inside it, gated or not.
        assert run_before_tool_call_hooks(_context("lookup_order")) is True
        with pytest.raises(VSLGateDenied) as info:
            run_after_tool_call_hooks(outer)
        assert info.value.tool_name == "refund"
        assert _call(_context("lookup_order")) == (True, "ran")  # and it ends there


def test_another_hook_blocking_first_is_left_alone():
    from crewai.hooks import register_before_tool_call_hook

    register_before_tool_call_hook(lambda _context: False)
    with VSLToolGate({"refund": _broken}):
        assert _call(_context("refund")) == (False, "blocked by CrewAI")


def test_install_and_uninstall():
    gate = VSLToolGate({"refund": _passing})
    assert not gate.installed
    assert gate.install() is gate
    gate.install()  # twice is once
    assert gate.installed
    assert len(get_before_tool_call_hooks()) == len(get_after_tool_call_hooks()) == 1
    gate.uninstall()
    assert not gate.installed
    assert get_before_tool_call_hooks() == get_after_tool_call_hooks() == []


def test_tool_arguments_handles_missing_input():
    class NoInput:
        pass

    assert tool_arguments(NoInput()) == {}
    assert tool_arguments(_context("refund", {"amount": 1})) == {"amount": 1}


@pytest.mark.parametrize(
    "kwargs, gates",
    [
        ({"on_denial": "ignore"}, {"refund": _passing}),
        ({}, {}),
        ({}, {"refund": []}),
        ({}, {"refund": ["not-a-gate"]}),
        ({}, {"!!": _passing}),
        ({}, {"Issue Refund": _passing, "issue_refund": _passing}),
    ],
)
def test_bad_configuration_is_refused(kwargs, gates):
    with pytest.raises((ValueError, TypeError)):
        VSLToolGate(gates, **kwargs)


def test_identity_key_must_be_non_empty():
    with pytest.raises(ValueError):
        CrewAIAdapter(identity_key="")


def test_non_default_fallback_warns():
    pre_node = PreNode(name="p", description="d", monitor=_sufficient, fallback=Fallback(max_retries=5))
    with pytest.warns(UserWarning, match="does not consume"):
        _adapter.compile_pre_node(pre_node)


def test_gates_that_ask_for_nothing_more_warn_about_nothing():
    deny_at_once = PreNode(name="p", description="d", monitor=_sufficient,
                           fallback=Fallback(on_failure="AUTOMATION_DENIED", max_retries=0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _adapter.compile_pre_node(deny_at_once)
        _adapter.compile_pre_node(_pre_node(_sufficient))
        _adapter.compile_invariant(_invariant(_passing))
