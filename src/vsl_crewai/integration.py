"""VSLToolGate: CrewAI tool hooks that apply compiled VSL gates before a tool
call runs.

vsl-core does not intercept anything on its own: a compiled gate only ever
raises or returns, on demand, when called. VSLToolGate is that call site, made
reusable for CrewAI's execution hooks. CrewAI runs ``before_tool_call`` hooks
immediately before the tool would run, so the gate completes strictly before
the guarded tool's side effect (F1 pre-commitment).

How a denial reaches your code (crewai 1.15)
--------------------------------------------
Blocking a call from a ``before_tool_call`` hook (returning ``False`` or raising
``HookAborted``) does not stop the run: the tool does not run, but the model is
handed "Tool execution blocked by hook", may retry or carry on, and
``crew.kickoff()`` returns normally. For an enforcement layer that is fail-open
at the level of the run.

CrewAI also runs ``after_tool_call`` hooks for a blocked call, and a
``HookAborted`` raised from one of those does stop the run. So VSLToolGate
installs both: the first blocks the tool, the second raises ``VSLGateDenied`` (a
``HookAborted``) by default (``on_denial="abort"``), which reaches the caller of
``kickoff()`` as itself:

    try:
        result = crew.kickoff()
    except VSLGateDenied as denied:
        print(denied.denial.reason)

``on_denial="return_to_model"`` makes the denial reason the tool's result
instead, and the run continues. The tool still never runs. Use it only when you
want the model to explain or try another route, and remember that your code is
then not told about the denial.

Delegation: CrewAI's "delegate work" tools turn any exception from the coworker
into a text result, which would hide a coworker's denial from the caller. So a
denial is also remembered on every tool call that encloses it, and raised again
when that call ends.

If a gate itself fails (a monitor that raises something other than a denial),
VSLToolGate fails closed in both modes. This matters more here than elsewhere:
CrewAI swallows any other exception from a hook and runs the tool.

CrewAI's hooks are synchronous and gates are async, so each call's gates run on
an event loop of their own, in a short-lived thread, while the hook waits.
"""

from __future__ import annotations

import asyncio
import contextvars
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, Union

from crewai.hooks import (
    HookAborted,
    get_after_tool_call_hooks,
    get_before_tool_call_hooks,
    register_after_tool_call_hook,
    register_before_tool_call_hook,
    unregister_after_tool_call_hook,
    unregister_before_tool_call_hook,
)
from crewai.utilities.string_utils import sanitize_tool_name

from vsl_core.conformance.protocol import CompiledGate
from vsl_core.exceptions import AutomationDeniedException

OnDenial = Literal["abort", "return_to_model"]
_ON_DENIAL_VALUES = ("abort", "return_to_model")

# A tool's gates: one compiled gate, a list of them, or the (name, gate) pairs
# vsl_core.spec's Specification.compile() returns for a decision point.
GateSpec = Union[CompiledGate, Sequence[Union[CompiledGate, "tuple[str, CompiledGate]"]]]

_DUPLICATE_SUFFIX = re.compile(r"_\d+$")


class VSLGateError(HookAborted):
    """A VSL gate failed (not a denial) and the tool was not run unguarded.

    A CrewAI ``HookAborted``, so it stops the run and reaches the caller as
    itself. The gate's own error is ``original_exception`` and ``__cause__``.
    ``tool_name`` is the tool that did not run.
    """

    def __init__(self, error: Exception, tool_name: str | None = None) -> None:
        self.original_exception = error
        self.tool_name = tool_name
        super().__init__(self._describe(), source="vsl-tool-gate")
        self.__cause__ = error

    def _describe(self) -> str:
        return (
            f"VSL gate for '{self.tool_name}' failed; not running the tool unguarded: "
            f"{self.original_exception}"
        )


class VSLGateDenied(VSLGateError):
    """A VSL gate denied a tool call and the run was aborted, fail-closed.

    ``denial`` is the gate's own ``AutomationDeniedException`` (or the more
    specific ``InvariantViolation``); it is also ``__cause__`` and
    ``original_exception``. ``tool_name`` is the tool that was not run.
    """

    def __init__(self, denial: AutomationDeniedException, tool_name: str | None = None) -> None:
        self.denial = denial
        super().__init__(denial, tool_name)

    def _describe(self) -> str:
        tool = f" '{self.tool_name}'" if self.tool_name else ""
        return f"VSL gate denied tool call{tool}: {self.denial}"


class _Call:
    """One tool call in progress, linked to the tool call it runs inside, if any
    (a delegated coworker, or a crew started by a tool)."""

    __slots__ = ("tool_input", "parent", "error", "inner_error")

    def __init__(self, tool_input: Any, parent: _Call | None) -> None:
        self.tool_input = tool_input
        self.parent = parent
        self.error: VSLGateError | None = None  # this call was stopped
        self.inner_error: VSLGateError | None = None  # a call inside it was stopped


def tool_arguments(context: Any) -> dict[str, Any]:
    """The tool call's arguments as a plain dict. The usual ``candidate_input_fn``
    for argument-based gates. A missing or non-dict input gives ``{}``, so a
    monitor reading it fails closed."""
    arguments = getattr(context, "tool_input", None)
    return dict(arguments) if isinstance(arguments, Mapping) else {}


def _normalise(tool_name: str, gates: GateSpec) -> tuple[CompiledGate, ...]:
    items: Sequence[Any] = [gates] if callable(gates) else gates
    result: list[CompiledGate] = []
    for item in items:
        if isinstance(item, tuple) and len(item) == 2 and callable(item[1]):
            item = item[1]
        if not callable(item):
            raise TypeError(f"Gate for tool '{tool_name}' is not callable: {item!r}.")
        result.append(item)
    if not result:
        raise ValueError(f"Tool '{tool_name}' has an empty gate list; leave it out to keep it ungated.")
    return tuple(result)


async def _run_gates(gates: Sequence[CompiledGate], candidate: Any) -> None:
    for gate in gates:
        await gate(candidate)


def _run_to_completion(gates: Sequence[CompiledGate], candidate: Any) -> None:
    """Run async gates from a synchronous hook. A thread of its own, because the
    hook may be called on a thread whose event loop is already running."""
    failure: list[BaseException] = []

    def work() -> None:
        try:
            asyncio.run(_run_gates(gates, candidate))
        except BaseException as error:  # handed to the waiting hook, never lost
            failure.append(error)

    thread = threading.Thread(
        target=contextvars.copy_context().run, args=(work,), name="vsl-tool-gate", daemon=True
    )
    thread.start()
    thread.join()
    if failure:
        raise failure[0]


class VSLToolGate:
    """CrewAI tool hooks that apply VSL gates before tools run.

    ``gates_by_tool_name`` maps a tool name to its gates: one compiled gate, a
    list of them (run in order, the first denial wins), or the (name, gate)
    pairs ``vsl_core.spec``'s ``Specification.compile()`` returns. Names are
    matched the way CrewAI presents them to the model, so ``"Issue Refund"`` and
    ``"issue_refund"`` are the same tool. Tools not in the mapping pass through
    ungated.

    ``candidate_input_fn`` extracts what the gates evaluate from CrewAI's
    ``ToolCallHookContext``; it defaults to ``tool_arguments``.

    Nothing is gated until ``install()`` is called, or the gate is used as a
    context manager. CrewAI's tool hooks are process-wide, so an installed gate
    covers its tools in every crew and agent in the process.

    On denial the tool never runs. What the caller sees depends on
    ``on_denial`` (see the module docstring).
    """

    def __init__(
        self,
        gates_by_tool_name: Mapping[str, GateSpec],
        *,
        candidate_input_fn: Callable[[Any], Any] | None = None,
        on_denial: OnDenial = "abort",
    ) -> None:
        if on_denial not in _ON_DENIAL_VALUES:
            raise ValueError(f"on_denial must be one of {_ON_DENIAL_VALUES}, got {on_denial!r}.")
        if not gates_by_tool_name:
            raise ValueError("gates_by_tool_name is empty: VSLToolGate would gate nothing.")
        self._gates: dict[str, tuple[CompiledGate, ...]] = {}
        for tool, gates in gates_by_tool_name.items():
            name = sanitize_tool_name(tool)
            if not name:
                raise ValueError(f"{tool!r} is not a usable CrewAI tool name.")
            if name in self._gates:
                raise ValueError(f"Two entries name the same CrewAI tool, '{name}'; give one list of gates.")
            self._gates[name] = _normalise(tool, gates)
        self._extract = candidate_input_fn or tool_arguments
        self._on_denial = on_denial
        self._current: contextvars.ContextVar[_Call | None] = contextvars.ContextVar(
            "vsl_tool_gate_call", default=None
        )

    @property
    def gated_tools(self) -> frozenset[str]:
        """The gated tools' names, as CrewAI presents them to the model."""
        return frozenset(self._gates)

    @property
    def installed(self) -> bool:
        return (
            self.before_tool_call in get_before_tool_call_hooks()
            and self.after_tool_call in get_after_tool_call_hooks()
        )

    def install(self) -> VSLToolGate:
        """Register the hooks with CrewAI, last in line. Returns self.

        Hooks run in registration order, so install after any hook that changes
        tool arguments. Installing again moves the gate to the end of the line."""
        self.uninstall()
        register_after_tool_call_hook(self.after_tool_call)
        register_before_tool_call_hook(self.before_tool_call)
        return self

    def uninstall(self) -> None:
        """Remove the hooks. The tools run ungated from here on."""
        unregister_before_tool_call_hook(self.before_tool_call)
        unregister_after_tool_call_hook(self.after_tool_call)

    def __enter__(self) -> VSLToolGate:
        return self.install()

    def __exit__(self, *_exc: object) -> None:
        self.uninstall()

    def _gates_for(self, context: Any) -> tuple[CompiledGate, ...] | None:
        name = context.tool_name
        if name in self._gates:
            return self._gates[name]
        # CrewAI renames a second tool of the same name ("issue_refund_2"), so
        # go by the tool's own name too, or by the name without the number when
        # CrewAI does not say which tool it is.
        tool = getattr(context, "tool", None)
        own_name = getattr(tool, "name", None)
        if isinstance(own_name, str):
            return self._gates.get(sanitize_tool_name(own_name))
        return self._gates.get(_DUPLICATE_SUFFIX.sub("", name))

    def before_tool_call(self, context: Any) -> None:
        """Gate the tool call. CrewAI calls this before the tool runs."""
        parent = self._current.get()
        call = _Call(getattr(context, "tool_input", None), parent)
        self._current.set(call)

        if self._on_denial == "abort":
            enclosing = parent
            while enclosing is not None:
                if enclosing.inner_error is not None:
                    # The run is already being stopped: nothing more runs inside it.
                    call.error = enclosing.inner_error
                    raise call.error
                enclosing = enclosing.parent

        tool_name = getattr(context, "tool_name", None)
        try:
            gates = self._gates_for(context)
            if gates is None:
                return
            _run_to_completion(gates, self._extract(context))
        except AutomationDeniedException as denial:
            call.error = VSLGateDenied(denial, tool_name)
        except Exception as error:
            # Never let this out as itself: CrewAI would swallow it and run the tool.
            call.error = VSLGateError(error, tool_name)
        if call.error is None:
            # Only reached if every gate returned normally (F1 pre-commitment).
            return

        if self._on_denial == "abort":
            enclosing = parent
            while enclosing is not None:
                enclosing.inner_error = enclosing.inner_error or call.error
                enclosing = enclosing.parent
        raise call.error  # a HookAborted: CrewAI does not run the tool

    def after_tool_call(self, context: Any) -> str | None:
        """Report a stopped call. CrewAI calls this after a tool ran or was blocked."""
        call = self._current.get()
        while call is not None and call.tool_input is not context.tool_input:
            call = call.parent
        if call is None:
            return None  # another hook blocked this call before the gate saw it
        self._current.set(call.parent)

        error = call.error or call.inner_error
        if error is None:
            return None
        if self._on_denial == "abort":
            raise error  # a HookAborted: from here it stops the run
        if isinstance(error, VSLGateDenied):
            return f"DENIED: {error.denial.reason}"
        return f"DENIED: VSL gate for '{error.tool_name}' failed; the tool was not run."
