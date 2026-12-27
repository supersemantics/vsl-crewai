# Changelog

What changed in each release, and why. Newest first.

## 0.1.0 (unreleased): first version

**Added:** `CrewAIAdapter`, a vsl-core `VSLAdapter` that passes `run_conformance_suite`, and
`VSLToolGate`, CrewAI tool hooks that run compiled gates before named tools.

- **Abort by default.** Blocking a call from a CrewAI `before_tool_call` hook only hands the model
  a message and the run returns normally, which is fail-open for a governance gate. So the gate
  blocks the tool there and raises `VSLGateDenied`, a `HookAborted`, from the `after_tool_call` hook
  CrewAI runs next, which does stop the run. `on_denial="return_to_model"` gives the model the
  denial reason instead.
- **Delegation.** CrewAI's delegation tools turn a coworker's exception into text. A denial is
  remembered on the tool calls that enclose it and raised again when they end.
- **Fail-closed on gate errors.** CrewAI swallows an ordinary error in a hook and runs the tool, so
  any gate failure becomes `VSLGateError` (abort) or a denial (return to model).
- **Tool names** are matched as CrewAI presents them to the model, including the `_2` it adds to a
  second tool of the same name.
- **Several gates per tool**, in order, first denial wins; accepts the `(name, gate)` pairs
  `Specification.compile()` returns.
- **vsl-core 0.6.** A rule must return `True` or `False`, checked with `require_bool`.
- **Demo.** `demo/` runs one support crew without and with VSL and writes `COMPARISON.md`.

Tested against crewai 1.15.55 and vsl-core 0.6.0 on Python 3.10 and 3.13, and against crewai 1.15.30
and 1.15.45 on Python 3.12. CrewAI 1.15.10 does not let a hook stop a run.
