"""A CrewAI LLM with no network: plays a fixed list of turns, then says "done"."""

from __future__ import annotations

import json
from typing import Any

from crewai import Agent, BaseLLM, Crew, Task
from pydantic import PrivateAttr


class ScriptedLLM(BaseLLM):
    """Each turn is a list of (tool name, arguments) pairs the model asks for at
    once. ``native=False`` makes CrewAI use its text (ReAct) tool calls instead of
    function calling; a turn then holds one call."""

    _turns: list = PrivateAttr()
    _native: bool = PrivateAttr()
    _calls: list = PrivateAttr(default_factory=list)

    def __init__(self, turns: list[list[tuple[str, dict]]], *, native: bool = True):
        super().__init__(model="scripted", provider="scripted")
        self._turns = list(turns)
        self._native = native

    @property
    def model_calls(self) -> int:
        return len(self._calls)

    @property
    def last_messages(self) -> str:
        return json.dumps(self._calls[-1], default=str)

    def supports_function_calling(self) -> bool:
        return self._native

    def supports_stop_words(self) -> bool:
        return False

    def call(self, messages, tools=None, callbacks=None, available_functions=None, **kwargs) -> Any:
        self._calls.append([dict(m) for m in messages] if isinstance(messages, list) else messages)
        if not self._turns:
            return "done" if self._native else "Thought: I now know the final answer\nFinal Answer: done"
        turn = self._turns.pop(0)
        if self._native:
            return [
                {"id": f"c{len(self._calls)}-{i}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(arguments)}}
                for i, (name, arguments) in enumerate(turn)
            ]
        ((name, arguments),) = turn
        return f"Thought: use a tool\nAction: {name}\nAction Input: {json.dumps(arguments)}"

    async def acall(self, messages, tools=None, callbacks=None, available_functions=None, **kwargs) -> Any:
        return self.call(messages, tools, callbacks, available_functions, **kwargs)


def make_agent(llm: ScriptedLLM, tools: list, *, role: str = "Refund agent", **kwargs) -> Agent:
    return Agent(role=role, goal="Handle refunds", backstory="Support desk", llm=llm, tools=tools, **kwargs)


def make_crew(agent: Agent, *others: Agent, **task_kwargs) -> Crew:
    task = Task(description="Handle the request", expected_output="An answer", agent=agent, **task_kwargs)
    return Crew(agents=[agent, *others], tasks=[task])
