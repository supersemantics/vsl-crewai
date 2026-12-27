"""A stand-in for the model: plays back the tool calls a scenario lists.

It makes the mistakes the scenarios are about, every time, so the comparison is
repeatable and needs no model key. It says nothing about how often a real model
makes them.
"""

from __future__ import annotations

import json
from typing import Any

from crewai import BaseLLM
from pydantic import PrivateAttr


class ScriptedModel(BaseLLM):
    _turns: list = PrivateAttr()
    _reply: str = PrivateAttr()
    _asked: int = PrivateAttr(default=0)

    def __init__(self, turns: list[list[tuple[str, dict]]], reply: str) -> None:
        super().__init__(model="scripted", provider="scripted")
        self._turns, self._reply = list(turns), reply

    def supports_function_calling(self) -> bool:
        return True

    def call(self, messages, *args: Any, **kwargs: Any) -> Any:
        self._asked += 1
        if not self._turns:
            return self._reply
        return [
            {"id": f"call-{self._asked}-{n}", "type": "function",
             "function": {"name": name, "arguments": json.dumps(arguments)}}
            for n, (name, arguments) in enumerate(self._turns.pop(0))
        ]

    async def acall(self, messages, *args: Any, **kwargs: Any) -> Any:
        return self.call(messages, *args, **kwargs)
