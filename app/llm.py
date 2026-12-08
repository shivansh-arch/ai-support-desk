"""One thin wrapper around any OpenAI-compatible chat API (Groq, Gemini, OpenAI, OpenRouter...).

The rest of the app only sees `ChatModel.chat(messages, tools) -> LLMReply`, so switching
provider is a config change, and tests can swap in a scripted model.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMReply:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    # The assistant message exactly as the provider sent it. Agent loops append this
    # (not a rebuilt copy) so provider extras such as Gemini's thought signatures survive.
    raw_message: dict = field(default_factory=dict)


class ChatModel(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply: ...


class OpenAICompatibleModel:
    def __init__(self, client=None, model: str = "", base_url: str | None = None,
                 api_key: str | None = None, temperature: float | None = 0.2, timeout: float = 30.0):
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=4)
        self.client = client
        self.model = model
        self.temperature = temperature

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply:
        kwargs: dict = {"model": self.model, "messages": messages}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        message = self.client.chat.completions.create(**kwargs).choices[0].message

        calls = []
        for tc in message.tool_calls or []:
            raw_args = tc.function.arguments or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = None
            calls.append(ToolCall(tc.id, tc.function.name, args if isinstance(args, dict) else {"_raw": raw_args}))

        return LLMReply(message.content, calls, message.model_dump(exclude_none=True))
