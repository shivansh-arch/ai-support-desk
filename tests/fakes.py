"""Test doubles shared by the test suite. Nothing in app/ imports this."""
from __future__ import annotations

import numpy as np

from app.llm import LLMReply, ToolCall


class KeywordEmbedder:
    """Maps text to a tiny 'concept' vector by keyword groups, then L2-normalises it.

    Lets tests check that dense retrieval finds paraphrases that share no words
    with the document, without downloading a real embedding model.
    """

    GROUPS = (
        ("ship", "deliver", "parcel", "package", "arrive"),
        ("refund", "money", "return"),
        ("pen", "ink", "nib"),
    )

    def embed(self, texts):
        rows = []
        for text in texts:
            t = text.lower()
            v = np.array([sum(w in t for w in group) for group in self.GROUPS], dtype=float) + 1e-3
            rows.append(v / np.linalg.norm(v))
        return np.vstack(rows)


class FixedRetriever:
    """Returns the same hits for every query (best first) and records the queries it got."""

    def __init__(self, hits):
        self._hits = list(hits)
        self.queries: list[str] = []
        self.uses_dense = False

    def search(self, query, k=4):
        self.queries.append(query)
        return self._hits[:k]


class ScriptedModel:
    """Returns pre-written replies in order and records every request it received."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.requests: list[dict] = []

    def chat(self, messages, tools=None):
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools})
        if not self._replies:
            raise AssertionError("ScriptedModel ran out of replies")
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def text_reply(content: str) -> LLMReply:
    return LLMReply(content=content, tool_calls=[], raw_message={"role": "assistant", "content": content})


def tool_reply(*calls: tuple[str, str, dict]) -> LLMReply:
    """calls: (call_id, tool_name, arguments)"""
    tool_calls = [ToolCall(id=cid, name=name, arguments=args) for cid, name, args in calls]
    raw = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": name, "arguments": str(args)}}
            for cid, name, args in calls
        ],
    }
    return LLMReply(content=None, tool_calls=tool_calls, raw_message=raw)
