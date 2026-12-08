"""The LLM wrapper is the boundary with the provider's API, so these tests feed it
responses built with the real OpenAI SDK types (the same shape Groq/Gemini return)."""
from openai.types.chat import ChatCompletion

from app.llm import OpenAICompatibleModel


class RecordingClient:
    """Stands in for openai.OpenAI: same call path, returns one canned ChatCompletion."""

    def __init__(self, completion: ChatCompletion):
        self.calls: list[dict] = []
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.calls.append(kwargs)
                return completion

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


def _completion(message: dict) -> ChatCompletion:
    return ChatCompletion.model_validate({
        "id": "cmpl-1", "object": "chat.completion", "created": 0, "model": "test-model",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
    })


def _tool_message(arguments: str, extra: dict | None = None) -> dict:
    call = {"id": "call_1", "type": "function", "function": {"name": "lookup_order", "arguments": arguments}}
    if extra:
        call.update(extra)
    return {"role": "assistant", "content": None, "tool_calls": [call]}


def test_tool_call_arguments_are_parsed_from_json():
    client = RecordingClient(_completion(_tool_message('{"order_id": "QB-1042"}')))
    reply = OpenAICompatibleModel(client=client, model="m").chat([{"role": "user", "content": "hi"}], tools=[])
    assert reply.tool_calls[0].name == "lookup_order"
    assert reply.tool_calls[0].arguments == {"order_id": "QB-1042"}


def test_malformed_tool_arguments_are_kept_as_raw_text_instead_of_crashing():
    client = RecordingClient(_completion(_tool_message("{not json")))
    reply = OpenAICompatibleModel(client=client, model="m").chat([{"role": "user", "content": "hi"}])
    assert reply.tool_calls[0].arguments == {"_raw": "{not json"}


def test_raw_assistant_message_keeps_provider_extras_for_replay():
    # Gemini returns a thought signature on tool calls that must be sent back unchanged.
    extra = {"extra_content": {"google": {"thought_signature": "sig-123"}}}
    client = RecordingClient(_completion(_tool_message('{"order_id": "QB-1"}', extra)))
    reply = OpenAICompatibleModel(client=client, model="m").chat([{"role": "user", "content": "hi"}])
    assert reply.raw_message["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig-123"


def test_tools_are_only_sent_when_provided():
    client = RecordingClient(_completion({"role": "assistant", "content": "ok"}))
    model = OpenAICompatibleModel(client=client, model="m")

    model.chat([{"role": "user", "content": "hi"}])
    model.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function", "function": {"name": "x"}}])

    assert "tools" not in client.calls[0]
    assert client.calls[1]["tools"][0]["function"]["name"] == "x"
    assert client.calls[1]["tool_choice"] == "auto"


def test_plain_text_reply_has_content_and_no_tool_calls():
    client = RecordingClient(_completion({"role": "assistant", "content": "Refunds take 5-7 days [1]."}))
    reply = OpenAICompatibleModel(client=client, model="m").chat([{"role": "user", "content": "hi"}])
    assert reply.content == "Refunds take 5-7 days [1]."
    assert reply.tool_calls == []
