import json

from mesh_jig import llm

TOOLS = [{"type": "function", "function": {"name": "submit", "description": "build it",
                                           "parameters": {"type": "object", "properties": {"note": {"type": "string"}}}}}]


def test_only_openais_own_reasoning_models_use_responses():
    assert llm.uses_responses(llm.Backend("openai", "https://api.openai.com/v1", "gpt-6.2-sol"))
    assert not llm.uses_responses(llm.Backend("openai", "https://api.openai.com/v1", "gpt-4o"))
    assert not llm.uses_responses(llm.Backend("openrouter", "https://openrouter.ai/api/v1", "gpt-6.2-sol"))


def test_a_turn_round_trips_with_its_reasoning_and_tool_output():
    sent = []
    reply = {"status": "completed",
             "output": [{"type": "reasoning", "id": "r1", "encrypted_content": "xyz", "summary": []},
                        {"type": "function_call", "id": "f1", "call_id": "call_1", "name": "submit",
                         "arguments": "{\"note\": \"a01\"}"}],
             "usage": {"input_tokens": 100, "output_tokens": 40, "total_tokens": 140,
                       "input_tokens_details": {"cached_tokens": 64}, "output_tokens_details": {"reasoning_tokens": 30}}}

    def poster(url, payload, key, timeout):
        sent.append((url, payload))
        return reply

    backend = llm.Backend("openai", "https://api.openai.com/v1", "gpt-6.2-sol", "k")
    messages = [{"role": "system", "content": "be brief"},
                {"role": "user", "content": [{"type": "text", "text": "look"},
                                             {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}]
    out = llm.responses_chat(backend, messages, max_tokens=500, tools=TOOLS, effort="high", poster=poster)
    url, payload = sent[0]
    assert url == "https://api.openai.com/v1/responses" and payload["reasoning"] == {"effort": "high"}
    assert payload["store"] is False and payload["max_output_tokens"] == 500
    assert payload["tools"] == [{"type": "function", "name": "submit", "description": "build it",
                                 "parameters": TOOLS[0]["function"]["parameters"]}]
    assert payload["input"][0] == {"role": "developer", "content": [{"type": "input_text", "text": "be brief"}]}
    assert payload["input"][1]["content"][1] == {"type": "input_image", "image_url": "data:image/png;base64,AA"}
    message, usage = out["message"], out["usage"]
    assert message["tool_calls"][0]["id"] == "call_1"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"note": "a01"}
    assert usage["prompt_tokens"] == 100 and usage["prompt_tokens_details"]["cached_tokens"] == 64
    assert not llm.cut_short(usage)
    # the next turn sends the reply's own items back, reasoning included, then the tool's answer
    following = messages + [message, {"role": "tool", "tool_call_id": "call_1", "content": "Submitted."}]
    items = llm.responses_input(following)
    assert items[2:] == reply["output"] + [{"type": "function_call_output", "call_id": "call_1",
                                            "output": "Submitted."}]


def test_an_assistant_turn_from_another_transport_is_converted():
    items = llm.responses_input([{"role": "assistant", "content": "ok", "tool_calls": [
        {"id": "c9", "type": "function", "function": {"name": "submit", "arguments": "{}"}}]}])
    assert items == [{"role": "assistant", "content": [{"type": "output_text", "text": "ok"}]},
                     {"type": "function_call", "call_id": "c9", "name": "submit", "arguments": "{}"}]


def test_a_reply_cut_at_the_output_cap_is_marked():
    _, usage = llm.responses_message({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
                                      "output": [{"type": "reasoning", "id": "r", "summary": []}]})
    assert llm.cut_short(usage)
