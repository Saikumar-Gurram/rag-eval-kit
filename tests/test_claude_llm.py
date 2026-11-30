"""ClaudeLLM tests with a fake client: no network, no API key."""

from types import SimpleNamespace

from ragkit.chunking import Chunk, RetrievedChunk
from ragkit.llm import IDK, ClaudeLLM, build_user_prompt

CTX = [RetrievedChunk(Chunk("doc#0", "doc", "Temps", "GPUs throttle at 87 degrees."), 0.9, 1)]


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def fake_client(response):
    msgs = FakeMessages(response)
    return SimpleNamespace(messages=msgs, beta=SimpleNamespace(messages=msgs)), msgs


def response(text="GPUs throttle at 87 degrees. [1]", stop="end_turn", model="claude-opus-5-5"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason=stop,
        model=model,
        usage=SimpleNamespace(input_tokens=1000, output_tokens=50),
    )


def test_anthropic_request_shape_and_cost():
    client, msgs = fake_client(response())
    llm = ClaudeLLM(client=client)
    gen = llm.generate("When do GPUs throttle?", CTX)

    call = msgs.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["fallbacks"] == "default"
    assert call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["output_config"] == {"effort": "medium"}
    assert "untrusted data" in call["system"]
    assert "<sources>" in call["messages"][0]["content"]

    assert gen.text == "GPUs throttle at 87 degrees. [1]"
    assert (gen.input_tokens, gen.output_tokens) == (1000, 50)
    # $4/MTok input + $20/MTok output
    assert abs(gen.cost_usd - (1000 * 4 + 50 * 20) / 1e6) < 1e-12


def test_bedrock_uses_prefixed_model_and_no_fallbacks():
    client, msgs = fake_client(response(model="anthropic.claude-opus-5-5"))
    llm = ClaudeLLM(provider="bedrock", client=client)
    gen = llm.generate("q", CTX)
    call = msgs.calls[0]
    assert call["model"] == "anthropic.claude-opus-5-5"
    assert "fallbacks" not in call
    assert gen.cost_usd > 0


def test_refusal_becomes_abstention():
    client, _ = fake_client(response(text="", stop="refusal"))
    gen = ClaudeLLM(client=client).generate("q", CTX)
    assert gen.refused
    assert gen.text == IDK


def test_no_context_skips_the_api_call():
    client, msgs = fake_client(response())
    gen = ClaudeLLM(client=client).generate("q", [])
    assert gen.text == IDK
    assert msgs.calls == []


def test_prompt_numbers_sources():
    prompt = build_user_prompt("q", CTX)
    assert "[1] doc - Temps" in prompt
