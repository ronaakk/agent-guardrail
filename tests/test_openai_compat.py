"""
Tests for the OpenAI-compatible streaming adapter.

All of these run against a fake client -- no network, no GPU, no keys. The
point is the instrumentation (when TTFT is stamped, where token counts come
from, what happens when a server doesn't report usage), not the HTTP.
"""

import time

import pytest

from agent_guardrail import Guardrail
from agent_guardrail.integrations.openai_compat import (
    complete_chat,
    endpoint_base_url,
    stream_chat,
)


class _Delta:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content=None, finish_reason=None):
        self.delta = _Delta(content)
        self.finish_reason = finish_reason


class _Usage:
    def __init__(self, completion_tokens, prompt_tokens=None):
        self.completion_tokens = completion_tokens
        self.prompt_tokens = prompt_tokens


class _Chunk:
    def __init__(self, content=None, finish_reason=None, usage=None):
        self.choices = [_Choice(content, finish_reason)] if content or finish_reason else []
        self.usage = usage


class FakeCompletions:
    """Stands in for client.chat.completions."""

    def __init__(self, chunks, usage=None, prefill=0.0, per_token=0.0, reject_stream_options=False):
        self.chunks = chunks
        self.usage = usage
        self.prefill = prefill
        self.per_token = per_token
        self.reject_stream_options = reject_stream_options
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.reject_stream_options and "stream_options" in kwargs:
            raise TypeError("this server does not support stream_options")
        if not kwargs.get("stream"):
            return self._whole_response()
        return self._generate()

    def _generate(self):
        time.sleep(self.prefill)  # queue + prefill: no tokens yet
        for piece in self.chunks:
            time.sleep(self.per_token)
            yield _Chunk(content=piece)
        yield _Chunk(finish_reason="stop")
        if self.usage is not None:
            yield _Chunk(usage=self.usage)

    def _whole_response(self):
        class _Msg:
            content = "".join(self.chunks)

        class _C:
            message = _Msg()
            finish_reason = "stop"

        class _R:
            choices = [_C()]
            usage = self.usage

        return _R()


class FakeClient:
    def __init__(self, **kwargs):
        self.chat = type("chat", (), {"completions": FakeCompletions(**kwargs)})()
        self.base_url = "http://fake/v1"

    @property
    def completions(self):
        return self.chat.completions


def _client(**kwargs):
    kwargs.setdefault("chunks", ["Hello", " there", "!"])
    return FakeClient(**kwargs)


# -- base URL handling -------------------------------------------------


def test_endpoint_base_url_accepts_a_bare_id():
    assert endpoint_base_url("abc123") == "https://api.runpod.ai/v2/abc123/openai/v1"


def test_endpoint_base_url_accepts_a_console_url():
    assert (
        endpoint_base_url("https://api.runpod.ai/v2/abc123")
        == "https://api.runpod.ai/v2/abc123/openai/v1"
    )


def test_endpoint_base_url_is_idempotent():
    """Pasting the fully-qualified URL shouldn't double the suffix."""
    full = "https://api.runpod.ai/v2/abc123/openai/v1"
    assert endpoint_base_url(full) == full
    assert endpoint_base_url(full + "/") == full


# -- streaming instrumentation -----------------------------------------


def test_stream_chat_reports_usage_tokens_when_the_server_sends_them():
    client = _client(usage=_Usage(completion_tokens=42, prompt_tokens=7))
    result = stream_chat(client, "m", [{"role": "user", "content": "hi"}])
    assert result.text == "Hello there!"
    assert result.output_tokens == 42
    assert result.prompt_tokens == 7
    assert result.tokens_estimated is False
    assert result.finish_reason == "stop"


def test_stream_chat_estimates_tokens_when_the_server_reports_no_usage():
    client = _client()  # no usage chunk
    result = stream_chat(client, "m", [{"role": "user", "content": "hi"}])
    assert result.output_tokens == 3  # one per delta
    assert result.tokens_estimated is True


def test_ttft_is_measured_without_a_guardrail_context():
    """Regression: this used to return 0.0 with no ctx, which silently broke
    guardrail.call(ttft_from=...) -- the value looked present but was fake."""
    client = _client(prefill=0.15)
    result = stream_chat(client, "m", [{"role": "user", "content": "hi"}])
    assert result.first_token_seconds is not None
    assert result.first_token_seconds >= 0.1


def test_ttft_uses_the_step_clock_when_a_context_is_given():
    guardrail = Guardrail(max_steps=5)
    client = _client(prefill=0.15, usage=_Usage(30))
    with guardrail.step("llm") as ctx:
        stream_chat(client, "m", [{"role": "user", "content": "hi"}], ctx)

    md = guardrail.report().records[-1].metadata
    assert md["throughput_basis"] == "decode"
    assert md["output_tokens"] == 30
    assert md["time_to_first_token"] >= 0.1
    # Decode rate must beat end-to-end: prefill left the denominator.
    assert md["generation_tokens_per_second"] > md["tokens_per_second"]


def test_stream_options_rejection_falls_back_instead_of_failing():
    """Some OpenAI-compatible servers reject stream_options. Losing an exact
    token count is acceptable; losing the call is not."""
    client = _client(reject_stream_options=True)
    result = stream_chat(client, "m", [{"role": "user", "content": "hi"}])
    assert result.text == "Hello there!"
    assert result.tokens_estimated is True
    assert len(client.completions.calls) == 2  # retried without stream_options


def test_complete_chat_has_tokens_but_no_ttft():
    """The non-streaming path can still feed the throughput check -- it just
    can't separate prefill, which is the whole reason to prefer streaming."""
    guardrail = Guardrail(max_steps=5)
    client = _client(usage=_Usage(25))
    with guardrail.step("llm") as ctx:
        result = complete_chat(client, "m", [{"role": "user", "content": "hi"}], ctx)

    assert result.output_tokens == 25
    assert result.first_token_seconds is None
    assert guardrail.report().records[-1].metadata["throughput_basis"] == "e2e"


# -- end-to-end through guardrail.call() --------------------------------


def test_call_with_extractors_produces_a_decode_measurement():
    guardrail = Guardrail(max_steps=5)
    client = _client(prefill=0.15, usage=_Usage(40))

    result = guardrail.call(
        "llm",
        lambda: stream_chat(client, "m", [{"role": "user", "content": "hi"}]),
        tokens_from=lambda r: r.output_tokens,
        ttft_from=lambda r: r.first_token_seconds,
    )

    md = guardrail.report().records[-1].metadata
    assert result.output_tokens == 40
    assert md["throughput_basis"] == "decode"
    assert md["generation_tokens_per_second"] > md["tokens_per_second"]
