"""
Streaming client for any OpenAI-compatible LLM server.

Covers RunPod's vLLM Serverless worker, a local vLLM server, and Ollama --
they all speak the same protocol, so the only thing that changes between
"free local iteration" and "real GPU-seconds" is a base URL.

Why this exists alongside runpod_adapter.py: the native RunPod job API
(`Endpoint.run_sync`) blocks until the whole response is ready, so there is
no way to observe when the *first* token arrived. Without that, prefill and
decode can't be separated and the guardrail's throughput check is stuck
measuring end-to-end -- confusing a long prompt with a slow endpoint. This
path streams, so `ctx.mark_first_token()` gets a real value.

Requires: pip install openai
The core library does not depend on this module.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None

OLLAMA_BASE_URL = "http://localhost:11434/v1"
RUNPOD_API_ROOT = "https://api.runpod.ai/v2"


@dataclass
class StreamResult:
    """What a streamed completion produced, plus the timing the breakers need."""

    text: str = ""
    output_tokens: int = 0
    prompt_tokens: Optional[int] = None
    first_token_seconds: Optional[float] = None
    finish_reason: Optional[str] = None
    # True when the server didn't report usage and output_tokens is a count of
    # streamed deltas instead. Close enough to judge throughput, not a billing
    # figure -- flagged so it never gets mistaken for one.
    tokens_estimated: bool = False
    raw_chunks: int = 0


def endpoint_base_url(endpoint: str) -> str:
    """
    Build the OpenAI-compatible base URL for a RunPod Serverless endpoint.

    Accepts a bare endpoint ID ("t4n0cr3dirbx2i") or any of the URLs the
    console shows, with or without a trailing /openai/v1 -- pasting whichever
    one you have in front of you should just work.
    """
    endpoint = endpoint.strip().rstrip("/")
    if endpoint.startswith("http"):
        if endpoint.endswith("/openai/v1"):
            return endpoint
        return f"{endpoint}/openai/v1"
    return f"{RUNPOD_API_ROOT}/{endpoint}/openai/v1"


def build_client(base_url: Optional[str] = None, api_key: Optional[str] = None):
    """
    An OpenAI client pointed at whichever server you're using.

    Resolution order:
      1. explicit base_url
      2. OPENAI_BASE_URL
      3. RUNPOD_ENDPOINT_ID (bare ID or URL) -> RunPod Serverless
      4. Ollama on localhost

    Falling through to Ollama is deliberate: with nothing configured you get
    the free local path, never someone's paid endpoint by accident.
    """
    if OpenAI is None:
        raise ImportError("Install the OpenAI SDK first: pip install openai")

    if base_url is None:
        if os.environ.get("OPENAI_BASE_URL"):
            base_url = os.environ["OPENAI_BASE_URL"]
        elif os.environ.get("RUNPOD_ENDPOINT_ID"):
            base_url = endpoint_base_url(os.environ["RUNPOD_ENDPOINT_ID"])
        else:
            base_url = OLLAMA_BASE_URL

    if api_key is None:
        # Ollama ignores the key but the client requires some string.
        api_key = os.environ.get("RUNPOD_API_KEY") or os.environ.get("OPENAI_API_KEY") or "local"

    return OpenAI(base_url=base_url, api_key=api_key, timeout=600.0, max_retries=0)


def is_local(client: Any) -> bool:
    """Whether this client points at localhost -- i.e. costs nothing to call."""
    return "localhost" in str(client.base_url) or "127.0.0.1" in str(client.base_url)


def stream_chat(
    client: Any,
    model: str,
    messages: list,
    ctx: Any = None,
    **params: Any,
) -> StreamResult:
    """
    Run a streaming chat completion, wiring timing into a guardrail step.

    Pass the step context as `ctx` and this handles the instrumentation:
    `mark_first_token()` fires on the first chunk carrying content, and
    `output_tokens` is set from the server's usage payload when the stream
    ends. From the caller's side that's zero bookkeeping:

        with guardrail.step("draft", prefix=SYSTEM) as ctx:
            result = stream_chat(client, MODEL, messages, ctx, max_tokens=300)

    `ctx` is optional -- without it you just get the text and timings back.
    """
    request = dict(model=model, messages=messages, stream=True, **params)
    started = time.monotonic()

    try:
        # Ask for a usage payload on the final chunk. Real token counts beat
        # counting deltas, but not every server implements this.
        stream = client.chat.completions.create(
            **request, stream_options={"include_usage": True}
        )
        result = _consume(stream, ctx, started)
    except Exception as exc:
        if not _looks_like_unsupported_stream_options(exc):
            raise
        stream = client.chat.completions.create(**request)
        result = _consume(stream, ctx, started)

    if ctx is not None:
        ctx.output_tokens = result.output_tokens
    return result


def _consume(stream: Iterable[Any], ctx: Any, started: float) -> StreamResult:
    result = StreamResult()
    pieces: list = []

    for chunk in stream:
        result.raw_chunks += 1

        # The usage chunk arrives last and carries no choices.
        usage = getattr(chunk, "usage", None)
        if usage is not None:
            result.output_tokens = getattr(usage, "completion_tokens", 0) or 0
            result.prompt_tokens = getattr(usage, "prompt_tokens", None)

        choices = getattr(chunk, "choices", None)
        if not choices:
            continue
        choice = choices[0]

        if getattr(choice, "finish_reason", None):
            result.finish_reason = choice.finish_reason

        content = getattr(getattr(choice, "delta", None), "content", None)
        if not content:
            continue

        if result.first_token_seconds is None:
            # Everything up to here was queue, cold start and prefill -- none
            # of it generated a token. This is the split the guardrail needs.
            #
            # Measured here regardless of whether a ctx was passed, so the
            # value is usable through guardrail.call(ttft_from=...) too. When
            # there IS a ctx, prefer its clock: it starts at the top of the
            # step rather than at the request, so it also captures client-side
            # setup you're paying wall-clock for.
            if ctx is not None:
                result.first_token_seconds = ctx.mark_first_token()
            else:
                result.first_token_seconds = time.monotonic() - started
        pieces.append(content)

    result.text = "".join(pieces)
    if not result.output_tokens:
        # No usage reported. One delta is roughly one token on every server
        # worth using, which is accurate enough to rate throughput.
        result.output_tokens = len(pieces)
        result.tokens_estimated = True
    return result


def _looks_like_unsupported_stream_options(exc: Exception) -> bool:
    """Some OpenAI-compatible servers reject stream_options outright. Retrying
    without it beats failing the call over a telemetry nicety."""
    message = str(exc).lower()
    return "stream_options" in message or "include_usage" in message


def complete_chat(client: Any, model: str, messages: list, ctx: Any = None, **params: Any) -> StreamResult:
    """
    Non-streaming version, for showing what streaming buys you.

    Token count still comes back, so the throughput breaker works -- but with
    no first-token timing the rate is end-to-end, which cannot tell a long
    prompt apart from a slow endpoint. Used by the demos as the "before."
    """
    response = client.chat.completions.create(model=model, messages=messages, **params)
    usage = getattr(response, "usage", None)
    result = StreamResult(
        text=response.choices[0].message.content or "",
        output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        prompt_tokens=getattr(usage, "prompt_tokens", None),
        finish_reason=response.choices[0].finish_reason,
    )
    if ctx is not None:
        ctx.output_tokens = result.output_tokens
    return result


def first_model(client: Any) -> str:
    """
    Ask the server what it's serving.

    A RunPod vLLM worker serves exactly one model and its name is the full
    HuggingFace ID, which is tedious to keep in sync by hand -- and getting
    it wrong is a failed call against a billing container.
    """
    models = client.models.list()
    if not models.data:
        raise RuntimeError(f"{client.base_url} reports no available models.")
    return models.data[0].id
