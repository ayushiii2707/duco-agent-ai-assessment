"""The only gateway to LLMs: model choice, structured output and the on-disk response cache.

Every LLM call goes through `structured()`, which returns an instance of a Pydantic schema
from `duco.schemas`. Responses are cached on disk, keyed by model, prompt, content and
schema, so re-runs replay them. In offline mode (`DUCO_OFFLINE=1`, always on in tests) a
cache miss raises instead of calling the API.
"""

import base64
import hashlib
import json
import mimetypes
import os
import tempfile
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import anthropic
from pydantic import BaseModel, ValidationError

from duco.config import get_settings

MAX_TOKENS = 16_000
# On a safety-classifier decline the API retries server-side on the model it recommends for
# that refusal category. A model without fallbacks runs alone, so this is always safe to send.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
_IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp", "image/gif"}


class LLMError(RuntimeError):
    """The model gave no usable structured answer; the caller routes to retry or review."""


class LLMCacheMiss(LLMError):
    """Offline mode is on and this exact request has no cached response."""


class LLMUnavailable(LLMError):
    """The API call failed after the SDK's own retries (rate limit, overload, network, 4xx)."""

    def __init__(self, message: str, status_code: int | None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMRefusal(LLMError):
    def __init__(self, category: str | None, explanation: str | None) -> None:
        super().__init__(f"model declined (category: {category or 'unspecified'})")
        self.category = category
        self.explanation = explanation


def _b64(path: Path) -> str:
    return base64.standard_b64encode(path.read_bytes()).decode("ascii")


def text_block(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def image_block(path: Path) -> dict[str, Any]:
    media_type = mimetypes.guess_type(path.name)[0]
    if media_type not in _IMAGE_TYPES:
        raise ValueError(f"unsupported image type for {path.name}: {media_type}")
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": _b64(path)},
    }


def pdf_block(path: Path, *, title: str | None = None, citations: bool = False) -> dict[str, Any]:
    block: dict[str, Any] = {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": _b64(path)},
    }
    if title:
        block["title"] = title
    if citations:
        block["citations"] = {"enabled": True}
    return block


def cache_key(
    *, model: str, system: str, content: list[dict[str, Any]], schema: type[BaseModel]
) -> str:
    payload = {
        "model": model,
        "system": system,
        "content": content,
        "schema": schema.__name__,
        "json_schema": schema.model_json_schema(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@cache
def _client() -> anthropic.Anthropic:
    key = get_settings().anthropic_api_key
    # Without a key in settings the SDK resolves credentials itself (env, `ant auth` profile).
    return anthropic.Anthropic(api_key=key.get_secret_value()) if key else anthropic.Anthropic()


def _write_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


class CitedPassage(BaseModel):
    """One citation from a citations-enabled reply: the claim and the document text behind it."""

    claim: str
    cited_text: str
    document_index: int
    page: int | None = None
    """First cited page, 1-based, for PDF documents."""


class Citations(BaseModel):
    passages: list[CitedPassage]


def _call[T: BaseModel](
    schema: type[T],
    *,
    system: str,
    content: list[dict[str, Any]],
    model: str | None,
    request: Callable[[str], Any],
    parse: Callable[[Any], T | None],
) -> T:
    """Cache lookup, offline guard, the API request, stop-reason checks and the cache write."""
    settings = get_settings()
    model = model or settings.model
    key = cache_key(model=model, system=system, content=content, schema=schema)
    path = settings.llm_cache_dir / f"{key}.json"
    if path.exists():
        return schema.model_validate(json.loads(path.read_text())["output"])
    if settings.offline:
        raise LLMCacheMiss(f"{schema.__name__}: no cached response {key[:12]} (offline mode)")

    try:
        response = request(model)
    except anthropic.APIError as exc:
        status = getattr(exc, "status_code", None)
        raise LLMUnavailable(f"{schema.__name__}: API call failed ({exc})", status) from exc
    # Stop reasons first: a truncated or refused reply is partial JSON, not a schema mismatch.
    if response.stop_reason == "refusal":
        details = response.stop_details
        raise LLMRefusal(getattr(details, "category", None), getattr(details, "explanation", None))
    if response.stop_reason == "max_tokens":
        raise LLMError(f"{schema.__name__}: reply truncated at {MAX_TOKENS} tokens")
    try:
        result = parse(response)
    except ValidationError as exc:
        raise LLMError(f"{schema.__name__}: reply did not match the schema") from exc
    if result is None:
        raise LLMError(f"{schema.__name__}: reply did not match the schema")

    _write_atomic(
        path,
        {
            "model": response.model,
            "schema": schema.__name__,
            "request_id": response._request_id,
            "usage": {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
            "output": result.model_dump(mode="json"),
        },
    )
    return result


def _messages(system: str, content: list[dict[str, Any]], model: str) -> dict[str, Any]:
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": system,
        "messages": [{"role": "user", "content": content}],
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",
    }


def structured[T: BaseModel](
    *,
    system: str,
    content: list[dict[str, Any]],
    schema: type[T],
    model: str | None = None,
) -> T:
    """Ask the model for output matching `schema`, served from the disk cache when possible.

    `content` holds Anthropic content blocks (see `text_block`, `image_block`, `pdf_block`).
    Every failure is an `LLMError`: `LLMCacheMiss` offline, `LLMRefusal` on a decline,
    `LLMUnavailable` when the API call fails, plain `LLMError` on a truncated or non-matching
    reply. Nothing is cached unless the reply validated against `schema`.

    Uses `create()` rather than `parse()`: `parse()` validates before returning, so a reply
    cut off at max_tokens would surface as a bare pydantic error instead of a stop reason.
    """
    if any(block.get("citations", {}).get("enabled") for block in content):
        raise ValueError("citations can't be combined with structured output; use cited()")
    output_format = {"type": "json_schema", "schema": anthropic.transform_schema(schema)}

    def parse(response: Any) -> T:
        text = "".join(block.text for block in response.content if block.type == "text")
        return schema.model_validate_json(text)

    return _call(
        schema,
        system=system,
        content=content,
        model=model,
        request=lambda m: _client().beta.messages.create(
            **_messages(system, content, m), output_config={"format": output_format}
        ),
        parse=parse,
    )


def cited(
    *, system: str, content: list[dict[str, Any]], model: str | None = None
) -> list[CitedPassage]:
    """Ask a question about citation-enabled documents and return every cited passage.

    Citations and structured output can't share a request, so this is a separate call. The
    passages are an independent second reading that callers compare with `structured()`.
    Raises like `structured()`; a reply with no citations is an `LLMError`.
    """

    def parse(response: Any) -> Citations | None:
        passages = [
            CitedPassage(
                claim=block.text.strip(),
                cited_text=citation.cited_text,
                document_index=citation.document_index,
                page=getattr(citation, "start_page_number", None),
            )
            for block in response.content
            if block.type == "text" and block.citations
            for citation in block.citations
        ]
        return Citations(passages=passages) if passages else None

    return _call(
        Citations,
        system=system,
        content=content,
        model=model,
        request=lambda m: _client().beta.messages.create(**_messages(system, content, m)),
        parse=parse,
    ).passages
