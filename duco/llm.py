"""The only gateway to LLMs: model choice, structured output and the on-disk response cache.

Every LLM call goes through `structured()`, which returns an instance of a Pydantic schema
from `duco.schemas`, using OpenAI's Responses API with a strict JSON schema. Responses are
cached on disk, keyed by model, prompt, content and schema, so re-runs replay them. In
offline mode (`DUCO_OFFLINE=1`, always on in tests) a cache miss raises instead of calling
the API.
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

import openai
from openai.lib._pydantic import to_strict_json_schema
from pydantic import BaseModel, ValidationError

from duco.config import get_settings

MAX_OUTPUT_TOKENS = 16_000
"""Includes a reasoning model's hidden reasoning tokens."""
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
    return {"type": "input_text", "text": text}


def image_block(path: Path) -> dict[str, Any]:
    media_type = mimetypes.guess_type(path.name)[0]
    if media_type not in _IMAGE_TYPES:
        raise ValueError(f"unsupported image type for {path.name}: {media_type}")
    # "high" keeps small print legible: the bills' amounts and hand marks matter.
    return {
        "type": "input_image",
        "image_url": f"data:{media_type};base64,{_b64(path)}",
        "detail": "high",
    }


def pdf_block(path: Path, *, title: str | None = None) -> dict[str, Any]:
    return {
        "type": "input_file",
        "filename": f"{title}.pdf" if title else path.name,
        "file_data": f"data:application/pdf;base64,{_b64(path)}",
    }


def cache_key(
    *, model: str, system: str, content: list[dict[str, Any]], schema: type[BaseModel]
) -> str:
    payload = {
        "provider": "openai",
        "model": model,
        "system": system,
        "content": content,
        "schema": schema.__name__,
        "json_schema": schema.model_json_schema(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@cache
def _client() -> openai.OpenAI:
    key = get_settings().openai_api_key
    # Without a key in settings the SDK reads OPENAI_API_KEY from the environment itself.
    return openai.OpenAI(api_key=key.get_secret_value()) if key else openai.OpenAI()


def _write_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


class CitedPassage(BaseModel):
    """One passage the model quoted from a document: the claim and the exact text behind it."""

    claim: str
    cited_text: str
    """Claimed to be verbatim. Callers must find it in the document's own text before use."""
    page: int | None
    """The model's page guess; callers take the page from where the text is found."""


class Citations(BaseModel):
    passages: list[CitedPassage]


def _refusal(response: Any) -> str | None:
    for item in getattr(response, "output", None) or []:
        for part in getattr(item, "content", None) or []:
            if getattr(part, "type", None) == "refusal":
                return part.refusal
    return None


def _call[T: BaseModel](
    schema: type[T],
    *,
    system: str,
    content: list[dict[str, Any]],
    model: str | None,
    accept: Callable[[T], str | None] = lambda _: None,
) -> T:
    """Cache lookup, offline guard, the API request, status checks and the cache write.

    `accept` returns why a schema-valid reply is still unusable; such a reply is not cached.
    """
    settings = get_settings()
    model = model or settings.model
    key = cache_key(model=model, system=system, content=content, schema=schema)
    path = settings.llm_cache_dir / f"{key}.json"
    if path.exists():
        return schema.model_validate(json.loads(path.read_text())["output"])
    if settings.offline:
        raise LLMCacheMiss(f"{schema.__name__}: no cached response {key[:12]} (offline mode)")

    request: dict[str, Any] = {
        "model": model,
        "instructions": system,
        "input": [{"role": "user", "content": content}],
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "store": False,
        "text": {
            "format": {
                "type": "json_schema",
                "name": schema.__name__,
                "schema": to_strict_json_schema(schema),
                "strict": True,
            }
        },
    }
    if settings.reasoning_effort:
        request["reasoning"] = {"effort": settings.reasoning_effort}
    try:
        response = _client().responses.create(**request)
    except openai.APIError as exc:
        status = getattr(exc, "status_code", None)
        raise LLMUnavailable(f"{schema.__name__}: API call failed ({exc})", status) from exc

    # Status first: a truncated or filtered reply is partial JSON, not a schema mismatch.
    if response.status == "incomplete":
        reason = getattr(response.incomplete_details, "reason", None)
        if reason == "content_filter":
            raise LLMRefusal("content_filter", None)
        raise LLMError(f"{schema.__name__}: reply incomplete ({reason or 'unknown reason'})")
    refusal = _refusal(response)
    if refusal is not None:
        raise LLMRefusal("refusal", refusal)
    try:
        result = schema.model_validate_json(response.output_text)
    except ValidationError as exc:
        raise LLMError(f"{schema.__name__}: reply did not match the schema") from exc
    problem = accept(result)
    if problem:
        raise LLMError(f"{schema.__name__}: {problem}")

    _write_atomic(
        path,
        {
            "provider": "openai",
            "model": response.model,
            "schema": schema.__name__,
            "request_id": getattr(response, "_request_id", None),
            "usage": {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
            "output": result.model_dump(mode="json"),
        },
    )
    return result


def structured[T: BaseModel](
    *,
    system: str,
    content: list[dict[str, Any]],
    schema: type[T],
    model: str | None = None,
) -> T:
    """Ask the model for output matching `schema`, served from the disk cache when possible.

    `content` holds Responses API input parts (see `text_block`, `image_block`, `pdf_block`).
    Every failure is an `LLMError`: `LLMCacheMiss` offline, `LLMRefusal` on a refusal or
    content filter, `LLMUnavailable` when the API call fails, plain `LLMError` on a truncated
    or non-matching reply. Nothing is cached unless the reply validated against `schema`.
    """
    return _call(schema, system=system, content=content, model=model)


def cited(
    *, system: str, content: list[dict[str, Any]], model: str | None = None
) -> list[CitedPassage]:
    """Ask for verbatim quotes from the documents in `content`, as an independent reading.

    OpenAI has no document-citation feature, so the model copies each passage itself. Nothing
    here proves a quote is real: callers keep only passages found in the document's own text.
    A reply with no passages is an `LLMError`; otherwise this raises like `structured()`.
    """
    reply = _call(
        Citations,
        system=system,
        content=content,
        model=model,
        accept=lambda r: None if r.passages else "the reply quoted nothing",
    )
    return reply.passages
