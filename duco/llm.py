"""The only gateway to LLMs: model choice, structured output and the on-disk response cache.

Every LLM call in the project goes through `structured()`, which returns an instance of a
Pydantic schema from `duco.schemas`. Tests never hit the network: they read the cache.
"""

from typing import Any

from pydantic import BaseModel


def structured[T: BaseModel](
    *,
    system: str,
    content: list[dict[str, Any]],
    schema: type[T],
    model: str | None = None,
) -> T:
    """Ask the model for output matching `schema`.

    `content` holds Anthropic content blocks (text, image, document). The response is cached
    on disk, keyed by model, system prompt, content and schema.
    """
    raise NotImplementedError("LLM gateway is not implemented yet")
