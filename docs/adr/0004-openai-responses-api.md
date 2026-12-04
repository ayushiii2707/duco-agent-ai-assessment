# ADR-0004: LLM calls use OpenAI's Responses API, with quote-then-verify for the MRI

- Status: Accepted
- Date: 2026-12-04

## Context
Until now `duco/llm.py` was written against the Anthropic SDK, but no Anthropic API key is available to the project. An OpenAI key is. Every LLM caller already goes through the one gateway and asks for a Pydantic schema, so the provider sits behind a single module.

The old gateway used one Anthropic-only feature: document citations. The MRI's second reading pointed at exact spans of the PDF, and the API guaranteed those spans were real. OpenAI has no such feature.

## Decision
- `duco/llm.py` calls `client.responses.create` with `text.format` set to a strict JSON schema, built from the Pydantic model by the SDK's own `to_strict_json_schema`. The reply is still validated with `model_validate_json` before anything uses it.
- Default model `gpt-5.5`, changeable with `DUCO_MODEL`. `DUCO_REASONING_EFFORT` is sent only when set. `store=False`, so OpenAI keeps no copy of the case documents.
- Images are sent as base64 `input_image` parts with `detail: "high"`, and the PDF as a base64 `input_file` part. Both readings get the same parts.
- Failures map to the existing error types, so the graph's routing is unchanged:
  - an API error is `LLMUnavailable`;
  - a refusal or content filter is `LLMRefusal`;
  - a truncated or non-matching reply is `LLMError`.
- **Quote-then-verify replaces citations.** `llm.cited()` asks the model to copy each finding verbatim, with its page. `perception/pdf.py` keeps only passages found in the PDF's own text (pypdf), and takes the page from where the text is found. A quote that is not in the report is dropped, recorded in the trace, and raised as a `cited_quote` warning.
- The cache key includes `"provider": "openai"`, so replies cached under the old provider can never be replayed as OpenAI answers.

## Consequences
- The independence of the two MRI readings is unchanged: they remain separate calls with separate prompts. The guarantee that a citation is real now comes from our own check rather than from the API. That check was already in place for the structured reading, so both readings now trust code, not the model.
- The anti-hallucination checks stay deterministic and provider-neutral. Every LLM reply is checked against the source documents and the code tables before use.
- There was no committed cache to migrate; `.llm_cache/` is local and gitignored.
- A live run of every caller with `gpt-5.5` passed:
  - the MRI's structured and quote readings, with every quote found in the PDF;
  - both bill images, both passes;
  - the transcript plan and facts;
  - the coder, which matched the fixture codes;
  - the letter review.
- Switching back, or to another provider, means rewriting `_call` and the three content-part helpers, and nothing else.
