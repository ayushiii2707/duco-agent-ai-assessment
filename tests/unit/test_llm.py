"""The LLM gateway: cache, offline mode, refusals and content parts. No network."""

import json
from types import SimpleNamespace

import httpx2
import openai
import pytest
from pydantic import BaseModel

from duco import llm
from duco.config import REPO_ROOT, Settings


class Answer(BaseModel):
    value: str


class FakeResponses:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def _message(*parts):
    return SimpleNamespace(type="message", content=list(parts))


def _out(text):
    return SimpleNamespace(type="output_text", text=text)


def _response(text='{"value": "ok"}', *, status="completed", reason=None, refusal=None):
    """What the Responses API returns for a structured-output request."""
    parts = [SimpleNamespace(type="refusal", refusal=refusal)] if refusal else [_out(text)]
    return SimpleNamespace(
        status=status,
        incomplete_details=SimpleNamespace(reason=reason) if reason else None,
        output=[_message(*parts)],
        output_text="" if refusal else text,
        model="gpt-5.5",
        usage=SimpleNamespace(input_tokens=12, output_tokens=3),
        _request_id="req_test",
    )


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    """Point the gateway at a temp cache and a fake client; returns the fake's call log."""

    def configure(*, offline=False, response=None, **settings_overrides):
        settings = Settings(
            _env_file=None, offline=offline, llm_cache_dir=tmp_path, **settings_overrides
        )
        monkeypatch.setattr(llm, "get_settings", lambda: settings)
        responses = FakeResponses(response or _response())
        monkeypatch.setattr(llm, "_client", lambda: SimpleNamespace(responses=responses))
        return responses

    return configure


def _ask(content="hello"):
    return llm.structured(system="sys", content=[llm.text_block(content)], schema=Answer)


def test_tests_run_offline():
    assert Settings(_env_file=None).offline


def test_offline_cache_miss_raises_without_calling_the_api(gateway):
    responses = gateway(offline=True)
    with pytest.raises(llm.LLMCacheMiss):
        _ask()
    assert responses.calls == []


def test_reply_is_cached_and_replayed(gateway, tmp_path):
    responses = gateway()
    assert _ask() == Answer(value="ok")
    assert _ask() == Answer(value="ok")
    assert len(responses.calls) == 1
    (cached,) = tmp_path.glob("*.json")
    record = json.loads(cached.read_text())
    assert (record["provider"], record["request_id"]) == ("openai", "req_test")
    gateway(offline=True)
    assert _ask() == Answer(value="ok")  # replays offline once cached


def test_request_uses_a_strict_json_schema(gateway):
    responses = gateway()
    _ask()
    (call,) = responses.calls
    fmt = call["text"]["format"]
    assert (fmt["type"], fmt["name"], fmt["strict"]) == ("json_schema", "Answer", True)
    assert fmt["schema"]["properties"]["value"]["type"] == "string"
    assert fmt["schema"]["additionalProperties"] is False
    assert call["model"] == "gpt-5.5" and call["instructions"] == "sys"
    assert call["store"] is False and "reasoning" not in call
    assert call["input"] == [{"role": "user", "content": [{"type": "input_text", "text": "hello"}]}]


def test_reasoning_effort_is_sent_only_when_set(gateway):
    responses = gateway(reasoning_effort="low")
    _ask()
    assert responses.calls[0]["reasoning"] == {"effort": "low"}


def test_refusal_raises_and_is_not_cached(gateway, tmp_path):
    gateway(response=_response(refusal="I can't help with that."))
    with pytest.raises(llm.LLMRefusal) as caught:
        _ask()
    assert caught.value.category == "refusal"
    assert caught.value.explanation == "I can't help with that."
    assert list(tmp_path.glob("*.json")) == []


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (_response('{"val', status="incomplete", reason="max_output_tokens"), llm.LLMError),
        (_response('{"va', status="incomplete", reason="content_filter"), llm.LLMRefusal),
        (_response('{"value": 7}'), llm.LLMError),
        (_response("not json"), llm.LLMError),
    ],
)
def test_partial_or_mismatched_replies_raise_typed_errors(gateway, tmp_path, response, error):
    gateway(response=response)
    with pytest.raises(error) as caught:
        _ask()
    assert type(caught.value) is error  # never a bare pydantic ValidationError
    assert list(tmp_path.glob("*.json")) == []


def test_api_failures_are_wrapped(gateway, monkeypatch):
    responses = gateway()
    request = httpx2.Request("POST", "https://api.openai.com/v1/responses")

    def fail(**kwargs):
        raise openai.APIConnectionError(request=request)

    monkeypatch.setattr(responses, "create", fail)
    with pytest.raises(llm.LLMUnavailable) as caught:
        _ask()
    assert caught.value.status_code is None
    assert isinstance(caught.value.__cause__, openai.APIConnectionError)


def test_cache_key_covers_everything_that_changes_the_answer():
    base = dict(model="m", system="s", content=[llm.text_block("a")], schema=Answer)

    class Other(BaseModel):
        value: int

    key = llm.cache_key(**base)
    assert key == llm.cache_key(**base)
    for change in (
        {"model": "n"},
        {"system": "t"},
        {"content": [llm.text_block("b")]},
        {"schema": Other},
    ):
        assert llm.cache_key(**(base | change)) != key


def test_content_parts_for_the_input_documents():
    image = llm.image_block(REPO_ROOT / "inputs" / "pt_invoice.png")
    photo = llm.image_block(REPO_ROOT / "inputs" / "surgeon_estimate.jpg")
    pdf = llm.pdf_block(REPO_ROOT / "inputs" / "mri_report.pdf", title="MRI")
    assert image["type"] == "input_image" and image["detail"] == "high"
    assert image["image_url"].startswith("data:image/png;base64,")
    assert photo["image_url"].startswith("data:image/jpeg;base64,")
    assert pdf["type"] == "input_file" and pdf["filename"] == "MRI.pdf"
    assert pdf["file_data"].startswith("data:application/pdf;base64,")
    assert "\n" not in image["image_url"]


def test_unsupported_image_type_is_rejected():
    with pytest.raises(ValueError):
        llm.image_block(REPO_ROOT / "inputs" / "voice_transcript.txt")


ACL = "Complete tear of the anterior cruciate ligament, right knee."


def _cite():
    return llm.cited(system="sys", content=[llm.text_block("Quote the impression.")])


def test_cited_returns_each_quoted_passage(gateway):
    passage = {"claim": "ACL torn", "cited_text": ACL, "page": 2}
    responses = gateway(response=_response(json.dumps({"passages": [passage]})))
    (got,) = _cite()
    assert (got.claim, got.cited_text, got.page) == ("ACL torn", ACL, 2)
    assert responses.calls[0]["text"]["format"]["name"] == "Citations"
    assert _cite() == [got] and len(responses.calls) == 1  # replayed from the cache


def test_a_reply_that_quotes_nothing_is_an_error_and_not_cached(gateway, tmp_path):
    gateway(response=_response('{"passages": []}'))
    with pytest.raises(llm.LLMError, match="quoted nothing"):
        _cite()
    assert list(tmp_path.glob("*.json")) == []


def _real_client(reply):
    """The real SDK client over a mock transport: checks the wire request and reply handling."""
    seen = {}

    def handler(request):
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, json=reply)

    client = openai.OpenAI(
        api_key="test",
        max_retries=0,
        http_client=openai.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return client, seen


def _wire_reply(status, text, reason=None):
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "status": status,
        "incomplete_details": {"reason": reason} if reason else None,
        "model": "gpt-5.5",
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


@pytest.mark.parametrize(
    ("reply", "outcome"),
    [
        (_wire_reply("completed", '{"value": "ok"}'), Answer(value="ok")),
        (_wire_reply("incomplete", '{"value": "o', "max_output_tokens"), llm.LLMError),
    ],
)
def test_real_sdk_request_and_reply_handling(gateway, monkeypatch, reply, outcome):
    gateway()
    client, seen = _real_client(reply)
    monkeypatch.setattr(llm, "_client", lambda: client)
    if isinstance(outcome, BaseModel):
        assert _ask() == outcome
    else:
        with pytest.raises(outcome):
            _ask()
    assert seen["path"] == "/v1/responses"
    assert seen["body"]["text"]["format"]["type"] == "json_schema"
    assert seen["body"]["text"]["format"]["strict"] is True
