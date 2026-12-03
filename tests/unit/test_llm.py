"""The LLM gateway: cache, offline mode, refusals and content blocks. No network."""

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from duco import llm
from duco.config import REPO_ROOT, Settings


class Answer(BaseModel):
    value: str


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return self.response

    create = parse


def _response(stop_reason="end_turn", parsed=None, details=None):
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=details,
        parsed_output=parsed,
        model="claude-sonnet-5-5",
        usage=SimpleNamespace(input_tokens=12, output_tokens=3),
        _request_id="req_test",
    )


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    """Point the gateway at a temp cache and a fake client; returns a setter for both."""

    def configure(*, offline=False, response=None):
        settings = Settings(_env_file=None, offline=offline, llm_cache_dir=tmp_path)
        monkeypatch.setattr(llm, "get_settings", lambda: settings)
        messages = FakeMessages(response or _response(parsed=Answer(value="ok")))
        monkeypatch.setattr(
            llm, "_client", lambda: SimpleNamespace(beta=SimpleNamespace(messages=messages))
        )
        return messages

    return configure


def _ask(content="hello"):
    return llm.structured(system="sys", content=[llm.text_block(content)], schema=Answer)


def test_tests_run_offline():
    assert Settings(_env_file=None).offline


def test_offline_cache_miss_raises_without_calling_the_api(gateway):
    messages = gateway(offline=True)
    with pytest.raises(llm.LLMCacheMiss):
        _ask()
    assert messages.calls == []


def test_reply_is_cached_and_replayed(gateway, tmp_path):
    messages = gateway()
    assert _ask() == Answer(value="ok")
    assert _ask() == Answer(value="ok")
    assert len(messages.calls) == 1
    (cached,) = tmp_path.glob("*.json")
    assert '"request_id": "req_test"' in cached.read_text()
    gateway(offline=True)
    assert _ask() == Answer(value="ok")  # replays offline once cached


def test_request_uses_structured_output_and_refusal_fallback(gateway):
    messages = gateway()
    _ask()
    (call,) = messages.calls
    assert call["output_format"] is Answer
    assert call["model"] == "claude-sonnet-5-5"
    assert call["fallbacks"] == "default" and call["betas"] == [llm.FALLBACK_BETA]
    assert call["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]


def test_refusal_raises_with_category_and_is_not_cached(gateway, tmp_path):
    details = SimpleNamespace(category="bio", explanation="declined")
    gateway(response=_response("refusal", details=details))
    with pytest.raises(llm.LLMRefusal) as caught:
        _ask()
    assert caught.value.category == "bio"
    assert list(tmp_path.glob("*.json")) == []


@pytest.mark.parametrize(
    "response", [_response("max_tokens", parsed=Answer(value="x")), _response(parsed=None)]
)
def test_truncated_or_unparsed_replies_raise(gateway, response):
    gateway(response=response)
    with pytest.raises(llm.LLMError):
        _ask()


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


def test_content_blocks_for_the_input_documents():
    image = llm.image_block(REPO_ROOT / "inputs" / "pt_invoice.png")
    photo = llm.image_block(REPO_ROOT / "inputs" / "surgeon_estimate.jpg")
    pdf = llm.pdf_block(REPO_ROOT / "inputs" / "mri_report.pdf", title="MRI", citations=True)
    assert image["source"]["media_type"] == "image/png"
    assert photo["source"]["media_type"] == "image/jpeg"
    assert pdf["source"]["media_type"] == "application/pdf"
    assert pdf["citations"] == {"enabled": True} and pdf["title"] == "MRI"
    assert "\n" not in image["source"]["data"]


def test_unsupported_image_type_is_rejected():
    with pytest.raises(ValueError):
        llm.image_block(REPO_ROOT / "inputs" / "voice_transcript.txt")


def _cited_response(blocks):
    return SimpleNamespace(
        stop_reason="end_turn",
        stop_details=None,
        content=blocks,
        model="claude-sonnet-5-5",
        usage=SimpleNamespace(input_tokens=900, output_tokens=40),
        _request_id="req_cite",
    )


def _text(text, citations=None):
    return SimpleNamespace(type="text", text=text, citations=citations)


ACL_CITATION = SimpleNamespace(
    cited_text="Complete tear of the anterior cruciate ligament, right knee.",
    document_index=0,
    start_page_number=2,
    end_page_number=3,
)


def _cite():
    return llm.cited(system="sys", content=[llm.text_block("Quote the impression.")])


def test_cited_returns_each_passage_with_its_page(gateway):
    messages = gateway(
        response=_cited_response([_text("Impression: "), _text(" ACL torn. ", [ACL_CITATION])])
    )
    (passage,) = _cite()
    assert (passage.claim, passage.page, passage.document_index) == ("ACL torn.", 2, 0)
    assert passage.cited_text == ACL_CITATION.cited_text
    assert "output_format" not in messages.calls[0]  # citations can't share a request with it
    assert _cite() == [passage] and len(messages.calls) == 1  # replayed from the cache


def test_a_reply_without_citations_is_an_error(gateway):
    gateway(response=_cited_response([_text("No citations here.")]))
    with pytest.raises(llm.LLMError):
        _cite()
