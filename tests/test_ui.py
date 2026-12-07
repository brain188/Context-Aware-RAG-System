"""The Streamlit UI (TASKLIST 1.8): its HTTP client, its helpers, and the pages run headless.

The client runs against httpx.MockTransport. The pages run in Streamlit's
AppTest with the API client replaced by a fake, so no server is needed.
"""

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

UI_DIR = Path(__file__).resolve().parent.parent / "ui" / "streamlit"
sys.path.insert(0, str(UI_DIR))

from ragui import shared  # noqa: E402
from ragui.client import ApiClient, ApiError, parse_sse  # noqa: E402
from ragui.view import (  # noqa: E402
    Scope,
    arxiv_url,
    citation_pages,
    is_finished,
    job_caption,
    markdown_math,
    query_payload,
    split_library,
    titles_for,
)

LIBRARY = [
    {"title": "PRML", "chunk_count": 900, "chapters": ["1 Intro", "2 Probability"]},
    {
        "title": "Attention Is All You Need",
        "chunk_count": 40,
        "chapters": ["3 Model Architecture"],
        "source_type": "paper",
    },
]
CITATION = {
    "book": "Attention Is All You Need",
    "chapter": "3 Model Architecture",
    "section": "3.2.1 Scaled Dot-Product Attention",
    "page_start": 4,
    "page_end": 4,
    "chunk_id": "6fa459ea-ee8a-4ca4-894e-db77e160355e",
    "score": 0.91,
    "label": "arXiv:1706.03762 §3.2.1 p.4",
    "marker": "[S1]",
    "source_type": "paper",
    "arxiv_id": "1706.03762",
    "source_id": "arxiv:1706.03762v7",
}


# ---------------------------------------------------------------------------
# The client
# ---------------------------------------------------------------------------


def _client(handler) -> ApiClient:
    return ApiClient("http://api.test/", transport=httpx.MockTransport(handler))


class TestClient:
    def test_parses_an_sse_stream(self) -> None:
        lines = [
            ": keep-alive",
            "event: token",
            'data: {"token": "Hel"}',
            "",
            "event: answer",
            'data: {"text": "Hello"}',
            "",
        ]
        assert list(parse_sse(iter(lines))) == [
            ("token", {"token": "Hel"}),
            ("answer", {"text": "Hello"}),
        ]

    def test_streams_a_query(self) -> None:
        body = 'event: token\ndata: {"token": "A"}\n\nevent: answer\ndata: {"text": "A"}\n\n'
        seen: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(json.loads(request.content))
            return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

        events = list(_client(handler).stream_query({"question": "q", "private": True}))
        assert [e for e, _ in events] == ["token", "answer"]
        assert seen == [{"question": "q", "private": True}]

    def test_api_errors_carry_the_message_and_code(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                400, json={"error": "private_mode_unavailable", "detail": "Private mode is off"}
            )

        with pytest.raises(ApiError) as caught:
            list(_client(handler).stream_query({"question": "q"}))
        assert str(caught.value) == "Private mode is off"
        assert (caught.value.status, caught.value.code) == (400, "private_mode_unavailable")

    def test_sends_the_api_key_and_explains_a_401(self) -> None:
        keys: list[str | None] = []

        def handler(request: httpx.Request) -> httpx.Response:
            keys.append(request.headers.get("X-API-Key"))
            return httpx.Response(401, json={"error": "unauthorized", "detail": "Send a key."})

        client = ApiClient("http://api.test", transport=httpx.MockTransport(handler), api_key="k1")
        with pytest.raises(ApiError, match="RAG_API_KEY") as caught:
            client.library()
        assert keys == ["k1"] and caught.value.status == 401

    def test_an_unreachable_api_is_an_api_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused")

        with pytest.raises(ApiError, match="Cannot reach the API"):
            _client(handler).library()

    def test_missing_things_are_none(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(404, json={"error": "not_found", "detail": "gone"})

        client = _client(handler)
        assert client.chunk("x") is None
        assert client.page_image("book:x", 1) is None
        assert client.job("j") is None

    def test_requests_carry_the_right_fields(self) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if request.url.path == "/api/pages":
                return httpx.Response(200, content=b"\x89PNG")
            return httpx.Response(201, json={"ok": True})

        client = _client(handler)
        assert client.page_image("arxiv:1706.03762v7", 4, chunk_id="c1") == b"\x89PNG"
        client.send_feedback("req-1", "down", "", chunk_id="c1")
        client.upload("prml.pdf", b"%PDF-1.5", "PRML", force=True)
        pages, feedback, upload = requests
        assert dict(pages.url.params) == {
            "source_id": "arxiv:1706.03762v7",
            "page": "4",
            "chunk_id": "c1",
        }
        assert json.loads(feedback.content) == {
            "request_id": "req-1",
            "rating": "down",
            "comment": None,
            "chunk_id": "c1",
        }
        assert b'name="force_reingest"\r\n\r\ntrue' in upload.content
        assert b'filename="prml.pdf"' in upload.content


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class TestView:
    def test_math_delimiters_become_dollars(self) -> None:
        text = r"The loss \(L = -\log p\) and \[ \sum_i x_i \] done."
        assert markdown_math(text) == "The loss $L = -\\log p$ and \n$$\n\\sum_i x_i\n$$\n done."
        assert markdown_math("$x$ stays") == "$x$ stays"

    def test_payload_from_the_scope(self) -> None:
        assert query_payload("q", "s1", Scope()) == {"question": "q", "session_id": "s1"}
        scope = Scope(
            source="paper",
            titles=["Attention Is All You Need"],
            published_after=date(2024, 1, 1),
            latest_papers=5,
            private=True,
            page_from=2,
            page_to=3,
        )
        assert query_payload("q", "s1", scope) == {
            "question": "q",
            "session_id": "s1",
            "source_type": "paper",
            "book_filter": ["Attention Is All You Need"],
            "page_from": 2,
            "page_to": 3,
            "published_after": "2024-01-01",
            "latest_papers": 5,
            "private": True,
        }

    def test_paper_filters_are_not_sent_for_books(self) -> None:
        scope = Scope(source="book", published_after=date(2024, 1, 1), latest_papers=5)
        assert query_payload("q", "s", scope) == {
            "question": "q",
            "session_id": "s",
            "source_type": "book",
        }

    def test_library_and_titles(self) -> None:
        books, papers = split_library(LIBRARY)
        assert [b["title"] for b in books] == ["PRML"]
        assert [p["title"] for p in papers] == ["Attention Is All You Need"]
        assert titles_for(LIBRARY, "paper") == ["Attention Is All You Need"]
        assert titles_for(LIBRARY, "all") == ["PRML", "Attention Is All You Need"]

    def test_citation_pages_and_links(self) -> None:
        assert citation_pages({"page_start": 4, "page_end": 4}) == [4]
        assert citation_pages({"page_start": 4, "page_end": 20}) == [4, 5, 6]
        assert arxiv_url(CITATION) == "https://arxiv.org/abs/1706.03762"
        assert arxiv_url({"arxiv_id": None}) is None

    def test_job_captions(self) -> None:
        assert job_caption({"state": "running", "stage": "embed"}) == "Embedding"
        assert job_caption({"state": "running", "stage": "embed", "attempts": 2}) == (
            "Embedding (attempt 2)"
        )
        done = {"state": "succeeded", "chunks_indexed": 812, "collection": "chunks_v2"}
        assert job_caption(done) == "Indexed 812 chunks into chunks_v2."
        assert job_caption({"state": "failed", "error": "not a PDF"}) == "Failed: not a PDF"
        assert is_finished(done) and is_finished(None)
        assert not is_finished({"state": "queued"})


# ---------------------------------------------------------------------------
# The pages, headless
# ---------------------------------------------------------------------------


class FakeApi:
    """Stands in for ApiClient inside the Streamlit app."""

    def __init__(self) -> None:
        self.queries: list[dict[str, Any]] = []
        self.pages: list[tuple[str, int, str | None]] = []
        self.private_model: str | None = "ollama:qwen3:8b"
        self.verification: dict[str, Any] | None = None

    def info(self) -> dict[str, Any]:
        return {"model": "gemini:gemini-3.8-flash", "private_model": self.private_model}

    def library(self) -> list[dict[str, Any]]:
        return LIBRARY

    def chunk(self, chunk_id: str) -> dict[str, Any]:
        return {
            "chunk_id": chunk_id,
            "text": "We call it Scaled Dot-Product Attention.",
            "metadata": {"section": CITATION["section"]},
        }

    def page_image(self, source_id: str, page: int, chunk_id: str | None = None) -> bytes:
        self.pages.append((source_id, page, chunk_id))
        return _tiny_png()

    def stream_query(self, payload: dict[str, Any]):
        self.queries.append(payload)
        yield "token", {"token": "It divides "}
        yield "token", {"token": r"by \(\sqrt{d_k}\) [S1]."}
        yield "answer", {
            "text": r"It divides by \(\sqrt{d_k}\) [S1].",
            "citations": [CITATION],
            "status": "answered",
            "cache_hit": False,
            "request_id": "req-1",
        }
        if self.verification is not None:
            yield "verification", self.verification


def _tiny_png() -> bytes:
    import fitz

    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 2, 2), False)
    return pix.tobytes("png")


@pytest.fixture
def fake_api(monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    from streamlit.runtime.caching import cache_data_api, cache_resource_api  # noqa: F401
    import streamlit as st

    st.cache_data.clear()
    st.cache_resource.clear()
    api = FakeApi()
    monkeypatch.setattr(shared, "client", lambda: api)
    return api


def _app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(UI_DIR / "app.py"), default_timeout=30)


class TestPages:
    def test_the_ask_page_streams_an_answer_with_its_page(self, fake_api: FakeApi) -> None:
        at = _app().run()
        assert not at.exception
        assert at.title[0].value == "Ask your library"
        session = at.query_params["session"]
        assert session

        at.chat_input[0].set_value("Why scale the dot product?").run()
        assert not at.exception
        [query] = fake_api.queries
        assert query["question"] == "Why scale the dot product?"
        expected = session[0] if isinstance(session, list) else session
        assert query["session_id"] == expected  # the tab's session, kept in the URL
        answers = [m.value for m in at.markdown if "divides by" in m.value]
        assert answers and "$\\sqrt{d_k}$" in answers[-1]  # LaTeX shown as math
        assert any("arXiv:1706.03762 §3.2.1 p.4" in e.label for e in at.expander)

        at.toggle[0].set_value(True).run()
        assert not at.exception
        assert fake_api.pages == [("arxiv:1706.03762v7", 4, CITATION["chunk_id"])]

    def test_the_sidebar_scope_reaches_the_query(self, fake_api: FakeApi) -> None:
        at = _app().run()
        at.sidebar.radio(key="source").set_value("paper").run()
        at.sidebar.radio(key="model_choice").set_value("private").run()
        at.chat_input[0].set_value("Latest on attention?").run()
        assert not at.exception
        query = fake_api.queries[-1]
        assert query["source_type"] == "paper" and query["private"] is True

    def test_a_flagged_answer_gets_a_banner_and_its_sentences(self, fake_api: FakeApi) -> None:
        fake_api.verification = {
            "request_id": "req-1",
            "state": "verified",
            "checker": "llm:fake",
            "checked": 1,
            "flagged": [
                {
                    "sentence": "It divides by root dk.",
                    "markers": ["[S1]"],
                    "verdict": "unsupported",
                    "reason": "S1 gives no reason",
                }
            ],
            "unsupported_ratio": 1.0,
            "status": "low_confidence",
        }
        at = _app().run()
        at.chat_input[0].set_value("Why scale?").run()
        assert not at.exception
        assert any("Low confidence" in w.value for w in at.warning)
        flagged = [e for e in at.expander if "not fully backed" in e.label]
        assert flagged and any("Not supported" in m.value for m in flagged[0].markdown)

    def test_a_clean_check_is_noted(self, fake_api: FakeApi) -> None:
        fake_api.verification = {
            "request_id": "req-1",
            "state": "verified",
            "checked": 1,
            "flagged": [],
            "status": "answered",
        }
        at = _app().run()
        at.chat_input[0].set_value("Why scale?").run()
        assert any("cited sentences checked" in c.value for c in at.caption)
        assert not at.warning

    def test_private_mode_is_disabled_when_off(self, fake_api: FakeApi) -> None:
        fake_api.private_model = None
        at = _app().run()
        assert at.sidebar.radio(key="model_choice").disabled
        assert any("Private mode is off" in c.value for c in at.sidebar.caption)
