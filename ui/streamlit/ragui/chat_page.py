"""The Ask page: chat with streamed answers, citations with their pages, and feedback."""

from datetime import date
from typing import Any

import streamlit as st

from ragui import shared
from ragui.client import ApiError
from ragui.view import (
    STATUS_NOTES,
    Scope,
    flagged_lines,
    arxiv_url,
    citation_pages,
    markdown_math,
    new_session_id,
    query_payload,
    split_library,
    titles_for,
)

_SOURCES = {"all": "Books and papers", "book": "Books", "paper": "Papers"}


# ---------------------------------------------------------------------------
# Session (one per browser tab, kept in the URL so a reload keeps the conversation)
# ---------------------------------------------------------------------------


def session_id() -> str:
    """This tab's conversation id: from the URL (?session=...), or a new one put there."""
    current = st.query_params.get("session")
    if not current:
        current = new_session_id()
        st.query_params["session"] = current
    st.session_state.setdefault("messages", [])
    return current


def new_conversation() -> None:
    st.query_params["session"] = new_session_id()
    st.session_state.messages = []


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def sidebar(documents: list[dict[str, Any]], api_info: dict[str, Any] | None) -> Scope:
    """Library list, search scope and model choice; returns the scope to query with."""
    bar = st.sidebar
    books, papers = split_library(documents)
    with bar.expander(f"Library: {len(books)} books, {len(papers)} papers"):
        for doc in books + papers:
            kind = "paper" if doc in papers else "book"
            st.markdown(f"- **{doc['title']}** · {kind}, {doc['chunk_count']} chunks")

    bar.header("Search")
    scope = Scope()
    scope.source = bar.radio(
        "Sources", list(_SOURCES), format_func=_SOURCES.get, horizontal=True, key="source"
    )
    scope.titles = bar.multiselect(
        "Only these", titles_for(documents, scope.source), help="Empty = all of them."
    )
    if len(scope.titles) == 1:
        chapters = next(d["chapters"] for d in documents if d["title"] == scope.titles[0])
        chapter = bar.selectbox("Chapter or section", ["(any)", *chapters])
        scope.chapter = None if chapter == "(any)" else chapter
    if bar.checkbox("Limit page range"):
        page_from = int(bar.number_input("From page", min_value=1, value=1, step=1))
        page_to = int(bar.number_input("To page", min_value=1, value=page_from + 49, step=1))
        scope.page_from, scope.page_to = page_from, max(page_to, page_from)
    if scope.source != "book":
        if bar.checkbox("Papers published after"):
            scope.published_after = bar.date_input("After", value=date(date.today().year, 1, 1))
        latest = int(bar.number_input("Only the newest N papers (0 = all)", 0, 50, 0, step=1))
        scope.latest_papers = latest or None

    bar.header("Model")
    private_model = (api_info or {}).get("private_model")
    default_model = (api_info or {}).get("model", "the configured cloud model")
    choice = bar.radio(
        "Answer with",
        ["cloud", "private"],
        format_func=lambda c: (
            f"Cloud ({default_model})" if c == "cloud" else f"Private ({private_model or 'off'})"
        ),
        disabled=private_model is None,
        key="model_choice",
    )
    scope.private = choice == "private" and private_model is not None
    if private_model is None:
        bar.caption("Private mode is off: set OLLAMA_GENERATION_MODEL for the API.")
    else:
        bar.caption("Private: every LLM call runs on your machine (Ollama).")

    bar.divider()
    bar.button("New conversation", on_click=new_conversation)
    return scope


# ---------------------------------------------------------------------------
# Answers
# ---------------------------------------------------------------------------


def render_citation(message: dict[str, Any], index: int, citation: dict[str, Any]) -> None:
    """One citation: its source text, and on request its page(s) with the text marked."""
    with st.expander(f"{citation['marker']} {citation['label']}"):
        if url := arxiv_url(citation):
            st.markdown(f"[arXiv abstract page]({url})")
        # Older citations have no source_id; the API then finds the page through the chunk.
        source_id = citation.get("source_id")
        key = f"page-{message['request_id']}-{index}"
        if st.toggle("Show the page", key=key):
            message["opened"] = citation["chunk_id"]  # sent with the feedback
            pages = citation_pages(citation)
            tabs = st.tabs([f"p. {p}" for p in pages]) if len(pages) > 1 else [st.container()]
            for page, tab in zip(pages, tabs):
                with tab:
                    try:
                        png = shared.page_image(source_id, page, citation["chunk_id"])
                    except ApiError as exc:
                        st.warning(f"Page {page} could not be rendered: {exc}")
                        continue
                    if png is None:
                        st.caption(f"Page {page} is not available (the PDF is not on the server).")
                    else:
                        st.image(png, caption=f"{citation['label']}, page {page}")
        chunk = shared.chunk(citation["chunk_id"])
        if chunk is None:
            st.caption("This chunk is no longer in the index (its document was re-ingested).")
        else:
            st.caption(
                f"Section: {chunk['metadata']['section']} · relevance {citation['score']:.2f}"
            )
            st.text(chunk["text"])


def render_feedback(message: dict[str, Any]) -> None:
    """Thumbs, an optional comment, and the citation the reader opened, sent together."""
    request_id = message["request_id"]
    if message.get("feedback"):
        st.caption(f"Feedback sent ({message['feedback']}). Thank you.")
        return
    rating = st.feedback("thumbs", key=f"fb-{request_id}")
    if rating is None:
        return
    verdict = "up" if rating == 1 else "down"
    comment = st.text_input("Comment (optional)", key=f"fb-comment-{request_id}")
    if message.get("opened"):
        st.caption("The page you opened is noted with your feedback.")
    if st.button("Send feedback", key=f"fb-send-{request_id}"):
        try:
            shared.client().send_feedback(request_id, verdict, comment, message.get("opened"))
        except ApiError as exc:
            st.error(f"Feedback not saved: {exc}")
            return
        message["feedback"] = verdict
        st.rerun()


def render_answer(message: dict[str, Any]) -> None:
    """An assistant message: the answer, its status, citations and feedback."""
    st.markdown(markdown_math(message["content"]))
    note = STATUS_NOTES.get(message.get("status", ""))
    if note:
        getattr(st, note[0])(note[1])
    verification = message.get("verification") or {}
    flagged = flagged_lines(verification)
    if flagged:
        with st.expander(f"{len(flagged)} sentence(s) not fully backed by the cited source"):
            for line in flagged:
                st.markdown(line)
    details = []
    if message.get("cache_hit"):
        details.append("served from cache")
    if message.get("private"):
        details.append("answered privately")
    if verification.get("state") == "verified" and not flagged:
        details.append(f"all {verification.get('checked', 0)} cited sentences checked")
    elif verification.get("state") == "failed":
        details.append("the grounding check failed")
    if details:
        st.caption(" · ".join(details).capitalize() + ".")
    for index, citation in enumerate(message.get("citations", [])):
        render_citation(message, index, citation)
    if message.get("request_id"):
        render_feedback(message)


def ask(question: str, session: str, scope: Scope) -> None:
    """Stream one answer into the chat and keep it in the history."""
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        streamed = ""
        message: dict[str, Any] | None = None
        try:
            for event, data in shared.client().stream_query(
                query_payload(question, session, scope)
            ):
                if event == "token":
                    streamed += data["token"]
                    placeholder.markdown(markdown_math(streamed) + "▌")
                elif event == "answer":
                    message = {
                        "role": "assistant",
                        "content": data["text"],
                        "citations": data["citations"],
                        "status": data["status"],
                        "cache_hit": data["cache_hit"],
                        "request_id": data["request_id"],
                        "private": scope.private,
                    }
                    # The text is final; the grounding check may still follow.
                    placeholder.markdown(markdown_math(data["text"]))
                elif event == "verification" and message is not None:
                    message["verification"] = data
                    message["status"] = data["status"]
                elif event == "error":
                    placeholder.empty()
                    st.error(f"The query failed: {data.get('detail') or data.get('error')}")
        except ApiError as exc:
            placeholder.empty()
            st.error(f"Could not get an answer: {exc}")
        if message is not None:
            placeholder.empty()
            st.session_state.messages.append(message)
            render_answer(message)


def render() -> None:
    """The page."""
    st.title("Ask your library")
    session = session_id()
    try:
        documents = shared.library()
    except ApiError as exc:
        st.error(str(exc))
        st.stop()
    try:
        api_info = shared.info()
    except ApiError:
        api_info = None  # an older API: no private mode
    if not documents:
        st.info("Nothing is indexed yet. Add a book on the Upload page, or ingest papers.")
    scope = sidebar(documents, api_info)

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                render_answer(message)
            else:
                st.markdown(message["content"])

    if question := st.chat_input("Ask a question about your books and papers"):
        ask(question, session, scope)
