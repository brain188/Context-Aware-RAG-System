"""The API client and cached reads, shared by every page of the app."""

import os
from typing import Any

import streamlit as st

from ragui.client import ApiClient

API_URL_ENV = "RAG_API_URL"
API_KEY_ENV = "RAG_API_KEY"  # one of the API's keys (API_KEYS), when it requires one
DEFAULT_API_URL = "http://localhost:8000"


@st.cache_resource
def client() -> ApiClient:
    """One client (and connection pool) for the whole Streamlit server."""
    return ApiClient(
        os.environ.get(API_URL_ENV, DEFAULT_API_URL), api_key=os.environ.get(API_KEY_ENV) or None
    )


@st.cache_data(ttl=60, show_spinner=False)
def library() -> list[dict[str, Any]]:
    return client().library()


@st.cache_data(ttl=300, show_spinner=False)
def info() -> dict[str, Any]:
    return client().info()


@st.cache_data(show_spinner=False, max_entries=500)
def chunk(chunk_id: str) -> dict[str, Any] | None:
    return client().chunk(chunk_id)


@st.cache_data(show_spinner=False, max_entries=200)
def page_image(source_id: str | None, page: int, chunk_id: str | None) -> bytes | None:
    """A rendered page (the API caches it too; a source_id's pages never change)."""
    return client().page_image(source_id, page, chunk_id=chunk_id)
