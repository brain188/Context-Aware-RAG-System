"""Streamlit UI for the RAG API: ask (chat with cited pages) and upload.

It talks to the API over HTTP only (no imports from app/ or pipeline/). Run from
the project root:
    streamlit run ui/streamlit/app.py
Set RAG_API_URL if the API is not on http://localhost:8000, and RAG_API_KEY when the
API requires a key (API_KEYS).
"""

import streamlit as st

from ragui import chat_page, upload_page


def main() -> None:
    st.set_page_config(page_title="Library RAG", page_icon="📚", layout="wide")
    navigation = st.navigation(
        [
            st.Page(chat_page.render, title="Ask", icon="💬", url_path="ask", default=True),
            st.Page(upload_page.render, title="Upload", icon="📤", url_path="upload"),
        ]
    )
    navigation.run()


main()
