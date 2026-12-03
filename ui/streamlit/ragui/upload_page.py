"""The Upload page: queue a PDF for ingest and follow its job until the book is queryable."""

from pathlib import Path
from typing import Any

import streamlit as st

from ragui import shared
from ragui.client import ApiError
from ragui.view import is_finished, job_caption

_POLL_SECONDS = 2


def _submit(upload: Any, title: str, force: bool) -> None:
    try:
        job = shared.client().upload(upload.name, upload.getvalue(), title.strip(), force)
    except ApiError as exc:
        if exc.status == 409:
            st.warning(f"{exc} Tick 'Replace it' to re-ingest.")
        else:
            st.error(f"Upload refused: {exc}")
        return
    st.session_state.jobs.insert(0, job)
    st.success(f"Queued '{job['title']}'. It is queryable when its job succeeds.")


@st.fragment(run_every=_POLL_SECONDS)
def jobs_panel() -> None:
    """This session's jobs, refreshed every few seconds while any is still running."""
    jobs: list[dict[str, Any]] = st.session_state.jobs
    if not jobs:
        st.caption("No uploads in this session yet.")
        return
    for i, job in enumerate(jobs):
        if not is_finished(job):
            try:
                latest = shared.client().job(job["job_id"])
            except ApiError as exc:
                st.warning(f"Could not refresh '{job['title']}': {exc}")
                latest = job
            if latest is None:
                job = {**job, "state": "failed", "error": "the job expired or is unknown"}
            else:
                job = latest
            jobs[i] = job
        st.markdown(f"**{job['title']}** · `{job.get('file_name', '')}`")
        if job.get("state") in ("queued", "running"):
            st.progress(float(job.get("progress", 0.0)), text=job_caption(job))
        elif job.get("state") == "succeeded":
            st.success(job_caption(job))
            shared.library.clear()  # the new book shows up in the Ask page's sidebar
        else:
            st.error(job_caption(job))


def render() -> None:
    """The page."""
    st.title("Add a book")
    st.session_state.setdefault("jobs", [])
    st.caption(
        "The PDF is stored and queued; the ingest worker (`python -m pipeline.worker`) "
        "reads, chunks and embeds it. A 1,000-page book takes about an hour on a CPU."
    )
    with st.form("upload", clear_on_submit=True):
        upload = st.file_uploader("PDF", type=["pdf"])
        title = st.text_input("Title", help="Shown in citations. Default: the file name.")
        force = st.checkbox("Replace it if a book with this title is already indexed")
        submitted = st.form_submit_button("Upload and ingest")
    if submitted:
        if upload is None:
            st.warning("Choose a PDF first.")
        else:
            _submit(upload, title or Path(upload.name).stem.replace("_", " "), force)
    st.subheader("Jobs")
    jobs_panel()
