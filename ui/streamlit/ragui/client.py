"""HTTP client for the RAG API, with no Streamlit in it (so it is testable on its own)."""

import json
from collections.abc import Iterator
from typing import Any

import httpx

# Answers stream for a while; only connecting should fail fast.
DEFAULT_TIMEOUT = httpx.Timeout(connect=5.0, read=180.0, write=60.0, pool=5.0)


class ApiError(Exception):
    """The API answered with an error envelope, or could not be reached."""

    def __init__(self, message: str, status: int | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


def _raise_for(response: httpx.Response) -> None:
    """Raise ApiError with the API's own message for any non-2xx response."""
    if response.is_success:
        return
    try:
        body = response.json()
    except ValueError:
        body = {}
    detail = body.get("detail") or body.get("error") or response.reason_phrase
    if response.status_code == 401:
        detail = f"{detail} Set RAG_API_KEY for the UI (see API_KEYS in infra/.env)."
    raise ApiError(str(detail), status=response.status_code, code=body.get("error"))


def parse_sse(lines: Iterator[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    """(event, data) pairs from Server-Sent Events lines; comments are keep-alives."""
    event, data_lines = "message", []
    for line in lines:
        if not line:  # a blank line ends one event
            if data_lines:
                yield event, json.loads("\n".join(data_lines))
            event, data_lines = "message", []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            event = line[len("event:") :].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:") :].strip())
    if data_lines:
        yield event, json.loads("\n".join(data_lines))


class ApiClient:
    """One connection pool to the API; every method raises ApiError on failure."""

    def __init__(
        self,
        base_url: str,
        transport: httpx.BaseTransport | None = None,
        timeout: httpx.Timeout = DEFAULT_TIMEOUT,
        api_key: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        headers = {"X-API-Key": api_key} if api_key else {}
        self._http = httpx.Client(
            base_url=self.base_url, transport=transport, timeout=timeout, headers=headers
        )

    def close(self) -> None:
        self._http.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(f"Cannot reach the API at {self.base_url}: {exc}") from exc
        _raise_for(response)
        return response

    # -- reading ----------------------------------------------------------------------

    def info(self) -> dict[str, Any]:
        """Models and private mode (GET /api/info)."""
        return self._request("GET", "/api/info").json()

    def library(self) -> list[dict[str, Any]]:
        """Indexed books and papers with their chapters."""
        return self._request("GET", "/api/library").json()["books"]

    def chunk(self, chunk_id: str) -> dict[str, Any] | None:
        """A cited chunk's text and metadata, or None if it is no longer indexed."""
        try:
            return self._request("GET", f"/api/chunks/{chunk_id}").json()
        except ApiError as exc:
            if exc.status == 404:
                return None
            raise

    def page_image(
        self,
        source_id: str | None,
        page: int,
        chunk_id: str | None = None,
        dpi: int | None = None,
    ) -> bytes | None:
        """PNG of a page, with *chunk_id*'s lines highlighted; None when there is none (404).

        Without *source_id* the page is found through the chunk's own document.
        """
        params: dict[str, Any] = {"page": page}
        if source_id:
            params["source_id"] = source_id
        if chunk_id:
            params["chunk_id"] = chunk_id
        if dpi:
            params["dpi"] = dpi
        try:
            return self._request("GET", "/api/pages", params=params).content
        except ApiError as exc:
            if exc.status == 404:
                return None
            raise

    def job(self, job_id: str) -> dict[str, Any] | None:
        """An ingest job's status, or None once it is unknown or expired."""
        try:
            return self._request("GET", f"/api/jobs/{job_id}").json()
        except ApiError as exc:
            if exc.status == 404:
                return None
            raise

    # -- asking -----------------------------------------------------------------------

    def stream_query(self, payload: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
        """POST /api/query and yield its (event, data) pairs: token..., then answer or error."""
        try:
            with self._http.stream("POST", "/api/query", json=payload) as response:
                if not response.is_success:
                    response.read()
                    _raise_for(response)
                yield from parse_sse(response.iter_lines())
        except httpx.HTTPError as exc:
            raise ApiError(f"The answer stream broke off: {exc}") from exc

    # -- writing ----------------------------------------------------------------------

    def send_feedback(
        self,
        request_id: str,
        rating: str,
        comment: str | None = None,
        chunk_id: str | None = None,
    ) -> dict[str, Any]:
        """Thumbs "up" or "down" on an answer, with the citation the reader opened."""
        body = {"request_id": request_id, "rating": rating, "comment": comment or None}
        if chunk_id:
            body["chunk_id"] = chunk_id
        return self._request("POST", "/api/feedback", json=body).json()

    def upload(
        self, filename: str, content: bytes, title: str, force: bool = False
    ) -> dict[str, Any]:
        """Queue a PDF for ingest; returns the job (POST /api/ingest, 202)."""
        files = {"file": (filename, content, "application/pdf")}
        data = {"title": title, "force_reingest": str(force).lower()}
        return self._request("POST", "/api/ingest", files=files, data=data).json()
