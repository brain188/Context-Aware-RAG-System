"""Store uploaded PDFs where the ingest worker can read them.

Files are content-addressed (<sha256>.pdf), so uploading the same book twice
stores it once and the job payload can name it without a path. The folder is
local now (a shared Docker volume); Phase 5 swaps this class for S3.
"""

import hashlib
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from app.errors import IngestRequestError, UploadTooLargeError

_READ_BYTES = 1 << 20
_PDF_MAGIC = b"%PDF-"


class ReadableUpload(Protocol):
    """What the store reads from (FastAPI's UploadFile)."""

    async def read(self, size: int = -1) -> bytes: ...


@dataclass(frozen=True)
class StoredFile:
    name: str  # <sha256>.pdf, relative to the upload folder
    sha256: str
    size: int


class LocalUploadStore:
    """Stream uploads into one folder, hashing as they arrive."""

    def __init__(self, folder: Path, max_bytes: int) -> None:
        self._folder = folder
        self._max_bytes = max_bytes

    def path(self, name: str) -> Path:
        return self._folder / name

    async def save(self, upload: ReadableUpload) -> StoredFile:
        """Write *upload* to <sha256>.pdf and return it.

        Raises:
            IngestRequestError: if the upload is empty or not a PDF.
            UploadTooLargeError: if it exceeds the size limit.
        """
        self._folder.mkdir(parents=True, exist_ok=True)
        partial = self._folder / f".{uuid.uuid4().hex}.part"
        digest, size, head = hashlib.sha256(), 0, b""
        try:
            with partial.open("wb") as out:
                while block := await upload.read(_READ_BYTES):
                    if len(head) < len(_PDF_MAGIC):  # reads may be shorter than the signature
                        head = (head + block)[: len(_PDF_MAGIC)]
                        if not _PDF_MAGIC.startswith(head):
                            raise IngestRequestError("Only PDF files can be ingested.")
                    size += len(block)
                    if size > self._max_bytes:
                        raise UploadTooLargeError(
                            f"The file is over the {self._max_bytes // (1 << 20)} MB limit "
                            "(INGEST_MAX_UPLOAD_MB)."
                        )
                    digest.update(block)
                    out.write(block)
            if size == 0:
                raise IngestRequestError("The uploaded file is empty.")
            if head != _PDF_MAGIC:
                raise IngestRequestError("Only PDF files can be ingested.")
            stored = StoredFile(f"{digest.hexdigest()}.pdf", digest.hexdigest(), size)
            # Same bytes, same name: an existing copy is identical, so either one serves.
            os.replace(partial, self.path(stored.name))
            return stored
        finally:
            partial.unlink(missing_ok=True)
