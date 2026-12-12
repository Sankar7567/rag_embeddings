"""Load PDF, Markdown, and UTF-8 text files with source provenance."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class DocumentPage:
    text: str
    source: str
    page_number: int | None = None


class DocumentLoader:
    """Read supported documents, preserving a 1-based PDF page number."""

    SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}

    def load_file(self, path: str | Path) -> list[DocumentPage]:
        file_path = Path(path).expanduser()
        if not file_path.is_file():
            raise FileNotFoundError(f"Document does not exist: {file_path}")
        suffix = file_path.suffix.lower()
        if suffix not in self.SUPPORTED_SUFFIXES:
            raise ValueError(
                f"Unsupported document type {suffix!r}; use PDF, Markdown, or text."
            )
        if suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError as exc:
                raise RuntimeError("Install pypdf to read PDF files.") from exc
            reader = PdfReader(str(file_path))
            pages = []
            for number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    pages.append(DocumentPage(text, str(file_path), number))
            return pages

        text = file_path.read_text(encoding="utf-8")
        return [DocumentPage(text, str(file_path), None)] if text.strip() else []

    def load_path(self, path: str | Path) -> list[DocumentPage]:
        """Load one supported file or all supported files under a directory."""
        target = Path(path).expanduser()
        if target.is_file():
            return self.load_file(target)
        if not target.is_dir():
            raise FileNotFoundError(f"Document path does not exist: {target}")
        pages: list[DocumentPage] = []
        for file_path in sorted(p for p in target.rglob("*") if p.is_file()):
            if file_path.suffix.lower() in self.SUPPORTED_SUFFIXES:
                pages.extend(self.load_file(file_path))
        return pages

    def load_many(self, paths: Iterable[str | Path]) -> list[DocumentPage]:
        return [page for path in paths for page in self.load_path(path)]
