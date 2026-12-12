"""Recursive separator-aware chunking with deterministic chunk provenance."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from .document_loader import DocumentPage


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    text: str
    source: str
    page_number: int | None
    chunk_index: int


class RecursiveTextChunker:
    """Split text at paragraph, line, sentence, then word boundaries."""

    def __init__(self, chunk_size: int = 450, chunk_overlap: int = 80):
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be between 0 and chunk_size - 1")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._separators = ("\n\n", "\n", ". ", " ", "")

    @staticmethod
    def _split_preserving(text: str, separator: str) -> list[str]:
        if not separator:
            return list(text)
        pieces = text.split(separator)
        result = [piece + separator for piece in pieces[:-1]]
        if pieces[-1]:
            result.append(pieces[-1])
        return result

    def _recursive_split(self, text: str, separator_index: int = 0) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text else []
        if separator_index >= len(self._separators):
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        separator = self._separators[separator_index]
        pieces = self._split_preserving(text, separator)
        if len(pieces) == 1:
            return self._recursive_split(text, separator_index + 1)
        atoms: list[str] = []
        for piece in pieces:
            if len(piece) > self.chunk_size:
                atoms.extend(self._recursive_split(piece, separator_index + 1))
            elif piece:
                atoms.append(piece)
        return atoms

    def _merge_with_overlap(self, atoms: list[str]) -> list[str]:
        chunks: list[str] = []
        current = ""
        for atom in atoms:
            if not atom:
                continue
            remaining = atom
            while remaining:
                room = self.chunk_size - len(current)
                if len(remaining) <= room:
                    current += remaining
                    remaining = ""
                else:
                    if room:
                        current += remaining[:room]
                        remaining = remaining[room:]
                    chunks.append(current)
                    current = current[-self.chunk_overlap :] if self.chunk_overlap else ""
        if current:
            chunks.append(current)
        return [chunk for chunk in chunks if chunk.strip()]

    def split_text(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []
        return self._merge_with_overlap(self._recursive_split(text))

    def split_documents(self, pages: list[DocumentPage]) -> list[TextChunk]:
        output: list[TextChunk] = []
        for page in pages:
            for index, text in enumerate(self.split_text(page.text)):
                identity = f"{page.source}\0{page.page_number}\0{index}\0{text}"
                chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
                output.append(TextChunk(chunk_id, text, page.source, page.page_number, index))
        return output
