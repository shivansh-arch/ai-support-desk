"""Turn help-center markdown into retrievable chunks.

Each chunk is one section of a doc (split at ## / ### headings), so a citation can
point at "Returns & Refunds > Refund timing" instead of a random slice of text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    section: str
    text: str

    @property
    def search_text(self) -> str:
        """What retrieval indexes. Headings carry strong signal, so they're included."""
        return " ".join(part for part in (self.title, self.section, self.text) if part)


def chunk_markdown(doc_id: str, markdown: str, max_chars: int = 900) -> list[Chunk]:
    title = doc_id
    path: list[str] = []  # heading path below the H1, e.g. ["Refund timing", "Bank delays"]
    sections: list[tuple[str, list[str]]] = [("", [])]

    for line in markdown.splitlines():
        match = _HEADING.match(line)
        if not match:
            sections[-1][1].append(line)
            continue
        level, heading = len(match.group(1)), match.group(2).strip()
        if level == 1:
            title = heading
            continue
        depth = level - 2  # "##" -> 0, "###" -> 1, ...
        path = path[:depth] + [heading]
        sections.append((" > ".join(path), []))

    chunks: list[Chunk] = []
    for section, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        for piece in _split(body, max_chars):
            chunks.append(Chunk(f"{doc_id}#{len(chunks)}", doc_id, title, section, piece))
    return chunks


def load_docs(docs_dir: str | Path, max_chars: int = 900) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        chunks.extend(chunk_markdown(path.stem, path.read_text(encoding="utf-8"), max_chars))
    return chunks


def _split(body: str, max_chars: int) -> list[str]:
    """Split a section body into pieces of at most max_chars.

    Short bodies stay whole (formatting intact). Long ones are packed sentence by
    sentence, and each new piece starts with the previous piece's last sentence, so
    a fact that straddles a boundary can still be found from either side.
    """
    if len(body) <= max_chars:
        return [body]

    unit_limit = (max_chars - 1) // 2  # two units + a space always fit in one piece
    units: list[str] = []
    for sentence in _SENTENCE_END.split(body):
        sentence = sentence.strip()
        if sentence:
            units.extend(_hard_wrap(sentence, unit_limit) if len(sentence) > unit_limit else [sentence])

    pieces: list[str] = []
    current: list[str] = []
    for unit in units:
        if current and len(" ".join(current + [unit])) > max_chars:
            pieces.append(" ".join(current))
            current = [current[-1], unit]  # one-sentence overlap
        else:
            current.append(unit)
    if current:
        pieces.append(" ".join(current))
    return pieces


def _hard_wrap(text: str, width: int) -> list[str]:
    lines: list[str] = []
    line = ""
    for word in text.split():
        while len(word) > width:
            if line:
                lines.append(line)
                line = ""
            lines.append(word[:width])
            word = word[width:]
        if not line:
            line = word
        elif len(line) + 1 + len(word) <= width:
            line += " " + word
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines
