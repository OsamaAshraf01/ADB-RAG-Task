"""Load Markdown lab guides into configurable, overlapping word chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    heading: str
    text: str


def _clean_line(line: str) -> str:
    line = line.replace("`", "").replace("**", "").strip()
    if line.startswith("|"):
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if all(set(cell) <= set("-: ") for cell in cells):
            return ""
        return "; ".join(cell for cell in cells if cell) + "."
    return re.sub(r"^(\d+\.|[-*])\s+", "", line)


def _windows(words: list[str], chunk_size: int, overlap: int) -> list[str]:
    step = chunk_size - overlap
    pieces = []
    for start in range(0, len(words), step):
        window = " ".join(words[start:start + chunk_size]).strip()
        if window:
            pieces.append(window)
        if start + chunk_size >= len(words):
            break
    return pieces


def chunk_markdown(text: str, source: str, chunk_size: int = 120,
                   overlap: int = 30) -> list[Chunk]:
    """Split one Markdown document, keeping headings and applying word overlap."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("need chunk_size > 0 and 0 <= overlap < chunk_size")
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    chunks: list[Chunk] = []
    heading = "Introduction"
    buffer: list[str] = []

    def flush() -> None:
        words = " ".join(buffer).split()
        for piece in _windows(words, chunk_size, overlap):
            chunks.append(Chunk(f"{source}:{len(chunks):04d}", source, heading, piece))

    for line in text.splitlines() + ["# end"]:
        if line.startswith("#"):
            flush()
            buffer = []
            heading = line.lstrip("# ").strip() or "Introduction"
        else:
            cleaned = _clean_line(line)
            if cleaned:
                buffer.append(cleaned)
    return chunks


def load_corpus(data_dir: str | Path | None = None, chunk_size: int = 120,
                overlap: int = 30) -> list[Chunk]:
    """Load every Markdown file in data_dir (by default the bundled lab guides)."""
    directory = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    files = sorted(directory.glob("*.md"))
    if not files:
        raise ValueError(f"no Markdown files found in {directory}")
    chunks: list[Chunk] = []
    for path in files:
        try:
            source = str(path.relative_to(directory.parent))
        except ValueError:
            source = str(path)
        chunks.extend(chunk_markdown(path.read_text(encoding="utf-8"), source,
                                     chunk_size, overlap))
    return chunks
