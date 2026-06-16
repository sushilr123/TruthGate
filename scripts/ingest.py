from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from app.retriever import ChromaRetriever


RAW_DIR = Path("data/raw")
CHUNKS_DIR = Path("data/chunks")


@dataclass
class ChunkRecord:
    chunk_id: str
    title: str
    section: str
    url: str
    text: str


def read_raw_documents() -> list[dict[str, str]]:
    documents: list[dict[str, str]] = []
    for metadata_path in sorted(RAW_DIR.glob("*.json")):
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
        documents.append({"title": data["title"], "url": data["url"], "content": data["content"]})
    return documents


def split_by_headings(markdown: str) -> list[tuple[str, str]]:
    lines = markdown.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_title = "Introduction"
    current_lines: list[str] = []
    for line in lines:
        if re.match(r"^#{1,3} \S", line):
            if current_lines:
                sections.append((current_title, current_lines))
            current_title = re.sub(r"^#{1,3} \s*", "", line).strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_title, current_lines))
    return [(title, "\n".join(content).strip()) for title, content in sections if "\n".join(content).strip()]


def make_chunks(title: str, url: str, markdown: str, base_id: str) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    for section_title, section_text in split_by_headings(markdown):
        words = section_text.split()
        if not words:
            continue
        max_tokens = 550
        overlap = 80
        start = 0
        part_index = 0
        while start < len(words):
            end = min(len(words), start + max_tokens)
            chunk_text = " ".join(words[start:end]).strip()
            if not chunk_text:
                break
            chunk_id = f"{base_id}-{part_index}"
            chunks.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    title=title,
                    section=section_title,
                    url=url,
                    text=chunk_text,
                )
            )
            if end >= len(words):
                break
            start = max(end - overlap, start + 1)
            part_index += 1
    return chunks


def ingest() -> int:
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    retriever = ChromaRetriever()
    raw_documents = read_raw_documents()
    all_chunks: list[ChunkRecord] = []
    for index, document in enumerate(raw_documents):
        markdown = f"# {document['title']}\n\n{document['content']}"
        all_chunks.extend(make_chunks(document["title"], document["url"], markdown, f"chunk-{index}"))
    jsonl_path = CHUNKS_DIR / "chunks.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for chunk in all_chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    retriever.add_documents([asdict(chunk) for chunk in all_chunks])
    return len(all_chunks)


def main() -> None:
    count = ingest()
    print(json.dumps({"chunks": count}, indent=2))


if __name__ == "__main__":
    main()
