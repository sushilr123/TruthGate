from __future__ import annotations

import json
import os
import re
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup
from markdownify import markdownify as md


BASE_URL = os.getenv("DOCS_BASE_URL", "https://fastapi.tiangolo.com/")
RAW_DIR = Path(os.getenv("RAW_DATA_DIR", "data/raw"))
MAX_PAGES = int(os.getenv("MAX_PAGES", "300"))


@dataclass
class PageRecord:
    title: str
    url: str
    content: str


def normalize_url(url: str) -> str:
    parsed = urlparse(url)
    clean = parsed._replace(fragment="", query="")
    path = clean.path if clean.path.endswith("/") else clean.path + "/"
    return urlunparse(clean._replace(path=path))


def slugify(url: str, title: str) -> str:
    parsed = urlparse(url)
    path = parsed.path.strip("/") or "index"
    base = re.sub(r"[^a-zA-Z0-9._-]+", "-", path).strip("-")
    if title:
        title_slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", title.lower()).strip("-")
        if title_slug and title_slug != base:
            base = f"{base}-{title_slug[:40]}"
    return base or "index"


def fetch_html(url: str) -> str:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.text


def extract_internal_links(html: str, base_url: str) -> set[str]:
    soup = BeautifulSoup(html, "html.parser")
    base_domain = urlparse(base_url).netloc
    links: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        href = urljoin(base_url, anchor["href"])
        parsed = urlparse(href)
        if parsed.scheme not in {"http", "https"}:
            continue
        if parsed.netloc != base_domain:
            continue
        normalized = normalize_url(href)
        if normalized.startswith(BASE_URL):
            links.add(normalized)
    return links


def extract_page(html: str, url: str) -> PageRecord:
    soup = BeautifulSoup(html, "html.parser")
    for tag_name in ["script", "style", "nav", "footer", "header", "aside"]:
        for tag in soup.find_all(tag_name):
            tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else url
    main = soup.find("main") or soup.body or soup
    content = md(str(main), heading_style="ATX")
    content = re.sub(r"\n{3,}", "\n\n", content).strip()
    return PageRecord(title=title, url=normalize_url(url), content=content)


def save_record(record: PageRecord) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    slug = slugify(record.url, record.title)
    markdown_path = RAW_DIR / f"{slug}.md"
    metadata_path = RAW_DIR / f"{slug}.json"
    markdown_path.write_text(f"# {record.title}\n\n{record.content}\n", encoding="utf-8")
    metadata_path.write_text(json.dumps(asdict(record), indent=2), encoding="utf-8")


def crawl(start_url: str = BASE_URL, max_pages: int = MAX_PAGES) -> list[PageRecord]:
    visited: set[str] = set()
    queue: deque[str] = deque([normalize_url(start_url)])
    records: list[PageRecord] = []
    while queue and len(records) < max_pages:
        url = queue.popleft()
        if url in visited:
            continue
        visited.add(url)
        try:
            html = fetch_html(url)
        except Exception:
            continue
        record = extract_page(html, url)
        records.append(record)
        save_record(record)
        for link in extract_internal_links(html, url):
            if link not in visited:
                queue.append(link)
    return records


def main() -> None:
    pages = crawl()
    print(json.dumps({"pages": len(pages)}, indent=2))


if __name__ == "__main__":
    main()
