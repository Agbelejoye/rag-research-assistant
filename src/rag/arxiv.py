"""Search arXiv and download papers politely (one request every three seconds)."""

import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable
from itertools import zip_longest
from pathlib import Path

import httpx

from rag.models import Paper

API_URL = "https://export.arxiv.org/api/query"
REQUEST_INTERVAL_SECONDS = 3.0
PAGE_SIZE = 100
MAX_ATTEMPTS = 4
DEFAULT_QUERIES = (
    'abs:"precision agriculture"',
    "(abs:UAV OR abs:drone) AND (abs:crop OR abs:agricultural OR abs:plant)",
    'abs:"remote sensing" AND (abs:crop OR abs:agricultural OR abs:vegetation)',
)

_ATOM = "{http://www.w3.org/2005/Atom}"
_ID_PATTERN = re.compile(r"/abs/((?:\d{4}\.\d{4,5})|(?:[a-z-]+(?:\.[A-Z]{2})?/\d{7}))v(\d+)$")


class ArxivError(RuntimeError):
    """Raised when arXiv cannot serve a request after all retries."""


class ArxivClient:
    """Small arXiv client that spaces out requests and retries temporary failures."""

    def __init__(
        self, http: httpx.Client | None = None, sleep: Callable[[float], None] = time.sleep
    ) -> None:
        self._http = http or httpx.Client(
            timeout=60, follow_redirects=True, headers={"User-Agent": "rag-research-assistant/0.1"}
        )
        self._sleep = sleep
        self._has_requested = False

    def search(self, query: str, limit: int) -> list[Paper]:
        """Return up to `limit` papers matching an arXiv query, most relevant first."""
        papers: list[Paper] = []
        while len(papers) < limit:
            page_size = min(PAGE_SIZE, limit - len(papers))
            params = {
                "search_query": query,
                "start": str(len(papers)),
                "max_results": str(page_size),
                "sortBy": "relevance",
            }
            page = parse_feed(self._get(API_URL, params).content)
            papers.extend(page)
            if len(page) < page_size:
                break
        return papers

    def fetch_pdf(self, paper: Paper) -> bytes:
        """Download one paper, checking that the response really is a PDF."""
        content = self._get(paper.pdf_url).content
        if not content.startswith(b"%PDF"):
            raise ArxivError(f"{paper.arxiv_id}: response is not a PDF")
        return content

    def _get(self, url: str, params: dict[str, str] | None = None) -> httpx.Response:
        reason = ""
        for attempt in range(MAX_ATTEMPTS):
            if self._has_requested:
                self._sleep(REQUEST_INTERVAL_SECONDS * 2**attempt)
            self._has_requested = True
            try:
                response = self._http.get(url, params=params)
            except httpx.TransportError as error:
                reason = type(error).__name__
                continue
            if response.is_success:
                return response
            reason = f"HTTP {response.status_code}"
            if response.status_code != 429 and response.status_code < 500:
                break
        raise ArxivError(f"{url}: {reason}")


def parse_feed(xml: bytes) -> list[Paper]:
    """Parse an arXiv Atom feed, skipping entries without a valid arXiv id."""
    entries = ET.fromstring(xml).findall(f"{_ATOM}entry")
    return [paper for entry in entries if (paper := _parse_entry(entry)) is not None]


def _parse_entry(entry: ET.Element) -> Paper | None:
    match = _ID_PATTERN.search(_text(entry, "id"))
    if match is None:
        return None
    arxiv_id, version = match.group(1), int(match.group(2))
    published = _text(entry, "published")[:10]
    return Paper(
        arxiv_id=arxiv_id,
        version=version,
        title=_text(entry, "title"),
        authors=[_text(author, "name") for author in entry.findall(f"{_ATOM}author")],
        year=int(published[:4]),
        published=published,
        url=f"https://arxiv.org/abs/{arxiv_id}v{version}",
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}v{version}",
        categories=[c.attrib["term"] for c in entry.findall(f"{_ATOM}category")],
        abstract=_text(entry, "summary"),
    )


def _text(element: ET.Element, tag: str) -> str:
    return " ".join((element.findtext(f"{_ATOM}{tag}") or "").split())


def merge_results(results: Iterable[list[Paper]], limit: int) -> list[Paper]:
    """Interleave ranked result lists, dropping papers with a repeated id or title."""
    merged: list[Paper] = []
    seen: set[str] = set()
    for rank in zip_longest(*results):
        for paper in rank:
            if paper is None:
                continue
            keys = {paper.arxiv_id, re.sub(r"\W+", "", paper.title.lower())}
            if seen.isdisjoint(keys):
                merged.append(paper)
            seen |= keys
    return merged[:limit]


def download_papers(
    client: ArxivClient, papers: list[Paper], pdf_dir: Path, log: Callable[[str], None] = print
) -> list[str]:
    """Download missing PDFs and return the ids that failed. Safe to run again."""
    pdf_dir.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []
    for number, paper in enumerate(papers, start=1):
        target = pdf_dir / paper.filename
        if target.exists():
            continue
        try:
            content = client.fetch_pdf(paper)
        except ArxivError as error:
            log(f"[{number}/{len(papers)}] failed: {error}")
            failed.append(paper.arxiv_id)
            continue
        partial = target.with_suffix(".part")
        partial.write_bytes(content)
        partial.replace(target)
        log(f"[{number}/{len(papers)}] {paper.arxiv_id}")
    return failed


def save_manifest(papers: list[Paper], path: Path) -> None:
    """Write paper metadata as JSON Lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{paper.model_dump_json()}\n" for paper in papers), encoding="utf-8")


def load_manifest(path: Path) -> list[Paper]:
    """Read paper metadata written by `save_manifest`."""
    lines = path.read_text(encoding="utf-8").split("\n")
    return [Paper.model_validate_json(line) for line in lines if line]
