"""Tests for the arXiv client. All HTTP is faked."""

from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from rag.arxiv import (
    ArxivClient,
    ArxivError,
    download_papers,
    load_manifest,
    merge_results,
    parse_feed,
    save_manifest,
)
from rag.models import Paper

Handler = Callable[[httpx.Request], httpx.Response]


def entry(arxiv_id: str) -> str:
    return f"""<entry>
      <id>http://arxiv.org/abs/{arxiv_id}</id>
      <title>Drone
        imagery</title>
      <published>2023-05-06T00:00:00Z</published>
      <summary> A  summary. </summary>
      <author><name>Ada One</name></author><author><name>Bo Two</name></author>
      <category term="cs.CV"/><category term="eess.IV"/>
    </entry>"""


def feed(*ids: str) -> bytes:
    body = "".join(entry(i) for i in ids)
    return f'<feed xmlns="http://www.w3.org/2005/Atom">{body}</feed>'.encode()


def make_client(handler: Handler) -> tuple[ArxivClient, list[float]]:
    sleeps: list[float] = []
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return ArxivClient(http, sleep=sleeps.append), sleeps


def test_parse_feed_reads_metadata() -> None:
    [paper] = parse_feed(feed("2305.01234v3"))
    assert (paper.arxiv_id, paper.version, paper.year) == ("2305.01234", 3, 2023)
    assert paper.title == "Drone imagery"
    assert paper.authors == ["Ada One", "Bo Two"]
    assert paper.categories == ["cs.CV", "eess.IV"]
    assert paper.pdf_url == "https://arxiv.org/pdf/2305.01234v3"


def test_parse_feed_handles_old_ids_and_rejects_unsafe_ones() -> None:
    papers = parse_feed(feed("cs/0112017v1", "../../etc/passwdv1"))
    assert [p.filename for p in papers] == ["cs_0112017v1.pdf"]


def test_search_pages_through_results() -> None:
    starts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        start, count = (int(request.url.params[k]) for k in ("start", "max_results"))
        starts.append(str(start))
        ids = [f"2305.{n:05d}v1" for n in range(start, start + count)]
        return httpx.Response(200, content=feed(*ids))

    client, sleeps = make_client(handler)
    assert len(client.search("q", 150)) == 150
    assert starts == ["0", "100"]
    assert sleeps == [3.0]


def test_temporary_errors_are_retried_with_backoff(make_paper: Callable[..., Paper]) -> None:
    responses = iter([httpx.Response(503), httpx.Response(200, content=b"%PDF-1.5")])
    client, sleeps = make_client(lambda _: next(responses))
    assert client.fetch_pdf(make_paper()) == b"%PDF-1.5"
    assert sleeps == [6.0]


def test_permanent_errors_are_not_retried(make_paper: Callable[..., Paper]) -> None:
    client, sleeps = make_client(lambda _: httpx.Response(404))
    with pytest.raises(ArxivError, match="404"):
        client.fetch_pdf(make_paper())
    assert sleeps == []


def test_download_skips_existing_and_reports_non_pdfs(
    tmp_path: Path, make_paper: Callable[..., Paper]
) -> None:
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path)
        is_bad = "00003" in request.url.path
        return httpx.Response(200, content=b"<html>" if is_bad else b"%PDF-1.5")

    papers = [make_paper(f"2401.0000{n}") for n in (1, 2, 3)]
    (tmp_path / papers[0].filename).write_bytes(b"%PDF-old")
    client, _ = make_client(handler)

    assert download_papers(client, papers, tmp_path, log=lambda _: None) == ["2401.00003"]
    assert requested == ["/pdf/2401.00002v2", "/pdf/2401.00003v2"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["2401.00001v2.pdf", "2401.00002v2.pdf"]


def test_merge_interleaves_and_drops_repeats(make_paper: Callable[..., Paper]) -> None:
    a, b = make_paper("2401.00001", "First"), make_paper("2401.00002", "Second")
    same_title = make_paper("2401.00003", "FIRST!")
    c = make_paper("2401.00004", "Third")
    assert merge_results([[a, b], [c, same_title, a]], limit=10) == [a, c, b]
    assert merge_results([[a, b], [c]], limit=2) == [a, c]


def test_manifest_round_trip(tmp_path: Path, make_paper: Callable[..., Paper]) -> None:
    papers = [make_paper(title="Nyström\u2028attention"), make_paper("2401.00002")]
    save_manifest(papers, tmp_path / "papers.jsonl")
    assert load_manifest(tmp_path / "papers.jsonl") == papers
