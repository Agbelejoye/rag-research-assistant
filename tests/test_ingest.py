"""End-to-end ingestion tests with extraction faked."""

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from pypdf import PdfWriter

from rag import cli, ingest
from rag.arxiv import save_manifest
from rag.models import Paper

TEXT = "1 Introduction\n" + " ".join(f"token{n}" for n in range(400))


def test_ingest_reports_problems_and_writes_parquet(
    tmp_path: Path, make_paper: Callable[..., Paper], monkeypatch: pytest.MonkeyPatch
) -> None:
    papers = [make_paper(f"2401.0000{n}") for n in range(1, 6)]
    contents = {1: TEXT, 2: TEXT.upper(), 3: "too short"}
    for number in (1, 2, 3, 4):
        (tmp_path / papers[number - 1].filename).touch()

    def fake_extract(pdf: Path) -> list[str]:
        return [contents[int(pdf.name[9])]]  # paper 4 raises KeyError, like a broken PDF

    monkeypatch.setattr(ingest, "extract_pages", fake_extract)
    report = ingest.ingest(papers, tmp_path, tmp_path / "out", len)

    assert report.papers == 1
    assert report.duplicates == ["2401.00002"]
    assert report.unreadable == ["2401.00003", "2401.00004"]
    assert report.missing == ["2401.00005"]
    chunks = ingest.load_chunks(tmp_path / "out" / "chunks_section.parquet")
    assert len(chunks) == report.chunks["section"] > 1
    assert chunks[0].section == "Introduction"
    assert chunks[0].authors == ["A. Author"]


def test_extract_pages_returns_one_text_per_page(tmp_path: Path) -> None:
    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.add_blank_page(100, 100)
    writer.write(tmp_path / "blank.pdf")
    assert ingest.extract_pages(tmp_path / "blank.pdf") == ["", ""]


def test_pdfium_is_used_when_pypdf_loses_the_spaces(monkeypatch: pytest.MonkeyPatch) -> None:
    glued = SimpleNamespace(extract_text=lambda: "Theplatformisdesignedinordertohelp farmers")
    monkeypatch.setattr(ingest, "PdfReader", lambda _: SimpleNamespace(pages=[glued]))
    monkeypatch.setattr(ingest, "_extract_with_pdfium", lambda _: ["The platform is designed"])
    assert ingest.extract_pages(Path("paper.pdf")) == ["The platform is designed"]


def test_glued_share_ignores_urls_and_normal_words() -> None:
    text = "agriculture https://github.com/organisation/repository high-resolution"
    assert ingest.glued_share([text]) == 0
    assert ingest.glued_share(["onewordmadeofmanyjoinedwords next"]) == 0.5


def test_chunk_command_prints_summary(
    tmp_path: Path,
    make_paper: Callable[..., Paper],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "model_token_counter", lambda: len)
    save_manifest([make_paper()], cli.MANIFEST)
    assert cli.main(["chunk"]) == 0
    assert "Missing: 1 2401.00001" in capsys.readouterr().out
