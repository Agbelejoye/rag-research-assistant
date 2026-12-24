"""Tests for the evaluation harness and question drafting. No model is called."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from rag import cli
from rag.drafts import draft_questions, pick_passages, unanswerable_drafts
from rag.embed import Embedder
from rag.evaluate import (
    AnswerResult,
    GoldenItem,
    Source,
    evaluate_answer,
    evaluate_answers,
    evaluate_retrieval,
    is_relevant,
    load_golden,
    save_golden,
    summarize_answers,
)
from rag.index import SearchIndex, build_index, load_index
from rag.ingest import save_chunks
from rag.llm import LLMError, RateLimitError
from rag.models import Chunk, Paper

TEXTS = (
    "LiDAR point clouds measure canopy height of wheat plots across the season.",
    "Weed detection in cotton uses YOLO models on drone images of the rows.",
    "Soil moisture sensors guide irrigation schedules for maize in dry years.",
)


class Scripted:
    """Returns prepared replies in order and records prompts."""

    name = "scripted"

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def complete(self, system: str, prompt: str, schema: dict) -> str:
        self.prompts.append(prompt)
        return self.replies.pop(0)


def make_chunks(make_paper: Callable[..., Paper]) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"2401.0000{n}v2:section:0",
            **make_paper(f"2401.0000{n}", f"Paper {n}").model_dump(
                include={"arxiv_id", "title", "authors", "year", "url"}
            ),
            section="Results",
            page_start=n,
            page_end=n + 1,
            n_words=12,
            n_tokens=16,
            text=text,
        )
        for n, text in enumerate(TEXTS, start=1)
    ]


@pytest.fixture
def index(tmp_path: Path, make_paper: Callable[..., Paper], embedder: Embedder) -> SearchIndex:
    path = tmp_path / "data/processed/chunks_section.parquet"
    save_chunks(make_chunks(make_paper), path)
    save_chunks(make_chunks(make_paper), path.with_name("chunks_fixed.parquet"))
    for strategy in ("section", "fixed"):
        build_index(
            path.with_name(f"chunks_{strategy}.parquet"),
            tmp_path / f"data/index/{strategy}",
            embedder,
        )
    return load_index(path, tmp_path / "data/index/section", embedder)


def item(question: str, arxiv_id: str = "2401.00002", pages: list[int] | None = None) -> GoldenItem:
    return GoldenItem(
        id=question[:10],
        question=question,
        sources=[Source(arxiv_id=arxiv_id, pages=pages or [])],
        reference_answer="YOLO models.",
    )


def judgement(faithful: str = "yes", correct: str = "partial") -> str:
    return json.dumps({"faithfulness": faithful, "correctness": correct, "explanation": "ok"})


def test_golden_file_round_trip(tmp_path: Path) -> None:
    items = [item("Which models detect weeds?", pages=[2]), *unanswerable_drafts()[:1]]
    save_golden(items, tmp_path / "golden.jsonl")
    assert load_golden(tmp_path / "golden.jsonl") == items
    assert items[1].answerable is False and items[1].status == "draft"


def test_relevance_checks_paper_and_pages(make_paper: Callable[..., Paper]) -> None:
    chunk = make_chunks(make_paper)[1]  # paper 2, pages 2-3
    assert is_relevant(chunk, [Source(arxiv_id="2401.00002")])
    assert is_relevant(chunk, [Source(arxiv_id="2401.00002", pages=[3, 9])])
    assert not is_relevant(chunk, [Source(arxiv_id="2401.00002", pages=[4])])
    assert not is_relevant(chunk, [Source(arxiv_id="2401.00001", pages=[2])])


def test_retrieval_scores(index: SearchIndex) -> None:
    items = [
        item("weed detection in cotton with YOLO drone images", pages=[2]),
        item("weed detection in cotton with YOLO drone images", pages=[9]),
        *unanswerable_drafts()[:1],
    ]
    scores = evaluate_retrieval(index, items, "dense")
    assert scores.questions == 2
    assert scores.recall_at_5 == 0.5 and scores.mrr_at_10 == 0.5
    assert scores.paper_recall_at_5 == 1.0
    with pytest.raises(ValueError, match="No answerable"):
        evaluate_retrieval(index, unanswerable_drafts(), "dense")


def test_answer_grading(index: SearchIndex) -> None:
    question = "weed detection in cotton with YOLO drone images"
    answer = json.dumps(
        {
            "answer": "YOLO [1]. Soil [3].",
            "cited_passages": [1, 3],
            "confidence": "high",
            "not_in_corpus": False,
        }
    )
    llm, judge = Scripted(answer), Scripted(judgement("partial", "yes"))
    result = evaluate_answer(item(question), index, llm, judge, k=3)
    assert result.abstention_correct and not result.said_not_in_corpus
    assert result.citation_precision == 0.5
    assert (result.faithfulness, result.correctness) == (0.5, 1.0)
    assert "<reference_answer>\nYOLO models.\n</reference_answer>" in judge.prompts[0]


def test_unanswerable_questions_count_refusals(index: SearchIndex) -> None:
    [unanswerable] = unanswerable_drafts()[:1]
    result = evaluate_answer(unanswerable, index, Scripted(), Scripted())
    assert result.said_not_in_corpus and result.abstention_correct
    assert result.faithfulness is None and result.citation_precision is None


def test_bad_judge_replies_raise(index: SearchIndex) -> None:
    answer = json.dumps(
        {"answer": "YOLO [1].", "cited_passages": [1], "confidence": "high", "not_in_corpus": False}
    )
    with pytest.raises(LLMError, match="grading format"):
        evaluate_answer(
            item("weed detection in cotton with YOLO drone images"),
            index,
            Scripted(answer),
            Scripted("{}"),
        )


def test_run_stops_at_rate_limit_and_keeps_results() -> None:
    items = [item(f"question {n}") for n in range(4)]
    calls: list[str] = []

    def grade(golden: GoldenItem) -> AnswerResult:
        calls.append(golden.id)
        if len(calls) == 2:
            raise LLMError("bad reply")
        if len(calls) == 3:
            raise RateLimitError("daily limit")
        return AnswerResult(golden.id, True, "a", False, True, 1.0, 1.0, 0.5)

    logs: list[str] = []
    results = evaluate_answers(items, grade, logs.append)
    assert [r.error for r in results] == ["", "bad reply"]
    assert "Stopped after 2 questions: daily limit" in logs


def test_summary_averages_only_where_scores_apply() -> None:
    results = [
        AnswerResult("a", True, "x", False, True, 1.0, 1.0, 0.5),
        AnswerResult("b", True, "", True, False),
        AnswerResult("c", False, "", True, True),
        AnswerResult("d", False, "y", False, False, None, 0.0, None),
        AnswerResult("e", True, "", False, False, error="bad"),
    ]
    summary = summarize_answers(results)
    assert summary["questions"] == 5 and summary["errors"] == 1
    assert summary["answered_when_answerable"] == 0.5
    assert summary["refused_when_unanswerable"] == 0.5
    assert summary["citation_precision"] == 1.0
    assert summary["faithfulness"] == 0.5
    assert summary["correctness"] == 0.5


def test_pick_passages_skips_front_matter_and_tables(make_paper: Callable[..., Paper]) -> None:
    good, front, table = (
        make_chunks(make_paper)[0].model_copy(update=u)
        for u in (
            {"n_words": 120},
            {"n_words": 120, "section": "Front matter", "arxiv_id": "2401.00009"},
            {"n_words": 120, "text": "0.91 0.88 0.77 " * 20, "arxiv_id": "2401.00008"},
        )
    )
    assert pick_passages([good, front, table], count=5) == [good]


def test_draft_questions_link_each_question_to_its_passage(
    make_paper: Callable[..., Paper],
) -> None:
    chunks = make_chunks(make_paper)
    reply = json.dumps(
        {
            "questions": [
                {
                    "passage": 2,
                    "question": "Which detector finds weeds in cotton?",
                    "answer": "YOLO",
                },
                {"passage": 7, "question": "Invented", "answer": "x"},
            ]
        }
    )
    llm = Scripted(reply, "not json")
    logs: list[str] = []
    items = draft_questions(chunks[:2] + chunks[2:], llm, batch_size=2, log=logs.append)
    assert len(items) == 1
    assert items[0].sources == [Source(arxiv_id="2401.00002", pages=[2, 3])]
    assert items[0].reference_answer == "YOLO" and items[0].status == "draft"
    assert any(line.startswith("Skipped passages 3-3") for line in logs)


def test_eval_commands(
    tmp_path: Path,
    index: SearchIndex,
    embedder: Embedder,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "make_embedder", lambda _: embedder)
    save_golden(
        [item("weed detection in cotton with YOLO drone images"), *unanswerable_drafts()[:2]],
        cli.DRAFT_FILE,
    )
    assert cli.main(["eval-retrieval"]) == 0
    assert "| section | hybrid | 1.00 |" in capsys.readouterr().out
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    assert cli.main(["eval-answers"]) == 1
    assert "never spends money" in capsys.readouterr().err
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    assert cli.main(["eval-answers"]) == 0
    output = capsys.readouterr().out
    assert "questions: 3" in output and "refused_when_unanswerable: 1.00" in output
    assert (tmp_path / "eval/results/answers.jsonl").exists()
    assert cli.main(["eval-draft"]) == 1
