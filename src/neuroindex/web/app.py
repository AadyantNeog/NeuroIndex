"""A small local web app: search, cited answers, and a check of every sentence.

One request streams its results as they are ready, one JSON object per line. Papers arrive within a
moment, while writing and checking take seconds, so the reader never stares at a blank page.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from neuroindex.answer.check import CheckedSentence, check_answer_with_llm
from neuroindex.answer.generate import PAPERS, Answer, GenerationError
from neuroindex.ingest.arxiv import clean_latex
from neuroindex.search import Result, SearchEngine
from neuroindex.verify.llm_checker import DoubleChecker

PAGE = Path(__file__).with_name("index.html")
UNCHECKED = "unchecked"


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=300)
    answer: bool = True  # False: only search


def describe(paper: Result) -> dict:
    return {**asdict(paper), "url": paper.url, "abstract": clean_latex(paper.abstract)}


def create_app(engine: SearchEngine, write: Callable[[str, list[Result]], Answer],
               checker: DoubleChecker) -> FastAPI:
    app = FastAPI(title="NeuroIndex", docs_url=None, redoc_url=None)
    search_lock = threading.Lock()  # the search models and database serve one query at a time

    def check(sentence, papers: list[Result]) -> CheckedSentence:
        return check_answer_with_llm(Answer(True, (sentence,)), papers, checker)[0]

    def events(request: Question) -> Iterator[dict]:
        with search_lock:
            papers, times = engine.search(request.question, 10)
        yield {"type": "papers", "papers": [describe(p) for p in papers], "times": times}
        if not request.answer:
            yield {"type": "done"}
            return
        papers = papers[:PAPERS]
        began = time.perf_counter()
        try:
            answer = write(request.question, papers)
        except GenerationError as error:
            yield {"type": "error", "message": str(error)}
            return
        yield {"type": "answer", "answerable": answer.answerable,
               "sentences": [asdict(s) for s in answer.sentences],
               "seconds": time.perf_counter() - began}
        began = time.perf_counter()
        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs = {pool.submit(check, s, papers): i for i, s in enumerate(answer.sentences)}
            for job in as_completed(jobs):
                event = {"type": "check", "index": jobs[job]}
                try:
                    done = job.result()
                    event |= {"verdict": done.verdict, "reason": done.reason}
                except (OSError, ValueError, KeyError):
                    event |= {"verdict": UNCHECKED, "reason": ""}  # never shown as fine
                yield event
        yield {"type": "done", "check_seconds": time.perf_counter() - began}

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return PAGE.read_text(encoding="utf-8").replace("{{papers}}", f"{engine.engine.size:,}")

    @app.post("/api/ask")
    def ask(request: Question) -> StreamingResponse:
        request.question = request.question.strip()
        if not request.question:
            lines = iter(['{"type": "error", "message": "Type a question first."}\n'])
        else:
            lines = (json.dumps(event) + "\n" for event in events(request))
        return StreamingResponse(lines, media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store"})

    return app
