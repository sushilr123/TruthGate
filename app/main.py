from __future__ import annotations

import time
from functools import lru_cache
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.generator import Generator, make_generator
from app.reranker import Reranker, make_reranker
from app.retriever import ChromaRetriever, make_retriever
from app.truthgate import TruthGate, make_truthgate


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


class AskResponse(BaseModel):
    type: str
    answer: str
    citations: list[dict[str, str]]
    latency: float
    cost: float
    confidence: float | None = None
    reason: str | None = None


app = FastAPI(title="TruthGate", version="1.0.0")


@lru_cache(maxsize=1)
def get_services() -> tuple[ChromaRetriever, Reranker, TruthGate, Generator]:
    return make_retriever(), make_reranker(), make_truthgate(), make_generator()


def answer_question(question: str) -> dict[str, Any]:
    retriever, reranker, gate, generator = get_services()
    start = time.perf_counter()
    retrieved = retriever.retrieve(question, top_k=15)
    ranked = reranker.rerank(question, retrieved, top_k=5)
    decision = gate.decide(question, ranked)
    generation = generator.generate(question, ranked, decision)
    latency = time.perf_counter() - start
    response_type = "answer" if decision.action == "answer" else "refusal"
    return {
        "type": response_type,
        "answer": generation.answer,
        "citations": generation.citations,
        "latency": round(latency, 3),
        "cost": generation.cost,
        "confidence": round(decision.confidence, 3),
        "reason": decision.reason,
    }


@app.get("/")
def root() -> HTMLResponse:
        html = """<!doctype html>
<html lang="en">
    <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <title>TruthGate</title>
        <style>
            :root {
                color-scheme: dark;
                --bg: #0b1020;
                --panel: rgba(17, 24, 39, 0.92);
                --panel-border: rgba(148, 163, 184, 0.18);
                --text: #e5eefb;
                --muted: #9fb0c9;
                --accent: #60a5fa;
                --accent-2: #34d399;
            }

            * {
                box-sizing: border-box;
            }

            body {
                margin: 0;
                min-height: 100vh;
                font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
                color: var(--text);
                background:
                    radial-gradient(circle at top left, rgba(96, 165, 250, 0.18), transparent 30%),
                    radial-gradient(circle at 85% 20%, rgba(52, 211, 153, 0.15), transparent 26%),
                    linear-gradient(160deg, #050816 0%, #0b1020 45%, #111827 100%);
                display: grid;
                place-items: center;
                padding: 24px;
            }

            .card {
                width: min(920px, 100%);
                border: 1px solid var(--panel-border);
                background: var(--panel);
                border-radius: 24px;
                padding: 40px;
                box-shadow: 0 24px 80px rgba(0, 0, 0, 0.35);
                backdrop-filter: blur(18px);
            }

            .eyebrow {
                display: inline-flex;
                align-items: center;
                gap: 10px;
                color: var(--accent-2);
                font-size: 13px;
                font-weight: 700;
                letter-spacing: 0.12em;
                text-transform: uppercase;
            }

            .eyebrow::before {
                content: "";
                width: 10px;
                height: 10px;
                border-radius: 999px;
                background: var(--accent-2);
                box-shadow: 0 0 18px var(--accent-2);
            }

            h1 {
                margin: 18px 0 12px;
                font-size: clamp(40px, 7vw, 74px);
                line-height: 0.95;
                letter-spacing: -0.05em;
            }

            p {
                margin: 0;
                max-width: 60ch;
                color: var(--muted);
                font-size: 18px;
                line-height: 1.7;
            }

            .grid {
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 16px;
                margin-top: 30px;
            }

            .tile {
                border: 1px solid var(--panel-border);
                border-radius: 18px;
                padding: 18px;
                background: rgba(255, 255, 255, 0.03);
            }

            .tile h2 {
                margin: 0 0 8px;
                font-size: 15px;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: var(--accent);
            }

            .tile p {
                font-size: 15px;
                line-height: 1.6;
            }

            .links {
                display: flex;
                flex-wrap: wrap;
                gap: 12px;
                margin-top: 28px;
            }

            a {
                color: var(--text);
                text-decoration: none;
                border: 1px solid var(--panel-border);
                border-radius: 999px;
                padding: 10px 16px;
                background: rgba(255, 255, 255, 0.03);
            }

            a:hover {
                border-color: rgba(96, 165, 250, 0.55);
                transform: translateY(-1px);
            }

            @media (max-width: 760px) {
                .card {
                    padding: 24px;
                    border-radius: 20px;
                }

                .grid {
                    grid-template-columns: 1fr;
                }

                p {
                    font-size: 16px;
                }
            }
        </style>
    </head>
    <body>
        <main class="card">
            <div class="eyebrow">TruthGate</div>
            <h1>Answer only when the docs can prove it.</h1>
            <p>
                TruthGate is a refusal-first RAG system for documentation-grounded QA.
                It retrieves passages, reranks evidence, and refuses answers when the
                premise is false or the support is too weak.
            </p>

            <section class="grid" aria-label="Project highlights">
                <div class="tile">
                    <h2>Health</h2>
                    <p>Check the service status at <strong>/health</strong>.</p>
                </div>
                <div class="tile">
                    <h2>Ask</h2>
                    <p>Send questions to <strong>POST /ask</strong> for gated answers.</p>
                </div>
                <div class="tile">
                    <h2>Eval</h2>
                    <p>Run the benchmark set in <strong>eval/questions.json</strong>.</p>
                </div>
            </section>

            <div class="links">
                <a href="/health">Health</a>
                <a href="/docs">API Docs</a>
            </div>
        </main>
    </body>
</html>"""
        return HTMLResponse(content=html)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    payload = answer_question(request.question)
    return AskResponse(**payload)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
