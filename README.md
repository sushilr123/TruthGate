# TruthGate

TruthGate is a refusal-first documentation RAG system. It only answers when the corpus supports the claim, and it rejects unsupported or false-premise questions instead of guessing.

## What It Does

- Scrapes a chosen documentation site into markdown and metadata.
- Splits the corpus into semantic chunks instead of fixed-size blind chunks.
- Embeds and stores those chunks in ChromaDB.
- Retrieves and reranks the best evidence for a user question.
- Applies a TruthGate confidence check before the LLM is allowed to answer.
- Refuses when support is weak, citations are insufficient, or the premise is false.

## Stack

- Python 3.11
- FastAPI
- ChromaDB
- sentence-transformers
- cross-encoder reranking
- Ollama with Mistral 7B or any compatible local LLM

## Repository Structure

- `app/` API, retriever, reranker, gate, and generator
- `scripts/` scraping and ingestion utilities
- `eval/` evaluation questions and runner
- `data/` raw pages, chunks, and vector store output
- `README.md` project overview and setup
- `DECISIONS.md` short design rationale for the assessment
- `DEMO_VIDEO_GUIDE.md` step-by-step recording plan for the submission video

## Setup

1. Create and activate a Python 3.11 virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and adjust settings if needed.
4. Start Ollama locally if you want the generator to use a local model.

## Build the Corpus

Run the scraper first, then ingest the output into ChromaDB:

```bash
python scripts/scrape.py
python scripts/ingest.py
```

## Run the App

Start the API server:

```bash
uvicorn app.main:app --reload
```

Open the homepage at `/`, health check at `/health`, and API docs at `/docs`.

## Ask Questions

Send a `POST /ask` request like this:

```json
{
  "question": "How do dependencies work?"
}
```

Typical response shape:

```json
{
  "type": "answer",
  "answer": "...",
  "citations": [],
  "latency": 1.2,
  "cost": 0,
  "confidence": 0.83,
  "reason": "supported by retrieved context"
}
```

## Evaluate

Run the evaluation script to score answerable, unanswerable, false-premise, and adversarial questions:

```bash
python run_eval.py
```

## Key Behavior

TruthGate is intentionally conservative. It will refuse if retrieval confidence is low, if reranking does not support the answer, or if the question contains an unsupported premise.

## Demo Video

Use [DEMO_VIDEO_GUIDE.md](DEMO_VIDEO_GUIDE.md) as the exact speaking and screen-recording plan for your submission.
