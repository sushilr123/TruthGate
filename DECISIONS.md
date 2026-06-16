# Decisions

## 1. Failures

The first scrape attempt can over-collect navigation pages, so link de-duplication and a page cap are required.

Chunking by a fixed size alone loses section boundaries, so the ingestion step keeps markdown headings as anchors before token-based splitting.

Direct LLM answering produces confident hallucinations on trap questions, so the final API routes through a refusal gate before generation.

## 2. Chunking Strategy

I use semantic chunking based on markdown structure. Each page is split by headings first, then merged into chunks of roughly 400 to 600 tokens with 80-token overlap when needed. This keeps API documentation examples attached to the surrounding explanation and avoids breaking small code snippets away from their context.

## 3. Refusal Mechanism

TruthGate combines retrieval score, reranker score, keyword coverage, and citation count into a confidence value. If confidence falls below the threshold, or if the premise looks unsupported, the system returns a refusal instead of an answer. The generator only runs after the gate allows it.

## 4. One-Week Improvement Plan

Day 1: add a stronger passage-level entailment check.

Day 2: improve citation quality by mapping generated claims back to source spans.

Day 3: tune chunk boundaries on the real corpus.

Day 4: calibrate the confidence threshold using the evaluation set.

Day 5: add caching for embeddings and reranker scores.

Day 6: expand adversarial questions and false-premise traps.

Day 7: review refusal failures and tighten prompt constraints.

## 5. Shortcut Taken

I used a lightweight lexical coverage heuristic for the first version of false-premise detection instead of training a dedicated classifier. That keeps the system simple enough to ship quickly while leaving room for a stricter verifier later.
