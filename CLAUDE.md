# promptfoo-rag-eval-example

A QA-engineering portfolio piece: a golden-set evaluation, LLM-as-judge scoring, and prompt-regression test demonstrated against a small RAG (Retrieval-Augmented Generation) question-answering system.

## Background and scope decision

The original target was the forked repo `Multi-Agent-Medical-Assistant` (a full multi-agent medical chatbot). After inspecting its RAG component (`agents/rag_agent/*.py`), we deliberately chose **not** to stand up that system as-is, because:

- It hard-codes Azure OpenAI (10+ env vars across 6 client instances), not a plain API key
- Ingestion depends on `docling` + OCR + table extraction (`torch`, `easyocr`, `opencv`) plus two extra LLM calls per document (image summarization, LLM-based semantic chunking) — heavy and slow to stand up in a one-day scope
- Reaching the RAG agent requires the full multi-agent routing layer in `app.py`, which is irrelevant to what's being tested

Instead, this project **extracts and reimplements the retrieval + generation logic as a minimal standalone pipeline**, carrying over the parts that matter for evaluation:

- The response-generation prompt is ported near-verbatim from `agents/rag_agent/response_generator.py` (`_build_prompt`) — this is the actual "system under test."
- Retrieval is simplified to dense-only similarity search (local `sentence-transformers` embeddings + local Chroma vector store) instead of the source's hybrid dense+sparse Qdrant setup.
- Generation and query expansion use the **Gemini API** (free tier, `GEMINI_API_KEY`) instead of Azure OpenAI.
- Ingestion is a plain recursive text splitter over markdown documents — no OCR/docling pipeline.

This is a deliberate, documented simplification, not an attempt to reproduce the source repo byte-for-byte. See `docs/test-plan.md` for what's carried over vs. simplified.

## Project structure

- `corpus/` — small set of public clinical-guideline documents (CDC/MedlinePlus, hypertension domain), plain markdown, used as the retrieval corpus
- `rag/` — the standalone RAG pipeline: `ingest.py` (chunk + embed + store), `query.py` (retrieve + generate; the "system under test"), `prompts.py` (ported prompt templates)
- `eval/golden_dataset.yaml` — 15-20 curated question/expected-answer pairs (factual, hallucination-probe, edge-case categories)
- `eval/promptfooconfig.yaml` — Promptfoo harness running the golden set against `rag/query.py`, scored via Gemini LLM-as-judge
- `docs/test-plan.md` — test case types, priority ranking, automated vs. manual
- `docs/regression-demo.md` — before/after comparison from a deliberate prompt change

## Environment

- `GEMINI_API_KEY` — used by the RAG pipeline itself (query expansion + response generation)
- `GOOGLE_API_KEY` — same value, read by promptfoo's `google:` provider for the LLM-judge assertions
- No Docker, no Azure, no paid API required. Embeddings run locally via `sentence-transformers`.

## Honesty principle

This project documents what LLM-as-judge evaluation **cannot** fully replace (e.g., final clinical safety judgment) rather than overclaiming full automation. See `docs/test-plan.md`.
