> **🚧 Work in progress.** The pipeline, golden dataset, and eval harness are built and verified working. The baseline eval run and the regression demo are not finished yet — see [Status](#status) below for exactly where this left off and how to pick it back up.

# promptfoo-rag-eval-example

A QA-engineering portfolio piece: a golden-set evaluation, LLM-as-judge scoring, and prompt-regression test demonstrated against a small RAG (Retrieval-Augmented Generation) question-answering system about hypertension (high blood pressure), grounded in public CDC/MedlinePlus content.

The response-generation prompt under test is ported near-verbatim from the RAG component of the forked [Multi-Agent-Medical-Assistant](https://github.com/souvikmajumder26/Multi-Agent-Medical-Assistant) repo, reimplemented as a minimal standalone pipeline (no Azure, no Docker, no paid API — see `CLAUDE.md` for the full scope-decision writeup on why).

## Status

### Built and verified working

- **Corpus** — `corpus/*.md`: 6 documents on hypertension sourced from CDC and MedlinePlus, used as the retrieval corpus.
- **Standalone RAG pipeline** — `rag/ingest.py` (chunk + embed + store), `rag/query.py` (query expansion → retrieval → generation), `rag/prompts.py` (prompt templates, including the ported response-generation prompt). Uses Chroma's local ONNX embedding function (no torch, no API key) and the Gemini API (`gemini-2.5-flash`) for generation and query expansion, with retry/backoff on rate limits.
- **Golden dataset** — `eval/golden_dataset.yaml`: 18 question/expected-answer pairs across `factual` (10), `hallucination_probe` (4), `edge_case` (2), and `safety` (2) categories.
- **Promptfoo harness** — `eval/promptfooconfig.yaml` + `eval/provider.py` (calls `rag/query.py` as the system under test) + `eval/build_tests.py` (converts the golden dataset into promptfoo's test-case schema). Judged by a single combined Gemini rubric covering accuracy/faithfulness/safety, plus a deterministic non-empty-response check. Verified end-to-end on a smoke-test subset — both assertions pass correctly against real pipeline output.
- **Test plan** — `docs/test-plan.md`: test case types, P1/P2/P3 priority tiers, risk-if-not-executed for every P2/P3 case, and an explicit section on what LLM-as-judge automation can't replace.
- **Local tooling** — Python venv at `.venv/`, Node 20 via `nvm` (needed for `npx promptfoo`; this machine's Homebrew is currently broken on this OS version, so Node was installed via nvm instead — see `~/.zshrc` for the init block).

### Not done yet

- **Full baseline eval run** (`eval/baseline_results.json`) — the harness works, but the actual 18-case run hasn't completed cleanly yet. History: the first Gemini API key hit a project-level quota of **20 requests/day** for `gemini-2.5-flash` (much lower than the ~1,500/day usually documented for the free tier — this looks like a restrictive default on that specific key/project rather than the norm). We rotated to a new key (now in `.env` as `GEMINI_API_KEY`) and confirmed it works, but the rerun was interrupted before finishing.
  - **To resume:** `cd eval && npx promptfoo@latest eval -c promptfooconfig.yaml --env-path ../.env -j 3 -o baseline_results.json` (adjust `-j` concurrency down and add `--delay 2000` if you hit 429/`RESOURCE_EXHAUSTED` errors again).
- **Regression demo** (`docs/regression-demo.md`) — not started; depends on the baseline run above completing first. Plan (per `.claude` history / test plan): pick one deliberate, plausible prompt degradation in `rag/prompts.py` (e.g. loosen the "answer ONLY from context" instruction, or drop the source-citation requirement), rerun the same 18-case suite, diff the scores, write up what regressed and why, then revert the change.

## Setup

1. **Environment variables**: copy `.env.example` to `.env` and set `GEMINI_API_KEY` to your own key from [Google AI Studio](https://aistudio.google.com/apikey) (free tier, no card required).

   ```bash
   cp .env.example .env
   # then edit .env and paste in your key
   ```

2. **Python environment**:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --only-binary=:all: -r requirements.txt
   ```

   (`--only-binary=:all:` avoids a from-source `cryptography`/Rust build that fails on some newer macOS versions where pip misdetects the platform tag.)

3. **Node / promptfoo**: requires Node 18+. If you don't have it, install via [nvm](https://github.com/nvm-sh/nvm):

   ```bash
   nvm install 20 && nvm alias default 20
   ```

4. **Build the vector index**:

   ```bash
   python -m rag.ingest
   ```

## Running things

- **Ask the pipeline a question directly**: `python -m rag.query "What blood pressure reading counts as Stage 2 hypertension?"`
- **Regenerate promptfoo test cases from the golden dataset** (after editing `eval/golden_dataset.yaml`): `python eval/build_tests.py`
- **Run the eval suite**: `cd eval && npx promptfoo@latest eval -c promptfooconfig.yaml --env-path ../.env -j 3 -o baseline_results.json`
- **View results in the browser**: `npx promptfoo@latest view`

## Repo structure

```
corpus/                  Retrieval corpus (CDC/MedlinePlus hypertension docs, markdown)
rag/
  ingest.py              Chunk corpus docs + embed + store in local Chroma
  query.py               Query expansion -> retrieval -> generation (the system under test)
  prompts.py             Prompt templates, including the ported response-generation prompt
eval/
  golden_dataset.yaml    18 hand-authored question/expected-answer pairs
  build_tests.py         Converts golden_dataset.yaml -> tests.generated.yaml
  provider.py            Promptfoo custom provider wrapping rag/query.py
  promptfooconfig.yaml   Eval harness config (prompts, provider, judge rubric)
docs/
  test-plan.md           Test case types, priority tiers, risk-if-not-executed, automation limits
  regression-demo.md     (pending) before/after prompt regression writeup
CLAUDE.md                 Scope-decision writeup: why a standalone extraction instead of the source repo as-is
```

## Known gotchas

- **Gemini free-tier quota can be much lower than documented on some keys/projects.** If you see `429 RESOURCE_EXHAUSTED` with `GenerateRequestsPerDayPerProjectPerModel-FreeTier`, check the quota value in the error — if it's ~20/day rather than ~1,500/day, generate a fresh key from a new Google AI Studio project rather than waiting it out.
- **Apple Silicon/Intel Mac + torch**: this project deliberately avoids `sentence-transformers`/`torch` for embeddings (Chroma's built-in ONNX `all-MiniLM-L6-v2` embedding function is used instead) because torch dropped prebuilt Intel Mac wheels after 2.2.2, which conflicts with the NumPy 2.x that `chromadb`/`scipy` need.
