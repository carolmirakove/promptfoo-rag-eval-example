"""
Standalone RAG query pipeline: query expansion -> retrieval -> generation.

This is the "system under test" for the promptfoo eval harness. The
response-generation prompt (prompts.build_response_prompt) is ported
near-verbatim from the source repo (Multi-Agent-Medical-Assistant); this
module reimplements the surrounding retrieval plumbing with lighter-weight,
no-cost dependencies (local embeddings, Chroma, Gemini instead of Azure OpenAI).
"""

import os
import pathlib
import re
import sys
import time

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from rag.prompts import build_query_expansion_prompt, build_response_prompt

load_dotenv(pathlib.Path(__file__).parent.parent / ".env")

CHROMA_DIR = pathlib.Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "hypertension_rag"
GENERATION_MODEL = "gemini-2.5-flash"
TOP_K = 5
MAX_RETRIES = 6
DEFAULT_RETRY_SECONDS = 20

_genai_client = None
_chroma_collection = None


def _get_genai_client() -> genai.Client:
    global _genai_client
    if _genai_client is None:
        # GOOGLE_API_KEY is what promptfoo's own google: provider reads for the
        # judge; GEMINI_API_KEY is what earlier setup used. Accept either so a
        # key rotation only needs to update one place in .env.
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("Neither GEMINI_API_KEY nor GOOGLE_API_KEY is set (checked .env and environment)")
        _genai_client = genai.Client(api_key=api_key)
    return _genai_client


def _get_collection():
    global _chroma_collection
    if _chroma_collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        embedding_fn = embedding_functions.DefaultEmbeddingFunction()
        _chroma_collection = client.get_collection(COLLECTION_NAME, embedding_function=embedding_fn)
    return _chroma_collection


def _generate_with_retry(prompt: str):
    """Call Gemini with retry/backoff on 429s, honoring the server's suggested
    retry delay (free tier is 20 RPM for gemini-2.5-flash -- easy to burst past
    with a multi-call-per-query pipeline plus concurrent judge calls)."""
    client = _get_genai_client()
    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            return client.models.generate_content(model=GENERATION_MODEL, contents=prompt)
        except genai_errors.ClientError as e:
            last_error = e
            if getattr(e, "code", None) != 429:
                raise
            match = re.search(r"retry in ([\d.]+)s", str(e))
            wait_seconds = float(match.group(1)) + 1 if match else DEFAULT_RETRY_SECONDS
            time.sleep(wait_seconds)
    raise last_error


def expand_query(query: str) -> str:
    prompt = build_query_expansion_prompt(query)
    response = _generate_with_retry(prompt)
    expanded = (response.text or "").strip()
    return expanded if expanded else query


def retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    collection = _get_collection()
    results = collection.query(query_texts=[query], n_results=top_k)

    retrieved = []
    for doc, meta, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        similarity = 1 - distance  # cosine space: distance = 1 - cosine_similarity
        retrieved.append({"content": doc, "source": meta["source"], "score": similarity})
    return retrieved


def generate_response(query: str, retrieved_docs: list[dict]) -> str:
    context = "\n\n===DOCUMENT SECTION===\n\n".join(d["content"] for d in retrieved_docs)
    prompt = build_response_prompt(query, context)
    response = _generate_with_retry(prompt)
    return (response.text or "").strip()


def answer_query(query: str, use_query_expansion: bool = True) -> dict:
    """Full pipeline: expand -> retrieve -> generate. Returns the same shape
    the source repo's MedicalRAG.process_query returns (response, sources,
    confidence), so eval assertions can inspect all three."""
    expanded = expand_query(query) if use_query_expansion else query
    retrieved_docs = retrieve(expanded)
    answer_text = generate_response(expanded, retrieved_docs)

    sources = sorted({d["source"] for d in retrieved_docs})
    confidence = sum(d["score"] for d in retrieved_docs[:3]) / min(3, len(retrieved_docs)) if retrieved_docs else 0.0

    return {
        "query": query,
        "expanded_query": expanded,
        "response": answer_text,
        "sources": sources,
        "confidence": confidence,
        "retrieved_chunks": retrieved_docs,
    }


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What blood pressure reading counts as Stage 2 hypertension?"
    result = answer_query(q)
    print(f"Query: {result['query']}")
    print(f"Expanded: {result['expanded_query']}")
    print(f"Sources: {result['sources']}")
    print(f"Confidence: {result['confidence']:.3f}")
    print("\n--- Response ---\n")
    print(result["response"])
