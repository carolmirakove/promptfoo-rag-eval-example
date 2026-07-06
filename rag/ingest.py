"""
Minimal ingestion pipeline for the standalone RAG example.

Simplification vs. source repo (Multi-Agent-Medical-Assistant):
- Source docs are already-clean markdown (no PDF/OCR parsing via docling needed).
- Chunking splits on "## " section headers instead of an LLM-based semantic
  chunker -- these corpus docs were authored with one topic per section, so
  structural chunking is a faithful, much cheaper stand-in.
- Embeddings run locally via Chroma's built-in ONNX all-MiniLM-L6-v2 embedding
  function (no API key, no cost, no torch -- torch dropped Intel Mac wheels
  after 2.2.2, which conflicts with the numpy 2.x chromadb/scipy need).
"""

import pathlib

import chromadb
from chromadb.utils import embedding_functions

CORPUS_DIR = pathlib.Path(__file__).parent.parent / "corpus"
CHROMA_DIR = pathlib.Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "hypertension_rag"


def chunk_markdown(text: str, source: str) -> list[dict]:
    """Split a markdown doc into one chunk per '## ' section, keeping the
    document title and source line as context on every chunk."""
    lines = text.strip().split("\n")
    title = lines[0].lstrip("# ").strip() if lines and lines[0].startswith("#") else source
    source_line = next((l for l in lines if l.strip().startswith("Source:")), "")

    sections: list[str] = []
    current: list[str] = []
    for line in lines:
        if line.startswith("## ") and current:
            sections.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append("\n".join(current).strip())

    chunks = []
    for section in sections:
        if not section.strip():
            continue
        header = f"# {title}\n{source_line}\n\n" if not section.startswith("#") else ""
        chunks.append({"content": header + section, "source": source})
    return chunks


def build_index() -> int:
    embedding_fn = embedding_functions.DefaultEmbeddingFunction()
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine"}, embedding_function=embedding_fn
    )

    all_chunks = []
    for md_file in sorted(CORPUS_DIR.glob("*.md")):
        text = md_file.read_text()
        all_chunks.extend(chunk_markdown(text, md_file.name))

    if not all_chunks:
        raise RuntimeError(f"No markdown documents found in {CORPUS_DIR}")

    texts = [c["content"] for c in all_chunks]
    ids = [f"chunk_{i}" for i in range(len(all_chunks))]
    metadatas = [{"source": c["source"]} for c in all_chunks]

    collection.add(ids=ids, documents=texts, metadatas=metadatas)
    return len(all_chunks)


if __name__ == "__main__":
    n = build_index()
    print(f"Ingested {n} chunks from {CORPUS_DIR} into Chroma collection '{COLLECTION_NAME}' at {CHROMA_DIR}")
