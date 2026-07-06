"""
Promptfoo custom provider that calls the standalone RAG pipeline (rag/query.py)
as the system under test.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from rag.query import answer_query


def call_api(prompt, options, context):
    question = context.get("vars", {}).get("question") or prompt

    try:
        # Query expansion disabled for eval runs: it's a real pipeline feature
        # (see rag/query.py:expand_query) but doubles Gemini calls per test case,
        # which matters a lot against a 20 requests/minute free-tier cap.
        result = answer_query(question, use_query_expansion=False)
    except Exception as e:
        return {"output": "", "error": f"{type(e).__name__}: {e}"}

    return {
        "output": result["response"],
        "metadata": {
            "sources": result["sources"],
            "confidence": result["confidence"],
            "expanded_query": result["expanded_query"],
        },
    }
