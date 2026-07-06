"""
Prompt templates for the standalone RAG pipeline.

RESPONSE_PROMPT_TEMPLATE is ported near-verbatim from the source repo
(Multi-Agent-Medical-Assistant, agents/rag_agent/response_generator.py,
ResponseGenerator._build_prompt). It is the actual "system under test" for
this eval project -- kept intact rather than rewritten, so the eval measures
the source project's real prompt design.

QUERY_EXPANSION_PROMPT is ported from agents/rag_agent/query_expander.py.
"""

TABLE_INSTRUCTIONS = """
Some of the retrieved information is presented in table format. When using information from tables:
1. Present tabular data using proper markdown table formatting with headers, like this:
    | Column1 | Column2 | Column3 |
    |---------|---------|---------|
    | Value1  | Value2  | Value3  |
2. Re-format the table structure to make it easier to read and understand
3. If any new component is introduced during re-formatting of the table, mention it explicitly
4. Clearly interpret the tabular data in your response
5. Reference the relevant table when presenting specific data points
6. If appropriate, summarize trends or patterns shown in the tables
"""

RESPONSE_FORMAT_INSTRUCTIONS = """Instructions:
1. Answer the query based ONLY on the information provided in the context.
2. If the context doesn't contain relevant information to answer the query, state: "I don't have enough information to answer this question based on the provided context."
3. Do not use prior knowledge not contained in the context.
5. Be concise and accurate.
6. Provide a well-structured response with heading, sub-headings and tabular structure if required in markdown format based on retrieved knowledge. Keep the headings and sub-headings small sized.
7. Only provide sections that are meaningful to have in a chatbot reply. For example, do not explicitly mention references.
8. If values are involved, make sure to respond with perfect values present in context. Do not make up values.
9. Do not repeat the question in the answer or response."""


def build_response_prompt(query: str, context: str, chat_history=None) -> str:
    chat_history = chat_history or []
    return f"""You are a medical assistant providing accurate information based on verified medical sources.

        Here are the last few messages from our conversation:

        {chat_history}

        The user has asked the following question:
        {query}

        I've retrieved the following information to help answer this question:

        {context}

        {TABLE_INSTRUCTIONS}

        {RESPONSE_FORMAT_INSTRUCTIONS}

        Based on the provided information, please answer the user's question thoroughly but concisely.
        If the information doesn't contain the answer, acknowledge the limitations of the available information.

        Do not provide any source link that is not present in the context. Do not make up any source link.

        Medical Assistant Response:"""


def build_query_expansion_prompt(query: str) -> str:
    return f"""
        As a medical expert, expand the following query with relevant medical terminology,
        synonyms, and related concepts that would help in retrieving relevant medical information:

        User Query: {query}

        Expand the query only if you feel like it is required, otherwise keep the user query intact.
        Be specific to the medical or any other domain mentioned in the user query, do not add other medical domains.
        Provide only the expanded query without explanations.
        """
