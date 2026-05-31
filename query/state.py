from typing import TypedDict


class QueryState(TypedDict):
    """
    Shared state passed between every node in the LangGraph.

    Each node receives this dict, does its work, and returns
    a partial dict with only the keys it updated.
    LangGraph merges the partial dict back into the state.
    """

    # Input
    query: str                   # original user question

    # Set by: retrieve node
    retrieved_pages: list[dict]  # top-k pages from ChromaDB (metadata + similarity score)

    # Set by: classify node
    query_type: str              # "table" | "text" | "visual"

    # Set by: agent nodes
    agent_outputs: dict          # {"table": "...", "text": "...", "visual": "..."}

    # Set by: synthesize node
    final_answer: str            # clean answer for the user

    # Set by: citations node
    citations: list[dict]        # [{doc_name, page_num, score, image_path}, ...]
