"""
query_pipeline.py - Interactive query interface

Ask natural language questions against your indexed financial documents.
Requires OPENAI_API_KEY in a .env file.

Usage:
    python query_pipeline.py
"""

from query.graph import build_graph

SEPARATOR = "─" * 60


def print_result(result: dict):
    """Pretty-print the final answer and citations."""

    print(f"\n{'═'*60}")
    print("ANSWER")
    print(f"{'═'*60}")
    print(result.get("final_answer", "No answer generated."))

    citations = result.get("citations", [])
    if citations:
        print(f"\n{'─'*60}")
        print("SOURCES")
        print(f"{'─'*60}")
        for i, c in enumerate(citations, 1):
            print(f"  {i}. [{c['doc_name']}]  Page {c['page_num']}  "
                  f"(relevance: {c['score']})")
            print(f"     {c['image_path']}")

    print(f"{'═'*60}\n")


def main():
    print("\nBuilding query pipeline...")
    app = build_graph()
    print("Pipeline ready. Model will load on first query.\n")
    print("Ask questions about your indexed financial documents.")
    print("Type 'quit' to exit.\n")

    while True:
        try:
            query = input("Question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not query:
            continue

        if query.lower() in {"quit", "exit", "q"}:
            print("Exiting.")
            break

        # Build initial state - only query is set; all other keys filled by nodes
        initial_state = {
            "query": query,
            "retrieved_pages": [],
            "query_type": "",
            "agent_outputs": {},
            "final_answer": "",
            "citations": []
        }

        try:
            result = app.invoke(initial_state)
            print_result(result)
        except Exception as e:
            print(f"\nError: {e}\n")
            print("Check your OPENAI_API_KEY in .env and try again.")


if __name__ == "__main__":
    main()
