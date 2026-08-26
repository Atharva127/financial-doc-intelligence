"""
query_pipeline.py - Interactive query CLI

Usage:
    python query_pipeline.py
"""

from utils.logging_config import setup_logging, get_logger
from query.graph import build_graph

setup_logging()
logger = get_logger(__name__)

SEPARATOR = "=" * 60


def print_result(result: dict):
    print(f"\n{SEPARATOR}")
    print("ANSWER")
    print(SEPARATOR)
    print(result.get("final_answer", "No answer generated."))

    citations = result.get("citations", [])
    if citations:
        print(f"\n{'-'*60}")
        print("SOURCES")
        print(f"{'-'*60}")
        for i, c in enumerate(citations, 1):
            print(f"  {i}. [{c['doc_name']}]  Page {c['page_num']}  (relevance: {c['score']})")
            print(f"     {c['image_path']}")
    print(f"{SEPARATOR}\n")


def main():
    logger.info("Building query pipeline")
    app = build_graph()
    logger.info("Pipeline ready")

    print("\nAsk questions about your indexed financial documents.")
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

        initial_state = {
            "query":           query,
            "retrieved_pages": [],
            "query_type":      "",
            "agent_outputs":   {},
            "final_answer":    "",
            "citations":       []
        }

        try:
            result = app.invoke(initial_state)
            print_result(result)
        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()