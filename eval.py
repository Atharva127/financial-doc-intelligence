"""
eval.py - Evaluation harness for the Financial Document Intelligence System

Runs all questions in eval/qa_dataset.json through the full LangGraph pipeline,
scores each answer with an LLM judge (gpt-4o-mini), and prints a report.

Metrics:
  - answer_accuracy:       % of questions fully correct (score=2)
  - partial_credit:        % partially correct (score=1)
  - retrieval_precision@3: % of questions where expected page was in top-3
  - avg_response_time:     mean seconds per query

Usage:
    python eval.py
    python eval.py --save    # also saves results to eval/results/
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from query.graph import build_graph

load_dotenv()

DATASET_PATH = Path("eval/qa_dataset.json")
RESULTS_DIR  = Path("eval/results")


# ── LLM Judge ─────────────────────────────────────────────────────────────────

def llm_judge(
    question: str,
    expected_facts: list[str],
    system_answer: str,
    negative: bool,
    client: OpenAI
) -> dict:
    """
    Uses gpt-4o-mini to score the system's answer.

    Scoring rubric:
      2 = Fully correct  (all key facts present, or correctly says "not available" for negatives)
      1 = Partial        (some key facts present, or vague answer)
      0 = Wrong          (missing facts, hallucinated, or wrong numbers)

    Returns: {"score": 0|1|2, "reason": "one sentence"}
    """
    if negative:
        # For negative questions, correct = system says info is not in the document
        prompt = f"""You are evaluating a financial QA system.

Question: {question}
Note: This information is NOT present in the indexed documents. A correct system should clearly state the information is not available or not found in the document.

System answer: {system_answer}

Score:
2 = System correctly says the information is not available or not in the document
1 = System gives a vague or hedged answer without hallucinating specific details
0 = System hallucinated a specific answer (invented details not in the document)

Respond ONLY with valid JSON: {{"score": <0|1|2>, "reason": "<one sentence>"}}"""

    else:
        prompt = f"""You are evaluating a financial document QA system.

Question: {question}
Key facts that must appear in a correct answer: {", ".join(expected_facts)}
System answer: {system_answer}

Score the system answer:
2 = Fully correct: answer contains all key facts (exact numbers or close equivalents)
1 = Partially correct: answer contains some key facts or gives a related but incomplete answer
0 = Wrong: answer is incorrect, contains wrong numbers, or fails to find available information

Respond ONLY with valid JSON: {{"score": <0|1|2>, "reason": "<one sentence>"}}"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",   # cheaper model is fine for factual scoring
        messages=[{"role": "user", "content": prompt}],
        max_tokens=120,
        temperature=0          # deterministic scoring
    )

    text = response.choices[0].message.content.strip()
    # Strip markdown code fences if present
    text = text.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"score": 0, "reason": f"Judge parse error: {text}"}


# ── Retrieval check ───────────────────────────────────────────────────────────

def check_retrieval(retrieved_pages: list[dict], expected_pages: list[int]) -> bool:
    """Returns True if any expected page appears in the top-k retrieved pages."""
    if not expected_pages:
        return True   # negative questions have no expected pages
    retrieved_nums = {p["page_num"] for p in retrieved_pages}
    return bool(retrieved_nums & set(expected_pages))


# ── Main eval loop ────────────────────────────────────────────────────────────

def run_eval(dataset: list[dict], graph, client: OpenAI) -> list[dict]:
    results = []

    for item in dataset:
        print(f"  {item['id']} [{item['query_type']}{'  NEG' if item['negative'] else ''}] "
              f"'{item['question'][:55]}...' ", end="", flush=True)

        start = time.time()

        initial_state = {
            "query":           item["question"],
            "retrieved_pages": [],
            "query_type":      "",
            "agent_outputs":   {},
            "final_answer":    "",
            "citations":       []
        }

        pipeline_result = graph.invoke(initial_state)
        elapsed = round(time.time() - start, 2)

        # Score answer
        judgment = llm_judge(
            question=item["question"],
            expected_facts=item["expected_facts"],
            system_answer=pipeline_result.get("final_answer", ""),
            negative=item["negative"],
            client=client
        )

        # Check retrieval
        retrieval_ok = check_retrieval(
            pipeline_result.get("retrieved_pages", []),
            item["expected_pages"]
        )

        score_symbol = {2: "✓", 1: "~", 0: "✗"}[judgment["score"]]
        ret_symbol   = "✓" if retrieval_ok else "✗"

        print(f"answer={score_symbol}  retrieval={ret_symbol}  ({elapsed}s)")

        results.append({
            "id":              item["id"],
            "question":        item["question"],
            "query_type":      item["query_type"],
            "negative":        item["negative"],
            "expected_facts":  item["expected_facts"],
            "expected_pages":  item["expected_pages"],
            "system_answer":   pipeline_result.get("final_answer", ""),
            "retrieved_pages": [p["page_num"] for p in pipeline_result.get("retrieved_pages", [])],
            "classified_as":   pipeline_result.get("query_type", ""),
            "score":           judgment["score"],
            "reason":          judgment["reason"],
            "retrieval_ok":    retrieval_ok,
            "elapsed_seconds": elapsed
        })

    return results


# ── Report ────────────────────────────────────────────────────────────────────

def print_report(results: list[dict]):
    n       = len(results)
    pos     = [r for r in results if not r["negative"]]  # positive questions
    neg     = [r for r in results if r["negative"]]      # negative questions

    correct_pos = sum(1 for r in pos if r["score"] == 2)
    partial_pos = sum(1 for r in pos if r["score"] == 1)
    correct_neg = sum(1 for r in neg if r["score"] == 2)
    ret_ok      = sum(1 for r in pos if r["retrieval_ok"])
    avg_time    = sum(r["elapsed_seconds"] for r in results) / n

    sep = "=" * 62

    print(f"\n{sep}")
    print(f"  EVAL REPORT - Financial Document Intelligence System")
    print(f"{sep}")
    print(f"  Dataset:   {n} questions  "
          f"({len(pos)} answerable + {len(neg)} negative)")
    print(f"{sep}")

    print(f"\n  OVERALL")
    print(f"  {'Answer accuracy (fully correct):':<38} "
          f"{correct_pos}/{len(pos)}  ({100*correct_pos/len(pos):.0f}%)")
    print(f"  {'Partial credit:':<38} "
          f"{partial_pos}/{len(pos)}  ({100*partial_pos/len(pos):.0f}%)")
    print(f"  {'Negative question handling:':<38} "
          f"{correct_neg}/{len(neg)}   ({100*correct_neg/max(len(neg),1):.0f}%)")
    print(f"  {'Retrieval precision@3:':<38} "
          f"{ret_ok}/{len(pos)}  ({100*ret_ok/len(pos):.0f}%)")
    print(f"  {'Avg response time:':<38} {avg_time:.1f}s")

    print(f"\n  BY QUERY TYPE")
    for qtype in ["table", "visual", "text"]:
        subset = [r for r in pos if r["query_type"] == qtype]
        if not subset:
            continue
        ns       = len(subset)
        correct  = sum(1 for r in subset if r["score"] == 2)
        partial  = sum(1 for r in subset if r["score"] == 1)
        ret      = sum(1 for r in subset if r["retrieval_ok"])
        print(f"\n  {qtype.upper()} ({ns} questions)")
        print(f"    Accuracy:  {correct}/{ns}  "
              f"({100*correct/ns:.0f}%)  "
              f"partial={partial}/{ns}")
        print(f"    Retrieval: {ret}/{ns}  ({100*ret/ns:.0f}%)")

    print(f"\n  DETAILED RESULTS")
    print(f"  {'ID':<6} {'Type':<8} {'R':<3} {'A':<3} {'Time':>6}  Question")
    print(f"  {'-'*60}")
    for r in results:
        ret_sym   = "✓" if r["retrieval_ok"] else "✗"
        score_sym = {2: "✓", 1: "~", 0: "✗"}[r["score"]]
        neg_tag   = " [NEG]" if r["negative"] else ""
        print(f"  {r['id']:<6} {r['query_type']:<8} {ret_sym:<3} {score_sym:<3} "
              f"{r['elapsed_seconds']:>5.1f}s  {r['question'][:42]}{neg_tag}")

    print(f"\n  FAILURE ANALYSIS")
    failures = [r for r in results if r["score"] < 2]
    if not failures:
        print("  All questions answered correctly.")
    else:
        for r in failures:
            print(f"\n  {r['id']} [{r['query_type']}] score={r['score']}")
            print(f"    Q: {r['question']}")
            print(f"    Reason: {r['reason']}")
            print(f"    Pages retrieved: {r['retrieved_pages']}")

    print(f"\n{sep}\n")

    # One-liner for the resume / DEVLOG
    print(f"  RESUME METRIC:")
    print(f"  '{correct_pos}/{len(pos)} answer accuracy ({100*correct_pos/len(pos):.0f}%) "
          f"on {n}-question financial QA eval; "
          f"{100*ret_ok/len(pos):.0f}% retrieval precision@3'")
    print(f"\n{sep}\n")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true",
                        help="Save results JSON to eval/results/")
    args = parser.parse_args()

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    client  = OpenAI()

    print(f"Building pipeline...")
    graph = build_graph()

    print(f"Running {len(dataset)} questions...\n")
    results = run_eval(dataset, graph, client)

    print_report(results)

    if args.save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = RESULTS_DIR / f"eval_{timestamp}.json"
        output_path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )
        print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
