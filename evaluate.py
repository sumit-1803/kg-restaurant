"""Evaluation for the report: run every test question, compare the system's results with
the results of a hand-written gold query, and report accuracy and average F1.

    python evaluate.py               # writes results/eval_results.json and prints a summary
"""
import json
from pathlib import Path

import kg
import qa

TESTS = Path(__file__).parent / "data" / "test_questions.json"
OUT = Path(__file__).parent / "results" / "eval_results.json"


def as_set(rows):
    # Compare on values only (column names differ between queries).
    return {v.strip().lower() for r in rows for v in r if v}


def f1(pred: set, gold: set) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


def main():
    g = kg.load_graph()
    tests = json.loads(TESTS.read_text(encoding="utf-8"))
    results = []
    for t in tests:
        _, gold_rows = kg.run_query(g, t["sparql"], limit=10_000)
        try:
            r = qa.ask(t["question"], g)
            pred_rows, err = r.rows, r.error
        except Exception as e:
            r, pred_rows, err = None, [], str(e)
        score = f1(as_set(pred_rows), as_set(gold_rows))
        results.append({
            "question": t["question"], "f1": round(score, 3), "exact": score == 1.0,
            "attempts": len(r.attempts) if r else 0, "error": err,
            "generated_sparql": r.sparql if r else "", "answer": r.answer if r else "",
        })
        print(f"{'✔' if score == 1 else '✘'} F1={score:.2f}  {t['question']}")

    n = len(results)
    summary = {
        "questions": n,
        "exact_match_accuracy": round(sum(x["exact"] for x in results) / n, 3),
        "average_f1": round(sum(x["f1"] for x in results) / n, 3),
        "needed_repair": sum(x["attempts"] > 1 for x in results),
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
