"""
Evaluate semantic retrieval quality and latency for retrieve_articles().

Usage:
    python eval_retrieval.py [--eval-set eval_set.json] [--k 3] [--out results.csv]

Requires:
    - retrieve.py in the same directory (or on PYTHONPATH)
    - DATABASE_URL env var pointing at the populated Postgres DB
    - eval_set.json: a list of {"question": ..., "correct_article_no": ...}

Outputs:
    - Prints a summary (Top-1 accuracy, Top-3 accuracy, avg/median/std/min/max latency)
    - Writes per-query results to a CSV for error analysis
"""
import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

# Import the retrieval function under test
try:
    from retrieve import retrieve_articles
except ImportError:
    print("ERROR: could not import retrieve_articles from retrieve.py.")
    print("Make sure eval_retrieval.py sits in the same directory as retrieve.py,")
    print("or add that directory to PYTHONPATH.")
    sys.exit(1)


def load_eval_set(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for i, row in enumerate(data):
        if "question" not in row or "correct_article_no" not in row:
            raise ValueError(
                f"eval set row {i} is missing 'question' or 'correct_article_no': {row}"
            )
    return data


def run_eval(eval_set, k: int):
    results = []
    for row in eval_set:
        question = row["question"]
        correct = str(row["correct_article_no"])

        start = time.perf_counter()
        try:
            retrieved = retrieve_articles(question, k=k)
        except Exception as e:
            elapsed = time.perf_counter() - start
            results.append({
                "question": question,
                "correct_article_no": correct,
                "retrieved_article_nos": "",
                "top1_hit": False,
                "topk_hit": False,
                "latency_sec": elapsed,
                "error": str(e),
            })
            continue
        elapsed = time.perf_counter() - start

        retrieved_ids = [str(r["article_no"]) for r in retrieved]
        top1_hit = len(retrieved_ids) > 0 and retrieved_ids[0] == correct
        topk_hit = correct in retrieved_ids

        results.append({
            "question": question,
            "correct_article_no": correct,
            "retrieved_article_nos": ",".join(retrieved_ids),
            "top1_hit": top1_hit,
            "topk_hit": topk_hit,
            "latency_sec": elapsed,
            "error": "",
        })
    return results


def summarize(results, k: int):
    n = len(results)
    errors = [r for r in results if r["error"]]
    valid = [r for r in results if not r["error"]]

    top1_acc = sum(r["top1_hit"] for r in valid) / n if n else 0.0
    topk_acc = sum(r["topk_hit"] for r in valid) / n if n else 0.0
    latencies = [r["latency_sec"] for r in valid]

    summary = {
        "n_queries": n,
        "n_errors": len(errors),
        "top1_accuracy": top1_acc,
        f"top{k}_accuracy": topk_acc,
        "avg_latency_sec": statistics.mean(latencies) if latencies else float("nan"),
        "median_latency_sec": statistics.median(latencies) if latencies else float("nan"),
        "stdev_latency_sec": statistics.stdev(latencies) if len(latencies) > 1 else 0.0,
        "min_latency_sec": min(latencies) if latencies else float("nan"),
        "max_latency_sec": max(latencies) if latencies else float("nan"),
    }
    return summary


def print_summary(summary, k: int):
    print("\n=== Retrieval Evaluation Summary ===")
    print(f"Queries evaluated : {summary['n_queries']}")
    if summary["n_errors"]:
        print(f"Errors            : {summary['n_errors']}  (excluded from accuracy/latency stats)")
    print(f"Top-1 accuracy    : {summary['top1_accuracy']*100:.1f}%")
    print(f"Top-{k} accuracy    : {summary[f'top{k}_accuracy']*100:.1f}%")
    print(f"Avg latency       : {summary['avg_latency_sec']*1000:.1f} ms")
    print(f"Median latency    : {summary['median_latency_sec']*1000:.1f} ms")
    print(f"Std dev latency   : {summary['stdev_latency_sec']*1000:.1f} ms")
    print(f"Min / Max latency : {summary['min_latency_sec']*1000:.1f} ms / {summary['max_latency_sec']*1000:.1f} ms")
    print("\n--- For Table I ---")
    print(f"Top-1 Accuracy: {summary['top1_accuracy']*100:.1f}%")
    print(f"Top-3 Accuracy: {summary[f'top{k}_accuracy']*100:.1f}%")
    print(f"Avg Retrieval Latency: {summary['avg_latency_sec']*1000:.1f} ms")


def write_csv(results, out_path: str):
    fieldnames = [
        "question", "correct_article_no", "retrieved_article_nos",
        "top1_hit", "topk_hit", "latency_sec", "error",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nPer-query results written to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieve_articles() accuracy and latency.")
    parser.add_argument("--eval-set", default="eval_set.json", help="Path to labeled eval set JSON.")
    parser.add_argument("--k", type=int, default=3, help="k for retrieve_articles and Top-k accuracy (default 3).")
    parser.add_argument("--out", default="eval_results.csv", help="Path to write per-query CSV results.")
    args = parser.parse_args()

    if not Path(args.eval_set).exists():
        print(f"ERROR: eval set not found at {args.eval_set}")
        sys.exit(1)

    eval_set = load_eval_set(args.eval_set)
    print(f"Loaded {len(eval_set)} labeled queries from {args.eval_set}")
    print("Running retrieval... (this calls the DB + embedding model for each query)")

    results = run_eval(eval_set, k=args.k)
    summary = summarize(results, k=args.k)
    print_summary(summary, k=args.k)
    write_csv(results, args.out)

    errors = [r for r in results if r["error"]]
    if errors:
        print("\n--- Errors (excluded from metrics) ---")
        for r in errors[:5]:
            print(f"  Q: {r['question']!r} -> {r['error']}")
        if len(errors) > 5:
            print(f"  ... and {len(errors) - 5} more")


if __name__ == "__main__":
    main()