"""
python run_experiments.py                              # all methods (needs Postgres + embeddings)
python run_experiments.py --methods bm25_legacy,bm25   # no DB/model needed
"""
import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from rank_bm25 import BM25Okapi

import config
from evalutils import first_hit_rank, gold_set, load_eval_set, summarize


def _legacy_bm25():
    with open(config.CORPUS_PATH, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    bm = BM25Okapi([d["text_en"].lower().split() for d in corpus])

    def search(q, k=10):
        sc = bm.get_scores(q.lower().split())
        top = sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)[:k]
        return [str(corpus[i]["article_no"]) for i in top]
    return search


def get_methods(names):
    import retrieve as R
    table = {
        "bm25_legacy": _legacy_bm25(),
        "bm25": lambda q, k=10: [r["article_no"] for r in R.retrieve_bm25(q, k)],
        "dense": lambda q, k=10: [r["article_no"] for r in R.retrieve_dense(q, k)],
        "hybrid": lambda q, k=10: [r["article_no"] for r in R.retrieve_hybrid(q, k)],
    }
    unknown = [n for n in names if n not in table]
    if unknown:
        raise SystemExit(f"unknown methods {unknown}; choose from {list(table)}")
    return {n: table[n] for n in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="bm25_legacy,bm25,dense,hybrid")
    ap.add_argument("--eval-set", default=config.EVAL_SET_PATH)
    ap.add_argument("--split", default=None, help="only rows with this 'split' value, e.g. test")
    ap.add_argument("--out", default=str(config.HERE / "results"))
    args = ap.parse_args()

    rows = load_eval_set(args.eval_set)
    if args.split:
        rows = [r for r in rows if r.get("split") == args.split]
        if not rows:
            raise SystemExit(f"no rows with split == {args.split!r}")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    methods = get_methods([m.strip() for m in args.methods.split(",") if m.strip()])

    if any(m in methods for m in ("dense", "hybrid")):
        import retrieve as R
        R.warmup()                    # keep the model load out of latency numbers

    summary, by_cat = {}, defaultdict(dict)
    for name, fn in methods.items():
        ranks, lats, per_q = [], [], []
        for r in rows:
            t0 = time.perf_counter(); ranked = fn(r["question"], 10); lat = (time.perf_counter() - t0) * 1000
            rk = first_hit_rank(ranked, gold_set(r))
            ranks.append(rk); lats.append(lat)
            per_q.append({"id": r.get("id"), "category": r.get("category", ""), "question": r["question"],
                          "gold": "|".join(sorted(gold_set(r))), "top3": ",".join(ranked[:3]),
                          "first_hit_rank": rk or "", "latency_ms": round(lat, 2)})
        s = summarize(ranks)
        s["median_latency_ms"] = statistics.median(lats)
        summary[name] = s
        cats = defaultdict(list)
        for q, rk in zip(per_q, ranks):
            cats[q["category"] or "-"].append(rk)
        for c, rr in cats.items():
            by_cat[c][name] = summarize(rr)
        with open(out / f"per_query_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(per_q[0])); w.writeheader(); w.writerows(per_q)

    lines = [f"Retrieval benchmark, n={len(rows)}", "",
             "| Method | Hit@1 (95% CI) | Hit@3 (95% CI) | MRR@3 | Median latency |", "|---|---|---|---|---|"]
    for name, s in summary.items():
        (l1, h1), (l3, h3) = s["ci@1"], s["ci@3"]
        lines.append(f"| {name} | {s['hit@1']:.1%} ({l1:.1%}-{h1:.1%}) | {s['hit@3']:.1%} ({l3:.1%}-{h3:.1%}) "
                     f"| {s['mrr@3']:.3f} | {s['median_latency_ms']:.1f} ms |")
    lines += ["", "Hit@1 by category:", "", "| Category | n | " + " | ".join(summary) + " |",
              "|---|---|" + "---|" * len(summary)]
    for c, d in by_cat.items():
        n = next(iter(d.values()))["n"]
        lines.append(f"| {c} | {n} | " + " | ".join(f"{d[m]['hits@1']}/{n}" for m in summary) + " |")
    text = "\n".join(lines)
    print(text)
    (out / "experiments.md").write_text(text, encoding="utf-8")
    (out / "experiments.json").write_text(json.dumps(summary, indent=2, default=list), encoding="utf-8")


if __name__ == "__main__":
    main()