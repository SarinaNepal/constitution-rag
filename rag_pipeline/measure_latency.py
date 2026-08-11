"""python measure_latency.py [--n 50] [--no-llm]"""
import argparse
import statistics
import time

import config
import retrieve as R
from evalutils import gold_set, load_eval_set, percentile


def timed(fn, *a):
    t0 = time.perf_counter(); out = fn(*a)
    return out, (time.perf_counter() - t0) * 1000


def row(name, data):
    if not data:
        return f"| {name:<34} | n/a |"
    return (f"| {name:<34} | {len(data):>3} | {statistics.mean(data):>9.1f} | {percentile(data, .5):>9.1f} "
            f"| {percentile(data, .95):>9.1f} | {max(data):>9.1f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--sleep", type=float, default=2.0)
    args = ap.parse_args()

    rows = load_eval_set(config.EVAL_SET_PATH)[: args.n]
    R.warmup()
    for r in rows[:3]:                                  # discarded warm-up through the full path
        R.retrieve_with_confidence(r["question"], k=3)

    llm = None
    if not args.no_llm:
        try:
            import llm as llm_mod; llm_mod._get_client(); llm = llm_mod
        except Exception as e:
            print(f"LLM disabled: {e}")

    t = {k: [] for k in ("embed", "dense_db", "bm25", "retrieval", "exact", "llm", "e2e")}
    for i, r in enumerate(rows, 1):
        q = r["question"]
        vec, d_embed = timed(R.embed_query, q)
        dense, d_db = timed(R.dense_search, vec, config.CANDIDATE_POOL)
        sparse, d_bm = timed(R.retrieve_bm25, q, config.CANDIDATE_POOL)
        fused, d_fuse = timed(R.rrf_fuse, dense, sparse, 3)
        d_ret = d_embed + d_db + d_bm + d_fuse
        _, d_exact = timed(R.get_article_by_number, sorted(gold_set(r))[0])
        t["embed"].append(d_embed); t["dense_db"].append(d_db); t["bm25"].append(d_bm)
        t["retrieval"].append(d_ret); t["exact"].append(d_exact)
        if llm and fused:
            try:
                _, d_llm = timed(llm.explain, q, fused[: config.CONTEXT_K])
                t["llm"].append(d_llm); t["e2e"].append(d_ret + d_llm)
            except Exception as e:
                print(f"  q{i}: LLM call failed ({str(e)[:60]})")
            time.sleep(args.sleep)

    print(f"\nLatency over {len(rows)} queries | LLM: {config.GEMINI_MODEL if t['llm'] else 'not measured'}")
    print("| Stage                              |   n |  mean ms | median ms |    p95 ms |    max ms |")
    print("|------------------------------------|-----|----------|-----------|-----------|-----------|")
    for name, key in [("Query embedding (e5-large)", "embed"), ("pgvector search", "dense_db"), ("BM25", "bm25"),
                      ("Retrieval total (hybrid)", "retrieval"), ("Exact lookup by article no.", "exact"),
                      ("LLM explanation", "llm"), ("End-to-end (measured)", "e2e")]:
        print(row(name, t[key]))


if __name__ == "__main__":
    main()