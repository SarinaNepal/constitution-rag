"""python eval_faithfulness.py [--disagree either|both]"""
import argparse
import csv
import config
from evalutils import cohens_kappa, wilson

ANN = config.HERE / "annotation"
VALID = {"Faithful", "Hallucinated"}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_labels(rows, name):
    bad = [r.get("id") for r in rows if r["rater1"] not in VALID or r["rater2"] not in VALID]
    if bad:
        raise SystemExit(f"{name}: rows {bad[:8]} have missing/invalid labels (use 'Faithful' or 'Hallucinated').")


def is_faithful(r1, r2, rule):
    if rule == "either":                      # conservative: one Hallucinated vote counts
        return r1 == "Faithful" and r2 == "Faithful"
    return not (r1 == "Hallucinated" and r2 == "Hallucinated")


def report(name, rows, rule, key=None):
    check_labels(rows, name)
    n = len(rows)
    a, b = [r["rater1"] for r in rows], [r["rater2"] for r in rows]
    po, pe, kappa = cohens_kappa(a, b)
    faithful = [is_faithful(x, y, rule) for x, y in zip(a, b)]
    lo, hi = wilson(sum(faithful), n)
    print(f"\n{name} (n={n})")
    print(f"  rater1 hallucinated: {a.count('Hallucinated')}/{n} | rater2: {b.count('Hallucinated')}/{n}")
    print(f"  agreement {po:.1%} | chance {pe:.1%} | kappa "
          + ("undefined (no label variation)" if kappa is None else f"{kappa:.3f}"))
    print(f"  faithful ('{rule}' rule): {sum(faithful)}/{n} = {sum(faithful)/n:.1%} (95% CI {lo:.1%}-{hi:.1%})")
    if key is not None:
        correct = {k["id"]: k["retrieval_correct"] == "True" for k in key}
        e2e = [f and correct.get(str(r["id"]), False) for f, r in zip(faithful, rows)]
        lo, hi = wilson(sum(e2e), n)
        print(f"  END-TO-END correct (right article AND faithful): {sum(e2e)}/{n} = {sum(e2e)/n:.1%} "
              f"(95% CI {lo:.1%}-{hi:.1%})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--disagree", choices=["either", "both"], default="either")
    args = ap.parse_args()
    direct = ANN / "direct_llm_labels.csv"
    if direct.exists():
        report("Direct LLM (no RAG)", read_csv(direct), args.disagree)
    sheet, key = ANN / "annotation_sheet.csv", ANN / "answer_key.csv"
    if sheet.exists() and key.exists():
        report("ArticleWise", read_csv(sheet), args.disagree, key=read_csv(key))
    else:
        print("\nArticleWise: run generate_answers.py, have two people fill rater1/rater2, then re-run.")


if __name__ == "__main__":
    main()