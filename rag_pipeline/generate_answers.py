import csv
import random
import config
import llm
import retrieve as R
from evalutils import gold_set, load_eval_set

OUT = config.HERE / "annotation"


def main():
    OUT.mkdir(exist_ok=True)
    rows = load_eval_set(config.EVAL_SET_PATH)
    R.warmup()
    sheet, key = [], []
    for r in rows:
        fused, _ = R.retrieve_with_confidence(r["question"], k=max(3, config.CONTEXT_K))
        shown = fused[: config.CONTEXT_K]
        try:
            explanation = llm.explain(r["question"], shown)
        except Exception as e:
            explanation = f"[LLM ERROR: {e}]"
        sheet.append({"id": r.get("id"), "question": r["question"],
                      "shown_article": "\n\n".join(f"Article {a['article_no']} - {a['title']}\n{a['text_en']}" for a in shown),
                      "explanation": explanation, "rater1": "", "rater2": ""})
        top1 = fused[0]["article_no"] if fused else ""
        key.append({"id": r.get("id"), "gold_articles": "|".join(sorted(gold_set(r))),
                    "retrieved_top1": top1, "retrieval_correct": top1 in gold_set(r)})
    random.Random(0).shuffle(sheet)
    for name, data in (("annotation_sheet.csv", sheet), ("answer_key.csv", key)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)


if __name__ == "__main__":
    main()