import csv, json
ns = {}
exec(open("old_eval_faithfulness.py").read().split("if __name__")[0], ns)   # old file, before replacing
ev = json.load(open("eval_set.json"))
import os; os.makedirs("annotation", exist_ok=True)
with open("annotation/direct_llm_labels.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "question", "rater1", "rater2"])
    for e, a, b in zip(ev, ns["direct_llm_rater1"], ns["direct_llm_rater2"]):
        w.writerow([e["id"], e["question"], a, b])