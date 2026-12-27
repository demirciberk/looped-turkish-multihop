"""Build the evaluation file. Each row: id, task, form, hops, prompt, n_options, gold."""
import argparse
import json
import random

import trhop

LETTERS = "ABCDE"
XHOTPOT_REV = "1d29e7918cf1acc045726c70fddba82371833090"


def turkish_mmlu(n, seed):
    from datasets import load_dataset
    ds = list(load_dataset("AYueksel/TurkishMMLU", "All", split="test"))
    random.Random(seed).shuffle(ds)

    def show(r, ans):
        return "\n".join(["Soru: " + r["question"]]
                         + [f"{LETTERS[i]}) {c}" for i, c in enumerate(r["choices"])]
                         + ["Cevap:" + (f" {LETTERS[r['answer']]}" if ans else "")])
    demos, rest = ds[:3], ds[3:3 + n]
    rows = []
    for i, r in enumerate(rest):
        rows.append({"id": f"tmmlu-{i}", "task": "math" if r["subject"] == "Mathematics" else "knowledge",
                     "form": "tr", "hops": 0, "n_options": 5, "gold": int(r["answer"]),
                     "prompt": "\n\n".join([show(d, True) for d in demos] + [show(r, False)])})
    return rows


def xhotpot(n, seed):
    """Reading multi-hop: Turkish vs English question over the SAME English gold paragraphs.

    Posed as five-way choice; wrong options are answers of other questions of the same type, so
    this measures choosing, not span extraction. Yes/no questions are skipped.
    """
    from datasets import load_dataset
    ds = load_dataset("Iman998/XhotpotQA", "xhotpotqa_v1_1_audited", split="validation", revision=XHOTPOT_REV)
    ds = [r for r in ds if r["question_language"] == "tr" and r["status"] == "accepted"
          and r["source_answer"].lower() not in ("yes", "no")]
    rng = random.Random(seed)
    rng.shuffle(ds)
    rows = []
    for i, r in enumerate(ds[:n]):
        gold_titles = {s["source_title"] for s in r["supporting_facts"]}
        paras = [c for c in r["candidates"] if c["source_title"] in gold_titles]
        ctx = "\n".join(c["source_title"] + ": " + "".join(c["source_sentences"]) for c in paras)
        pool = sorted({x["source_answer"] for x in ds if x["question_type"] == r["question_type"]}
                      - {r["source_answer"]})
        opts = rng.sample(pool, 4) + [r["source_answer"]]
        rng.shuffle(opts)
        for form, q in (("tr", r["question"]), ("en", r["source_question"])):
            qw, aw = ("Soru: ", "Cevap:") if form == "tr" else ("Question: ", "Answer:")
            rows.append({"id": f"xhp-{i}", "task": "reading", "form": form, "hops": 2, "n_options": 5,
                         "gold": opts.index(r["source_answer"]),
                         "prompt": "\n".join([ctx, qw + q] + [f"{LETTERS[j]}) {o}" for j, o in enumerate(opts)]
                                             + [aw])})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="items.jsonl")
    ap.add_argument("--n-per-hop", type=int, default=400)
    ap.add_argument("--n-mmlu", type=int, default=890)
    ap.add_argument("--n-xhotpot", type=int, default=310)
    ap.add_argument("--tasks", default="lookup,mmlu,reading")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = []
    if "lookup" in a.tasks:
        rows += trhop.build(a.n_per_hop, seed=a.seed)
    if "mmlu" in a.tasks:
        rows += turkish_mmlu(a.n_mmlu, a.seed)
    if "reading" in a.tasks:
        rows += xhotpot(a.n_xhotpot, a.seed)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "rows ->", a.out)
