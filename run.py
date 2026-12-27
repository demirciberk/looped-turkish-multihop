"""Score every item after each pass. Two backends, same output format.

hf      One forward pass gives all pass counts, plus the hidden-state change. Transformers
        currently expands the 4-bit experts to BF16 on load: plan for about 53 GB of weights.
server  A running llama.cpp or vLLM server that was STARTED with --passes passes. The 4-bit
        checkpoint stays 4-bit. Restart the server and rerun for each pass count.
Reruns skip items that are already in the output file.
"""
import argparse
import json
import math
import os
import random
import time

LETTERS = "ABCDE"


def letter_ids(tok, n):
    ids = []
    for c in LETTERS[:n]:
        t = tok.encode(" " + c, add_special_tokens=False)
        if len(t) != 1:
            raise ValueError(f"' {c}' is {len(t)} tokens; option scoring needs one")
        ids.append(t[0])
    return ids


def log_softmax(xs):
    m = max(xs)
    z = m + math.log(sum(math.exp(x - m) for x in xs))
    return [x - z for x in xs]


def done_ids(path):
    """Items already scored. A session that died mid-write leaves a broken last line: cut it off."""
    if not os.path.exists(path):
        return set()
    with open(path, "rb") as f:
        data = f.read()
    whole = data[:data.rfind(b"\n") + 1]
    if whole != data:
        with open(path, "wb") as f:
            f.write(whole)
    return {(r["id"], r["form"]) for r in map(json.loads, whole.decode().splitlines())}


class Writer:
    """Appends in small blocks and closes the file each time, so Google Drive uploads as we go."""

    def __init__(self, path, total, every=40):
        self.path, self.total, self.every = path, total, every
        self.rows, self.n, self.start = [], 0, time.time()

    def add(self, row):
        self.rows.append(json.dumps(row) + "\n")
        self.n += 1
        if len(self.rows) >= self.every or self.n == self.total:
            with open(self.path, "a", encoding="utf-8") as f:
                f.writelines(self.rows)
            self.rows = []
            rate = (time.time() - self.start) / self.n
            print(f"{self.n}/{self.total}  {rate:.2f} s/item  {rate * (self.total - self.n) / 3600:.1f} h left", flush=True)


def record(item, passes, logp, rel):
    keep = {k: item[k] for k in ("id", "task", "form", "hops", "gold")}
    return {**keep, "passes": passes, "logp": logp, "rel_change": rel}


def run_hf(items, a):
    import torch
    from transformers import AutoModelForMultimodalLM, AutoTokenizer
    from readout import per_pass_readout
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForMultimodalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    ids = letter_ids(tok, 5)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    items = sorted(items, key=lambda r: len(r["prompt"]))     # similar lengths together: little padding
    out = Writer(a.out, len(items))
    for i in range(0, len(items), a.batch):
        block = items[i:i + a.batch]
        x = tok([b["prompt"] for b in block], return_tensors="pt", padding=True).to(model.device)
        logits, rel = per_pass_readout(model, x.input_ids, a.passes, x.attention_mask)
        for it, lg, rl in zip(block, logits, rel.tolist()):
            logp = [log_softmax(row[ids[:it["n_options"]]].tolist()) for row in lg]
            out.add(record(it, list(range(1, a.passes + 1)), logp, [None if math.isnan(v) else v for v in rl]))


def run_server(items, a):
    import requests
    # prompts of one form share their worked examples; keeping them together lets the server reuse that prefix
    items = sorted(items, key=lambda r: (r["task"], r["form"]))
    out = Writer(a.out, len(items))
    for it in items:
        r = requests.post(a.url + "/v1/completions", timeout=600, json={
            "model": a.model, "prompt": it["prompt"], "max_tokens": 1, "temperature": 0, "logprobs": 20})
        r.raise_for_status()
        out.add(record(it, [a.passes], [option_logp(r.json(), it["n_options"])], [None]))


def option_logp(resp, n):
    """Option letters outside the top 20 get the lowest returned value (an upper bound)."""
    lp = resp["choices"][0]["logprobs"]
    if lp.get("top_logprobs"):                       # vLLM
        top = lp["top_logprobs"][0]
    else:                                            # llama.cpp
        top = {t["token"]: t["logprob"] for t in lp["content"][0]["top_logprobs"]}
    floor = min(top.values())
    return log_softmax([top.get(" " + c, floor) for c in LETTERS[:n]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("backend", choices=["hf", "server"])
    ap.add_argument("--items", default="items.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=int, default=5, help="hf: run up to this many; server: what it runs with")
    ap.add_argument("--model", default="thinkingmachines/TML-d24-varloop-research")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--batch", type=int, default=8, help="hf only")
    ap.add_argument("--limit", type=int, help="stop once this many items are in the output file")
    a = ap.parse_args()
    seen = done_ids(a.out)
    with open(a.items, encoding="utf-8") as f:
        items = [r for r in map(json.loads, f) if (r["id"], r["form"]) not in seen]
    if a.limit:                            # spread a pilot over all tasks
        items = random.Random(0).sample(items, min(len(items), max(0, a.limit - len(seen))))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if items:
        (run_hf if a.backend == "hf" else run_server)(items, a)
