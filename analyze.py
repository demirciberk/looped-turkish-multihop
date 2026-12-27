"""Tables and figure from run.py output. Usage: python analyze.py --out ../paper runs/*.jsonl

Cost is counted in layer visits per token: prelude 6 + 12 per pass + 6 per coda evaluation.
A rule that looks at output probabilities must run the coda after every pass it inspects; a
rule that looks only at hidden states runs it once. Thresholds are chosen on a calibration
half and reported on the other half.
"""
import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np

PRELUDE, CORE, CODA = 6, 12, 6
REF = 3                                   # the pass count the checkpoint was post-trained at


def load(paths):
    """Merge files; server runs hold one pass count per file, hf runs hold all of them."""
    items = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for r in map(json.loads, f):
                it = items.setdefault((r["id"], r["form"]), {k: r[k] for k in ("id", "task", "form", "hops", "gold")}
                                      | {"logp": {}, "rel": {}})
                for t, lp, rel in zip(r["passes"], r["logp"], r["rel_change"]):
                    if lp is not None:
                        it["logp"][t] = lp
                    if rel is not None:                # server runs come without, hidden.jsonl brings only these
                        it["rel"][t] = rel
    return list(items.values())


def correct(it, t):
    lp = it["logp"][t]
    return float(max(range(len(lp)), key=lp.__getitem__) == it["gold"])


def signals(it, t):
    p = np.exp(it["logp"][t])
    top = np.sort(p)[::-1]
    s = {"margin": -(top[0] - top[1])}    # every signal: smaller means more settled
    if t > 1:
        q = np.exp(it["logp"][t - 1])
        s["kl"] = float(np.sum(p * (np.log(p + 1e-12) - np.log(q + 1e-12))))
        s["agree"] = float(np.argmax(p) != np.argmax(q))
        if it["rel"].get(t) is not None:
            s["hidden"] = it["rel"][t]
    return s


RULES = {"margin": (1, True), "kl": (2, True), "agree": (2, True), "hidden": (2, False)}


def cost(t_exit, needs_coda):
    """Layer visits when exiting after t_exit. An output rule has computed the coda after every pass so far."""
    return PRELUDE + CORE * t_exit + CODA * (t_exit if needs_coda else 1)


def apply_rule(items, rule, tau, t_max):
    first, needs_coda = RULES[rule]
    acc, cst, ts = [], [], []
    for it in items:
        t = next((t for t in range(first, t_max) if signals(it, t)[rule] <= tau), t_max)
        acc.append(correct(it, t))
        cst.append(cost(t, needs_coda))
        ts.append(t)
    return np.array(acc), np.array(cst, float), np.array(ts)


def calibrate(items, rule, t_max, eps):
    """Cheapest threshold whose calibration accuracy is within eps of always running t_max passes."""
    if rule == "agree":
        return 0.0
    first, _ = RULES[rule]
    vals = np.array([signals(it, t)[rule] for it in items for t in range(first, t_max)])
    target = np.mean([correct(it, t_max) for it in items]) - eps
    best = (math.inf, -math.inf)
    for tau in [-math.inf] + list(np.quantile(vals, np.linspace(0, 1, 41))):
        a, c, _ = apply_rule(items, rule, tau, t_max)
        if a.mean() >= target and c.mean() < best[0]:
            best = (c.mean(), tau)
    return best[1]


def ci(x, rng, n=2000):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def groups(items):
    g = defaultdict(list)
    for it in items:
        name = f"lookup, {it['hops']} hop" if it["task"] == "lookup" else it["task"]
        g[(name, it["form"])].append(it)
    return dict(sorted(g.items()))


FORM = {"tr": "TR", "en_poss": "EN ('s)", "en_of": "EN (of)", "en": "EN"}


def passes_table(items, passes, rng):
    out = [r"\begin{tabular}{@{}llr" + "r" * len(passes) + "l@{}}", r"\toprule",
           "Task & Form & $n$ & " + " & ".join(f"$T={t}$" for t in passes) + r" & $T{=}3$ minus $T{=}1$ \\", r"\midrule"]
    for (task, form), g in groups(items).items():
        cells = [f"{100 * np.mean([correct(i, t) for i in g]):.1f}" for t in passes]
        gain = "--"
        if 1 in passes and REF in passes:
            d = [correct(i, REF) - correct(i, 1) for i in g]
            lo, hi = ci(d, rng)
            gain = f"{100 * np.mean(d):+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
        out.append(f"{task} & {FORM[form]} & {len(g)} & " + " & ".join(cells) + f" & {gain} " + r"\\")
    return "\n".join(out + [r"\botrule", r"\end{tabular}"]) + "\n"


def split(items):
    """Split by item id so that all language versions of an item land in the same half."""
    ids = sorted({i["id"] for i in items})
    cal = set(np.random.default_rng(0).permutation(ids)[: len(ids) // 2])
    return [i for i in items if i["id"] in cal], [i for i in items if i["id"] not in cal]


def fixed_mix(items, mean_cost, t_max):
    """Per item, the expected accuracy when two neighbouring pass counts are assigned at random at this mean cost."""
    x = (mean_cost - PRELUDE - CODA) / CORE
    t = min(t_max - 1, max(1, int(x)))
    lo, hi = (np.array([correct(i, k) for i in items]) for k in (t, t + 1))
    return lo + (x - t) * (hi - lo)


def exit_table(items, t_max, eps):
    rng = np.random.default_rng(0)
    cal, test = split(items)
    rules = [r for r in RULES if r != "hidden" or all(i["rel"].get(2) is not None for i in items)]
    out = [r"\begin{tabular}{@{}llrrrl@{}}", r"\toprule",
           r"Rule & Calibrated on & Accuracy & Mean passes & Layer visits & Against mix \\", r"\midrule"]
    test_tr = [i for i in test if i["form"] == "tr"]
    for t in range(1, t_max + 1):
        a = [correct(i, t) for i in test_tr]
        out.append(f"Fixed $T={t}$ & -- & {100 * np.mean(a):.1f} & {t:.2f} & {PRELUDE + CORE * t + CODA:.1f} & -- " + r"\\")
    out.append(r"\midrule")
    english = [i for i in cal if i["form"].startswith("en")]
    turkish = [i for i in cal if i["form"] == "tr"]
    for r in rules:
        for name, c in (("TR", turkish), ("EN", english)):
            if not c or (r == "agree" and name == "EN"):
                continue
            a, k, ts = apply_rule(test_tr, r, calibrate(c, r, t_max, eps), t_max)
            mix = "--"
            if k.mean() <= cost(t_max, False):
                gain = a - fixed_mix(test_tr, k.mean(), t_max)
                lo, hi = ci(gain, rng)
                mix = f"{100 * gain.mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
            out.append(f"{r} & {'none' if r == 'agree' else name} & {100 * a.mean():.1f} & {ts.mean():.2f} & {k.mean():.1f} & {mix} " + r"\\")
    # upper bound: stop at the first pass that is right, with no cost for deciding
    ts = np.array([next((t for t in range(1, t_max + 1) if correct(i, t)), 1) for i in test_tr])
    out.append(r"\midrule")
    out.append(f"Oracle & -- & {100 * np.mean([max(correct(i, t) for t in range(1, t_max + 1)) for i in test_tr]):.1f}"
               f" & {ts.mean():.2f} & {(PRELUDE + CORE * ts + CODA).mean():.1f} & -- " + r"\\")
    return "\n".join(out + [r"\botrule", r"\end{tabular}"]) + "\n"


def figure(items, passes, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    look = [i for i in items if i["task"] == "lookup"]
    if not look:
        return
    forms = [f for f in ("tr", "en_poss", "en_of") if any(i["form"] == f for i in look)]
    hops = sorted({i["hops"] for i in look})
    fig, axes = plt.subplots(1, len(forms), figsize=(2.6 * len(forms), 2.6), sharey=True, squeeze=False)
    shades = plt.cm.viridis(np.linspace(0.05, 0.85, len(hops)))
    for ax, f in zip(axes[0], forms):
        for h, col in zip(hops, shades):
            g = [i for i in look if i["form"] == f and i["hops"] == h]
            ax.plot(passes, [100 * np.mean([correct(i, t) for i in g]) for t in passes], "o-", ms=3.5, color=col, label=f"{h}")
        ax.axhline(20, color="0.6", lw=0.8, ls=":")
        ax.set(title=FORM[f], xlabel="Loop passes", xticks=passes)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Accuracy (%)")
    axes[0][-1].legend(title="Hops", frameon=False, fontsize=7, title_fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="../paper")
    ap.add_argument("--eps", type=float, default=0.01, help="accuracy we accept losing on the calibration half")
    a = ap.parse_args()
    items = load(a.runs)
    passes = sorted(set().union(*(i["logp"] for i in items)))
    total = len(items)
    items = [i for i in items if len(i["logp"]) == len(passes)]     # only items scored at every pass count
    if not items:
        raise SystemExit("No item has been scored at every pass count yet.")
    if len(items) < total:
        print(f"Incomplete run: using {len(items)} of {total} items")
    rng = np.random.default_rng(0)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "tab_passes.tex"), "w") as f:
        f.write(passes_table(items, passes, rng))
    if len(passes) >= 3 and passes[0] == 1:
        with open(os.path.join(a.out, "tab_exit.tex"), "w") as f:
            f.write(exit_table(items, max(passes), a.eps))
    figure(items, passes, os.path.join(a.out, "fig_hops.pdf"))
    print(f"{len(items)} items, passes {passes} -> {a.out}")
